"""Evaluador unificado: retrieval + respuesta + routing + abstencion en una pasada.

Usa ``HybridQAEngine.answer_detailed`` (paso 4 + 5) para obtener tanto la
respuesta como los metadatos de routing/abstencion, y opcionalmente un
retriever externo (paso 6) para medir el retrieval por separado.

Genera un :class:`UnifiedReport` listo para guardar en JSON o markdown.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from ..evaluation import grade_answer
from ..retrieval_eval.gold import GoldExample
from ..retrieval_eval.metrics import (
    RetrievalMetrics,
    first_rank,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)

RetrieverFn = Callable[[str], List[Tuple[str, float]]]


# ---------------------------------------------------------------------------
# Per-example
# ---------------------------------------------------------------------------
@dataclass
class UnifiedExampleResult:
    """Resultado por pregunta. Mezcla retrieval, respuesta y routing."""

    question_id: str
    question: str
    tags: List[str]
    intent_hint: Optional[str]

    # Gold
    expected_chunk_ids: List[str]
    primary_chunk_id: Optional[str]
    gold_answer: Optional[str]
    gold_answer_aliases: List[str]
    match_type: str
    expected_strategy: Optional[str]
    expected_abstention: Optional[bool]

    # Engine output (HybridQAEngine.answer_detailed)
    prediction: str
    actual_strategy: str
    actual_intent: str
    actual_abstained: bool
    actual_abstention_reason: str
    actual_used_llm: bool
    actual_top_score: float
    actual_evidence_chunk_ids: List[str]
    actual_clarification_candidates: List[dict]

    # Retrieval externo (opcional)
    retrieved_chunk_ids: List[str]
    retrieved_scores: List[float]
    recall_at_1: Optional[float]
    recall_at_3: Optional[float]
    recall_at_5: Optional[float]
    hit_at_1: Optional[float]
    hit_at_3: Optional[float]
    hit_at_5: Optional[float]
    mrr: Optional[float]
    first_rank: Optional[int]
    primary_hit_at_1: Optional[float]
    primary_hit_at_3: Optional[float]
    primary_hit_at_5: Optional[float]
    primary_first_rank: Optional[int]

    # Engine evidence vs gold (lo que realmente USO el motor)
    engine_evidence_recall_at_5: Optional[float]
    engine_evidence_mrr: Optional[float]

    # Answer grading
    answer_score: Optional[float]
    answer_is_correct: Optional[bool]

    # Routing
    routing_match: Optional[bool]
    abstention_match: Optional[bool]

    elapsed_ms: float
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------
@dataclass
class AbstentionConfusion:
    """Matriz para la decision binaria 'debe abstenerse'."""

    tp: int = 0  # debe abstenerse y abstuvo
    fp: int = 0  # NO debe abstenerse y abstuvo
    fn: int = 0  # debe abstenerse y NO abstuvo
    tn: int = 0  # NO debe abstenerse y NO abstuvo

    def precision(self) -> Optional[float]:
        denom = self.tp + self.fp
        return (self.tp / denom) if denom else None

    def recall(self) -> Optional[float]:
        denom = self.tp + self.fn
        return (self.tp / denom) if denom else None

    def f1(self) -> Optional[float]:
        p, r = self.precision(), self.recall()
        if p is None or r is None or (p + r) == 0:
            return None
        return 2 * p * r / (p + r)

    def to_dict(self) -> dict:
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
            "precision": self.precision(),
            "recall": self.recall(),
            "f1": self.f1(),
        }


@dataclass
class UnifiedAggregates:
    n_examples: int

    # Retrieval externo
    retrieval_metrics: Optional[RetrievalMetrics]
    n_with_external_retrieval: int

    # Retrieval interno (lo que vio el LLM)
    engine_evidence_recall_at_5: Optional[float]
    engine_evidence_mrr: Optional[float]
    n_with_engine_evidence: int

    # Answer
    n_with_gold_answer: int
    answer_accuracy: Optional[float]
    answer_avg_score: Optional[float]

    # Routing
    n_with_expected_strategy: int
    routing_accuracy: Optional[float]

    # Abstention
    n_with_expected_abstention: int
    abstention_confusion: AbstentionConfusion

    # Distribuciones
    n_per_strategy: Dict[str, int]
    n_per_intent: Dict[str, int]
    n_abstained: int
    n_used_llm: int
    n_errors: int

    def to_dict(self) -> dict:
        d = asdict(self)
        # asdict gestiona dataclasses anidados pero RetrievalMetrics tambien lo es
        return d

    def summary_text(self) -> str:
        lines: List[str] = [f"Unified eval ({self.n_examples} examples)"]
        if self.retrieval_metrics is not None:
            lines.append(
                f"  Retrieval externo (n={self.n_with_external_retrieval}): "
                f"R@1={self.retrieval_metrics.recall_at_1:.3f} "
                f"R@5={self.retrieval_metrics.recall_at_5:.3f} "
                f"MRR={self.retrieval_metrics.mrr:.3f}"
            )
        if self.engine_evidence_recall_at_5 is not None:
            lines.append(
                f"  Evidencia del motor (n={self.n_with_engine_evidence}): "
                f"R@5={self.engine_evidence_recall_at_5:.3f} "
                f"MRR={self.engine_evidence_mrr:.3f}"
            )
        if self.answer_accuracy is not None:
            lines.append(
                f"  Respuesta (n={self.n_with_gold_answer}): "
                f"accuracy={self.answer_accuracy:.3f} "
                f"avg_score={self.answer_avg_score:.3f}"
            )
        if self.routing_accuracy is not None:
            lines.append(
                f"  Routing (n={self.n_with_expected_strategy}): "
                f"accuracy={self.routing_accuracy:.3f}"
            )
        ac = self.abstention_confusion
        if (ac.tp + ac.fp + ac.fn + ac.tn) > 0:
            lines.append(
                f"  Abstencion (n={self.n_with_expected_abstention}): "
                f"P={ac.precision()} R={ac.recall()} F1={ac.f1()} "
                f"[TP={ac.tp} FP={ac.fp} FN={ac.fn} TN={ac.tn}]"
            )
        lines.append(
            f"  Strategies: {dict(sorted(self.n_per_strategy.items()))}"
        )
        if self.n_errors:
            lines.append(f"  Errores ejecucion: {self.n_errors}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
@dataclass
class UnifiedReport:
    aggregates: UnifiedAggregates
    per_example: List[UnifiedExampleResult]
    config: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "aggregates": self.aggregates.to_dict(),
            "per_example": [r.to_dict() for r in self.per_example],
            "config": self.config,
        }

    def save_json(self, path) -> "Path":
        from pathlib import Path
        import json
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return p

    def save_markdown(self, path) -> "Path":
        from pathlib import Path
        from .markdown import render_unified_markdown
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_unified_markdown(self), encoding="utf-8")
        return p

    def summary_text(self) -> str:
        return self.aggregates.summary_text()


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------
def _grade_against_gold(prediction: str, gold: GoldExample) -> Tuple[Optional[float], Optional[bool]]:
    """Devuelve (score, is_correct) usando la mejor de las respuestas validas."""
    valid = gold.all_valid_answers
    if not valid:
        return None, None
    best_score = -1.0
    best_correct = False
    for v in valid:
        g = grade_answer(prediction, v, gold.match_type)
        if g["score"] > best_score:
            best_score = g["score"]
            best_correct = g["is_correct"]
    return float(best_score), bool(best_correct)


def _retrieval_metrics_for(
    retrieved_ids: List[str],
    gold: GoldExample,
) -> dict:
    """Calcula todas las metricas de retrieval para una pregunta."""
    primary_set = {gold.primary_chunk_id} if gold.primary_chunk_id else set()
    return {
        "recall_at_1": recall_at_k(retrieved_ids, gold.expected_chunk_ids, 1),
        "recall_at_3": recall_at_k(retrieved_ids, gold.expected_chunk_ids, 3),
        "recall_at_5": recall_at_k(retrieved_ids, gold.expected_chunk_ids, 5),
        "hit_at_1": hit_at_k(retrieved_ids, gold.expected_chunk_ids, 1),
        "hit_at_3": hit_at_k(retrieved_ids, gold.expected_chunk_ids, 3),
        "hit_at_5": hit_at_k(retrieved_ids, gold.expected_chunk_ids, 5),
        "mrr": reciprocal_rank(retrieved_ids, gold.expected_chunk_ids),
        "first_rank": first_rank(retrieved_ids, gold.expected_chunk_ids),
        "primary_hit_at_1": hit_at_k(retrieved_ids, primary_set, 1),
        "primary_hit_at_3": hit_at_k(retrieved_ids, primary_set, 3),
        "primary_hit_at_5": hit_at_k(retrieved_ids, primary_set, 5),
        "primary_first_rank": first_rank(retrieved_ids, primary_set),
    }


def _aggregate_retrieval(per_example: List[UnifiedExampleResult]) -> Tuple[Optional[RetrievalMetrics], int]:
    """Calcula RetrievalMetrics usando solo ejemplos con retrieval externo no nulo."""
    rows = [r for r in per_example if r.recall_at_1 is not None]
    n = len(rows)
    if n == 0:
        return None, 0
    n_with_expected = sum(1 for r in rows if r.expected_chunk_ids)
    n_with_primary = sum(1 for r in rows if r.primary_chunk_id)

    def avg(name: str) -> float:
        return sum(getattr(r, name) for r in rows) / n

    return (
        RetrievalMetrics(
            n_examples=n,
            n_with_expected=n_with_expected,
            n_with_primary=n_with_primary,
            recall_at_1=avg("recall_at_1"),
            recall_at_3=avg("recall_at_3"),
            recall_at_5=avg("recall_at_5"),
            hit_at_1=avg("hit_at_1"),
            hit_at_3=avg("hit_at_3"),
            hit_at_5=avg("hit_at_5"),
            mrr=avg("mrr"),
            primary_hit_at_1=avg("primary_hit_at_1"),
            primary_hit_at_3=avg("primary_hit_at_3"),
            primary_hit_at_5=avg("primary_hit_at_5"),
            primary_mrr=sum(
                (1.0 / r.primary_first_rank) if r.primary_first_rank else 0.0
                for r in rows
            ) / n,
        ),
        n,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def evaluate_unified(
    engine,
    gold: List[GoldExample],
    *,
    retriever_fn: Optional[RetrieverFn] = None,
    config: Optional[Dict[str, object]] = None,
    progress: bool = False,
) -> UnifiedReport:
    """Evalua ``gold`` contra el ``engine`` (HybridQAEngine).

    Parameters
    ----------
    engine : HybridQAEngine
        Debe exponer ``answer_detailed(question) -> AnswerResult``.
        Tambien sirve un objeto mock con la misma interfaz.
    gold : list[GoldExample]
        Dataset gold (admite las extensiones del paso 7).
    retriever_fn : callable, optional
        Si se pasa, evalua tambien el retrieval externo (Recall@k, MRR).
    config : dict, optional
        Metadatos descriptivos (modelo, variante, fecha) que se guardan en el
        reporte para tracking de regresiones.
    """
    per_example: List[UnifiedExampleResult] = []
    n_per_strategy: Dict[str, int] = {}
    n_per_intent: Dict[str, int] = {}
    n_abstained = 0
    n_used_llm = 0
    n_errors = 0
    abstention_conf = AbstentionConfusion()

    sum_engine_recall_at_5 = 0.0
    sum_engine_mrr = 0.0
    n_engine_evidence = 0
    sum_answer_score = 0.0
    n_correct = 0
    n_with_gold_answer = 0
    n_with_expected_strategy = 0
    n_routing_match = 0
    n_with_expected_abstention = 0

    for i, ex in enumerate(gold):
        if progress and i % 10 == 0:
            print(f"  [{i+1}/{len(gold)}] {ex.question_id}")

        t0 = time.perf_counter()
        prediction = ""
        actual_strategy = ""
        actual_intent = ""
        actual_abstained = False
        actual_abstention_reason = "none"
        actual_used_llm = False
        actual_top_score = 0.0
        actual_evidence: List[str] = []
        actual_candidates: List[dict] = []
        error: Optional[str] = None

        try:
            ar = engine.answer_detailed(ex.question)
            prediction = ar.answer
            actual_strategy = ar.strategy
            actual_intent = ar.intent
            actual_abstained = bool(ar.abstained)
            # AbstentionReason es Enum (str); su .value o str() devuelven el codigo
            actual_abstention_reason = str(getattr(ar.abstention_reason, "value", ar.abstention_reason))
            actual_used_llm = bool(ar.used_llm)
            actual_top_score = float(ar.top_score)
            actual_evidence = list(ar.evidence_chunk_ids)
            actual_candidates = list(ar.clarification_candidates)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
            n_errors += 1

        # Retrieval externo (opcional)
        retrieved_pairs: List[Tuple[str, float]] = []
        if retriever_fn is not None and error is None:
            try:
                retrieved_pairs = retriever_fn(ex.question)
            except Exception as e:  # noqa: BLE001
                # No bloquea la evaluacion; lo registramos como retrieval vacio
                if error is None:
                    error = f"retriever: {type(e).__name__}: {e}"

        retrieved_ids = [c for c, _ in retrieved_pairs]
        retrieved_scores = [s for _, s in retrieved_pairs]

        # Metricas de retrieval (solo si tenemos retriever_fn)
        if retriever_fn is not None:
            rm = _retrieval_metrics_for(retrieved_ids, ex)
        else:
            rm = {k: None for k in [
                "recall_at_1", "recall_at_3", "recall_at_5",
                "hit_at_1", "hit_at_3", "hit_at_5", "mrr", "first_rank",
                "primary_hit_at_1", "primary_hit_at_3",
                "primary_hit_at_5", "primary_first_rank",
            ]}

        # Metricas sobre la evidencia del motor (los chunk_ids que cito el LLM)
        engine_r5: Optional[float] = None
        engine_mrr: Optional[float] = None
        if actual_evidence and ex.expected_chunk_ids:
            engine_r5 = recall_at_k(actual_evidence, ex.expected_chunk_ids, 5)
            engine_mrr = reciprocal_rank(actual_evidence, ex.expected_chunk_ids)
            sum_engine_recall_at_5 += engine_r5
            sum_engine_mrr += engine_mrr
            n_engine_evidence += 1

        # Answer grading
        answer_score, answer_is_correct = _grade_against_gold(prediction, ex)
        if answer_score is not None:
            n_with_gold_answer += 1
            sum_answer_score += answer_score
            if answer_is_correct:
                n_correct += 1

        # Routing
        routing_match: Optional[bool] = None
        if ex.expected_strategy is not None:
            n_with_expected_strategy += 1
            routing_match = (actual_strategy == ex.expected_strategy)
            if routing_match:
                n_routing_match += 1

        # Abstention
        abstention_match: Optional[bool] = None
        if ex.expected_abstention is not None:
            n_with_expected_abstention += 1
            should = bool(ex.expected_abstention)
            did = actual_abstained
            abstention_match = (should == did)
            if should and did:
                abstention_conf.tp += 1
            elif (not should) and did:
                abstention_conf.fp += 1
            elif should and (not did):
                abstention_conf.fn += 1
            else:
                abstention_conf.tn += 1

        # Distribuciones
        if actual_strategy:
            n_per_strategy[actual_strategy] = n_per_strategy.get(actual_strategy, 0) + 1
        if actual_intent:
            n_per_intent[actual_intent] = n_per_intent.get(actual_intent, 0) + 1
        if actual_abstained:
            n_abstained += 1
        if actual_used_llm:
            n_used_llm += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000

        per_example.append(
            UnifiedExampleResult(
                question_id=ex.question_id,
                question=ex.question,
                tags=list(ex.tags),
                intent_hint=ex.intent_hint,
                expected_chunk_ids=list(ex.expected_chunk_ids),
                primary_chunk_id=ex.primary_chunk_id,
                gold_answer=ex.gold_answer,
                gold_answer_aliases=list(ex.gold_answer_aliases),
                match_type=ex.match_type,
                expected_strategy=ex.expected_strategy,
                expected_abstention=ex.expected_abstention,
                prediction=prediction,
                actual_strategy=actual_strategy,
                actual_intent=actual_intent,
                actual_abstained=actual_abstained,
                actual_abstention_reason=actual_abstention_reason,
                actual_used_llm=actual_used_llm,
                actual_top_score=actual_top_score,
                actual_evidence_chunk_ids=actual_evidence,
                actual_clarification_candidates=actual_candidates,
                retrieved_chunk_ids=retrieved_ids,
                retrieved_scores=retrieved_scores,
                **rm,
                engine_evidence_recall_at_5=engine_r5,
                engine_evidence_mrr=engine_mrr,
                answer_score=answer_score,
                answer_is_correct=answer_is_correct,
                routing_match=routing_match,
                abstention_match=abstention_match,
                elapsed_ms=elapsed_ms,
                error=error,
            )
        )

    # Agregados
    retrieval_metrics, n_with_external_retrieval = _aggregate_retrieval(per_example)

    aggregates = UnifiedAggregates(
        n_examples=len(gold),
        retrieval_metrics=retrieval_metrics,
        n_with_external_retrieval=n_with_external_retrieval,
        engine_evidence_recall_at_5=(
            sum_engine_recall_at_5 / n_engine_evidence
            if n_engine_evidence else None
        ),
        engine_evidence_mrr=(
            sum_engine_mrr / n_engine_evidence
            if n_engine_evidence else None
        ),
        n_with_engine_evidence=n_engine_evidence,
        n_with_gold_answer=n_with_gold_answer,
        answer_accuracy=(n_correct / n_with_gold_answer) if n_with_gold_answer else None,
        answer_avg_score=(sum_answer_score / n_with_gold_answer) if n_with_gold_answer else None,
        n_with_expected_strategy=n_with_expected_strategy,
        routing_accuracy=(n_routing_match / n_with_expected_strategy) if n_with_expected_strategy else None,
        n_with_expected_abstention=n_with_expected_abstention,
        abstention_confusion=abstention_conf,
        n_per_strategy=n_per_strategy,
        n_per_intent=n_per_intent,
        n_abstained=n_abstained,
        n_used_llm=n_used_llm,
        n_errors=n_errors,
    )

    return UnifiedReport(
        aggregates=aggregates,
        per_example=per_example,
        config=dict(config or {}),
    )
