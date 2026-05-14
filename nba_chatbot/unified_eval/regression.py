"""Comparacion de dos :class:`UnifiedReport` (baseline vs candidate).

Pensado para detectar regresiones al cambiar chunking, embeddings, LLM o
cualquier hiperparametro: muestra deltas en metricas globales y la lista
exacta de preguntas que mejoraron, empeoraron o cambiaron de strategy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from .runner import UnifiedExampleResult, UnifiedReport


@dataclass
class MetricDelta:
    name: str
    baseline: Optional[float]
    candidate: Optional[float]
    delta: Optional[float]            # candidate - baseline
    pct_change: Optional[float]       # delta / |baseline|, None si baseline 0/None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QuestionChange:
    question_id: str
    question: str
    field: str                  # 'answer_score' | 'recall_at_5' | 'strategy' | ...
    baseline: object
    candidate: object

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RegressionReport:
    metric_deltas: List[MetricDelta]
    improved: List[QuestionChange] = field(default_factory=list)
    regressed: List[QuestionChange] = field(default_factory=list)
    strategy_changed: List[QuestionChange] = field(default_factory=list)
    abstention_changed: List[QuestionChange] = field(default_factory=list)
    only_in_baseline: List[str] = field(default_factory=list)
    only_in_candidate: List[str] = field(default_factory=list)

    baseline_config: Dict[str, object] = field(default_factory=dict)
    candidate_config: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "metric_deltas": [d.to_dict() for d in self.metric_deltas],
            "improved": [q.to_dict() for q in self.improved],
            "regressed": [q.to_dict() for q in self.regressed],
            "strategy_changed": [q.to_dict() for q in self.strategy_changed],
            "abstention_changed": [q.to_dict() for q in self.abstention_changed],
            "only_in_baseline": self.only_in_baseline,
            "only_in_candidate": self.only_in_candidate,
            "baseline_config": self.baseline_config,
            "candidate_config": self.candidate_config,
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
        from .markdown import render_regression_markdown
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_regression_markdown(self), encoding="utf-8")
        return p

    def summary_text(self) -> str:
        lines = [
            f"Regresion: improved={len(self.improved)} "
            f"regressed={len(self.regressed)} "
            f"strategy_changed={len(self.strategy_changed)} "
            f"abstention_changed={len(self.abstention_changed)}"
        ]
        for d in self.metric_deltas:
            if d.delta is None:
                continue
            sign = "+" if d.delta >= 0 else ""
            lines.append(f"  {d.name}: {d.baseline} -> {d.candidate} ({sign}{d.delta:.4f})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
def _delta(name: str, base: Optional[float], cand: Optional[float]) -> MetricDelta:
    if base is None or cand is None:
        return MetricDelta(name, base, cand, None, None)
    delta = cand - base
    pct = (delta / abs(base)) if base != 0 else None
    return MetricDelta(name, base, cand, delta, pct)


def _index_per_example(report: UnifiedReport) -> Dict[str, UnifiedExampleResult]:
    return {r.question_id: r for r in report.per_example}


def compare_reports(
    baseline: UnifiedReport,
    candidate: UnifiedReport,
    *,
    score_eps: float = 1e-6,
) -> RegressionReport:
    """Compara dos reportes y devuelve un ``RegressionReport`` con deltas y cambios.

    Considera *improved* / *regressed* las preguntas que CAMBIAN su
    ``answer_is_correct`` o cuyo ``answer_score`` se mueve mas que ``score_eps``.
    """
    base_agg = baseline.aggregates
    cand_agg = candidate.aggregates

    # Deltas de metricas globales
    deltas: List[MetricDelta] = [
        _delta("answer_accuracy", base_agg.answer_accuracy, cand_agg.answer_accuracy),
        _delta("answer_avg_score", base_agg.answer_avg_score, cand_agg.answer_avg_score),
        _delta("routing_accuracy", base_agg.routing_accuracy, cand_agg.routing_accuracy),
        _delta(
            "abstention_f1",
            base_agg.abstention_confusion.f1(),
            cand_agg.abstention_confusion.f1(),
        ),
        _delta(
            "engine_evidence_recall_at_5",
            base_agg.engine_evidence_recall_at_5,
            cand_agg.engine_evidence_recall_at_5,
        ),
        _delta(
            "engine_evidence_mrr",
            base_agg.engine_evidence_mrr,
            cand_agg.engine_evidence_mrr,
        ),
    ]
    if base_agg.retrieval_metrics is not None and cand_agg.retrieval_metrics is not None:
        b = base_agg.retrieval_metrics
        c = cand_agg.retrieval_metrics
        deltas.extend([
            _delta("retrieval_recall_at_1", b.recall_at_1, c.recall_at_1),
            _delta("retrieval_recall_at_3", b.recall_at_3, c.recall_at_3),
            _delta("retrieval_recall_at_5", b.recall_at_5, c.recall_at_5),
            _delta("retrieval_mrr", b.mrr, c.mrr),
        ])

    # Diff por pregunta
    base_idx = _index_per_example(baseline)
    cand_idx = _index_per_example(candidate)
    common = sorted(set(base_idx) & set(cand_idx))
    only_base = sorted(set(base_idx) - set(cand_idx))
    only_cand = sorted(set(cand_idx) - set(base_idx))

    improved: List[QuestionChange] = []
    regressed: List[QuestionChange] = []
    strategy_changed: List[QuestionChange] = []
    abstention_changed: List[QuestionChange] = []

    for qid in common:
        b = base_idx[qid]
        c = cand_idx[qid]

        # Answer correctness / score
        b_score = b.answer_score
        c_score = c.answer_score
        if b_score is not None and c_score is not None:
            if (b.answer_is_correct is False and c.answer_is_correct is True) or (
                c_score - b_score > score_eps
            ):
                improved.append(QuestionChange(
                    question_id=qid, question=b.question,
                    field="answer_score", baseline=b_score, candidate=c_score,
                ))
            elif (b.answer_is_correct is True and c.answer_is_correct is False) or (
                b_score - c_score > score_eps
            ):
                regressed.append(QuestionChange(
                    question_id=qid, question=b.question,
                    field="answer_score", baseline=b_score, candidate=c_score,
                ))

        # Strategy change (siempre informativo aunque la respuesta sea igual)
        if b.actual_strategy != c.actual_strategy:
            strategy_changed.append(QuestionChange(
                question_id=qid, question=b.question,
                field="actual_strategy",
                baseline=b.actual_strategy, candidate=c.actual_strategy,
            ))

        # Abstention change
        if b.actual_abstained != c.actual_abstained:
            abstention_changed.append(QuestionChange(
                question_id=qid, question=b.question,
                field="actual_abstained",
                baseline=b.actual_abstained, candidate=c.actual_abstained,
            ))

    return RegressionReport(
        metric_deltas=deltas,
        improved=improved,
        regressed=regressed,
        strategy_changed=strategy_changed,
        abstention_changed=abstention_changed,
        only_in_baseline=only_base,
        only_in_candidate=only_cand,
        baseline_config=dict(baseline.config),
        candidate_config=dict(candidate.config),
    )
