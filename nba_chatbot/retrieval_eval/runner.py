"""Evaluador de retrieval contra un dataset gold."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

from .gold import GoldExample
from .metrics import (
    RetrievalMetrics,
    first_rank,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)

RetrieverFn = Callable[[str], List[Tuple[str, float]]]


@dataclass
class PerExampleResult:
    question_id: str
    question: str
    expected_chunk_ids: List[str]
    primary_chunk_id: Optional[str]
    retrieved_chunk_ids: List[str]
    retrieved_scores: List[float]

    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float
    first_rank: Optional[int]   # rank 1-indexed del primer hit (None si ninguno)

    primary_hit_at_1: float
    primary_hit_at_3: float
    primary_hit_at_5: float
    primary_first_rank: Optional[int]

    elapsed_ms: float
    error: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    intent_hint: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RetrievalEvalReport:
    metrics: RetrievalMetrics
    per_example: List[PerExampleResult]
    config: Dict[str, object]

    def to_dict(self) -> dict:
        return {
            "metrics": self.metrics.to_dict(),
            "per_example": [r.to_dict() for r in self.per_example],
            "config": self.config,
        }

    def save_json(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return p

    def summary_text(self) -> str:
        return self.metrics.summary_text()

    # ------------------------------------------------------------------
    def metrics_by_tag(self) -> Dict[str, RetrievalMetrics]:
        """Agrega metricas separadas por cada ``tag``."""
        buckets: Dict[str, List[PerExampleResult]] = {}
        for r in self.per_example:
            for t in r.tags:
                buckets.setdefault(t, []).append(r)
        return {t: _aggregate_metrics(rs) for t, rs in buckets.items()}


# ---------------------------------------------------------------------------
def _aggregate_metrics(per_example: List[PerExampleResult]) -> RetrievalMetrics:
    n = len(per_example)
    if n == 0:
        return RetrievalMetrics(
            n_examples=0, n_with_expected=0, n_with_primary=0,
            recall_at_1=0.0, recall_at_3=0.0, recall_at_5=0.0,
            hit_at_1=0.0, hit_at_3=0.0, hit_at_5=0.0, mrr=0.0,
            primary_hit_at_1=0.0, primary_hit_at_3=0.0,
            primary_hit_at_5=0.0, primary_mrr=0.0,
        )

    n_with_expected = sum(1 for r in per_example if r.expected_chunk_ids)
    n_with_primary = sum(1 for r in per_example if r.primary_chunk_id)

    def avg(field_name: str) -> float:
        return sum(getattr(r, field_name) for r in per_example) / n

    primary_mrr = (
        sum(
            (1.0 / r.primary_first_rank) if r.primary_first_rank else 0.0
            for r in per_example
        )
        / n
    )

    return RetrievalMetrics(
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
        primary_mrr=primary_mrr,
    )


def evaluate_retrieval(
    gold: List[GoldExample],
    retriever_fn: RetrieverFn,
    *,
    config: Optional[Dict[str, object]] = None,
) -> RetrievalEvalReport:
    """Evalua ``retriever_fn`` contra ``gold``.

    El callable debe devolver una lista *ranked* de ``(chunk_id, score)``
    de longitud >= 5 (idealmente 10) para que las metricas Recall@5 / MRR
    sean significativas.
    """
    per_example: List[PerExampleResult] = []

    for ex in gold:
        t0 = time.perf_counter()
        retrieved_pairs: List[Tuple[str, float]] = []
        error: Optional[str] = None
        try:
            retrieved_pairs = retriever_fn(ex.question)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        elapsed_ms = (time.perf_counter() - t0) * 1000

        retrieved_ids = [cid for cid, _ in retrieved_pairs]
        retrieved_scores = [s for _, s in retrieved_pairs]

        primary = ex.primary_chunk_id
        primary_set = {primary} if primary else set()

        per_example.append(
            PerExampleResult(
                question_id=ex.question_id,
                question=ex.question,
                expected_chunk_ids=list(ex.expected_chunk_ids),
                primary_chunk_id=primary,
                retrieved_chunk_ids=retrieved_ids,
                retrieved_scores=retrieved_scores,
                recall_at_1=recall_at_k(retrieved_ids, ex.expected_chunk_ids, 1),
                recall_at_3=recall_at_k(retrieved_ids, ex.expected_chunk_ids, 3),
                recall_at_5=recall_at_k(retrieved_ids, ex.expected_chunk_ids, 5),
                hit_at_1=hit_at_k(retrieved_ids, ex.expected_chunk_ids, 1),
                hit_at_3=hit_at_k(retrieved_ids, ex.expected_chunk_ids, 3),
                hit_at_5=hit_at_k(retrieved_ids, ex.expected_chunk_ids, 5),
                mrr=reciprocal_rank(retrieved_ids, ex.expected_chunk_ids),
                first_rank=first_rank(retrieved_ids, ex.expected_chunk_ids),
                primary_hit_at_1=hit_at_k(retrieved_ids, primary_set, 1),
                primary_hit_at_3=hit_at_k(retrieved_ids, primary_set, 3),
                primary_hit_at_5=hit_at_k(retrieved_ids, primary_set, 5),
                primary_first_rank=first_rank(retrieved_ids, primary_set),
                elapsed_ms=elapsed_ms,
                error=error,
                tags=list(ex.tags),
                intent_hint=ex.intent_hint,
            )
        )

    metrics = _aggregate_metrics(per_example)

    return RetrievalEvalReport(
        metrics=metrics,
        per_example=per_example,
        config=dict(config or {}),
    )
