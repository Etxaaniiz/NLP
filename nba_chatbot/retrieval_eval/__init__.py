"""Evaluacion de retrieval: dataset gold + Recall@k / MRR.

API publica::

    from nba_chatbot.retrieval_eval import (
        GoldExample, load_gold_jsonl, save_gold_jsonl, validate_gold,
        RetrievalMetrics, RetrievalEvalReport, evaluate_retrieval,
        make_chroma_adapter, make_hybrid_adapter,
        seed_gold_from_stats, seed_gold_from_pbp,
    )
"""

from .adapters import (
    make_chroma_adapter,
    make_entity_extractor_from_engine,
    make_hybrid_adapter,
)
from .gold import (
    GoldExample,
    load_gold_jsonl,
    save_gold_jsonl,
    validate_gold,
)
from .metrics import (
    RetrievalMetrics,
    first_rank,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)
from .runner import (
    PerExampleResult,
    RetrievalEvalReport,
    evaluate_retrieval,
)
from .seeding import seed_gold_from_pbp, seed_gold_from_stats

__all__ = [
    "GoldExample",
    "load_gold_jsonl",
    "save_gold_jsonl",
    "validate_gold",
    "RetrievalMetrics",
    "first_rank",
    "hit_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "PerExampleResult",
    "RetrievalEvalReport",
    "evaluate_retrieval",
    "make_chroma_adapter",
    "make_hybrid_adapter",
    "make_entity_extractor_from_engine",
    "seed_gold_from_pbp",
    "seed_gold_from_stats",
]
