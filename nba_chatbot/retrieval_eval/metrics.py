"""Metricas de retrieval: Recall@k, Hit@k, MRR.

Distinguimos dos vistas:

- **Multi-relevant**: ``expected_chunk_ids`` es un *set* de chunks aceptados
  como respuesta valida. Util cuando hay varios chunks igualmente buenos
  (ej. varias frases del PBP describen la misma jugada).
- **Primary-only**: ``primary_chunk_id`` es el chunk *principal*. Util para
  preguntas con una respuesta canonica (ej. la fila del boxscore de un
  jugador concreto en un partido concreto).

Decisiones:
- Si una pregunta no tiene chunks esperados, se considera ``1.0`` (no
  penaliza) pero se cuenta aparte en los agregados (``n_with_expected``).
- Recall@k devuelve la *fraccion* de chunks esperados encontrados en el top-k.
- Hit@k devuelve 1.0 si **alguno** de los esperados esta en el top-k.
- MRR usa la lista completa, no solo top-k (el ranking es lo que importa).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional, Set


def hit_at_k(retrieved: List[str], expected: Iterable[str], k: int) -> float:
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    return 1.0 if any(r in expected_set for r in retrieved[:k]) else 0.0


def recall_at_k(retrieved: List[str], expected: Iterable[str], k: int) -> float:
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    found = sum(1 for r in retrieved[:k] if r in expected_set)
    return found / len(expected_set)


def reciprocal_rank(retrieved: List[str], expected: Iterable[str]) -> float:
    expected_set = set(expected)
    if not expected_set:
        return 0.0
    for i, r in enumerate(retrieved, 1):
        if r in expected_set:
            return 1.0 / i
    return 0.0


def first_rank(retrieved: List[str], expected: Iterable[str]) -> Optional[int]:
    """Posicion 1-indexed del primer chunk esperado encontrado, o ``None``."""
    expected_set = set(expected)
    if not expected_set:
        return None
    for i, r in enumerate(retrieved, 1):
        if r in expected_set:
            return i
    return None


@dataclass
class RetrievalMetrics:
    """Metricas agregadas sobre un dataset gold."""

    n_examples: int
    n_with_expected: int           # ejemplos con expected_chunk_ids no vacio
    n_with_primary: int            # ejemplos con primary_chunk_id

    # Multi-relevant (sobre el set de expected_chunk_ids)
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float

    # Primary-only (sobre primary_chunk_id)
    primary_hit_at_1: float
    primary_hit_at_3: float
    primary_hit_at_5: float
    primary_mrr: float

    def to_dict(self) -> dict:
        return asdict(self)

    def summary_text(self) -> str:
        return (
            f"Retrieval metrics ({self.n_examples} examples, "
            f"{self.n_with_expected} with expected, "
            f"{self.n_with_primary} with primary):\n"
            f"  Multi-relevant:\n"
            f"    Recall@1 = {self.recall_at_1:.3f}   "
            f"Hit@1 = {self.hit_at_1:.3f}\n"
            f"    Recall@3 = {self.recall_at_3:.3f}   "
            f"Hit@3 = {self.hit_at_3:.3f}\n"
            f"    Recall@5 = {self.recall_at_5:.3f}   "
            f"Hit@5 = {self.hit_at_5:.3f}\n"
            f"    MRR      = {self.mrr:.3f}\n"
            f"  Primary-only:\n"
            f"    Hit@1 = {self.primary_hit_at_1:.3f}   "
            f"Hit@3 = {self.primary_hit_at_3:.3f}   "
            f"Hit@5 = {self.primary_hit_at_5:.3f}\n"
            f"    MRR   = {self.primary_mrr:.3f}"
        )
