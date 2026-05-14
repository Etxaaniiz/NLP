"""HybridRetriever: une el ChromaRetriever con la extraccion de entidades.

Convierte automaticamente las entidades detectadas (equipos, fecha, jugador,
periodo) en un filtro ``where`` de Chroma para que el retrieval no mezcle
partidos sin necesidad. Tiene un *fallback* sin filtros si la primera ronda
no devuelve nada (mejor recall).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from ..entities import ExtractedEntities
from ..indexing.retrieval import (
    ChromaRetriever,
    RetrievalHit,
    build_where,
)


@dataclass
class HybridRetrievalResult:
    """Resultado de una ronda de retrieval hibrido."""

    hits: List[RetrievalHit]
    used_filters: Optional[dict]
    fallback_to_unfiltered: bool

    def top_score(self) -> float:
        return max((h.score for h in self.hits), default=0.0)


class HybridRetriever:
    """Recupera contexto de las dos colecciones de Chroma con filtros por entidades.

    Estrategia
    ----------
    1. Construye ``where`` a partir de las entidades extraidas (game_id no se
       puede saber sin antes resolver el partido; usamos teams y date).
    2. Busca top-k en stats y top-k en pbp con ese filtro y los mezcla por score.
    3. Si la lista filtrada queda vacia, repite SIN filtros (mejor recall, peor
       precision; mejor que devolver nada).
    """

    def __init__(
        self,
        chroma_retriever: ChromaRetriever,
        *,
        top_k_stats: int = 4,
        top_k_pbp: int = 8,
    ):
        self.chroma = chroma_retriever
        self.top_k_stats = top_k_stats
        self.top_k_pbp = top_k_pbp

    def _filter_for_entities(
        self,
        entities: Optional[ExtractedEntities],
    ) -> Optional[dict]:
        if entities is None:
            return None
        # game_id no se conoce hasta resolver el partido; aqui usamos lo que hay
        return build_where(
            game_date=entities.date_str,
            teams=list(entities.teams) if entities.teams else None,
        )

    def retrieve(
        self,
        question: str,
        entities: Optional[ExtractedEntities] = None,
    ) -> HybridRetrievalResult:
        where = self._filter_for_entities(entities)

        stats = self.chroma.search_stats(
            question, top_k=self.top_k_stats, where=where
        )
        pbp = self.chroma.search_pbp(
            question, top_k=self.top_k_pbp, where=where
        )
        merged = sorted(stats + pbp, key=lambda h: h.score, reverse=True)

        if merged:
            return HybridRetrievalResult(
                hits=merged,
                used_filters=where,
                fallback_to_unfiltered=False,
            )

        # Fallback: misma busqueda sin filtros
        if where is not None:
            stats2 = self.chroma.search_stats(question, top_k=self.top_k_stats)
            pbp2 = self.chroma.search_pbp(question, top_k=self.top_k_pbp)
            merged2 = sorted(stats2 + pbp2, key=lambda h: h.score, reverse=True)
            return HybridRetrievalResult(
                hits=merged2,
                used_filters=None,
                fallback_to_unfiltered=True,
            )

        return HybridRetrievalResult(
            hits=[],
            used_filters=None,
            fallback_to_unfiltered=False,
        )
