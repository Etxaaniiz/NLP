"""ChromaRetriever: consultas semanticas sobre las colecciones de stats y PBP.

- Acepta filtros ``where`` con la sintaxis nativa de Chroma (operadores
  ``$eq``, ``$ne``, ``$in``, ``$nin``, ``$and``, ``$or``).
- Helpers ``build_where`` para los filtros mas comunes (game_id, fecha, equipos)
  sin tener que recordar la sintaxis.
- Devuelve ``RetrievalHit`` tipado con un ``score`` de similitud (1 - distancia
  para metric ``cosine``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Sequence

from ..chunks.spec import SOURCE_PLAY_BY_PLAY, SOURCE_PLAYER_BOXSCORES
from .chroma import (
    ChromaConfig,
    _build_client,
    _collection_metadata,
    _import_sentence_transformer,
    _resolve_device,
)


@dataclass
class RetrievalHit:
    """Un resultado de retrieval ya parseado."""

    chunk_id: str
    text: str
    metadata: dict
    score: float  # 1 - distancia (mas alto = mas similar) si la metrica es cosine
    source_collection: str

    @property
    def source_table(self) -> Optional[str]:
        return self.metadata.get("source_table")


def build_where(
    *,
    game_id: Optional[Any] = None,
    game_date: Optional[str] = None,
    teams: Optional[Sequence[str]] = None,
    period: Optional[int] = None,
    event_group: Optional[str] = None,
    extra: Optional[dict] = None,
) -> Optional[dict]:
    """Compone un filtro ``where`` de Chroma para los campos mas comunes.

    Devuelve ``None`` si no hay ningun filtro (Chroma no acepta dicts vacios).
    Si hay un solo filtro lo devuelve plano; si hay varios los combina con
    ``$and`` (Chroma exige ``$and``/``$or`` cuando hay >1 condicion).
    """
    conditions: List[dict] = []

    if game_id is not None:
        conditions.append({"game_id": {"$eq": str(game_id)}})
    if game_date is not None:
        conditions.append({"game_date": {"$eq": game_date}})
    if teams:
        teams = list(teams)
        if len(teams) == 1:
            conditions.append(
                {"$or": [
                    {"home_team": {"$eq": teams[0]}},
                    {"away_team": {"$eq": teams[0]}},
                ]}
            )
        else:
            conditions.append({"home_team": {"$in": teams}})
            conditions.append({"away_team": {"$in": teams}})
    if period is not None:
        conditions.append({"period": {"$eq": int(period)}})
    if event_group is not None:
        conditions.append({"event_group": {"$eq": event_group}})
    if extra:
        conditions.append(extra)

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _parse_chroma_response(resp: dict, source_collection: str) -> List[RetrievalHit]:
    ids = (resp.get("ids") or [[]])[0]
    docs = (resp.get("documents") or [[]])[0]
    metas = (resp.get("metadatas") or [[]])[0]
    dists = (resp.get("distances") or [[]])[0]
    hits: List[RetrievalHit] = []
    for i in range(len(ids)):
        dist = float(dists[i]) if i < len(dists) else 0.0
        score = 1.0 - dist  # asume cosine distance en [0, 2]
        hits.append(
            RetrievalHit(
                chunk_id=ids[i],
                text=docs[i] if i < len(docs) else "",
                metadata=metas[i] if i < len(metas) else {},
                score=score,
                source_collection=source_collection,
            )
        )
    return hits


class ChromaRetriever:
    """Wrapper de consulta sobre las dos colecciones de Chroma.

    Pasa ``embedding_model`` ya cargado para evitar recargarlo desde disco.
    """

    def __init__(self, config: ChromaConfig, embedding_model: Optional[Any] = None):
        self.config = config
        self.client = _build_client(config)
        self.stats_col = self.client.get_or_create_collection(
            name=config.stats_collection,
            metadata=_collection_metadata(config, SOURCE_PLAYER_BOXSCORES),
        )
        self.pbp_col = self.client.get_or_create_collection(
            name=config.pbp_collection,
            metadata=_collection_metadata(config, SOURCE_PLAY_BY_PLAY),
        )
        self.device = _resolve_device(config.device)
        if embedding_model is None:
            ST = _import_sentence_transformer()
            embedding_model = ST(config.embedding_model_name, device=self.device)
        self.embedding_model = embedding_model
        print(f"[ChromaRetriever] device={self.device} persist_dir={config.persist_dir}")

    def _encode_query(self, question: str):
        return self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

    def search_stats(
        self,
        question: str,
        *,
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> List[RetrievalHit]:
        emb = self._encode_query(question)
        resp = self.stats_col.query(
            query_embeddings=[emb],
            n_results=top_k,
            where=where,
        )
        return _parse_chroma_response(resp, self.config.stats_collection)

    def search_pbp(
        self,
        question: str,
        *,
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> List[RetrievalHit]:
        emb = self._encode_query(question)
        resp = self.pbp_col.query(
            query_embeddings=[emb],
            n_results=top_k,
            where=where,
        )
        return _parse_chroma_response(resp, self.config.pbp_collection)

    def search_both(
        self,
        question: str,
        *,
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> List[RetrievalHit]:
        """Busca en ambas colecciones y devuelve top_k mezclado por score."""
        emb = self._encode_query(question)
        stats_resp = self.stats_col.query(
            query_embeddings=[emb], n_results=top_k, where=where
        )
        pbp_resp = self.pbp_col.query(
            query_embeddings=[emb], n_results=top_k, where=where
        )
        merged = (
            _parse_chroma_response(stats_resp, self.config.stats_collection)
            + _parse_chroma_response(pbp_resp, self.config.pbp_collection)
        )
        merged.sort(key=lambda h: h.score, reverse=True)
        return merged[:top_k]
