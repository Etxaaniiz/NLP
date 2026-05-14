"""Adaptadores que convierten un retriever (Chroma, Hibrido, etc.) en la
funcion generica que espera el evaluador::

    Callable[[str], List[Tuple[str, float]]]

Cada adaptador devuelve una lista *ranked* de ``(chunk_id, score)``.
Asi el evaluador no depende de ningun retriever concreto.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

# Estos imports son perezosos porque chromadb y los entities pueden no estar
# disponibles en algunos entornos. Importamos solo dentro de las factories.

RetrieverFn = Callable[[str], List[Tuple[str, float]]]


def make_chroma_adapter(
    chroma_retriever,
    *,
    source: str = "both",
    top_k: int = 10,
    where: Optional[dict] = None,
) -> RetrieverFn:
    """Adapta un :class:`nba_chatbot.indexing.retrieval.ChromaRetriever`.

    Parameters
    ----------
    source : {"stats", "pbp", "both"}
        Coleccion(es) sobre las que buscar.
    top_k : int
        Numero de resultados a recuperar.
    where : dict, optional
        Filtro estatico que se aplica a todas las preguntas (ej. ``season_year``).
        Para evaluar el motor *en condiciones reales* deja ``None`` y usa el
        ``HybridRetriever`` que filtra por entidades extraidas.
    """
    valid_sources = {"stats", "pbp", "both"}
    if source not in valid_sources:
        raise ValueError(f"source debe ser uno de {valid_sources}")

    def fn(question: str) -> List[Tuple[str, float]]:
        if source == "stats":
            hits = chroma_retriever.search_stats(question, top_k=top_k, where=where)
        elif source == "pbp":
            hits = chroma_retriever.search_pbp(question, top_k=top_k, where=where)
        else:
            hits = chroma_retriever.search_both(question, top_k=top_k, where=where)
        return [(h.chunk_id, h.score) for h in hits]

    return fn


def make_hybrid_adapter(
    hybrid_retriever,
    *,
    top_k: int = 10,
    use_entity_filters: bool = True,
    entity_extractor: Optional[Callable[[str], object]] = None,
) -> RetrieverFn:
    """Adapta un :class:`nba_chatbot.router.HybridRetriever`.

    Parameters
    ----------
    use_entity_filters : bool
        Si True, intenta extraer entidades de la pregunta y aplicarlas como
        filtro Chroma (comportamiento ``answer()`` real). Si False, busca
        sin filtros (mide retrieval puro).
    entity_extractor : callable, optional
        Funcion ``str -> ExtractedEntities``. Si no se pasa y
        ``use_entity_filters=True``, se construye uno por defecto que carga
        teams/players desde la BD del retriever (no siempre disponible).
        Lo recomendado es pasarlo desde fuera (ya tienes uno en QAEngine).
    """
    if use_entity_filters and entity_extractor is None:
        raise ValueError(
            "use_entity_filters=True requiere pasar entity_extractor "
            "(p.ej. una lambda que use load_teams/load_players + extract_entities)."
        )

    def fn(question: str) -> List[Tuple[str, float]]:
        entities = entity_extractor(question) if use_entity_filters else None
        result = hybrid_retriever.retrieve(question, entities=entities)
        hits = result.hits[:top_k]
        return [(h.chunk_id, h.score) for h in hits]

    return fn


def make_entity_extractor_from_engine(engine) -> Callable[[str], object]:
    """Construye un extractor de entidades a partir de un :class:`QAEngine`.

    Es un helper pensado para usar con :func:`make_hybrid_adapter` sin
    duplicar la logica de carga de teams/players.
    """
    from ..entities import extract_entities
    from ..resources import build_team_aliases, load_players, load_teams

    conn = engine._connect()
    try:
        teams = load_teams(conn)
        players = load_players(conn)
        team_aliases = build_team_aliases(teams)
    finally:
        conn.close()

    def extractor(question: str):
        return extract_entities(question, team_aliases, players)

    return extractor
