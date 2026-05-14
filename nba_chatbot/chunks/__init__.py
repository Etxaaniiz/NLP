"""Contrato de datos de los chunks usados por el motor RAG.

Modulos:
- ``spec``        : ``Chunk``, ``ChunkMetadata``, IDs deterministas, ``validate``
- ``stats``       : ``iter_stats_chunks`` (1 chunk por jugador-partido)
- ``pbp``         : ``iter_pbp_chunks`` (1 chunk por evento, filtrable)
- ``persistence`` : ``write_jsonl`` / ``read_jsonl`` para volcar/leer chunks

Las cr\u00f3nicas (``recap_paragraphs``) ya tienen su propio \u00edndice (el que usa
``SemanticIndex``); se reservar\u00e1 el ``source_table='recap_paragraphs'`` para
una futura unificaci\u00f3n, pero no hay generador en este paso.
"""

from .spec import (
    Chunk,
    ChunkMetadata,
    SOURCE_PLAYER_BOXSCORES,
    SOURCE_PLAY_BY_PLAY,
    SOURCE_RECAP_PARAGRAPHS,
    stats_chunk_id,
    pbp_chunk_id,
    recap_chunk_id,
    validate_chunk,
)
from .stats import iter_stats_chunks, render_stats_text
from .pbp import iter_pbp_chunks, render_pbp_text, DEFAULT_KEEP_EVENT_GROUPS
from .persistence import write_jsonl, read_jsonl, count_jsonl

__all__ = [
    "Chunk",
    "ChunkMetadata",
    "SOURCE_PLAYER_BOXSCORES",
    "SOURCE_PLAY_BY_PLAY",
    "SOURCE_RECAP_PARAGRAPHS",
    "stats_chunk_id",
    "pbp_chunk_id",
    "recap_chunk_id",
    "validate_chunk",
    "iter_stats_chunks",
    "render_stats_text",
    "iter_pbp_chunks",
    "render_pbp_text",
    "DEFAULT_KEEP_EVENT_GROUPS",
    "write_jsonl",
    "read_jsonl",
    "count_jsonl",
]
