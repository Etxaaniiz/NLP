"""Entrypoint alto nivel: SQLite -> chunks -> Chroma."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from ..chunks import (
    SOURCE_PLAYER_BOXSCORES,
    SOURCE_PLAY_BY_PLAY,
    iter_pbp_chunks,
    iter_stats_chunks,
)
from .chroma import ChromaConfig, ChromaIndexer


@dataclass
class IndexReport:
    persist_dir: Path
    stats_collection: str
    pbp_collection: str
    stats_indexed: int
    pbp_indexed: int
    counts_after: dict
    elapsed_seconds: float

    def __str__(self) -> str:
        return (
            f"IndexReport(\n"
            f"  persist_dir={self.persist_dir}\n"
            f"  stats_collection={self.stats_collection!r} -> {self.stats_indexed} chunks\n"
            f"  pbp_collection={self.pbp_collection!r} -> {self.pbp_indexed} chunks\n"
            f"  counts_after={self.counts_after}\n"
            f"  elapsed_seconds={self.elapsed_seconds:.2f}\n"
            f")"
        )


def run_indexing_pipeline(
    db_path: Union[str, Path],
    config: Optional[ChromaConfig] = None,
    *,
    embedding_model: Optional[Any] = None,
    pbp_keep_event_groups: Optional[Iterable[str]] = None,
    pbp_keep_all: bool = False,
    pbp_limit: Optional[int] = None,
    stats_limit: Optional[int] = None,
    reset: bool = False,
    progress: bool = True,
) -> IndexReport:
    """Construye los chunks desde SQLite e indexa todo en ChromaDB.

    Parameters
    ----------
    db_path : str | Path
        SQLite construido por la celda 12 del notebook (con columnas
        ``+/-`` y ``TO`` ya renombradas a ``plus_minus``/``turnovers``).
    config : ChromaConfig, optional
        Configuracion de Chroma. Por defecto usa ``ChromaConfig()``.
    embedding_model : Any, optional
        ``SentenceTransformer`` ya cargado. Si es None se carga el modelo
        especificado en ``config.embedding_model_name``.
    pbp_keep_event_groups : iterable[str], optional
        Lista blanca de ``event_group`` a indexar. Por defecto se aplica
        ``DEFAULT_KEEP_EVENT_GROUPS`` del paso 2.
    pbp_keep_all : bool
        Si True, indexa TODO PBP (>444k chunks). Solo recomendable en GPU.
    pbp_limit, stats_limit : int, optional
        Limita las consultas SQL para pruebas rapidas.
    reset : bool
        Si True, vacia las colecciones antes de indexar.
    progress : bool
        Imprime resumen por batch.
    """
    config = config or ChromaConfig()
    db_path = str(db_path)
    started = time.time()

    indexer = ChromaIndexer(config=config, embedding_model=embedding_model)

    conn = sqlite3.connect(db_path)
    try:
        if progress:
            print(f"[pipeline] indexando STATS desde {db_path}...")
        n_stats = indexer.index_chunks(
            iter_stats_chunks(conn, limit=stats_limit, validate=False),
            source_table=SOURCE_PLAYER_BOXSCORES,
            reset=reset,
            progress=progress,
        )

        if progress:
            print(f"[pipeline] indexando PBP desde {db_path}...")
        n_pbp = indexer.index_chunks(
            iter_pbp_chunks(
                conn,
                keep_event_groups=pbp_keep_event_groups,
                keep_all=pbp_keep_all,
                limit=pbp_limit,
                validate=False,
            ),
            source_table=SOURCE_PLAY_BY_PLAY,
            reset=reset,
            progress=progress,
        )
    finally:
        conn.close()

    elapsed = time.time() - started
    return IndexReport(
        persist_dir=Path(config.persist_dir),
        stats_collection=config.stats_collection,
        pbp_collection=config.pbp_collection,
        stats_indexed=n_stats,
        pbp_indexed=n_pbp,
        counts_after=indexer.counts(),
        elapsed_seconds=elapsed,
    )
