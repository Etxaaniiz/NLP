"""Indexacion y recuperacion vectorial sobre ChromaDB.

API publica
-----------
- :class:`ChromaConfig`           configuracion (paths, nombres de coleccion, modelo)
- :class:`ChromaIndexer`          encoda chunks y los upserta en Chroma
- :class:`ChromaRetriever`        consultas semanticas con filtros where
- :func:`run_indexing_pipeline`   entrypoint alto nivel (DB SQLite -> Chroma)
- :class:`IndexReport`            resumen del proceso de indexacion
- :class:`RetrievalHit`           resultado tipado de una busqueda
"""

from .chroma import ChromaConfig, ChromaIndexer, ensure_collections
from .retrieval import ChromaRetriever, RetrievalHit
from .pipeline import IndexReport, run_indexing_pipeline

__all__ = [
    "ChromaConfig",
    "ChromaIndexer",
    "ChromaRetriever",
    "RetrievalHit",
    "IndexReport",
    "ensure_collections",
    "run_indexing_pipeline",
]
