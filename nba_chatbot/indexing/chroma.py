"""ChromaConfig + ChromaIndexer.

- ``chromadb`` y ``sentence_transformers`` se importan de forma perezosa para
  que ``import nba_chatbot`` siga funcionando aunque no esten instalados.
- Dos colecciones: ``nba_stats`` (1 chunk por jugador-partido) y ``nba_pbp``
  (1 chunk por evento). Es la separacion mas limpia para filtros y permite
  consultarlas en paralelo desde el retriever.
- Idempotencia: usamos ``upsert`` con los ``chunk_id`` deterministas del paso 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Optional, Sequence

from ..chunks.spec import (
    Chunk,
    SOURCE_PLAY_BY_PLAY,
    SOURCE_PLAYER_BOXSCORES,
)


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass
class ChromaConfig:
    """Parametros de la indexacion en Chroma.

    Notas
    -----
    - ``persist_dir``: directorio donde Chroma guarda sus archivos. Persistente
      entre reinicios. Recomendado: ``Path.cwd() / "chroma_db"``. En Colab es
      efimero salvo que apuntes a Google Drive (ver ``nba_chatbot.colab``).
    - ``embedding_batch_size``: tamano de batch para ``SentenceTransformer.encode``.
      Si ``device`` es ``cuda`` y este valor es el de por defecto (64), el
      indexer lo subira automaticamente a 128 (m\u00e1s throughput en T4).
    - ``upsert_batch_size``: tamano de cada llamada ``collection.upsert``.
    - ``device``: ``None`` autodetecta (cuda si disponible, cpu si no).
      Forzar ``"cpu"`` puede ser util para depurar sin tocar la GPU.
    """

    persist_dir: Path = field(default_factory=lambda: Path.cwd() / "chroma_db")
    stats_collection: str = "nba_stats"
    pbp_collection: str = "nba_pbp"
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
    embedding_batch_size: int = 64
    upsert_batch_size: int = 500
    distance_metric: str = "cosine"  # cosine | l2 | ip
    device: Optional[str] = None  # None = autodetect (cuda | cpu | mps)


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------
def _import_chromadb():
    try:
        import chromadb  # type: ignore
        from chromadb.config import Settings  # type: ignore
    except ImportError as e:
        raise ImportError(
            "chromadb no esta instalado. Instala con: pip install chromadb"
        ) from e
    return chromadb, Settings


def _import_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as e:
        raise ImportError(
            "sentence-transformers no esta instalado. Instala con: "
            "pip install sentence-transformers"
        ) from e
    return SentenceTransformer


def _resolve_device(requested: Optional[str]) -> str:
    """Devuelve el device efectivo. Si ``requested`` es None, autodetecta."""
    if requested:
        return requested
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _maybe_boost_batch_size(config: ChromaConfig, device: str) -> int:
    """En GPU sube el batch por defecto (64 -> 128). Si el usuario lo cambio, respeta."""
    if device == "cuda" and config.embedding_batch_size == 64:
        return 128
    return config.embedding_batch_size


def _build_client(config: ChromaConfig):
    chromadb, Settings = _import_chromadb()
    config.persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(config.persist_dir),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def _collection_metadata(config: ChromaConfig, source_table: str) -> dict:
    return {
        "source_table": source_table,
        "embedding_model": config.embedding_model_name,
        "hnsw:space": config.distance_metric,
    }


def ensure_collections(config: ChromaConfig):
    """Crea (o reabre) las dos colecciones; devuelve ``(stats_col, pbp_col)``.

    Util como utilidad rapida si solo necesitas las referencias de Chroma sin
    construir un :class:`ChromaIndexer` (p. ej. desde tests).
    """
    client = _build_client(config)
    stats_col = client.get_or_create_collection(
        name=config.stats_collection,
        metadata=_collection_metadata(config, SOURCE_PLAYER_BOXSCORES),
    )
    pbp_col = client.get_or_create_collection(
        name=config.pbp_collection,
        metadata=_collection_metadata(config, SOURCE_PLAY_BY_PLAY),
    )
    return stats_col, pbp_col


def _batched(iterable: Iterable[Chunk], n: int) -> Iterator[List[Chunk]]:
    batch: List[Chunk] = []
    for x in iterable:
        batch.append(x)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


# ---------------------------------------------------------------------------
# Indexer
# ---------------------------------------------------------------------------
class ChromaIndexer:
    """Encoda chunks y los upserta en una de las dos colecciones de Chroma.

    Reutiliza el mismo ``SentenceTransformer`` que el ``SemanticIndex`` actual
    (modelo multilingue MiniLM L12) para que las distancias sean comparables.

    Uso tipico:
        >>> idx = ChromaIndexer(ChromaConfig())
        >>> n = idx.index_chunks(iter_stats_chunks(conn), source_table="player_boxscores")

    Pasar ``embedding_model`` ya cargado evita recargarlo (util desde el
    notebook donde ya existe ``embedding_model``).
    """

    def __init__(
        self,
        config: ChromaConfig,
        embedding_model: Optional[Any] = None,
    ):
        self.config = config
        self.client = _build_client(config)
        self._stats_col = self.client.get_or_create_collection(
            name=config.stats_collection,
            metadata=_collection_metadata(config, SOURCE_PLAYER_BOXSCORES),
        )
        self._pbp_col = self.client.get_or_create_collection(
            name=config.pbp_collection,
            metadata=_collection_metadata(config, SOURCE_PLAY_BY_PLAY),
        )
        self.device = _resolve_device(config.device)
        self.effective_batch_size = _maybe_boost_batch_size(config, self.device)

        if embedding_model is None:
            ST = _import_sentence_transformer()
            embedding_model = ST(config.embedding_model_name, device=self.device)
        self.embedding_model = embedding_model
        print(
            f"[ChromaIndexer] device={self.device} "
            f"embedding_batch_size={self.effective_batch_size} "
            f"persist_dir={config.persist_dir}"
        )

    # -- helpers -----------------------------------------------------------
    def _collection_for(self, source_table: str):
        if source_table == SOURCE_PLAYER_BOXSCORES:
            return self._stats_col
        if source_table == SOURCE_PLAY_BY_PLAY:
            return self._pbp_col
        raise ValueError(
            f"source_table no soportado para Chroma: {source_table!r}"
        )

    def reset(self, source_table: Optional[str] = None) -> None:
        """Borra el contenido de una coleccion (o de ambas si ``source_table=None``)."""
        if source_table is None:
            for col_name in (self.config.stats_collection, self.config.pbp_collection):
                self.client.delete_collection(name=col_name)
            self._stats_col = self.client.get_or_create_collection(
                name=self.config.stats_collection,
                metadata=_collection_metadata(self.config, SOURCE_PLAYER_BOXSCORES),
            )
            self._pbp_col = self.client.get_or_create_collection(
                name=self.config.pbp_collection,
                metadata=_collection_metadata(self.config, SOURCE_PLAY_BY_PLAY),
            )
            return
        col = self._collection_for(source_table)
        self.client.delete_collection(name=col.name)
        new_col = self.client.get_or_create_collection(
            name=col.name,
            metadata=_collection_metadata(self.config, source_table),
        )
        if source_table == SOURCE_PLAYER_BOXSCORES:
            self._stats_col = new_col
        else:
            self._pbp_col = new_col

    def counts(self) -> dict:
        return {
            self.config.stats_collection: self._stats_col.count(),
            self.config.pbp_collection: self._pbp_col.count(),
        }

    # -- core --------------------------------------------------------------
    def _encode(self, texts: Sequence[str]):
        return self.embedding_model.encode(
            list(texts),
            batch_size=self.effective_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def index_chunks(
        self,
        chunks: Iterable[Chunk],
        *,
        source_table: str,
        reset: bool = False,
        progress: bool = True,
    ) -> int:
        """Encoda y upserta. Devuelve el total upserteado.

        - ``reset=True`` vacia la coleccion antes de indexar (no idempotente).
        - ``progress=True`` imprime una linea por cada batch upserteado.
        """
        if reset:
            self.reset(source_table)
        col = self._collection_for(source_table)

        total = 0
        for batch in _batched(chunks, self.config.upsert_batch_size):
            ids = [c.chunk_id for c in batch]
            docs = [c.text for c in batch]
            metas = [c.to_dict()["metadata"] for c in batch]
            embeddings = self._encode(docs).tolist()
            col.upsert(
                ids=ids,
                documents=docs,
                embeddings=embeddings,
                metadatas=metas,
            )
            total += len(batch)
            if progress:
                print(
                    f"[{source_table}] upserted {total} chunks "
                    f"(coleccion size={col.count()})"
                )
        return total
