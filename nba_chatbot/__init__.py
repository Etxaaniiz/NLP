"""nba_chatbot

Motor QA hibrido (SQL + recuperacion semantica) extraido del notebook
``Hito2_proyecto_mejorado.ipynb``.

API publica
-----------
- :class:`QAEngine`               motor principal orientado a objetos
- :class:`SemanticIndex`          envoltura del indice de embeddings
- :func:`answer_question`         wrapper retro-compatible con el notebook
- :func:`register_default_engine` registra un engine global para los wrappers
- :func:`evaluate_dataset`        evaluacion del motor sobre un DataFrame

Este paquete es un *refactor puro* del codigo del notebook: el comportamiento
esperado para cada pregunta es identico. Los unicos cambios son cosmeticos
(eliminacion de imports duplicados, agrupacion en modulos y paso explicito
del indice semantico al motor en lugar de usar variables globales).
"""

from .engine import (
    QAEngine,
    answer_question,
    register_default_engine,
    get_default_engine,
)
from .semantic import SemanticIndex
from .evaluation import evaluate_dataset, grade_answer
from .chunks import (
    Chunk,
    ChunkMetadata,
    iter_stats_chunks,
    iter_pbp_chunks,
    write_jsonl,
    read_jsonl,
    stats_chunk_id,
    pbp_chunk_id,
    recap_chunk_id,
    validate_chunk,
)

# La indexacion en ChromaDB y el router hibrido se importan de forma perezosa:
# el paquete sigue funcionando aunque chromadb/transformers no esten instalados.
# Para usar las clases:
#   from nba_chatbot.indexing import ChromaConfig, ChromaIndexer, ChromaRetriever
#   from nba_chatbot.router import LocalLLM, HybridQAEngine, HybridRetriever, ContextSynthesizer

__all__ = [
    "QAEngine",
    "SemanticIndex",
    "answer_question",
    "register_default_engine",
    "get_default_engine",
    "evaluate_dataset",
    "grade_answer",
    "Chunk",
    "ChunkMetadata",
    "iter_stats_chunks",
    "iter_pbp_chunks",
    "write_jsonl",
    "read_jsonl",
    "stats_chunk_id",
    "pbp_chunk_id",
    "recap_chunk_id",
    "validate_chunk",
]
