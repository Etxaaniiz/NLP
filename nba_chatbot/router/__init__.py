"""Router hibrido: SQL (intents claras) + RAG con LLM (intents abiertas).

El motor existente :class:`nba_chatbot.QAEngine` enruta por reglas:

- Intents claras (``player_stat``, ``game_winner``, ``period_events``,
  ``compare_players``, ``top_scorer_game``, ``recap`` estructurada) ->
  handlers SQL existentes (deterministas, citan ``game_id``).
- Intents abiertas/ambiguas (``semantic_open``, fallback de ``recap``) ->
  caen al \u00edndice sem\u00e1ntico de p\u00e1rrafos.

Este paquete a\u00f1ade un nuevo motor :class:`HybridQAEngine` que:

1. Mantiene exactamente el comportamiento SQL para intents claras.
2. Para abiertas/fallback recupera contexto de **dos colecciones** Chroma
   (stats jugador-partido + play-by-play) usando filtros por entidades.
3. Sintetiza una respuesta natural con un **LLM local** (gratis, sin API).
4. Si no hay LLM, devuelve un listado de evidencia con scores (modo offline).
5. Aplica una pol\u00edtica de abstenci\u00f3n por umbral de score.

API publica
-----------
- :class:`LocalLLM`           wrapper de un modelo Hugging Face
- :class:`LLMConfig`          configuracion del LLM
- :class:`HybridRetriever`    consulta Chroma stats + pbp con filtros por entidades
- :class:`ContextSynthesizer` arma prompt y llama al LLM
- :class:`HybridQAEngine`     motor extendido (drop-in para QAEngine)
- :class:`HybridConfig`       parametros del router (top_k, umbral, etc.)
"""

from .abstention import (
    AbstentionPolicy,
    AbstentionReason,
    DEFAULT_MESSAGES,
)
from .llm import LLMConfig, LocalLLM
from .retriever import HybridRetriever, HybridRetrievalResult
from .synthesizer import ContextSynthesizer, SynthesisResult
from .hybrid import HybridConfig, HybridQAEngine, AnswerResult

__all__ = [
    "AbstentionPolicy",
    "AbstentionReason",
    "DEFAULT_MESSAGES",
    "LLMConfig",
    "LocalLLM",
    "HybridRetriever",
    "HybridRetrievalResult",
    "ContextSynthesizer",
    "SynthesisResult",
    "HybridConfig",
    "HybridQAEngine",
    "AnswerResult",
]
