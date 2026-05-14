"""Politica de abstencion centralizada para el router hibrido.

Centraliza:
- las **razones** por las que el bot decide no responder o pedir aclaracion,
- los **mensajes** estandar (en castellano) que enviamos al usuario,
- los **umbrales** que disparan cada razon.

El objetivo es que el motor (``HybridQAEngine``), el sintetizador
(``ContextSynthesizer``) y la evaluacion compartan la misma fuente de verdad
para clasificar respuestas.

Uso tipico::

    from nba_chatbot.router import AbstentionPolicy, AbstentionReason
    policy = AbstentionPolicy(abstention_threshold=0.30)
    msg = policy.message(AbstentionReason.LOW_SCORE)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class AbstentionReason(str, Enum):
    """Razones por las que el bot abstiene o pide aclaracion."""

    NONE = "none"
    NO_RETRIEVAL = "no_retrieval"               # 0 hits incluso quitando filtros
    LOW_SCORE = "low_score"                     # top_score < umbral
    EMPTY_AFTER_FILTERS = "empty_after_filters" # hubo que quitar filtros para encontrar algo
    MISSING_INDEX = "missing_index"             # no hay Chroma ni indice legacy
    DEGRADED_NO_LLM = "degraded_no_llm"         # no es abstencion real: solo listing
    AMBIGUOUS_GAME = "ambiguous_game"           # varios partidos casan con la consulta
    AMBIGUOUS_PLAYER = "ambiguous_player"       # varios jugadores casan
    AMBIGUOUS_DATE = "ambiguous_date"           # fecha incompleta / multiples opciones


# Mensajes estandar en castellano.
DEFAULT_MESSAGES: Dict[AbstentionReason, str] = {
    AbstentionReason.NO_RETRIEVAL: (
        "No tengo evidencia suficiente en mis datos para responder."
    ),
    AbstentionReason.LOW_SCORE: (
        "He encontrado algunos pasajes pero ninguno con confianza suficiente "
        "para responder. Reformula la pregunta con mas detalle (equipos, fecha)."
    ),
    AbstentionReason.EMPTY_AFTER_FILTERS: (
        "No he encontrado nada para los equipos o la fecha que indicas; "
        "te muestro lo mas parecido sin esos filtros."
    ),
    AbstentionReason.MISSING_INDEX: (
        "No tengo configurado ningun indice semantico (ni Chroma ni legacy), "
        "no puedo responder a preguntas abiertas en este momento."
    ),
    AbstentionReason.DEGRADED_NO_LLM: (
        "No tengo un LLM cargado; te muestro la evidencia bruta."
    ),
    AbstentionReason.AMBIGUOUS_GAME: (
        "La consulta es ambigua: hay varios partidos compatibles. "
        "Indica la fecha (por ejemplo '1 de marzo de 2026') o usa el formato "
        "'Lakers @ Warriors' para fijar visitante y local."
    ),
    AbstentionReason.AMBIGUOUS_PLAYER: (
        "Tu pregunta menciona varios jugadores, indica el nombre completo "
        "del que quieres consultar."
    ),
    AbstentionReason.AMBIGUOUS_DATE: (
        "La fecha no esta clara. Usa formato 'YYYY-MM-DD' o '1 de marzo de 2026'."
    ),
}


@dataclass
class AbstentionPolicy:
    """Politica configurable de abstencion.

    Parameters
    ----------
    abstention_threshold : float
        Si el ``top_score`` del retrieval es estrictamente menor que este
        umbral, abstenemos. Por defecto 0.25 (cosine similarity en escala 0..1).
    treat_filter_fallback_as_abstention : bool
        Si True, cuando el retriever tuvo que quitar filtros para encontrar
        algo (``fallback_to_unfiltered``), abstenemos en vez de responder con
        evidencia potencialmente irrelevante.
    messages : dict
        Mapeo razon -> mensaje. Se puede sobreescribir parcialmente:
        ``AbstentionPolicy(messages={AbstentionReason.LOW_SCORE: "..."})``.
    """

    abstention_threshold: float = 0.25
    treat_filter_fallback_as_abstention: bool = False
    messages: Dict[AbstentionReason, str] = field(
        default_factory=lambda: dict(DEFAULT_MESSAGES)
    )

    def message(self, reason: AbstentionReason) -> str:
        return self.messages.get(reason, DEFAULT_MESSAGES[AbstentionReason.NO_RETRIEVAL])

    def evaluate_retrieval(
        self,
        *,
        n_hits: int,
        top_score: float,
        fallback_to_unfiltered: bool,
    ) -> Optional[AbstentionReason]:
        """Decide si se abstiene basandose en el resultado del retriever.

        Devuelve ``None`` si NO hay que abstenerse, o la razon concreta si si.
        El orden de chequeo es importante: lo mas grave primero.
        """
        if n_hits == 0:
            return AbstentionReason.NO_RETRIEVAL
        if (
            self.treat_filter_fallback_as_abstention
            and fallback_to_unfiltered
        ):
            return AbstentionReason.EMPTY_AFTER_FILTERS
        if top_score < self.abstention_threshold:
            return AbstentionReason.LOW_SCORE
        return None
