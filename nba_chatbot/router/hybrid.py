"""HybridQAEngine: extiende QAEngine para enrutar abiertas a RAG + LLM
y aplicar una politica de abstencion centralizada.

- Intents claras (player_stat, game_winner, period_events, compare_players,
  top_scorer_game, recap con match estructurado): handlers SQL existentes.
  Si la resolucion del partido es ambigua, devuelve un AnswerResult con
  ``abstention_reason='ambiguous_game'`` y los candidatos en
  ``clarification_candidates``.
- recap con fallback / semantic_open: retrieval hibrido (Chroma stats + pbp)
  + sintetizador (LLM o listing). Aplica la politica de abstencion.

Devuelve un :class:`AnswerResult` con metadatos del proceso para depurar y
para que la evaluacion pueda categorizar la respuesta correctamente.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

from .. import answers
from ..engine import QAEngine
from ..entities import ExtractedEntities, extract_entities
from ..games import GameResolution, resolve_game_structured
from ..intents import detect_intent
from ..resources import build_team_aliases, load_players, load_teams
from ..semantic import SemanticIndex
from .abstention import AbstentionPolicy, AbstentionReason
from .retriever import HybridRetrievalResult, HybridRetriever
from .synthesizer import ContextSynthesizer, SynthesisResult


# Intents cuyo handler SQL requiere resolver un unico partido. Para estas
# intentamos detectar la ambiguedad ANTES de llamar al handler.
_INTENTS_REQUIRING_GAME = {
    "game_winner",
    "period_events",
    "top_scorer_game",
    "recap",
}


@dataclass
class HybridConfig:
    """Parametros del router hibrido."""

    use_legacy_semantic_when_no_chroma: bool = True


@dataclass
class AnswerResult:
    """Respuesta enriquecida con metadatos del routing y la evidencia."""

    answer: str
    strategy: str
    # 'sql_player_stat' | 'sql_game_winner' | 'sql_period_events' |
    # 'sql_compare_players' | 'sql_top_scorer_game' | 'sql_recap' |
    # 'rag_llm' | 'rag_listing' | 'abstention' | 'ambiguity_clarification' |
    # 'legacy_semantic' | 'missing_index'
    intent: str
    used_llm: bool = False
    abstained: bool = False
    abstention_reason: AbstentionReason = AbstentionReason.NONE
    top_score: float = 0.0
    evidence_chunk_ids: List[str] = field(default_factory=list)
    used_filters: Optional[dict] = None
    fallback_to_unfiltered: bool = False
    clarification_candidates: List[dict] = field(default_factory=list)

    def __str__(self) -> str:
        return self.answer


class HybridQAEngine(QAEngine):
    """Drop-in replacement de :class:`QAEngine` con RAG + LLM y politica de abstencion.

    Si ``hybrid_retriever`` o ``synthesizer`` son None, las preguntas abiertas
    caen al ``SemanticIndex`` legacy (si existe) o devuelven una abstencion
    por ``MISSING_INDEX``.
    """

    def __init__(
        self,
        db_path: Union[str, Path],
        semantic_index: Optional[SemanticIndex] = None,
        *,
        hybrid_retriever: Optional[HybridRetriever] = None,
        synthesizer: Optional[ContextSynthesizer] = None,
        hybrid_config: Optional[HybridConfig] = None,
        abstention_policy: Optional[AbstentionPolicy] = None,
    ):
        super().__init__(db_path=db_path, semantic_index=semantic_index)
        self.hybrid_retriever = hybrid_retriever
        self.synthesizer = synthesizer
        self.hybrid_config = hybrid_config or HybridConfig()
        # Politica del motor para casos NO-retrieval (ambiguedades).
        # El sintetizador tiene su propia copia para casos de retrieval.
        self.abstention_policy = (
            abstention_policy
            or (synthesizer.policy if synthesizer is not None else AbstentionPolicy())
        )

    # ------------------------------------------------------------------
    # API enriquecida
    # ------------------------------------------------------------------
    def answer_detailed(self, question: str) -> AnswerResult:
        """Como :meth:`answer` pero devuelve un :class:`AnswerResult`."""
        conn = self._connect()
        try:
            teams = load_teams(conn)
            players = load_players(conn)
            team_aliases = build_team_aliases(teams)
            entities = extract_entities(question, team_aliases, players)
            intent = detect_intent(question)

            # ---- 1) Ambiguedad de partido (intents que requieren un solo partido)
            if intent in _INTENTS_REQUIRING_GAME:
                player = entities.players[0] if entities.players else None
                resolution = resolve_game_structured(
                    conn,
                    matchup_info=entities.matchup_info,
                    date_str=entities.date_str,
                    player=player,
                )
                if resolution.ambiguity is not None:
                    return self._make_ambiguity_result(
                        intent=intent,
                        resolution=resolution,
                    )

            # ---- 2) Intents claras: SQL determinista ----
            if intent == "player_stat":
                return AnswerResult(
                    answer=answers.answer_player_stat(conn, question, entities),
                    strategy="sql_player_stat",
                    intent=intent,
                )
            if intent == "game_winner":
                return AnswerResult(
                    answer=answers.answer_game_winner(conn, entities),
                    strategy="sql_game_winner",
                    intent=intent,
                )
            if intent == "period_events":
                return AnswerResult(
                    answer=answers.answer_period_events(conn, question, entities),
                    strategy="sql_period_events",
                    intent=intent,
                )
            if intent == "compare_players":
                return AnswerResult(
                    answer=answers.answer_compare_players(conn, question, entities),
                    strategy="sql_compare_players",
                    intent=intent,
                )
            if intent == "top_scorer_game":
                return AnswerResult(
                    answer=answers.answer_top_scorer_game(conn, entities),
                    strategy="sql_top_scorer_game",
                    intent=intent,
                )
            if intent == "recap":
                structured = answers.answer_recap_structured(conn, entities)
                if structured is not None:
                    return AnswerResult(
                        answer=structured,
                        strategy="sql_recap",
                        intent=intent,
                    )
                # cae a RAG abajo
                return self._answer_rag(question, entities, intent="recap")

            # ---- 3) Intent abierta ----
            return self._answer_rag(question, entities, intent=intent)
        finally:
            conn.close()

    # Sobrescribimos answer() para preservar la API del padre
    def answer(self, question: str) -> str:  # type: ignore[override]
        return self.answer_detailed(question).answer

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------
    def _make_ambiguity_result(
        self,
        *,
        intent: str,
        resolution: GameResolution,
    ) -> AnswerResult:
        amb = resolution.ambiguity
        # Mensaje detallado de games.format_ambiguous_games (con candidatos)
        # mas el mensaje generico de la politica al final.
        generic = self.abstention_policy.message(AbstentionReason.AMBIGUOUS_GAME)
        full_message = f"{amb.message}\n\n{generic}"
        return AnswerResult(
            answer=full_message,
            strategy="ambiguity_clarification",
            intent=intent,
            abstained=True,
            abstention_reason=AbstentionReason.AMBIGUOUS_GAME,
            clarification_candidates=amb.candidates,
        )

    def _answer_rag(
        self,
        question: str,
        entities: ExtractedEntities,
        *,
        intent: str,
    ) -> AnswerResult:
        # Si no hay router hibrido configurado: legacy o missing_index
        if self.hybrid_retriever is None or self.synthesizer is None:
            if (
                self.hybrid_config.use_legacy_semantic_when_no_chroma
                and self.semantic_index is not None
            ):
                return AnswerResult(
                    answer=answers.answer_semantic_recap(
                        question, entities, self.semantic_index
                    ),
                    strategy="legacy_semantic",
                    intent=intent,
                )
            return AnswerResult(
                answer=self.abstention_policy.message(AbstentionReason.MISSING_INDEX),
                strategy="missing_index",
                intent=intent,
                abstained=True,
                abstention_reason=AbstentionReason.MISSING_INDEX,
            )

        retrieval: HybridRetrievalResult = self.hybrid_retriever.retrieve(
            question, entities=entities
        )
        synth: SynthesisResult = self.synthesizer.synthesize(question, retrieval)

        if synth.abstained:
            strategy = "abstention"
        elif synth.used_llm:
            strategy = "rag_llm"
        else:
            strategy = "rag_listing"

        return AnswerResult(
            answer=synth.answer,
            strategy=strategy,
            intent=intent,
            used_llm=synth.used_llm,
            abstained=synth.abstained,
            abstention_reason=synth.abstention_reason,
            top_score=synth.top_score,
            evidence_chunk_ids=synth.evidence_chunk_ids,
            used_filters=retrieval.used_filters,
            fallback_to_unfiltered=retrieval.fallback_to_unfiltered,
        )
