"""Punto de entrada del motor QA: clase ``QAEngine`` + wrappers de compatibilidad."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional, Union

from . import answers
from .entities import ExtractedEntities, extract_entities
from .intents import detect_intent
from .resources import build_team_aliases, load_players, load_teams
from .semantic import SemanticIndex


class QAEngine:
    """Motor QA hibrido (SQL + indice semantico opcional).

    Parameters
    ----------
    db_path : str | pathlib.Path
        Ruta al fichero SQLite (``nba_cleaned_v3.db``).
    semantic_index : SemanticIndex, optional
        Indice de embeddings de parrafos. Si es ``None`` las preguntas
        narrativas reciben un mensaje informativo en vez de invocar al modelo.
    """

    def __init__(
        self,
        db_path: Union[str, Path],
        semantic_index: Optional[SemanticIndex] = None,
    ):
        self.db_path = str(db_path)
        self.semantic_index = semantic_index

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def extract_entities(self, question: str) -> ExtractedEntities:
        """Util publico: devuelve las entidades detectadas para depurar."""
        conn = self._connect()
        try:
            teams = load_teams(conn)
            players = load_players(conn)
            team_aliases = build_team_aliases(teams)
            return extract_entities(question, team_aliases, players)
        finally:
            conn.close()

    def answer(self, question: str) -> str:
        """Misma logica que la antigua funcion ``answer_question`` del notebook."""
        conn = self._connect()
        try:
            teams = load_teams(conn)
            players = load_players(conn)
            team_aliases = build_team_aliases(teams)
            entities = extract_entities(question, team_aliases, players)
            intent = detect_intent(question)

            if intent == "player_stat":
                return answers.answer_player_stat(conn, question, entities)
            if intent == "game_winner":
                return answers.answer_game_winner(conn, entities)
            if intent == "period_events":
                return answers.answer_period_events(conn, question, entities)
            if intent == "recap":
                structured = answers.answer_recap_structured(conn, entities)
                if structured is not None:
                    return structured
                return answers.answer_semantic_recap(question, entities, self.semantic_index)
            if intent == "compare_players":
                return answers.answer_compare_players(conn, question, entities)
            if intent == "top_scorer_game":
                return answers.answer_top_scorer_game(conn, entities)

            return answers.answer_semantic_recap(question, entities, self.semantic_index)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Compatibilidad con las celdas existentes del notebook
# ---------------------------------------------------------------------------
_DEFAULT_ENGINE: Optional[QAEngine] = None


def register_default_engine(engine: QAEngine) -> None:
    """Registra el engine que usaran ``answer_question`` y otros wrappers."""
    global _DEFAULT_ENGINE
    _DEFAULT_ENGINE = engine


def get_default_engine() -> Optional[QAEngine]:
    return _DEFAULT_ENGINE


def answer_question(db_path: Union[str, Path], question: str) -> str:
    """Wrapper retro-compatible con la API antigua del notebook.

    - Si hay un engine registrado con ``register_default_engine`` y su
      ``db_path`` coincide, lo reutiliza (asi se conserva el indice
      semantico ya cargado).
    - En caso contrario crea un engine sin indice semantico (las preguntas
      narrativas devolveran el mensaje informativo correspondiente).
    """
    db_path = str(db_path)
    engine = _DEFAULT_ENGINE
    if engine is None or engine.db_path != db_path:
        engine = QAEngine(db_path=db_path, semantic_index=None)
    return engine.answer(question)
