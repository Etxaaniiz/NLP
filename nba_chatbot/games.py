"""Resolucion de partidos a partir de matchup, fecha y/o jugador."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import List, Optional

from .entities import MatchupInfo, PlayerEntry


def list_candidate_games(
    conn: sqlite3.Connection,
    matchup_info: Optional[MatchupInfo] = None,
    date_str: Optional[str] = None,
    player: Optional[PlayerEntry] = None,
) -> list:
    conn.row_factory = sqlite3.Row

    if matchup_info and matchup_info.explicit_home_away:
        query = """
            SELECT *
            FROM games
            WHERE home_team = ? AND away_team = ?
        """
        params: list = [matchup_info.home_team, matchup_info.away_team]
        if date_str:
            query += " AND game_date = ?"
            params.append(date_str)
        query += " ORDER BY date_utc DESC"
        return conn.execute(query, params).fetchall()

    if matchup_info and len(matchup_info.teams) >= 2:
        query = """
            SELECT *
            FROM games
            WHERE (
                (home_team = ? AND away_team = ?)
                OR
                (home_team = ? AND away_team = ?)
            )
        """
        params = [
            matchup_info.teams[0], matchup_info.teams[1],
            matchup_info.teams[1], matchup_info.teams[0],
        ]
        if date_str:
            query += " AND game_date = ?"
            params.append(date_str)
        query += " ORDER BY date_utc DESC"
        return conn.execute(query, params).fetchall()

    if matchup_info and len(matchup_info.teams) == 1:
        query = """
            SELECT *
            FROM games
            WHERE home_team = ? OR away_team = ?
        """
        params = [matchup_info.teams[0], matchup_info.teams[0]]
        if date_str:
            query += " AND game_date = ?"
            params.append(date_str)
        query += " ORDER BY date_utc DESC"
        return conn.execute(query, params).fetchall()

    if player:
        query = """
            SELECT g.*
            FROM player_boxscores pb
            JOIN games g ON pb.game_id = g.game_id
            WHERE pb.athlete_id = ?
        """
        params = [player.athlete_id]
        if date_str:
            query += " AND g.game_date = ?"
            params.append(date_str)
        query += " ORDER BY g.date_utc DESC"
        return conn.execute(query, params).fetchall()

    return []


def format_ambiguous_games(rows: list, prefix: str) -> Optional[str]:
    if not rows:
        return None
    lines = [prefix, "He encontrado varios partidos posibles:"]
    for r in rows[:5]:
        lines.append(
            f"- {r['game_date']}: {r['away_team']} @ {r['home_team']} "
            f"(game_id={r['game_id']})"
        )
    lines.append(
        "Indica la fecha o especifica mejor la local\u00eda con un formato "
        "como 'Lakers @ Warriors'."
    )
    return "\n".join(lines)


@dataclass
class GameAmbiguity:
    """Representacion estructurada de una resolucion de partido ambigua.

    Pensado para que el ``HybridQAEngine`` pueda devolver candidatos al usuario
    como opciones de aclaracion (UI), no solo un texto.
    """

    kind: str            # 'explicit_home_away_no_date' | 'matchup_no_date' | 'single_team_no_date' | 'generic'
    message: str         # texto formateado listo para mostrar
    candidates: List[dict] = field(default_factory=list)
    # ej. [{'game_id': 401810721, 'game_date': '2026-03-01',
    #       'home_team': 'Golden State Warriors', 'away_team': 'Los Angeles Lakers'}, ...]


def _serialize_candidate(row, max_n: int = 5) -> dict:
    return {
        "game_id": row["game_id"],
        "game_date": row["game_date"],
        "home_team": row["home_team"],
        "away_team": row["away_team"],
    }


@dataclass
class GameResolution:
    """Resultado estructurado de :func:`resolve_game_structured`."""

    game: Optional[object] = None        # sqlite3.Row del partido si se resuelve unico
    ambiguity: Optional[GameAmbiguity] = None  # info estructurada si es ambiguo


def resolve_game_structured(
    conn: sqlite3.Connection,
    matchup_info: Optional[MatchupInfo] = None,
    date_str: Optional[str] = None,
    player: Optional[PlayerEntry] = None,
    max_candidates: int = 5,
) -> GameResolution:
    """Igual que :func:`resolve_game` pero devuelve info estructurada.

    Permite al consumidor (router hibrido, UI) listar los candidatos como
    opciones, no solo recibir un mensaje plano.
    """
    rows = list_candidate_games(
        conn,
        matchup_info=matchup_info,
        date_str=date_str,
        player=player,
    )

    if not rows:
        return GameResolution(game=None, ambiguity=None)

    if len(rows) == 1:
        return GameResolution(game=rows[0], ambiguity=None)

    candidates = [_serialize_candidate(r) for r in rows[:max_candidates]]

    if matchup_info and matchup_info.explicit_home_away and not date_str:
        msg = format_ambiguous_games(
            rows,
            "La consulta es ambigua porque existen varios partidos con esa misma "
            "combinaci\u00f3n de visitante y local.",
        )
        return GameResolution(
            game=None,
            ambiguity=GameAmbiguity(
                kind="explicit_home_away_no_date",
                message=msg,
                candidates=candidates,
            ),
        )

    if (
        matchup_info
        and len(matchup_info.teams) >= 2
        and not date_str
        and not matchup_info.explicit_home_away
    ):
        msg = format_ambiguous_games(
            rows,
            "La consulta es ambigua porque esos equipos jugaron varias veces entre s\u00ed.",
        )
        return GameResolution(
            game=None,
            ambiguity=GameAmbiguity(
                kind="matchup_no_date",
                message=msg,
                candidates=candidates,
            ),
        )

    if matchup_info and len(matchup_info.teams) == 1 and not date_str:
        msg = format_ambiguous_games(
            rows,
            "He encontrado varios partidos para ese equipo.",
        )
        return GameResolution(
            game=None,
            ambiguity=GameAmbiguity(
                kind="single_team_no_date",
                message=msg,
                candidates=candidates,
            ),
        )

    # Caso heuristico: hay varios pero no encajan en patrones tipicos -> tomamos el mas reciente
    return GameResolution(game=rows[0], ambiguity=None)


def resolve_game(
    conn: sqlite3.Connection,
    matchup_info: Optional[MatchupInfo] = None,
    date_str: Optional[str] = None,
    player: Optional[PlayerEntry] = None,
):
    """API tradicional (mantiene retro-compat con los handlers SQL).

    Devuelve ``(game, ambiguity_message_or_None)``. Internamente delega en
    :func:`resolve_game_structured`.
    """
    res = resolve_game_structured(conn, matchup_info, date_str, player)
    if res.ambiguity is not None:
        return None, res.ambiguity.message
    return res.game, None
