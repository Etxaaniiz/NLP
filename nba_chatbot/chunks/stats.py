"""Generador de chunks de stats jugador-partido (1 chunk por jugador-partido).

Une ``player_boxscores`` con ``games`` para tener fecha y home/away en metadata.
Lee de la BD SQLite ya construida por la celda 12 del notebook (es decir, con
las columnas ``+/-`` y ``TO`` ya renombradas a ``plus_minus`` y ``turnovers``).
"""

from __future__ import annotations

import sqlite3
from typing import Iterable, Optional

from .spec import (
    Chunk,
    ChunkMetadata,
    SOURCE_PLAYER_BOXSCORES,
    stats_chunk_id,
    validate_chunk,
)


_STATS_QUERY = """
SELECT
    pb.game_id,
    pb.game_date_time,
    pb.season,
    pb.season_type,
    pb.team_display_name,
    pb.team_abbreviation,
    pb.opponent_team_name,
    pb.opponent_team_abbreviation,
    pb.home_away,
    pb.team_score,
    pb.opponent_team_score,
    pb.team_winner,
    pb.athlete_id,
    pb.athlete_display_name,
    pb.athlete_position_name,
    pb.starter,
    pb.minutes_played,
    pb.PTS, pb.REB, pb.AST, pb.STL, pb.BLK,
    pb.OREB, pb.DREB, pb.PF, pb.turnovers, pb.plus_minus,
    pb.fg_made, pb.fg_attempted,
    pb.three_pt_made, pb.three_pt_attempted,
    pb.ft_made, pb.ft_attempted,
    g.game_date,
    g.home_team,
    g.away_team
FROM player_boxscores pb
JOIN games g ON pb.game_id = g.game_id
WHERE pb.played = 1
ORDER BY pb.game_id, pb.athlete_id
"""


def _safe_pct(made, attempted) -> float:
    try:
        if attempted and attempted > 0:
            return round(100.0 * made / attempted, 1)
    except TypeError:
        pass
    return 0.0


def _yes_no(value) -> str:
    return "si" if bool(value) else "no"


def _result_word(team_winner) -> str:
    return "victoria" if bool(team_winner) else "derrota"


def render_stats_text(row) -> str:
    """Plantilla ES rica para una fila de player_boxscores + games.

    El texto cubre identidad, contexto del partido y todas las stats principales,
    de forma que las preguntas en lenguaje natural ('rebotes ofensivos',
    'porcentaje de triples', 'plus/minus', 'titular', etc.) tengan match.
    """
    fg_pct = _safe_pct(row["fg_made"], row["fg_attempted"])
    p3_pct = _safe_pct(row["three_pt_made"], row["three_pt_attempted"])
    ft_pct = _safe_pct(row["ft_made"], row["ft_attempted"])

    visit_local = "como local" if row["home_away"] == "home" else "como visitante"

    return (
        f"{row['athlete_display_name']} ({row['athlete_position_name']}, "
        f"titular: {_yes_no(row['starter'])}) jug\u00f3 con {row['team_display_name']} "
        f"({row['team_abbreviation']}) {visit_local} contra {row['opponent_team_name']} "
        f"({row['opponent_team_abbreviation']}) el {row['game_date']}. "
        f"Resultado: {row['team_score']}-{row['opponent_team_score']} "
        f"({_result_word(row['team_winner'])}). "
        f"Estad\u00edsticas: {row['PTS']} puntos, {row['REB']} rebotes "
        f"(ofensivos {row['OREB']}, defensivos {row['DREB']}), "
        f"{row['AST']} asistencias, {row['STL']} robos, {row['BLK']} tapones, "
        f"{row['turnovers']} p\u00e9rdidas, {row['PF']} faltas personales, "
        f"plus/minus {row['plus_minus']}, {row['minutes_played']} minutos. "
        f"Tiros de campo: {row['fg_made']}/{row['fg_attempted']} ({fg_pct}%). "
        f"Triples: {row['three_pt_made']}/{row['three_pt_attempted']} ({p3_pct}%). "
        f"Tiros libres: {row['ft_made']}/{row['ft_attempted']} ({ft_pct}%)."
    )


def _row_to_chunk(row) -> Chunk:
    md = ChunkMetadata(
        source_table=SOURCE_PLAYER_BOXSCORES,
        game_id=str(row["game_id"]),
        game_date=str(row["game_date"]),
        home_team=row["home_team"],
        away_team=row["away_team"],
        season_year=int(row["season"]) if row["season"] is not None else None,
        season_type=int(row["season_type"]) if row["season_type"] is not None else None,
        athlete_id=int(row["athlete_id"]),
        athlete_display_name=row["athlete_display_name"],
        athlete_position=row["athlete_position_name"],
        team=row["team_display_name"],
        team_abbreviation=row["team_abbreviation"],
        opponent_team=row["opponent_team_name"],
        opponent_team_abbreviation=row["opponent_team_abbreviation"],
        home_away=row["home_away"],
        team_winner=bool(row["team_winner"]) if row["team_winner"] is not None else None,
    )
    return Chunk(
        chunk_id=stats_chunk_id(row["game_id"], row["athlete_id"]),
        text=render_stats_text(row),
        metadata=md,
    )


def iter_stats_chunks(
    conn: sqlite3.Connection,
    *,
    validate: bool = True,
    limit: Optional[int] = None,
) -> Iterable[Chunk]:
    """Genera un ``Chunk`` por jugador-partido jugado.

    Parameters
    ----------
    conn : sqlite3.Connection
        Conexion a la BD construida por la celda 12 del notebook.
    validate : bool
        Si True (por defecto) llama a ``validate_chunk`` antes de yield.
    limit : int, optional
        Si se indica, limita la consulta SQL (util para pruebas).
    """
    conn.row_factory = sqlite3.Row
    query = _STATS_QUERY
    params: tuple = ()
    if limit is not None:
        query = query + f"\nLIMIT {int(limit)}"
    cursor = conn.execute(query, params)
    for row in cursor:
        chunk = _row_to_chunk(row)
        if validate:
            validate_chunk(chunk)
        yield chunk
