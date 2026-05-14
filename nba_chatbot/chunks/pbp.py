"""Generador de chunks de play-by-play (1 chunk por evento, configurable).

Filtra por ``event_group`` antes de generar. Por defecto se quedan los grupos
informativos (tiros, rebotes, faltas, perdidas, violaciones) y se descartan
los administrativos (sustituciones, timeouts, jumpballs, marcadores de
periodo y 'other').
"""

from __future__ import annotations

import json
import sqlite3
from typing import Iterable, Optional

from .spec import (
    Chunk,
    ChunkMetadata,
    SOURCE_PLAY_BY_PLAY,
    pbp_chunk_id,
    validate_chunk,
)

DEFAULT_KEEP_EVENT_GROUPS: frozenset[str] = frozenset({
    "shot",
    "rebound",
    "foul",
    "turnover",
    "violation",
})

DROPPED_BY_DEFAULT: frozenset[str] = frozenset({
    "substitution",
    "timeout",
    "jumpball",
    "period_marker",
    "other",
})


_PBP_QUERY_BASE = """
SELECT
    pbp.game_id,
    pbp.play_id,
    pbp.sequence_number,
    pbp.period_number,
    pbp.clock_display_value,
    pbp.team_name,
    pbp.team_abbreviation,
    pbp.text,
    pbp.away_score,
    pbp.home_score,
    pbp.event_group,
    pbp.is_scoring_play,
    pbp.is_foul,
    pbp.is_rebound,
    pbp.is_turnover,
    pbp.participant_ids,
    g.game_date,
    g.home_team,
    g.away_team,
    g.home_abbr,
    g.away_abbr,
    g.season_year,
    g.season_type
FROM play_by_play pbp
JOIN games g ON pbp.game_id = g.game_id
"""


def render_pbp_text(row) -> str:
    """Prefix '[P{period} {clock} {abbr} {away}-{home}] ' + texto original."""
    period = row["period_number"]
    clock = row["clock_display_value"]
    abbr = row["team_abbreviation"] or "?"
    away = row["away_score"] if row["away_score"] is not None else "?"
    home = row["home_score"] if row["home_score"] is not None else "?"
    text = (row["text"] or "").strip()
    return f"[P{period} {clock} {abbr} {away}-{home}] {text}"


def _first_participant_id(participant_ids_json: Optional[str]) -> Optional[int]:
    if not participant_ids_json:
        return None
    try:
        ids = json.loads(participant_ids_json)
    except (TypeError, ValueError):
        return None
    if not isinstance(ids, list) or not ids:
        return None
    try:
        return int(ids[0])
    except (TypeError, ValueError):
        return None


def _row_to_chunk(row, players_by_id: dict) -> Chunk:
    pid = _first_participant_id(row["participant_ids"])
    pname = players_by_id.get(pid) if pid is not None else None

    md = ChunkMetadata(
        source_table=SOURCE_PLAY_BY_PLAY,
        game_id=str(row["game_id"]),
        game_date=str(row["game_date"]),
        home_team=row["home_team"],
        away_team=row["away_team"],
        season_year=int(row["season_year"]) if row["season_year"] is not None else None,
        season_type=int(row["season_type"]) if row["season_type"] is not None else None,
        period=int(row["period_number"]) if row["period_number"] is not None else None,
        clock=row["clock_display_value"],
        sequence_number=(
            int(row["sequence_number"]) if row["sequence_number"] is not None else None
        ),
        play_id=str(row["play_id"]) if row["play_id"] is not None else None,
        event_group=row["event_group"],
        is_scoring_play=bool(row["is_scoring_play"]) if row["is_scoring_play"] is not None else None,
        is_foul=bool(row["is_foul"]) if row["is_foul"] is not None else None,
        is_rebound=bool(row["is_rebound"]) if row["is_rebound"] is not None else None,
        is_turnover=bool(row["is_turnover"]) if row["is_turnover"] is not None else None,
        home_score=int(row["home_score"]) if row["home_score"] is not None else None,
        away_score=int(row["away_score"]) if row["away_score"] is not None else None,
        pbp_team=row["team_name"],
        pbp_team_abbreviation=row["team_abbreviation"],
        pbp_player_id=pid,
        pbp_player_name=pname,
    )

    return Chunk(
        chunk_id=pbp_chunk_id(
            row["game_id"], row["period_number"], row["clock_display_value"], row["play_id"]
        ),
        text=render_pbp_text(row),
        metadata=md,
    )


def _load_players_index(conn: sqlite3.Connection) -> dict:
    """Devuelve {athlete_id: athlete_display_name} para el lookup de PBP."""
    rows = conn.execute(
        "SELECT athlete_id, athlete_display_name FROM players"
    ).fetchall()
    return {int(r[0]): r[1] for r in rows if r[0] is not None}


def iter_pbp_chunks(
    conn: sqlite3.Connection,
    *,
    keep_event_groups: Optional[Iterable[str]] = None,
    keep_all: bool = False,
    validate: bool = True,
    limit: Optional[int] = None,
) -> Iterable[Chunk]:
    """Genera un ``Chunk`` por evento de play-by-play (filtrable).

    Parameters
    ----------
    conn : sqlite3.Connection
    keep_event_groups : iterable[str], optional
        Lista blanca de ``event_group`` a indexar. Por defecto se usa
        ``DEFAULT_KEEP_EVENT_GROUPS``.
    keep_all : bool
        Si True, ignora el filtro y genera chunks para todos los eventos
        (444k+ chunks; usar solo en pruebas o para datasets pequenos).
    validate : bool
        Si True (por defecto) valida cada chunk antes de yield.
    limit : int, optional
        Limita la consulta SQL (util para inspeccion rapida).

    Notas
    -----
    El filtrado se aplica con ``WHERE pbp.event_group IN (...)`` para no
    materializar filas innecesarias. Eventos con ``text`` vacio se descartan.
    """
    conn.row_factory = sqlite3.Row
    players_by_id = _load_players_index(conn)

    where_clauses = ["TRIM(COALESCE(pbp.text, '')) <> ''"]
    params: list = []
    if not keep_all:
        groups = list(keep_event_groups or DEFAULT_KEEP_EVENT_GROUPS)
        if not groups:
            return
        placeholders = ",".join("?" * len(groups))
        where_clauses.append(f"pbp.event_group IN ({placeholders})")
        params.extend(groups)

    query = _PBP_QUERY_BASE
    if where_clauses:
        query += "\nWHERE " + " AND ".join(where_clauses)
    query += "\nORDER BY pbp.game_id, pbp.sequence_number"
    if limit is not None:
        query += f"\nLIMIT {int(limit)}"

    cursor = conn.execute(query, tuple(params))
    for row in cursor:
        chunk = _row_to_chunk(row, players_by_id)
        if validate:
            validate_chunk(chunk)
        yield chunk
