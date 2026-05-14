"""Carga de equipos / jugadores desde SQLite y construccion de alias de equipo."""

from __future__ import annotations

import sqlite3

from .config import MANUAL_TEAM_ALIASES
from .entities import PlayerEntry, TeamEntry
from .text_utils import normalize_text


def load_teams(conn: sqlite3.Connection) -> list[TeamEntry]:
    rows = conn.execute(
        "SELECT team_name, team_abbreviation FROM teams ORDER BY team_name"
    ).fetchall()
    return [TeamEntry(team_name=r[0], team_abbreviation=r[1]) for r in rows]


def load_players(conn: sqlite3.Connection) -> list[PlayerEntry]:
    rows = conn.execute(
        "SELECT athlete_id, athlete_display_name, athlete_short_name "
        "FROM players ORDER BY athlete_display_name"
    ).fetchall()
    return [
        PlayerEntry(
            athlete_id=r[0],
            athlete_display_name=r[1],
            athlete_short_name=r[2],
        )
        for r in rows
    ]


def build_team_aliases(teams: list[TeamEntry]) -> dict[str, str]:
    aliases: dict[str, str] = {}

    for team in teams:
        full = team.team_name
        aliases[normalize_text(full)] = full
        aliases[normalize_text(team.team_abbreviation)] = full
        aliases[normalize_text(full.split()[-1])] = full

    for k, v in MANUAL_TEAM_ALIASES.items():
        aliases[normalize_text(k)] = v

    return aliases
