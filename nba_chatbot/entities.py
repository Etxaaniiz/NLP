"""Dataclasses y extractores de entidades de las preguntas en lenguaje natural."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from .config import SPANISH_MONTHS
from .text_utils import normalize_text


@dataclass
class TeamEntry:
    team_name: str
    team_abbreviation: str


@dataclass
class PlayerEntry:
    athlete_id: int
    athlete_display_name: str
    athlete_short_name: str


@dataclass
class MatchupInfo:
    teams: list
    home_team: Optional[str] = None
    away_team: Optional[str] = None
    explicit_home_away: bool = False
    connector: Optional[str] = None


@dataclass
class ExtractedEntities:
    teams: list
    players: list
    date_str: Optional[str]
    period: Optional[int]
    metric: Optional[tuple]
    matchup_info: Optional[MatchupInfo]


def extract_team_mentions(question: str, team_aliases: dict) -> list:
    q = normalize_text(question)
    matches = []

    sorted_aliases = sorted(team_aliases.items(), key=lambda x: len(x[0]), reverse=True)

    for alias, canonical in sorted_aliases:
        for m in re.finditer(rf"\b{re.escape(alias)}\b", q):
            matches.append((m.start(), m.end(), alias, canonical))

    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    found = []
    occupied = []
    for start, end, alias, canonical in matches:
        overlap = any(not (end <= s or start >= e) for s, e in occupied)
        if overlap:
            continue
        occupied.append((start, end))
        found.append((start, end, alias, canonical))

    unique = []
    seen = set()
    for _, _, _, canonical in found:
        if canonical not in seen:
            unique.append(canonical)
            seen.add(canonical)
    return unique


def parse_matchup(question: str, team_aliases: dict) -> MatchupInfo:
    q = normalize_text(question)
    matches = []

    sorted_aliases = sorted(team_aliases.items(), key=lambda x: len(x[0]), reverse=True)
    for alias, canonical in sorted_aliases:
        for m in re.finditer(rf"\b{re.escape(alias)}\b", q):
            matches.append((m.start(), m.end(), alias, canonical))

    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    filtered = []
    occupied = []
    for start, end, alias, canonical in matches:
        overlap = any(not (end <= s or start >= e) for s, e in occupied)
        if overlap:
            continue
        occupied.append((start, end))
        filtered.append((start, end, alias, canonical))

    teams = []
    seen = set()
    for _, _, _, canonical in filtered:
        if canonical not in seen:
            teams.append(canonical)
            seen.add(canonical)

    if len(filtered) < 2:
        return MatchupInfo(teams=teams)

    first = filtered[0]
    second = filtered[1]
    connector_text = q[first[1]:second[0]].strip()

    if "@" in connector_text:
        return MatchupInfo(
            teams=[first[3], second[3]],
            away_team=first[3],
            home_team=second[3],
            explicit_home_away=True,
            connector="@",
        )

    if re.fullmatch(r"en", connector_text):
        return MatchupInfo(
            teams=[first[3], second[3]],
            away_team=first[3],
            home_team=second[3],
            explicit_home_away=True,
            connector="en",
        )

    if connector_text in {"vs", "v", "contra", "versus", "y"}:
        return MatchupInfo(
            teams=[first[3], second[3]],
            explicit_home_away=False,
            connector=connector_text,
        )

    return MatchupInfo(teams=teams)


def find_player_mentions(question: str, players: list) -> list:
    q = normalize_text(question)
    found = []

    for player in players:
        full = normalize_text(player.athlete_display_name)
        short = normalize_text(player.athlete_short_name or "")
        if full and full in q:
            found.append(player)
        elif short and len(short) >= 5 and short in q:
            found.append(player)

    if found:
        seen = set()
        uniq = []
        for p in found:
            if p.athlete_id not in seen:
                uniq.append(p)
                seen.add(p.athlete_id)
        return uniq

    tokens = q.split()
    spans = []
    for n in [4, 3, 2]:
        for i in range(len(tokens) - n + 1):
            spans.append(" ".join(tokens[i:i + n]))

    names = [normalize_text(p.athlete_display_name) for p in players]
    name_to_player = {normalize_text(p.athlete_display_name): p for p in players}

    for span in spans:
        match = difflib.get_close_matches(span, names, n=1, cutoff=0.88)
        if match:
            return [name_to_player[match[0]]]

    return []


def extract_date(question: str) -> Optional[str]:
    q = normalize_text(question)

    m = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", q)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            return None

    m = re.search(r"\b(\d{1,2})\s+de\s+([a-z]+)\s+de\s+(20\d{2})\b", q)
    if not m:
        m = re.search(r"\b(\d{1,2})\s+([a-z]+)\s+(20\d{2})\b", q)

    if m:
        day = int(m.group(1))
        month_text = m.group(2)
        year = int(m.group(3))
        month = SPANISH_MONTHS.get(month_text)
        if month:
            try:
                return datetime(year, month, day).strftime("%Y-%m-%d")
            except ValueError:
                return None
    return None


def detect_metric(question: str) -> Optional[tuple]:
    q = normalize_text(question)

    metric_patterns = [
        (["rebotes ofensivos", "rebote ofensivo"], ("OREB", "rebotes ofensivos")),
        (["rebotes defensivos", "rebote defensivo"], ("DREB", "rebotes defensivos")),
        (["tiros libres anotados", "libres anotados"], ("ft_made", "tiros libres anotados")),
        (["tiros libres intentados", "libres intentados"], ("ft_attempted", "tiros libres intentados")),
        (["tiros de campo anotados"], ("fg_made", "tiros de campo anotados")),
        (["tiros de campo intentados"], ("fg_attempted", "tiros de campo intentados")),
        (["triples intentados"], ("three_pt_attempted", "triples intentados")),
        (["minutos", "minutos jugados"], ("minutes_played", "minutos jugados")),
        (["faltas", "faltas personales"], ("PF", "faltas personales")),
        (["porcentaje de triples", "porcentaje en triples"], ("three_pt_pct", "porcentaje de triples")),
        (["porcentaje de tiros libres", "porcentaje en tiros libres"], ("ft_pct", "porcentaje de tiros libres")),
        (["porcentaje de tiro", "porcentaje de campo", "porcentaje de tiro de campo"], ("fg_pct", "porcentaje de tiro de campo")),
        (["plus minus", "plusminus", "+/-"], ("plus_minus", "plus/minus")),
        (["puntos"], ("PTS", "puntos")),
        (["rebotes"], ("REB", "rebotes")),
        (["asistencias"], ("AST", "asistencias")),
        (["robos"], ("STL", "robos")),
        (["tapones", "bloqueos"], ("BLK", "tapones")),
        (["perdidas", "p\u00e9rdidas", "turnovers"], ("turnovers", "p\u00e9rdidas")),
        (["triples", "triples anotados"], ("three_pt_made", "triples anotados")),
    ]

    for patterns, value in metric_patterns:
        if any(p in q for p in patterns):
            return value
    return None


def detect_period(question: str) -> Optional[int]:
    q = normalize_text(question)
    patterns = [
        (["primer cuarto", "1er cuarto", "1 cuarto"], 1),
        (["segundo cuarto", "2o cuarto", "2do cuarto", "2 cuarto"], 2),
        (["tercer cuarto", "3er cuarto", "3 cuarto"], 3),
        (["cuarto cuarto", "ultimo cuarto", "\u00faltimo cuarto", "4o cuarto", "4 cuarto"], 4),
        (["primera prorroga", "primera pr\u00f3rroga", "tiempo extra"], 5),
        (["segunda prorroga", "segunda pr\u00f3rroga", "segundo tiempo extra"], 6),
    ]
    for aliases, value in patterns:
        if any(a in q for a in aliases):
            return value
    return None


def extract_entities(question: str, team_aliases: dict, players: list) -> ExtractedEntities:
    return ExtractedEntities(
        teams=extract_team_mentions(question, team_aliases),
        players=find_player_mentions(question, players),
        date_str=extract_date(question),
        period=detect_period(question),
        metric=detect_metric(question),
        matchup_info=parse_matchup(question, team_aliases),
    )
