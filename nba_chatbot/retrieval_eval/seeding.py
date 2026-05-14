"""Generadores de ``GoldExample`` candidatos a partir de chunks reales.

NO sustituyen anotacion humana: producen un punto de partida "razonable"
(pregunta sintetica + chunk_id determinista correspondiente). El usuario
debe revisarlos y refinarlos.

Uso tipico::

    from nba_chatbot.chunks import iter_stats_chunks, iter_pbp_chunks
    from nba_chatbot.retrieval_eval.seeding import (
        seed_gold_from_stats, seed_gold_from_pbp,
    )
    from nba_chatbot.retrieval_eval.gold import save_gold_jsonl

    stats_chunks = list(iter_stats_chunks(conn))
    pbp_chunks = list(iter_pbp_chunks(conn))
    examples = (
        seed_gold_from_stats(stats_chunks, n=15) +
        seed_gold_from_pbp(pbp_chunks, n=15)
    )
    save_gold_jsonl(examples, "gold_datasets/retrieval_gold_seed.jsonl")
"""

from __future__ import annotations

import random
from typing import List, Sequence

from .gold import GoldExample


def _ordinal_es(n: int) -> str:
    return {1: "primer", 2: "segundo", 3: "tercer", 4: "cuarto"}.get(n, f"{n}o")


def seed_gold_from_stats(
    chunks: Sequence,
    n: int = 20,
    *,
    seed: int = 42,
) -> List[GoldExample]:
    """Genera N candidatos de gold a partir de chunks de stats.

    Filtra chunks sin ``athlete_display_name`` o ``game_date``.
    """
    rng = random.Random(seed)
    eligible = [
        c for c in chunks
        if c.metadata.athlete_display_name and c.metadata.game_date
    ]
    sample = rng.sample(eligible, min(n, len(eligible)))

    examples: List[GoldExample] = []
    for i, ch in enumerate(sample):
        m = ch.metadata
        opp = m.opponent_team or "el rival"
        question = (
            f"Cuantos puntos hizo {m.athlete_display_name} en el partido "
            f"contra {opp} el {m.game_date}?"
        )
        examples.append(
            GoldExample(
                question_id=f"seed_stats_{i:03d}",
                question=question,
                expected_chunk_ids=[ch.chunk_id],
                primary_chunk_id=ch.chunk_id,
                intent_hint="stats_player_in_game",
                tags=["seed", "stats"],
                notes="auto-generado, revisa que la pregunta sea clara y unica",
            )
        )
    return examples


def seed_gold_from_pbp(
    chunks: Sequence,
    n: int = 20,
    *,
    seed: int = 42,
    only_scoring: bool = True,
) -> List[GoldExample]:
    """Genera N candidatos de gold a partir de chunks de PBP.

    Por defecto solo incluye jugadas anotadoras (mas concretas).
    """
    rng = random.Random(seed)
    eligible = [
        c for c in chunks
        if c.metadata.period and c.metadata.clock and c.metadata.game_date
    ]
    if only_scoring:
        eligible = [c for c in eligible if c.metadata.is_scoring_play]
    sample = rng.sample(eligible, min(n, len(eligible)))

    examples: List[GoldExample] = []
    for i, ch in enumerate(sample):
        m = ch.metadata
        ord_period = _ordinal_es(m.period or 1)
        teams = (
            f"{m.away_team} contra {m.home_team}"
            if m.away_team and m.home_team
            else "el partido"
        )
        if m.pbp_player_name:
            question = (
                f"Que hizo {m.pbp_player_name} en el {ord_period} cuarto a "
                f"falta de {m.clock} en {teams} el {m.game_date}?"
            )
            tag = "pbp_player_event"
        else:
            question = (
                f"Que paso en el {ord_period} cuarto a falta de {m.clock} en "
                f"{teams} el {m.game_date}?"
            )
            tag = "pbp_event"
        examples.append(
            GoldExample(
                question_id=f"seed_pbp_{i:03d}",
                question=question,
                expected_chunk_ids=[ch.chunk_id],
                primary_chunk_id=ch.chunk_id,
                intent_hint=tag,
                tags=["seed", "pbp"],
                notes="auto-generado, considera anyadir variantes parafraseadas",
            )
        )
    return examples
