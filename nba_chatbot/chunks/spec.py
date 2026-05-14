"""Contrato del chunk: dataclasses, IDs deterministas y validacion.

Disenado para soportar 3 tipos de chunks distinguidos por ``source_table``:
- ``player_boxscores``  -> stats jugador-partido
- ``play_by_play``      -> evento (jugada) individual
- ``recap_paragraphs``  -> parrafo de cronica (reservado, no implementado aun)

Cada ``Chunk`` se serializa a un dict listo para indexar en cualquier vector
DB (ChromaDB en el paso 3). Su forma:

```
{
    "chunk_id": "stats_401810721_3945274",
    "text": "Luka Doncic ...",
    "metadata": {"source_table": "player_boxscores", "game_id": "401810721", ...}
}
```

Notas de diseno
---------------
- Los ``chunk_id`` son **deterministas**: dado el mismo origen, siempre el
  mismo id. Esto es necesario para indexar de forma idempotente y para
  evaluar Recall@k contra un gold set anotado a mano.
- Toda la metadata se serializa con valores escalares (str/int/float/bool).
  ChromaDB rechaza None o tipos no escalares en metadata, asi que
  ``Chunk.to_dict`` filtra los None y convierte numpy/numerics a python.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Optional

# Constantes de source_table (evita typos)
SOURCE_PLAYER_BOXSCORES = "player_boxscores"
SOURCE_PLAY_BY_PLAY = "play_by_play"
SOURCE_RECAP_PARAGRAPHS = "recap_paragraphs"

VALID_SOURCES = {
    SOURCE_PLAYER_BOXSCORES,
    SOURCE_PLAY_BY_PLAY,
    SOURCE_RECAP_PARAGRAPHS,
}


# ---------------------------------------------------------------------------
# IDs deterministas
# ---------------------------------------------------------------------------
_NON_DIGIT = re.compile(r"[^0-9]")


def _coerce_id(x: Any) -> str:
    """Convierte un valor (posiblemente numpy/float) en string limpio para id."""
    if x is None:
        return "na"
    if isinstance(x, float):
        if math.isnan(x):
            return "na"
        # 401810721.0 -> "401810721"
        if x.is_integer():
            return str(int(x))
    return str(x)


def stats_chunk_id(game_id: Any, athlete_id: Any) -> str:
    """ID determinista para un chunk de stats jugador-partido."""
    return f"stats_{_coerce_id(game_id)}_{_coerce_id(athlete_id)}"


def pbp_chunk_id(game_id: Any, period: Any, clock: Any, play_id: Any) -> str:
    """ID determinista para un chunk de play-by-play.

    ``clock`` puede ser ``"12:00"``; lo normaliza a digitos. ``play_id`` es
    unico dentro del partido y garantiza unicidad final.
    """
    clock_token = _NON_DIGIT.sub("", _coerce_id(clock)) or "0"
    return (
        f"pbp_{_coerce_id(game_id)}_p{_coerce_id(period)}"
        f"_c{clock_token}_{_coerce_id(play_id)}"
    )


def recap_chunk_id(game_id: Any, paragraph_order: Any) -> str:
    """ID determinista para un chunk de parrafo de cronica."""
    return f"recap_{_coerce_id(game_id)}_{_coerce_id(paragraph_order)}"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ChunkMetadata:
    """Metadata comun + campos opcionales por tipo.

    Campos *None* se omiten al serializar (ChromaDB no acepta None).
    """

    source_table: str
    game_id: str
    game_date: str
    home_team: str
    away_team: str

    # Comunes opcionales
    season_year: Optional[int] = None
    season_type: Optional[int] = None

    # ---- Stats (player_boxscores) ----
    athlete_id: Optional[int] = None
    athlete_display_name: Optional[str] = None
    athlete_position: Optional[str] = None
    team: Optional[str] = None
    team_abbreviation: Optional[str] = None
    opponent_team: Optional[str] = None
    opponent_team_abbreviation: Optional[str] = None
    home_away: Optional[str] = None
    team_winner: Optional[bool] = None

    # ---- Play-by-play ----
    period: Optional[int] = None
    clock: Optional[str] = None
    sequence_number: Optional[int] = None
    play_id: Optional[str] = None
    event_group: Optional[str] = None
    is_scoring_play: Optional[bool] = None
    is_foul: Optional[bool] = None
    is_rebound: Optional[bool] = None
    is_turnover: Optional[bool] = None
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    pbp_team: Optional[str] = None
    pbp_team_abbreviation: Optional[str] = None
    pbp_player_id: Optional[int] = None
    pbp_player_name: Optional[str] = None

    # ---- Recap paragraphs (reservado) ----
    paragraph_order: Optional[int] = None
    recap_title: Optional[str] = None


@dataclass
class Chunk:
    """Unidad atomica del corpus RAG."""

    chunk_id: str
    text: str
    metadata: ChunkMetadata

    def to_dict(self) -> dict:
        """Serializa a dict apto para indexar en una vector DB.

        - Filtra ``None`` en metadata (Chroma no los acepta).
        - Convierte tipos numpy/numericos a python nativos.
        """
        meta = {}
        for k, v in asdict(self.metadata).items():
            if v is None:
                continue
            meta[k] = _to_native(v)
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": meta,
        }

    def to_jsonl_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        meta = ChunkMetadata(**d["metadata"])
        return cls(chunk_id=d["chunk_id"], text=d["text"], metadata=meta)


def _to_native(v: Any) -> Any:
    """Convierte numpy.int64/float64/bool_ a python int/float/bool."""
    try:
        import numpy as np  # type: ignore

        if isinstance(v, np.generic):
            return v.item()
    except ImportError:  # numpy es una dependencia esperada, pero por si acaso
        pass
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


# ---------------------------------------------------------------------------
# Validacion
# ---------------------------------------------------------------------------
class ChunkValidationError(ValueError):
    pass


def validate_chunk(chunk: Chunk) -> None:
    """Valida un chunk; lanza ``ChunkValidationError`` si esta mal formado."""
    if not chunk.chunk_id:
        raise ChunkValidationError("chunk_id vacio")
    if not chunk.text or not chunk.text.strip():
        raise ChunkValidationError(f"text vacio para chunk_id={chunk.chunk_id}")

    md = chunk.metadata
    if md.source_table not in VALID_SOURCES:
        raise ChunkValidationError(
            f"source_table invalido: {md.source_table!r} (validos: {sorted(VALID_SOURCES)})"
        )
    if not md.game_id:
        raise ChunkValidationError(f"game_id obligatorio (chunk_id={chunk.chunk_id})")
    if not md.game_date:
        raise ChunkValidationError(f"game_date obligatorio (chunk_id={chunk.chunk_id})")

    if md.source_table == SOURCE_PLAYER_BOXSCORES:
        if md.athlete_id is None:
            raise ChunkValidationError(
                f"stats requiere athlete_id (chunk_id={chunk.chunk_id})"
            )
    elif md.source_table == SOURCE_PLAY_BY_PLAY:
        if md.period is None:
            raise ChunkValidationError(
                f"pbp requiere period (chunk_id={chunk.chunk_id})"
            )
        if md.sequence_number is None:
            raise ChunkValidationError(
                f"pbp requiere sequence_number (chunk_id={chunk.chunk_id})"
            )
    elif md.source_table == SOURCE_RECAP_PARAGRAPHS:
        if md.paragraph_order is None:
            raise ChunkValidationError(
                f"recap requiere paragraph_order (chunk_id={chunk.chunk_id})"
            )


def validate_all(chunks: Iterable[Chunk]) -> int:
    """Valida una secuencia y devuelve el numero de chunks revisados."""
    n = 0
    for c in chunks:
        validate_chunk(c)
        n += 1
    return n
