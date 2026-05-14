"""Persistencia opcional de chunks en JSONL (un chunk por linea)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from .spec import Chunk


def write_jsonl(chunks: Iterable[Chunk], path: Path) -> int:
    """Escribe los chunks a ``path`` (JSONL UTF-8) y devuelve cuantos se escribieron."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.to_jsonl_line())
            f.write("\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[Chunk]:
    """Itera ``Chunk`` desde un fichero JSONL escrito por ``write_jsonl``."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield Chunk.from_dict(json.loads(line))


def count_jsonl(path: Path) -> int:
    """Cuenta lineas no vacias (numero de chunks) sin parsear el JSON."""
    path = Path(path)
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n
