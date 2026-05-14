"""Dataset gold para evaluar retrieval Y respuesta (unified eval, paso 7).

Formato JSONL: una pregunta por linea. Esquema completo::

    {
      "question_id": "q001",                       # str, unico
      "question": "Cuantos puntos hizo X el ...?", # str

      # --- Retrieval (paso 6) ---
      "expected_chunk_ids": ["stats_..._...", ...],# list[str], chunks aceptables
      "primary_chunk_id": "stats_..._...",         # str|null, el mas importante

      # --- Respuesta (paso 7) ---
      "gold_answer": "37 puntos",                  # str|null, respuesta canonica
      "gold_answer_aliases": ["37", "37 pts"],     # list[str], frases alternativas validas
      "match_type": "contains",                    # 'contains'|'exact'|'token_f1'

      # --- Routing / abstencion (paso 7) ---
      "expected_strategy": "sql_player_stat",      # str|null, ver AnswerResult.strategy
      "expected_abstention": false,                # bool|null, true si DEBE abstenerse

      # --- Metadatos ---
      "intent_hint": "stats_player_in_game",       # str|null, categoria libre
      "tags": ["stats", "single_player"],          # list[str], libres
      "notes": "..."                               # str|null
    }

Convenciones:
- ``primary_chunk_id`` debe estar siempre dentro de ``expected_chunk_ids`` si
  se proporciona; si no, ``validate_gold`` lo aniade al cargar.
- ``expected_chunk_ids`` puede ser una lista vacia: el ejemplo se cuenta pero
  no penaliza el recall (ver ``metrics.py``).
- Si una pregunta es ``expected_abstention=true`` no necesita ``gold_answer``.
- Para preguntas con ``expected_strategy="ambiguity_clarification"`` el motor
  debe pedir aclaracion; ``expected_abstention`` se considera implicitamente
  true porque el motor no responde.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Union


@dataclass
class GoldExample:
    question_id: str
    question: str
    # Retrieval
    expected_chunk_ids: List[str] = field(default_factory=list)
    primary_chunk_id: Optional[str] = None
    # Respuesta (paso 7)
    gold_answer: Optional[str] = None
    gold_answer_aliases: List[str] = field(default_factory=list)
    match_type: str = "contains"  # 'contains' | 'exact' | 'token_f1'
    # Routing / abstencion (paso 7)
    expected_strategy: Optional[str] = None
    expected_abstention: Optional[bool] = None
    # Metadatos
    intent_hint: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    notes: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        # Quitamos claves None y listas vacias para JSONL mas limpio
        out = {}
        for k, v in d.items():
            if v is None:
                continue
            if isinstance(v, list) and not v:
                continue
            out[k] = v
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "GoldExample":
        return cls(
            question_id=str(d["question_id"]),
            question=str(d["question"]),
            expected_chunk_ids=list(d.get("expected_chunk_ids", []) or []),
            primary_chunk_id=d.get("primary_chunk_id"),
            gold_answer=d.get("gold_answer"),
            gold_answer_aliases=list(d.get("gold_answer_aliases", []) or []),
            match_type=str(d.get("match_type", "contains")),
            expected_strategy=d.get("expected_strategy"),
            expected_abstention=d.get("expected_abstention"),
            intent_hint=d.get("intent_hint"),
            tags=list(d.get("tags", []) or []),
            notes=d.get("notes"),
        )

    @property
    def all_valid_answers(self) -> List[str]:
        """Lista de respuestas aceptables: gold_answer + aliases (no nulos)."""
        out = []
        if self.gold_answer:
            out.append(self.gold_answer)
        out.extend(a for a in self.gold_answer_aliases if a)
        return out

    def normalize(self) -> "GoldExample":
        """Aniade primary_chunk_id a expected si no esta y devuelve copia coherente."""
        ids = list(self.expected_chunk_ids)
        if self.primary_chunk_id and self.primary_chunk_id not in ids:
            ids.insert(0, self.primary_chunk_id)
        return GoldExample(
            question_id=self.question_id,
            question=self.question,
            expected_chunk_ids=ids,
            primary_chunk_id=self.primary_chunk_id,
            gold_answer=self.gold_answer,
            gold_answer_aliases=list(self.gold_answer_aliases),
            match_type=self.match_type,
            expected_strategy=self.expected_strategy,
            expected_abstention=self.expected_abstention,
            intent_hint=self.intent_hint,
            tags=list(self.tags),
            notes=self.notes,
        )


def load_gold_jsonl(path: Union[str, Path]) -> List[GoldExample]:
    p = Path(path)
    out: List[GoldExample] = []
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}:{i} JSON invalido: {e}") from e
            out.append(GoldExample.from_dict(obj).normalize())
    return out


def save_gold_jsonl(examples: Iterable[GoldExample], path: Union[str, Path]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def validate_gold(examples: List[GoldExample]) -> List[str]:
    """Devuelve lista de problemas (vacia si todo bien)."""
    problems: List[str] = []
    seen_ids: set = set()
    for ex in examples:
        if not ex.question_id:
            problems.append(f"ejemplo sin question_id: {ex}")
            continue
        if ex.question_id in seen_ids:
            problems.append(f"question_id duplicado: {ex.question_id}")
        seen_ids.add(ex.question_id)
        if not ex.question.strip():
            problems.append(f"{ex.question_id}: pregunta vacia")
        if (
            ex.primary_chunk_id
            and ex.primary_chunk_id not in ex.expected_chunk_ids
        ):
            problems.append(
                f"{ex.question_id}: primary_chunk_id no esta en expected_chunk_ids"
            )
    return problems
