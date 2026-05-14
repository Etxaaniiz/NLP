"""Plantillas de prompt para el LLM del router hibrido.

Disenadas para forzar respuestas ancladas al contexto y abstencion explicita
cuando la evidencia no es suficiente. La instruccion central es:

    "Responde solo con datos del CONTEXTO. Si no esta, di que no lo sabes."
"""

from __future__ import annotations

from typing import List, Optional

SYSTEM_PROMPT = """Eres un asistente especializado en estadisticas y narrativa de partidos de la NBA.
Reglas estrictas que debes cumplir SIEMPRE:

1. Responde unicamente en castellano, de forma clara y concisa (1-4 frases).
2. Usa exclusivamente la informacion del CONTEXTO proporcionado por el usuario.
   No inventes nombres, marcadores, fechas ni jugadas.
3. Si el CONTEXTO no contiene la respuesta, di literalmente:
   "No tengo evidencia suficiente en mis datos para responder."
   No intentes deducirlo, no especules, no completes con conocimiento previo.
4. Si citas un dato concreto, indica entre corchetes el chunk_id del que viene
   (por ejemplo: [pbp_401809234_p1_c1145_4018092347]).
5. No saludes ni te despidas. Responde directamente.
""".strip()


def build_user_prompt(
    question: str,
    evidence_blocks: List[str],
    *,
    extra_instructions: Optional[str] = None,
) -> str:
    """Construye el mensaje 'user' con la pregunta y los bloques de evidencia.

    Cada bloque viene ya formateado como
    ``[chunk_id | score=0.7123 | source=nba_pbp] texto del chunk``
    desde :class:`ContextSynthesizer`.
    """
    if not evidence_blocks:
        contexto = "(NO HAY EVIDENCIA RECUPERADA)"
    else:
        contexto = "\n".join(evidence_blocks)

    parts = [
        f"PREGUNTA:\n{question.strip()}",
        "",
        "CONTEXTO:",
        contexto,
        "",
        "Responde respetando todas las reglas del sistema.",
    ]
    if extra_instructions:
        parts.extend(["", extra_instructions.strip()])
    return "\n".join(parts)


def format_evidence_block(
    chunk_id: str,
    score: float,
    source_collection: str,
    text: str,
    *,
    max_chars: int = 500,
) -> str:
    """Formatea un hit del retriever en una linea de evidencia para el prompt."""
    snippet = text.strip().replace("\n", " ")
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 3] + "..."
    return f"[{chunk_id} | score={score:.4f} | source={source_collection}] {snippet}"
