"""Clasificacion por reglas de la intencion de la pregunta."""

from __future__ import annotations

from .text_utils import normalize_text


def detect_period_output_mode(question: str) -> str:
    q = normalize_text(question)
    complete_markers = [
        "todas las jugadas",
        "todas",
        "completo",
        "completa",
        "play by play",
        "jugada por jugada",
    ]
    if any(marker in q for marker in complete_markers):
        return "full"
    return "summary"


def detect_intent(question: str) -> str:
    q = normalize_text(question)

    if any(x in q for x in [
        "maximo anotador", "m\u00e1ximo anotador",
        "mas puntos del partido", "m\u00e1s puntos del partido",
        "quien fue el maximo anotador", "quien fue el m\u00e1ximo anotador",
    ]):
        return "top_scorer_game"

    if "compara" in q or "comparar" in q:
        return "compare_players"

    if any(x in q for x in ["cronica", "cr\u00f3nica", "resumen"]):
        return "recap"

    if "que paso" in q or "que ocurrio" in q or "que sucedio" in q:
        if any(x in q for x in ["cuarto", "prorroga", "pr\u00f3rroga", "tiempo extra"]):
            return "period_events"
        return "semantic_open"

    if any(x in q for x in [
        "ultimo cuarto", "\u00faltimo cuarto",
        "primer cuarto", "segundo cuarto", "tercer cuarto", "cuarto cuarto",
        "prorroga", "pr\u00f3rroga", "tiempo extra",
    ]):
        return "period_events"

    if any(x in q for x in [
        "quien gano", "quien gan\u00f3", "resultado",
        "marcador", "gano el partido", "gan\u00f3 el partido",
    ]):
        return "game_winner"

    if any(x in q for x in [
        "puntos", "rebotes", "asistencias", "tapones",
        "robos", "perdidas", "p\u00e9rdidas", "triples",
        "minutos", "faltas", "tiros libres",
        "porcentaje de tiro", "porcentaje de campo",
        "porcentaje de triples", "porcentaje de tiros libres",
        "rebotes ofensivos", "rebotes defensivos",
        "plus minus", "plusminus", "+/-",
        "tiros de campo",
    ]):
        return "player_stat"

    return "semantic_open"
