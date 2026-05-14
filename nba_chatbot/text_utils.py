"""Utilidades de texto y similitud usadas en todo el motor."""

from __future__ import annotations

import re
import unicodedata

import numpy as np


def normalize_text(text: str) -> str:
    """Lowercase + quita acentos + colapsa espacios y puntuacion."""
    text = str(text).lower().strip()
    text = "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )
    text = re.sub(r"[^a-z0-9\s/@%+\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_for_f1(text: str) -> list[str]:
    return normalize_text(text).split()


def compute_token_f1(prediction: str, gold: str) -> float:
    """F1 a nivel de token entre dos strings (mismo criterio que el notebook)."""
    pred_tokens = tokenize_for_f1(prediction)
    gold_tokens = tokenize_for_f1(gold)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_count: dict[str, int] = {}
    gold_count: dict[str, int] = {}

    for t in pred_tokens:
        pred_count[t] = pred_count.get(t, 0) + 1
    for t in gold_tokens:
        gold_count[t] = gold_count.get(t, 0) + 1

    overlap = 0
    for t in pred_count:
        if t in gold_count:
            overlap += min(pred_count[t], gold_count[t])

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def cosine_top_k(query_embedding: np.ndarray, matrix: np.ndarray, k: int = 5):
    """Asume embeddings ya normalizados; devuelve (indices, scores) top-k."""
    scores = matrix @ query_embedding
    top_idx = np.argsort(-scores)[:k]
    return top_idx, scores[top_idx]
