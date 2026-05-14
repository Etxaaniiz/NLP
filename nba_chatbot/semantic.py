"""Indice semantico de parrafos de cronicas (envoltura sobre los recursos del notebook).

Esta clase es una capa fina alrededor de las tres variables que el notebook ya
construye (`embedding_model`, `semantic_embeddings`, `semantic_index_df`). El
objetivo es no tener que pasar variables globales al motor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .text_utils import cosine_top_k


class SemanticIndex:
    """Wrapper minimo del indice semantico de parrafos.

    Parameters
    ----------
    embedding_model : Any
        Modelo (p. ej. ``sentence_transformers.SentenceTransformer``) capaz de
        codificar consultas con ``encode([...], convert_to_numpy=True,
        normalize_embeddings=True)``.
    embeddings : numpy.ndarray
        Matriz ``(n_chunks, d)`` ya normalizada.
    dataframe : pandas.DataFrame
        Una fila por chunk con al menos las columnas usadas por las respuestas
        narrativas: ``game_date``, ``home_team``, ``away_team``,
        ``paragraph_order`` y la columna de texto del parrafo.
    """

    def __init__(self, embedding_model, embeddings: np.ndarray, dataframe: pd.DataFrame):
        if embeddings.shape[0] != len(dataframe):
            raise ValueError(
                "embeddings y dataframe tienen tama\u00f1os distintos: "
                f"{embeddings.shape[0]} vs {len(dataframe)}"
            )
        self.embedding_model = embedding_model
        self.embeddings = embeddings
        self.dataframe = dataframe.reset_index(drop=True)

    @classmethod
    def from_disk(
        cls,
        index_dir: Path,
        embedding_model,
        embeddings_filename: str = "recap_paragraph_embeddings.npy",
        index_filename: str = "recap_paragraph_index.csv",
    ) -> "SemanticIndex":
        """Construye el indice cargando los artefactos generados por el notebook."""
        index_dir = Path(index_dir)
        df = pd.read_csv(index_dir / index_filename, low_memory=False)
        embeddings = np.load(index_dir / embeddings_filename)
        return cls(embedding_model=embedding_model, embeddings=embeddings, dataframe=df)

    def search(
        self,
        question: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        """Misma logica que ``semantic_search_paragraphs`` del notebook."""
        q_emb = self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]

        idxs, scores = cosine_top_k(
            q_emb,
            self.embeddings,
            k=min(top_k * 10, len(self.embeddings)),
        )

        rows: list[dict] = []
        for idx, score in zip(idxs, scores):
            row = self.dataframe.iloc[int(idx)].to_dict()
            row["score"] = float(score)
            rows.append(row)

        if filters:
            filtered = []
            for r in rows:
                ok = True
                if filters.get("teams"):
                    teams = set(filters["teams"])
                    if r.get("home_team") not in teams and r.get("away_team") not in teams:
                        ok = False
                if filters.get("date_str"):
                    if str(r.get("game_date")) != filters["date_str"]:
                        ok = False
                if ok:
                    filtered.append(r)
            rows = filtered if filtered else rows

        return rows[:top_k]
