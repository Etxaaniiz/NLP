"""Evaluacion del motor QA sobre un DataFrame de preguntas."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from .engine import QAEngine, answer_question, get_default_engine
from .text_utils import compute_token_f1, normalize_text


def normalize_eval_text(text: str) -> str:
    text = normalize_text(text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match_score(prediction: str, expected: str) -> float:
    return 1.0 if normalize_eval_text(prediction) == normalize_eval_text(expected) else 0.0


def contains_score(prediction: str, expected: str) -> float:
    return 1.0 if normalize_eval_text(expected) in normalize_eval_text(prediction) else 0.0


def token_f1_score(prediction: str, expected: str) -> float:
    return compute_token_f1(prediction, expected)


def grade_answer(prediction: str, expected: str, match_type: str = "contains") -> dict:
    if match_type == "exact":
        score = exact_match_score(prediction, expected)
    elif match_type == "token_f1":
        score = token_f1_score(prediction, expected)
    else:
        score = contains_score(prediction, expected)

    return {
        "score": float(score),
        "is_correct": bool(score >= 0.999 if match_type != "token_f1" else score >= 0.5),
        "match_type": match_type,
        "prediction_normalized": normalize_eval_text(prediction),
        "expected_normalized": normalize_eval_text(expected),
    }


def _resolve_predict_fn(engine: Optional[QAEngine], db_path: Optional[Union[str, Path]]):
    """Devuelve una funcion ``predict(question) -> str``.

    Prioriza el engine explicito; si no, intenta el engine por defecto
    registrado; si tampoco existe, cae al wrapper ``answer_question(db_path, q)``
    que crea un engine transitorio.
    """
    if engine is not None:
        return engine.answer
    default = get_default_engine()
    if default is not None and (db_path is None or default.db_path == str(db_path)):
        return default.answer
    if db_path is not None:
        return lambda q: answer_question(db_path, q)
    raise ValueError(
        "evaluate_dataset necesita o un 'engine', o un 'db_path', o un engine registrado "
        "con register_default_engine()."
    )


def evaluate_dataset(
    df: pd.DataFrame,
    output_dir: Union[str, Path],
    engine: Optional[QAEngine] = None,
    db_path: Optional[Union[str, Path]] = None,
):
    """Evalua el motor sobre ``df`` y vuelca artefactos a ``output_dir``.

    Mantiene la firma del notebook (``df``, ``db_path``, ``output_dir``) y
    a la vez admite la nueva via ``engine=``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required_cols = {"question", "expected_answer"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas obligatorias: {missing}")

    if "match_type" not in df.columns:
        df["match_type"] = "contains"
    if "category" not in df.columns:
        df["category"] = "general"

    predict_fn = _resolve_predict_fn(engine=engine, db_path=db_path)

    rows = []
    for idx, row in df.iterrows():
        question = row["question"]
        expected = row["expected_answer"]
        match_type = row["match_type"]
        category = row["category"]

        prediction = predict_fn(question)
        grade = grade_answer(prediction, expected, match_type)

        rows.append({
            "id": idx + 1,
            "category": category,
            "question": question,
            "expected_answer": expected,
            "prediction": prediction,
            **grade,
        })

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_dir / "qa_predictions.csv", index=False, encoding="utf-8")

    overall_score = results_df["score"].mean() if len(results_df) else 0.0
    overall_accuracy = results_df["is_correct"].mean() if len(results_df) else 0.0

    by_category = (
        results_df.groupby("category")
        .agg(
            n_questions=("id", "count"),
            avg_score=("score", "mean"),
            accuracy=("is_correct", "mean"),
        )
        .reset_index()
    )
    by_category.to_csv(
        output_dir / "qa_accuracy_by_category.csv",
        index=False,
        encoding="utf-8",
    )

    errors_df = results_df.loc[~results_df["is_correct"]].copy()
    errors_df.to_csv(output_dir / "qa_errors.csv", index=False, encoding="utf-8")

    summary = {
        "n_questions": int(len(results_df)),
        "n_correct": int(results_df["is_correct"].sum()),
        "n_incorrect": int((~results_df["is_correct"]).sum()),
        "overall_accuracy": round(float(overall_accuracy), 4),
        "overall_score": round(float(overall_score), 4),
        "categories": by_category.to_dict(orient="records"),
    }

    with open(output_dir / "qa_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    report = []
    report.append("# Evaluaci\u00f3n del motor QA NBA\n")
    report.append(f"- N\u00famero de preguntas: **{summary['n_questions']}**")
    report.append(f"- Aciertos: **{summary['n_correct']}**")
    report.append(f"- Fallos: **{summary['n_incorrect']}**")
    report.append(f"- Accuracy global: **{summary['overall_accuracy']:.4f}**")
    report.append(f"- Score medio global: **{summary['overall_score']:.4f}**\n")
    report.append("## Accuracy por categor\u00eda\n")
    report.append(
        by_category.to_markdown(index=False) if len(by_category) else "No hay datos."
    )
    report.append("\n## Ejemplos de errores\n")
    if len(errors_df):
        report.append(
            errors_df[["category", "question", "expected_answer", "prediction", "score"]]
            .head(10)
            .to_markdown(index=False)
        )
    else:
        report.append("No se detectaron errores en este conjunto.")
    (output_dir / "qa_eval_report.md").write_text("\n".join(report), encoding="utf-8")

    print("Evaluaci\u00f3n completada")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    return results_df, by_category, errors_df, summary
