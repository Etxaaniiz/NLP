"""Render markdown del informe unificado y del informe de regresion.

Pensado para pegar en un PR description o un issue de GitHub.
"""

from __future__ import annotations

from typing import List, Optional

from .runner import UnifiedReport


def _fmt(v) -> str:
    if v is None:
        return "_n/d_"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _row(*cells) -> str:
    return "| " + " | ".join(_fmt(c) for c in cells) + " |"


def render_unified_markdown(report: UnifiedReport) -> str:
    agg = report.aggregates
    lines: List[str] = []

    lines.append("# Evaluacion unificada NBA chatbot")
    if report.config:
        lines.append("")
        lines.append("**Config:** `" + repr(report.config) + "`")
    lines.append("")

    # Resumen
    lines.append("## Resumen")
    lines.append("")
    lines.append("| Metrica | Valor |")
    lines.append("|---------|-------|")
    lines.append(_row("Examples", agg.n_examples))
    lines.append(_row("Errores ejecucion", agg.n_errors))
    lines.append(_row("N abstenidos", agg.n_abstained))
    lines.append(_row("N con LLM", agg.n_used_llm))
    if agg.answer_accuracy is not None:
        lines.append(_row("Answer accuracy", agg.answer_accuracy))
        lines.append(_row("Answer avg score", agg.answer_avg_score))
    if agg.routing_accuracy is not None:
        lines.append(_row("Routing accuracy", agg.routing_accuracy))
    ac = agg.abstention_confusion
    if (ac.tp + ac.fp + ac.fn + ac.tn) > 0:
        lines.append(_row("Abstention precision", ac.precision()))
        lines.append(_row("Abstention recall", ac.recall()))
        lines.append(_row("Abstention F1", ac.f1()))

    # Retrieval externo
    if agg.retrieval_metrics is not None:
        lines.append("")
        lines.append("## Retrieval externo")
        lines.append("")
        rm = agg.retrieval_metrics
        lines.append("| k | Recall@k | Hit@k |")
        lines.append("|---|---------|-------|")
        lines.append(_row(1, rm.recall_at_1, rm.hit_at_1))
        lines.append(_row(3, rm.recall_at_3, rm.hit_at_3))
        lines.append(_row(5, rm.recall_at_5, rm.hit_at_5))
        lines.append("")
        lines.append(f"- **MRR**: {_fmt(rm.mrr)}")
        lines.append(f"- **Primary MRR**: {_fmt(rm.primary_mrr)}")

    # Retrieval del motor (lo que cito el LLM)
    if agg.engine_evidence_recall_at_5 is not None:
        lines.append("")
        lines.append("## Evidencia que uso el motor (citada al LLM)")
        lines.append("")
        lines.append(f"- Recall@5 sobre evidencia: **{_fmt(agg.engine_evidence_recall_at_5)}**")
        lines.append(f"- MRR sobre evidencia: **{_fmt(agg.engine_evidence_mrr)}**")
        lines.append(f"- N preguntas con evidencia: {agg.n_with_engine_evidence}")

    # Routing
    if agg.n_per_strategy:
        lines.append("")
        lines.append("## Distribucion de strategies")
        lines.append("")
        lines.append("| Strategy | N |")
        lines.append("|----------|---|")
        for k, v in sorted(agg.n_per_strategy.items()):
            lines.append(_row(k, v))

    if agg.n_per_intent:
        lines.append("")
        lines.append("## Distribucion de intents")
        lines.append("")
        lines.append("| Intent | N |")
        lines.append("|--------|---|")
        for k, v in sorted(agg.n_per_intent.items()):
            lines.append(_row(k, v))

    # Errores
    errors = [r for r in report.per_example if r.answer_is_correct is False]
    if errors:
        lines.append("")
        lines.append(f"## Top errores de respuesta ({min(10, len(errors))} de {len(errors)})")
        lines.append("")
        lines.append("| qid | strategy | abstain | score | question | gold | prediction |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in errors[:10]:
            lines.append(_row(
                r.question_id,
                r.actual_strategy,
                r.actual_abstained,
                r.answer_score,
                r.question[:60],
                (r.gold_answer or "")[:50],
                r.prediction[:80],
            ))

    return "\n".join(lines) + "\n"


def render_regression_markdown(report) -> str:
    lines: List[str] = ["# Regresion vs baseline"]
    if report.baseline_config or report.candidate_config:
        lines.append("")
        lines.append(f"- **baseline**: `{report.baseline_config}`")
        lines.append(f"- **candidate**: `{report.candidate_config}`")
    lines.append("")
    lines.append("## Deltas de metricas")
    lines.append("")
    lines.append("| Metrica | Baseline | Candidate | Delta | %Cambio |")
    lines.append("|---------|----------|-----------|-------|---------|")
    for d in report.metric_deltas:
        pct = (f"{d.pct_change*100:+.2f}%" if d.pct_change is not None else "_n/d_")
        delta_str = (f"{d.delta:+.4f}" if d.delta is not None else "_n/d_")
        lines.append(
            f"| {d.name} | {_fmt(d.baseline)} | {_fmt(d.candidate)} | {delta_str} | {pct} |"
        )

    if report.improved:
        lines.append("")
        lines.append(f"## Mejoradas ({len(report.improved)})")
        for q in report.improved[:20]:
            lines.append(
                f"- `{q.question_id}` {q.field}: "
                f"{_fmt(q.baseline)} -> {_fmt(q.candidate)} - {q.question[:80]}"
            )

    if report.regressed:
        lines.append("")
        lines.append(f"## Empeoradas ({len(report.regressed)})")
        for q in report.regressed[:20]:
            lines.append(
                f"- `{q.question_id}` {q.field}: "
                f"{_fmt(q.baseline)} -> {_fmt(q.candidate)} - {q.question[:80]}"
            )

    if report.strategy_changed:
        lines.append("")
        lines.append(f"## Strategy cambiada ({len(report.strategy_changed)})")
        for q in report.strategy_changed[:20]:
            lines.append(
                f"- `{q.question_id}`: {q.baseline} -> {q.candidate} - {q.question[:80]}"
            )

    if report.abstention_changed:
        lines.append("")
        lines.append(f"## Abstencion cambiada ({len(report.abstention_changed)})")
        for q in report.abstention_changed[:20]:
            lines.append(
                f"- `{q.question_id}`: abstain {q.baseline} -> {q.candidate} - {q.question[:80]}"
            )

    if report.only_in_baseline or report.only_in_candidate:
        lines.append("")
        lines.append("## Diferencia de cobertura")
        if report.only_in_baseline:
            lines.append(f"- Solo en baseline: `{report.only_in_baseline[:10]}`")
        if report.only_in_candidate:
            lines.append(f"- Solo en candidate: `{report.only_in_candidate[:10]}`")

    return "\n".join(lines) + "\n"
