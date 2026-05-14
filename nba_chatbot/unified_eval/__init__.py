"""Evaluacion unificada (paso 7): retrieval + respuesta + routing + regresion.

API publica::

    from nba_chatbot.unified_eval import (
        UnifiedReport, UnifiedExampleResult, UnifiedAggregates,
        evaluate_unified,
        RegressionReport, MetricDelta, compare_reports,
        render_unified_markdown, render_regression_markdown,
    )
"""

from .markdown import render_regression_markdown, render_unified_markdown
from .regression import (
    MetricDelta,
    QuestionChange,
    RegressionReport,
    compare_reports,
)
from .runner import (
    AbstentionConfusion,
    UnifiedAggregates,
    UnifiedExampleResult,
    UnifiedReport,
    evaluate_unified,
)

__all__ = [
    "AbstentionConfusion",
    "UnifiedAggregates",
    "UnifiedExampleResult",
    "UnifiedReport",
    "evaluate_unified",
    "MetricDelta",
    "QuestionChange",
    "RegressionReport",
    "compare_reports",
    "render_unified_markdown",
    "render_regression_markdown",
]
