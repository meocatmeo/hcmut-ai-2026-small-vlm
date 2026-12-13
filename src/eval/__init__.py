"""Official BTC evaluation scorer, reward function, error diagnostic analyzer, and A/B comparator."""

from typing import Any

from .error_analyzer import analyze_errors, format_error_report
from .scorer import (
    compute_btc_reward,
    evaluate_predictions,
    flatten_leaves,
    normalize_key,
    parse_model_output,
    score_part1_sample,
    score_part2_sample,
    values_match,
)

__all__ = [
    "analyze_errors",
    "compare_run_records",
    "compute_btc_reward",
    "evaluate_predictions",
    "flatten_leaves",
    "format_comparison_report",
    "format_error_report",
    "normalize_key",
    "parse_model_output",
    "score_part1_sample",
    "score_part2_sample",
    "values_match",
]


def __getattr__(name: str) -> Any:
    # Lazy import avoids runpy RuntimeWarning when running `python -m src.eval.compare_runs`
    if name in ("compare_run_records", "format_comparison_report"):
        from .compare_runs import compare_run_records, format_comparison_report

        return compare_run_records if name == "compare_run_records" else format_comparison_report
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
