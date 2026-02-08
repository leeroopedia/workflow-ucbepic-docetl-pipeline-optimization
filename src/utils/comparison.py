"""Pipeline comparison utilities.

Provides tools for comparing baseline and optimized pipeline outputs
to quantify improvements in accuracy, cost, and other metrics.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def compare_pipelines(
    baseline_output: str | Path,
    optimized_output: str | Path,
    baseline_cost: float,
    optimized_cost: float,
    evaluation_func: Any | None = None,
) -> dict[str, Any]:
    """Compare baseline and optimized pipeline results.

    Args:
        baseline_output: Path to baseline pipeline output JSON.
        optimized_output: Path to optimized pipeline output JSON.
        baseline_cost: Total LLM API cost of baseline run.
        optimized_cost: Total LLM API cost of optimized run.
        evaluation_func: Optional evaluation function to compute
            quality metrics on both outputs.

    Returns:
        Comparison report dictionary with cost and quality deltas.
    """
    baseline_data = _load_output(baseline_output)
    optimized_data = _load_output(optimized_output)

    report: dict[str, Any] = {
        "baseline": {
            "output_path": str(baseline_output),
            "record_count": len(baseline_data),
            "cost": baseline_cost,
        },
        "optimized": {
            "output_path": str(optimized_output),
            "record_count": len(optimized_data),
            "cost": optimized_cost,
        },
        "cost_delta": {
            "absolute": optimized_cost - baseline_cost,
            "relative": (
                (optimized_cost - baseline_cost) / baseline_cost
                if baseline_cost > 0
                else 0.0
            ),
            "savings_pct": (
                (1 - optimized_cost / baseline_cost) * 100
                if baseline_cost > 0
                else 0.0
            ),
        },
    }

    # Run evaluation if provided
    if evaluation_func is not None:
        try:
            baseline_metrics = evaluation_func(str(baseline_output))
            optimized_metrics = evaluation_func(str(optimized_output))

            report["baseline"]["metrics"] = baseline_metrics
            report["optimized"]["metrics"] = optimized_metrics

            # Compute metric deltas
            metric_deltas = {}
            for key in baseline_metrics:
                if key in optimized_metrics:
                    b_val = baseline_metrics[key]
                    o_val = optimized_metrics[key]
                    if isinstance(b_val, (int, float)) and isinstance(
                        o_val, (int, float)
                    ):
                        metric_deltas[key] = {
                            "baseline": b_val,
                            "optimized": o_val,
                            "delta": o_val - b_val,
                        }
            report["metric_deltas"] = metric_deltas
        except Exception as e:
            logger.error("Evaluation failed: %s", e)
            report["evaluation_error"] = str(e)

    return report


def format_comparison_report(report: dict[str, Any]) -> str:
    """Format a comparison report as a readable string.

    Args:
        report: Comparison report from ``compare_pipelines``.

    Returns:
        Formatted multi-line string.
    """
    lines = [
        "=" * 60,
        "Pipeline Comparison Report",
        "=" * 60,
        "",
        "--- Baseline ---",
        f"  Output: {report['baseline']['output_path']}",
        f"  Records: {report['baseline']['record_count']}",
        f"  Cost: ${report['baseline']['cost']:.4f}",
        "",
        "--- Optimized ---",
        f"  Output: {report['optimized']['output_path']}",
        f"  Records: {report['optimized']['record_count']}",
        f"  Cost: ${report['optimized']['cost']:.4f}",
        "",
        "--- Cost Analysis ---",
        f"  Cost change: ${report['cost_delta']['absolute']:+.4f}",
        f"  Savings: {report['cost_delta']['savings_pct']:.1f}%",
    ]

    if "metric_deltas" in report:
        lines.extend(["", "--- Quality Metrics ---"])
        for metric, values in report["metric_deltas"].items():
            lines.append(
                f"  {metric}: {values['baseline']:.4f} -> "
                f"{values['optimized']:.4f} ({values['delta']:+.4f})"
            )

    if "evaluation_error" in report:
        lines.extend([
            "",
            f"  [Evaluation error: {report['evaluation_error']}]",
        ])

    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)


def _load_output(path: str | Path) -> list[dict]:
    """Load pipeline output JSON."""
    path = Path(path)
    if not path.exists():
        logger.warning("Output file not found: %s", path)
        return []
    with open(path) as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]
