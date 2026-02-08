"""Metric computation utilities for pipeline evaluation.

Provides common metric calculations that can be used within
@register_eval functions to score pipeline outputs.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def compute_metrics(
    results_path: str | Path,
    ground_truth_path: str | Path,
    key_field: str,
    value_fields: list[str],
    match_type: str = "exact",
) -> dict[str, float]:
    """Compute accuracy metrics by comparing results to ground truth.

    Args:
        results_path: Path to the pipeline output JSON file.
        ground_truth_path: Path to the ground truth JSON file.
        key_field: Field name used to match records between results
            and ground truth (e.g., "id", "document_id").
        value_fields: Field names to compare for correctness.
        match_type: How to compare values - "exact" for exact string
            match, "contains" for substring match, "numeric" for
            numeric closeness.

    Returns:
        Dictionary with computed metrics including "accuracy",
        "precision", "recall", and per-field accuracy.

    Example:
        >>> metrics = compute_metrics(
        ...     "output.json",
        ...     "ground_truth.json",
        ...     key_field="id",
        ...     value_fields=["category", "sentiment"],
        ... )
        >>> print(metrics)
        {"accuracy": 0.85, "category_accuracy": 0.90, "sentiment_accuracy": 0.80}
    """
    results = _load_json(results_path)
    ground_truth = _load_json(ground_truth_path)

    if not results or not ground_truth:
        logger.warning("Empty results or ground truth file")
        return {"accuracy": 0.0}

    # Index ground truth by key field
    gt_index: dict[str, dict] = {}
    for record in ground_truth:
        key = str(record.get(key_field, ""))
        if key:
            gt_index[key] = record

    total = 0
    correct = 0
    field_correct: dict[str, int] = {f: 0 for f in value_fields}
    field_total: dict[str, int] = {f: 0 for f in value_fields}

    for result in results:
        key = str(result.get(key_field, ""))
        if key not in gt_index:
            continue

        gt_record = gt_index[key]
        total += 1
        all_match = True

        for field in value_fields:
            result_val = result.get(field)
            gt_val = gt_record.get(field)

            if gt_val is None:
                continue

            field_total[field] += 1
            is_match = _compare_values(result_val, gt_val, match_type)

            if is_match:
                field_correct[field] += 1
            else:
                all_match = False

        if all_match:
            correct += 1

    # Compute aggregate metrics
    metrics: dict[str, float] = {
        "accuracy": correct / total if total > 0 else 0.0,
        "matched_records": float(total),
        "total_results": float(len(results)),
        "total_ground_truth": float(len(ground_truth)),
    }

    # Per-field accuracy
    for field in value_fields:
        ft = field_total[field]
        metrics[f"{field}_accuracy"] = (
            field_correct[field] / ft if ft > 0 else 0.0
        )

    return metrics


def _load_json(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSON file and return as list of dicts."""
    path = Path(path)
    if not path.exists():
        logger.error("File not found: %s", path)
        return []

    with open(path) as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    return []


def _compare_values(
    result_val: Any,
    gt_val: Any,
    match_type: str,
) -> bool:
    """Compare a result value against ground truth."""
    if result_val is None:
        return False

    if match_type == "exact":
        return str(result_val).strip().lower() == str(gt_val).strip().lower()
    elif match_type == "contains":
        return str(gt_val).strip().lower() in str(result_val).strip().lower()
    elif match_type == "numeric":
        try:
            return abs(float(result_val) - float(gt_val)) < 0.01
        except (ValueError, TypeError):
            return False
    else:
        return str(result_val) == str(gt_val)
