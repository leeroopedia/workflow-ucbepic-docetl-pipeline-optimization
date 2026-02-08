"""Example evaluation function for sentiment analysis pipeline.

This file demonstrates how to write a @register_eval function for
MOAR optimization. The function compares pipeline output against
a ground truth dataset and returns accuracy metrics.

Usage:
    Referenced in optimizer_config.evaluation_file in the pipeline YAML,
    or passed via --eval-file to scripts/optimize_moar.py.
"""

import json
from typing import Any

# Import from the project's evaluation registry
# When used with docetl directly, use: from docetl.utils_evaluation import register_eval
try:
    from src.evaluation.registry import register_eval
except ImportError:
    from docetl.utils_evaluation import register_eval


@register_eval
def evaluate_sentiment(
    dataset_file_path: str,
    results_file_path: str,
) -> dict[str, Any]:
    """Evaluate sentiment classification accuracy.

    Compares predicted sentiments against ground truth labels in the
    original dataset. Returns multiple metrics for the optimizer to
    choose from.

    Args:
        dataset_file_path: Path to the original dataset JSON file.
            Expected to contain records with 'product_id' and
            'ground_truth_sentiment' fields.
        results_file_path: Path to the pipeline output JSON file.
            Expected to contain records with 'product_id' and
            'overall_sentiment' fields.

    Returns:
        Dictionary of metric names to numeric scores.
    """
    with open(dataset_file_path) as f:
        dataset = json.load(f)

    with open(results_file_path) as f:
        results = json.load(f)

    # Build ground truth index
    gt_sentiments: dict[str, str] = {}
    for record in dataset:
        pid = str(record.get("product_id", ""))
        gt = record.get("ground_truth_sentiment", "")
        if pid and gt:
            gt_sentiments[pid] = gt.lower().strip()

    # Score results
    total = 0
    correct = 0
    positive_correct = 0
    positive_total = 0
    negative_correct = 0
    negative_total = 0

    for result in results:
        pid = str(result.get("product_id", ""))
        predicted = result.get("overall_sentiment", "").lower().strip()

        if pid not in gt_sentiments:
            continue

        ground_truth = gt_sentiments[pid]
        total += 1

        if predicted == ground_truth:
            correct += 1

        # Per-class tracking
        if ground_truth == "positive":
            positive_total += 1
            if predicted == "positive":
                positive_correct += 1
        elif ground_truth == "negative":
            negative_total += 1
            if predicted == "negative":
                negative_correct += 1

    accuracy = correct / total if total > 0 else 0.0
    positive_recall = (
        positive_correct / positive_total if positive_total > 0 else 0.0
    )
    negative_recall = (
        negative_correct / negative_total if negative_total > 0 else 0.0
    )

    return {
        "accuracy": accuracy,
        "positive_recall": positive_recall,
        "negative_recall": negative_recall,
        "total_evaluated": total,
    }
