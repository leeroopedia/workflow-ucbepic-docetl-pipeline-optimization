"""Evaluation framework for scoring pipeline outputs."""

from src.evaluation.registry import register_eval, load_evaluation_function
from src.evaluation.metrics import compute_metrics

__all__ = ["register_eval", "load_evaluation_function", "compute_metrics"]
