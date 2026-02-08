#!/usr/bin/env python3
"""Compare baseline and optimized pipeline results.

This is Step 5 of the optimization workflow: review the quality and
cost differences between baseline and optimized pipeline outputs.

Usage:
    python scripts/compare_results.py \\
        --baseline-output output/baseline.json --baseline-cost 0.15 \\
        --optimized-output output/optimized.json --optimized-cost 0.08
    python scripts/compare_results.py \\
        --baseline-output output/baseline.json --baseline-cost 0.15 \\
        --optimized-output output/optimized.json --optimized-cost 0.08 \\
        --eval-file eval.py --dataset data/input.json
    python scripts/compare_results.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.registry import load_evaluation_function
from src.utils.comparison import compare_pipelines, format_comparison_report
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--baseline-output",
        type=str,
        required=True,
        help="Path to baseline pipeline output JSON.",
    )
    parser.add_argument(
        "--baseline-cost",
        type=float,
        required=True,
        help="Total LLM API cost of baseline run (USD).",
    )
    parser.add_argument(
        "--optimized-output",
        type=str,
        required=True,
        help="Path to optimized pipeline output JSON.",
    )
    parser.add_argument(
        "--optimized-cost",
        type=float,
        required=True,
        help="Total LLM API cost of optimized run (USD).",
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        default=None,
        help="Path to @register_eval evaluation file for quality comparison.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to original dataset (required if --eval-file is used).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO).",
    )
    args = parser.parse_args()

    setup_logging(level=args.log_level)

    # Load evaluation function if provided
    eval_func = None
    if args.eval_file:
        if not args.dataset:
            logger.error("--dataset is required when --eval-file is provided")
            sys.exit(1)
        eval_func = load_evaluation_function(args.eval_file, args.dataset)

    # Compare pipelines
    report = compare_pipelines(
        baseline_output=args.baseline_output,
        optimized_output=args.optimized_output,
        baseline_cost=args.baseline_cost,
        optimized_cost=args.optimized_cost,
        evaluation_func=eval_func,
    )

    # Print report
    print(format_comparison_report(report))


if __name__ == "__main__":
    main()
