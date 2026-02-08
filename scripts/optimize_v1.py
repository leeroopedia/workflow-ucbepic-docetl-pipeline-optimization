#!/usr/bin/env python3
"""Run V1 rule-based optimization on a DocETL pipeline.

This is Step 4 (V1 path) of the optimization workflow: applies
rule-based decomposition to operations marked with optimize: true.

Usage:
    python scripts/optimize_v1.py --config pipeline.yaml
    python scripts/optimize_v1.py --config pipeline.yaml --save-path optimized.yaml
    python scripts/optimize_v1.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.optimizer.v1_optimizer import V1Optimizer
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the pipeline YAML with operations marked 'optimize: true'.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Path to save optimized pipeline YAML (default: {name}_optimized.yaml).",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=None,
        help="Maximum number of parallel execution threads.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from a previous optimization checkpoint.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Timeout in seconds for individual optimization steps (default: 60).",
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

    optimizer = V1Optimizer(
        yaml_path=args.config,
        max_threads=args.max_threads,
        resume=args.resume,
        timeout=args.timeout,
    )

    # Show what will be optimized
    optimizable = optimizer.get_optimizable_operations()
    logger.info("Operations to optimize:")
    for op in optimizable:
        logger.info("  - %s (type: %s)", op["name"], op["type"])

    # Run optimization
    optimized_path = optimizer.optimize(save_path=args.save_path)

    logger.info("=" * 50)
    logger.info("V1 Optimization Complete")
    logger.info("=" * 50)
    logger.info("  Optimized pipeline: %s", optimized_path)
    logger.info("  Optimization cost:  $%.4f", optimizer.optimization_cost)
    logger.info("=" * 50)
    logger.info("")
    logger.info("Next step: Run the optimized pipeline:")
    logger.info("  python scripts/run_baseline.py --config %s", optimized_path)


if __name__ == "__main__":
    main()
