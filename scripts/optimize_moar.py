#!/usr/bin/env python3
"""Run MOAR (MCTS) optimization on a DocETL pipeline.

This is Step 4 (MOAR path) of the optimization workflow: uses Monte
Carlo Tree Search with 25+ rewrite directives to find Pareto-optimal
pipeline configurations trading off accuracy and cost.

Usage:
    python scripts/optimize_moar.py --config pipeline.yaml \\
        --eval-file eval.py --metric-key accuracy
    python scripts/optimize_moar.py --config pipeline.yaml \\
        --eval-file eval.py --metric-key f1 \\
        --max-iterations 30 --models gpt-4o-mini gpt-4o
    python scripts/optimize_moar.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.optimizer.moar_optimizer import MOAROptimizer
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
        help="Path to the baseline pipeline YAML configuration.",
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        required=True,
        help="Path to Python file with @register_eval evaluation function.",
    )
    parser.add_argument(
        "--metric-key",
        type=str,
        required=True,
        help="Key from the eval function's return dict to optimize.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=20,
        help="Number of MCTS iterations to run (default: 20).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gpt-4o-mini", "gpt-4o"],
        help="LLM models the optimizer can try (default: gpt-4o-mini gpt-4o).",
    )
    parser.add_argument(
        "--exploration-weight",
        type=float,
        default=1.414,
        help="UCB exploration constant (default: 1.414).",
    )
    parser.add_argument(
        "--rewrite-model",
        type=str,
        default="gpt-4o",
        help="LLM model for the reasoning agent (default: gpt-4o).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save results (default: output/{pipeline_name}).",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=None,
        help="Maximum parallel execution threads.",
    )
    parser.add_argument(
        "--preference",
        type=str,
        default="accuracy",
        choices=["accuracy", "cost", "balanced"],
        help="Which plan to highlight from the Pareto frontier (default: accuracy).",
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

    optimizer = MOAROptimizer(
        yaml_path=args.config,
        evaluation_file=args.eval_file,
        metric_key=args.metric_key,
        max_iterations=args.max_iterations,
        available_models=args.models,
        exploration_weight=args.exploration_weight,
        rewrite_model=args.rewrite_model,
        output_dir=args.output_dir,
        max_threads=args.max_threads,
    )

    results = optimizer.optimize()

    # Report results
    frontier_plans = optimizer.get_frontier_plans()
    best_plan = optimizer.get_best_plan(preference=args.preference)

    logger.info("=" * 60)
    logger.info("MOAR Optimization Complete")
    logger.info("=" * 60)
    logger.info("  Pareto frontier plans: %d", len(frontier_plans))
    logger.info("  Total optimization cost: $%.4f", results.get("total_cost", 0))
    logger.info("  Iterations completed: %d", results.get("iterations", 0))
    logger.info("")

    if frontier_plans:
        logger.info("Pareto Frontier:")
        for i, plan in enumerate(frontier_plans, 1):
            logger.info(
                "  %d. Accuracy: %.4f | Cost: $%.4f | %s",
                i,
                plan.get("accuracy", 0),
                plan.get("cost", 0),
                plan.get("yaml_path", ""),
            )

    if best_plan:
        logger.info("")
        logger.info("Recommended plan (%s preference):", args.preference)
        logger.info("  Accuracy: %.4f", best_plan.get("accuracy", 0))
        logger.info("  Cost: $%.4f", best_plan.get("cost", 0))
        logger.info("  YAML: %s", best_plan.get("yaml_path", ""))

    logger.info("=" * 60)

    # Save summary
    summary_path = optimizer.output_dir / "optimization_summary.json"
    optimizer.output_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(
            {
                "frontier_plans": frontier_plans,
                "recommended": best_plan,
                "total_cost": results.get("total_cost", 0),
                "iterations": results.get("iterations", 0),
            },
            f,
            indent=2,
            default=str,
        )
    logger.info("Summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
