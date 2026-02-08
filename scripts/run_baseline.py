#!/usr/bin/env python3
"""Run a baseline DocETL pipeline and record its output and cost.

This is Step 1 of the optimization workflow: execute your pipeline
to establish baseline quality and cost before optimization.

Usage:
    python scripts/run_baseline.py --config config/examples/sentiment_pipeline.yaml
    python scripts/run_baseline.py --config pipeline.yaml --max-threads 4
    python scripts/run_baseline.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline.config_loader import load_pipeline_config, validate_config
from src.pipeline.runner import PipelineRunner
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
        help="Path to the pipeline YAML configuration file.",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=None,
        help="Maximum number of parallel execution threads.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO).",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Optional path to write logs to a file.",
    )
    args = parser.parse_args()

    setup_logging(level=args.log_level, log_file=args.log_file)

    # Load and validate config
    logger.info("Loading pipeline configuration: %s", args.config)
    config = load_pipeline_config(args.config)

    errors = validate_config(config, mode="run")
    if errors:
        logger.error("Configuration validation failed:")
        for err in errors:
            logger.error("  - %s", err)
        sys.exit(1)

    # Run the pipeline
    runner = PipelineRunner(config, max_threads=args.max_threads)
    cost = runner.run()

    # Report results
    output_config = config.get("pipeline", {}).get("output", {})
    output_path = output_config.get("path", "N/A")

    logger.info("=" * 50)
    logger.info("Baseline Pipeline Results")
    logger.info("=" * 50)
    logger.info("  Output file: %s", output_path)
    logger.info("  Total cost:  $%.4f", cost)
    logger.info("=" * 50)

    # Save baseline cost for comparison
    baseline_record = {
        "config": args.config,
        "output_path": output_path,
        "total_cost": cost,
    }
    record_path = Path(args.config).with_suffix(".baseline.json")
    with open(record_path, "w") as f:
        json.dump(baseline_record, f, indent=2)
    logger.info("Baseline record saved to %s", record_path)


if __name__ == "__main__":
    main()
