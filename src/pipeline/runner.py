"""Pipeline execution wrapper around DocETL's DSLRunner.

Provides a simplified interface for running baseline and optimized
pipelines, with cost tracking and output management.
"""

import json
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class PipelineRunner:
    """Executes DocETL pipelines and tracks results.

    Wraps DocETL's DSLRunner to provide a consistent interface for
    running both baseline and optimized pipeline configurations.

    Args:
        config: Pipeline configuration dictionary (parsed YAML).
        max_threads: Maximum number of parallel execution threads.
            Defaults to None (DocETL decides).

    Example:
        >>> config = load_pipeline_config("pipeline.yaml")
        >>> runner = PipelineRunner(config, max_threads=4)
        >>> cost = runner.run()
        >>> print(f"Total cost: ${cost:.4f}")
    """

    def __init__(
        self,
        config: dict[str, Any],
        max_threads: int | None = None,
    ) -> None:
        self.config = config
        self.max_threads = max_threads
        self.total_cost: float = 0.0
        self._runner = None

    def run(self) -> float:
        """Execute the pipeline and return total LLM API cost.

        Returns:
            Total cost in USD for all LLM API calls made during execution.

        Raises:
            ImportError: If docetl is not installed.
            RuntimeError: If pipeline execution fails.
        """
        try:
            from docetl.runner import DSLRunner
        except ImportError as e:
            raise ImportError(
                "docetl is required to run pipelines. "
                "Install with: pip install docetl"
            ) from e

        logger.info("Initializing pipeline runner...")
        self._runner = DSLRunner(
            config=self.config,
            max_threads=self.max_threads,
        )

        logger.info("Executing pipeline...")
        try:
            self.total_cost = self._runner.load_run_save()
        except Exception as e:
            logger.error("Pipeline execution failed: %s", e)
            raise RuntimeError(f"Pipeline execution failed: {e}") from e

        logger.info("Pipeline completed. Total cost: $%.4f", self.total_cost)
        return self.total_cost

    @staticmethod
    def run_from_yaml(
        yaml_path: str | Path,
        max_threads: int | None = None,
    ) -> float:
        """Load and run a pipeline directly from a YAML file.

        Args:
            yaml_path: Path to the pipeline YAML configuration.
            max_threads: Maximum parallel threads.

        Returns:
            Total LLM API cost.
        """
        from docetl.runner import DSLRunner

        yaml_path = Path(yaml_path)
        logger.info("Running pipeline from %s", yaml_path)

        with open(yaml_path) as f:
            config = yaml.safe_load(f)

        runner = DSLRunner(config=config, max_threads=max_threads)
        cost = runner.load_run_save()
        logger.info("Pipeline completed. Total cost: $%.4f", cost)
        return cost

    def get_output(self) -> list[dict[str, Any]] | None:
        """Retrieve the pipeline output data.

        Returns:
            List of output records, or None if pipeline hasn't run yet.
        """
        output_config = self.config.get("pipeline", {}).get("output", {})
        output_path = output_config.get("path")

        if not output_path or not Path(output_path).exists():
            return None

        with open(output_path) as f:
            return json.load(f)
