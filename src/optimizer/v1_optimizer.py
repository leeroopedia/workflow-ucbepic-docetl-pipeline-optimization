"""V1 rule-based pipeline optimizer.

Wraps DocETL's V1 Optimizer which uses rule-based decomposition to
optimize map, reduce, and resolve operations. Analyzes operations,
generates candidate plans (chunking strategies, blocking thresholds),
evaluates against sample data, and selects the best configuration.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class V1Optimizer:
    """Rule-based optimizer for DocETL pipelines.

    The V1 optimizer examines each operation marked with ``optimize: true``
    and applies rule-based strategies:

    - **Map operations**: Tries chunking for long documents, gleaning
      for iterative refinement, and prompt decomposition.
    - **Reduce operations**: Evaluates fold strategies, batch sizes,
      and incremental reduction patterns.
    - **Resolve operations**: Tunes blocking thresholds and comparison
      strategies for entity deduplication.

    Args:
        yaml_path: Path to the pipeline YAML configuration.
        max_threads: Maximum parallel execution threads.
        resume: Whether to resume from a previous optimization checkpoint.
        timeout: Timeout in seconds for individual optimization steps.

    Example:
        >>> optimizer = V1Optimizer("pipeline.yaml", max_threads=4)
        >>> optimized_path = optimizer.optimize()
        >>> print(f"Optimized pipeline saved to: {optimized_path}")
    """

    def __init__(
        self,
        yaml_path: str | Path,
        max_threads: int | None = None,
        resume: bool = False,
        timeout: int = 60,
    ) -> None:
        self.yaml_path = Path(yaml_path)
        self.max_threads = max_threads
        self.resume = resume
        self.timeout = timeout
        self._config: dict[str, Any] | None = None
        self._cost: float = 0.0

    @property
    def config(self) -> dict[str, Any]:
        """Loaded pipeline configuration."""
        if self._config is None:
            with open(self.yaml_path) as f:
                self._config = yaml.safe_load(f)
        return self._config

    def optimize(
        self,
        save_path: str | Path | None = None,
    ) -> Path:
        """Run V1 optimization and save the optimized pipeline.

        Args:
            save_path: Path to save the optimized YAML. Defaults to
                ``{original_name}_optimized.yaml``.

        Returns:
            Path to the optimized YAML configuration file.

        Raises:
            ImportError: If docetl is not installed.
            ValueError: If no operations are marked for optimization.
        """
        try:
            from docetl.runner import DSLRunner
            from docetl.optimizer import Optimizer
        except ImportError as e:
            raise ImportError(
                "docetl is required for optimization. "
                "Install with: pip install docetl"
            ) from e

        # Validate optimize flags exist
        operations = self.config.get("operations", [])
        optimizable = [op for op in operations if op.get("optimize", False)]
        if not optimizable:
            raise ValueError(
                "No operations marked with 'optimize: true'. "
                "Add 'optimize: true' to operations you want to optimize."
            )

        logger.info(
            "Starting V1 optimization for %d operation(s): %s",
            len(optimizable),
            [op["name"] for op in optimizable],
        )

        # Initialize runner and optimizer
        runner = DSLRunner(
            config=self.config,
            max_threads=self.max_threads,
        )

        optimizer = Optimizer(
            runner=runner,
            rewrite_agent_model=self.config.get(
                "optimizer_config", {}
            ).get("rewrite_agent_model", "gpt-4o"),
            judge_agent_model=self.config.get(
                "optimizer_config", {}
            ).get("judge_agent_model", "gpt-4o"),
            litellm_kwargs={},
            resume=self.resume,
            timeout=self.timeout,
        )

        # Run optimization
        self._cost = optimizer.optimize()
        logger.info("Optimization cost: $%.4f", self._cost)

        # Save optimized config
        if save_path is None:
            save_path = self.yaml_path.with_name(
                f"{self.yaml_path.stem}_optimized.yaml"
            )
        save_path = Path(save_path)

        optimizer.save_optimized_config(str(save_path))
        logger.info("Optimized pipeline saved to %s", save_path)

        return save_path

    def get_optimizable_operations(self) -> list[dict[str, Any]]:
        """List operations marked for optimization.

        Returns:
            List of operation configs that have ``optimize: true``.
        """
        return [
            op
            for op in self.config.get("operations", [])
            if op.get("optimize", False)
        ]

    @property
    def optimization_cost(self) -> float:
        """Total cost of the optimization process."""
        return self._cost
