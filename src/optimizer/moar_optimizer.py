"""MOAR (Multi-Objective Agentic Rewrites) optimizer.

Wraps DocETL's V2 MOAR optimizer which uses Monte Carlo Tree Search (MCTS)
with a reasoning agent to explore pipeline rewrites. Tracks a Pareto frontier
of accuracy vs. cost tradeoffs, producing multiple optimal configurations.
"""

import json
import logging
from pathlib import Path
from typing import Any, Callable

import yaml

logger = logging.getLogger(__name__)

# Default MOAR configuration values
DEFAULT_MAX_ITERATIONS = 20
DEFAULT_EXPLORATION_WEIGHT = 1.414
DEFAULT_REWRITE_MODEL = "gpt-4o"
DEFAULT_AVAILABLE_MODELS = ["gpt-4o-mini", "gpt-4o"]


class MOAROptimizer:
    """MCTS-based multi-objective pipeline optimizer.

    The MOAR optimizer uses Monte Carlo Tree Search to explore a space
    of pipeline rewrites by applying 25+ directives:

    - **Structural**: Chaining, operator fusion, map-reduce fusion
    - **Quality**: Gleaning, clarifying instructions, subtask isolation
    - **Efficiency**: Model swapping, compression, cascade filtering
    - **Chunking**: Document chunking, chunk headers, top-K selection

    Each MCTS iteration selects a promising tree path, expands with a
    new directive, simulates (runs + evaluates), and backpropagates
    rewards. The Pareto frontier tracks accuracy-cost tradeoffs.

    Args:
        yaml_path: Path to the pipeline YAML configuration.
        evaluation_file: Path to Python file with @register_eval function.
        metric_key: Which metric from the eval function to optimize.
        max_iterations: Number of MCTS iterations to run.
        available_models: LLM models the optimizer can try.
        exploration_weight: UCB exploration constant (higher = more exploration).
        rewrite_model: LLM model used by the reasoning agent.
        output_dir: Directory to save optimization results.
        max_threads: Maximum parallel execution threads.

    Example:
        >>> optimizer = MOAROptimizer(
        ...     yaml_path="pipeline.yaml",
        ...     evaluation_file="eval.py",
        ...     metric_key="accuracy",
        ...     max_iterations=15,
        ... )
        >>> results = optimizer.optimize()
        >>> for plan in results["frontier_plans"]:
        ...     print(f"Accuracy: {plan['accuracy']:.2f}, Cost: ${plan['cost']:.4f}")
    """

    def __init__(
        self,
        yaml_path: str | Path,
        evaluation_file: str | Path,
        metric_key: str,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        available_models: list[str] | None = None,
        exploration_weight: float = DEFAULT_EXPLORATION_WEIGHT,
        rewrite_model: str = DEFAULT_REWRITE_MODEL,
        output_dir: str | Path | None = None,
        max_threads: int | None = None,
    ) -> None:
        self.yaml_path = Path(yaml_path)
        self.evaluation_file = Path(evaluation_file)
        self.metric_key = metric_key
        self.max_iterations = max_iterations
        self.available_models = available_models or DEFAULT_AVAILABLE_MODELS
        self.exploration_weight = exploration_weight
        self.rewrite_model = rewrite_model
        self.max_threads = max_threads

        if output_dir is None:
            self.output_dir = Path("output") / self.yaml_path.stem
        else:
            self.output_dir = Path(output_dir)

        self._config: dict[str, Any] | None = None
        self._results: dict[str, Any] | None = None

    @property
    def config(self) -> dict[str, Any]:
        """Loaded pipeline configuration."""
        if self._config is None:
            with open(self.yaml_path) as f:
                self._config = yaml.safe_load(f)
        return self._config

    def optimize(self) -> dict[str, Any]:
        """Run MOAR optimization and return results.

        Returns:
            Dictionary containing:
            - ``frontier_plans``: List of Pareto-optimal pipeline configs
            - ``total_cost``: Total optimization cost in USD
            - ``iterations``: Number of MCTS iterations completed
            - ``output_dir``: Path to saved results

        Raises:
            ImportError: If docetl is not installed.
            FileNotFoundError: If evaluation file doesn't exist.
        """
        try:
            from docetl.moar.cli_helpers import run_moar_optimization
        except ImportError as e:
            raise ImportError(
                "docetl is required for MOAR optimization. "
                "Install with: pip install docetl"
            ) from e

        if not self.evaluation_file.exists():
            raise FileNotFoundError(
                f"Evaluation file not found: {self.evaluation_file}"
            )

        logger.info("Starting MOAR optimization...")
        logger.info("  Pipeline: %s", self.yaml_path)
        logger.info("  Evaluation: %s (metric: %s)", self.evaluation_file, self.metric_key)
        logger.info("  Max iterations: %d", self.max_iterations)
        logger.info("  Available models: %s", self.available_models)
        logger.info("  Output: %s", self.output_dir)

        # Build optimizer_config for DocETL
        optimizer_config = {
            "save_dir": str(self.output_dir),
            "available_models": self.available_models,
            "evaluation_file": str(self.evaluation_file),
            "metric_key": self.metric_key,
            "max_iterations": self.max_iterations,
            "model": self.rewrite_model,
            "exploration_weight": self.exploration_weight,
        }

        # Run optimization via DocETL's MOAR integration
        self._results = run_moar_optimization(
            yaml_path=str(self.yaml_path),
            optimizer_config=optimizer_config,
        )

        logger.info(
            "MOAR optimization complete. Found %d frontier plans.",
            len(self._results.get("frontier_plans", [])),
        )

        return self._results

    def optimize_via_cli(self) -> dict[str, Any]:
        """Run MOAR optimization by building and executing a CLI config.

        This approach injects the optimizer_config into the YAML and
        calls the DocETL build command, matching how MOAR is typically
        invoked from the command line.

        Returns:
            Dictionary with optimization results.
        """
        # Inject optimizer_config into the pipeline YAML
        config = self.config.copy()
        config["optimizer_config"] = {
            "save_dir": str(self.output_dir),
            "available_models": self.available_models,
            "evaluation_file": str(self.evaluation_file),
            "metric_key": self.metric_key,
            "max_iterations": self.max_iterations,
            "model": self.rewrite_model,
            "exploration_weight": self.exploration_weight,
        }

        # Write temporary config
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temp_config_path = self.output_dir / "optimization_config.yaml"

        with open(temp_config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        logger.info("Wrote optimization config to %s", temp_config_path)
        logger.info(
            "Run manually with: docetl build %s --optimizer moar",
            temp_config_path,
        )

        return {"config_path": str(temp_config_path)}

    @property
    def results(self) -> dict[str, Any] | None:
        """Results from the most recent optimization run."""
        return self._results

    def get_frontier_plans(self) -> list[dict[str, Any]]:
        """Get Pareto frontier plans from the last optimization.

        Returns:
            List of plan summaries with accuracy, cost, and YAML paths.
        """
        if self._results is None:
            return []
        return self._results.get("frontier_plans", [])

    def get_best_plan(
        self,
        preference: str = "accuracy",
    ) -> dict[str, Any] | None:
        """Get the best plan from the Pareto frontier.

        Args:
            preference: Optimization preference - "accuracy" for highest
                accuracy, "cost" for lowest cost, "balanced" for best
                accuracy-to-cost ratio.

        Returns:
            Plan summary dict, or None if no plans available.
        """
        plans = self.get_frontier_plans()
        if not plans:
            return None

        if preference == "accuracy":
            return max(plans, key=lambda p: p.get("accuracy", 0))
        elif preference == "cost":
            return min(plans, key=lambda p: p.get("cost", float("inf")))
        elif preference == "balanced":
            # Maximize accuracy / cost ratio
            return max(
                plans,
                key=lambda p: (
                    p.get("accuracy", 0) / max(p.get("cost", 0.01), 0.01)
                ),
            )
        else:
            raise ValueError(
                f"Unknown preference: {preference}. "
                "Use 'accuracy', 'cost', or 'balanced'."
            )
