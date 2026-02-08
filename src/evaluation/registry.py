"""Evaluation function registry for pipeline optimization.

Provides the @register_eval decorator and loader used by the MOAR
optimizer to score pipeline outputs during search.
"""

import importlib.util
import inspect
import logging
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Type alias for evaluation functions
EvalFunc = Callable[[str, str], dict[str, Any]]


def register_eval(func: EvalFunc) -> EvalFunc:
    """Decorator to mark a function as a DocETL evaluation function.

    The decorated function must accept two positional arguments:
      - dataset_file_path (str): Path to the original dataset file.
      - results_file_path (str): Path to the pipeline output file.

    And return a dictionary mapping metric names to numeric scores.

    Args:
        func: The evaluation function to register.

    Returns:
        The same function with a ``_docetl_eval`` attribute set to True.

    Example:
        >>> @register_eval
        ... def my_eval(dataset_file_path: str, results_file_path: str) -> dict:
        ...     # Compare results to ground truth
        ...     return {"accuracy": 0.85, "f1": 0.82}
    """
    func._docetl_eval = True  # type: ignore[attr-defined]
    return func


def load_evaluation_function(
    eval_file_path: str | Path,
    dataset_file_path: str | Path,
) -> Callable[[str], dict[str, Any]]:
    """Load a @register_eval decorated function from a Python file.

    The loaded function is partially applied with the dataset path,
    returning a callable that only needs the results file path.

    Args:
        eval_file_path: Path to the Python file containing the evaluation function.
        dataset_file_path: Path to the original dataset file.

    Returns:
        A callable that takes a results file path and returns a metrics dict.

    Raises:
        FileNotFoundError: If the evaluation file does not exist.
        ValueError: If no @register_eval function is found in the file.
    """
    eval_file_path = Path(eval_file_path)
    dataset_file_path = str(dataset_file_path)

    if not eval_file_path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {eval_file_path}"
        )

    logger.info("Loading evaluation function from %s", eval_file_path)

    # Dynamically load the module
    spec = importlib.util.spec_from_file_location(
        f"eval_module_{eval_file_path.stem}",
        eval_file_path,
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load module from {eval_file_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Find the decorated function
    eval_func = None
    for name, obj in inspect.getmembers(module, inspect.isfunction):
        if getattr(obj, "_docetl_eval", False):
            if eval_func is not None:
                logger.warning(
                    "Multiple @register_eval functions found in %s. "
                    "Using '%s', ignoring '%s'.",
                    eval_file_path,
                    eval_func.__name__,
                    name,
                )
            else:
                eval_func = obj

    if eval_func is None:
        raise ValueError(
            f"No @register_eval decorated function found in {eval_file_path}. "
            "Decorate your evaluation function with @register_eval."
        )

    logger.info("Loaded evaluation function: %s", eval_func.__name__)

    # Return partially applied function
    def wrapped_eval(results_file_path: str) -> dict[str, Any]:
        return eval_func(dataset_file_path, results_file_path)

    return wrapped_eval
