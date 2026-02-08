"""Pipeline configuration loading and validation.

Handles parsing YAML pipeline configs and validating required fields
for both baseline execution and optimization workflows.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

REQUIRED_TOP_LEVEL_KEYS = {"datasets", "operations", "pipeline"}
REQUIRED_MOAR_OPTIMIZER_KEYS = {
    "save_dir",
    "available_models",
    "evaluation_file",
    "metric_key",
    "max_iterations",
    "model",
}


def load_pipeline_config(yaml_path: str | Path) -> dict[str, Any]:
    """Load and parse a YAML pipeline configuration.

    Args:
        yaml_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Pipeline config not found: {yaml_path}")

    logger.info("Loading pipeline config from %s", yaml_path)
    with open(yaml_path) as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Empty configuration file: {yaml_path}")

    return config


def validate_config(
    config: dict[str, Any],
    mode: str = "run",
) -> list[str]:
    """Validate a pipeline configuration for completeness.

    Args:
        config: Parsed pipeline configuration dictionary.
        mode: Validation mode - "run" for execution, "optimize_v1" for V1
              optimization, "optimize_moar" for MOAR optimization.

    Returns:
        List of validation error messages. Empty list means valid.
    """
    errors: list[str] = []

    # Check top-level keys
    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in config:
            errors.append(f"Missing required top-level key: '{key}'")

    # Validate datasets section
    datasets = config.get("datasets", {})
    if not datasets:
        errors.append("No datasets defined")
    for name, ds in datasets.items():
        if "type" not in ds:
            errors.append(f"Dataset '{name}' missing 'type' field")
        if "path" not in ds:
            errors.append(f"Dataset '{name}' missing 'path' field")

    # Validate operations section
    operations = config.get("operations", [])
    if not operations:
        errors.append("No operations defined")
    for op in operations:
        if "name" not in op:
            errors.append("Operation missing 'name' field")
        if "type" not in op:
            errors.append(f"Operation '{op.get('name', '?')}' missing 'type' field")

    # Validate pipeline section
    pipeline = config.get("pipeline", {})
    steps = pipeline.get("steps", [])
    if not steps:
        errors.append("Pipeline has no steps defined")

    output = pipeline.get("output", {})
    if not output:
        errors.append("Pipeline has no output configuration")

    # Mode-specific validation
    if mode == "optimize_v1":
        optimize_flags = [
            op.get("name")
            for op in operations
            if op.get("optimize", False)
        ]
        if not optimize_flags:
            errors.append(
                "V1 optimization requires at least one operation with "
                "'optimize: true'"
            )

    elif mode == "optimize_moar":
        optimizer_config = config.get("optimizer_config", {})
        if not optimizer_config:
            errors.append("MOAR optimization requires 'optimizer_config' section")
        else:
            for key in REQUIRED_MOAR_OPTIMIZER_KEYS:
                if key not in optimizer_config:
                    errors.append(
                        f"optimizer_config missing required key: '{key}'"
                    )

    if errors:
        for err in errors:
            logger.error("Config validation: %s", err)
    else:
        logger.info("Configuration validated successfully (mode=%s)", mode)

    return errors
