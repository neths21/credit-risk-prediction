# ============================================================
# src/utils.py
# Shared utilities used across the entire pipeline.
# Centralizing logger/config setup avoids duplication and
# ensures consistent behavior everywhere.
# ============================================================

import logging
import yaml
import os
from pathlib import Path
from typing import Any, Dict


def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured logger for the given module name.
    Using named loggers (by module) makes it easy to trace
    which component produced each log line.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """
    Loads the YAML configuration file into a Python dict.
    Single source of truth for all pipeline parameters.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def ensure_dir(path: str) -> None:
    """Creates directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)
