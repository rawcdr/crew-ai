"""Shared utilities for OpenStack config loading, logging, seeding, and device selection."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve project-relative filesystem paths."""
    cfg_file = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not cfg_file.is_absolute():
        cfg_file = (PROJECT_ROOT / cfg_file).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"OpenStack config file not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as handle:
        config: Dict[str, Any] = yaml.safe_load(handle)

    paths = config.get("paths", {})
    resolved_paths: Dict[str, str] = {}
    for key, raw_val in paths.items():
        if raw_val is None:
            continue
        p = Path(raw_val)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        resolved_paths[key] = str(p)
    config["resolved_paths"] = resolved_paths
    config["config_path"] = str(cfg_file)
    return config


def setup_logging(
    logs_dir: Optional[Union[str, Path]] = None,
    level: str = "INFO",
    log_to_file: bool = True,
    logger_name: str = "agents.openstack",
) -> logging.Logger:
    """Configure structured console and optional file logging for the OpenStack agent."""
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_to_file and logs_dir is not None:
        log_path = Path(logs_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / "openstack_agent.log", encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def set_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(preference: str = "auto") -> torch.device:
    """Detect and select CUDA or CPU device according to configuration preference."""
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device explicitly requested in config, but CUDA is not available.")
        return torch.device("cuda")
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device preference: {preference!r}. Expected 'auto', 'cuda', or 'cpu'.")
