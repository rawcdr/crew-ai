"""Unified configuration loader for the LOGPULSE platform."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLATFORM_CONFIG = PROJECT_ROOT / "configs" / "logpulse.yaml"


def load_platform_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load ``configs/logpulse.yaml`` and `.env` environment settings safely."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    cfg_path = Path(config_path) if config_path is not None else DEFAULT_PLATFORM_CONFIG
    if not cfg_path.is_absolute():
        cfg_path = (PROJECT_ROOT / cfg_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"LOGPULSE config not found: {cfg_path}")

    cfg: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg["project_root"] = str(PROJECT_ROOT)
    cfg["config_path"] = str(cfg_path)

    # Resolve storage URL override from environment
    db_url = os.getenv("LOGPULSE_DATABASE_URL") or cfg.get("storage", {}).get(
        "database_url", "sqlite:///outputs/logpulse.db"
    )
    if db_url.startswith("sqlite:///"):
        raw_db_path = db_url[len("sqlite:///") :]
        db_p = Path(raw_db_path)
        if not db_p.is_absolute():
            db_p = (PROJECT_ROOT / db_p).resolve()
        db_p.parent.mkdir(parents=True, exist_ok=True)
        db_url = f"sqlite:///{db_p.as_posix()}"
    cfg.setdefault("storage", {})["resolved_database_url"] = db_url

    # Resolve agent config paths
    for agent_name, acfg in cfg.get("agents", {}).items():
        raw_p = Path(acfg["config_path"])
        if not raw_p.is_absolute():
            raw_p = (PROJECT_ROOT / raw_p).resolve()
        acfg["resolved_config_path"] = str(raw_p)

    # Resolve platform output dirs
    out_cfg = cfg.setdefault("outputs", {})
    for key in ("platform_dir", "reports_dir"):
        val = out_cfg.get(key, f"outputs/logpulse/{'reports' if key == 'reports_dir' else ''}")
        p = Path(val)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        out_cfg[f"resolved_{key}"] = str(p)

    return cfg
