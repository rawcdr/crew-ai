"""Abstract base class defining the shared interface for all log anomaly agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Union

from schemas.agent_output import AgentOutput


class BaseLogAgent(ABC):
    """Common contract that HDFS, BGL, and OpenStack anomaly agents must implement."""

    agent_id: str
    dataset: str

    def __init__(self, config_path: Optional[Union[str, Path]] = None) -> None:
        self.config_path = Path(config_path) if config_path is not None else None

    @abstractmethod
    def preprocess(self, force: bool = False) -> dict[str, Any]:
        """Ingest raw logs, parse structured fields, and persist processed datasets."""

    @abstractmethod
    def detect(
        self,
        model_name: Optional[str] = None,
        train_if_missing: bool = True,
    ) -> dict[str, Any]:
        """Run anomaly detection (inference or training + inference) on processed data."""

    @abstractmethod
    def evaluate(self, model_name: Optional[str] = None) -> dict[str, Any]:
        """Evaluate model predictions against ground truth when labels are available."""

    @abstractmethod
    def run(
        self,
        model_name: Optional[str] = None,
        train: bool = False,
        force_preprocess: bool = False,
    ) -> AgentOutput:
        """Execute the end-to-end pipeline and return a validated AgentOutput."""
