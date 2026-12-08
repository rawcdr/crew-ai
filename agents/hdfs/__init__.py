"""HDFS Log Anomaly Detection Agent package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agents.hdfs.agent import HDFSAgent

__all__ = ["HDFSAgent"]


def __getattr__(name: str) -> Any:
    if name == "HDFSAgent":
        from agents.hdfs.agent import HDFSAgent

        return HDFSAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
