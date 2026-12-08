"""OpenStack Log Anomaly Detection Agent package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agents.openstack.agent import OpenStackAgent

__all__ = ["OpenStackAgent"]


def __getattr__(name: str) -> Any:
    if name == "OpenStackAgent":
        from agents.openstack.agent import OpenStackAgent

        return OpenStackAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
