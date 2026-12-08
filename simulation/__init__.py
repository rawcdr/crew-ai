"""End-to-end LOGPULSE multi-agent simulation utilities and controlled synthetic fixtures."""

from simulation.fixtures import (
    build_synthetic_correlation_benchmark,
    build_synthetic_cross_system_events,
)

__all__ = [
    "build_synthetic_cross_system_events",
    "build_synthetic_correlation_benchmark",
]
