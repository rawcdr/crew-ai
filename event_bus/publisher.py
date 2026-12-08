"""Publisher adapters translating AgentOutput contracts into NormalizedEvent streams."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from event_bus.bus import InMemoryEventBus
from schemas.agent_output import AgentOutput
from schemas.events import NormalizedEvent, normalize_anomaly_event

logger = logging.getLogger("logpulse.event_bus.publisher")


class AgentEventPublisher:
    """Normalizes ``AgentOutput`` records and publishes them to an ``InMemoryEventBus``."""

    def __init__(self, bus: InMemoryEventBus) -> None:
        self.bus = bus

    def publish_agent_output(
        self,
        output: AgentOutput,
        is_synthetic: bool = False,
    ) -> Dict[str, Any]:
        """Validate, normalize, and publish all events from an agent run."""
        published: List[NormalizedEvent] = []
        rejected = 0
        for raw_ev in output.events:
            try:
                norm = normalize_anomaly_event(
                    ev=raw_ev,
                    agent_id=output.agent_id,
                    dataset=output.dataset,
                    is_synthetic=is_synthetic,
                )
            except Exception as exc:
                logger.warning("Failed to normalize event from %s: %s", output.agent_id, exc)
                rejected += 1
                continue
            res = self.bus.publish(norm)
            if res is not None:
                published.append(res)
            else:
                rejected += 1
        return {
            "agent_id": output.agent_id,
            "published": len(published),
            "rejected": rejected,
            "events": published,
        }
