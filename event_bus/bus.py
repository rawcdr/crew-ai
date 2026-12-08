"""Thread-safe in-process Event Bus for normalized LOGPULSE anomaly events."""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Set, Union

from pydantic import ValidationError

from schemas.events import NormalizedEvent

logger = logging.getLogger("logpulse.event_bus")

EventHandler = Callable[[NormalizedEvent], None]


@dataclass
class _Subscription:
    subscriber_id: str
    handler: EventHandler
    filter_sources: Optional[Set[str]] = None


class InMemoryEventBus:
    """In-process publish/subscribe bus and queue with Pydantic validation and history."""

    def __init__(self, max_history: Optional[int] = None) -> None:
        self._lock = threading.RLock()
        self._history: List[NormalizedEvent] = []
        self._queue: Deque[NormalizedEvent] = deque()
        self._rejected: List[Dict[str, Any]] = []
        self._subscriptions: Dict[str, _Subscription] = {}
        self._max_history = max_history

    def subscribe(
        self,
        subscriber_id: str,
        handler: EventHandler,
        filter_sources: Optional[Iterable[str]] = None,
    ) -> None:
        """Register an independent subscriber callback."""
        sources = {s.lower() for s in filter_sources} if filter_sources is not None else None
        with self._lock:
            self._subscriptions[subscriber_id] = _Subscription(
                subscriber_id=subscriber_id,
                handler=handler,
                filter_sources=sources,
            )

    def unsubscribe(self, subscriber_id: str) -> bool:
        """Remove a registered subscriber by ID."""
        with self._lock:
            return self._subscriptions.pop(subscriber_id, None) is not None

    def publish(self, event: Union[NormalizedEvent, Dict[str, Any]]) -> Optional[NormalizedEvent]:
        """Validate, store, queue, and broadcast a normalized event.

        Returns the validated ``NormalizedEvent`` or ``None`` if validation fails
        (invalid payloads are recorded in ``rejected_events`` without crashing).
        """
        try:
            validated = (
                event
                if isinstance(event, NormalizedEvent)
                else NormalizedEvent.model_validate(event)
            )
        except ValidationError as exc:
            logger.warning("Rejected invalid event on bus: %s", exc)
            with self._lock:
                self._rejected.append({"raw": event, "error": str(exc)})
            return None

        with self._lock:
            self._history.append(validated)
            if self._max_history is not None and len(self._history) > self._max_history:
                self._history = self._history[-self._max_history :]
            self._queue.append(validated)
            subs = list(self._subscriptions.values())

        for sub in subs:
            if sub.filter_sources is not None:
                if (
                    validated.agent_name.lower() not in sub.filter_sources
                    and validated.source.lower() not in sub.filter_sources
                ):
                    continue
            try:
                sub.handler(validated)
            except Exception as exc:  # pragma: no cover - defensive isolation per subscriber
                logger.exception("Subscriber %s raised an error: %s", sub.subscriber_id, exc)

        return validated

    def publish_batch(
        self, events: Iterable[Union[NormalizedEvent, Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """Publish an iterable of events, returning accepted and rejected counts."""
        accepted: List[NormalizedEvent] = []
        rejected_count = 0
        for ev in events:
            res = self.publish(ev)
            if res is not None:
                accepted.append(res)
            else:
                rejected_count += 1
        return {"accepted": len(accepted), "rejected": rejected_count, "events": accepted}

    def consume(self, max_items: Optional[int] = None) -> List[NormalizedEvent]:
        """Pop pending events from the FIFO consumption queue."""
        consumed: List[NormalizedEvent] = []
        with self._lock:
            while self._queue and (max_items is None or len(consumed) < max_items):
                consumed.append(self._queue.popleft())
        return consumed

    def history(
        self,
        source: Optional[str] = None,
        severity: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[NormalizedEvent]:
        """Return historical events optionally filtered by source/agent and severity."""
        with self._lock:
            items = list(self._history)
        if source is not None:
            s_low = source.lower()
            items = [
                e for e in items if e.agent_name.lower() == s_low or e.source.lower() == s_low
            ]
        if severity is not None:
            sev_low = severity.lower()
            items = [e for e in items if e.severity == sev_low]
        if limit is not None:
            items = items[-limit:]
        return items

    def rejected_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._rejected)

    def clear(self) -> None:
        with self._lock:
            self._history.clear()
            self._queue.clear()
            self._rejected.clear()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_published": len(self._history),
                "pending_queue": len(self._queue),
                "rejected_count": len(self._rejected),
                "subscribers": list(self._subscriptions.keys()),
            }
