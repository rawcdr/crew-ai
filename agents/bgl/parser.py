"""Streaming parser and leak-free Drain3 template matcher for BGL console logs."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, Optional, Pattern, Tuple

import joblib
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

logger = logging.getLogger("agents.bgl.parser")

BGL_TIME_FORMAT = "%Y-%m-%d-%H.%M.%S.%f"
LOCATION_RE: Pattern[str] = re.compile(r"^(?P<rack>R\d+)(?:-(?P<mid>M\d+))?(?:-(?P<card>[A-Z]\w*))?")
SUBSYSTEM_TAIL_RE: Pattern[str] = re.compile(
    r"\s+(RAS|NULL)\s+(\S+)\s+(DEBUG|INFO|WARNING|SEVERE|ERROR|FATAL|FAILURE)\s*(.*)$"
)
KNOWN_LEVELS = {"DEBUG", "INFO", "WARNING", "SEVERE", "ERROR", "FATAL", "FAILURE"}


@dataclass(frozen=True)
class ParsedBGLRecord:
    """Structured representation of a single parsed raw BGL log line."""

    line_number: int
    timestamp: Optional[str]
    unix_ts: Optional[int]
    alert_category: Optional[str]
    label: Optional[int]
    node: str
    rack: str
    component: str
    level: str
    message: str
    event_id: str
    event_template: str
    raw_line: str
    is_malformed: bool


def build_drain3_miner(
    sim_th: float = 0.5,
    depth: int = 4,
    max_children: int = 100,
) -> TemplateMiner:
    """Create a configured Drain3 TemplateMiner with BGL-specific masking rules."""
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = float(sim_th)
    cfg.drain_depth = int(depth)
    cfg.drain_max_children = int(max_children)
    cfg.drain_extra_delimiters = ["=", ":", ",", "(", ")", "[", "]"]
    cfg.masking_instructions = [
        MaskingInstruction(r"0x[0-9a-fA-F]+", "HEX"),
        MaskingInstruction(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "IP"),
        MaskingInstruction(r"R\d+-M\d+-N\w*(?:-[A-Z]:J\d+-U\d+)?", "LOC"),
        MaskingInstruction(r"/[\w./-]+", "PATH"),
        MaskingInstruction(r"\b-?\d+\b", "NUM"),
    ]
    return TemplateMiner(config=cfg)


def parse_bgl_timestamp(ts_str: str, unix_ts: Optional[int]) -> Optional[str]:
    """Parse BGL timestamp token into an ISO 8601 UTC timestamp string."""
    try:
        dt = datetime.strptime(ts_str, BGL_TIME_FORMAT).replace(tzinfo=timezone.utc)
        return dt.isoformat()
    except ValueError:
        if unix_ts is not None and unix_ts >= 0:
            try:
                return datetime.fromtimestamp(unix_ts, tz=timezone.utc).isoformat()
            except (OSError, OverflowError, ValueError):
                return None
        return None


class BGLLogParser:
    """Streaming BGL parser supporting training-only Drain3 mining and read-only matching."""

    def __init__(
        self,
        miner: Optional[TemplateMiner] = None,
        sim_th: float = 0.5,
        depth: int = 4,
        max_children: int = 100,
        unknown_event_id: str = "UNK",
    ) -> None:
        self.miner = miner if miner is not None else build_drain3_miner(sim_th, depth, max_children)
        self.unknown_event_id = unknown_event_id
        self._fit_cache: Dict[str, Tuple[str, str]] = {}
        self._match_cache: Dict[str, Tuple[str, str]] = {}

    def extract_fields(self, raw_line: str) -> Optional[Dict[str, object]]:
        """Parse structural BGL header fields without modifying Drain3 state."""
        cleaned = raw_line.rstrip("\r\n")
        stripped = cleaned.strip()
        if not stripped:
            return None

        parts = stripped.split(None, 6)
        if len(parts) < 6:
            return None

        alert_category = parts[0]
        try:
            unix_ts = int(parts[1])
        except ValueError:
            return None

        node_raw = parts[3]
        ts_str = parts[4]
        timestamp = parse_bgl_timestamp(ts_str, unix_ts)
        if timestamp is None:
            return None

        sub_match = SUBSYSTEM_TAIL_RE.search(stripped)
        if sub_match:
            component = sub_match.group(2)
            level = sub_match.group(3)
            message = sub_match.group(4).strip()
        else:
            # Fallback token parsing when subsystem/level differ from standard set
            toks = stripped.split(None, 9)
            if len(toks) < 8:
                return None
            component = toks[7] if len(toks) >= 9 else toks[6]
            level_cand = toks[8] if len(toks) >= 9 else toks[7]
            level = level_cand if level_cand in KNOWN_LEVELS else "UNKNOWN"
            message = toks[9].strip() if len(toks) == 10 else " ".join(toks[8:]).strip()

        rack_match = LOCATION_RE.match(node_raw)
        rack = rack_match.group("rack") if rack_match else "UNKNOWN"
        clean_node = "UNKNOWN" if node_raw in {"-", "NULL", "UNKNOWN_LOCATION", ""} else node_raw
        label = 0 if alert_category == "-" else 1

        return {
            "timestamp": timestamp,
            "unix_ts": unix_ts,
            "alert_category": alert_category,
            "label": label,
            "node": clean_node,
            "rack": rack,
            "component": component,
            "level": level,
            "message": message,
        }

    def assign_template(self, message: str, update_miner: bool = True) -> Tuple[str, str]:
        """Assign a canonical Drain3 event ID and template to a log message.

        When ``update_miner=True`` (training split), Drain3 updates its prefix tree.
        When ``update_miner=False`` (validation, test, or inference), Drain3 runs in
        strictly read-only match mode and unseen messages receive ``unknown_event_id``.
        """
        if update_miner:
            cached = self._fit_cache.get(message)
            if cached is not None:
                return cached
            res = self.miner.add_log_message(message)
            pair = (f"E{res['cluster_id']:04d}", str(res["template_mined"]))
            self._fit_cache[message] = pair
            return pair

        cached = self._match_cache.get(message)
        if cached is not None:
            return cached
        cluster = self.miner.match(message, full_search_strategy="fallback")
        if cluster is None:
            pair = (self.unknown_event_id, "<UNKNOWN>")
        else:
            pair = (f"E{cluster.cluster_id:04d}", str(cluster.get_template()))
        self._match_cache[message] = pair
        return pair

    def parse_line(
        self,
        raw_line: str,
        line_number: int,
        update_miner: bool = True,
    ) -> ParsedBGLRecord:
        """Parse a single raw BGL line into a ``ParsedBGLRecord``."""
        cleaned = raw_line.rstrip("\r\n")
        fields = self.extract_fields(cleaned)
        if fields is None:
            return ParsedBGLRecord(
                line_number=line_number,
                timestamp=None,
                unix_ts=None,
                alert_category=None,
                label=None,
                node="UNKNOWN",
                rack="UNKNOWN",
                component="UNKNOWN",
                level="UNKNOWN",
                message=cleaned.strip(),
                event_id=self.unknown_event_id,
                event_template="<MALFORMED>",
                raw_line=cleaned,
                is_malformed=True,
            )

        msg = str(fields["message"])
        event_id, event_template = self.assign_template(msg, update_miner=update_miner)
        return ParsedBGLRecord(
            line_number=line_number,
            timestamp=str(fields["timestamp"]),
            unix_ts=int(fields["unix_ts"]),  # type: ignore[arg-type]
            alert_category=str(fields["alert_category"]),
            label=int(fields["label"]),  # type: ignore[arg-type]
            node=str(fields["node"]),
            rack=str(fields["rack"]),
            component=str(fields["component"]),
            level=str(fields["level"]),
            message=msg,
            event_id=event_id,
            event_template=event_template,
            raw_line=cleaned,
            is_malformed=False,
        )

    def iter_parse_file(
        self,
        log_path: Path,
        max_lines: Optional[int] = None,
        update_miner: bool = True,
    ) -> Iterator[ParsedBGLRecord]:
        """Stream and parse a raw BGL log file line by line."""
        log_path = Path(log_path)
        if not log_path.exists():
            raise FileNotFoundError(f"Raw BGL log file not found: {log_path}")

        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for idx, line in enumerate(handle, start=1):
                if max_lines is not None and idx > max_lines:
                    break
                yield self.parse_line(line, line_number=idx, update_miner=update_miner)

    def get_templates_table(self) -> list[dict[str, object]]:
        """Return all Drain3 clusters mined during training."""
        rows = [
            {
                "event_id": f"E{cl.cluster_id:04d}",
                "event_template": cl.get_template(),
                "cluster_size": int(cl.size),
            }
            for cl in self.miner.drain.clusters
        ]
        rows.sort(key=lambda r: int(r["cluster_size"]), reverse=True)
        return rows

    def save(self, path: Path) -> None:
        """Persist the frozen Drain3 TemplateMiner for inference-only matching."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "miner": self.miner,
                "unknown_event_id": self.unknown_event_id,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "BGLLogParser":
        """Load a persisted Drain3 TemplateMiner for read-only inference."""
        payload = joblib.load(Path(path))
        return cls(
            miner=payload["miner"],
            unknown_event_id=payload.get("unknown_event_id", "UNK"),
        )
