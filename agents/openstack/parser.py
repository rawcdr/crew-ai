"""Streaming OpenStack log parser with leak-free Drain3 template matching and telemetry extraction."""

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

logger = logging.getLogger("agents.openstack.parser")

OPENSTACK_LINE_RE: Pattern[str] = re.compile(
    r"^(\S+)\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s+(\d+)\s+(\w+)\s+(\S+)(?:\s+(.*))?$"
)
UUID_RE: Pattern[str] = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)
INSTANCE_RE: Pattern[str] = re.compile(r"\[instance:\s*([0-9a-f-]{36})\]")
SERVER_UUID_RE: Pattern[str] = re.compile(r"/servers/([0-9a-f-]{36})")
REQ_PREFIX_RE: Pattern[str] = re.compile(r"^\[req-[^\]]*\]\s*")
API_RT_RE: Pattern[str] = re.compile(r"\btime:\s*([0-9]+(?:\.[0-9]+)?)")
TOOK_SEC_RE: Pattern[str] = re.compile(r"\bTook\s+([0-9]+(?:\.[0-9]+)?)\s+seconds\b")
HTTP_STATUS_RE: Pattern[str] = re.compile(r"\bstatus:\s*(\d{3})\b")


@dataclass(frozen=True)
class ParsedOpenStackRecord:
    """Structured representation of a single parsed OpenStack log line."""

    source_file: str
    line_number: int
    timestamp: Optional[str]
    unix_ts: Optional[float]
    pid: Optional[int]
    level: str
    component: str
    instance_id: Optional[str]
    api_latency_sec: Optional[float]
    compute_duration_sec: Optional[float]
    http_status: Optional[int]
    event_id: str
    event_template: str
    message: str
    raw_line: str
    is_malformed: bool


def build_drain3_miner(
    sim_th: float = 0.5,
    depth: int = 4,
    max_children: int = 100,
) -> TemplateMiner:
    """Create a Drain3 TemplateMiner configured with OpenStack masking rules."""
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = float(sim_th)
    cfg.drain_depth = int(depth)
    cfg.drain_max_children = int(max_children)
    cfg.drain_extra_delimiters = ["=", ":", ",", "(", ")", "[", "]", '"']
    cfg.masking_instructions = [
        MaskingInstruction(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "UUID"),
        MaskingInstruction(r"\b0x[0-9a-fA-F]+\b", "HEX"),
        MaskingInstruction(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "IP"),
        MaskingInstruction(r"/[\w./-]+", "PATH"),
        MaskingInstruction(r"\b\d+(?:\.\d+)?\b", "NUM"),
    ]
    return TemplateMiner(config=cfg)


def parse_openstack_timestamp(ts_str: str) -> Tuple[Optional[str], Optional[float]]:
    """Convert ``YYYY-MM-DD HH:MM:SS.mmm`` to ISO 8601 UTC string and epoch seconds."""
    try:
        dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        return dt.isoformat(), dt.timestamp()
    except ValueError:
        return None, None


class OpenStackLogParser:
    """Streaming parser for OpenStack Nova logs supporting train-only Drain3 mining."""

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
        """Extract structured OpenStack log fields without mutating Drain3 state."""
        cleaned = raw_line.rstrip("\r\n")
        if not cleaned.strip():
            return None

        m = OPENSTACK_LINE_RE.match(cleaned)
        if not m:
            return None

        log_name, ts_tok, pid_tok, level, component, msg = m.groups()
        msg = (msg or "").strip()
        ts_iso, unix_ts = parse_openstack_timestamp(ts_tok)
        if ts_iso is None or unix_ts is None:
            return None

        inst_m = INSTANCE_RE.search(msg) or SERVER_UUID_RE.search(msg)
        instance_id = inst_m.group(1) if inst_m else None

        rt_m = API_RT_RE.search(msg)
        api_latency = float(rt_m.group(1)) if rt_m else None

        took_m = TOOK_SEC_RE.search(msg)
        compute_dur = float(took_m.group(1)) if took_m else None

        st_m = HTTP_STATUS_RE.search(msg)
        http_status = int(st_m.group(1)) if st_m else None

        clean_msg = REQ_PREFIX_RE.sub("", msg)
        template_input = f"{component} {clean_msg}".strip()

        return {
            "log_name": log_name,
            "timestamp": ts_iso,
            "unix_ts": unix_ts,
            "pid": int(pid_tok),
            "level": level,
            "component": component,
            "instance_id": instance_id,
            "api_latency_sec": api_latency,
            "compute_duration_sec": compute_dur,
            "http_status": http_status,
            "message": msg,
            "template_input": template_input,
        }

    def assign_template(self, template_input: str, update_miner: bool = True) -> Tuple[str, str]:
        """Assign Drain3 cluster ID and template (training update vs. frozen read-only match)."""
        if update_miner:
            cached = self._fit_cache.get(template_input)
            if cached is not None:
                return cached
            res = self.miner.add_log_message(template_input)
            pair = (f"E{res['cluster_id']:04d}", str(res["template_mined"]))
            self._fit_cache[template_input] = pair
            return pair

        cached = self._match_cache.get(template_input)
        if cached is not None:
            return cached
        cluster = self.miner.match(template_input, full_search_strategy="fallback")
        if cluster is None:
            pair = (self.unknown_event_id, "<UNKNOWN>")
        else:
            pair = (f"E{cluster.cluster_id:04d}", str(cluster.get_template()))
        self._match_cache[template_input] = pair
        return pair

    def parse_line(
        self,
        raw_line: str,
        line_number: int,
        source_file: str = "openstack.log",
        update_miner: bool = True,
    ) -> ParsedOpenStackRecord:
        """Parse one raw OpenStack line into a ``ParsedOpenStackRecord``."""
        cleaned = raw_line.rstrip("\r\n")
        fields = self.extract_fields(cleaned)
        if fields is None:
            return ParsedOpenStackRecord(
                source_file=source_file,
                line_number=line_number,
                timestamp=None,
                unix_ts=None,
                pid=None,
                level="UNKNOWN",
                component="UNKNOWN",
                instance_id=None,
                api_latency_sec=None,
                compute_duration_sec=None,
                http_status=None,
                event_id=self.unknown_event_id,
                event_template="<MALFORMED>",
                message=cleaned.strip(),
                raw_line=cleaned,
                is_malformed=True,
            )

        event_id, event_template = self.assign_template(
            str(fields["template_input"]), update_miner=update_miner
        )
        return ParsedOpenStackRecord(
            source_file=source_file,
            line_number=line_number,
            timestamp=str(fields["timestamp"]),
            unix_ts=float(fields["unix_ts"]),  # type: ignore[arg-type]
            pid=int(fields["pid"]),  # type: ignore[arg-type]
            level=str(fields["level"]),
            component=str(fields["component"]),
            instance_id=fields["instance_id"],  # type: ignore[arg-type]
            api_latency_sec=fields["api_latency_sec"],  # type: ignore[arg-type]
            compute_duration_sec=fields["compute_duration_sec"],  # type: ignore[arg-type]
            http_status=fields["http_status"],  # type: ignore[arg-type]
            event_id=event_id,
            event_template=event_template,
            message=str(fields["message"]),
            raw_line=cleaned,
            is_malformed=False,
        )

    def iter_parse_file(
        self,
        log_path: Path,
        max_lines: Optional[int] = None,
        update_miner: bool = True,
    ) -> Iterator[ParsedOpenStackRecord]:
        """Stream and parse an OpenStack raw log file line by line."""
        log_path = Path(log_path)
        if not log_path.exists():
            raise FileNotFoundError(f"OpenStack log file not found: {log_path}")

        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for idx, line in enumerate(handle, start=1):
                if max_lines is not None and idx > max_lines:
                    break
                yield self.parse_line(
                    line, line_number=idx, source_file=log_path.name, update_miner=update_miner
                )

    def get_templates_table(self) -> list[dict[str, object]]:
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
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"miner": self.miner, "unknown_event_id": self.unknown_event_id}, path)

    @classmethod
    def load(cls, path: Path) -> "OpenStackLogParser":
        payload = joblib.load(Path(path))
        return cls(
            miner=payload["miner"],
            unknown_event_id=payload.get("unknown_event_id", "UNK"),
        )
