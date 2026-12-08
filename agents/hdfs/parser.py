"""Streaming parser for raw HDFS console logs and canonical event templates."""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Pattern, Tuple

logger = logging.getLogger(__name__)

# Standard HDFS LogHub format: YYMMDD HHMMSS PID LEVEL Component: Message
HDFS_HEADER_RE: Pattern[str] = re.compile(
    r"^(\d{6})\s+(\d{6})\s+(\d+)\s+([A-Z]+)\s+([^:]+):\s*(.*)$"
)
BLOCK_ID_RE: Pattern[str] = re.compile(r"(blk_-?\d+)")


@dataclass(frozen=True)
class EventTemplate:
    """Compiled HDFS log template rule derived from ``HDFS.log_templates.csv``."""

    event_id: str
    template: str
    regex: Pattern[str]
    anchor: str
    specificity: int


@dataclass(frozen=True)
class ParsedLogRecord:
    """Structured representation of a single parsed raw HDFS log line."""

    line_number: int
    timestamp: Optional[str]
    pid: Optional[int]
    level: Optional[str]
    component: Optional[str]
    block_id: Optional[str]
    event_id: str
    message: str
    raw_line: str
    is_malformed: bool


_DATE_CACHE: Dict[str, Optional[str]] = {}


def parse_hdfs_timestamp(date_str: str, time_str: str) -> Optional[str]:
    """Convert HDFS ``YYMMDD`` and ``HHMMSS`` tokens to an ISO 8601 timestamp."""
    if len(date_str) != 6 or len(time_str) != 6:
        return None
    date_iso = _DATE_CACHE.get(date_str)
    if date_iso is None and date_str not in _DATE_CACHE:
        try:
            date_iso = datetime.strptime(date_str, "%y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            date_iso = None
        _DATE_CACHE[date_str] = date_iso
    if date_iso is None:
        return None
    if not time_str.isdigit():
        return None
    hh = int(time_str[0:2])
    mm = int(time_str[2:4])
    ss = int(time_str[4:6])
    if hh > 23 or mm > 59 or ss > 59:
        return None
    return f"{date_iso}T{time_str[0:2]}:{time_str[2:4]}:{time_str[4:6]}"


def load_event_templates(templates_path: Path) -> List[EventTemplate]:
    """Load canonical HDFS event templates and compile fast, specificity-ordered matchers."""
    templates_path = Path(templates_path)
    if not templates_path.exists():
        raise FileNotFoundError(f"Templates file not found: {templates_path}")

    compiled: List[EventTemplate] = []
    with templates_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "EventId" not in reader.fieldnames or "EventTemplate" not in reader.fieldnames:
            raise ValueError(
                f"Templates CSV {templates_path} must contain 'EventId' and 'EventTemplate' columns."
            )
        for row in reader:
            event_id = (row["EventId"] or "").strip()
            template = (row["EventTemplate"] or "").strip()
            if not event_id or not template:
                continue
            parts = template.split("[*]")
            # Strip leading/trailing empty wildcards so regex matches cleanly anywhere in line/message
            regex_str = ".*?".join(re.escape(part) for part in parts)
            non_empty_parts = [p for p in parts if p]
            anchor = max(non_empty_parts, key=len) if non_empty_parts else ""
            specificity = sum(len(p) for p in non_empty_parts)
            compiled.append(
                EventTemplate(
                    event_id=event_id,
                    template=template,
                    regex=re.compile(regex_str),
                    anchor=anchor,
                    specificity=specificity,
                )
            )

    # Most specific templates first to avoid generic templates shadowing specialized ones
    compiled.sort(key=lambda item: item.specificity, reverse=True)
    return compiled


class HDFSLogParser:
    """Parser for raw HDFS log files that preserves traceability back to raw log lines."""

    def __init__(
        self,
        templates_path: Optional[Path] = None,
        templates: Optional[List[EventTemplate]] = None,
        unknown_event_id: str = "UNK",
    ) -> None:
        if templates is not None:
            self.templates = sorted(templates, key=lambda t: t.specificity, reverse=True)
        elif templates_path is not None:
            self.templates = load_event_templates(templates_path)
        else:
            raise ValueError("Either templates_path or templates must be provided.")
        self.unknown_event_id = unknown_event_id
        self._rules = tuple((t.event_id, t.anchor, t.regex) for t in self.templates)

    def match_event_id(self, text: str) -> str:
        """Match a log line or message against compiled HDFS event templates."""
        for event_id, anchor, regex in self._rules:
            if anchor and anchor not in text:
                continue
            if regex.search(text):
                return event_id
        return self.unknown_event_id

    def parse_line(self, line: str, line_number: int) -> ParsedLogRecord:
        """Parse a single raw HDFS log line into a structured ``ParsedLogRecord``."""
        cleaned = line.rstrip("\r\n")
        if not cleaned.strip():
            return ParsedLogRecord(
                line_number=line_number,
                timestamp=None,
                pid=None,
                level=None,
                component=None,
                block_id=None,
                event_id=self.unknown_event_id,
                message="",
                raw_line=cleaned,
                is_malformed=True,
            )

        header_match = HDFS_HEADER_RE.match(cleaned)
        if header_match:
            date_tok, time_tok, pid_tok, level, component, message = header_match.groups()
            timestamp = parse_hdfs_timestamp(date_tok, time_tok)
            pid: Optional[int] = int(pid_tok)
            is_malformed = timestamp is None
        else:
            timestamp = None
            pid = None
            level = None
            component = None
            message = cleaned
            is_malformed = True

        block_match = BLOCK_ID_RE.search(cleaned)
        block_id = block_match.group(1) if block_match else None
        event_id = self.match_event_id(message if header_match else cleaned)

        if block_id is None or event_id == self.unknown_event_id:
            # Mark entries lacking block context or template match when header was invalid
            is_malformed = is_malformed or (block_id is None)

        return ParsedLogRecord(
            line_number=line_number,
            timestamp=timestamp,
            pid=pid,
            level=level,
            component=component,
            block_id=block_id,
            event_id=event_id,
            message=message,
            raw_line=cleaned,
            is_malformed=is_malformed,
        )

    def iter_parse_file(
        self,
        log_path: Path,
        max_lines: Optional[int] = None,
        allowed_block_ids: Optional[set[str]] = None,
    ) -> Iterator[ParsedLogRecord]:
        """Stream and parse a raw HDFS log file line by line."""
        log_path = Path(log_path)
        if not log_path.exists():
            raise FileNotFoundError(f"Raw HDFS log file not found: {log_path}")

        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for idx, line in enumerate(handle, start=1):
                if max_lines is not None and idx > max_lines:
                    break
                if allowed_block_ids is not None:
                    m = BLOCK_ID_RE.search(line)
                    if not m or m.group(1) not in allowed_block_ids:
                        continue
                yield self.parse_line(line, idx)


def parse_event_trace_string(features_str: str) -> List[str]:
    """Parse the bracketed ``Features`` column from ``Event_traces.csv``."""
    stripped = (features_str or "").strip()
    if not stripped:
        return []
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1]
    if not stripped.strip():
        return []
    return [token.strip() for token in stripped.split(",") if token.strip()]


def parse_block_sessions_from_traces(
    traces_path: Path,
    max_blocks: Optional[int] = None,
) -> Dict[str, List[str]]:
    """Load ordered block event sequences directly from ``Event_traces.csv``."""
    traces_path = Path(traces_path)
    if not traces_path.exists():
        raise FileNotFoundError(f"Event traces file not found: {traces_path}")

    sessions: Dict[str, List[str]] = {}
    with traces_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            if max_blocks is not None and idx > max_blocks:
                break
            block_id = (row.get("BlockId") or "").strip()
            if not block_id:
                continue
            sessions[block_id] = parse_event_trace_string(row.get("Features", ""))
    return sessions
