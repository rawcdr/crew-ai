"""Live raw log scanner for routing ad-hoc log snippets through LOGPULSE agents."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from schemas.events import NormalizedEvent, ensure_utc_datetime, map_score_to_severity

BLOCK_RE = re.compile(r"\b(blk_-?\d+)\b")
INSTANCE_RE = re.compile(r"\[instance:\s*([^\]]+)\]")
BGL_NODE_RE = re.compile(r"\b(R\d+-M\d+-N\d+[^\s]*)\b")
HOST_RE = re.compile(r"\b(compute-node-\d+|node-\d+)\b")
RACK_RE = re.compile(r"\b(rack-\d+)\b")
ISO_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)")

SAMPLE_RAW_LOG_PRESETS: Dict[str, Dict[str, str]] = {
    "cascade_outage": {
        "label": "Multi-Layer Hardware -> VM -> HDFS Cascade",
        "description": "Simulates a linked BGL node ECC error cascading into OpenStack VM timeouts and HDFS block failures on compute-node-042.",
        "logs": "\n".join(
            [
                "FATAL 2026-06-15T10:00:00Z R02-M1-N0-C:J12-U11 RAS KERNEL FATAL machine check: L3 EDRAM ECC error on compute-node-042 rack-04",
                "ERROR 2026-06-15T10:02:00Z R02-M1-N0-C:J12-U11 KERNEL storage DMA timeout on compute-node-042 rack-04",
                "ERROR nova.compute.manager [instance: vm-inst-9b7a2c10] 2026-06-15T10:04:00Z Timeout attaching cinder block volume on compute-node-042 rack-04",
                "WARNING nova.virt.libvirt.driver [instance: vm-inst-9b7a2c10] 2026-06-15T10:04:45Z Spawn duration 94.2s exceeded baseline on compute-node-042",
                "WARN dfs.DataNode$DataXceiver: 2026-06-15T10:07:00Z Receiving block blk_-9900112233445566 on rack-04 compute-node-042 failed: java.io.IOException: Connection reset",
                "INFO dfs.FSNamesystem: 2026-06-15T10:08:00Z BLOCK* NameSystem.delete: blk_-9900112233445566 added to invalidSet on rack-04",
            ]
        ),
    },
    "hdfs_write_failure": {
        "label": "HDFS Block Pipeline & Replication Failure",
        "description": "Hadoop DataXceiver write pipeline interruption and NameNode under-replication warning.",
        "logs": "\n".join(
            [
                "WARN dfs.DataNode$DataXceiver: 2026-06-15T11:15:00Z Receiving block blk_-7788990011223344 src: /10.251.42.10:50010 failed: IOException Connection reset by peer",
                "WARN dfs.DataNode$PacketResponder: 2026-06-15T11:15:20Z Exception for block blk_-7788990011223344: java.io.EOFException",
                "INFO dfs.FSNamesystem: 2026-06-15T11:16:05Z BLOCK* ask 10.251.42.10:50010 to replicate blk_-7788990011223344",
            ]
        ),
    },
    "openstack_vm_stall": {
        "label": "OpenStack VM Spawn & Libvirt Hang",
        "description": "Compute manager excessive hypervisor spawn duration followed by Neutron port teardown failure.",
        "logs": "\n".join(
            [
                "WARNING nova.virt.libvirt.driver [instance: vm-alpha-7712] 2026-06-15T12:10:00Z Took 82.4 seconds to spawn the instance on hypervisor compute-node-17",
                "ERROR nova.compute.manager [instance: vm-alpha-7712] 2026-06-15T12:11:15Z Failed to attach Neutron VIF port on compute-node-17",
            ]
        ),
    },
    "bgl_hardware_burst": {
        "label": "BGL Compute Node Machine-Check Burst",
        "description": "High-severity BlueGene/L RAS fatal memory/bus alerts.",
        "logs": "\n".join(
            [
                "FATAL 2026-06-15T13:00:00Z R04-M0-N8-C:J04-U01 RAS KERNEL FATAL parity error detected in instruction cache",
                "ERROR 2026-06-15T13:01:10Z R04-M0-N8-C:J04-U01 RAS APP kernel link error threshold exceeded",
            ]
        ),
    },
}


def classify_log_domain(line: str, source_hint: Optional[str] = None) -> str:
    """Route a raw log line to ``hdfs``, ``bgl``, or ``openstack``."""
    if source_hint and source_hint.lower() in ("hdfs", "bgl", "openstack"):
        return source_hint.lower()
    low = line.lower()
    if "blk_" in low or "dfs." in low or "datanode" in low or "namenode" in low or "fsnamesystem" in low:
        return "hdfs"
    if "nova." in low or "libvirt" in low or "[instance:" in low or "neutron" in low or "cinder" in low:
        return "openstack"
    if "ras " in low or "kernel" in low or BGL_NODE_RE.search(line) or low.startswith("fatal"):
        return "bgl"
    return "bgl"


def _score_raw_line(line: str, domain: str) -> tuple[float, str]:
    low = line.lower()
    score = 0.46
    anomaly_type = f"{domain}_log_anomaly"

    if any(k in low for k in ("fatal", "panic", "machine check", "ecc", "corrupt", "parity")):
        score = max(score, 0.92)
        anomaly_type = "hardware_kernel_fatal"
    if any(k in low for k in ("ioexception", "eofexception", "connection reset", "failed", "abort")):
        score = max(score, 0.88)
        anomaly_type = "io_or_execution_failure"
    if any(k in low for k in ("timeout", "stall", "invalidset", "under-replicated", "exceeded", "error")):
        score = max(score, 0.80)
        anomaly_type = "service_timeout_or_error"
    if any(k in low for k in ("warn", "retry", "took ", "duration", "latency", "replicate")):
        score = max(score, 0.68)
        if anomaly_type == f"{domain}_log_anomaly":
            anomaly_type = "latency_or_recovery_warning"
    return round(min(0.99, score), 4), anomaly_type


def parse_raw_logs_to_events(
    raw_logs: str | Sequence[str],
    source_hint: Optional[str] = None,
    is_synthetic: bool = False,
) -> List[NormalizedEvent]:
    """Parse pasted raw log lines into validated ``NormalizedEvent`` objects for live analysis."""
    lines = raw_logs.splitlines() if isinstance(raw_logs, str) else list(raw_logs)
    cleaned = [ln.strip() for ln in lines if ln and ln.strip()]
    if not cleaned:
        raise ValueError("No non-empty log lines provided for analysis.")

    base_now = datetime.now(timezone.utc)
    events: List[NormalizedEvent] = []
    batch_digest = hashlib.sha1("\n".join(cleaned).encode("utf-8")).hexdigest()[:8]

    for idx, line in enumerate(cleaned):
        domain = classify_log_domain(line, source_hint=source_hint)
        score, anomaly_type = _score_raw_line(line, domain)

        ts_match = ISO_TS_RE.search(line)
        if ts_match:
            ts, _ = ensure_utc_datetime(ts_match.group(1))
        else:
            ts = base_now + timedelta(seconds=idx * 20)

        entity_id: Optional[str] = None
        if domain == "hdfs":
            m = BLOCK_RE.search(line)
            entity_id = m.group(1) if m else f"hdfs-block-{idx + 1}"
        elif domain == "openstack":
            m = INSTANCE_RE.search(line)
            entity_id = m.group(1).strip() if m else f"vm-instance-{idx + 1}"
        else:
            m = BGL_NODE_RE.search(line)
            entity_id = m.group(1) if m else f"bgl-node-{idx + 1}"

        meta: Dict[str, Any] = {
            "ingestion_mode": "live_raw_log_scanner",
            "line_index": idx + 1,
            "shared_incident_hint": f"live-scan-{batch_digest}",
            "cross_layer_cascade": True,
        }
        if host_m := HOST_RE.search(line):
            meta["host"] = host_m.group(1)
        if rack_m := RACK_RE.search(line):
            meta["rack"] = rack_m.group(1)

        ev_hash = hashlib.sha1(f"{batch_digest}:{idx}:{line}".encode("utf-8")).hexdigest()[:10]
        events.append(
            NormalizedEvent(
                event_id=f"live-{domain}-{ev_hash}",
                source=f"{domain}_agent",
                agent_name=domain,
                dataset={"hdfs": "HDFS", "bgl": "BGL", "openstack": "OpenStack"}[domain],
                model_name="live_log_scanner",
                entity_id=entity_id,
                timestamp=ts,
                anomaly_score=score,
                is_anomaly=True,
                severity=map_score_to_severity(score),
                confidence=None,
                anomaly_type=anomaly_type,
                event_template=line[:140],
                description=f"Live log scanner flagged {domain.upper()} pattern ({anomaly_type}) on entity {entity_id}.",
                evidence={"log_lines": [line]},
                metadata=meta,
                is_synthetic=is_synthetic,
            )
        )
    return events
