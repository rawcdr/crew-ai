"""Controlled synthetic fixtures for verifying cross-system correlation and escalation.

All events produced here are explicitly flagged ``is_synthetic=True`` so they are never
confused with historical real-dataset replay events from HDFS (2008), BGL (2005-2006),
or OpenStack (2017).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from schemas.events import NormalizedEvent, map_score_to_severity


def build_synthetic_cross_system_events(
    base_time: Optional[datetime] = None,
    batch_tag: str = "cascade-v1",
) -> List[NormalizedEvent]:
    """Build a realistic 6-event cross-system cascade across BGL -> OpenStack -> HDFS.

    Scenario (simulated hardware/storage degradation on shared rack/node):
    1. BGL compute node experiences memory ECC / kernel I/O machine-check errors.
    2. OpenStack nova-compute on the co-located host suffers VM spawn & network failures.
    3. HDFS DataNode on the same rack logs block write timeouts and pipeline failures.
    """
    t0 = base_time or datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
    if t0.tzinfo is None:
        t0 = t0.replace(tzinfo=timezone.utc)
    else:
        t0 = t0.astimezone(timezone.utc)

    shared_rack = "rack-04"
    shared_hint = f"{batch_tag}-rack04-io-cascade"

    specs = [
        {
            "event_id": f"synth-bgl-{batch_tag}-001",
            "source": "bgl_agent",
            "agent_name": "bgl",
            "dataset": "BGL",
            "model_name": "hist_gradient_boosting",
            "entity_id": "R02-M1-N0-C:J12-U11",
            "timestamp": t0,
            "anomaly_score": 0.91,
            "confidence": 0.91,
            "anomaly_type": "hardware_kernel_ras_burst",
            "event_template": "FATAL RAS machine check L3 cache / ECC memory uncorrected error on <*>",
            "description": "Synthetic BGL node R02-M1-N0-C:J12-U11 hardware ECC & storage controller I/O error burst.",
            "evidence": {
                "log_lines": [
                    "FATAL 2026-06-15T10:00:00Z R02-M1-N0-C:J12-U11 RAS KERNEL FATAL machine check: L3 EDRAM ECC error",
                    "ERROR 2026-06-15T10:00:45Z R02-M1-N0-C:J12-U11 RAS APP I/O write stall on PCIe storage link",
                ],
                "window_stats": {"fatal_count": 14, "error_count": 29, "window_minutes": 5},
            },
            "metadata": {
                "rack": shared_rack,
                "host": "compute-node-042",
                "shared_incident_hint": shared_hint,
                "cross_layer_cascade": True,
                "fixture": batch_tag,
            },
        },
        {
            "event_id": f"synth-bgl-{batch_tag}-002",
            "source": "bgl_agent",
            "agent_name": "bgl",
            "dataset": "BGL",
            "model_name": "hist_gradient_boosting",
            "entity_id": "R02-M1-N0-C:J12-U11",
            "timestamp": t0 + timedelta(minutes=2),
            "anomaly_score": 0.87,
            "confidence": 0.87,
            "anomaly_type": "kernel_io_hang",
            "event_template": "ERROR KERNEL storage controller link reset timeout on <*>",
            "description": "Synthetic BGL follow-up kernel I/O stall within consecutive 5-minute window.",
            "evidence": {
                "log_lines": [
                    "ERROR 2026-06-15T10:02:00Z R02-M1-N0-C:J12-U11 KERNEL storage DMA timeout waiting on rack-04 switch",
                ],
            },
            "metadata": {
                "rack": shared_rack,
                "host": "compute-node-042",
                "shared_incident_hint": shared_hint,
                "cross_layer_cascade": True,
                "fixture": batch_tag,
            },
        },
        {
            "event_id": f"synth-os-{batch_tag}-001",
            "source": "openstack_agent",
            "agent_name": "openstack",
            "dataset": "OpenStack",
            "model_name": "pca",
            "entity_id": "vm-inst-9b7a2c10",
            "timestamp": t0 + timedelta(minutes=4),
            "anomaly_score": 0.84,
            "confidence": None,
            "anomaly_type": "vm_spawn_timeout",
            "event_template": "[instance: <*>] VM spawn stalled waiting for block device attach",
            "description": "Synthetic OpenStack VM session vm-inst-9b7a2c10 failed block attach on compute-node-042.",
            "evidence": {
                "log_lines": [
                    "ERROR nova.compute.manager [instance: vm-inst-9b7a2c10] Timeout attaching cinder/ephemeral block volume on compute-node-042",
                    "WARNING nova.virt.libvirt.driver [instance: vm-inst-9b7a2c10] Spawn duration 94.2s exceeded baseline",
                ],
                "top_contributing_templates": ["E_block_attach_timeout", "W_spawn_latency_spike"],
            },
            "metadata": {
                "rack": shared_rack,
                "host": "compute-node-042",
                "shared_incident_hint": shared_hint,
                "cross_layer_cascade": True,
                "fixture": batch_tag,
            },
        },
        {
            "event_id": f"synth-os-{batch_tag}-002",
            "source": "openstack_agent",
            "agent_name": "openstack",
            "dataset": "OpenStack",
            "model_name": "isolation_forest",
            "entity_id": "vm-inst-9b7a2c10",
            "timestamp": t0 + timedelta(minutes=5, seconds=30),
            "anomaly_score": 0.78,
            "confidence": None,
            "anomaly_type": "vm_termination_sequence_error",
            "event_template": "[instance: <*>] Instance cleanup failed after libvirt domain destroy timeout",
            "description": "Synthetic OpenStack teardown error following failed VM provisioning.",
            "evidence": {
                "log_lines": [
                    "ERROR nova.compute.manager [instance: vm-inst-9b7a2c10] Failed to clean up virtual network VIF on compute-node-042",
                ],
            },
            "metadata": {
                "rack": shared_rack,
                "host": "compute-node-042",
                "shared_incident_hint": shared_hint,
                "cross_layer_cascade": True,
                "fixture": batch_tag,
            },
        },
        {
            "event_id": f"synth-hdfs-{batch_tag}-001",
            "source": "hdfs_agent",
            "agent_name": "hdfs",
            "dataset": "HDFS",
            "model_name": "pca",
            "entity_id": "blk_-9900112233445566",
            "timestamp": t0 + timedelta(minutes=7),
            "anomaly_score": 0.93,
            "confidence": None,
            "anomaly_type": "block_replication_pipeline_failure",
            "event_template": "Receiving block <*> src: <*> dest: <*> failed: IOException Connection reset by peer",
            "description": "Synthetic HDFS block blk_-9900112233445566 DataNode write pipeline broke on rack-04.",
            "evidence": {
                "log_lines": [
                    "WARN dfs.DataNode$DataXceiver: Receiving block blk_-9900112233445566 on rack-04 failed: java.io.IOException: Connection reset",
                    "INFO dfs.FSNamesystem: BLOCK* ask 10.251.42.10:50010 to replicate blk_-9900112233445566 (under-replicated)",
                ],
            },
            "metadata": {
                "rack": shared_rack,
                "host": "compute-node-042",
                "shared_incident_hint": shared_hint,
                "cross_layer_cascade": True,
                "fixture": batch_tag,
            },
        },
        {
            "event_id": f"synth-hdfs-{batch_tag}-002",
            "source": "hdfs_agent",
            "agent_name": "hdfs",
            "dataset": "HDFS",
            "model_name": "lstm",
            "entity_id": "blk_-9900112233445566",
            "timestamp": t0 + timedelta(minutes=8),
            "anomaly_score": 0.89,
            "confidence": 0.89,
            "anomaly_type": "block_sequence_deviation",
            "event_template": "BLOCK* NameSystem.delete: <*> added to invalidSet",
            "description": "Synthetic HDFS premature block invalidation for blk_-9900112233445566 after write failure.",
            "evidence": {
                "log_lines": [
                    "INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: Redundant/corrupt block blk_-9900112233445566 marked invalid",
                ],
            },
            "metadata": {
                "rack": shared_rack,
                "host": "compute-node-042",
                "shared_incident_hint": shared_hint,
                "cross_layer_cascade": True,
                "fixture": batch_tag,
            },
        },
    ]

    return [
        NormalizedEvent(
            event_id=s["event_id"],
            source=s["source"],
            agent_name=s["agent_name"],
            dataset=s["dataset"],
            model_name=s["model_name"],
            entity_id=s["entity_id"],
            timestamp=s["timestamp"],
            anomaly_score=s["anomaly_score"],
            is_anomaly=True,
            severity=map_score_to_severity(s["anomaly_score"]),
            confidence=s["confidence"],
            anomaly_type=s["anomaly_type"],
            event_template=s["event_template"],
            description=s["description"],
            evidence=s["evidence"],
            metadata=s["metadata"],
            is_synthetic=True,
        )
        for s in specs
    ]


def build_synthetic_correlation_benchmark() -> Tuple[List[NormalizedEvent], Dict[str, str]]:
    """Controlled synthetic benchmark with 2 distinct incidents to measure correlation accuracy.

    Cluster A (4 events): Cross-layer cascade on ``rack-04`` / ``compute-node-042`` (BGL + OpenStack + HDFS).
    Cluster B (2 events): Unrelated OpenStack instance failure 45 minutes later on ``rack-09`` / ``compute-node-099``.
    """
    t0 = datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
    cluster_a = build_synthetic_cross_system_events(base_time=t0, batch_tag="eval-cluster-a")
    # Keep 4 events from cluster A (1 BGL, 1 OpenStack, 2 HDFS) + 2 distinct events in cluster B
    selected_a = [cluster_a[0], cluster_a[2], cluster_a[4], cluster_a[5]]

    t_b = t0 + timedelta(minutes=45)
    cluster_b = [
        NormalizedEvent(
            event_id="synth-os-eval-cluster-b-001",
            source="openstack_agent",
            agent_name="openstack",
            dataset="OpenStack",
            model_name="pca",
            entity_id="vm-inst-isolated-099",
            timestamp=t_b,
            anomaly_score=0.76,
            is_anomaly=True,
            severity="high",
            confidence=None,
            anomaly_type="vm_quota_error",
            event_template="[instance: <*>] Neutron port allocation quota exceeded",
            description="Synthetic isolated OpenStack VM port quota error on rack-09.",
            evidence={"log_lines": ["ERROR neutron.client Quota exceeded for instance vm-inst-isolated-099"]},
            metadata={"rack": "rack-09", "host": "compute-node-099", "fixture": "eval-cluster-b"},
            is_synthetic=True,
        ),
        NormalizedEvent(
            event_id="synth-os-eval-cluster-b-002",
            source="openstack_agent",
            agent_name="openstack",
            dataset="OpenStack",
            model_name="pca",
            entity_id="vm-inst-isolated-099",
            timestamp=t_b + timedelta(minutes=2),
            anomaly_score=0.72,
            is_anomaly=True,
            severity="high",
            confidence=None,
            anomaly_type="vm_build_abort",
            event_template="[instance: <*>] Build of instance aborted due to network setup error",
            description="Synthetic isolated OpenStack VM build abort on rack-09.",
            evidence={"log_lines": ["ERROR nova.compute.manager Build aborted for vm-inst-isolated-099"]},
            metadata={"rack": "rack-09", "host": "compute-node-099", "fixture": "eval-cluster-b"},
            is_synthetic=True,
        ),
    ]

    truth: Dict[str, str] = {}
    for ev in selected_a:
        truth[ev.event_id] = "cluster_A_rack04_cascade"
    for ev in cluster_b:
        truth[ev.event_id] = "cluster_B_rack09_isolated"

    return selected_a + cluster_b, truth
