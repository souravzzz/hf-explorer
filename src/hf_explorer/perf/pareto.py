"""2D Pareto skyline computation and SLA filtering for parallelism strategy sweeps."""

from __future__ import annotations

import csv
import io
from typing import Literal

from pydantic import BaseModel, Field

from .ir import Refusal
from .parallel import ParallelConfig


class SlaFilter(BaseModel):
    """Optional latency / interactivity SLA constraints for Pareto filtering."""

    max_tpot_ms: float | None = Field(default=None, gt=0.0)
    max_ttft_ms: float | None = Field(default=None, gt=0.0)
    min_tok_s_per_user: float | None = Field(default=None, gt=0.0)

    def matches(self, point: SweepPoint) -> bool:
        if self.max_tpot_ms is not None and point.tpot_ms is not None and point.tpot_ms > self.max_tpot_ms:
            return False
        if self.max_ttft_ms is not None and point.ttft_ms is not None and point.ttft_ms > self.max_ttft_ms:
            return False
        return not (
            self.min_tok_s_per_user is not None and point.tok_s_per_user < self.min_tok_s_per_user
        )


class SweepPoint(BaseModel):
    """Flat, JSON/CSV-friendly projection point produced by a parallelism sweep."""

    point_id: str
    hardware_id: str
    hardware_name: str
    engine: str
    strategy_family: Literal["1x", "tp", "dp_ep", "tp_ep", "pp"]
    strategy_label: str
    total_gpus: int
    parallel: ParallelConfig
    phase: Literal["prefill", "decode"]
    batch_size: int
    seq_len: int
    kv_len: int
    prefix_len: int = 0
    kv_dtype: str | None = None
    t_step_ms: float
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    tok_s_per_user: float
    tok_s_per_gpu: float
    cluster_tok_s: float
    dominant_bound: str
    comm_share_pct: float = 0.0
    memory_utilization_pct: float = 0.0
    resident_weight_gib: float = 0.0
    kv_cache_gib: float = 0.0
    max_decode_batch_total: int = 0
    meets_sla: bool = True
    is_pareto: bool = False


class PrunedCell(BaseModel):
    """Structured record explaining why a deployment cell was pruned from the sweep."""

    hardware_id: str
    strategy_family: str
    strategy_label: str
    total_gpus: int
    parallel: ParallelConfig
    refusal: Refusal


def _skyline_2d_ids(points: list[SweepPoint]) -> set[str]:
    """Exact O(N log N) 2D Pareto skyline maximizing `(tok_s_per_user, tok_s_per_gpu)`."""
    valid = [p for p in points if p.tok_s_per_user > 0.0 and p.tok_s_per_gpu > 0.0]
    valid.sort(key=lambda p: (-p.tok_s_per_user, -p.tok_s_per_gpu))
    front_ids: set[str] = set()
    best_gpu = -1.0
    for pt in valid:
        if pt.tok_s_per_gpu > best_gpu:
            front_ids.add(pt.point_id)
            best_gpu = pt.tok_s_per_gpu
    return front_ids


def mark_pareto_frontier(
    points: list[SweepPoint],
    *,
    group_by: Literal["hardware_id", "global"] = "hardware_id",
    sla: SlaFilter | None = None,
) -> tuple[list[SweepPoint], list[str]]:
    """Evaluate SLA membership and mark exact 2D Pareto frontier points per group."""
    updated = [
        p.model_copy(update={"meets_sla": (sla.matches(p) if sla is not None else True), "is_pareto": False})
        for p in points
    ]

    groups: dict[str, list[SweepPoint]] = {}
    for p in updated:
        if not p.meets_sla:
            continue
        gkey = p.hardware_id if group_by == "hardware_id" else "__all__"
        groups.setdefault(gkey, []).append(p)

    pareto_ids: set[str] = set()
    for grp_pts in groups.values():
        pareto_ids.update(_skyline_2d_ids(grp_pts))

    final = [p.model_copy(update={"is_pareto": (p.point_id in pareto_ids)}) for p in updated]
    ordered_ids = [
        p.point_id
        for p in sorted(
            (p for p in final if p.is_pareto),
            key=lambda p: (p.hardware_id, -p.tok_s_per_user),
        )
    ]
    return final, ordered_ids


def points_to_csv(points: list[SweepPoint], *, pareto_only: bool = False) -> str:
    """Serialize SweepPoints to CSV for notebooks, spreadsheets, and CI reporting."""
    rows = [p for p in points if (not pareto_only or p.is_pareto)]
    buf = io.StringIO()
    cols = [
        "hardware_id",
        "engine",
        "strategy_family",
        "strategy_label",
        "total_gpus",
        "phase",
        "batch_size",
        "seq_len",
        "kv_len",
        "tpot_ms",
        "ttft_ms",
        "tok_s_per_user",
        "tok_s_per_gpu",
        "cluster_tok_s",
        "dominant_bound",
        "comm_share_pct",
        "memory_utilization_pct",
        "resident_weight_gib",
        "max_decode_batch_total",
        "meets_sla",
        "is_pareto",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for p in rows:
        writer.writerow(
            {
                "hardware_id": p.hardware_id,
                "engine": p.engine,
                "strategy_family": p.strategy_family,
                "strategy_label": p.strategy_label,
                "total_gpus": p.total_gpus,
                "phase": p.phase,
                "batch_size": p.batch_size,
                "seq_len": p.seq_len,
                "kv_len": p.kv_len,
                "tpot_ms": f"{p.tpot_ms:.3f}" if p.tpot_ms is not None else "",
                "ttft_ms": f"{p.ttft_ms:.3f}" if p.ttft_ms is not None else "",
                "tok_s_per_user": f"{p.tok_s_per_user:.2f}",
                "tok_s_per_gpu": f"{p.tok_s_per_gpu:.2f}",
                "cluster_tok_s": f"{p.cluster_tok_s:.2f}",
                "dominant_bound": p.dominant_bound,
                "comm_share_pct": f"{p.comm_share_pct:.1f}",
                "memory_utilization_pct": f"{p.memory_utilization_pct:.1f}",
                "resident_weight_gib": f"{p.resident_weight_gib:.2f}",
                "max_decode_batch_total": p.max_decode_batch_total,
                "meets_sla": p.meets_sla,
                "is_pareto": p.is_pareto,
            }
        )
    return buf.getvalue()
