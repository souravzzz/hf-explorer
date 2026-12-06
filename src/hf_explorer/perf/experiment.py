"""Declarative YAML experiment spec schema & runner (`hf-explorer run exp.yaml`).

Enables power users, performance engineers, and hardware architects to define reproducible
sweeps, inline hardware overrides, per-role sharding overrides, and custom cost-model plugins
without unwieldy CLI flag lists.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ..schema import ModelIR
from .hardware import HardwareSpec, load_hardware
from .pareto import SlaFilter, points_to_csv
from .sweep import StrategyFamily, SweepResult, SweepSpec, run_sweep


class HardwareInlineOverride(BaseModel):
    """Inline HW-architect what-if profile extending a built-in hardware spec."""

    id: str
    extends: str
    display_name: str | None = None
    hbm_gb: float | None = None
    hbm_bw_gbps: float | None = None
    peak_tflops: dict[str, float] | None = None
    scale_up_domain_size: int | None = None
    scale_up_bw_gbps: float | None = None
    in_network_reduction: bool | None = None
    scale_out_bw_gbps: float | None = None
    intra_hop_latency_us: float | None = None
    inter_hop_latency_us: float | None = None
    launch_floor_us: float | None = None


def _default_exp_batches() -> list[int | Literal["max"]]:
    return [1, 8, 16, 32, 64, 128, "max"]


def _default_exp_strategies() -> list[StrategyFamily]:
    return ["tp", "dp_ep", "tp_ep"]


def _default_exp_hardware() -> list[str | HardwareInlineOverride]:
    return ["b200", "mi355x"]


class ExperimentWorkload(BaseModel):
    phase: Literal["prefill", "decode"] = "decode"
    seq_len: int | list[int] = 4096
    kv_len: int | list[int] = 4096
    prefix_len: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=512, ge=1)
    batch: list[int | Literal["max"]] = Field(default_factory=_default_exp_batches)
    kv_dtype: str | None = None


class ExperimentSweepSection(BaseModel):
    gpus: list[int] = Field(default_factory=lambda: [1, 2, 4, 8, 16])
    strategies: list[StrategyFamily] = Field(default_factory=_default_exp_strategies)
    sla: SlaFilter | None = None
    cap_tp_to_node: bool = True


class ExperimentOutputs(BaseModel):
    pareto_csv: str | None = None
    full_csv: str | None = None
    full_json: str | None = None


class ExperimentSpec(BaseModel):
    """Top-level declarative YAML experiment specification."""

    name: str = "experiment"
    model: str
    revision: str = "main"
    fetch_safetensors_meta: bool = False
    engine: str = "vllm"
    cost_model: str = "sol_roofline"
    hardware: list[str | HardwareInlineOverride] = Field(default_factory=_default_exp_hardware)
    sharding_overrides: dict[str, str] = Field(default_factory=dict)
    workload: ExperimentWorkload = Field(default_factory=ExperimentWorkload)
    sweep: ExperimentSweepSection = Field(default_factory=ExperimentSweepSection)
    outputs: ExperimentOutputs = Field(default_factory=ExperimentOutputs)

    def resolve_hardware_specs(self) -> list[HardwareSpec]:
        specs: list[HardwareSpec] = []
        for item in self.hardware:
            if isinstance(item, str):
                specs.append(load_hardware(item))
            else:
                base = load_hardware(item.extends)
                overrides: dict[str, Any] = {
                    k: v
                    for k, v in item.model_dump(exclude={"extends"}).items()
                    if v is not None
                }
                if "display_name" not in overrides:
                    overrides["display_name"] = f"{base.display_name} ({item.id})"
                specs.append(base.with_overrides(overrides))
        return specs

    def to_sweep_spec(self, resolved_hw: list[HardwareSpec]) -> SweepSpec:
        seq_list = [self.workload.seq_len] if isinstance(self.workload.seq_len, int) else list(self.workload.seq_len)
        kv_list = [self.workload.kv_len] if isinstance(self.workload.kv_len, int) else list(self.workload.kv_len)
        return SweepSpec(
            hardware_ids=[hw.id for hw in resolved_hw],
            engine=self.engine,
            cost_model=self.cost_model,
            phase=self.workload.phase,
            gpus=self.sweep.gpus,
            strategies=self.sweep.strategies,
            batches=self.workload.batch,
            seq_lens=seq_list,
            kv_lens=kv_list,
            prefix_len=self.workload.prefix_len,
            output_tokens=self.workload.output_tokens,
            kv_dtype=self.workload.kv_dtype,
            sla=self.sweep.sla,
            shard_overrides=self.sharding_overrides,
            cap_tp_to_node=self.sweep.cap_tp_to_node,
        )


def load_experiment(path: str | Path) -> ExperimentSpec:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Experiment spec {p} must be a YAML mapping")
    return ExperimentSpec.model_validate(raw)


def run_experiment_on_ir(
    spec: ExperimentSpec,
    ir: ModelIR,
    *,
    base_dir: Path | None = None,
) -> SweepResult:
    """Execute an ExperimentSpec against a traced ModelIR and optionally write output files."""
    hw_specs = spec.resolve_hardware_specs()
    sweep_spec = spec.to_sweep_spec(hw_specs)
    res = run_sweep(ir, sweep_spec, hardware_specs=hw_specs)

    def _resolve_out(rel: str) -> Path:
        out_p = Path(rel)
        if not out_p.is_absolute() and base_dir is not None:
            out_p = base_dir / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        return out_p

    if spec.outputs.pareto_csv:
        _resolve_out(spec.outputs.pareto_csv).write_text(
            points_to_csv(res.points, pareto_only=True), encoding="utf-8"
        )
    if spec.outputs.full_csv:
        _resolve_out(spec.outputs.full_csv).write_text(
            points_to_csv(res.points, pareto_only=False), encoding="utf-8"
        )
    if spec.outputs.full_json:
        _resolve_out(spec.outputs.full_json).write_text(
            res.model_dump_json(indent=2), encoding="utf-8"
        )
    return res
