"""Vendor-neutral hardware specification registry (MVP: NVIDIA B200 & AMD MI355X).

Law 9 (docs/architecture-principles.md):
- Core perf passes never branch on vendor-specific concepts ("nvlink", "nvls", "cuda").
- Hardware specs are declarative YAML profiles with clean override support for HW architects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

HW_PROFILES_DIR = Path(__file__).parent / "hw_profiles"


class HardwareSpec(BaseModel):
    """Vendor-neutral accelerator specification for analytical SoL modeling."""

    id: str
    display_name: str
    vendor: Literal["nvidia", "amd", "google", "aws", "custom"] = "custom"
    arch_family: str = "generic"
    hbm_gb: float = Field(gt=0.0)
    hbm_bw_gbps: float = Field(gt=0.0)
    peak_tflops: dict[str, float] = Field(default_factory=dict)
    scale_up_domain_size: int = Field(default=8, ge=1)
    scale_up_bw_gbps: float = Field(gt=0.0)
    in_network_reduction: bool = False
    scale_out_bw_gbps: float = Field(gt=0.0)
    intra_hop_latency_us: float = Field(default=2.0, ge=0.0)
    inter_hop_latency_us: float = Field(default=6.4, ge=0.0)
    launch_floor_us: float = Field(default=1.0, ge=0.0)
    tdp_w: float | None = None
    notes: str = ""

    @property
    def hbm_bytes(self) -> float:
        return self.hbm_gb * (1024.0**3)

    @property
    def hbm_bw_bytes_s(self) -> float:
        return self.hbm_bw_gbps * 1e9

    @property
    def scale_up_bw_bytes_s(self) -> float:
        return self.scale_up_bw_gbps * 1e9

    @property
    def scale_out_bw_bytes_s(self) -> float:
        return self.scale_out_bw_gbps * 1e9

    @property
    def launch_floor_s(self) -> float:
        return self.launch_floor_us * 1e-6

    def peak_flops(self, dtype_key: str) -> float | None:
        """Return dense peak FLOPs/s for normalized dtype_key, or None if unsupported."""
        val = self.peak_tflops.get(dtype_key)
        if val is None and dtype_key == "fp16":
            val = self.peak_tflops.get("bf16")
        if val is None or val <= 0.0:
            return None
        return float(val) * 1e12

    def with_overrides(self, overrides: dict[str, Any]) -> HardwareSpec:
        """Return a new HardwareSpec with selected fields overridden (for HW-architect sweeps)."""
        data = self.model_dump()
        for k, v in overrides.items():
            if k == "peak_tflops" and isinstance(v, dict):
                merged = dict(data["peak_tflops"])
                merged.update(v)
                data["peak_tflops"] = merged
            elif k in data:
                data[k] = v
        return HardwareSpec.model_validate(data)


def _load_yaml_profile(path: Path) -> HardwareSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Hardware profile {path} must be a YAML mapping")
    return HardwareSpec.model_validate(raw)


def list_hardware(profiles_dir: Path = HW_PROFILES_DIR) -> list[HardwareSpec]:
    """List all built-in hardware profiles sorted by id."""
    specs: list[HardwareSpec] = []
    if profiles_dir.exists():
        for path in sorted(profiles_dir.glob("*.yaml")):
            specs.append(_load_yaml_profile(path))
    return specs


def load_hardware(hw_id_or_path: str | Path, profiles_dir: Path = HW_PROFILES_DIR) -> HardwareSpec:
    """Load a hardware profile by built-in ID (e.g. 'b200', 'mi355x') or YAML file path."""
    p = Path(hw_id_or_path)
    if p.exists() and p.is_file():
        return _load_yaml_profile(p)
    key = str(hw_id_or_path).strip().lower()
    candidate = profiles_dir / f"{key}.yaml"
    if candidate.exists():
        return _load_yaml_profile(candidate)
    # Match case-insensitively across built-ins
    for spec in list_hardware(profiles_dir):
        if spec.id.lower() == key:
            return spec
    available = ", ".join(s.id for s in list_hardware(profiles_dir))
    raise KeyError(f"Unknown hardware profile '{hw_id_or_path}'. Available: {available}")
