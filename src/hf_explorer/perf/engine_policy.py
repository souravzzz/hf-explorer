"""Declarative serving engine policy loader (sharding placement + fusion recipes).

Law 3 (docs/architecture-principles.md):
- Sharding placement and fusion rules belong to the Engine Policy (`engines/<engine>.yaml`),
  with optional per-model-family overrides — never baked onto ModelIR.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ENGINES_DIR = Path(__file__).parent / "engines"

ShardingRuleKind = Literal[
    "replicated",
    "col_parallel",
    "row_parallel",
    "vocab_parallel",
    "expert_col",
    "expert_row",
]


class ShardingRuleSpec(BaseModel):
    rule: ShardingRuleKind = "replicated"
    axis: str | None = None
    ep_axis: str | None = None
    tp_axis: str | None = None
    emits_comm: Literal["all_reduce", "all_gather", "reduce_scatter", "all_to_all", "none"] | None = None
    kv_replicate_if_needed: bool = False
    note: str = ""


def _default_phases() -> list[Literal["prefill", "decode"]]:
    return ["prefill", "decode"]


class FusionRuleSpec(BaseModel):
    name: str
    kind: Literal["sequence", "horizontal_gemm", "attn_tile", "mla_absorb"]
    roles: list[str] = Field(default_factory=list)
    phases: list[Literal["prefill", "decode"]] = Field(default_factory=_default_phases)
    target_role: str | None = None
    target_label: str | None = None
    note: str = ""


class ShardingSection(BaseModel):
    defaults: dict[str, ShardingRuleSpec] = Field(default_factory=dict)
    model_overrides: dict[str, dict[str, ShardingRuleSpec]] = Field(default_factory=dict)


class FusionSection(BaseModel):
    rules: list[FusionRuleSpec] = Field(default_factory=list)


class EnginePolicy(BaseModel):
    engine: str
    display_name: str = ""
    version_note: str = ""
    sharding: ShardingSection = Field(default_factory=ShardingSection)
    fusion: FusionSection = Field(default_factory=FusionSection)

    def resolve_sharding(
        self,
        role: str,
        model_type: str,
        model_id: str = "",
        overrides: dict[str, str] | None = None,
    ) -> ShardingRuleSpec:
        """3-tier placement precedence: user override -> model-family override -> engine default."""
        if overrides and role in overrides:
            return parse_sharding_override(overrides[role])

        # Check model_overrides by exact model_type or prefix match (e.g. deepseek_v4_flash -> deepseek_v4)
        mt = model_type.lower().strip()
        mid = model_id.lower().strip().replace("-", "_")
        for key, role_map in self.sharding.model_overrides.items():
            k = key.lower().strip()
            if (mt == k or mt.startswith(k) or k in mid) and role in role_map:
                return role_map[role]

        return self.sharding.defaults.get(role, ShardingRuleSpec(rule="replicated"))


def parse_sharding_override(expr: str) -> ShardingRuleSpec:
    """Parse CLI/YAML shard override like 'replicated', 'col_parallel(tp_attn)', 'row_parallel(tp_ffn)'."""
    s = expr.strip().lower()
    if s == "replicated":
        return ShardingRuleSpec(rule="replicated", note="user override")
    if "(" in s and s.endswith(")"):
        rule_name, inner = s.split("(", 1)
        axis = inner[:-1].strip()
        rule_name = rule_name.strip()
        if rule_name == "col_parallel":
            return ShardingRuleSpec(rule="col_parallel", axis=axis, note="user override")
        if rule_name == "row_parallel":
            return ShardingRuleSpec(rule="row_parallel", axis=axis, emits_comm="all_reduce", note="user override")
        if rule_name == "vocab_parallel":
            return ShardingRuleSpec(rule="vocab_parallel", axis=axis, note="user override")
    raise ValueError(
        f"Invalid sharding override '{expr}'. Examples: 'replicated', 'col_parallel(tp_attn)', 'row_parallel(tp_ffn)'."
    )


def _load_engine_yaml(path: Path) -> EnginePolicy:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Engine policy {path} must be a YAML mapping")
    return EnginePolicy.model_validate(raw)


def _eager_policy() -> EnginePolicy:
    """Eager baseline: standard default sharding (borrowed from vLLM) with ZERO fusion rules."""
    vllm_path = ENGINES_DIR / "vllm.yaml"
    sharding = _load_engine_yaml(vllm_path).sharding if vllm_path.exists() else ShardingSection()
    return EnginePolicy(
        engine="eager",
        display_name="Eager (Unfused)",
        version_note="Unfused PyTorch eager baseline (materialized attention scores, separate ops)",
        sharding=sharding,
        fusion=FusionSection(rules=[]),
    )


def list_engines(engines_dir: Path = ENGINES_DIR) -> list[EnginePolicy]:
    policies: list[EnginePolicy] = [_eager_policy()]
    if engines_dir.exists():
        for path in sorted(engines_dir.glob("*.yaml")):
            policies.append(_load_engine_yaml(path))
    return policies


def load_engine_policy(engine_id_or_path: str | Path, engines_dir: Path = ENGINES_DIR) -> EnginePolicy:
    p = Path(engine_id_or_path)
    if p.exists() and p.is_file():
        return _load_engine_yaml(p)
    key = str(engine_id_or_path).strip().lower()
    if key == "eager":
        return _eager_policy()
    candidate = engines_dir / f"{key}.yaml"
    if candidate.exists():
        return _load_engine_yaml(candidate)
    available = ", ".join(e.engine for e in list_engines(engines_dir))
    raise KeyError(f"Unknown engine policy '{engine_id_or_path}'. Available: {available}")
