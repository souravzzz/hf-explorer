"""Minimal parallelism strategy compiler + swap-in `ParallelismCompiler` Protocol seam.

Design (docs/execution-ir-and-perf-design.md §3):
- `ParallelismCompiler` is a clean Protocol accepting `(ExecutionProgram, ParallelConfig, EnginePolicy)`
  and returning `DistributedProgram` (per-rank scaled ops + inserted `ExecOp(kind="comm")` + columnar `shard_plan`).
- MVP `StrategyRuleCompiler` handles TP, DP_Attn+EP, TP×EP, PP, SP, and DP replicas cleanly (~280 LOC)
  and can be swapped later for a full DTensor layout-propagation compiler without touching fusion,
  roofline, sweeps, CLI, or Web UI.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from .engine_policy import EnginePolicy, ShardingRuleSpec
from .ir import (
    AxisTerm,
    CommGroupAxis,
    CommOpKind,
    CommSpec,
    ExecOp,
    ExecutionProgram,
    Refusal,
    ShardAssignment,
    StageBlock,
    TensorDesc,
)


class ParallelConfig(BaseModel):
    """Distributed deployment degrees & optional per-role placement overrides."""

    tp_attn: int = Field(default=1, ge=1)
    tp_ffn: int = Field(default=1, ge=1)
    tp_moe: int = Field(default=1, ge=1)
    ep: int = Field(default=1, ge=1)
    dp_attn: int = Field(default=1, ge=1)
    pp: int = Field(default=1, ge=1)
    dp_replicas: int = Field(default=1, ge=1)
    sequence_parallel: bool = False
    shard_overrides: dict[str, str] = Field(default_factory=dict)

    @property
    def per_stage_gpus(self) -> int:
        return max(
            self.tp_attn * self.dp_attn,
            self.tp_ffn * self.dp_attn,
            self.tp_moe * self.ep,
        )

    @property
    def total_gpus(self) -> int:
        return self.pp * self.per_stage_gpus * self.dp_replicas

    @property
    def strategy_label(self) -> str:
        parts: list[str] = []
        if self.pp > 1:
            parts.append(f"PP{self.pp}")
        if self.dp_replicas > 1:
            parts.append(f"DP{self.dp_replicas}")
        if self.dp_attn > 1:
            parts.append(f"ADP{self.dp_attn}")
        if self.tp_attn > 1 or self.tp_ffn > 1 or self.tp_moe > 1:
            if self.tp_attn == self.tp_ffn and (self.tp_moe in (1, self.tp_attn)):
                parts.append(f"TP{self.tp_attn}")
            else:
                parts.append(f"TP({self.tp_attn}/{self.tp_ffn}/{self.tp_moe})")
        if self.ep > 1:
            parts.append(f"EP{self.ep}")
        if self.sequence_parallel:
            parts.append("SP")
        return "·".join(parts) if parts else "1x"

    @classmethod
    def tp(cls, n: int, *, pp: int = 1, sp: bool = False) -> ParallelConfig:
        return cls(tp_attn=n, tp_ffn=n, tp_moe=n, ep=1, dp_attn=1, pp=pp, sequence_parallel=sp)

    @classmethod
    def dp_ep(cls, n: int, *, pp: int = 1) -> ParallelConfig:
        return cls(tp_attn=1, tp_ffn=1, tp_moe=1, ep=n, dp_attn=n, pp=pp)

    @classmethod
    def tp_ep(cls, tp: int, ep: int, *, pp: int = 1, sp: bool = False) -> ParallelConfig:
        dp_attn = max(1, ep // tp) if ep >= tp else 1
        tp_moe = max(1, tp // ep) if tp > ep else 1
        return cls(
            tp_attn=tp,
            tp_ffn=tp,
            tp_moe=tp_moe,
            ep=ep,
            dp_attn=dp_attn,
            pp=pp,
            sequence_parallel=sp and tp > 1,
        )


class DistributedProgram(BaseModel):
    """Output of ParallelismCompiler: per-rank scaled ExecutionProgram + columnar shard_plan."""

    program: ExecutionProgram
    parallel: ParallelConfig
    shard_plan: dict[str, ShardAssignment] = Field(default_factory=dict)
    pp_stage_map: dict[int, list[str]] = Field(default_factory=dict)
    refusal: Refusal | None = None


@runtime_checkable
class ParallelismCompiler(Protocol):
    """Swap-in compiler seam (MVP StrategyRuleCompiler today; full layout compiler tomorrow)."""

    name: str

    def compile(
        self,
        program: ExecutionProgram,
        parallel: ParallelConfig,
        policy: EnginePolicy,
    ) -> DistributedProgram: ...


def _axis_degree(axis: str | None, pc: ParallelConfig) -> int:
    if axis == "tp_attn":
        return pc.tp_attn
    if axis == "tp_ffn":
        return pc.tp_ffn
    if axis == "tp_moe":
        return pc.tp_moe
    if axis == "ep":
        return pc.ep
    if axis == "dp_attn":
        return pc.dp_attn
    if axis == "pp":
        return pc.pp
    return 1


def _axis_to_comm_group(axis: str | None) -> CommGroupAxis:
    if axis == "tp_ffn":
        return "tp_ffn"
    if axis == "tp_moe":
        return "tp_moe"
    if axis == "ep":
        return "ep"
    if axis == "pp":
        return "pp"
    return "tp_attn"


def _scale_last_axis(tds: tuple[TensorDesc, ...], divisor: int) -> tuple[TensorDesc, ...]:
    if divisor <= 1 or not tds:
        return tds
    out: list[TensorDesc] = []
    for td in tds:
        if not td.axes:
            out.append(td)
            continue
        axes = list(td.axes)
        axes[-1] = axes[-1].scaled(den=divisor)
        out.append(td.model_copy(update={"axes": tuple(axes)}))
    return tuple(out)


def _balanced_pp_layer_counts(total_layers: int, pp: int) -> list[int]:
    """vLLM balanced PP partition: floor split + remainder distributed from penultimate stage backwards."""
    if pp <= 1:
        return [total_layers]
    base = total_layers // pp
    rem = total_layers % pp
    counts = [base] * pp
    idx = pp - 2 if pp >= 2 else 0
    for _ in range(rem):
        counts[idx] += 1
        idx = (idx - 1) % pp
    return counts


def _partition_stages_for_pp(
    stages: list[StageBlock],
    pp: int,
    d_model: int,
    act_dtype: str,
    dp_attn: int,
) -> tuple[list[StageBlock], dict[int, list[str]]]:
    """Split decoder StageBlocks across PP ranks and insert P2P send_recv ops at stage cuts."""
    if pp <= 1:
        return stages, {0: [s.stage_id for s in stages]}

    total_dec = sum(s.repeat_count for s in stages if s.kind == "decoder_layer")
    if total_dec < pp:
        # Degenerate small model: assign stages round-robin
        pp_map: dict[int, list[str]] = {i: [] for i in range(pp)}
        for i, s in enumerate(stages):
            pp_map[i % pp].append(s.stage_id)
        return stages, pp_map

    quotas = _balanced_pp_layer_counts(total_dec, pp)
    new_stages: list[StageBlock] = []
    pp_map = {i: [] for i in range(pp)}

    cur_pp = 0
    rem_in_pp = quotas[0]
    p2p_counter = 0

    def _make_p2p_stage(from_pp: int) -> StageBlock:
        nonlocal p2p_counter
        p2p_counter += 1
        sid = f"pp_cut_{from_pp}_to_{from_pp + 1}"
        op = ExecOp(
            exec_op_id=f"{sid}.p2p_send_recv",
            display_label=f"P2P Send/Recv (Stage {from_pp}→{from_pp+1})",
            origin_node_ids=(),
            kind="comm",
            role="comm",
            comm=CommSpec(
                comm_op="p2p",
                group_size=pp,
                group_axis="pp",
                payload_axes=(
                    AxisTerm(symbol="T"),
                    AxisTerm(symbol="D", static_size=max(1, d_model)),
                ),
                dtype=act_dtype,
                batch_scale_den=dp_attn,
                note=f"PP stage {from_pp} -> {from_pp + 1} activation handoff",
            ),
            compute_dtype=act_dtype,
            batch_scale_den=dp_attn,
        )
        return StageBlock(stage_id=sid, label=f"PP Cut {from_pp}→{from_pp+1}", kind="head", repeat_count=1, ops=[op])

    for s in stages:
        if s.kind == "embed":
            new_stages.append(s)
            pp_map[0].append(s.stage_id)
        elif s.kind != "decoder_layer":
            new_stages.append(s)
            pp_map[pp - 1].append(s.stage_id)
        else:
            left = s.repeat_count
            part = 0
            while left > 0:
                while rem_in_pp == 0 and cur_pp < pp - 1:
                    cut_stage = _make_p2p_stage(cur_pp)
                    new_stages.append(cut_stage)
                    pp_map[cur_pp].append(cut_stage.stage_id)
                    cur_pp += 1
                    rem_in_pp = quotas[cur_pp]
                take = min(left, rem_in_pp) if cur_pp < pp - 1 else left
                part += 1
                sub_id = s.stage_id if (take == s.repeat_count and part == 1) else f"{s.stage_id}_pp{cur_pp}"
                sub_stage = s.model_copy(
                    update={
                        "stage_id": sub_id,
                        "repeat_count": take,
                        "ops": [op.model_copy(update={"exec_op_id": f"{sub_id}.{op.exec_op_id}"}) if sub_id != s.stage_id else op for op in s.ops],
                    }
                )
                new_stages.append(sub_stage)
                pp_map[cur_pp].append(sub_id)
                left -= take
                rem_in_pp -= take

    return new_stages, pp_map


class StrategyRuleCompiler:
    """MVP rule-driven parallelism compiler supporting TP, DP_Attn+EP, TP×EP, PP, SP, DP."""

    name: str = "strategy_rule_mvp"

    def _validate_legality(
        self,
        program: ExecutionProgram,
        pc: ParallelConfig,
    ) -> Refusal | None:
        if pc.sequence_parallel and pc.tp_attn <= 1:
            return Refusal(
                code="invalid_mesh",
                message="Sequence parallelism (SP) requires tp_attn > 1.",
                details={"tp_attn": pc.tp_attn},
            )
        if pc.ep > 1 and not program.is_moe:
            return Refusal(
                code="ep_on_dense",
                message=f"Expert parallelism (EP={pc.ep}) is not applicable to dense model {program.display_name}.",
                details={"ep": pc.ep},
            )
        # Stage-filling mesh check when composing regions
        attn_g = pc.tp_attn * pc.dp_attn
        dense_g = pc.tp_ffn * pc.dp_attn
        moe_g = pc.tp_moe * pc.ep
        non_one = {g for g in (attn_g, dense_g, moe_g) if g > 1}
        if len(non_one) > 1 and not (attn_g == 1 and dense_g == 1 and moe_g > 1):
            return Refusal(
                code="invalid_mesh",
                message=(
                    f"Mismatched per-stage GPU counts: attn={attn_g} (tp_attn={pc.tp_attn}*dp_attn={pc.dp_attn}), "
                    f"dense={dense_g}, moe={moe_g} (tp_moe={pc.tp_moe}*ep={pc.ep})."
                ),
                details={"attn_group": attn_g, "dense_group": dense_g, "moe_group": moe_g},
            )

        h = program.named_dims.get("H", 0)
        if pc.tp_attn > 1 and h > 0 and (h % pc.tp_attn != 0):
            return Refusal(
                code="head_indivisible",
                message=f"Attention heads H={h} is not evenly divisible by tp_attn={pc.tp_attn}.",
                details={"H": h, "tp_attn": pc.tp_attn},
            )

        e = program.named_dims.get("E", 0)
        if pc.ep > 1 and e > 0 and (e % pc.ep != 0):
            return Refusal(
                code="expert_indivisible",
                message=f"Routed experts E={e} is not evenly divisible by ep={pc.ep}.",
                details={"E": e, "ep": pc.ep},
            )

        f = program.named_dims.get("F", 0)
        if pc.tp_ffn > 1 and f > 0 and (f % pc.tp_ffn != 0):
            return Refusal(
                code="ffn_indivisible",
                message=f"FFN intermediate F={f} is not evenly divisible by tp_ffn={pc.tp_ffn}.",
                details={"F": f, "tp_ffn": pc.tp_ffn},
            )

        fe = program.named_dims.get("Fe", 0)
        if pc.tp_moe > 1 and fe > 0 and (fe % pc.tp_moe != 0):
            return Refusal(
                code="ffn_indivisible",
                message=f"MoE expert intermediate Fe={fe} is not evenly divisible by tp_moe={pc.tp_moe}.",
                details={"Fe": fe, "tp_moe": pc.tp_moe},
            )
        return None

    def compile(
        self,
        program: ExecutionProgram,
        parallel: ParallelConfig,
        policy: EnginePolicy,
    ) -> DistributedProgram:
        refusal = self._validate_legality(program, parallel)
        if refusal is not None:
            return DistributedProgram(
                program=program,
                parallel=parallel,
                shard_plan={},
                pp_stage_map={0: [s.stage_id for s in program.stages]},
                refusal=refusal,
            )

        # Trivial 1-GPU fast path
        if (
            parallel.tp_attn == 1
            and parallel.tp_ffn == 1
            and parallel.tp_moe == 1
            and parallel.ep == 1
            and parallel.dp_attn == 1
            and parallel.pp == 1
        ):
            return DistributedProgram(
                program=program,
                parallel=parallel,
                shard_plan={},
                pp_stage_map={0: [s.stage_id for s in program.stages]},
                refusal=None,
            )

        d_model = program.named_dims.get("D", 4096)
        hkv = program.named_dims.get("Hkv", program.named_dims.get("H", 1))
        e_tot = program.named_dims.get("E", 0)
        top_k = program.named_dims.get("K", 1)
        n_group = program.named_dims.get("n_group", 1)
        topk_group = program.named_dims.get("topk_group", 1)
        act_dtype = program.activation_dtype

        shard_plan: dict[str, ShardAssignment] = {}
        new_stages: list[StageBlock] = []
        warnings = list(program.warnings)

        if parallel.tp_attn > hkv > 0:
            warnings.append(
                f"tp_attn={parallel.tp_attn} > Hkv={hkv}: replicating KV heads across {parallel.tp_attn // math.gcd(hkv, parallel.tp_attn)} rank(s)."
            )

        for stage in program.stages:
            new_ops: list[ExecOp] = []
            for op in stage.ops:
                rule_spec: ShardingRuleSpec = policy.resolve_sharding(
                    op.role,
                    model_type=program.model_type,
                    model_id=program.model_id,
                    overrides=parallel.shard_overrides or None,
                )
                b_den = parallel.dp_attn
                updated = op.model_copy(update={"batch_scale_den": b_den})

                # Sequence parallelism shrinks residual-domain norms/adds by tp_attn
                if parallel.sequence_parallel and op.role in ("attn_norm", "ffn_norm", "final_norm", "residual_add"):
                    updated = updated.model_copy(
                        update={
                            "inputs": tuple(
                                td.model_copy(
                                    update={"axes": (td.axes[0].scaled(den=parallel.tp_attn), *td.axes[1:])}
                                )
                                if td.axes
                                else td
                                for td in updated.inputs
                            ),
                            "outputs": tuple(
                                td.model_copy(
                                    update={"axes": (td.axes[0].scaled(den=parallel.tp_attn), *td.axes[1:])}
                                )
                                if td.axes
                                else td
                                for td in updated.outputs
                            ),
                            "flops_per_token": updated.flops_per_token / float(parallel.tp_attn),
                        }
                    )
                    shard_plan[op.exec_op_id] = ShardAssignment(
                        exec_op_id=op.exec_op_id,
                        rule="sequence_parallel",
                        axis="tp_attn",
                        tp_divisor=parallel.tp_attn,
                        divisor=parallel.tp_attn,
                    )
                    new_ops.append(updated)
                    continue

                # Attention core & SSM core sharding
                if op.kind == "attention" and op.cache is not None:
                    c = op.cache
                    kv_div = min(hkv, parallel.tp_attn) if (c.kv_head_axis_shardable and hkv > 0) else 1
                    new_cache = c.model_copy(
                        update={
                            "compute_shard_divisor": parallel.tp_attn,
                            "kv_shard_divisor": max(1, kv_div),
                        }
                    )
                    updated = updated.model_copy(
                        update={
                            "cache": new_cache,
                            "inputs": _scale_last_axis(updated.inputs, parallel.tp_attn),
                            "outputs": _scale_last_axis(updated.outputs, parallel.tp_attn),
                        }
                    )
                    shard_plan[op.exec_op_id] = ShardAssignment(
                        exec_op_id=op.exec_op_id,
                        rule="head_parallel",
                        axis="tp_attn",
                        tp_divisor=parallel.tp_attn,
                        dp_divisor=parallel.dp_attn,
                        divisor=parallel.tp_attn,
                        note=f"KV shard divisor={kv_div} ({'replicated MLA latent' if not c.kv_head_axis_shardable else 'sharded heads'})",
                    )
                    new_ops.append(updated)
                    continue

                if op.kind == "ssm_scan" and op.cache is not None:
                    new_cache = op.cache.model_copy(update={"state_shard_divisor": parallel.tp_attn})
                    updated = updated.model_copy(
                        update={
                            "cache": new_cache,
                            "flops_per_token": updated.flops_per_token / float(parallel.tp_attn),
                            "weights": tuple(
                                w.model_copy(update={"shard_divisor": w.shard_divisor * parallel.tp_attn})
                                for w in updated.weights
                            ),
                        }
                    )
                    shard_plan[op.exec_op_id] = ShardAssignment(
                        exec_op_id=op.exec_op_id,
                        rule="head_parallel",
                        axis="tp_attn",
                        tp_divisor=parallel.tp_attn,
                        divisor=parallel.tp_attn,
                    )
                    new_ops.append(updated)
                    continue

                # MoE dispatch / combine collective anchors
                if op.role == "moe_permute":
                    updated = updated.model_copy(
                        update={"moe_token_scale": float(parallel.dp_attn) / float(max(1, parallel.ep))}
                    )
                    new_ops.append(updated)
                    # Insert AllToAll(dispatch) when EP > 1 and ranks hold distinct token partitions
                    if parallel.ep > 1 and (parallel.dp_attn > 1 or parallel.tp_attn > 1):
                        a2a_id = f"{op.exec_op_id}.a2a_dispatch"
                        new_ops.append(
                            ExecOp(
                                exec_op_id=a2a_id,
                                display_label=f"AllToAll Dispatch (EP={parallel.ep})",
                                origin_node_ids=op.origin_node_ids,
                                kind="comm",
                                role="comm",
                                comm=CommSpec(
                                    comm_op="all_to_all",
                                    group_size=parallel.ep,
                                    group_axis="ep",
                                    payload_axes=(
                                        AxisTerm(symbol="T", scale_num=max(1, top_k)),
                                        AxisTerm(symbol="D", static_size=max(1, d_model)),
                                    ),
                                    dtype=act_dtype,
                                    moe_num_experts=e_tot,
                                    moe_top_k=top_k,
                                    moe_n_group=n_group,
                                    moe_topk_group=topk_group,
                                    dedup_dispatch=True,
                                    batch_scale_den=parallel.dp_attn,
                                    note="MoE EP token dispatch",
                                ),
                                compute_dtype=act_dtype,
                                batch_scale_den=parallel.dp_attn,
                            )
                        )
                    continue

                if op.role == "moe_combine":
                    updated = updated.model_copy(
                        update={"moe_token_scale": float(parallel.dp_attn) / float(max(1, parallel.ep))}
                    )
                    if parallel.ep > 1:
                        if parallel.dp_attn > 1 or parallel.tp_attn > 1:
                            a2a_id = f"{op.exec_op_id}.a2a_combine"
                            new_ops.append(
                                ExecOp(
                                    exec_op_id=a2a_id,
                                    display_label=f"AllToAll Combine (EP={parallel.ep})",
                                    origin_node_ids=op.origin_node_ids,
                                    kind="comm",
                                    role="comm",
                                    comm=CommSpec(
                                        comm_op="all_to_all",
                                        group_size=parallel.ep,
                                        group_axis="ep",
                                        payload_axes=(
                                            AxisTerm(symbol="T", scale_num=max(1, top_k)),
                                            AxisTerm(symbol="D", static_size=max(1, d_model)),
                                        ),
                                        dtype=act_dtype,
                                        moe_num_experts=e_tot,
                                        moe_top_k=top_k,
                                        moe_n_group=n_group,
                                        moe_topk_group=topk_group,
                                        dedup_dispatch=True,
                                        batch_scale_den=parallel.dp_attn,
                                        note="MoE EP token combine",
                                    ),
                                    compute_dtype=act_dtype,
                                    batch_scale_den=parallel.dp_attn,
                                )
                            )
                        else:
                            # All ranks hold all tokens -> zero A2A, emit AllReduce over EP!
                            ar_id = f"{op.exec_op_id}.ep_all_reduce"
                            new_ops.append(
                                ExecOp(
                                    exec_op_id=ar_id,
                                    display_label=f"AllReduce MoE (EP={parallel.ep})",
                                    origin_node_ids=op.origin_node_ids,
                                    kind="comm",
                                    role="comm",
                                    comm=CommSpec(
                                        comm_op="all_reduce",
                                        group_size=parallel.ep,
                                        group_axis="ep",
                                        payload_axes=(
                                            AxisTerm(symbol="T"),
                                            AxisTerm(symbol="D", static_size=max(1, d_model)),
                                        ),
                                        dtype=act_dtype,
                                        batch_scale_den=1,
                                        note="Owner-included EP combine reduces via AllReduce",
                                    ),
                                    compute_dtype=act_dtype,
                                )
                            )
                    new_ops.append(updated)
                    continue

                # FFN / MoE intermediate activation ops
                if op.role in ("ffn_act", "ffn_gate_mul") and parallel.tp_ffn > 1:
                    updated = updated.model_copy(
                        update={
                            "inputs": _scale_last_axis(updated.inputs, parallel.tp_ffn),
                            "outputs": _scale_last_axis(updated.outputs, parallel.tp_ffn),
                            "flops_per_token": updated.flops_per_token / float(parallel.tp_ffn),
                        }
                    )
                    new_ops.append(updated)
                    continue

                if op.role == "moe_act":
                    moe_div = max(1, parallel.ep * parallel.tp_moe)
                    updated = updated.model_copy(
                        update={
                            "inputs": _scale_last_axis(updated.inputs, parallel.tp_moe),
                            "outputs": _scale_last_axis(updated.outputs, parallel.tp_moe),
                            "flops_per_token": updated.flops_per_token * (float(parallel.dp_attn) / float(moe_div)),
                        }
                    )
                    new_ops.append(updated)
                    continue

                # General weight-bearing ops governed by EnginePolicy rules
                if rule_spec.rule == "col_parallel":
                    deg = _axis_degree(rule_spec.axis, parallel)
                    eff_div = deg
                    if rule_spec.kv_replicate_if_needed and hkv > 0:
                        eff_div = max(1, min(hkv, deg))
                    if eff_div > 1:
                        # Sequence parallelism inserts AllGather before first col-parallel entry
                        if parallel.sequence_parallel and op.role in ("attn_qkv", "attn_q", "ffn_gate_up", "ffn_gate"):
                            new_ops.append(
                                ExecOp(
                                    exec_op_id=f"{op.exec_op_id}.sp_all_gather",
                                    display_label=f"AllGather SP (TP={deg})",
                                    origin_node_ids=op.origin_node_ids,
                                    kind="comm",
                                    role="comm",
                                    comm=CommSpec(
                                        comm_op="all_gather",
                                        group_size=deg,
                                        group_axis=_axis_to_comm_group(rule_spec.axis),
                                        payload_axes=(
                                            AxisTerm(symbol="T"),
                                            AxisTerm(symbol="D", static_size=max(1, d_model)),
                                        ),
                                        dtype=act_dtype,
                                        batch_scale_den=b_den,
                                    ),
                                    compute_dtype=act_dtype,
                                    batch_scale_den=b_den,
                                )
                            )
                        new_gemm = (
                            updated.gemm.model_copy(update={"n": max(1, updated.gemm.n // eff_div)})
                            if updated.gemm is not None
                            else None
                        )
                        updated = updated.model_copy(
                            update={
                                "gemm": new_gemm,
                                "outputs": _scale_last_axis(updated.outputs, eff_div),
                                "weights": tuple(
                                    w.model_copy(update={"shard_divisor": w.shard_divisor * eff_div})
                                    for w in updated.weights
                                ),
                                "flops_per_token": updated.flops_per_token / float(eff_div),
                            }
                        )
                    shard_plan[op.exec_op_id] = ShardAssignment(
                        exec_op_id=op.exec_op_id,
                        rule=rule_spec.rule,
                        axis=rule_spec.axis,
                        tp_divisor=eff_div,
                        dp_divisor=parallel.dp_attn,
                        divisor=eff_div,
                        note=rule_spec.note,
                    )
                    new_ops.append(updated)
                    # Optional trailing comm (e.g. lm_head vocab AllGather)
                    if eff_div > 1 and rule_spec.emits_comm == "all_gather":
                        v_dim = program.named_dims.get("V", updated.gemm.n * eff_div if updated.gemm else 32000)
                        new_ops.append(
                            ExecOp(
                                exec_op_id=f"{op.exec_op_id}.all_gather",
                                display_label=f"AllGather Logits (TP={eff_div})",
                                origin_node_ids=op.origin_node_ids,
                                kind="comm",
                                role="comm",
                                comm=CommSpec(
                                    comm_op="all_gather",
                                    group_size=eff_div,
                                    group_axis=_axis_to_comm_group(rule_spec.axis),
                                    payload_axes=(
                                        AxisTerm(symbol="B"),
                                        AxisTerm(symbol="V", static_size=max(1, v_dim)),
                                    ),
                                    dtype=act_dtype,
                                    batch_scale_den=b_den,
                                    note="Gather vocab logits across TP ranks",
                                ),
                                compute_dtype=act_dtype,
                                batch_scale_den=b_den,
                            )
                        )
                    continue

                if rule_spec.rule == "row_parallel":
                    deg = _axis_degree(rule_spec.axis, parallel)
                    if deg > 1:
                        new_gemm = (
                            updated.gemm.model_copy(update={"k": max(1, updated.gemm.k // deg)})
                            if updated.gemm is not None
                            else None
                        )
                        updated = updated.model_copy(
                            update={
                                "gemm": new_gemm,
                                "inputs": _scale_last_axis(updated.inputs, deg),
                                "weights": tuple(
                                    w.model_copy(update={"shard_divisor": w.shard_divisor * deg})
                                    for w in updated.weights
                                ),
                                "flops_per_token": updated.flops_per_token / float(deg),
                            }
                        )
                    shard_plan[op.exec_op_id] = ShardAssignment(
                        exec_op_id=op.exec_op_id,
                        rule=rule_spec.rule,
                        axis=rule_spec.axis,
                        tp_divisor=deg,
                        dp_divisor=parallel.dp_attn,
                        divisor=deg,
                        note=rule_spec.note,
                    )
                    new_ops.append(updated)
                    if deg > 1 and rule_spec.emits_comm in ("all_reduce", "reduce_scatter"):
                        comm_kind: CommOpKind = "reduce_scatter" if parallel.sequence_parallel else "all_reduce"
                        new_ops.append(
                            ExecOp(
                                exec_op_id=f"{op.exec_op_id}.{comm_kind}",
                                display_label=f"{'ReduceScatter' if comm_kind == 'reduce_scatter' else 'AllReduce'} (TP={deg})",
                                origin_node_ids=op.origin_node_ids,
                                kind="comm",
                                role="comm",
                                comm=CommSpec(
                                    comm_op=comm_kind,
                                    group_size=deg,
                                    group_axis=_axis_to_comm_group(rule_spec.axis),
                                    payload_axes=(
                                        AxisTerm(symbol="T"),
                                        AxisTerm(symbol="D", static_size=max(1, d_model)),
                                    ),
                                    dtype=act_dtype,
                                    batch_scale_den=b_den,
                                    note=f"Row-parallel reduction for {op.role}",
                                ),
                                compute_dtype=act_dtype,
                                batch_scale_den=b_den,
                            )
                        )
                    continue

                if rule_spec.rule == "vocab_parallel":
                    deg = _axis_degree(rule_spec.axis, parallel)
                    if deg > 1:
                        updated = updated.model_copy(
                            update={
                                "weights": tuple(
                                    w.model_copy(update={"shard_divisor": w.shard_divisor * deg})
                                    for w in updated.weights
                                )
                            }
                        )
                    shard_plan[op.exec_op_id] = ShardAssignment(
                        exec_op_id=op.exec_op_id,
                        rule=rule_spec.rule,
                        axis=rule_spec.axis,
                        tp_divisor=deg,
                        divisor=deg,
                        note=rule_spec.note,
                    )
                    new_ops.append(updated)
                    if deg > 1:
                        new_ops.append(
                            ExecOp(
                                exec_op_id=f"{op.exec_op_id}.all_reduce",
                                display_label=f"AllReduce Embed (TP={deg})",
                                origin_node_ids=op.origin_node_ids,
                                kind="comm",
                                role="comm",
                                comm=CommSpec(
                                    comm_op="all_reduce",
                                    group_size=deg,
                                    group_axis=_axis_to_comm_group(rule_spec.axis),
                                    payload_axes=(
                                        AxisTerm(symbol="T"),
                                        AxisTerm(symbol="D", static_size=max(1, d_model)),
                                    ),
                                    dtype=act_dtype,
                                    batch_scale_den=b_den,
                                ),
                                compute_dtype=act_dtype,
                                batch_scale_den=b_den,
                            )
                        )
                    continue

                if rule_spec.rule in ("expert_col", "expert_row"):
                    ep_div = _axis_degree(rule_spec.ep_axis or "ep", parallel)
                    tp_div = _axis_degree(rule_spec.tp_axis or "tp_moe", parallel)
                    tot_div = max(1, ep_div * tp_div)
                    new_gemm = updated.gemm
                    if new_gemm is not None:
                        g_local = max(1, new_gemm.groups // ep_div)
                        if rule_spec.rule == "expert_col":
                            new_gemm = new_gemm.model_copy(
                                update={"groups": g_local, "n": max(1, new_gemm.n // tp_div)}
                            )
                        else:
                            new_gemm = new_gemm.model_copy(
                                update={"groups": g_local, "k": max(1, new_gemm.k // tp_div)}
                            )
                    updated = updated.model_copy(
                        update={
                            "gemm": new_gemm,
                            "moe_token_scale": float(parallel.dp_attn) / float(max(1, ep_div)),
                            "weights": tuple(
                                w.model_copy(update={"shard_divisor": w.shard_divisor * tot_div})
                                for w in updated.weights
                            ),
                            "inputs": _scale_last_axis(updated.inputs, tp_div) if rule_spec.rule == "expert_row" else updated.inputs,
                            "outputs": _scale_last_axis(updated.outputs, tp_div) if rule_spec.rule == "expert_col" else updated.outputs,
                        }
                    )
                    shard_plan[op.exec_op_id] = ShardAssignment(
                        exec_op_id=op.exec_op_id,
                        rule=rule_spec.rule,
                        axis=f"ep={ep_div},tp_moe={tp_div}",
                        ep_divisor=ep_div,
                        tp_divisor=tp_div,
                        dp_divisor=parallel.dp_attn,
                        divisor=tot_div,
                        note=rule_spec.note,
                    )
                    new_ops.append(updated)
                    if rule_spec.rule == "expert_row" and tp_div > 1:
                        new_ops.append(
                            ExecOp(
                                exec_op_id=f"{op.exec_op_id}.tp_moe_all_reduce",
                                display_label=f"AllReduce MoE-TP (TP={tp_div})",
                                origin_node_ids=op.origin_node_ids,
                                kind="comm",
                                role="comm",
                                comm=CommSpec(
                                    comm_op="all_reduce",
                                    group_size=tp_div,
                                    group_axis="tp_moe",
                                    payload_axes=(
                                        AxisTerm(symbol="T", scale_num=max(1, top_k), scale_den=max(1, ep_div)),
                                        AxisTerm(symbol="D", static_size=max(1, d_model)),
                                    ),
                                    dtype=act_dtype,
                                    batch_scale_den=1,
                                    note="Expert-TP row-parallel reduction",
                                ),
                                compute_dtype=act_dtype,
                                batch_scale_den=parallel.dp_attn,
                            )
                        )
                    continue

                # Replicated default
                shard_plan[op.exec_op_id] = ShardAssignment(
                    exec_op_id=op.exec_op_id,
                    rule="replicated",
                    divisor=1,
                    dp_divisor=parallel.dp_attn,
                    note=rule_spec.note,
                )
                new_ops.append(updated)

            new_stages.append(stage.model_copy(update={"ops": new_ops}))

        # Partition across PP stages (inserting P2P cuts)
        final_stages, pp_map = _partition_stages_for_pp(
            new_stages,
            parallel.pp,
            d_model=d_model,
            act_dtype=act_dtype,
            dp_attn=parallel.dp_attn,
        )
        dist_program = program.model_copy(update={"stages": final_stages, "warnings": warnings})
        return DistributedProgram(
            program=dist_program,
            parallel=parallel,
            shard_plan=shard_plan,
            pp_stage_map=pp_map,
            refusal=None,
        )
