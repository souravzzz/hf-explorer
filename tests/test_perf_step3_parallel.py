"""Step 3 tests: Minimal parallelism compiler, α-β + MoE collectives, comm->fusion, swap-in seam."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from hf_explorer.cli import main as cli_main
from hf_explorer.perf import (
    AlphaBetaCommPricer,
    AxisTerm,
    CommSpec,
    DistributedProgram,
    ParallelConfig,
    WorkloadPoint,
    compile_cell,
    evaluate_model_ir,
    lift_model_ir,
    load_hardware,
)
from hf_explorer.tracer import trace_model


@pytest.fixture(scope="module")
def ir_llama70b():
    return trace_model("llama-3.3-70b", fetch_safetensors_meta=False)


@pytest.fixture(scope="module")
def ir_deepseek_v3():
    return trace_model("deepseek-v3", fetch_safetensors_meta=False)


@pytest.fixture(scope="module")
def ir_deepseek_v32():
    return trace_model("deepseek-v3.2", fetch_safetensors_meta=False)


def test_llama70b_tp_scaling_and_allreduce_fused_rmsnorm(ir_llama70b) -> None:
    p = WorkloadPoint(phase="decode", batch_size=32, kv_len=4096)
    r1 = evaluate_model_ir(ir_llama70b, "b200", p, engine="vllm", parallel=ParallelConfig.tp(1))
    r4 = evaluate_model_ir(ir_llama70b, "b200", p, engine="vllm", parallel=ParallelConfig.tp(4))
    r8 = evaluate_model_ir(ir_llama70b, "b200", p, engine="vllm", parallel=ParallelConfig.tp(8))

    assert r1.step is not None and r4.step is not None and r8.step is not None
    # Per-rank weights shrink monotonically with TP
    assert r8.capacity.resident_weight_bytes < r4.capacity.resident_weight_bytes < r1.capacity.resident_weight_bytes
    assert r8.capacity.resident_weight_bytes == pytest.approx(r1.capacity.resident_weight_bytes / 8.0, rel=0.02)
    # Per-rank GQA KV bytes also shrink with TP (Hkv=8, TP=8 -> 1 KV head per rank)
    assert r8.capacity.kv_bytes_per_token_per_rank == pytest.approx(
        r1.capacity.kv_bytes_per_token_per_rank / 8.0, rel=1e-6
    )
    # TP=8 emits collectives & lower TPOT than TP=1
    assert r8.step.total_comm_bytes > 0
    assert r8.step.tpot_ms is not None and r1.step.tpot_ms is not None
    assert r8.step.tpot_ms < r1.step.tpot_ms
    # Law 4 (comm -> fusion): allreduce_fused_rmsnorm fires under TP=8 + vllm!
    assert any(f.rule_name == "allreduce_fused_rmsnorm" for f in r8.fusions)


def test_deepseek_v3_dp_ep_and_tp_ep_on_b200_and_mi355x(ir_deepseek_v3) -> None:
    p = WorkloadPoint(phase="decode", batch_size=64, kv_len=4096)
    # 671B FP8 fits on 8x B200 (192GB) and even 4x MI355X (288GB)!
    r_b200_dpep = evaluate_model_ir(ir_deepseek_v3, "b200", p, engine="vllm", parallel=ParallelConfig.dp_ep(8))
    r_mi_4_dpep = evaluate_model_ir(ir_deepseek_v3, "mi355x", p, engine="vllm", parallel=ParallelConfig.dp_ep(4))
    r_b200_tpep = evaluate_model_ir(ir_deepseek_v3, "b200", p, engine="vllm", parallel=ParallelConfig.tp_ep(4, 8))

    assert r_b200_dpep.refusal is None and r_b200_dpep.step is not None
    assert r_mi_4_dpep.refusal is None and r_mi_4_dpep.step is not None
    assert r_b200_tpep.refusal is None and r_b200_tpep.step is not None
    assert r_b200_dpep.step.total_comm_bytes > 0
    assert r_b200_dpep.total_gpus == 8
    assert r_mi_4_dpep.total_gpus == 4
    # MLA latent KV is NOT sharded under TP (kv_head_axis_shardable=False)
    r_tp8 = evaluate_model_ir(ir_deepseek_v3, "b200", p, engine="vllm", parallel=ParallelConfig.tp(8))
    assert r_tp8.capacity.kv_bytes_per_token_per_rank == pytest.approx(
        r_b200_dpep.capacity.kv_bytes_per_token_per_rank, rel=1e-6
    )


def test_deepseek_v32_indexer_replication_vs_cli_override(ir_deepseek_v32) -> None:
    prog = lift_model_ir(ir_deepseek_v32)
    cell_default = compile_cell(prog, phase="decode", engine="vllm", parallel=ParallelConfig.tp(8))
    cell_override = compile_cell(
        prog,
        phase="decode",
        engine="vllm",
        parallel=ParallelConfig(
            tp_attn=8,
            tp_ffn=8,
            tp_moe=8,
            shard_overrides={"attn_indexer": "col_parallel(tp_attn)"},
        ),
    )
    idx_ops_default = [s for s in cell_default.shard_plan.values() if "indexer" in s.exec_op_id]
    idx_ops_override = [s for s in cell_override.shard_plan.values() if "indexer" in s.exec_op_id]
    assert idx_ops_default, "Expected attn_indexer ops in DeepSeek-V3.2"
    assert all(s.rule == "replicated" and s.divisor == 1 for s in idx_ops_default)
    assert all(s.rule == "col_parallel" and s.divisor == 8 for s in idx_ops_override)


def test_group_limited_moe_routing_reduces_multinode_rdma() -> None:
    pricer = AlphaBetaCommPricer()
    b200 = load_hardware("b200")
    # Bandwidth-bound batch (64 tokens/rank across 64 EP ranks) so RDMA bytes dominate hop latency
    pt = WorkloadPoint(phase="decode", batch_size=4096, kv_len=4096)
    axes = (AxisTerm(symbol="T", scale_num=8), AxisTerm(symbol="D", static_size=7168))

    ungrouped = CommSpec(
        comm_op="all_to_all",
        group_size=64,
        group_axis="ep",
        payload_axes=axes,
        dtype="bfloat16",
        moe_num_experts=256,
        moe_top_k=8,
        moe_n_group=1,
        moe_topk_group=1,
        batch_scale_den=64,
    )
    grouped = ungrouped.model_copy(update={"moe_n_group": 8, "moe_topk_group": 4})

    w_ungrp, t_ungrp, _ = pricer.price_comm(ungrouped, pt, b200)
    w_grp, t_grp, _ = pricer.price_comm(grouped, pt, b200)
    # DeepSeek-V3 group-limited routing (4 of 8 groups) significantly reduces multi-node RDMA time
    assert w_grp < w_ungrp
    assert t_grp < t_ungrp * 0.85


def test_pp_partitions_stages_and_inserts_p2p(ir_llama70b) -> None:
    p = WorkloadPoint(phase="decode", batch_size=16, kv_len=4096)
    r_pp2 = evaluate_model_ir(ir_llama70b, "b200", p, engine="vllm", parallel=ParallelConfig.tp(2, pp=2))
    assert r_pp2.refusal is None and r_pp2.step is not None
    assert r_pp2.total_gpus == 4
    # Per-rank weights on PP=2 TP=2 ~ 1/4 of full model
    r1 = evaluate_model_ir(ir_llama70b, "b200", p, engine="vllm", parallel=ParallelConfig.tp(1))
    assert r_pp2.capacity.resident_weight_bytes == pytest.approx(
        r1.capacity.resident_weight_bytes / 4.0, rel=0.05
    )
    assert any(
        oc.per_rank_shape.startswith("p2p")
        for sc in r_pp2.stages
        for oc in sc.op_costs
    )


def test_structured_parallelism_refusals(ir_llama70b, ir_deepseek_v3) -> None:
    p = WorkloadPoint(phase="decode", batch_size=8, kv_len=2048)
    # EP on dense model -> ep_on_dense
    r_dense_ep = evaluate_model_ir(ir_llama70b, "b200", p, parallel=ParallelConfig.dp_ep(4))
    assert r_dense_ep.refusal is not None and r_dense_ep.refusal.code == "ep_on_dense"
    # Indivisible heads (H=64, TP=6) -> head_indivisible
    r_bad_tp = evaluate_model_ir(ir_llama70b, "b200", p, parallel=ParallelConfig.tp(6))
    assert r_bad_tp.refusal is not None and r_bad_tp.refusal.code == "head_indivisible"
    # Indivisible experts (E=256, EP=6) -> expert_indivisible
    r_bad_ep = evaluate_model_ir(ir_deepseek_v3, "b200", p, parallel=ParallelConfig.dp_ep(6))
    assert r_bad_ep.refusal is not None and r_bad_ep.refusal.code == "expert_indivisible"


def test_pluggable_parallelism_compiler_seam(ir_llama70b) -> None:
    class PassthroughCompiler:
        name = "custom_passthrough"

        def compile(self, program, parallel, policy) -> DistributedProgram:
            return DistributedProgram(
                program=program,
                parallel=parallel,
                shard_plan={},
                pp_stage_map={0: [s.stage_id for s in program.stages]},
            )

    p = WorkloadPoint(phase="decode", batch_size=4, kv_len=2048)
    res = evaluate_model_ir(
        ir_llama70b,
        "b200",
        p,
        parallel=ParallelConfig.tp(4),
        parallel_compiler=PassthroughCompiler(),
    )
    assert res.refusal is None and res.step is not None
    assert res.step.total_comm_bytes == 0.0


def test_cli_parallel_flags_and_json_output() -> None:
    runner = CliRunner()
    out = runner.invoke(
        cli_main,
        [
            "perf",
            "deepseek-v3",
            "--hw",
            "b200",
            "--engine",
            "vllm",
            "--dp-attn",
            "8",
            "--ep",
            "8",
            "-B",
            "64",
            "--kv",
            "4096",
            "--no-safetensors-meta",
            "--format",
            "json",
        ],
    )
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert data["refusal"] is None
    assert data["total_gpus"] == 8
    assert data["strategy_label"] == "ADP8·EP8"
    assert data["step"]["tpot_ms"] > 0
