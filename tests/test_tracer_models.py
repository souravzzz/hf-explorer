"""Acceptance & faithfulness invariant tests across modern HF architectures."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import PreTrainedConfig
from transformers.models.deepseek_v3 import DeepseekV3Config, DeepseekV3ForCausalLM
from transformers.models.llama import LlamaConfig, LlamaForCausalLM

from hf_explorer.resolver import list_presets, resolve_model
from hf_explorer.safetensors_meta import (
    TORCH_TO_STORAGE_DTYPE,
    normalize_torch_dtype_str,
)
from hf_explorer.tracer import trace_model
from hf_explorer.tracer.inputs import build_meta_inputs
from hf_explorer.tracer.meta_tracer import run_meta_trace
from hf_explorer.tracer.source_mapper import SourceMapper
from hf_explorer.tracer.validator import validate_ir

PRESET_IDS = [p.id for p in list_presets()]


@pytest.mark.parametrize("preset_id", PRESET_IDS)
def test_preset_meta_trace_and_all_invariants_pass(preset_id: str):
    ir = trace_model(preset_id, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    assert ir.model.trace_mode == "meta_dynamic", f"{preset_id} fell back: {ir.model.trace_warnings}"
    assert ir.model.total_params > 0
    assert ir.model.active_params > 0
    assert ir.model.active_params <= ir.model.total_params
    assert ir.model.untraced_params == 0, f"{preset_id} has {ir.model.untraced_params} untraced params"
    assert ir.model.total_weight_bytes > 0
    assert len(ir.sources) >= 1
    assert any(s.is_primary for s in ir.sources.values())
    assert len(ir.line_index) >= 1
    assert len(ir.edges) >= 4

    # Enforce EVERY faithfulness invariant!
    assert ir.validation.passed, (
        f"{preset_id} failed invariants: "
        + "; ".join(f"{c.name}: {c.summary} {c.details[:3]}" for c in ir.validation.checks if not c.passed)
    )
    for c in ir.validation.checks:
        assert c.passed, f"{preset_id} check '{c.name}' failed: {c.summary} ({c.details[:5]})"

    top_clean = [n for n in ir.nodes if n.parent_id is None and not n.is_plumbing]
    assert 4 <= len(top_clean) <= 18, f"Expected compact top-level spine for {preset_id}, got {len(top_clean)}"


def test_moe_active_params_substantially_smaller_than_total():
    for pid in ("qwen3-30b-a3b", "qwen4-35b-a3b", "ergo", "deepseek-v3"):
        ir = trace_model(pid, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
        ratio = ir.model.active_params / ir.model.total_params
        assert ratio < 0.25, f"{pid} active/total ratio too high: {ratio:.3f}"


def test_tied_weights_detected_and_lm_head_retains_compute_flops():
    for pid in ("gemma3-12b", "modernbert-base", "t5-base"):
        ir = trace_model(pid, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
        tied = [e for e in ir.edges if e.kind == "tied_weight"]
        assert len(tied) >= 1, f"Expected tied weight edge for {pid}"

    gemma = trace_model("gemma3-12b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    lm_head = next(n for n in gemma.nodes if n.label == "LM Head")
    # Storage is deduplicated (0 owned params), but execution still computes 2 * 3840 * 262208 FLOPs/tok!
    assert lm_head.metrics.total_params == 0
    assert lm_head.metrics.weight_bytes == 0
    assert lm_head.metrics.flops_per_token == 2 * 3840 * 262208
    assert lm_head.metrics.active_weight_bytes == 3840 * 262208 * 2


def test_deepseek_v3_mla_kv_cache_fp8_weights_and_grouped_mm_multifile_sync():
    ir = trace_model("deepseek-v3", batch_size=1, seq_len=16, fetch_safetensors_meta=False)

    # 1. MLA compressed KV cache: kv_lora_rank (512) + qk_rope_head_dim (64) = 576 elems -> 1152 B/tok in bf16
    attn = next(n for n in ir.nodes if n.label == "SelfAttention")
    assert attn.metrics.kv_elems_per_token == 576
    assert attn.metrics.kv_bytes_per_token == 1152
    # MLA quadratic attn coeff: 2 * 128 * (128+64 + 128) = 81920
    assert attn.metrics.flops_quadratic_coeff == 2 * 128 * (192 + 128)

    # 2. Mixed precision FP8 weights (blockwise 128x128) + BF16 norms/embeddings
    assert "fp8_e4m3" in ir.model.weight_dtype_summary
    assert "bfloat16" in ir.model.weight_dtype_summary

    # 3. grouped_mm links directly to transformers/integrations/moe.py (impl) AND modeling_deepseek_v3.py (call)
    grouped_nodes = [n for n in ir.nodes if n.op_name and "grouped_mm" in n.op_name]
    assert len(grouped_nodes) >= 1, "Expected grouped_mm op nodes inside DeepSeek-V3 Experts"
    for gn in grouped_nodes:
        files = [r.file for r in gn.source_refs]
        assert any("moe.py" in f for f in files), f"grouped_mm missing moe.py impl ref: {gn.source_refs}"
        assert any("modeling_deepseek_v3.py" in f for f in files), f"grouped_mm missing caller ref: {gn.source_refs}"
        assert gn.source_refs[0].role == "impl"
        assert "moe.py" in gn.source_refs[0].file
        assert gn.metrics.gemm_shapes, f"grouped_mm missing GEMM spec: {gn.id}"


def test_qwen4_dual_probe_symbolic_shapes_no_collision():
    ir = trace_model("qwen4-35b-a3b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    q_norm = next(n for n in ir.nodes if n.id.endswith("self_attn.q_norm"))
    assert q_norm.outputs
    sym = q_norm.outputs[0].sym_shape
    # Previously ['B', 'S', 'S', 'E(256)'] because seq_len=16 collided with H=16 and Dh=256 with E=256!
    assert sym == ["B", "S", "H(16)", "Dh(256)"] or sym == ["B", "H(16)", "S", "Dh(256)"], f"Bad sym shape: {sym}"

    # Verify DeltaNet fixed SSM recurrent state bytes are populated
    deltanet = next(n for n in ir.nodes if n.label == "DeltaNet")
    assert deltanet.metrics.state_bytes_per_seq > 0


def test_periodic_group_folding_on_hybrid_models():
    ergo = trace_model("ergo", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    ergo_repeats = [n for n in ergo.nodes if n.kind == "repeat"]
    assert any(n.repeat_count == 15 for n in ergo_repeats), f"Ergo repeats: {[(n.label, n.subtitle) for n in ergo_repeats]}"

    qwen4 = trace_model("qwen4-35b-a3b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    qwen4_repeats = [n for n in qwen4.nodes if n.kind == "repeat"]
    assert any(n.repeat_count == 10 for n in qwen4_repeats), f"Qwen4 repeats: {[(n.label, n.subtitle) for n in qwen4_repeats]}"


def test_compound_gemm_specs_carry_layer_names():
    ir = trace_model("llama-3-8b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    mlp = next(n for n in ir.nodes if n.label == "FeedForward")
    names = [g.name for g in mlp.metrics.gemm_shapes]
    assert set(names) >= {"gate_proj", "up_proj", "down_proj"}, f"Unexpected MLP GEMM names: {names}"

    attn = next(n for n in ir.nodes if n.label == "SelfAttention")
    attn_names = [g.name for g in attn.metrics.gemm_shapes]
    assert set(attn_names) >= {"q_proj", "k_proj", "v_proj", "o_proj"}, f"Unexpected Attn GEMM names: {attn_names}"


def test_moe_grouped_mm_attribution_and_no_leaked_weights():
    for pid in ("qwen4-35b-a3b", "qwen3-30b-a3b", "deepseek-v3", "ergo"):
        ir = trace_model(pid, batch_size=1, seq_len=16, fetch_safetensors_meta=False)
        index = ir.node_index()
        grouped_nodes = [n for n in ir.nodes if n.kind == "op" and not n.is_plumbing and n.op_name and "grouped_mm" in n.op_name]
        assert len(grouped_nodes) >= 2, f"{pid}: expected >=2 GroupedMM nodes, got {len(grouped_nodes)}"

        for gn in grouped_nodes:
            assert len(gn.parameters) == 1, f"{pid} {gn.id}: expected 1 param, got {gn.parameters}"
            assert gn.metrics.total_params > 0
            assert gn.metrics.active_params > 0
            assert gn.metrics.weight_bytes > 0
            assert gn.metrics.active_weight_bytes > 0
            assert gn.metrics.moe_total_expert_bytes > 0
            # Exactly 2 non-weight inputs: `input` (activation) and `offs` (control, int32)
            assert len(gn.inputs) == 2, f"{pid} {gn.id}: expected 2 inputs (no leaked weight), got {gn.inputs}"
            assert gn.inputs[0].name == "input" and gn.inputs[0].role == "activation"
            assert gn.inputs[1].name == "offs" and gn.inputs[1].role == "control" and gn.inputs[1].dtype == "int32"

            parent = index.parent_of(gn)
            assert parent is not None, f"{pid} {gn.id} missing parent Experts container"
            assert parent.parameters == [], f"{pid} {parent.id} still owns params after delegation: {parent.parameters}"
            assert len(parent.metrics.gemm_shapes) >= 2, f"{pid} {parent.id} missing rolled-up GEMM shapes"

        if pid == "deepseek-v3":
            for gn in grouped_nodes:
                assert gn.metrics.gemm_shapes[0].dtype == "fp8_e4m3", f"Expected FP8 GEMM dtype, got {gn.metrics.gemm_shapes}"
            router_linears = [
                n for n in ir.nodes
                if n.kind == "op" and not n.is_plumbing and n.op_name == "linear" and n.parent_id and n.parent_id.endswith(".gate")
            ]
            assert router_linears, "Expected DeepSeek-V3 Router linear op"
            for rl in router_linears:
                assert len(rl.parameters) == 1
                assert rl.parameters[0].meta_dtype == "float32"
                assert rl.parameters[0].logical_dtype == "float32"
                assert len(rl.inputs) == 1 and rl.inputs[0].name == "input"

        if pid == "ergo":
            up_mm = next(n for n in grouped_nodes if any(p.name.endswith(".up_proj") for p in n.parameters))
            assert up_mm.metrics.gemm_shapes[0].k == 8192 and up_mm.metrics.gemm_shapes[0].n == 4096


def test_qwen4_deltanet_conv1d_and_multi_shape_meta_activation_parity():
    ir16 = trace_model("qwen4-35b-a3b", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    assert ir16.validation.passed

    # DeltaNet Conv1D must own conv1d.weight (not stolen by plumbing squeeze) with zero leaked weights
    conv_nodes = [n for n in ir16.nodes if n.kind == "op" and not n.is_plumbing and n.op_name == "conv1d"]
    assert conv_nodes, "Expected visible DeltaNet Conv1D op nodes"
    for cn in conv_nodes:
        assert len(cn.parameters) == 1 and cn.parameters[0].name.endswith(".conv1d.weight")
        assert cn.metrics.weight_bytes > 0 and cn.metrics.flops_per_token > 0
        assert len(cn.inputs) == 1 and cn.inputs[0].name == "input"

    # QSA indexer compression must evaluate ceil(16/4)=4 (not hardcoded 5 from probe1 S=17!)
    k_ln = next(n for n in ir16.nodes if n.id.endswith("indexer.k_layernorm"))
    assert k_ln.outputs[0].shape == [1, 4, 256], f"Wrong QSA k_layernorm shape: {k_ln.outputs[0]}"
    assert k_ln.outputs[0].sym_shape == ["B", "ceil(S/4)", 256]

    # Verify full meta activation parity at (B=2, S=70), straddling DeltaNet chunk_size=64 AND QSA stride=4!
    ir70 = trace_model("qwen4-35b-a3b", batch_size=2, seq_len=70, fetch_safetensors_meta=False)
    assert ir70.validation.passed, [
        (c.name, c.summary, c.details[:3]) for c in ir70.validation.checks if not c.passed
    ]
    k_ln70 = next(n for n in ir70.nodes if n.id.endswith("indexer.k_layernorm"))
    assert k_ln70.outputs[0].shape == [2, 18, 256]


def test_ergo_authentic_fp32_weights_and_activations():
    ir = trace_model("ergo", batch_size=1, seq_len=16, fetch_safetensors_meta=False)
    assert ir.validation.passed

    emb = next(n for n in ir.nodes if n.id == "model.embed_tokens")
    assert emb.parameters[0].meta_dtype == "float32"
    assert emb.parameters[0].logical_dtype == "float32"
    assert emb.parameters[0].storage_dtype == "F32"
    assert emb.outputs[0].dtype == "float32"

    ln0 = next(n for n in ir.nodes if n.id == "model.layers.0.input_layernorm")
    assert ln0.outputs[0].dtype == "float32"


def _write_safetensors_header(path: Path, header: dict) -> None:
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00" * 16)


def _write_checkpoint_config(
    save_dir: Path,
    cfg: PreTrainedConfig,
    quantization_config: dict[str, Any] | None = None,
) -> None:
    """Serialize architecture config plus optional checkpoint-level quantization metadata to `config.json`."""
    cfg.save_pretrained(str(save_dir))
    if quantization_config is not None:
        cfg_path = save_dir / "config.json"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        data["quantization_config"] = quantization_config
        cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_checkpoint_weight_parity_dense_and_fused_fp8_moe_and_negative_gates(tmp_path: Path):
    # 1. Dense Llama local directory with exact safetensors header parity
    llama_dir = tmp_path / "tiny-llama"
    llama_dir.mkdir()
    llama_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    _write_checkpoint_config(llama_dir, llama_cfg)
    with torch.device("meta"):
        llama_m = LlamaForCausalLM(llama_cfg)
    llama_hdr: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for pname, p in llama_m.named_parameters():
        st_dt = "BF16"
        nbytes = int(p.numel()) * 2
        llama_hdr[pname] = {"dtype": st_dt, "shape": list(p.shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    _write_safetensors_header(llama_dir / "model.safetensors", llama_hdr)

    ir_llama = trace_model(str(llama_dir), batch_size=1, seq_len=16, fetch_safetensors_meta=True)
    assert ir_llama.validation.passed, [
        (c.name, c.summary, c.details[:5]) for c in ir_llama.validation.checks if not c.passed
    ]
    ckpt_chk = next(c for c in ir_llama.validation.checks if c.name == "checkpoint_weight_parity")
    assert ckpt_chk.passed and "100% safetensors" in ckpt_chk.summary

    # 2. Fused MoE DeepSeek-V3 local dir with UNFUSED expert weights + FP8 scales + FP32 router/bias!
    ds_dir = tmp_path / "tiny-deepseek-v3"
    ds_dir.mkdir()
    ds_cfg = DeepseekV3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=64,
        q_lora_rank=64,
        qk_rope_head_dim=32,
        qk_nope_head_dim=32,
        v_head_dim=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    _write_checkpoint_config(
        ds_dir,
        ds_cfg,
        quantization_config={
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["embed_tokens", "lm_head", "gate"],
        },
    )
    with torch.device("meta"):
        ds_m = DeepseekV3ForCausalLM(ds_cfg)
    ds_hdr: dict = {"__metadata__": {"format": "pt"}}
    offset = 0

    def _add_tensor(name: str, shape: list[int], dt: str, bpe: int) -> None:
        nonlocal offset
        nb = int(torch.Size(shape).numel()) * bpe
        ds_hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nb]}
        offset += nb

    for pname, p in ds_m.named_parameters():
        if pname.endswith(".mlp.experts.gate_up_proj"):
            prefix = pname.removesuffix(".gate_up_proj")
            n_exp, two_fe, d_in = p.shape
            fe = two_fe // 2
            for e in range(n_exp):
                _add_tensor(f"{prefix}.{e}.gate_proj.weight", [fe, d_in], "F8_E4M3", 1)
                _add_tensor(f"{prefix}.{e}.gate_proj.weight_scale_inv", [max(1, fe // 128), max(1, d_in // 128)], "F32", 4)
                _add_tensor(f"{prefix}.{e}.up_proj.weight", [fe, d_in], "F8_E4M3", 1)
                _add_tensor(f"{prefix}.{e}.up_proj.weight_scale_inv", [max(1, fe // 128), max(1, d_in // 128)], "F32", 4)
        elif pname.endswith(".mlp.experts.down_proj"):
            prefix = pname.removesuffix(".down_proj")
            n_exp, d_out, fe = p.shape
            for e in range(n_exp):
                _add_tensor(f"{prefix}.{e}.down_proj.weight", [d_out, fe], "F8_E4M3", 1)
                _add_tensor(f"{prefix}.{e}.down_proj.weight_scale_inv", [max(1, d_out // 128), max(1, fe // 128)], "F32", 4)
        elif pname.endswith(".mlp.gate.weight"):
            _add_tensor(pname, list(p.shape), "F32", 4)
        elif p.ndim == 2 and not any(tok in pname for tok in ("embed_tokens", "lm_head", "layernorm", "norm")):
            _add_tensor(pname, list(p.shape), "F8_E4M3", 1)
            _add_tensor(
                f"{pname}_scale_inv",
                [max(1, p.shape[0] // 128), max(1, p.shape[1] // 128)],
                "F32",
                4,
            )
        else:
            _add_tensor(pname, list(p.shape), "BF16", 2)

    # Persistent buffer: e_score_correction_bias in F32
    for mod_name, mod in ds_m.named_modules():
        non_p = getattr(mod, "_non_persistent_buffers_set", set())
        for bname, buf in mod.named_buffers(recurse=False):
            if buf is not None and bname not in non_p:
                full_b = f"{mod_name}.{bname}" if mod_name else bname
                _add_tensor(full_b, list(buf.shape), "F32", 4)

    _write_safetensors_header(ds_dir / "model.safetensors", ds_hdr)

    ir_ds = trace_model(str(ds_dir), batch_size=1, seq_len=16, fetch_safetensors_meta=True)
    assert ir_ds.validation.passed, [
        (c.name, c.summary, c.details[:5]) for c in ir_ds.validation.checks if not c.passed
    ]
    ds_ckpt_chk = next(c for c in ir_ds.validation.checks if c.name == "checkpoint_weight_parity")
    assert ds_ckpt_chk.passed and "100% safetensors" in ds_ckpt_chk.summary

    # 3. Negative Gate Tests: prove the verification gate catches EVERY class of parity corruption!
    res = resolve_model(str(llama_dir), fetch_safetensors_meta=True)
    ref_inputs = build_meta_inputs(res.model, res.config, res.task_archetype, batch_size=1, seq_len=16)
    ref_trace = run_meta_trace(res.model, ref_inputs, SourceMapper(type(res.model)), capture_sources=False)

    # 3a. 1-dim weight shape mismatch in safetensors header
    bad_shape_meta = res.checkpoint_meta
    orig_q = bad_shape_meta.tensors["model.layers.0.self_attn.q_proj.weight"]
    orig_shape = list(orig_q.shape)
    orig_q.shape = [orig_shape[0], orig_shape[1] + 8]
    rep_shape = validate_ir(ir_llama, res.model, ckpt_meta=bad_shape_meta, ref_trace=ref_trace)
    assert not rep_shape.passed
    assert not next(c for c in rep_shape.checks if c.name == "checkpoint_weight_parity").passed
    orig_q.shape = orig_shape

    # 3b. 1-tensor weight dtype mismatch in safetensors header (F32 vs BF16)
    orig_dt = orig_q.dtype
    orig_q.dtype = "F32"
    rep_dt = validate_ir(ir_llama, res.model, ckpt_meta=bad_shape_meta, ref_trace=ref_trace)
    assert not rep_dt.passed
    assert not next(c for c in rep_dt.checks if c.name == "checkpoint_weight_parity").passed
    orig_q.dtype = orig_dt

    # 3c. Orphan checkpoint tensor
    from hf_explorer.safetensors_meta import TensorMeta

    bad_shape_meta.tensors["model.layers.0.ghost_weight"] = TensorMeta(
        name="model.layers.0.ghost_weight", dtype="BF16", shape=[16, 16], byte_size=512, shard="model.safetensors"
    )
    rep_orphan = validate_ir(ir_llama, res.model, ckpt_meta=bad_shape_meta, ref_trace=ref_trace)
    assert not rep_orphan.passed
    assert not next(c for c in rep_orphan.checks if c.name == "checkpoint_weight_parity").passed
    del bad_shape_meta.tensors["model.layers.0.ghost_weight"]

    # 3d. Activation shape mismatch vs meta reference run
    corrupted_act = ir_llama.model_copy(deep=True)
    emb_node = next(n for n in corrupted_act.nodes if n.id == "model.embed_tokens")
    emb_node.outputs[0].shape[-1] += 1
    rep_act_sh = validate_ir(corrupted_act, res.model, ckpt_meta=bad_shape_meta, ref_trace=ref_trace)
    assert not rep_act_sh.passed
    assert not next(c for c in rep_act_sh.checks if c.name == "meta_activation_parity").passed

    # 3e. Activation dtype mismatch vs meta reference run
    corrupted_dt = ir_llama.model_copy(deep=True)
    emb_node2 = next(n for n in corrupted_dt.nodes if n.id == "model.embed_tokens")
    emb_node2.outputs[0].dtype = "float32"
    rep_act_dt = validate_ir(corrupted_dt, res.model, ckpt_meta=bad_shape_meta, ref_trace=ref_trace)
    assert not rep_act_dt.passed
    assert not next(c for c in rep_act_dt.checks if c.name == "meta_activation_parity").passed

    # 3f. Leaked weight tensor in visible node inputs
    corrupted_leak = ir_llama.model_copy(deep=True)
    emb_node3 = next(n for n in corrupted_leak.nodes if n.id == "model.embed_tokens")
    emb_node3.inputs[0].role = "weight"
    rep_leak = validate_ir(corrupted_leak, res.model, ckpt_meta=bad_shape_meta, ref_trace=ref_trace)
    assert not rep_leak.passed
    assert not next(c for c in rep_leak.checks if c.name == "no_param_leaked_as_activation").passed
    assert TORCH_TO_STORAGE_DTYPE[normalize_torch_dtype_str("bfloat16")] == "BF16"
