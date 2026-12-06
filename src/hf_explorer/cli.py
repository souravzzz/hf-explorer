"""Command-line interface for hf-explorer."""

from __future__ import annotations

import threading
import time
import webbrowser
from pathlib import Path
from typing import Literal

import click
import uvicorn

from .cache import IRCache
from .perf import (
    ParallelConfig,
    WorkloadPoint,
    evaluate_model_ir,
    list_hardware,
    load_hardware,
)
from .resolver import list_presets, normalize_model_target
from .server import create_app
from .tracer import trace_model


def _format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    val = float(n)
    for unit in ("KB", "MB", "GB"):
        val /= 1024.0
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}"
    return f"{n} B"


@click.group()
def main() -> None:
    """Interactive browser-based X-Ray model explorer for Hugging Face transformers."""


@main.command("serve")
@click.argument("model", required=False, default=None)
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host.")
@click.option("--port", default=8765, show_default=True, type=int, help="Bind port.")
@click.option("--no-browser", is_flag=True, help="Do not automatically open the browser.")
def serve_cmd(model: str | None, host: str, port: int, no_browser: bool) -> None:
    """Launch the local hf-explorer web app (optionally pre-loading MODEL)."""
    url = f"http://{host}:{port}"
    click.echo(f"Starting hf-explorer at {url}" + (f" (initial model: {model})" if model else ""))
    if not no_browser:
        def _open():
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()
    app = create_app(initial_model=model)
    uvicorn.run(app, host=host, port=port, log_level="info")


@main.command("trace")
@click.argument("model")
@click.option("-o", "--output", type=click.Path(path_type=Path), default=None, help="Output JSON path.")
@click.option("--revision", default="main", show_default=True, help="Hub revision.")
@click.option("--batch-size", default=1, show_default=True, type=int)
@click.option("--seq-len", default=16, show_default=True, type=int)
@click.option("--no-safetensors-meta", is_flag=True, help="Skip remote safetensors header probing.")
def trace_cmd(
    model: str,
    output: Path | None,
    revision: str,
    batch_size: int,
    seq_len: int,
    no_safetensors_meta: bool,
) -> None:
    """Trace MODEL on meta device and emit the Unified X-Ray JSON IR."""
    ir = trace_model(
        model,
        revision=revision,
        batch_size=batch_size,
        seq_len=seq_len,
        fetch_safetensors_meta=not no_safetensors_meta,
    )
    payload = ir.model_dump_json(indent=2)
    if output is not None:
        output.write_text(payload, encoding="utf-8")
        click.echo(
            f"Wrote {output} ({len(ir.nodes)} nodes, {len(ir.edges)} edges, "
            f"{ir.model.total_params:,} total / {ir.model.active_params:,} active params)"
        )
    else:
        click.echo(payload)


@main.command("presets")
def presets_cmd() -> None:
    """List built-in offline Hugging Face architecture presets."""
    cat_titles = {
        "dense": "Dense Baselines",
        "moe": "Frontier Sparse MoE",
        "hybrid_ssm": "Hybrid SSM & Linear-Attention",
        "encoder_vision": "Encoders, Seq2Seq & Vision",
    }
    by_cat: dict[str, list] = {}
    for p in list_presets():
        by_cat.setdefault(p.category, []).append(p)
    for cat in ("dense", "moe", "hybrid_ssm", "encoder_vision"):
        items = by_cat.get(cat)
        if not items:
            continue
        click.echo(f"\n[{cat_titles[cat]}]")
        for p in items:
            click.echo(
                f"  {p.id:<20} {p.approx_params:<19} {p.precision:<12} {p.attention_kind:<26} {p.routing_summary}"
            )


@main.command("hardware")
def hardware_cmd() -> None:
    """List built-in analytical hardware profiles."""
    click.echo(f"{'ID':<12} {'Name':<24} {'HBM':<10} {'BW':<11} {'BF16':<10} {'FP8':<10} {'FP4':<10} {'Scale-Up':<14}")
    click.echo("-" * 105)
    for hw in list_hardware():
        bf16 = hw.peak_tflops.get("bf16", 0)
        fp8 = hw.peak_tflops.get("fp8", 0)
        fp4 = hw.peak_tflops.get("fp4", 0)
        click.echo(
            f"{hw.id:<12} {hw.display_name:<24} {hw.hbm_gb:>5.0f} GB   "
            f"{hw.hbm_bw_gbps/1000:>5.1f} TB/s  "
            f"{bf16:>6.0f} TF  {fp8:>6.0f} TF  {fp4:>6.0f} TF  "
            f"{hw.scale_up_domain_size}x @ {hw.scale_up_bw_gbps:.0f} GB/s"
        )


@main.command("perf")
@click.argument("model")
@click.option("--hw", default="b200", show_default=True, help="Hardware ID (b200, mi355x) or YAML path.")
@click.option("--engine", default="vllm", show_default=True, help="Runtime engine policy (vllm, eager, or YAML path).")
@click.option("--tp", default=1, show_default=True, type=int, help="Tensor parallel degree (attn & dense FFN).")
@click.option("--tp-moe", default=None, type=int, help="Expert tensor parallel degree (defaults to 1 if --ep>1 else --tp).")
@click.option("--ep", default=1, show_default=True, type=int, help="Expert parallel degree (MoE models).")
@click.option("--dp-attn", default=1, show_default=True, type=int, help="Attention data parallel degree (WideEP).")
@click.option("--pp", default=1, show_default=True, type=int, help="Pipeline parallel stages.")
@click.option("--dp", default=1, show_default=True, type=int, help="Independent full-model DP replicas.")
@click.option("--sp", is_flag=True, help="Enable Megatron sequence parallelism on TP residual stream.")
@click.option(
    "--shard-override",
    multiple=True,
    help="Per-role sharding override 'role=rule', e.g. 'attn_indexer=col_parallel(tp_attn)'.",
)
@click.option("--compare-eager", is_flag=True, help="Show exact Eager vs Engine fusion savings delta.")
@click.option("--mode", type=click.Choice(["prefill", "decode"]), default="decode", show_default=True)
@click.option("-B", "--batch", default=1, show_default=True, type=int, help="Batch size.")
@click.option("-S", "--seq", default=4096, show_default=True, type=int, help="Prompt / sequence length.")
@click.option("--kv", default=4096, show_default=True, type=int, help="Cached KV length (decode).")
@click.option("--prefix", default=0, show_default=True, type=int, help="Prefix-cache hit length (prefill).")
@click.option("--kv-dtype", default=None, help="Optional KV cache dtype override (e.g. fp8_e4m3, bfloat16).")
@click.option("--cost-model", default="sol_roofline", show_default=True, help="Built-in name or 'module:Class' plugin.")
@click.option("--breakdown", type=click.Choice(["summary", "stages", "ops"]), default="summary", show_default=True)
@click.option("--format", "out_format", type=click.Choice(["table", "json"]), default="table", show_default=True)
@click.option("--revision", default="main", show_default=True, help="Hub revision.")
@click.option("--no-safetensors-meta", is_flag=True, help="Skip remote safetensors header probing.")
def perf_cmd(
    model: str,
    hw: str,
    engine: str,
    tp: int,
    tp_moe: int | None,
    ep: int,
    dp_attn: int,
    pp: int,
    dp: int,
    sp: bool,
    shard_override: tuple[str, ...],
    compare_eager: bool,
    mode: str,
    batch: int,
    seq: int,
    kv: int,
    prefix: int,
    kv_dtype: str | None,
    cost_model: str,
    breakdown: str,
    out_format: str,
    revision: str,
    no_safetensors_meta: bool,
) -> None:
    """Evaluate single-point analytical SoL performance projection for MODEL."""
    norm_target, norm_rev = normalize_model_target(model, revision)
    cache = IRCache()
    cache_key = (norm_target, norm_rev, 1, 16, not no_safetensors_meta)
    ir = cache.get(cache_key)
    if ir is None:
        ir = trace_model(
            norm_target,
            revision=norm_rev,
            batch_size=1,
            seq_len=16,
            fetch_safetensors_meta=not no_safetensors_meta,
        )
        cache.put(cache_key, ir)

    hw_spec = load_hardware(hw)
    phase_lit: Literal["prefill", "decode"] = "prefill" if mode == "prefill" else "decode"
    point = WorkloadPoint(
        phase=phase_lit,
        batch_size=batch,
        seq_len=seq,
        kv_len=kv,
        prefix_len=prefix,
        kv_dtype=kv_dtype,
    )
    overrides: dict[str, str] = {}
    for item in shard_override:
        if "=" not in item:
            raise click.BadParameter(f"Expected 'role=rule', got '{item}'")
        k, v = item.split("=", 1)
        overrides[k.strip()] = v.strip()

    eff_tp_moe = tp_moe if tp_moe is not None else (1 if ep > 1 else tp)
    parallel = ParallelConfig(
        tp_attn=tp,
        tp_ffn=tp,
        tp_moe=eff_tp_moe,
        ep=ep,
        dp_attn=dp_attn,
        pp=pp,
        dp_replicas=dp,
        sequence_parallel=sp,
        shard_overrides=overrides,
    )
    res = evaluate_model_ir(
        ir,
        hw_spec,
        point,
        engine=engine,
        parallel=parallel,
        cost_model=cost_model,
        include_fusion_delta=compare_eager,
    )

    if out_format == "json":
        click.echo(res.model_dump_json(indent=2))
        return

    click.echo(
        f"{res.display_name} ({res.model_type}) on {res.total_gpus}x {res.hardware_name} "
        f"[{res.strategy_label}] | engine={res.engine} cost_model={res.cost_model} | "
        f"{mode} B={batch} S={seq} KV={kv}" + (f" prefix={prefix}" if prefix else "")
    )
    cap = res.capacity
    click.echo(
        f"HBM: {cap.total_used_bytes/(1024**3):.1f} / {cap.total_hbm_bytes/(1024**3):.1f} GiB "
        f"({cap.utilization_pct:.1f}%) | "
        f"weights={cap.resident_weight_bytes/(1024**3):.1f} GiB, "
        f"kv={cap.kv_cache_bytes/(1024**3):.2f} GiB, "
        f"state={cap.recurrent_state_bytes/(1024**3):.2f} GiB, "
        f"act_peak={cap.activation_peak_bytes/(1024**3):.2f} GiB | "
        f"max_decode_B={cap.max_decode_batch_total}"
    )
    if res.refusal is not None:
        click.echo(f"REFUSED [{res.refusal.code}]: {res.refusal.message}")
        return
    assert res.step is not None
    st = res.step
    lat_str = f"TTFT={st.ttft_ms:.2f} ms" if st.ttft_ms is not None else f"TPOT={st.tpot_ms:.2f} ms"
    click.echo(
        f"Projection: {lat_str} | {st.tok_s_per_user:.1f} tok/s/user | "
        f"{st.tok_s_per_gpu:.1f} tok/s/GPU | "
        f"bound={st.dominant_bound} | "
        f"AI={st.arithmetic_intensity:.1f} FLOPs/B | "
        f"launches={st.launches_per_step}"
    )
    t_tot = max(st.t_step_s, 1e-12)
    b_parts = "  ".join(
        f"{k}={v*1e3:.2f}ms ({v/t_tot*100:.0f}%)"
        for k, v in st.time_by_bound_s.items()
        if v > 0
    )
    if b_parts:
        click.echo(f"Time by bound: {b_parts}")
    if res.fusion_delta is not None:
        fd = res.fusion_delta
        lat_delta = f", {fd.latency_saved_ms:.2f} ms faster" if fd.latency_saved_ms is not None else ""
        click.echo(
            f"Fusion delta (vs eager): -{fd.hbm_bytes_saved/1e9:.2f} GB HBM (-{fd.hbm_bytes_saved_pct:.1f}%), "
            f"-{fd.launches_saved} launches, "
            f"act_peak {fd.eager_act_peak_bytes/(1024**3):.2f} -> {fd.fused_act_peak_bytes/(1024**3):.2f} GiB"
            f"{lat_delta}"
        )

    if breakdown in ("stages", "ops"):
        click.echo("\nStages:")
        for sc in res.stages:
            pct = (sc.t_total_s / t_tot * 100.0) if t_tot > 0 else 0.0
            click.echo(
                f"  {sc.stage_id:<24} x{sc.repeat_count:<3} "
                f"{sc.t_total_s*1e3:>8.3f} ms ({pct:>5.1f}%)  "
                f"FLOPs={sc.total_flops/1e12:>6.2f} TF  HBM={sc.total_hbm_bytes/1e9:>6.2f} GB"
            )
            if breakdown == "ops":
                for oc in sc.op_costs:
                    op_ms = oc.t_total_s * sc.repeat_count * 1e3
                    op_pct = (oc.t_total_s * sc.repeat_count / t_tot * 100.0) if t_tot > 0 else 0.0
                    click.echo(
                        f"    {oc.role:<18} {oc.display_label:<22} "
                        f"{op_ms:>7.3f} ms ({op_pct:>4.1f}%) [{oc.bound_by:<7}] {oc.per_rank_shape}"
                    )


@main.group("cache")
def cache_group() -> None:
    """Inspect or remove hf-explorer's local IR and safetensors header caches."""


@cache_group.command("list")
def cache_list_cmd() -> None:
    """List cached model traces and safetensors header metadata."""
    summary = IRCache().list_entries()
    if not summary.entries:
        click.echo("hf-explorer cache is empty.")
        return
    click.echo(
        f"Cached models ({summary.ir_entries} IR trace(s), "
        f"{summary.safetensors_entries} header file(s), {_format_bytes(summary.total_bytes)} total):"
    )
    for e in summary.entries:
        rev_suffix = f"@{e.revision}" if e.revision != "main" else ""
        parts = []
        if e.ir_count:
            parts.append(f"IR×{e.ir_count}")
        if e.safetensors_cached:
            parts.append("headers")
        kinds = "+".join(parts) or "-"
        click.echo(
            f"  {e.target + rev_suffix:<42} {e.source_kind:<7} {kinds:<14} {_format_bytes(e.total_bytes)}"
        )


@cache_group.command("rm")
@click.argument("target")
@click.option("--revision", default=None, help="Only remove a specific revision (default: all revisions for TARGET).")
def cache_rm_cmd(target: str, revision: str | None) -> None:
    """Remove cached IR traces and safetensors headers for TARGET."""
    res = IRCache().remove(target, revision=revision)
    total_removed = res.removed_ir + res.removed_safetensors
    if total_removed == 0:
        click.echo(f"No cached entries found for '{target}'" + (f" (revision: {revision})" if revision else "") + ".")
        return
    click.echo(
        f"Removed {res.removed_ir} IR trace(s) and {res.removed_safetensors} header file(s) "
        f"for '{target}' (freed {_format_bytes(res.freed_bytes)})."
    )


@cache_group.command("clear")
def cache_clear_cmd() -> None:
    """Purge all hf-explorer IR trace and safetensors header caches."""
    res = IRCache().clear()
    if res.removed_ir == 0 and res.removed_safetensors == 0 and res.freed_bytes == 0:
        click.echo("hf-explorer cache is already empty.")
        return
    click.echo(
        f"Cleared {res.removed_ir} IR trace(s) and {res.removed_safetensors} header file(s) "
        f"(freed {_format_bytes(res.freed_bytes)})."
    )


if __name__ == "__main__":
    main()
