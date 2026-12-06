"""High-level tracing entrypoint converting any HF model target into a validated Unified ModelIR."""

from __future__ import annotations

from collections import defaultdict

from ..resolver import ResolvedModel, resolve_model
from ..schema import ModelIR, TraceMode
from .inputs import build_meta_inputs
from .meta_tracer import RawTrace, run_meta_trace
from .semantic_lifter import lift_trace_to_ir
from .source_mapper import SourceMapper
from .static_fallback import build_static_module_trace
from .validator import validate_ir

# Distinct prime probe sizes that never collide with H (16/32/64/128), Dh (64/128/256), E (64/128/256),
# and straddle common chunk/compression strides (4, 16, 32, 64) via S1=17 < 64 < S2=71!
_PROBE1 = (2, 17, 11)
_PROBE2 = (3, 71, 13)


def _align_dual_probe_shapes(trace1: RawTrace, trace2: RawTrace) -> dict[str, list[int]]:
    """Map every `tensor_id` in `trace1` to its corresponding shape in `trace2`."""
    mapping: dict[str, list[int]] = {}

    # 1. Root inputs & outputs
    for sp1, sp2 in zip(trace1.root_inputs, trace2.root_inputs):
        mapping[sp1.tensor_id] = list(sp2.shape)
    for sp1, sp2 in zip(trace1.root_outputs, trace2.root_outputs):
        mapping.setdefault(sp1.tensor_id, list(sp2.shape))

    # 2. Modules matched by exact event_id
    m2_by_id = {m.event_id: m for m in trace2.modules}
    for m1 in trace1.modules:
        m2 = m2_by_id.get(m1.event_id)
        if m2 is None:
            continue
        if len(m1.inputs) == len(m2.inputs):
            for sp1, sp2 in zip(m1.inputs, m2.inputs):
                mapping.setdefault(sp1.tensor_id, list(sp2.shape))
        if len(m1.outputs) == len(m2.outputs):
            for sp1, sp2 in zip(m1.outputs, m2.outputs):
                mapping.setdefault(sp1.tensor_id, list(sp2.shape))

    # 3. Ops matched by (parent_event_id, op_name, local_index)
    ops2_buckets: dict[tuple[str | None, str], list] = defaultdict(list)
    for op2 in trace2.ops:
        ops2_buckets[(op2.parent_event_id, op2.op_name)].append(op2)
    ops1_counts: dict[tuple[str | None, str], int] = defaultdict(int)
    for op1 in trace1.ops:
        key = (op1.parent_event_id, op1.op_name)
        idx = ops1_counts[key]
        ops1_counts[key] = idx + 1
        bucket = ops2_buckets.get(key)
        if not bucket or idx >= len(bucket):
            continue
        op2 = bucket[idx]
        if len(op1.inputs) == len(op2.inputs):
            for sp1, sp2 in zip(op1.inputs, op2.inputs):
                mapping.setdefault(sp1.tensor_id, list(sp2.shape))
        if len(op1.outputs) == len(op2.outputs):
            for sp1, sp2 in zip(op1.outputs, op2.outputs):
                mapping.setdefault(sp1.tensor_id, list(sp2.shape))

    return mapping


def trace_resolved_model(
    resolved: ResolvedModel,
    batch_size: int = 1,
    seq_len: int = 16,
    decoder_seq_len: int = 8,
) -> ModelIR:
    source_mapper = SourceMapper(type(resolved.model))
    b1, s1, sdec1 = _PROBE1
    b2, s2, sdec2 = _PROBE2

    inputs1 = build_meta_inputs(
        resolved.model,
        resolved.config,
        resolved.task_archetype,
        batch_size=b1,
        seq_len=s1,
        decoder_seq_len=sdec1,
    )

    trace_mode: TraceMode = "meta_dynamic"
    probe2_shapes: dict[str, list[int]] | None = None
    trace_b, trace_s, trace_sdec = b1, s1, sdec1

    try:
        raw_trace = run_meta_trace(resolved.model, inputs1, source_mapper)
        # Run lightweight second prime-sized probe to solve exact symbolic axes with zero collisions
        try:
            inputs2 = build_meta_inputs(
                resolved.model,
                resolved.config,
                resolved.task_archetype,
                batch_size=b2,
                seq_len=s2,
                decoder_seq_len=sdec2,
            )
            probe2_mapper = SourceMapper(type(resolved.model))
            raw_trace2 = run_meta_trace(resolved.model, inputs2, probe2_mapper, capture_sources=False)
            probe2_shapes = _align_dual_probe_shapes(raw_trace, raw_trace2)
        except Exception:
            probe2_shapes = None
    except Exception as exc:
        # Retry once at user's requested (batch_size, seq_len) before falling back to static
        try:
            inputs_fallback = build_meta_inputs(
                resolved.model,
                resolved.config,
                resolved.task_archetype,
                batch_size=batch_size,
                seq_len=seq_len,
                decoder_seq_len=decoder_seq_len,
            )
            raw_trace = run_meta_trace(resolved.model, inputs_fallback, source_mapper)
            trace_b, trace_s, trace_sdec = batch_size, seq_len, decoder_seq_len
        except Exception:
            trace_mode = "static_fallback"
            raw_trace = build_static_module_trace(
                resolved.model,
                source_mapper,
                error_reason=f"{type(exc).__name__}: {exc}",
            )

    ref_trace: RawTrace | None = None
    if trace_mode == "meta_dynamic":
        if (batch_size, seq_len) == (trace_b, trace_s) and (
            resolved.task_archetype != "encoder_decoder" or decoder_seq_len == trace_sdec
        ):
            ref_trace = raw_trace
        else:
            try:
                inputs_ref = build_meta_inputs(
                    resolved.model,
                    resolved.config,
                    resolved.task_archetype,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    decoder_seq_len=decoder_seq_len,
                )
                ref_trace = run_meta_trace(
                    resolved.model,
                    inputs_ref,
                    SourceMapper(type(resolved.model)),
                    capture_sources=False,
                )
            except Exception:
                ref_trace = None

    ir = lift_trace_to_ir(
        trace=raw_trace,
        model=resolved.model,
        config=resolved.config,
        model_id=resolved.model_id,
        display_name=resolved.display_name,
        source_kind=resolved.source_kind,
        task_archetype=resolved.task_archetype,
        trace_mode=trace_mode,
        source_mapper=source_mapper,
        ckpt_meta=resolved.checkpoint_meta,
        batch_size=batch_size,
        seq_len=seq_len,
        decoder_seq_len=decoder_seq_len if resolved.task_archetype == "encoder_decoder" else None,
        trace_batch=trace_b,
        trace_seq=trace_s,
        trace_decoder_seq=trace_sdec if resolved.task_archetype == "encoder_decoder" else None,
        probe2_shapes=probe2_shapes,
        probe2_batch=b2 if probe2_shapes is not None else None,
        probe2_seq=s2 if probe2_shapes is not None else None,
        probe2_decoder_seq=(
            sdec2 if (probe2_shapes is not None and resolved.task_archetype == "encoder_decoder") else None
        ),
    )
    ir.validation = validate_ir(
        ir,
        resolved.model,
        ckpt_meta=resolved.checkpoint_meta,
        ref_trace=ref_trace,
        raw_trace=raw_trace if trace_mode == "meta_dynamic" else None,
    )
    return ir


def trace_model(
    target: str,
    revision: str = "main",
    batch_size: int = 1,
    seq_len: int = 16,
    fetch_safetensors_meta: bool = True,
) -> ModelIR:
    resolved = resolve_model(
        target,
        revision=revision,
        fetch_safetensors_meta=fetch_safetensors_meta,
    )
    return trace_resolved_model(resolved, batch_size=batch_size, seq_len=seq_len)
