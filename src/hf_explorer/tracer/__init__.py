"""High-level tracing entrypoint converting any HF model target into a Unified ModelIR."""

from __future__ import annotations

from ..resolver import ResolvedModel, resolve_model
from ..schema import ModelIR
from .inputs import build_meta_inputs
from .meta_tracer import run_meta_trace
from .semantic_lifter import lift_trace_to_ir
from .source_mapper import SourceMapper
from .static_fallback import build_static_module_trace


def trace_resolved_model(
    resolved: ResolvedModel,
    batch_size: int = 1,
    seq_len: int = 16,
    decoder_seq_len: int = 8,
) -> ModelIR:
    source_mapper = SourceMapper(type(resolved.model))
    inputs = build_meta_inputs(
        resolved.model,
        resolved.config,
        resolved.task_archetype,
        batch_size=batch_size,
        seq_len=seq_len,
        decoder_seq_len=decoder_seq_len,
    )

    trace_mode = "meta_dynamic"
    try:
        raw_trace = run_meta_trace(resolved.model, inputs, source_mapper)
    except Exception as exc:
        trace_mode = "static_fallback"
        raw_trace = build_static_module_trace(
            resolved.model,
            source_mapper,
            error_reason=f"{type(exc).__name__}: {exc}",
        )

    return lift_trace_to_ir(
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
    )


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
