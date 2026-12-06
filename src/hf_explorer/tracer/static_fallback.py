"""Static fallback extractor when dynamic meta-device forward tracing hits an unsupported op."""

from __future__ import annotations

import torch

from .meta_tracer import RawTrace, TracedModuleEvent
from .source_mapper import SourceMapper


def build_static_module_trace(
    model: torch.nn.Module,
    source_mapper: SourceMapper,
    error_reason: str,
) -> RawTrace:
    """Walk the nn.Module hierarchy statically so the explorer still renders a full tree + code sync."""
    trace = RawTrace()
    trace.warnings.append(
        f"Dynamic meta trace failed ({error_reason}); fell back to static nn.Module hierarchy."
    )

    order = 0
    for name, mod in model.named_modules():
        if name == "":
            continue
        order += 1
        parts = name.split(".")
        parent_id = ".".join(parts[:-1]) if len(parts) > 1 else None
        refs = source_mapper.get_module_refs(mod)
        trace.modules.append(
            TracedModuleEvent(
                event_id=name,
                module_path=name,
                module_class=type(mod).__name__,
                parent_event_id=parent_id,
                module=mod,
                source_refs=refs,
                order=order,
            )
        )
    return trace
