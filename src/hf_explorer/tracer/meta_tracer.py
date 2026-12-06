"""Zero-RAM meta-device tracer using nn.Module hooks + TorchFunctionMode.

Captures exact hierarchical module executions, primitive tensor ops, dataflow edges
(including residuals & multi-input branches), tensor shapes/dtypes, and live
Hugging Face `modeling_*.py` callsite lines — with synthetic proxies for
data-dependent MoE routing ops (`.nonzero()`, `torch.where()`, `.item()`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

from ..schema import SourceRef, TensorSpec
from .source_mapper import SourceMapper


@dataclass
class TracedModuleEvent:
    event_id: str
    module_path: str
    module_class: str
    parent_event_id: str | None
    module: torch.nn.Module
    inputs: list[TensorSpec] = field(default_factory=list)
    outputs: list[TensorSpec] = field(default_factory=list)
    input_tensor_ids: list[str] = field(default_factory=list)
    output_tensor_ids: list[str] = field(default_factory=list)
    source_refs: list[SourceRef] = field(default_factory=list)
    order: int = 0


@dataclass
class TracedOpEvent:
    event_id: str
    op_name: str
    parent_event_id: str | None
    inputs: list[TensorSpec] = field(default_factory=list)
    outputs: list[TensorSpec] = field(default_factory=list)
    input_tensor_ids: list[str] = field(default_factory=list)
    output_tensor_ids: list[str] = field(default_factory=list)
    op_attrs: dict[str, Any] = field(default_factory=dict)
    source_ref: SourceRef | None = None
    order: int = 0


@dataclass
class RawTrace:
    root_inputs: list[TensorSpec] = field(default_factory=list)
    root_outputs: list[TensorSpec] = field(default_factory=list)
    modules: list[TracedModuleEvent] = field(default_factory=list)
    ops: list[TracedOpEvent] = field(default_factory=list)
    tensor_producers: dict[str, str] = field(default_factory=dict)  # tensor_id -> event_id
    tensor_specs: dict[str, TensorSpec] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _dtype_str(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def _extract_tensors(obj: Any, prefix: str = "") -> list[tuple[str, torch.Tensor]]:
    out: list[tuple[str, torch.Tensor]] = []
    if isinstance(obj, torch.Tensor):
        out.append((prefix, obj))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            out.extend(_extract_tensors(item, f"{prefix}[{i}]" if prefix else str(i)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_extract_tensors(v, key))
    elif hasattr(obj, "to_tuple") and callable(getattr(obj, "to_tuple")):
        # HF ModelOutput subclasses (BaseModelOutputWithPast, CausalLMOutputWithPast, etc.)
        if hasattr(obj, "items"):
            for k, v in obj.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                out.extend(_extract_tensors(v, key))
    return out


def _func_name(func: Any) -> str:
    name = getattr(func, "__name__", None)
    if not name:
        name = str(func)
    qual = getattr(func, "__qualname__", name)
    # Normalize common names: Tensor.matmul -> matmul, linear -> linear
    if "." in qual:
        qual = qual.split(".")[-1]
    return qual.strip("_") or name


def _contains_meta_tensor(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.device.type == "meta"
    if isinstance(obj, (list, tuple)):
        return any(_contains_meta_tensor(x) for x in obj)
    if isinstance(obj, dict):
        return any(_contains_meta_tensor(v) for v in obj.values())
    return False


def _move_cpu_tensors_to_meta(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.device.type != "meta":
            return obj.to("meta")
        return obj
    if isinstance(obj, tuple):
        return tuple(_move_cpu_tensors_to_meta(x) for x in obj)
    if isinstance(obj, list):
        return [_move_cpu_tensors_to_meta(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_cpu_tensors_to_meta(v) for k, v in obj.items()}
    return obj


# Ops whose results we should NEVER try to track as graph nodes (introspection/meta queries)
_IGNORED_OPS = {
    "__repr__",
    "__str__",
    "__format__",
    "__hash__",
    "dim",
    "ndim",
    "size",
    "shape",
    "numel",
    "stride",
    "storage_offset",
    "is_contiguous",
    "is_floating_point",
    "is_complex",
    "is_signed",
    "is_nested",
    "element_size",
    "device",
    "dtype",
    "layout",
    "requires_grad",
    "grad_fn",
    "is_leaf",
    "__len__",
}


class _MetaTraceMode(TorchFunctionMode):
    def __init__(
        self,
        trace: RawTrace,
        source_mapper: SourceMapper,
        module_stack: list[TracedModuleEvent],
        param_ids: set[int],
        max_ops: int = 25000,
    ) -> None:
        super().__init__()
        self.trace = trace
        self.source_mapper = source_mapper
        self.module_stack = module_stack
        self.param_ids = param_ids
        self.max_ops = max_ops
        self._counter = 0
        self._tensor_id_map: dict[int, str] = {}
        self._keepalive: list[torch.Tensor] = []  # Prevents GC id() reuse during trace
        self._tensor_seq = 0
        self._in_hook = False

    def register_tensor(self, t: torch.Tensor, name: str | None = None, producer_id: str | None = None) -> TensorSpec:
        oid = id(t)
        if oid not in self._tensor_id_map:
            self._tensor_seq += 1
            tid = f"t_{self._tensor_seq}"
            self._tensor_id_map[oid] = tid
            self._keepalive.append(t)
            spec = TensorSpec(
                tensor_id=tid,
                name=name,
                shape=list(t.shape),
                dtype=_dtype_str(t.dtype),
            )
            self.trace.tensor_specs[tid] = spec
            if producer_id:
                self.trace.tensor_producers[tid] = producer_id
            return spec
        tid = self._tensor_id_map[oid]
        spec = self.trace.tensor_specs[tid]
        if producer_id and tid not in self.trace.tensor_producers:
            self.trace.tensor_producers[tid] = producer_id
        return spec

    def lookup_tensor_spec(self, t: torch.Tensor, name: str | None = None) -> TensorSpec:
        return self.register_tensor(t, name=name)

    def _safe_op_attrs(self, func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        for k, v in kwargs.items():
            if isinstance(v, (int, float, bool, str)) or v is None:
                attrs[k] = v
            elif isinstance(v, (list, tuple)) and len(v) <= 8 and all(isinstance(x, (int, float, bool)) for x in v):
                attrs[k] = list(v)
        # Capture scalar args for common ops (transpose dims, chunk, softmax dim, scale, etc.)
        scalars = []
        for a in args[1:]:
            if isinstance(a, (int, float, bool, str)):
                scalars.append(a)
            elif isinstance(a, (list, tuple)) and len(a) <= 6 and all(isinstance(x, int) for x in a):
                scalars.append(list(a))
        if scalars and len(scalars) <= 4:
            attrs["args"] = scalars
        return attrs

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self._in_hook:
            return func(*args, **kwargs)

        raw_name = getattr(func, "__name__", "")
        op_name = _func_name(func)

        # Pass through pure metadata/property queries immediately
        if raw_name in _IGNORED_OPS or op_name in _IGNORED_OPS:
            return func(*args, **kwargs)

        # --- Synthetic proxies for data-dependent ops on meta tensors ---
        has_meta = _contains_meta_tensor(args) or _contains_meta_tensor(kwargs)

        if has_meta:
            # 1. nonzero() (e.g., MoE expert_hit = (expert_mask.sum(...) > 0).nonzero())
            if raw_name == "nonzero" or func is torch.nonzero:
                inp = args[0]
                as_tuple = bool(kwargs.get("as_tuple", False))
                ndim = max(1, inp.ndim) if isinstance(inp, torch.Tensor) else 1
                if as_tuple:
                    return tuple(torch.zeros((1,), dtype=torch.long, device="cpu") for _ in range(ndim))
                return torch.zeros((1, ndim), dtype=torch.long, device="cpu")

            # 2. single-arg torch.where(condition) -> tuple of 1D index tensors
            if func is torch.where and len(args) == 1 and "input" not in kwargs and "x" not in kwargs:
                inp = args[0]
                ndim = max(1, inp.ndim) if isinstance(inp, torch.Tensor) else 1
                return tuple(torch.zeros((1,), dtype=torch.long, device="cpu") for _ in range(ndim))

            # 3. scalar extractions: item(), tolist(), __bool__()
            if raw_name == "item":
                return 0
            if raw_name == "tolist":
                inp = args[0]
                if isinstance(inp, torch.Tensor) and inp.ndim == 0:
                    return 0
                return [0]
            if raw_name in ("__bool__", "bool"):
                # Don't intercept Tensor.bool() dtype cast! Only Python truthiness __bool__
                if raw_name == "__bool__":
                    return False

            # 4. torch.unique on meta tensor
            if func is torch.unique or raw_name == "unique":
                res = torch.zeros((1,), dtype=torch.long, device="meta")
                ret_inv = kwargs.get("return_inverse", False)
                ret_cnt = kwargs.get("return_counts", False)
                if ret_inv or ret_cnt:
                    parts = [res]
                    if ret_inv:
                        parts.append(torch.zeros_like(args[0], dtype=torch.long, device="meta"))
                    if ret_cnt:
                        parts.append(torch.ones((1,), dtype=torch.long, device="meta"))
                    return tuple(parts)
                return res

            # 5. torch.bincount on meta tensor
            if func is torch.bincount or raw_name == "bincount":
                minlength = int(kwargs.get("minlength", 1) or 1)
                return torch.empty((minlength,), dtype=torch.long, device="meta")

            # 6. Handle torch.Tensor.cpu() / .numpy() on meta tensors gracefully
            if raw_name == "cpu":
                inp = args[0]
                if isinstance(inp, torch.Tensor) and inp.numel() <= 1024:
                    return torch.zeros(inp.shape, dtype=inp.dtype, device="cpu")
                return inp

        # Execute the real PyTorch op; if mixed cpu/meta device error occurs, bridge CPU tensors to meta
        try:
            out = func(*args, **kwargs)
        except (RuntimeError, NotImplementedError) as exc:
            msg = str(exc)
            if has_meta and (
                "same device" in msg
                or "Expected all tensors" in msg
                or "meta" in msg
                or "not implemented for 'Meta'" in msg
                or "indices should be either on cpu" in msg
            ):
                try:
                    m_args = _move_cpu_tensors_to_meta(args)
                    m_kwargs = _move_cpu_tensors_to_meta(kwargs)
                    out = func(*m_args, **m_kwargs)
                except Exception:
                    # Handle boolean mask indexing `x[mask]` where mask is bool meta tensor -> dynamic dim
                    if raw_name == "__getitem__" and len(args) >= 2 and isinstance(args[0], torch.Tensor):
                        base_t = args[0]
                        out = torch.empty((1,) + tuple(base_t.shape[1:]), dtype=base_t.dtype, device="meta")
                    else:
                        raise
            else:
                raise

        # Record op event if it involves at least one tensor output & we're under cap
        if self._counter >= self.max_ops:
            return out

        out_tensors = _extract_tensors(out)
        if not out_tensors:
            return out

        # Ignore pure parameter/buffer lookups if no activation tensor is involved and no module context
        in_tensors = _extract_tensors(args) + _extract_tensors(kwargs)

        self._in_hook = True
        try:
            self._counter += 1
            parent_id = self.module_stack[-1].event_id if self.module_stack else None
            ev_id = f"op_{self._counter}"

            in_specs: list[TensorSpec] = []
            in_ids: list[str] = []
            for _, t in in_tensors:
                if id(t) in self.param_ids:
                    continue
                sp = self.lookup_tensor_spec(t)
                in_specs.append(sp)
                in_ids.append(sp.tensor_id)

            out_specs: list[TensorSpec] = []
            out_ids: list[str] = []
            for _, t in out_tensors:
                # Only set producer if this tensor doesn't already have one (avoids no-op
                # identity ops like contiguous()/to() overwriting an earlier module's output!)
                sp = self.register_tensor(t, producer_id=ev_id)
                out_specs.append(sp)
                out_ids.append(sp.tensor_id)

            src_ref = self.source_mapper.capture_callsite_ref(role="op")
            self.trace.ops.append(
                TracedOpEvent(
                    event_id=ev_id,
                    op_name=op_name,
                    parent_event_id=parent_id,
                    inputs=in_specs,
                    outputs=out_specs,
                    input_tensor_ids=in_ids,
                    output_tensor_ids=out_ids,
                    op_attrs=self._safe_op_attrs(func, args, kwargs),
                    source_ref=src_ref,
                    order=self._counter,
                )
            )
        finally:
            self._in_hook = False

        return out


def run_meta_trace(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    source_mapper: SourceMapper,
) -> RawTrace:
    """Execute `model(**inputs)` on meta device under hooks + TorchFunctionMode."""
    trace = RawTrace()
    module_stack: list[TracedModuleEvent] = []
    param_ids: set[int] = {id(p) for p in model.parameters()} | {id(b) for b in model.buffers()}

    # Map module object -> canonical dotted path
    mod_to_path: dict[int, str] = {}
    for name, mod in model.named_modules():
        mod_to_path[id(mod)] = name or "root"

    mode = _MetaTraceMode(trace, source_mapper, module_stack, param_ids)
    call_counts: dict[str, int] = {}
    order_seq = [0]

    # Register root input tensors
    for k, v in inputs.items():
        for sub_name, t in _extract_tensors(v, k):
            sp = mode.register_tensor(t, name=sub_name, producer_id=f"input.{k}")
            trace.root_inputs.append(sp)

    handles: list[Any] = []

    def make_pre_hook(mod_path: str):
        def _pre_hook(mod: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            mode._in_hook = True
            try:
                cnt = call_counts.get(mod_path, 0) + 1
                call_counts[mod_path] = cnt
                ev_id = mod_path if cnt == 1 else f"{mod_path}#{cnt}"
                parent_id = module_stack[-1].event_id if module_stack else None
                order_seq[0] += 1

                in_tensors = _extract_tensors(args) + _extract_tensors(kwargs)
                in_specs: list[TensorSpec] = []
                in_ids: list[str] = []
                for _, t in in_tensors:
                    if id(t) in param_ids:
                        continue
                    sp = mode.lookup_tensor_spec(t)
                    in_specs.append(sp)
                    in_ids.append(sp.tensor_id)

                refs = source_mapper.get_module_refs(mod)
                call_ref = source_mapper.capture_callsite_ref(role="call")
                if call_ref is not None:
                    refs.append(call_ref)

                ev = TracedModuleEvent(
                    event_id=ev_id,
                    module_path=mod_path,
                    module_class=type(mod).__name__,
                    parent_event_id=parent_id,
                    module=mod,
                    inputs=in_specs,
                    input_tensor_ids=in_ids,
                    source_refs=refs,
                    order=order_seq[0],
                )
                trace.modules.append(ev)
                module_stack.append(ev)
            finally:
                mode._in_hook = False

        return _pre_hook

    def _post_hook(mod: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any):
        mode._in_hook = True
        try:
            if not module_stack:
                return
            ev = module_stack.pop()
            out_tensors = _extract_tensors(output)
            for name, t in out_tensors:
                sp = mode.register_tensor(t, name=name, producer_id=ev.event_id)
                ev.outputs.append(sp)
                ev.output_tensor_ids.append(sp.tensor_id)
        finally:
            mode._in_hook = False

    for name, mod in model.named_modules():
        if name == "":
            continue  # Skip root model wrapper to avoid redundant outer container
        handles.append(mod.register_forward_pre_hook(make_pre_hook(name), with_kwargs=True))
        handles.append(mod.register_forward_hook(_post_hook, with_kwargs=True))

    try:
        with torch.no_grad(), mode:
            out = model(**inputs)
        # Register root outputs (preserve top-level field names like "logits")
        for name, t in _extract_tensors(out):
            sp = mode.lookup_tensor_spec(t, name=name)
            out_sp = TensorSpec(
                tensor_id=sp.tensor_id,
                name=name or sp.name or "logits",
                shape=list(sp.shape),
                sym_shape=list(sp.sym_shape),
                dtype=sp.dtype,
            )
            trace.root_outputs.append(out_sp)
    finally:
        for h in handles:
            h.remove()

    return trace
