"""Zero-RAM meta-device tracer using nn.Module hooks + TorchFunctionMode.

Captures exact hierarchical module executions, named forward arguments, primitive tensor
ops (with full tensor+parameter arg shapes for exact FLOPs/GEMM analysis), dataflow edges,
tensor shapes/dtypes, and multi-file Hugging Face call stacks — with synthetic proxies for
data-dependent MoE routing ops (`.nonzero()`, `torch.where()`, `.item()`).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

from ..schema import SourceRef, TensorSpec
from .source_mapper import SourceMapper


@dataclass
class ParamInputSpec:
    name: str
    shape: list[int]
    dtype: str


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
    input_arg_names: list[str | None] = field(default_factory=list)
    output_arg_names: list[str | None] = field(default_factory=list)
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
    param_inputs: list[ParamInputSpec] = field(default_factory=list)
    all_in_shapes: list[tuple[list[int], str]] = field(default_factory=list)
    op_attrs: dict[str, Any] = field(default_factory=dict)
    source_refs: list[SourceRef] = field(default_factory=list)
    order: int = 0

    @property
    def source_ref(self) -> SourceRef | None:
        return self.source_refs[0] if self.source_refs else None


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
    elif isinstance(obj, dict) or (hasattr(obj, "to_tuple") and callable(obj.to_tuple) and hasattr(obj, "items")):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_extract_tensors(v, key))
    return out


def _func_name(func: Any) -> str:
    name = getattr(func, "__name__", None)
    if not name:
        name = str(func)
    qual = getattr(func, "__qualname__", name)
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
        param_id_to_name: dict[int, str],
        max_ops: int = 35000,
    ) -> None:
        super().__init__()
        self.trace = trace
        self.source_mapper = source_mapper
        self.module_stack = module_stack
        self.param_id_to_name = param_id_to_name
        self.max_ops = max_ops
        self._counter = 0
        self._tensor_id_map: dict[int, str] = {}
        self._keepalive: list[torch.Tensor] = []
        self._tensor_seq = 0
        self._in_hook = False

    def register_tensor(
        self,
        t: torch.Tensor,
        name: str | None = None,
        producer_id: str | None = None,
    ) -> TensorSpec:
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
        if name and not spec.name:
            spec.name = name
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
        scalars = []
        for a in args:
            if isinstance(a, (int, float, bool, str)):
                scalars.append(a)
            elif isinstance(a, (list, tuple)) and len(a) <= 6 and all(isinstance(x, int) for x in a):
                scalars.append(list(a))
        if scalars and len(scalars) <= 5:
            attrs["args"] = scalars
        return attrs

    def __torch_function__(
        self,
        func: Any,
        types: tuple[type[Any], ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if self._in_hook:
            return func(*args, **kwargs)

        raw_name = getattr(func, "__name__", "")
        op_name = _func_name(func)

        if raw_name in _IGNORED_OPS or op_name in _IGNORED_OPS:
            return func(*args, **kwargs)

        has_meta = _contains_meta_tensor(args) or _contains_meta_tensor(kwargs)

        if has_meta:
            if raw_name == "nonzero" or func is torch.nonzero:
                inp = args[0] if args else kwargs.get("input")
                as_tuple = bool(kwargs.get("as_tuple", False))
                ndim = max(1, inp.ndim) if isinstance(inp, torch.Tensor) else 1
                if as_tuple:
                    return tuple(torch.zeros((1,), dtype=torch.long, device="cpu") for _ in range(ndim))
                return torch.zeros((1, ndim), dtype=torch.long, device="cpu")

            if func is torch.where and len(args) == 1 and "input" not in kwargs and "x" not in kwargs:
                inp = args[0]
                ndim = max(1, inp.ndim) if isinstance(inp, torch.Tensor) else 1
                return tuple(torch.zeros((1,), dtype=torch.long, device="cpu") for _ in range(ndim))

            if raw_name == "item":
                return 0
            if raw_name == "tolist":
                inp = args[0] if args else None
                if isinstance(inp, torch.Tensor) and inp.ndim == 0:
                    return 0
                return [0]
            if raw_name == "__bool__":
                return False

            if func is torch.unique or raw_name == "unique":
                res = torch.zeros((1,), dtype=torch.long, device="meta")
                ret_inv = kwargs.get("return_inverse", False)
                ret_cnt = kwargs.get("return_counts", False)
                if ret_inv or ret_cnt:
                    parts = [res]
                    if ret_inv:
                        inp = args[0] if args else kwargs.get("input")
                        if isinstance(inp, torch.Tensor):
                            parts.append(torch.zeros_like(inp, dtype=torch.long, device="meta"))
                        else:
                            parts.append(torch.zeros((1,), dtype=torch.long, device="meta"))
                    if ret_cnt:
                        parts.append(torch.ones((1,), dtype=torch.long, device="meta"))
                    return tuple(parts)
                return res

            if func is torch.bincount or raw_name == "bincount":
                minlength = int(kwargs.get("minlength", 1) or 1)
                return torch.empty((minlength,), dtype=torch.long, device="meta")

            if raw_name == "cpu":
                inp = args[0] if args else None
                if isinstance(inp, torch.Tensor) and inp.numel() <= 1024:
                    return torch.zeros(inp.shape, dtype=inp.dtype, device="cpu")
                return inp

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
                    if raw_name == "__getitem__" and len(args) >= 2 and isinstance(args[0], torch.Tensor):
                        base_t = args[0]
                        out = torch.empty((1,) + tuple(base_t.shape[1:]), dtype=base_t.dtype, device="meta")
                    else:
                        raise
            else:
                raise

        if self._counter >= self.max_ops:
            return out

        out_tensors = _extract_tensors(out)
        is_setitem = raw_name == "__setitem__" and len(args) >= 3 and isinstance(args[0], torch.Tensor)
        if not out_tensors:
            if is_setitem:
                val_tensors = _extract_tensors(args[2])
                if not val_tensors:
                    return out
                out_tensors = [("dst", args[0])]
            else:
                return out

        in_tensors = _extract_tensors(args) + _extract_tensors(kwargs)

        # Elide pure eval-mode identity pass-through ops (e.g. dropout(training=False),
        # no-op contiguous(), no-op to(same_dtype)) that return the exact same tensor object
        # without in-place mutation. Prevents phantom hanging nodes!
        is_inplace = is_setitem or (raw_name.endswith("_") and not (raw_name.startswith("__") and raw_name.endswith("__")))
        if not is_inplace and in_tensors:
            in_oids = {id(t) for _, t in in_tensors}
            if all(id(t) in in_oids for _, t in out_tensors):
                return out

        self._in_hook = True
        try:
            self._counter += 1
            parent_id = self.module_stack[-1].event_id if self.module_stack else None
            ev_id = f"op_{self._counter}"

            in_specs: list[TensorSpec] = []
            in_ids: list[str] = []
            param_inputs: list[ParamInputSpec] = []
            all_in_shapes: list[tuple[list[int], str]] = []
            for _, t in in_tensors:
                all_in_shapes.append((list(t.shape), _dtype_str(t.dtype)))
                pname = self.param_id_to_name.get(id(t))
                if pname is not None:
                    param_inputs.append(
                        ParamInputSpec(name=pname, shape=list(t.shape), dtype=_dtype_str(t.dtype))
                    )
                    continue
                sp = self.lookup_tensor_spec(t)
                in_specs.append(sp)
                in_ids.append(sp.tensor_id)

            out_specs: list[TensorSpec] = []
            out_ids: list[str] = []
            for _, t in out_tensors:
                sp = self.register_tensor(t, producer_id=ev_id)
                if is_inplace:
                    # Update producer to the latest in-place write (e.g. core_attn_out[:,:,i] = ..., index_add_)
                    self.trace.tensor_producers[sp.tensor_id] = ev_id
                out_specs.append(sp)
                out_ids.append(sp.tensor_id)

            src_refs = self.source_mapper.capture_callsite_refs(role="op")
            self.trace.ops.append(
                TracedOpEvent(
                    event_id=ev_id,
                    op_name=op_name,
                    parent_event_id=parent_id,
                    inputs=in_specs,
                    outputs=out_specs,
                    input_tensor_ids=in_ids,
                    output_tensor_ids=out_ids,
                    param_inputs=param_inputs,
                    all_in_shapes=all_in_shapes,
                    op_attrs=self._safe_op_attrs(func, args, kwargs),
                    source_refs=src_refs,
                    order=self._counter,
                )
            )
        finally:
            self._in_hook = False

        return out


def _bind_named_inputs(
    mod: torch.nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    sig_cache: dict[type, inspect.Signature | None],
) -> list[tuple[str, torch.Tensor]]:
    """Bind positional & keyword arguments of `mod.forward` to recover authentic parameter names."""
    cls = type(mod)
    if cls not in sig_cache:
        try:
            sig_cache[cls] = inspect.signature(mod.forward)
        except Exception:
            sig_cache[cls] = None
    sig = sig_cache[cls]
    if sig is not None:
        try:
            bound = sig.bind_partial(*args, **kwargs)
            out: list[tuple[str, torch.Tensor]] = []
            for param_name, val in bound.arguments.items():
                out.extend(_extract_tensors(val, param_name))
            return out
        except Exception:
            pass
    return _extract_tensors(args) + _extract_tensors(kwargs)


def run_meta_trace(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    source_mapper: SourceMapper,
) -> RawTrace:
    """Execute `model(**inputs)` on meta device under hooks + TorchFunctionMode."""
    trace = RawTrace()
    module_stack: list[TracedModuleEvent] = []
    param_id_to_name: dict[int, str] = {}
    for pname, p in model.named_parameters(remove_duplicate=False):
        param_id_to_name.setdefault(id(p), pname)
    for bname, b in model.named_buffers(remove_duplicate=False):
        param_id_to_name.setdefault(id(b), bname)

    mode = _MetaTraceMode(trace, source_mapper, module_stack, param_id_to_name)
    call_counts: dict[str, int] = {}
    order_seq = [0]
    sig_cache: dict[type, inspect.Signature | None] = {}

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

                named_in = _bind_named_inputs(mod, args, kwargs, sig_cache)
                in_specs: list[TensorSpec] = []
                in_ids: list[str] = []
                in_arg_names: list[str | None] = []
                for arg_name, t in named_in:
                    if id(t) in param_id_to_name:
                        continue
                    sp = mode.lookup_tensor_spec(t, name=arg_name or None)
                    in_specs.append(sp)
                    in_ids.append(sp.tensor_id)
                    in_arg_names.append(arg_name or None)

                refs = source_mapper.get_module_refs(mod)
                call_refs = source_mapper.capture_callsite_refs(role="call")
                seen_ref_keys = {(r.file, r.start_line, r.end_line, r.role) for r in refs}
                for cr in call_refs:
                    k = (cr.file, cr.start_line, cr.end_line, cr.role)
                    if k not in seen_ref_keys:
                        seen_ref_keys.add(k)
                        refs.append(cr)

                ev = TracedModuleEvent(
                    event_id=ev_id,
                    module_path=mod_path,
                    module_class=type(mod).__name__,
                    parent_event_id=parent_id,
                    module=mod,
                    inputs=in_specs,
                    input_tensor_ids=in_ids,
                    input_arg_names=in_arg_names,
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
                sp = mode.register_tensor(t, name=name or None, producer_id=ev.event_id)
                ev.outputs.append(sp)
                ev.output_tensor_ids.append(sp.tensor_id)
                ev.output_arg_names.append(name or None)
        finally:
            mode._in_hook = False

    for name, mod in model.named_modules():
        if name == "":
            continue
        handles.append(mod.register_forward_pre_hook(make_pre_hook(name), with_kwargs=True))
        handles.append(mod.register_forward_hook(_post_hook, with_kwargs=True))

    try:
        with torch.no_grad(), mode:
            out = model(**inputs)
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
