"""Zero-RAM meta-device tracer using nn.Module hooks + TorchFunctionMode.

Captures exact hierarchical module executions, named forward arguments, primitive tensor
ops (with full tensor+parameter arg shapes for exact FLOPs/GEMM analysis), dataflow edges,
tensor shapes/dtypes, and multi-file Hugging Face call stacks — with synthetic proxies for
data-dependent MoE routing ops (`.nonzero()`, `torch.where()`, `.item()`).
"""

from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch.overrides import TorchFunctionMode

from ..progress import TraceCancelledError
from ..schema import SourceRef, TensorSpec
from .source_mapper import SourceMapper


@dataclass(frozen=True)
class ParamOrigin:
    names: tuple[str, ...]
    kind: Literal["param", "buffer"] = "param"
    persistent: bool = False
    transforms: tuple[str, ...] = ()


@dataclass
class ParamInputSpec:
    name: str
    shape: list[int]
    dtype: str
    arg_name: str | None = None
    transforms: tuple[str, ...] = ()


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
    input_arg_names: list[str | None] = field(default_factory=list)
    param_inputs: list[ParamInputSpec] = field(default_factory=list)
    buffer_inputs: list[ParamInputSpec] = field(default_factory=list)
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
    param_origin_tensor_ids: dict[str, tuple[str, ...]] = field(default_factory=dict)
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


_PURE_PARAM_TRANSFORM_OPS = {
    "transpose",
    "t",
    "permute",
    "movedim",
    "swapaxes",
    "swapdims",
    "view",
    "reshape",
    "contiguous",
    "to",
    "type",
    "type_as",
    "float",
    "double",
    "half",
    "bfloat16",
    "long",
    "int",
    "short",
    "char",
    "byte",
    "bool",
    "clone",
    "detach",
    "squeeze",
    "unsqueeze",
    "expand",
    "expand_as",
    "broadcast_to",
    "slice",
    "narrow",
    "select",
    "getitem",
    "__getitem__",
    "chunk",
    "split",
    "tensor_split",
    "unbind",
    "flatten",
    "unflatten",
}

_OP_POS_ARG_NAMES: dict[str, tuple[str, ...]] = {
    "grouped_mm": ("input", "weight", "offs"),
    "_grouped_mm": ("input", "weight", "offs"),
    "linear": ("input", "weight", "bias"),
    "scaled_dot_product_attention": ("query", "key", "value", "attn_mask"),
    "conv1d": ("input", "weight", "bias"),
    "conv2d": ("input", "weight", "bias"),
    "layer_norm": ("input", "normalized_shape", "weight", "bias"),
    "rms_norm": ("input", "normalized_shape", "weight"),
    "embedding": ("input", "weight"),
    "matmul": ("lhs", "rhs"),
    "__matmul__": ("lhs", "rhs"),
    "bmm": ("lhs", "rhs"),
    "mm": ("lhs", "rhs"),
    "addmm": ("bias", "input", "weight"),
    "add": ("lhs", "rhs"),
    "__add__": ("lhs", "rhs"),
    "__radd__": ("rhs", "lhs"),
    "iadd": ("lhs", "rhs"),
    "mul": ("lhs", "rhs"),
    "__mul__": ("lhs", "rhs"),
    "__rmul__": ("rhs", "lhs"),
    "sub": ("lhs", "rhs"),
    "__sub__": ("lhs", "rhs"),
    "__rsub__": ("rhs", "lhs"),
    "div": ("lhs", "rhs"),
    "truediv": ("lhs", "rhs"),
    "__truediv__": ("lhs", "rhs"),
    "__rtruediv__": ("rhs", "lhs"),
    "pow": ("base", "exponent"),
    "__pow__": ("base", "exponent"),
    "cat": ("tensors",),
    "stack": ("tensors",),
    "index_add": ("dst", "dim", "index", "src"),
    "index_add_": ("dst", "dim", "index", "src"),
    "scatter_add": ("dst", "dim", "index", "src"),
    "scatter_add_": ("dst", "dim", "index", "src"),
    "where": ("condition", "x", "y"),
    "linalg_solve_triangular": ("a", "b"),
    "solve_triangular": ("a", "b"),
    "setitem": ("dst", "index", "value"),
    "__setitem__": ("dst", "index", "value"),
}


class _MetaTraceMode(TorchFunctionMode):
    def __init__(
        self,
        trace: RawTrace,
        source_mapper: SourceMapper,
        module_stack: list[TracedModuleEvent],
        tensor_origin: dict[int, ParamOrigin],
        initial_keepalive: list[torch.Tensor] | None = None,
        max_ops: int = 120000,
        capture_sources: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self.trace = trace
        self.source_mapper = source_mapper
        self.module_stack = module_stack
        self.tensor_origin = tensor_origin
        self.max_ops = max_ops
        self.capture_sources = capture_sources
        self.cancel_event = cancel_event
        self._counter = 0
        self._tensor_id_map: dict[int, str] = {}
        self._keepalive: list[torch.Tensor] = list(initial_keepalive) if initial_keepalive else []
        self._tensor_seq = 0
        self._in_hook = False
        self._op_sig_cache: dict[Any, tuple[str, ...] | None] = {}

    def _resolve_pos_arg_name(self, func: Any, raw_name: str, op_name: str, pos_idx: int) -> str:
        raw_low = raw_name.lower()
        op_low = op_name.lower()
        if op_low == "einsum":
            return "equation" if pos_idx == 0 else f"operand_{pos_idx - 1}"
        override = _OP_POS_ARG_NAMES.get(raw_low) or _OP_POS_ARG_NAMES.get(op_low)
        if override and pos_idx < len(override):
            return override[pos_idx]
        if func not in self._op_sig_cache:
            names: tuple[str, ...] | None = None
            try:
                sig = inspect.signature(func)
                names = tuple(sig.parameters.keys())
            except Exception:
                pass
            if not names:
                for cand in (raw_low, op_low):
                    if not cand:
                        continue
                    try:
                        schemas = torch._C._jit_get_schemas_for_operator(f"aten::{cand}")
                        if schemas:
                            names = tuple(a.name for a in schemas[0].arguments)
                            break
                    except Exception:
                        pass
            self._op_sig_cache[func] = names
        cached = self._op_sig_cache[func]
        if cached and pos_idx < len(cached):
            return cached[pos_idx]
        return f"arg_{pos_idx}"

    def register_tensor(
        self,
        t: torch.Tensor,
        name: str | None = None,
        producer_id: str | None = None,
        allow_name_update: bool = True,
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
            orig = self.tensor_origin.get(oid)
            if orig is not None and orig.kind == "param":
                self.trace.param_origin_tensor_ids[tid] = orig.names
            return spec
        tid = self._tensor_id_map[oid]
        spec = self.trace.tensor_specs[tid]
        if allow_name_update and name and not spec.name:
            spec.name = name
        if producer_id and tid not in self.trace.tensor_producers:
            self.trace.tensor_producers[tid] = producer_id
        orig = self.tensor_origin.get(oid)
        if orig is not None and orig.kind == "param":
            self.trace.param_origin_tensor_ids[tid] = orig.names
        return spec

    def lookup_tensor_spec(self, t: torch.Tensor, name: str | None = None) -> TensorSpec:
        # Never overwrite the shared TensorSpec.name from consumer-side argument names
        return self.register_tensor(t, name=name, allow_name_update=False)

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
        if (
            self.cancel_event is not None
            and (self._counter & 0xFF) == 0
            and self.cancel_event.is_set()
        ):
            raise TraceCancelledError("Meta trace cancelled by client")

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

        in_entries: list[tuple[str | None, torch.Tensor]] = []
        for idx, arg in enumerate(args):
            extracted = _extract_tensors(arg)
            if not extracted:
                continue
            base_name = self._resolve_pos_arg_name(func, raw_name, op_name, idx)
            for sub_key, t in extracted:
                if sub_key:
                    full_arg = f"{base_name}[{sub_key}]" if not sub_key.startswith("[") else f"{base_name}{sub_key}"
                else:
                    full_arg = base_name
                in_entries.append((full_arg, t))
        for k, v in kwargs.items():
            for sub_key, t in _extract_tensors(v, k):
                in_entries.append((sub_key or k, t))

        # Elide pure eval-mode identity pass-through ops (e.g. dropout(training=False),
        # no-op contiguous(), no-op to(same_dtype)) that return the exact same tensor object
        # without in-place mutation. Prevents phantom hanging nodes!
        is_inplace = is_setitem or (raw_name.endswith("_") and not (raw_name.startswith("__") and raw_name.endswith("__")))
        if not is_inplace and in_entries:
            in_oids = {id(t) for _, t in in_entries}
            if all(id(t) in in_oids for _, t in out_tensors):
                return out

        self._in_hook = True
        try:
            self._counter += 1
            parent_id = self.module_stack[-1].event_id if self.module_stack else None
            ev_id = f"op_{self._counter}"

            # Propagate parameter/buffer provenance across pure view/cast/slice ops
            in_origins = [self.tensor_origin.get(id(t)) for _, t in in_entries]
            op_low = op_name.lower()
            raw_low = raw_name.lower()
            if (
                in_entries
                and all(orig is not None for orig in in_origins)
                and (op_low in _PURE_PARAM_TRANSFORM_OPS or raw_low in _PURE_PARAM_TRANSFORM_OPS)
            ):
                merged_names: list[str] = []
                merged_transforms: list[str] = []
                has_param = False
                has_persistent = False
                for orig in in_origins:
                    assert orig is not None
                    if orig.kind == "param":
                        has_param = True
                    if orig.persistent:
                        has_persistent = True
                    for nm in orig.names:
                        if nm not in merged_names:
                            merged_names.append(nm)
                    merged_transforms.extend(orig.transforms)
                merged_transforms.append(op_name)
                propagated = ParamOrigin(
                    names=tuple(merged_names),
                    kind="param" if has_param else "buffer",
                    persistent=has_persistent,
                    transforms=tuple(merged_transforms),
                )
                for _, ot in out_tensors:
                    self.tensor_origin[id(ot)] = propagated
                    self._keepalive.append(ot)

            in_specs: list[TensorSpec] = []
            in_ids: list[str] = []
            in_arg_names: list[str | None] = []
            param_inputs: list[ParamInputSpec] = []
            buffer_inputs: list[ParamInputSpec] = []
            all_in_shapes: list[tuple[list[int], str]] = []
            for arg_name, t in in_entries:
                t_shape = list(t.shape)
                t_dtype = _dtype_str(t.dtype)
                all_in_shapes.append((t_shape, t_dtype))
                orig = self.tensor_origin.get(id(t))
                if orig is not None:
                    target_list = param_inputs if orig.kind == "param" else buffer_inputs
                    for pname in orig.names:
                        target_list.append(
                            ParamInputSpec(
                                name=pname,
                                shape=t_shape,
                                dtype=t_dtype,
                                arg_name=arg_name,
                                transforms=orig.transforms,
                            )
                        )
                    continue
                sp = self.lookup_tensor_spec(t)
                in_specs.append(sp)
                in_ids.append(sp.tensor_id)
                in_arg_names.append(arg_name)

            out_specs: list[TensorSpec] = []
            out_ids: list[str] = []
            for _, t in out_tensors:
                sp = self.register_tensor(t, producer_id=ev_id)
                if is_inplace:
                    # Update producer to the latest in-place write (e.g. core_attn_out[:,:,i] = ..., index_add_)
                    self.trace.tensor_producers[sp.tensor_id] = ev_id
                out_specs.append(sp)
                out_ids.append(sp.tensor_id)

            src_refs = self.source_mapper.capture_callsite_refs(role="op") if self.capture_sources else []
            self.trace.ops.append(
                TracedOpEvent(
                    event_id=ev_id,
                    op_name=op_name,
                    parent_event_id=parent_id,
                    inputs=in_specs,
                    outputs=out_specs,
                    input_tensor_ids=in_ids,
                    output_tensor_ids=out_ids,
                    input_arg_names=in_arg_names,
                    param_inputs=param_inputs,
                    buffer_inputs=buffer_inputs,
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
    capture_sources: bool = True,
    cancel_event: threading.Event | None = None,
) -> RawTrace:
    """Execute `model(**inputs)` on meta device under hooks + TorchFunctionMode."""
    trace = RawTrace()
    module_stack: list[TracedModuleEvent] = []
    tensor_origin: dict[int, ParamOrigin] = {}
    initial_keepalive: list[torch.Tensor] = []
    for pname, p in model.named_parameters(remove_duplicate=False):
        if id(p) not in tensor_origin:
            tensor_origin[id(p)] = ParamOrigin(names=(pname,), kind="param", persistent=True)
            initial_keepalive.append(p)
    for mod_name, mod in model.named_modules():
        non_p = getattr(mod, "_non_persistent_buffers_set", set())
        for bname, b in mod.named_buffers(recurse=False):
            if b is None or id(b) in tensor_origin:
                continue
            full_bname = f"{mod_name}.{bname}" if mod_name else bname
            tensor_origin[id(b)] = ParamOrigin(
                names=(full_bname,),
                kind="buffer",
                persistent=bname not in non_p,
            )
            initial_keepalive.append(b)

    mode = _MetaTraceMode(
        trace,
        source_mapper,
        module_stack,
        tensor_origin,
        initial_keepalive=initial_keepalive,
        capture_sources=capture_sources,
        cancel_event=cancel_event,
    )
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
                    if id(t) in mode.tensor_origin:
                        continue
                    sp = mode.lookup_tensor_spec(t)
                    in_specs.append(sp)
                    in_ids.append(sp.tensor_id)
                    in_arg_names.append(arg_name or None)

                if capture_sources:
                    refs = source_mapper.get_module_refs(mod)
                    call_refs = source_mapper.capture_callsite_refs(role="call")
                    seen_ref_keys = {(r.file, r.start_line, r.end_line, r.role) for r in refs}
                    for cr in call_refs:
                        k = (cr.file, cr.start_line, cr.end_line, cr.role)
                        if k not in seen_ref_keys:
                            seen_ref_keys.add(k)
                            refs.append(cr)
                else:
                    refs = []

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
