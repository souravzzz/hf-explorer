"""Inspect + AST source attribution mapping modules and traced ops to real HF modeling_*.py lines.

Preserves full multi-file call chains (e.g. `modeling_deepseek_v3.py:219 -> moe.py:415`)
along with Python 3.11+ bytecode column offsets (`co_positions`) for sub-line disambiguation.
"""

from __future__ import annotations

import ast
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..schema import SourceFile, SourceRef


@dataclass
class ClassSpan:
    file_id: str
    class_start: int
    class_end: int
    init_start: int | None = None
    init_end: int | None = None
    forward_start: int | None = None
    forward_end: int | None = None


def _frame_col_span(frame: Any) -> tuple[int | None, int | None]:
    """Extract 0-based (col_start, col_end) for the executing bytecode instruction (Python 3.11+)."""
    try:
        positions = frame.f_code.co_positions()
        idx = frame.f_lasti // 2
        if idx < 0:
            return None, None
        for i, pos in enumerate(positions):
            if i == idx:
                return pos[2], pos[3]
    except Exception:
        pass
    return None, None


class SourceMapper:
    """Indexes Hugging Face Python source files and resolves call stacks & nn.Module classes."""

    def __init__(self, primary_model_cls: type) -> None:
        self._path_to_id: dict[str, str] = {}
        self._files: dict[str, SourceFile] = {}
        self._class_spans: dict[tuple[str, str], ClassSpan] = {}
        self._parsed_files: set[str] = set()

        primary_path = self._safe_getfile(primary_model_cls)
        self.primary_file_id: str | None = None
        if primary_path:
            self.primary_file_id = self.register_file(primary_path, is_primary=True)

    @staticmethod
    def _safe_getfile(obj: Any) -> str | None:
        try:
            p = inspect.getsourcefile(obj) or inspect.getfile(obj)
            if p and Path(p).exists():
                return str(Path(p).resolve())
        except Exception:
            pass
        return None

    def register_file(self, abs_path: str, is_primary: bool = False) -> str | None:
        abs_path = str(Path(abs_path).resolve())
        if abs_path in self._path_to_id:
            fid = self._path_to_id[abs_path]
            if is_primary:
                self._files[fid].is_primary = True
            return fid

        p = Path(abs_path)
        if not p.exists() or not p.is_file():
            return None
        try:
            content = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return None

        base_id = p.name
        fid = base_id
        if fid in self._files:
            fid = f"{p.parent.name}/{base_id}"
        counter = 2
        while fid in self._files:
            fid = f"{p.parent.name}_{counter}/{base_id}"
            counter += 1

        self._path_to_id[abs_path] = fid
        self._files[fid] = SourceFile(
            file_id=fid,
            path=abs_path,
            is_primary=is_primary,
            content=content,
        )
        self._index_ast(fid, content)
        return fid

    def _index_ast(self, file_id: str, content: str) -> None:
        if file_id in self._parsed_files:
            return
        self._parsed_files.add(file_id)
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                span = ClassSpan(
                    file_id=file_id,
                    class_start=node.lineno,
                    class_end=node.end_lineno or node.lineno,
                )
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        if item.name == "__init__":
                            span.init_start = item.lineno
                            span.init_end = item.end_lineno or item.lineno
                        elif item.name == "forward":
                            span.forward_start = item.lineno
                            span.forward_end = item.end_lineno or item.lineno
                self._class_spans[(file_id, node.name)] = span

    def _is_relevant_hf_path(self, filename: str) -> bool:
        if not filename or filename.startswith("<"):
            return False
        norm = filename.replace("\\", "/")
        if "/hf_explorer/" in norm:
            return False
        if "/torch/" in norm and "/transformers/" not in norm:
            return False
        if "/transformers/" in norm or "/transformers_modules/" in norm:
            skip_names = (
                "modeling_utils.py",
                "utils/generic.py",
                "utils/deprecation.py",
                "utils/doc.py",
                "generation/utils.py",
            )
            if any(norm.endswith(s) for s in skip_names):
                return False
            return True
        if "modeling_" in Path(norm).name:
            return True
        return False

    def get_module_refs(self, module: Any) -> list[SourceRef]:
        cls = type(module)
        refs: list[SourceRef] = []
        path = self._safe_getfile(cls)
        if not path or not self._is_relevant_hf_path(path):
            return refs
        fid = self.register_file(path)
        if not fid:
            return refs
        span = self._class_spans.get((fid, cls.__name__))
        if span:
            refs.append(
                SourceRef(
                    file=fid,
                    start_line=span.class_start,
                    end_line=span.class_end,
                    role="definition",
                    symbol=cls.__name__,
                )
            )
            if span.init_start is not None:
                refs.append(
                    SourceRef(
                        file=fid,
                        start_line=span.init_start,
                        end_line=span.init_end or span.init_start,
                        role="init",
                        symbol=f"{cls.__name__}.__init__",
                    )
                )
            if span.forward_start is not None:
                refs.append(
                    SourceRef(
                        file=fid,
                        start_line=span.forward_start,
                        end_line=span.forward_end or span.forward_start,
                        role="call",
                        symbol=f"{cls.__name__}.forward",
                    )
                )
        else:
            try:
                lines, start = inspect.getsourcelines(cls)
                refs.append(
                    SourceRef(
                        file=fid,
                        start_line=start,
                        end_line=start + len(lines) - 1,
                        role="definition",
                        symbol=cls.__name__,
                    )
                )
            except Exception:
                pass
        return refs

    def capture_callsite_refs(self, role: str = "op", max_depth: int = 32) -> list[SourceRef]:
        """Walk the live Python stack and return ordered HF frames: [innermost impl/op, ..., primary caller]."""
        frame = sys._getframe(2)
        depth = 0
        refs: list[SourceRef] = []
        seen: set[tuple[str, int]] = set()
        found_primary = False

        while frame is not None and depth < max_depth:
            fname = frame.f_code.co_filename
            if self._is_relevant_hf_path(fname):
                abs_p = str(Path(fname).resolve())
                fid = self.register_file(abs_p)
                if fid:
                    ln = frame.f_lineno
                    key = (fid, ln)
                    if key not in seen:
                        seen.add(key)
                        col_s, col_e = _frame_col_span(frame)
                        is_first = len(refs) == 0
                        is_prim = fid == self.primary_file_id
                        if is_first:
                            ref_role = role if is_prim else "impl"
                        else:
                            ref_role = "call"
                        refs.append(
                            SourceRef(
                                file=fid,
                                start_line=ln,
                                end_line=ln,
                                col_start=col_s,
                                col_end=col_e,
                                role=ref_role,  # type: ignore[arg-type]
                                symbol=frame.f_code.co_name,
                            )
                        )
                        if is_prim:
                            found_primary = True
                            break
                        if len(refs) >= 4 and found_primary:
                            break
            frame = frame.f_back
            depth += 1

        # Cap secondary frames while always preserving innermost + primary caller
        if len(refs) > 4:
            refs = refs[:2] + refs[-2:]
        return refs

    def capture_callsite_ref(self, role: str = "op", max_depth: int = 32) -> SourceRef | None:
        refs = self.capture_callsite_refs(role=role, max_depth=max_depth)
        return refs[0] if refs else None

    @property
    def sources(self) -> dict[str, SourceFile]:
        return self._files
