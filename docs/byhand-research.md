# ByHand Research Notes & Phase 4 Micro Operator Lab Reference

> Preserved visual and code-level analysis of **ByHand Pro** (`pro.byhand.ai`) and **ByHand Library** (`library.byhand.ai`) for `hf-explorer` architecture and future **Phase 4 (Micro Operator Matrix-Geometry Lab)** implementation.

---

## 1. ByHand Pro (`pro.byhand.ai`) — Full Model Macro X-Ray

Analyzed targets:
- `https://pro.byhand.ai/d/qwen4-35b-a3b?code=pytorch&einsum=no&fit=open`
- `https://pro.byhand.ai/d/ergo`
- `https://pro.byhand.ai/d/transformer-classic`

### Key Architectural Findings
1. **Named-Axis Tensor DSL (`.byhand`, grammar `v0.5`)**:
   - Declares semantic axes (`axis b = batch`, `axis s = sequence`, `axis d = feature`, `axis k = head`, `axis r = query per head`, `axis e = expert`, `axis m = stream`).
   - Hierarchical `block` definitions + pipe syntax (`x | linear d8192 | reshape d to k2 r8 d512 | chunk d to d/2 d/2`) + recurrence loops (`... s { ... }`) + repeat stacks (`| ... n9`).
2. **Client-Side Compiler (`api-BDoShW2g.js`)**:
   - Compiles `.byhand` into an intermediate hierarchical **XML graph** (`<block>`, `<repeat>`, `<mha>`, `<gqa>`, `<gated-deltanet>`, `<swiglu>`, `<experts>`, etc.) tagged with `id="..."` and `lines="start-end"`.
   - Uses **Dagre** (network-simplex ranking, barycenter crossing minimization, cluster subgraphs) + rounded orthogonal edge routing (`L ... Q ...`) + skip-connection junction dots (`<circle class="dot">`) + dashed external arcs for **tied weights**.
3. **Bi-Directional Code Sync & UX (`View-E2_1vwop.js`)**:
   - Code endpoint returns `{ language, text, map }` where `map[codeLine] = [dslLines...]`.
   - **Node → Code**: Highlights both `__init__` parameter/module declarations and `forward` usages simultaneously in amber; floats `↵ Enter to open/close` pill next to selected expandable node.
   - **Code → Node**: Clicking any code line resolves the deepest matching node, automatically opens every collapsed ancestor along its path, scrolls smoothly, and highlights the node in blue.
   - **Scroll Anchoring & FLIP Animation**: Snapshots clicked node's `getBoundingClientRect().top` before re-layout and calls `scrollBy` after layout so the focal block never jumps; animates via `--fx`, `--fy`, `--fs`, `--fo` CSS variables.
   - Supports **Paper direction (bottom-up vs top-down)** and diff highlighting (`mark-add`, `mark-del`, `mark-focus`, `mark-fade`).
4. **Semantic Visual Vocabulary**:
   - **Shape encodes dimensionality**: Upright trapezoid = up-projection, inverted trapezoid = down-projection, hexagon with dashed midline + activation glyph = FFN/MLP, inline miniature plots = SiLU/Sigmoid/GELU, bar-chart glyph = Softmax, sine circle = PositionalEncoding, causal triangle + `qqqq kv` badge = GQA Attention, `+`/`×` circles = residuals/gates.
   - **Color encodes family**: Rose = Embedding/Positional, Purple = Attention/Sequence Mixers, Blue = FFN/MLP/MoE, Teal = Linear/Output Head, Neutral Gray = Norms/Residuals/Collapsible Containers.

---

## 2. ByHand Library (`library.byhand.ai`) — Micro Operator Matrix-Geometry Lab (Phase 4 Reference)

Analyzed targets:
- `https://library.byhand.ai/embed/models/attention/self-attention` (`self-attention.xml`)
- `https://library.byhand.ai/embed/models/attention/cross-attention` (`cross-attention.xml`)

### How `<flowml>` Works
1. **Stack**: React + `@xyflow/react` (React Flow) + KaTeX + custom FlowML XML parser and bidirectional dimension constraint solver.
2. **Spatial Matrix Multiplication Geometry**:
   - For $O = W \cdot X$, matrix $W$ (`rows × k`) sits directly **left** of $O$ (`rows × cols`) and $X$ (`k × cols`) sits directly **above** $O$ — aligning shared dimensions spatially.
   - In Self-Attention:
     - Left column: `X (d × S)` above three `<projection>` groups (`Wq × X = Q`, `Wk × X = K`, `Wv × X = V`).
     - Curved edges carry `Q` (`copy`), `K` (`transpose` → `Kt`), and `V` (`copy`) into the right `<scoring>` group.
     - Right `<scoring>` group: `Q (d_k × S)` above `S (S × S)` with `Kt (S × d_k)` to the left → `fn` (scale + softmax) → `A (S × S)` → `V (d_v × S)` left of `F (d_v × S)` beneath `A`.
   - In Cross-Attention:
     - Separate `X (d_x × S_x)` (queries) and `E (d_e × S_e)` (keys/values); drops `<constraint select="#S, #A" square="true" />` so `S` and `A` become `S_e × S_x` rectangles.
3. **Declarative Constraints & Bidirectional Direct Manipulation**:
   - `<param name="model" value="36" label="Model Size" />` drives sidebar sliders (`min=10, max=200`).
   - Operators declare **two-way equality constraints** across matrix dimensions:
     - `<op-matmul w="Kt" x="Q" f="S" />` ⇔ `Kt.cols == Q.rows`, `S.rows == Kt.rows`, `S.cols == Q.cols`.
     - `<op-copy from="A" to="B" />` ⇔ `A.rows == B.rows`, `A.cols == B.cols`.
     - `<op-transpose from="A" to="B" />` ⇔ `A.rows == B.cols`, `A.cols == B.rows`.
     - `<constraint select="#S, #A" square="true" />` ⇔ `S.rows == S.cols == A.rows == A.cols`.
   - Every matrix mounts React Flow's `NodeResizer` (`ew-resize` / `ns-resize`). Dragging **any** edge (even output `F` or score `S`) solves constraints bidirectionally and updates upstream/downstream matrices and sliders simultaneously.
4. **Tooltips & Scripted Demos**:
   - `<text class="tooltip" at="SC.S@left:0%">S = Kᵀ × Q: {seq} × {seq}. Raw attention scores. This is the O(n²) step.</text>` renders `?` badges with live-interpolated hover popovers.
   - `<demo name="resize-tour">` scripts animated cursor highlights, edge drags (`delta="0,22"`), and timed `<narrate at="ms">` captions.

### Improvements Planned for Our Phase 4 Implementation
1. **Avoid label collision on small matrices**: On `library.byhand.ai`, `16x36` overlaps `Wq` on small boxes. In Phase 4, render dimension ticks *outside* the top/left matrix edges when `width < 56px` or `height < 30px`.
2. **Real-world LLM scale handling**: Linear `1px = 1 unit` breaks for `d_model=4096, S=4096, vocab=248K`. Use **monotonic compressed scaling** (e.g., `px = 18 + 14 * log2(dim)` or `dim^0.45`) with a toggle for literal scale on toy dimensions, plus live **KV-cache bytes & $O(S^2)$ FLOPs** readouts as you drag.
3. **Seed directly from Macro X-Ray**: Clicking `"Inspect Matrix Geometry"` on any Attention (MHA/GQA/MQA/Cross), MLP/SwiGLU, MoE, or Linear node in `hf-explorer` should pre-populate the Micro Lab with that exact HF layer's config dimensions.
