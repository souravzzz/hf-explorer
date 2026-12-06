# Session Handoff: Multi-Tab UI/UX Redesign, Roofline/Pareto Zoom & PerfCache

> **Purpose:** Complete, self-contained handoff document for starting a fresh session to implement the approved **P0 + P1 + P2 UI/UX Redesign** of `hf-explorer`'s 3-tab analytical performance modeling workbench.
>
> **How to resume in a new session:** Point the agent at this file (`@docs/ui-ux-redesign-handoff.md`) and ask it to implement Phases 1–4 of the frontend redesign below, verify via `npm --prefix frontend run build` + `detect.mjs` + `pytest`, and commit.

---

## 1. Current Repository & Implementation Status

All backend Tracer Bullet MVP milestones (Steps 1–5) + `PerfCache` are implemented, linted (`ruff`, `ty`), tested, and committed on `main`:

- **`084a5bc`** — Step 1: Layer-1 `ExecutionIR` (`src/hf_explorer/perf/ir.py`), deterministic `ModelIR → ExecutionProgram` lifter (`lifter.py`, 100% owned weight-byte conservation), vendor-neutral hardware profiles (`hw_profiles/{b200,mi355x}.yaml`, `hardware.py`), pluggable `OpCostModel` / `StepScheduler` Protocols + `SimpleSolRoofline` (`cost_model.py`), per-rank HBM/KV/activation capacity & structured `Refusal`s (`capacity.py`), and `hf-explorer hardware` / `hf-explorer perf` CLI.
- **`20527a1`** — Step 2: `vLLM` declarative engine policy (`engines/vllm.yaml`, `engine_policy.py` with 3-tier sharding precedence including `deepseek_v3` vs `deepseek_v4` `attn_indexer` overrides) + post-comm fusion pass (`fusion.py`: FlashAttention $O(S^2)$ score elimination, MLA decode absorption, QKV/Gate+Up horizontal merges, `silu_and_mul`, `fused_add_rmsnorm` / `allreduce_fused_rmsnorm` incl. cross-layer seams) + `FusionDelta`.
- **`e525709`** — Step 3: Swap-in `ParallelismCompiler` Protocol + MVP `StrategyRuleCompiler` (`parallel.py`: `TP`, `DP_Attn+EP`, `TP×EP`, `PP`, `SP`, `DP`, `--shard-override`) + vendor-neutral α-β collective envelope & group-limited hypergeometric MoE `RouteFanout` (`comm.py`) + `comm → fusion` ordering (`CellPlan`).
- **`ae38ea6`** — Step 4: Cell-vs-Point sweep engine (`sweep.py`), 2D Pareto skyline + SLA filtering + CSV export (`pareto.py`), YAML experiment spec runner (`experiment.py`, `examples/dsv3_b200_vs_mi355x.yaml`), and `hf-explorer sweep` / `hf-explorer run`.
- **`a00e77c` / `7dcc89f`** — Step 5: FastAPI `/api/perf/{hardware,evaluate,sweep}` endpoints (`server.py`) + initial 3-tab React workbench (`PerfContextStrip.tsx`, `PerfProfilerView.tsx`, `ParetoSweepView.tsx`, `App.tsx`, `DiagramCanvas.tsx` latency/bound overlays) + rebuilt `src/hf_explorer/static/`.
- **Latest commit (this handoff)** — Separate content-addressed `PerfCache` (`src/hf_explorer/perf/cache.py`), `GET/DELETE /api/perf/cache`, `?bypass_cache=true` on `/api/perf/sweep`, Law 11 added to `docs/architecture-principles.md`, and API cache tests in `tests/test_perf_step5_api.py`.

### Existing Reference Docs in Repo
- [docs/architecture-principles.md](architecture-principles.md) — Laws 1–11 (two-IR separation, `perf/` zero-`torch` boundary, Capability vs Placement vs Degrees, `comm → fusion`, columnar outputs, Cell-vs-Point, fail-closed refusals, vendor-neutral HW, conservation/perturbation tests, separate `IRCache` vs `PerfCache`).
- [docs/execution-ir-and-perf-design.md](execution-ir-and-perf-design.md) — Full `ExecutionIR`, `ParallelismCompiler`, `vllm.yaml`, `B200`/`MI355X`, `OpCostModel`, and YAML experiment spec design.
- [docs/ui-ux-workbench-design.md](ui-ux-workbench-design.md) — Original cross-tab UX blueprint (now refined by this handoff).
- `.impeccable/critique/2026-12-06T18-40-56Z__frontend-src-app-tsx.md` — Persisted baseline Impeccable critique snapshot (`18/40` — re-run critique after redesign to measure score improvement!).

---

## 2. Locked-In Product & Architecture Decisions

All decisions below were explicitly aligned with the user:

1. **Macro → Meso → Micro Tab Order & Smart Default:**
   - Reorder tabs left-to-right to match real engineering drill-down:
     **`1. Sweep & Pareto`** → **`2. Perf & Roofline`** → **`3. Architecture X-Ray`**
   - **Smart landing tab on model load** (unless `?tab=` is explicitly set in URL):
     - Open **`1. Sweep & Pareto`** for autoregressive LLM / VLM models (`task_archetype === 'causal_lm' || task_archetype === 'vlm'`).
     - Fall back automatically to **`3. Architecture X-Ray`** when decode/serving perf sweep isn't applicable (e.g., Vision `siglip-so400m`, Encoder `modernbert-base`, Encoder-Decoder `t5-base`, or if perf eval/sweep is unavailable).
2. **Initial Import/Trace Flow & Separate Caching Architecture (Already Implemented in Backend `PerfCache`):**
   - **Do NOT couple perf eval/sweep into model import/trace.** Tracing (`ModelIR`, Layer 0) stays fast, HW/engine-invariant, and cached in `~/.cache/hf-explorer/ir-cache/`. Once traced, the UI lands on Tab 1 and fires `/api/perf/sweep` asynchronously (~145ms cold for DeepSeek-V3 671B, <5ms on `PerfCache` hit) with an inline loading state—never blocking model import.
   - **Separate `PerfCache` (`~/.cache/hf-explorer/perf-cache/`):**
     - Caches lifted `ExecutionProgram`s in memory (LRU) and compact `SweepResult` JSONs (~20–60 KB) on disk. Does **not** cache giant per-op tables for every sweep point (single-point `EvalResult` computes in ~5–15ms on demand from the cached `ExecutionProgram`).
     - **Determinism & auto-invalidation:** Cache keys SHA-256 hash `(ir_identity, perf_schema_rev, hw_specs_json, engine_policy_json, normalized_sweep_spec_json)`. Any edit to `b200.yaml`, `mi355x.yaml`, or `vllm.yaml` automatically invalidates stale entries.
     - **Independent purge & re-eval:** `GET /api/perf/cache`, `DELETE /api/perf/cache` (never touches `IRCache` or `safetensors-meta`), and `POST /api/perf/sweep?bypass_cache=true` for forced re-eval.
   - **Saving HW/SW/Strategy what-if analyses:**
     - Ephemeral browser work: serialized in URL query params (`?model=...&tab=...&hw=...&eng=...&tp=...&adp=...&ep=...&pp=...&b=...&kv=...&kvdtype=...`) + `localStorage` pinned configs per model.
     - Durable reproducible artifacts: **YAML Experiment Specs** (`hf-explorer run exp.yaml`) exported directly via `Copy Experiment YAML`.
3. **UI/UX Redesign Scope:**
   - **Full P0 + P1 + P2 redesign** (unified 44px Global Chrome, demoted 36px Tab-Local Bars, persisted Sweep & Pin state across tabs, independently zoomable Roofline & Pareto charts with cluster picker & non-FLOP strip, on-demand contextual `Op SoL | HF Source` Inspector drawer, drill-down breadcrumbs & visual continuity).
4. **Typography Decision:**
   - **Keep current typography tokens** in `frontend/src/index.css` for this pass (defer swapping `Inter` / `Space Grotesk` so 100% of effort goes to IA, layout, zoomable charts, and cross-tab flows).

---

## 3. Baseline UX Critique Findings (Score: 18 / 40)

Conducted via isolated dual-agent review (Design Director Assessment A + Deterministic `detect.mjs` Assessment B).

### Nielsen Heuristics Baseline
| # | Heuristic | Score | Core Failure |
|---|---|---|---|
| 1 | Visibility of System Status | 2/4 | Conflicting dual telemetry pills (`WhatIfBar` eager vs `PerfContextStrip` SoL); zero drill-down breadcrumbs; 0-FLOP comm ops vanish silently from Roofline. |
| 2 | Match System / Real World | 2/4 | Inverted tab order (`X-Ray → Perf → Sweep`); Launchpad still branded X-Ray-only. |
| 3 | User Control & Freedom | 1/4 | Unmounting `ParetoSweepView` wipes pins, SLA, filters & results; no Roofline/Pareto zoom/pan; no back trail; no custom parallelism editor. |
| 4 | Consistency & Standards | 1/4 | 7 inert/conflicting controls leaked onto Sweep; duplicate `vLLM/Eager` toggles; conflicting `S/KV` presets; `]`/`[`/`I`/`C` shortcuts broken on Tab 2. |
| 5 | Error Prevention | 2/4 | Pareto `active = hoveredPt ?? focusedPt` swaps displayed metrics on hover while `Pin`/`Inspect` buttons act on old `focusedPt`; low-AI Roofline dots clamp silently to border. |
| 6 | Recognition vs Recall | 1/4 | Users must guess which ~5 of ~15 visible controls affect the current tab; Roofline lacks color legend & op labels; `RightInspector` shows unsharded eager IR beside sharded SoL ops. |
| 7 | Flexibility & Efficiency | 2/4 | No brush-zoom for dense Roofline clusters; broken Tab 2 inspector shortcuts; fixed sweep batch ladder. |
| 8 | Aesthetic & Minimalist | 2/4 | 84px double header; repeated model/HW identity block in `PerfProfilerView`; viewport `xl:grid-cols-2` crushes split pane when Inspector is open. |
| 9 | Error Recovery | 3/4 | Strong OOM refusal banners + 1-click quick-fix pills + `"Why Pruned?"` ledger; missing empty-SLA guidance & retry button. |
| 10 | Help & Documentation | 2/4 | Truncated 1-line Roofline formula footer; no HW-independent vs SoL distinction; disappearing `Shift+Click` hint. |

### Deterministic `detect.mjs` Scan Baseline
- 6 findings, all in `frontend/src/index.css`: 4 true positives (`overused-font` `Inter`/`Space Grotesk` — intentionally deferred per user decision) and 2 false positives (`layout-transition` matching SVG `stroke-width` at L267; `codex-grid-background` on `.xray-canvas-bg` schematic canvas at L215). Zero other static anti-patterns.

### Top 5 Priority Issues to Resolve
1. **[P0-1] Inverted Macro→Micro IA & Destructive Tab-Switch State Loss** (`App.tsx:128,136,984`, `PerfContextStrip.tsx:94–98`, `ParetoSweepView.tsx:67–83`).
2. **[P0-2] Double-Header Chrome Bloat (84px) & Leaked/Conflicting Controls** (`WhatIfBar.tsx:240–460`, `PerfContextStrip.tsx:105–274`).
3. **[P1-3] Non-Zoomable, Occluded Roofline & Pareto SVG Charts + Hover/Focus Click Trap + Tick Truncation** (`PerfProfilerView.tsx:154–184,421–533`, `ParetoSweepView.tsx:174–320,520–689`).
4. **[P1-4] `RightInspector` Unsharded Data Contradiction & Viewport-Crush Layout (`xl:grid-cols-2`) on Perf Tab** (`App.tsx:158–161,1071–1091`, `PerfProfilerView.tsx:419`, `RightInspector.tsx`, `DiagramCanvas.tsx:508–513`).
5. **[P2-5] Missing Drill-Down Breadcrumbs, Pinned-Point Switcher & Visual Continuity on X-Ray Jump** (`App.tsx:842–877`, `PerfProfilerView.tsx:710–739`).

---

## 4. Target User Journeys (Design North Star)

| Persona | Primary Flow & "Pause & Ponder" Moment | Must-Have UX Affordances |
|---|---|---|
| **Performance Modeling Engineer** | Opens model → lands on **Pareto** → compares `B200` vs `MI355X` around SLA cutoff → **pauses at 2 knees** (*"Why does MI355X win at high batch while B200 wins at low TPOT?"*) → pins both → profiles #1 → flips to #2 → exports YAML/CSV. | Tab 1 = `Sweep & Pareto`; keep-alive state + pins; box-zoom + inline knee tags; `"Pinned (N) ▾"` 1-click A/B switcher right in Tab 2 local bar; decoupled hover tooltip vs focused action bar. |
| **LLM Serving Runtime SW Dev** | Opens **Perf & Roofline** → checks HBM bar, Step Waterfall, and Fusion Delta → **pauses** (*"Which exact ops fused to save 18% HBM? How much does FP8 KV raise Max Decode B?"*) → inspects fused kernel lineage. | Single `vLLM/Eager` toggle in Global Header; keep A/B Fusion Delta card visible in *both* modes; contextual `Op SoL` drawer showing fused IR constituents + saved bytes/launches; `Prefix` input in Prefill mode. |
| **Kernel Optimization Engineer** | Scans **Roofline** → **pauses on dense cluster of 14 memory-bound decode ops** (*"Which dot is `kv_b_proj` vs `down_proj`? What's its per-rank `M×K×N` under TP8?"*) → clicks op → reads `modeling_*.py` & X-Ray. | Wheel zoom + marquee box-zoom + pan + fit/reset on Roofline; largest-radius-first z-order; **overlapping-dot cluster picker popover**; top-4 auto-labels; ridge guides; full copyable SoL formula in `Op SoL` drawer; auto-`Latency` overlay on X-Ray jump with `← Back to Profiler`. |
| **Hardware Architect** | Scans **Pareto** + `"Why Pruned?"` → **pauses at 16-GPU scaling plateau** (*"Did `AllToAll` take over? What about `TP2·EP8`?"*) → tests custom parallelism & inspects comm share. | **Strategy Popover** with Presets + custom `TP / EP / ADP / PP / SP` steppers; **Non-FLOP Collective / Launch Strip** directly under Roofline x-axis; `"Why Pruned?"` grouped by refusal code with counts. |

---

## 5. Target App Shell & Control Hierarchy

```text
+---------------------------------------------------------------------------------------------------+
| [X] hf-explorer │ [DeepSeek-V3 671B·37B ⌘K ▾] │ [1 Sweep & Pareto][2 Perf & Roofline][3 X-Ray]    |  44px Global Chrome
|                                               │ [Prefill|Decode] [vLLM|Eager] [KV:Auto▾]          |  (100% live on ALL 3 tabs)
+---------------------------------------------------------------------------------------------------+
| TAB 1 — SWEEP & PARETO (Full-bleed; ZERO single-point B/HW/Strategy/Overlay/Inspector decoys)     |
+-----------------------+---------------------------------------------------------------------------+
| Left Sweep Rail       | Pareto Header (cells · pts · elapsed)         [Re-eval] [Copy YAML][CSV]  |
|  Hardware Compare     | +-----------------------------------------------------------------------+ |
|  GPU Counts [1..32]   | | [+][-][BoxZoom][Fit][Reset]      ● B200  ● MI355X    [Chart | Table]  | |
|  Strategies           | | Interactive Zoomable 2D Pareto SVG (inline knee labels + SLA region)  | |
|  Context (synced!)    | +-----------------------------------------------------------------------+ |
|  SLA Cutoff (ms)      | Focused Point Bar (DECOUPLED from hover): [Pin] [Profile in Tab 2 →]      |
|  Show dominated       | Pinned Compare Tray (persisted across tab switches, up to 4 configs)      |
|                       | Collapsible "Why Pruned?" grouped by refusal code                         |
+-----------------------+---------------------------------------------------------------------------+

+---------------------------------------------------------------------------------------------------+
| TAB 2 — PERF & ROOFLINE (36px Operating-Point Bar; RightInspector CLOSED by default, opens on op) |
+---------------------------------------------------------------------------------------------------+
| ← Pareto (2 pinned ▾) │ [HW: B200 ▾] [Strategy: ADP8·EP8 ▾*] [B: 64 ▾] [KV: 4096 ▾] [Copy CLI]    |  36px Tab-Local Bar
| *Strategy popover: Quick Presets + Custom TP/EP/ADP/PP/SP         KPI: TPOT 18.4ms · HBM 71% MEM  |
+-------------------------------------------------------------------+-------------------------------+
| [4 Executive KPI Cards (@container)]                              | On-Demand Drawer (on click)   |
| [Per-Rank HBM Budget Bar (Weights | KV | SSM | Act | 90% line)]   | [Op SoL] [HF Source]     [×]  |
| +-------------------------------+-------------------------------+ | • Full copyable SoL formula   |
| | Zoomable SoL Roofline         | Step Bound Waterfall          | | • Per-rank M×K×N & sharding   |
| | [+][-][Box][Reset] [Legend]   | [COMPUTE 52%|MEM 31%|COMM 17%]| | • Fusion lineage (IR ops)     |
| | • Largest-first z-order       | +---------------------------+ | | • [Reveal in X-Ray (G)]       |
| | • Cluster click popover       | | vLLM vs Eager A/B Delta   | | |                               |
| | [Non-FLOP Comm/Launch Strip]  | | (always visible)          | | |                               |
| +-------------------------------+-------------------------------+ |                               |
| [Full-Width Sortable Operator Bottlenecks Table]                  |                               |
+-------------------------------------------------------------------+-------------------------------+

+---------------------------------------------------------------------------------------------------+
| TAB 3 — ARCHITECTURE X-RAY (36px Diagram Toolbar; RightInspector OPEN by default)                 |
+---------------------------------------------------------------------------------------------------+
| ← Profiler (MoE GEMM) │ [B: 64 ▾][KV: 4096 ▾] │ Overlay:[Latency ▾] [Clean|Raw] [Inspector ◨]     |  36px Tab-Local Bar
| Active HW Chip: B200 · ADP8·EP8 · TPOT 18.4ms [Edit in Profiler]                                  |
+--------------------------------------------------+------------------------------------------------+
| Interactive ELK X-Ray Schematic Canvas           | RightInspector (OPEN by default)               |
| (Auto-switches to Latency/Bound when drilled     | [Details (IR + SoL)] [HF Source]   [[ ] hide]  |
|  from Tab 2; highlights all fused origin nodes)  |                                                |
+--------------------------------------------------+------------------------------------------------+
```

---

## 6. Concrete Frontend Implementation Blueprint (Next Session)

### Phase A — Shared Zoom Engine & Unified Global Chrome
1. **Create `frontend/src/lib/useLogPlotViewport.ts`**:
   - Manages log-log domain `{ xMin, xMax, yMin, yMax }` (base-10 exponents) + default bounds + `mode: 'zoom-box' | 'pan'`.
   - Handlers: `onWheel` (zoom around cursor SVG coord), `onPointerDown/Move/Up` (marquee box-zoom rectangle OR drag-pan when `mode === 'pan'` or Space/Shift held), `zoomIn()`, `zoomOut()`, `fitToPoints(xs, ys)`, `reset()`, and clean stride-based `computeLogTicks(minExp, maxExp)` (fixing `.slice(0, 7)` truncation).
2. **Create `frontend/src/components/GlobalWorkbenchHeader.tsx`** (replaces the overloaded `WhatIfBar.tsx` + deletes `PerfContextStrip.tsx`):
   - Single **44px** header: Logo + Model Picker (`⌘K`) | **`1 Sweep & Pareto` · `2 Perf & Roofline` · `3 X-Ray`** | `Prefill | Decode` · `vLLM | Eager` · `KV: Auto/FP8/BF16`.
   - Export reusable `BufferedNumberControl` (from `WhatIfBar.tsx`) into `frontend/src/components/BufferedNumberControl.tsx` so Tab 2 and Tab 3 local bars share it cleanly.
3. **Create `frontend/src/components/StrategyPopover.tsx`**:
   - Replaces the flat 9-item strategy `<select>`. Shows grouped Quick Presets (`Single/TP`, `MoE EP`, `PP`) PLUS custom numeric steppers for `TP`, `EP`, `ADP`, `PP`, `SP` with live `Total GPUs` readout and `Apply`.
4. **Update `frontend/src/components/ModelCatalog.tsx`**:
   - Refresh title/subtitle copy to reflect the full 3-stage LLM Performance Modeling & Architecture X-Ray workbench.

### Phase B — Tab 1 (`ParetoSweepView.tsx`) Keep-Alive, Zoom & Interaction Fixes
- Lift `pinnedPts` (persisted per model in `localStorage`) and `focusedPt` into `App.tsx`, and keep `<ParetoSweepView />` mounted via CSS `hidden` (never unmounted on tab switch!).
- Wire `useLogPlotViewport` into the Pareto SVG with floating `[+] [−] [Box] [Fit] [Reset]` toolbar, clean stride-based log ticks, and inline labels on Pareto frontier points (`TP8 B=8`, `ADP8·EP8 B=256`).
- **Fix hover-vs-focus bug:** render a compact floating/anchored hover readout separate from the **Focused Point Action Bar** (so `Pin` and `Inspect in Profiler` ALWAYS operate on `focusedPt`).
- Add `[Chart | Frontier Table]` view toggle, `[Re-eval]` button (`?bypass_cache=true`), empty-SLA warning banner (`"0 of N configs meet ≤ Xms SLA — relax cutoff"`), prefill-safe pinned card label (`S=` in prefill, `KV=` in decode), and group `"Why Pruned?"` by `refusal.code` with counts.
- Sync `contextLen` bidirectionally with `whatIf.kvLen` / `whatIf.seqLen` (supporting custom numeric input too!).

### Phase C — Tab 2 (`PerfProfilerView.tsx`) Zoomable Roofline, Cluster Picker & Container Queries
- Add **36px Tab-Local Operating-Point Bar**: `← Pareto` breadcrumb + `Pinned (N) ▾` 1-click switcher (when pins exist), `HW` selector, `StrategyPopover`, `B` & `S/KV` (`+ Prefix` in Prefill), live KPI pill, and `Copy CLI`.
- Remove duplicate header block and duplicate `Compare Eager` button.
- Wire `useLogPlotViewport` into the **HW SoL Roofline SVG**:
  - Floating `[+] [−] [Box] [Fit Ops] [Reset]` controls + inline `Compute · Memory · Comm · Launch` legend + ridge-point dashed vertical callouts (`FP8 ridge`, `BF16 ridge`).
  - Sort scatter circles **largest-radius-first** so small dots stay clickable on top; auto-label top-4 bottleneck ops.
  - **Overlapping-dot Cluster Picker Popover:** clicking near ≥2 dots within 8px opens an inline mini-list of those exact ops with `% step` and `AI` so the user clicks the exact op effortlessly!
  - **Non-FLOP Collective / Launch Strip** directly below the Roofline x-axis showing `AllReduce` / `AllToAll` / `P2P` / `Launch` pills sized by `% step time` (clicking any pill selects it in the table & `Op SoL` drawer!).
- Keep the **vLLM vs Eager A/B Fusion Delta Card** visible in *both* vLLM and Eager modes (highlighting the active engine).
- Add `@container` on `PerfProfilerView` root and replace `xl:grid-cols-2` / `sm:grid-cols-4` with `@[920px]:grid-cols-2` / `@[640px]:grid-cols-4`.
- Add `Retry` button on API error state.

### Phase D — On-Demand Contextual `Op SoL | HF Source` Inspector, Tab 3 Local Toolbar & URL Sync
- **Per-tab Inspector state in `App.tsx`**:
  - Tab 1 (`Sweep`): no `RightInspector`.
  - Tab 2 (`Perf`): `perfInspectorOpen` defaults to **`false`** (100% width for Roofline & Table); opens on-demand when clicking any op dot/row, non-FLOP collective pill, or `Code` icon.
  - Tab 3 (`X-Ray`): `xrayInspectorOpen` defaults to **`true`**.
- **Enhance `RightInspector.tsx`**:
  - Accept `mode: 'perf' | 'xray'`, `perfEval: EvalResult | null`, `selectedExecOp: OpCost | null`, `onRevealInXRay`.
  - On Tab 2 (`mode === 'perf'`), render **`Op SoL` | `HF Source`** tabs: shows exact per-rank shape (`M×K×N`), sharding assignment (`Col /8`, `EP8`), attained vs hardware ceiling %, **full untruncated copyable SoL formula**, **fusion lineage** (listing absorbed IR ops + fusion rule note), and 1-click **`Reveal in X-Ray (G)`** / **`HF Source (C)`**.
  - On Tab 3 (`mode === 'xray'`), show active sharded SoL telemetry badge alongside `ModelIR` details when `perfEval` is available.
- **Tab 3 (`Architecture X-Ray`) 36px Local Toolbar**:
  - Clickable breadcrumb (`← Profiler (op)` when drilled in), `B` & `S/KV`, `Overlay` (`Family/Params/FLOPs/KV/Dtype/Latency/Bound-By`), `Clean | Raw Ops`, `Inspector` toggle, and compact active HW chip (`B200 · ADP8·EP8 · TPOT 15.0ms [Edit in Profiler]`).
  - Auto-switch X-Ray `overlay` to `'latency'` (or `'bound'` if filtered in Profiler) on `Reveal in X-Ray (G)` and highlight all `origin_node_ids` of fused ops.
- **Global shortcuts & URL serialization (`App.tsx`)**:
  - Hoist `]`, `[`, `I`, `C` shortcuts from `DiagramCanvas.tsx` into `App.tsx` so they work on both Tab 2 and Tab 3. Rebind `1` = Sweep & Pareto, `2` = Perf & Roofline, `3` = X-Ray.
  - Serialize `parallel` (`tp, adp, ep, pp, sp`), `kvDtype`, `prefixLen`, `tab`, `hw`, `eng`, `b`, `s/kv` into URL query params so any profiled operating point is 100% shareable.
  - Pause `/api/perf/evaluate` while on Tab 1 (`Sweep`) unless a user switches to Tab 2/3, avoiding wasted background requests.

---

## 7. Verification Checklist for Next Session

1. `npm --prefix frontend run build` (`tsc -b && vite build`) — 0 errors, updates `src/hf_explorer/static/`.
2. `node /home/souravc/.agents/skills/impeccable/scripts/detect.mjs --json frontend/src` — confirm 0 new findings (only the 4 intentionally deferred `overused-font` + 2 known false positives).
3. `uv run ruff check src/hf_explorer tests/test_perf_*.py` & `uv run ty check src/hf_explorer/perf src/hf_explorer/server.py src/hf_explorer/cli.py`.
4. `uv run pytest tests/test_perf_*.py tests/test_server_and_catalog.py` — all tests green.
5. Manual smoke checklist (`uv run hf-explorer serve deepseek-v3` and `siglip-so400m`):
   - `deepseek-v3` opens on Tab 1 (`Sweep & Pareto`); `siglip-so400m` opens on Tab 3 (`X-Ray`).
   - Pin 2 points on Pareto → click *"Inspect in Profiler"* → return to Tab 1 → both pins, SLA, and zoom are intact!
   - Flip between the 2 pinned points from Tab 2's `Pinned (2) ▾` bar.
   - Zoom & marquee-box-zoom into dense decode memory-slope cluster on Roofline → click overlapping dots → cluster picker pops up → select op → `Op SoL` drawer opens with exact per-rank shape & full formula → press `G` → jumps to Tab 3 `X-Ray` with `Latency` overlay and `← Profiler` breadcrumb!
6. Optional: re-run `$impeccable critique` against `frontend/src/App.tsx` to verify score jump from `18/40` → `34+/40`.
