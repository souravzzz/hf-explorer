# Cross-Tab Performance Profiling & Investigation UI/UX Architecture

> UX design blueprint for growing `hf-explorer` from a single-canvas architectural viewer into a cohesive, DevTools-grade performance investigation workbench (inspired by Chrome DevTools Performance, Perfetto, NVIDIA Nsight Systems, and ByHand diagrams).

---

## 1. Core UX Philosophy: One Shared Investigation Context

The single biggest UX failure in multi-tab engineering tools is **tab amnesia**—where switching from a Pareto chart to a roofline breakdown or architecture diagram resets context, forces re-entry of parameters, or loses track of which operator you were investigating.

`hf-explorer` solves this with **one URL-synced `InvestigationContext`** shared across all workspace tabs:

```ts
export interface InvestigationContext {
  // Model identity (Layer 0)
  modelId: string;
  revision: string;

  // Deployment & Workload (Layer 2 & 3)
  perfEnabled: boolean;            // False = pure HW-independent X-Ray mode
  hardwareId: 'b200' | 'mi355x';   // MVP subset; extensible via /api/perf/hardware
  engineId: 'vllm' | 'eager';      // Enables 1-click Eager vs vLLM fusion diff
  parallel: {
    tpAttn: number;
    tpFfn: number;
    tpMoe: number;
    ep: number;
    dpAttn: number;
    pp: number;
    sp: boolean;
  };
  workload: {
    phase: 'prefill' | 'decode';
    batchSize: number;
    seqLen: number;
    kvLen: number;
    prefixLen: number;
    kvDtype: 'as_shipped' | 'fp8_e4m3' | 'bf16';
  };

  // Cross-tab selection & spotlight
  selectedOriginNodeId: string | null;   // ModelIR GraphNode.id (links Tab 1 ↔ Tab 2 ↔ Code)
  selectedExecOpId: string | null;       // ExecutionIR ExecOp.exec_op_id
  pinnedConfigs: PinnedConfig[];         // Up to 4 configs pinned from Sweep for side-by-side diff
}
```

**Every view is a different lens on this exact same state.** Changing `batchSize` or clicking a Pareto frontier point updates `InvestigationContext`, syncs the URL query string (so any investigation state is 1-click shareable), and immediately reflects across all tabs.

---

## 2. Information Architecture: Top Chrome + 3 Workspace Tabs + Persistent Inspector

```text
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ [hf-explorer]  [DeepSeek-V3 ▾]  │  [1 X-Ray] [2 Perf & Roofline] [3 Sweep & Pareto]      │
│ ───────────────────────────────┴────────────────────────────────────────────────────────│
│ Context Strip: [Prefill|Decode] [B 64] [S 4K] [KV 8K] │ [B200 ▾] [vLLM ▾] [DP8·EP8 ▾]   │
│                KPI Pill: TPOT 18.4ms · 54 tok/s/u · 435 tok/s/GPU · HBM 148/192GB [●MEM] │
├─────────────────────────────────────────────────────────────┬────────────────────────────┤
│                                                             │ [Details] [Code] [Formula] │
│                   ACTIVE WORKSPACE TAB                      │                            │
│    (Tab 1: X-Ray Canvas  |  Tab 2: Profiler  |  Tab 3:      │  Synced to whichever op,   │
│     Pareto Explorer)                                        │  node, or Pareto config is │
│                                                             │  currently selected!       │
└─────────────────────────────────────────────────────────────┴────────────────────────────┘
```

### Design Principles for the Chrome
- **Two-row compact header (≤ 80px total)** preserving maximum vertical real estate for graphs and tables.
- **Persistent Context Strip** stays visible on Tab 1 and Tab 2 (and summarizes the active/focused point on Tab 3), with a live **Bound-By Badge** (`[●COMPUTE]`, `[●HBM]`, `[●COMM]`, `[●LAUNCH]`, or `[●OOM]`) so the dominant bottleneck is always peripheral-vision readable.
- **Collapsible Right Inspector** (`]` to hide, `[` to cycle `Details` / `Code`): works identically on Tab 1 and Tab 2! Clicking an op in the Roofline scatter plot or Bottleneck table immediately opens its **exact HF `modeling_*.py` line** in the Code tab alongside its per-rank `M×K×N` geometry and symbolic formula.

---

## 3. Tab-by-Tab UX Design & Cross-Tab Flows

### Tab 1 — Architecture X-Ray *(Existing Workbench, Perf-Augmented)*
Preserves everything users already love (hierarchical ELK diagram, expand/collapse, clean vs. raw ops, bi-directional HF code sync, zero-wait catalog) and adds three non-intrusive perf lenses when a deployment is active:

1. **New Color Overlays (`OverlayMode`)**:
   - `Latency` — warm sequential heatmap by `% of step time` so hot modules pop immediately.
   - `Bound-By` — semantic categorical tint: **Blue = Compute**, **Amber = HBM Memory**, **Violet = Collective Comm**, **Slate = Launch**.
   - `Sharding & Comm` — badges on every linear/attention/MoE block (`Col TP8`, `Row TP8`, `EP8`, `Replicated`) + subtle dashed **virtual collective chips** (`AllReduce · 16 MB · 0.04 ms`, `AllToAll · 42 MB · 0.18 ms`) rendered inline on the exact edges where the parallelism pass inserted them!
2. **Fusion Group Visual Affordance**:
   - Subtle bracket/outline grouping ops fused together under `vLLM` (e.g. `AllReduce + Add + RMSNorm`, `Q + K + V`, `FlashAttention`), toggled with `F` to visually compare `vLLM` vs `Eager`.
3. **Node → Perf Deep Link**:
   - Inside `InspectorDetails`, a compact **"Spotlight in Profiler (`2`)"** button jumps to Tab 2 with that node's lowered `ExecOp`(s) pre-highlighted in the Roofline scatter and Bottleneck table.

### Tab 2 — Performance & Roofline Profiler *(Single-Point Deep Investigation)*
Designed like **Nsight Systems + Chrome DevTools Performance** for a single `(Model, HW, Engine, Parallel, Workload)` configuration:

1. **Executive KPI & Memory Strip**:
   - **Latency & Throughput Cards**: `TTFT (ms)` or `TPOT (ms)`, `tok/s/user`, `tok/s/GPU`, `Cluster tok/s`, and `Time Breakdown %` (`Compute / HBM / Comm / Launch`).
   - **Segmented VRAM Budget Bar** (with hard `0.90 × HBM` marker): `Resident Weights (incl. quant scales)` + `KV / SSM State` + `Post-Fusion Activation Peak` + `Free Headroom`, showing exact `Max Decode Batch` and `Max Prefill Batch`.
   - **Honest OOM / Refusal Banner**: If the active config exceeds HBM or violates head/expert divisibility, replaces latency numbers with an explicit diagnostic card (*"Weights require 214 GB/rank vs. 172.8 GB usable on B200 (deficit: 41.2 GB) — Try TP ≥ 2 or EP ≥ 2"* with 1-click quick-fix pills!).
2. **Interactive Roofline Plot + Step Waterfall (Split Top Half)**:
   - **Left — Log-Log Hardware Roofline**: Plots `B200` or `MI355X` FP4/FP8/BF16 ceilings and HBM slope. Every `ExecOp` renders as a circle positioned at its `(Arithmetic Intensity, Attained TFLOP/s)`, **area scaled by `% of step time`**, colored by `Bound-By` or `OpRole`. Clicking any dot selects that op across the table and Right Inspector; hovering shows a `FormulaHover` card.
   - **Right — Layer Execution Waterfall & Fusion Diff**:
     - Horizontal proportional stacked bar of one representative layer (and full model), segmented by `Compute | HBM | Comm | Launch`.
     - **1-click `Compare Eager vs vLLM` toggle**: renders a faint ghost bar of `Eager` directly above `vLLM` with exact callouts (`-62% HBM traffic · -14 launches/layer · -4.2 ms/step`).
3. **Sortable Per-Op Bottleneck Table (Bottom Half)**:
   - Columns: `Op` · `Role` · `Sharding` · `Per-Rank Shape (M×K×N)` · `Dtype` · `FLOPs` · `HBM Bytes` · `Comm Bytes` · `Time (ms)` · `% Step` · `Bound-By`.
   - Group-by toggle: `Flat Top Bottlenecks` | `By Stage Block (×N)` | `By Role (Attn / MoE / FFN / Comm)`.
   - **Every numeric cell has a `FormulaHover` popover** showing the exact symbolic formula, substituted numbers, and per-layer × `repeat_count` factor.
   - **One-click `Reveal in X-Ray (G)` and `Jump to HF Code (C)`** on every row!

### Tab 3 — Strategy Sweep & Pareto Explorer *(Design-Space Exploration)*
Focused, clutter-free subset of the CLI's sweep power—tailored for fast visual comparison of **`B200` vs `MI355X`** across parallelism strategies:

1. **Compact Left Filter Rail (240px, collapsible)**:
   - **Hardware**: checkboxes for `B200`, `MI355X` (multi-select overlays both on identical axes!).
   - **GPU Counts**: pill toggles `1, 2, 4, 8, 16, 32`.
   - **Strategies**: `TP`, `DP + EP`, `TP + EP`, `PP`.
   - **Context & KV Dtype**: `1K, 4K, 16K, 32K, 128K` + `As-Shipped / FP8 KV`.
   - **Optional SLA Target Sliders**: `Max TPOT (ms)` / `Max TTFT (ms)` — draws a translucent shaded **SLA-Compliant Region** right on the Pareto plot and highlights the highest-`tok/s/GPU` winner inside the SLA!
2. **Main Canvas — Interactive 2D Pareto Frontier**:
   - **Axes**: X = `Interactivity (tok/s/user)` (with secondary tick labels in `TPOT ms`), Y = `Throughput Efficiency (tok/s/GPU)`.
   - **Visual Encoding**: Color = Hardware (`B200` emerald vs. `MI355X` rose/amber), Marker Shape = Strategy (`● TP`, `◆ DP+EP`, `▲ TP+EP`, `■ PP`), Solid curve = Pareto frontier envelope, Dimmed dots = dominated feasible configs (toggleable).
   - **Hover Tooltip**: Shows exact `(HW, Strategy, GPUs, Batch, TPOT, tok/s/u, tok/s/GPU, VRAM %, Dominant Bound)`.
   - **Two Primary Click Actions on Any Dot**:
     - **Click** → Opens quick action bar / loads that exact point into **Tab 2 (Perf & Roofline)** *(or Shift-Click to jump straight to Tab 1 X-Ray)*.
     - **Pin (`P`)** → Adds the point to the bottom **Compare Tray** (up to 4 pinned configs).
3. **Bottom Drawer — Pinned Config Diff & "Why Pruned?" Refusal Ledger**:
   - **Pinned Compare Strip**: Side-by-side mini cards comparing 2–4 pinned points (e.g., `B200 TP8 B=64` vs `MI355X DP8·EP8 B=128`) with delta bars for `TPOT`, `tok/s/GPU`, `Comm %`, and `VRAM Headroom`, plus a **"Copy CLI / YAML Spec"** button that exports the exact reproducible `hf-explorer` command or YAML snippet!
   - **Refused / Pruned Configurations Drawer** (collapsed count badge, e.g., `14 pruned`): Lists exact reasons (`TP=1 on B200: Weight OOM +41 GB`, `EP=16 on Llama-70B: Dense model`) so nothing is ever a mystery.

---

## 4. Signature Cross-Tab Journeys (The "Delight" Moments)

1. **Macro → Micro Root-Cause Investigation (3 clicks)**:
   - *Tab 3 (Pareto)*: Notice `MI355X DP8·EP8` beats `B200 TP8` at 32K context because of 288 GB HBM allowing higher batch, while `B200 TP8` wins at low latency (`TPOT < 15 ms`). Click the `B200 TP8` dot →
   - *Tab 2 (Roofline)*: Instantly see `AllReduce` accounts for 22% of decode step time and `kv_b_proj` is HBM-bound → click `kv_b_proj` →
   - *Tab 1 (X-Ray + Code)*: Diagram smoothly expands and centers on the exact MLA attention block, while the Code pane scrolls straight to the exact line in `modeling_deepseek_v3.py` with live per-rank `(M×K×N)` ghost shapes!
2. **CLI ↔ Browser Round-Trip**:
   - Every view in Tab 2 & Tab 3 has a **"Copy CLI / Export YAML"** button that emits the exact `hf-explorer perf ...` or `experiment.yaml` needed to reproduce or extend the investigation programmatically in CI/notebooks.
3. **Keyboard-First Power-User Ergonomics**:
   - `1` / `2` / `3`: Switch tabs (`X-Ray`, `Perf & Roofline`, `Sweep & Pareto`)
   - `G`: Reveal selected op in `X-Ray`
   - `C`: Open/focus synced HF source line for selected op
   - `F`: Toggle `vLLM` vs `Eager` fusion comparison
   - `P`: Pin active config to Compare tray
   - `[` / `]`: Switch / collapse Right Inspector
   - `/`: Search ops, modules, or parameters

---

## 5. Visual Design & Engineering Guidelines

- **Reuse `hf-explorer`'s existing visual language**: Keep the crisp, high-contrast light technical workbench tokens in `frontend/src/index.css` (`--bg-surface`, `--bg-chrome`, `--border-hairline`, `--ink-primary`, tabular monospace numbers `font-variant-numeric: tabular-nums`).
- **Zero-black-box policy (`FormulaHover`)**: Every derived metric (`TTFT`, `TPOT`, `FLOPs`, `HBM Bytes`, `Comm Time`, `Max Batch`) exposes its exact symbolic + substituted equation on hover.
- **Keep charting lightweight & crisp**: Use clean SVG or a lightweight charting library (e.g., ECharts or custom responsive SVG with Canvas fallback for dense sweep clouds) with smooth zoom/hover crosshairs, zero jarring layout shifts, and instant debounced updates from `/api/perf/*`.
- **Graceful progressive disclosure**: When opening a fresh model from the Launchpad, users can stay in pure **HW-Independent X-Ray** mode on Tab 1 with zero clutter—or click Tab 2 / Tab 3 (or pick `B200`/`MI355X` in the Context Strip) to activate hardware projection instantaneously on the already-cached `ModelIR`.
