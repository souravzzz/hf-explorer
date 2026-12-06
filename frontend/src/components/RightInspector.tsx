import React, { useMemo } from 'react';
import { Activity, Code2, Layers, PanelRightClose } from 'lucide-react';
import type { GraphEdge, GraphNode, ModelIR, SourceRef, WhatIfState } from '../types/ir';
import type { EvalResult, HardwareSpec, OpCost } from '../types/perf';
import { boundColor } from '../lib/perfApi';
import { InspectorDetails } from './InspectorDetails';
import { OpSolInspector } from './OpSolInspector';
import { CodePane } from './CodePane';

export type InspectorTab = 'details' | 'code';

interface RightInspectorProps {
  mode: 'perf' | 'xray';
  ir: ModelIR;
  activeTab: InspectorTab;
  onChangeTab: (tab: InspectorTab) => void;
  onCollapse: () => void;
  selectedNode: GraphNode | null;
  selectedEdge: GraphEdge | null;
  whatIf: WhatIfState;
  perfEval: EvalResult | null;
  hardwareSpec: HardwareSpec | null;
  selectedExecOp: { op: OpCost; stageLabel: string; repeatCount: number } | null;
  activeFile: string;
  onSelectFile: (fileId: string) => void;
  highlightedLines: Set<number>;
  callChain: SourceRef[];
  scrollToLine: number | null;
  scrollNonce: number;
  lineMatchInfo: { current: number; total: number; line: number } | null;
  onSelectNode: (nodeId: string) => void;
  onClearSelection: () => void;
  onOpenCodeForNode: (nodeId: string) => void;
  onClickCodeLine: (fileId: string, lineNumber: number, colOffset?: number) => void;
  onJumpToCodeRef: (ref: SourceRef) => void;
  onRevealOpInXRay?: (op: OpCost) => void;
  onOpenCodeForOp?: (op: OpCost) => void;
}

export const RightInspector: React.FC<RightInspectorProps> = ({
  mode,
  ir,
  activeTab,
  onChangeTab,
  onCollapse,
  selectedNode,
  selectedEdge,
  whatIf,
  perfEval,
  hardwareSpec,
  selectedExecOp,
  activeFile,
  onSelectFile,
  highlightedLines,
  callChain,
  scrollToLine,
  scrollNonce,
  lineMatchInfo,
  onSelectNode,
  onClearSelection,
  onOpenCodeForNode,
  onClickCodeLine,
  onJumpToCodeRef,
  onRevealOpInXRay,
  onOpenCodeForOp,
}) => {
  const hasNodeCode = Boolean(selectedNode && selectedNode.source_refs.length > 0);
  const fileCount = Object.keys(ir.sources).length;

  // For X-Ray mode: find matching sharded SoL summary for the selected ModelIR node
  const nodeSolSummary = useMemo(() => {
    if (mode !== 'xray' || !perfEval?.step || !selectedNode) return null;
    const totalStepS = Math.max(perfEval.step.t_step_s, 1e-12);
    let totalS = 0;
    const matchedOps: OpCost[] = [];
    for (const sc of perfEval.stages) {
      for (const oc of sc.op_costs) {
        if (oc.origin_node_ids.includes(selectedNode.id)) {
          totalS += (oc.t_total_s * sc.repeat_count) / Math.max(1, oc.origin_node_ids.length);
          matchedOps.push(oc);
        }
      }
    }
    if (!matchedOps.length) return null;
    const primary = matchedOps[0];
    return {
      timeMs: totalS * 1e3,
      pctStep: (totalS / totalStepS) * 100,
      boundBy: primary.bound_by,
      shape: primary.per_rank_shape,
    };
  }, [mode, perfEval, selectedNode]);

  return (
    <aside
      data-testid="right-inspector"
      aria-label={mode === 'perf' ? 'Operator SoL Inspector' : 'Model Inspector'}
      className="h-full w-full flex flex-col bg-[var(--bg-surface)] overflow-hidden @container"
    >
      {/* Unified Inspector Tab Header */}
      <div className="h-10 px-2.5 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2 shrink-0 select-none">
        <div
          className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5"
          role="tablist"
          aria-label="Inspector views"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'details'}
            data-testid="tab-details"
            onClick={() => onChangeTab('details')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11.5px] font-medium transition-colors ${
              activeTab === 'details'
                ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
            title={mode === 'perf' ? 'Sharded Operator SoL & Fusion Lineage (I)' : 'Block & ModelIR Telemetry (I)'}
          >
            {mode === 'perf' ? <Activity className="w-3.5 h-3.5" /> : <Layers className="w-3.5 h-3.5" />}
            <span>{mode === 'perf' ? 'Op SoL' : 'Details'}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'code'}
            data-testid="tab-code"
            onClick={() => onChangeTab('code')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11.5px] font-medium transition-colors ${
              activeTab === 'code'
                ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
            title="Synced Hugging Face Python source (C)"
          >
            <Code2 className="w-3.5 h-3.5" />
            <span>HF Source</span>
            {hasNodeCode ? (
              <span
                className="w-1.5 h-1.5 rounded-full"
                style={{ background: 'var(--accent-amber)' }}
                title="Synced lines available for selected node"
              />
            ) : fileCount > 0 ? (
              <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
                {fileCount}
              </span>
            ) : null}
          </button>
        </div>

        <div className="flex items-center gap-1.5">
          <span className="hidden @[400px]:inline font-mono-code text-[10px] text-[var(--ink-muted)]">
            [ switch · ] hide
          </span>
          <button
            type="button"
            data-testid="collapse-inspector-btn"
            onClick={onCollapse}
            className="p-1.5 rounded-md text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] transition-colors"
            title="Hide Inspector pane (])"
            aria-label="Hide Inspector pane"
          >
            <PanelRightClose className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Active View Body */}
      <div className="flex-1 min-h-0 overflow-hidden flex flex-col">
        {activeTab === 'details' ? (
          mode === 'perf' ? (
            <OpSolInspector
              ir={ir}
              evalResult={perfEval}
              hardwareSpec={hardwareSpec}
              selectedOp={selectedExecOp?.op ?? null}
              stageLabel={selectedExecOp?.stageLabel ?? null}
              repeatCount={selectedExecOp?.repeatCount ?? 1}
              onRevealOpInXRay={(op) => onRevealOpInXRay?.(op)}
              onRevealOriginNode={onSelectNode}
              onOpenCodeForOp={(op) => onOpenCodeForOp?.(op)}
            />
          ) : (
            <div className="h-full flex flex-col min-h-0">
              {/* Compact Sharded SoL Context Banner on X-Ray when perfEval is active */}
              {nodeSolSummary && perfEval && (
                <div className="px-3.5 py-2 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)]/60 flex flex-wrap items-center justify-between gap-1.5 text-[10.5px] font-mono-code shrink-0">
                  <div className="flex items-center gap-1.5">
                    <span className="font-sans text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                      Active SoL
                    </span>
                    <strong className="text-[var(--ink-primary)]">
                      {perfEval.hardware_id.toUpperCase()} · {perfEval.strategy_label}
                    </strong>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="text-[var(--ink-primary)] font-semibold">
                      {nodeSolSummary.timeMs.toFixed(2)}ms ({nodeSolSummary.pctStep.toFixed(1)}%)
                    </span>
                    <span
                      className="px-1.5 py-[1px] rounded text-[9px] font-semibold uppercase"
                      style={{
                        background: boundColor(nodeSolSummary.boundBy).bg,
                        color: boundColor(nodeSolSummary.boundBy).text,
                      }}
                    >
                      {nodeSolSummary.boundBy}
                    </span>
                  </div>
                </div>
              )}
              <div className="flex-1 min-h-0 overflow-hidden">
                <InspectorDetails
                  ir={ir}
                  node={selectedNode}
                  edge={selectedEdge}
                  whatIf={whatIf}
                  callChain={callChain}
                  onSelectNode={onSelectNode}
                  onClearSelection={onClearSelection}
                  onOpenCodeForNode={onOpenCodeForNode}
                  onJumpToCodeRef={onJumpToCodeRef}
                />
              </div>
            </div>
          )
        ) : (
          <CodePane
            ir={ir}
            selectedNode={selectedNode}
            activeFile={activeFile}
            onSelectFile={onSelectFile}
            highlightedLines={highlightedLines}
            callChain={callChain}
            scrollToLine={scrollToLine}
            scrollNonce={scrollNonce}
            whatIf={whatIf}
            lineMatchInfo={lineMatchInfo}
            onClickLine={onClickCodeLine}
            onJumpToRef={onJumpToCodeRef}
            onOpenDetails={() => onChangeTab('details')}
          />
        )}
      </div>
    </aside>
  );
};
