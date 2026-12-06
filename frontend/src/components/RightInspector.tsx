import React, { useMemo } from 'react';
import { Activity, ArrowUpRight, Code2, Layers, PanelRightClose } from 'lucide-react';
import type { GraphEdge, GraphNode, ModelIR, SourceRef, WhatIfState } from '../types/ir';
import type { EvalResult, HardwareSpec, OpCost } from '../types/perf';
import {
  boundColor,
  findMatchingExecOpsForNode,
  isSyntheticCollective,
} from '../lib/perfApi';
import { InspectorDetails } from './InspectorDetails';
import { OpSolInspector } from './OpSolInspector';
import { CodePane } from './CodePane';

export type InspectorTab = 'details' | 'code';

const EMPTY_LINE_SET = new Set<number>();
const EMPTY_CALL_CHAIN: SourceRef[] = [];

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
  onInspectExecOpInProfiler?: (op: OpCost) => void;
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
  onInspectExecOpInProfiler,
}) => {
  const hasNodeCode = Boolean(selectedNode && selectedNode.source_refs.length > 0);
  const fileCount = Object.keys(ir.sources).length;

  // For X-Ray mode: find matching ExecutionIR op(s) for the selected ModelIR node (leaf OR container!)
  const nodeSolMatches = useMemo(() => {
    if (mode !== 'xray' || !perfEval?.step || !selectedNode) return [];
    return findMatchingExecOpsForNode(ir, perfEval, selectedNode.id);
  }, [mode, ir, perfEval, selectedNode]);

  const nodeSolSummary = useMemo(() => {
    if (!nodeSolMatches.length) return null;
    const primary = nodeSolMatches[0];
    const totalMs = nodeSolMatches.reduce((s, m) => s + m.totalTimeMs, 0);
    const totalPct = nodeSolMatches.reduce((s, m) => s + m.pctStep, 0);
    return {
      primaryOp: primary.op,
      matchCount: nodeSolMatches.length,
      timeMs: totalMs,
      pctStep: totalPct,
      boundBy: primary.op.bound_by,
    };
  }, [nodeSolMatches]);

  // For Perf mode: detect if currently selected op is a pure synthetic collective (no HF source line)
  const syntheticOpNotice = useMemo(() => {
    if (mode !== 'perf' || !selectedExecOp?.op) return null;
    const op = selectedExecOp.op;
    if (!isSyntheticCollective(op) && op.origin_node_ids.length > 0) return null;
    const anchorId = op.origin_node_ids[0] ?? null;
    const anchorNode = anchorId ? ir.nodes.find((n) => n.id === anchorId) : null;
    return {
      opLabel: op.display_label,
      anchorNodeId: anchorId,
      anchorLabel: anchorNode?.label ?? null,
      onJumpAnchor: anchorId ? () => onRevealOpInXRay?.(op) : undefined,
    };
  }, [mode, selectedExecOp, ir.nodes, onRevealOpInXRay]);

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
              {/* Compact Sharded SoL Context Banner on X-Ray with 1-Click Jump Back to Profiler */}
              {nodeSolSummary && perfEval && (
                <div
                  data-testid="xray-sol-context-banner"
                  className="px-3.5 py-2 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)]/60 flex flex-wrap items-center justify-between gap-1.5 text-[10.5px] font-mono-code shrink-0"
                >
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="font-sans text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] shrink-0">
                      SoL
                    </span>
                    <span className="text-[var(--ink-primary)] font-semibold shrink-0">
                      {nodeSolSummary.timeMs.toFixed(2)}ms ({nodeSolSummary.pctStep.toFixed(1)}%)
                    </span>
                    <span
                      className="px-1.5 py-[1px] rounded text-[9px] font-semibold uppercase shrink-0"
                      style={{
                        background: boundColor(nodeSolSummary.boundBy).bg,
                        color: boundColor(nodeSolSummary.boundBy).text,
                      }}
                    >
                      {nodeSolSummary.boundBy}
                    </span>
                  </div>
                  {onInspectExecOpInProfiler && (
                    <button
                      type="button"
                      data-testid="xray-inspect-in-profiler-btn"
                      onClick={() => onInspectExecOpInProfiler(nodeSolSummary.primaryOp)}
                      className="font-sans px-2 py-0.5 rounded border border-[var(--accent-blue)]/40 bg-[var(--accent-blue-soft)] text-[var(--accent-blue)] text-[10.5px] font-medium inline-flex items-center gap-1 hover:opacity-90 shrink-0"
                      title={`Jump to ${nodeSolSummary.primaryOp.display_label} in Perf & Roofline Profiler`}
                    >
                      <span>Profile op</span>
                      <ArrowUpRight className="w-3 h-3" />
                    </button>
                  )}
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
            selectedNode={syntheticOpNotice ? null : selectedNode}
            activeFile={activeFile}
            onSelectFile={onSelectFile}
            highlightedLines={syntheticOpNotice ? EMPTY_LINE_SET : highlightedLines}
            callChain={syntheticOpNotice ? EMPTY_CALL_CHAIN : callChain}
            scrollToLine={syntheticOpNotice ? null : scrollToLine}
            scrollNonce={scrollNonce}
            whatIf={whatIf}
            lineMatchInfo={syntheticOpNotice ? null : lineMatchInfo}
            syntheticOpNotice={syntheticOpNotice}
            onClickLine={onClickCodeLine}
            onJumpToRef={onJumpToCodeRef}
            onOpenDetails={() => onChangeTab('details')}
          />
        )}
      </div>
    </aside>
  );
};
