import React from 'react';
import { Code2, Layers, PanelRightClose } from 'lucide-react';
import type { GraphEdge, GraphNode, ModelIR, SourceRef, WhatIfState } from '../types/ir';
import { InspectorDetails } from './InspectorDetails';
import { CodePane } from './CodePane';

export type InspectorTab = 'details' | 'code';

interface RightInspectorProps {
  ir: ModelIR;
  activeTab: InspectorTab;
  onChangeTab: (tab: InspectorTab) => void;
  onCollapse: () => void;
  selectedNode: GraphNode | null;
  selectedEdge: GraphEdge | null;
  whatIf: WhatIfState;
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
}

export const RightInspector: React.FC<RightInspectorProps> = ({
  ir,
  activeTab,
  onChangeTab,
  onCollapse,
  selectedNode,
  selectedEdge,
  whatIf,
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
}) => {
  const hasNodeCode = Boolean(selectedNode && selectedNode.source_refs.length > 0);
  const fileCount = Object.keys(ir.sources).length;

  return (
    <aside
      data-testid="right-inspector"
      aria-label="Model Inspector"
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
            title="Block & model telemetry details (I)"
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Details</span>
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
            <span>Code</span>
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
      <div className="flex-1 min-h-0 overflow-hidden">
        {activeTab === 'details' ? (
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
