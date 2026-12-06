import React, { useEffect, useMemo, useRef } from 'react';
import { EditorState, RangeSetBuilder, StateEffect, StateField } from '@codemirror/state';
import {
  Decoration,
  type DecorationSet,
  EditorView,
  WidgetType,
  lineNumbers,
} from '@codemirror/view';
import { python } from '@codemirror/lang-python';
import { defaultHighlightStyle, syntaxHighlighting } from '@codemirror/language';
import { ArrowRight, ChevronRight, FileCode2, Info, LocateFixed } from 'lucide-react';
import type { GraphNode, ModelIR, SourceRef, WhatIfState } from '../types/ir';
import {
  evalNodeCost,
  evalSymbolicShape,
  formatArithmeticIntensity,
  formatCompactShape,
} from '../lib/metricsEval';

interface CodePaneProps {
  ir: ModelIR;
  selectedNode: GraphNode | null;
  activeFile: string;
  onSelectFile: (fileId: string) => void;
  highlightedLines: Set<number>;
  callChain: SourceRef[];
  scrollToLine: number | null;
  scrollNonce: number;
  whatIf: WhatIfState;
  lineMatchInfo: { current: number; total: number; line: number } | null;
  syntheticOpNotice?: {
    opLabel: string;
    anchorNodeId?: string | null;
    anchorLabel?: string | null;
    onJumpAnchor?: () => void;
  } | null;
  onClickLine: (fileId: string, lineNumber: number, colOffset?: number) => void;
  onJumpToRef: (ref: SourceRef) => void;
  onOpenDetails: () => void;
}

class ShapeGhostWidget extends WidgetType {
  constructor(readonly text: string) {
    super();
  }
  eq(other: ShapeGhostWidget) {
    return other.text === this.text;
  }
  toDOM() {
    const span = document.createElement('span');
    span.className = 'cm-xray-ghost';
    span.textContent = `# ${this.text}`;
    return span;
  }
}

interface SyncDecoPayload {
  highlighted: Set<number>;
  ghosts: Map<number, string>;
  clickableLines: Set<number>;
}

const setSyncDecos = StateEffect.define<SyncDecoPayload>();

const syncDecoField = StateField.define<DecorationSet>({
  create() {
    return Decoration.none;
  },
  update(decos, tr) {
    for (const eff of tr.effects) {
      if (eff.is(setSyncDecos)) {
        const { highlighted, ghosts, clickableLines } = eff.value;
        const doc = tr.state.doc;
        const builder = new RangeSetBuilder<Decoration>();
        const allLines = new Set<number>([
          ...highlighted,
          ...ghosts.keys(),
          ...clickableLines,
        ]);
        const sorted = [...allLines].sort((a, b) => a - b);

        for (const ln of sorted) {
          if (ln < 1 || ln > doc.lines) continue;
          const line = doc.line(ln);
          const classes: string[] = [];
          if (highlighted.has(ln)) classes.push('cm-xray-lit');
          if (clickableLines.has(ln)) classes.push('cm-xray-clickable');
          if (classes.length) {
            builder.add(line.from, line.from, Decoration.line({ class: classes.join(' ') }));
          }
          const ghost = ghosts.get(ln);
          if (ghost) {
            builder.add(
              line.to,
              line.to,
              Decoration.widget({ widget: new ShapeGhostWidget(ghost), side: 1 })
            );
          }
        }
        return builder.finish();
      }
    }
    return decos;
  },
  provide: (f) => EditorView.decorations.from(f),
});

export const CodePane: React.FC<CodePaneProps> = ({
  ir,
  selectedNode,
  activeFile,
  onSelectFile,
  highlightedLines,
  callChain,
  scrollToLine,
  scrollNonce,
  whatIf,
  lineMatchInfo,
  syntheticOpNotice = null,
  onClickLine,
  onJumpToRef,
  onOpenDetails,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const onClickLineRef = useRef(onClickLine);
  const activeFileRef = useRef(activeFile);
  onClickLineRef.current = onClickLine;

  const sourceFiles = useMemo(() => {
    return Object.values(ir.sources).sort((a, b) =>
      a.is_primary === b.is_primary ? a.file_id.localeCompare(b.file_id) : a.is_primary ? -1 : 1
    );
  }, [ir.sources]);

  const currentSource = ir.sources[activeFile] || sourceFiles[0] || null;
  activeFileRef.current = currentSource?.file_id || activeFile;

  // Compact context telemetry for selected node strip
  const selectedSummary = useMemo(() => {
    if (!selectedNode) return null;
    const cost = evalNodeCost(selectedNode, whatIf);
    const out = selectedNode.outputs[0];
    const shape = out ? formatCompactShape(out.shape, out.sym_shape, whatIf) : null;
    const dtype = out?.dtype || null;
    const strokeVar =
      selectedNode.family === 'param'
        ? 'var(--ink-muted)'
        : `var(--fam-${selectedNode.family}-stroke)`;
    return {
      label: selectedNode.label,
      repeatCount: selectedNode.repeat_count,
      shape,
      dtype,
      ai: cost.arithmeticIntensity,
      strokeVar,
    };
  }, [selectedNode, whatIf]);

  // Build live ghost shape annotations per line for the active file
  const { ghosts, clickableLines } = useMemo(() => {
    const gMap = new Map<number, string>();
    const clickSet = new Set<number>();
    if (!currentSource) return { ghosts: gMap, clickableLines: clickSet };

    const fid = currentSource.file_id;
    const nodesById = new Map(ir.nodes.map((n) => [n.id, n]));
    const fIdx = ir.line_index[fid] || {};

    for (const [lnStr, ann] of Object.entries(fIdx)) {
      const ln = parseInt(lnStr, 10);
      if (!Number.isFinite(ln)) continue;
      clickSet.add(ln);

      let liveShape: string | null = null;
      for (const nid of ann.node_ids) {
        const node = nodesById.get(nid);
        if (node?.outputs?.length) {
          const s = evalSymbolicShape(node.outputs[0], whatIf);
          if (s) {
            liveShape = `${s} ${node.outputs[0].dtype}`;
            break;
          }
        }
      }
      if (liveShape) {
        gMap.set(ln, liveShape);
      } else if (ann.shape_annotation) {
        gMap.set(ln, ann.shape_annotation);
      }
    }

    return { ghosts: gMap, clickableLines: clickSet };
  }, [ir, currentSource, whatIf]);

  // Mount / rebuild CodeMirror view when source file content changes
  useEffect(() => {
    if (!hostRef.current || !currentSource) return;

    const clickHandler = EditorView.domEventHandlers({
      click: (event, view) => {
        const pos = view.posAtCoords({ x: event.clientX, y: event.clientY });
        if (pos == null) return false;
        const line = view.state.doc.lineAt(pos);
        const colOffset = pos - line.from;
        onClickLineRef.current(activeFileRef.current, line.number, colOffset);
        return false;
      },
    });

    const state = EditorState.create({
      doc: currentSource.content,
      extensions: [
        lineNumbers(),
        python(),
        syntaxHighlighting(defaultHighlightStyle, { fallback: true }),
        EditorState.readOnly.of(true),
        EditorView.editable.of(false),
        syncDecoField,
        clickHandler,
      ],
    });

    const view = new EditorView({
      state,
      parent: hostRef.current,
    });
    viewRef.current = view;

    return () => {
      view.destroy();
      viewRef.current = null;
    };
  }, [currentSource?.file_id, currentSource?.content]);

  // Apply highlight + inline ghost decorations without recreating editor
  useEffect(() => {
    const view = viewRef.current;
    if (!view) return;
    view.dispatch({
      effects: setSyncDecos.of({
        highlighted: highlightedLines,
        ghosts,
        clickableLines,
      }),
    });
  }, [highlightedLines, ghosts, clickableLines, currentSource?.file_id]);

  // Scroll to synced line when node is clicked in diagram or breadcrumb jumped
  useEffect(() => {
    const view = viewRef.current;
    if (!view || scrollToLine == null) return;
    const clamped = Math.max(1, Math.min(view.state.doc.lines, scrollToLine));
    const line = view.state.doc.line(clamped);
    view.dispatch({
      effects: EditorView.scrollIntoView(line.from, { y: 'center' }),
    });
  }, [scrollToLine, scrollNonce, currentSource?.file_id]);

  const scrollToHighlighted = () => {
    const view = viewRef.current;
    if (!view) return;
    const targetLine = scrollToLine ?? [...highlightedLines].sort((a, b) => a - b)[0] ?? null;
    if (targetLine == null) return;
    const clamped = Math.max(1, Math.min(view.state.doc.lines, targetLine));
    const line = view.state.doc.line(clamped);
    view.dispatch({
      effects: EditorView.scrollIntoView(line.from, { y: 'center' }),
    });
  };

  return (
    <div
      className="h-full w-full flex flex-col bg-[var(--bg-surface)] overflow-hidden"
      data-testid="code-pane"
    >
      {/* Notice for synthetic distributed collectives (no single-GPU HF modeling_*.py line) */}
      {syntheticOpNotice && (
        <div
          data-testid="code-synthetic-op-notice"
          className="px-3 py-2 border-b border-[var(--border-hairline)] bg-[var(--accent-blue-soft)]/60 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--ink-secondary)] shrink-0"
        >
          <span className="inline-flex items-center gap-1.5 min-w-0">
            <Info className="w-3.5 h-3.5 text-[var(--accent-blue)] shrink-0" />
            <span>
              <strong className="text-[var(--ink-primary)]">{syntheticOpNotice.opLabel}</strong> is a synthetic collective inserted by{' '}
              <code className="font-mono-code text-[10px]">ParallelismCompiler</code> — no single-GPU line exists in Hugging Face source.
            </span>
          </span>
          {syntheticOpNotice.anchorNodeId && syntheticOpNotice.onJumpAnchor && (
            <button
              type="button"
              onClick={syntheticOpNotice.onJumpAnchor}
              className="px-2 py-0.5 rounded border border-[var(--accent-blue)]/40 bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[10.5px] font-medium text-[var(--accent-blue)] shrink-0"
            >
              Insertion site{syntheticOpNotice.anchorLabel ? `: ${syntheticOpNotice.anchorLabel}` : ''} in X-Ray →
            </button>
          )}
        </div>
      )}

      {/* Synced Node Context Strip (1-line pulse + 1-click jump back to Details) */}
      {selectedSummary && (
        <div
          data-testid="code-selection-strip"
          className="px-3 py-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] flex items-center justify-between gap-2 shrink-0"
        >
          <div className="flex items-center gap-2 min-w-0 text-[11.5px]">
            <span
              className="w-2 h-2 rounded-full shrink-0"
              style={{ background: selectedSummary.strokeVar }}
            />
            <span className="font-display font-semibold text-[var(--ink-primary)] truncate">
              {selectedSummary.label}
              {selectedSummary.repeatCount > 1 ? ` ×${selectedSummary.repeatCount}` : ''}
            </span>
            {selectedSummary.shape && (
              <span className="font-mono-code text-[10.5px] text-[var(--ink-secondary)] truncate hidden @[360px]:inline">
                {selectedSummary.shape}
                {selectedSummary.dtype ? ` ${selectedSummary.dtype}` : ''}
              </span>
            )}
            {selectedSummary.ai > 0 && (
              <span className="font-mono-code text-[10px] px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-primary)] shrink-0 hidden @[430px]:inline">
                {formatArithmeticIntensity(selectedSummary.ai)}
              </span>
            )}
            {lineMatchInfo && lineMatchInfo.total > 1 && (
              <span
                className="font-mono-code text-[10px] px-1.5 py-[1px] rounded bg-[var(--accent-blue-soft)] shrink-0"
                style={{ color: 'var(--accent-blue)' }}
                title="Multiple ops share this Python line — click line again to cycle"
              >
                op {lineMatchInfo.current}/{lineMatchInfo.total}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1 shrink-0">
            {highlightedLines.size > 0 && (
              <button
                type="button"
                onClick={scrollToHighlighted}
                className="p-1 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] transition-colors"
                title="Recenter synced line"
                aria-label="Recenter synced line"
              >
                <LocateFixed className="w-3.5 h-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={onOpenDetails}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-[var(--ink-primary)] transition-colors"
              title="View full metrics, GEMM shapes & packing (I)"
            >
              <span>Details</span>
              <ArrowRight className="w-3 h-3" />
            </button>
          </div>
        </div>
      )}

      {/* File Switcher Bar (Tabs for <=3 files, clean select for >3 files) */}
      <div className="h-9 px-2.5 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2 shrink-0">
        {sourceFiles.length > 3 ? (
          <div className="flex items-center gap-1.5 min-w-0 flex-1">
            <FileCode2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent-teal)' }} />
            <select
              value={currentSource?.file_id || ''}
              onChange={(e) => onSelectFile(e.target.value)}
              className="min-w-0 flex-1 max-w-[260px] text-[11.5px] font-mono-code font-medium bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)] rounded px-2 py-0.5 focus:outline-none cursor-pointer"
              aria-label="Select Hugging Face source file"
            >
              {sourceFiles.map((sf) => (
                <option key={sf.file_id} value={sf.file_id}>
                  {sf.file_id}
                  {sf.is_primary ? ' (primary)' : ''}
                </option>
              ))}
            </select>
            <span className="font-mono-code text-[10px] text-[var(--ink-muted)] shrink-0">
              {sourceFiles.length} files
            </span>
          </div>
        ) : (
          <div className="flex items-center gap-1 min-w-0 flex-1 overflow-x-auto">
            {sourceFiles.map((sf) => {
              const active = sf.file_id === currentSource?.file_id;
              return (
                <button
                  key={sf.file_id}
                  type="button"
                  onClick={() => onSelectFile(sf.file_id)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11.5px] font-mono-code transition-colors shrink-0 ${
                    active
                      ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)] font-medium shadow-2xs'
                      : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]'
                  }`}
                  title={sf.path}
                >
                  <FileCode2 className="w-3.5 h-3.5" style={{ color: 'var(--accent-teal)' }} />
                  <span>{sf.file_id}</span>
                </button>
              );
            })}
          </div>
        )}
        <span className="text-[10.5px] text-[var(--ink-muted)] hidden @[420px]:inline shrink-0 pl-2 border-l border-[var(--border-hairline)]">
          Click line to sync
        </span>
      </div>

      {/* Multi-file Call-Stack Breadcrumb Bar */}
      {callChain.length >= 2 && (
        <div
          data-testid="call-chain-bar"
          className="px-2.5 py-1 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)]/60 flex items-center gap-1 overflow-x-auto text-[11px] font-mono-code shrink-0"
        >
          <span className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mr-1 shrink-0">
            Stack:
          </span>
          {callChain.map((ref, idx) => {
            const isActive =
              ref.file === currentSource?.file_id && highlightedLines.has(ref.start_line);
            return (
              <React.Fragment key={`${ref.file}:${ref.start_line}:${idx}`}>
                {idx > 0 && <ChevronRight className="w-3 h-3 text-[var(--ink-muted)] shrink-0" />}
                <button
                  type="button"
                  onClick={() => onJumpToRef(ref)}
                  className={`px-1.5 py-0.5 rounded transition-colors shrink-0 ${
                    isActive
                      ? 'font-medium border'
                      : 'hover:bg-[var(--bg-subtle)] text-[var(--ink-secondary)]'
                  }`}
                  style={
                    isActive
                      ? {
                          background: 'var(--lit-fill)',
                          color: 'var(--accent-amber)',
                          borderColor: 'var(--lit-stroke)',
                        }
                      : undefined
                  }
                  title={`${ref.file}:${ref.start_line} (${ref.symbol || ref.role})`}
                >
                  {ref.file}:{ref.start_line}
                  {ref.symbol ? ` · ${ref.symbol}` : ''}
                </button>
              </React.Fragment>
            );
          })}
        </div>
      )}

      {/* CodeMirror Host */}
      <div ref={hostRef} className="flex-1 overflow-hidden" />
    </div>
  );
};
