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
import { ChevronRight, FileCode2 } from 'lucide-react';
import type { ModelIR, SourceRef, WhatIfState } from '../types/ir';
import { evalSymbolicShape } from '../lib/metricsEval';

interface CodePaneProps {
  ir: ModelIR;
  activeFile: string;
  onSelectFile: (fileId: string) => void;
  highlightedLines: Set<number>;
  callChain: SourceRef[];
  scrollToLine: number | null;
  scrollNonce: number;
  whatIf: WhatIfState;
  onClickLine: (fileId: string, lineNumber: number, colOffset?: number) => void;
  onJumpToRef: (ref: SourceRef) => void;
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
  activeFile,
  onSelectFile,
  highlightedLines,
  callChain,
  scrollToLine,
  scrollNonce,
  whatIf,
  onClickLine,
  onJumpToRef,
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

  return (
    <div className="h-full w-full flex flex-col bg-white overflow-hidden" data-testid="code-pane">
      {/* File Tabs Header */}
      <div className="h-9 px-2 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] flex items-center justify-between gap-2 shrink-0">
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
                    ? 'bg-white text-[var(--ink-primary)] border border-[var(--border-hairline)] font-medium shadow-2xs'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]'
                }`}
                title={sf.path}
              >
                <FileCode2 className="w-3.5 h-3.5 text-[#0f766e]" />
                <span>{sf.file_id}</span>
              </button>
            );
          })}
        </div>
        <span className="text-[10.5px] text-[var(--ink-muted)] hidden xl:inline shrink-0 pl-2 border-l border-[var(--border-hairline)]">
          Click line to sync
        </span>
      </div>

      {/* Multi-file Call-Stack Breadcrumb Bar (e.g. modeling_deepseek_v3.py:219 -> moe.py:415) */}
      {callChain.length >= 2 && (
        <div
          data-testid="call-chain-bar"
          className="px-2.5 py-1 border-b border-[var(--border-hairline)] bg-[#f8fafc] flex items-center gap-1 overflow-x-auto text-[11px] font-mono-code shrink-0"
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
                      ? 'bg-[#fef3c7] text-[#92400e] border border-[#f59e0b]/40 font-medium'
                      : 'hover:bg-[var(--bg-subtle)] text-[var(--ink-secondary)]'
                  }`}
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
