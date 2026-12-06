import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, Check, ChevronDown, GitBranch } from 'lucide-react';
import type { ParallelConfig } from '../types/perf';
import { formatParallelShort, parallelTotalGpus } from '../lib/perfApi';

interface StrategyPopoverProps {
  parallel: ParallelConfig;
  isMoE: boolean;
  onChange: (next: ParallelConfig) => void;
}

interface PresetGroup {
  title: string;
  items: { label: string; gpus: number; parallel: ParallelConfig }[];
}

const makeParallel = (partial: Partial<ParallelConfig>): ParallelConfig => ({
  tp_attn: 1,
  tp_ffn: 1,
  tp_moe: 1,
  ep: 1,
  dp_attn: 1,
  pp: 1,
  dp_replicas: 1,
  sequence_parallel: false,
  shard_overrides: {},
  ...partial,
});

const TP_STEPS = [1, 2, 4, 8, 16];
const EP_STEPS = [1, 2, 4, 8, 16, 32, 64];
const PP_STEPS = [1, 2, 4, 8];

function buildMeshConfig(params: {
  tp: number;
  ep: number;
  pp: number;
  sp: boolean;
  isMoE: boolean;
  shardOverrides: Record<string, string>;
}): { config: ParallelConfig; warning: string | null } {
  const { tp, pp, sp, isMoE, shardOverrides } = params;
  const ep = isMoE ? params.ep : 1;

  let dpAttn = 1;
  let tpMoe = tp;
  let warning: string | null = null;

  if (ep > 1) {
    if (ep >= tp) {
      if (ep % tp === 0) {
        dpAttn = ep / tp;
        tpMoe = 1;
      } else {
        dpAttn = Math.max(1, Math.round(ep / tp));
        tpMoe = 1;
        warning = `EP (${ep}) must be a multiple of TP (${tp}) for a stage-filling mesh.`;
      }
    } else {
      if (tp % ep === 0) {
        dpAttn = 1;
        tpMoe = tp / ep;
      } else {
        dpAttn = 1;
        tpMoe = Math.max(1, Math.round(tp / ep));
        warning = `TP (${tp}) must be a multiple of EP (${ep}) when TP > EP.`;
      }
    }
  }

  return {
    config: {
      tp_attn: tp,
      tp_ffn: tp,
      tp_moe: tpMoe,
      ep,
      dp_attn: dpAttn,
      pp,
      dp_replicas: 1,
      sequence_parallel: sp && tp > 1,
      shard_overrides: shardOverrides,
    },
    warning,
  };
}

export const StrategyPopover: React.FC<StrategyPopoverProps> = ({
  parallel,
  isMoE,
  onChange,
}) => {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popRef = useRef<HTMLDivElement | null>(null);

  const [draftTp, setDraftTp] = useState(parallel.tp_attn);
  const [draftEp, setDraftEp] = useState(parallel.ep);
  const [draftPp, setDraftPp] = useState(parallel.pp);
  const [draftSp, setDraftSp] = useState(parallel.sequence_parallel);

  useEffect(() => {
    setDraftTp(parallel.tp_attn);
    setDraftEp(parallel.ep);
    setDraftPp(parallel.pp);
    setDraftSp(parallel.sequence_parallel);
  }, [parallel]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (popRef.current?.contains(target) || triggerRef.current?.contains(target)) return;
      setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const presetGroups: PresetGroup[] = useMemo(() => {
    const groups: PresetGroup[] = [
      {
        title: 'Single / Tensor Parallel',
        items: [
          { label: '1x', gpus: 1, parallel: makeParallel({}) },
          { label: 'TP2', gpus: 2, parallel: makeParallel({ tp_attn: 2, tp_ffn: 2, tp_moe: 2 }) },
          { label: 'TP4', gpus: 4, parallel: makeParallel({ tp_attn: 4, tp_ffn: 4, tp_moe: 4 }) },
          { label: 'TP8', gpus: 8, parallel: makeParallel({ tp_attn: 8, tp_ffn: 8, tp_moe: 8 }) },
        ],
      },
    ];
    if (isMoE) {
      groups.push({
        title: 'MoE Expert Parallel (WideEP / Hybrid)',
        items: [
          { label: 'ADP4·EP4', gpus: 4, parallel: makeParallel({ ep: 4, dp_attn: 4 }) },
          { label: 'ADP8·EP8', gpus: 8, parallel: makeParallel({ ep: 8, dp_attn: 8 }) },
          {
            label: 'ADP2·TP4·EP8',
            gpus: 8,
            parallel: makeParallel({ tp_attn: 4, tp_ffn: 4, tp_moe: 1, ep: 8, dp_attn: 2 }),
          },
          { label: 'ADP16·EP16', gpus: 16, parallel: makeParallel({ ep: 16, dp_attn: 16 }) },
        ],
      });
    }
    groups.push({
      title: 'Pipeline Parallel',
      items: [
        { label: 'PP2', gpus: 2, parallel: makeParallel({ pp: 2 }) },
        {
          label: 'PP2·TP4',
          gpus: 8,
          parallel: makeParallel({ tp_attn: 4, tp_ffn: 4, tp_moe: 4, pp: 2 }),
        },
        {
          label: 'PP2·TP8',
          gpus: 16,
          parallel: makeParallel({ tp_attn: 8, tp_ffn: 8, tp_moe: 8, pp: 2 }),
        },
      ],
    });
    return groups;
  }, [isMoE]);

  const draftMesh = useMemo(
    () =>
      buildMeshConfig({
        tp: draftTp,
        ep: draftEp,
        pp: draftPp,
        sp: draftSp,
        isMoE,
        shardOverrides: parallel.shard_overrides,
      }),
    [draftTp, draftEp, draftPp, draftSp, isMoE, parallel.shard_overrides]
  );

  const activeLabel = formatParallelShort(parallel);
  const activeGpus = parallelTotalGpus(parallel);
  const draftGpus = parallelTotalGpus(draftMesh.config);

  const toggleOpen = () => {
    if (!open && triggerRef.current) {
      const rect = triggerRef.current.getBoundingClientRect();
      const popW = 324;
      const clampedLeft = Math.max(8, Math.min(window.innerWidth - popW - 8, rect.left));
      setPos({ top: rect.bottom + 6, left: clampedLeft });
    }
    setOpen((v) => !v);
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        data-testid="perf-strategy-select"
        onClick={toggleOpen}
        className="h-6 px-2 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] text-[11px] font-mono-code text-[var(--ink-primary)] inline-flex items-center gap-1.5 transition-colors shrink-0"
        title="Configure parallelism strategy (Quick Presets or custom TP/EP/PP/SP)"
      >
        <GitBranch className="w-3 h-3 text-[var(--ink-muted)]" />
        <span className="font-medium">{activeLabel}</span>
        <span className="text-[10px] text-[var(--ink-muted)]">{activeGpus}G</span>
        <ChevronDown className="w-3 h-3 text-[var(--ink-muted)]" />
      </button>

      {open && (
        <div
          ref={popRef}
          style={{ top: pos.top, left: pos.left }}
          className="fixed z-50 w-[324px] rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-xl p-3 space-y-3"
        >
          {/* Presets */}
          <div className="space-y-2">
            {presetGroups.map((g) => (
              <div key={g.title}>
                <div className="text-[9.5px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-1">
                  {g.title}
                </div>
                <div className="flex flex-wrap gap-1">
                  {g.items.map((item) => {
                    const isCur = formatParallelShort(item.parallel) === activeLabel;
                    return (
                      <button
                        key={item.label}
                        type="button"
                        onClick={() => {
                          onChange({
                            ...item.parallel,
                            shard_overrides: parallel.shard_overrides,
                          });
                          setOpen(false);
                        }}
                        className={`px-2 py-1 rounded text-[11px] font-mono-code border transition-colors inline-flex items-center gap-1 ${
                          isCur
                            ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)] font-semibold'
                            : 'bg-[var(--bg-chrome)] text-[var(--ink-primary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)]'
                        }`}
                      >
                        <span>{item.label}</span>
                        <span className={isCur ? 'opacity-75 text-[9.5px]' : 'text-[var(--ink-muted)] text-[9.5px]'}>
                          {item.gpus}G
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          {/* Custom Mesh Editor */}
          <div className="pt-2.5 border-t border-[var(--border-hairline)] space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Custom Parallelism Mesh
              </span>
              <span className="font-mono-code text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-primary)] font-semibold">
                {formatParallelShort(draftMesh.config)} · {draftGpus} GPU{draftGpus > 1 ? 's' : ''}
              </span>
            </div>

            <div className="space-y-1.5 text-[11px]">
              {/* TP */}
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--ink-secondary)] font-medium">TP (Attn & FFN)</span>
                <div className="inline-flex items-center gap-0.5">
                  {TP_STEPS.map((n) => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => {
                        setDraftTp(n);
                        if (n === 1) setDraftSp(false);
                      }}
                      className={`w-7 h-6 rounded font-mono-code text-[10.5px] border transition-colors ${
                        draftTp === n
                          ? 'bg-[var(--accent-blue)] text-white border-[var(--accent-blue)] font-semibold'
                          : 'bg-[var(--bg-chrome)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:text-[var(--ink-primary)]'
                      }`}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>

              {/* EP (MoE only) */}
              {isMoE && (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[var(--ink-secondary)] font-medium">EP (Experts)</span>
                  <div className="inline-flex items-center gap-0.5 flex-wrap justify-end">
                    {EP_STEPS.map((n) => (
                      <button
                        key={n}
                        type="button"
                        onClick={() => setDraftEp(n)}
                        className={`w-6 h-6 rounded font-mono-code text-[10px] border transition-colors ${
                          draftEp === n
                            ? 'bg-[var(--accent-blue)] text-white border-[var(--accent-blue)] font-semibold'
                            : 'bg-[var(--bg-chrome)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:text-[var(--ink-primary)]'
                        }`}
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* PP */}
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--ink-secondary)] font-medium">PP (Pipeline)</span>
                <div className="inline-flex items-center gap-0.5">
                  {PP_STEPS.map((n) => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => setDraftPp(n)}
                      className={`w-7 h-6 rounded font-mono-code text-[10.5px] border transition-colors ${
                        draftPp === n
                          ? 'bg-[var(--accent-blue)] text-white border-[var(--accent-blue)] font-semibold'
                          : 'bg-[var(--bg-chrome)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:text-[var(--ink-primary)]'
                      }`}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>

              {/* SP Toggle */}
              <label
                className={`flex items-center justify-between pt-0.5 ${
                  draftTp <= 1 ? 'opacity-45 cursor-not-allowed' : 'cursor-pointer'
                }`}
              >
                <span className="text-[var(--ink-secondary)]">
                  Sequence Parallel (SP){' '}
                  <span className="text-[10px] text-[var(--ink-muted)]">(requires TP &gt; 1)</span>
                </span>
                <input
                  type="checkbox"
                  disabled={draftTp <= 1}
                  checked={draftSp && draftTp > 1}
                  onChange={(e) => setDraftSp(e.target.checked)}
                />
              </label>

              {/* Derived MoE mesh summary */}
              {isMoE && draftEp > 1 && (
                <div className="px-2 py-1 rounded bg-[var(--bg-subtle)] font-mono-code text-[10px] text-[var(--ink-secondary)] flex items-center justify-between">
                  <span>Auto-coupled mesh:</span>
                  <span>
                    ADP={draftMesh.config.dp_attn} · TP_MoE={draftMesh.config.tp_moe}
                  </span>
                </div>
              )}

              {draftMesh.warning && (
                <div className="px-2 py-1.5 rounded bg-[#fef2f2] border border-[#fecaca] text-[10.5px] text-[#991b1b] flex items-start gap-1.5">
                  <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span>{draftMesh.warning}</span>
                </div>
              )}
            </div>

            <div className="flex items-center justify-end gap-1.5 pt-1">
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="h-7 px-2.5 rounded border border-[var(--border-hairline)] text-[11px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={Boolean(draftMesh.warning)}
                onClick={() => {
                  onChange(draftMesh.config);
                  setOpen(false);
                }}
                className="h-7 px-3 rounded bg-[var(--accent)] text-[var(--accent-fg)] text-[11px] font-medium inline-flex items-center gap-1 disabled:opacity-40"
              >
                <Check className="w-3 h-3" />
                <span>Apply</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
