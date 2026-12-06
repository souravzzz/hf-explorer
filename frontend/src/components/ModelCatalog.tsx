import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Clock,
  FolderOpen,
  GitBranch,
  Globe,
  Search,
  ShieldCheck,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import type {
  HubSearchHit,
  PresetCategory,
  PresetSummary,
  RecentModelSummary,
} from '../types/ir';
import { formatCount } from '../lib/metricsEval';

export interface ModelCatalogProps {
  mode: 'launchpad' | 'modal';
  presets: PresetSummary[];
  recent: RecentModelSummary[];
  transformersVersion: string;
  currentModelId: string | null;
  onSelectModel: (target: string, fetchSafetensors: boolean, revision?: string) => void;
  onRemoveCachedModel?: (target: string, revision?: string) => void | Promise<void>;
  onClearCache?: () => void | Promise<void>;
  onClose?: () => void;
}

type FacetId =
  | 'all'
  | 'dense'
  | 'moe'
  | 'hybrid_ssm'
  | 'mla_sparse'
  | 'quant'
  | 'swa'
  | 'encoder_vision';

interface FacetDef {
  id: FacetId;
  label: string;
  match: (p: PresetSummary) => boolean;
}

const FACETS: FacetDef[] = [
  { id: 'all', label: 'All', match: () => true },
  { id: 'dense', label: 'Dense', match: (p) => p.category === 'dense' },
  { id: 'moe', label: 'MoE', match: (p) => p.tags.includes('moe') },
  {
    id: 'hybrid_ssm',
    label: 'SSM / Hybrid',
    match: (p) => p.category === 'hybrid_ssm' || p.tags.includes('ssm') || p.tags.includes('linear-attn'),
  },
  {
    id: 'mla_sparse',
    label: 'MLA / Sparse Attn',
    match: (p) => p.tags.includes('mla') || p.tags.includes('sparse-attn'),
  },
  {
    id: 'quant',
    label: 'FP8 / FP4',
    match: (p) => p.tags.includes('fp8') || p.tags.includes('fp4'),
  },
  { id: 'swa', label: 'SWA', match: (p) => p.tags.includes('swa') },
  {
    id: 'encoder_vision',
    label: 'Encoder / Vision',
    match: (p) => p.category === 'encoder_vision',
  },
];

const CATEGORY_ORDER: { id: PresetCategory; title: string; subtitle: string }[] = [
  {
    id: 'dense',
    title: 'Dense Baselines',
    subtitle: 'Single-GPU & TP reference GQA / sliding-window decoders',
  },
  {
    id: 'moe',
    title: 'Frontier Sparse MoE',
    subtitle: 'MLA, sparse indexers, coarse vs fine-grained grouped-GEMM, FP8 / FP4',
  },
  {
    id: 'hybrid_ssm',
    title: 'Hybrid SSM & Linear-Attention',
    subtitle: 'Fixed recurrent state (Mamba-2 SSD, DeltaNet) vs KV cache scaling',
  },
  {
    id: 'encoder_vision',
    title: 'Encoders, Seq2Seq & Vision',
    subtitle: 'Bidirectional encoders, ViT vision towers, and cross-attention',
  },
];

function precisionBadgeClass(prec: string): string {
  const up = prec.toUpperCase();
  if (up.includes('FP4')) {
    return 'bg-[var(--fam-moe-fill)] text-[var(--fam-moe-stroke)] border-[var(--fam-moe-stroke)]/30';
  }
  if (up.includes('FP8')) {
    return 'bg-[var(--fam-attention-fill)] text-[var(--fam-attention-stroke)] border-[var(--fam-attention-stroke)]/30';
  }
  if (up.includes('FP32')) {
    return 'bg-[var(--bg-subtle)] text-[var(--ink-muted)] border-[var(--border-hairline)]';
  }
  return 'bg-[var(--bg-subtle)] text-[var(--ink-secondary)] border-[var(--border-hairline)]';
}

function normalizeClientQuery(raw: string): { target: string; revFromQuery: string | null } {
  const s = raw.trim();
  const urlMatch = s.match(
    /^https?:\/\/(?:www\.)?huggingface\.co\/([^/?#\s]+\/[^/?#\s]+?)(?:\/(?:tree|blob|resolve|raw)\/([^/?#\s]+))?(?:\/.*)?$/
  );
  if (urlMatch) {
    return {
      target: urlMatch[1].replace(/\.git$/, ''),
      revFromQuery: urlMatch[2] || null,
    };
  }
  if (s.includes('@') && !s.startsWith('/') && !s.startsWith('~') && !s.startsWith('.')) {
    const idx = s.lastIndexOf('@');
    const base = s.slice(0, idx).trim();
    const rev = s.slice(idx + 1).trim();
    if (base.includes('/') && rev) {
      return { target: base, revFromQuery: rev };
    }
  }
  return { target: s, revFromQuery: null };
}

type SelectableItem =
  | { kind: 'preset'; preset: PresetSummary }
  | { kind: 'hub'; hit: HubSearchHit };

export const ModelCatalog: React.FC<ModelCatalogProps> = ({
  mode,
  presets,
  recent,
  transformersVersion,
  currentModelId,
  onSelectModel,
  onRemoveCachedModel,
  onClearCache,
  onClose,
}) => {
  const [query, setQuery] = useState('');
  const [revision, setRevision] = useState('main');
  const [showRevision, setShowRevision] = useState(false);
  const [activeFacet, setActiveFacet] = useState<FacetId>('all');
  const [hubHits, setHubHits] = useState<HubSearchHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [fetchSafetensors, setFetchSafetensors] = useState(true);
  const [cursorIndex, setCursorIndex] = useState<number>(-1);
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearingCache, setClearingCache] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const rowRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  useEffect(() => {
    if (!confirmClear) return;
    const timer = window.setTimeout(() => setConfirmClear(false), 3500);
    return () => window.clearTimeout(timer);
  }, [confirmClear]);

  // Focus omni-input on mount
  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  // Debounced live Hub search (only when query looks like a search term, not a local path or full URL)
  useEffect(() => {
    const q = query.trim();
    const looksLocal = q.startsWith('/') || q.startsWith('~') || q.startsWith('.');
    const looksUrl = q.startsWith('http://') || q.startsWith('https://');
    if (q.length < 3 || looksLocal || looksUrl) {
      setHubHits([]);
      setSearching(false);
      return;
    }
    const cleanQ = q.split('@')[0].trim();
    const timer = setTimeout(async () => {
      setSearching(true);
      try {
        const res = await fetch(`/api/hub/search?q=${encodeURIComponent(cleanQ)}&limit=6`);
        if (res.ok) {
          const data: HubSearchHit[] = await res.json();
          setHubHits(data);
        }
      } catch {
        setHubHits([]);
      } finally {
        setSearching(false);
      }
    }, 260);
    return () => clearTimeout(timer);
  }, [query]);

  // Client-side instant filtering over presets (matches id, name, family, precision, attention, routing, tags, hub_repo)
  const queryTokens = useMemo(
    () =>
      query
        .trim()
        .toLowerCase()
        .split(/\s+/)
        .filter(Boolean),
    [query]
  );

  const presetsMatchingQuery = useMemo(() => {
    if (!queryTokens.length) return presets;
    return presets.filter((p) => {
      const hay = [
        p.id,
        p.display_name,
        p.family,
        p.category,
        p.precision,
        p.attention_kind,
        p.routing_summary,
        p.approx_params,
        p.description,
        p.hub_repo || '',
        ...p.tags,
        ...p.highlights,
      ]
        .join(' ')
        .toLowerCase();
      return queryTokens.every((tok) => hay.includes(tok));
    });
  }, [presets, queryTokens]);

  const facetCounts = useMemo(() => {
    const counts: Record<FacetId, number> = {
      all: presetsMatchingQuery.length,
      dense: 0,
      moe: 0,
      hybrid_ssm: 0,
      mla_sparse: 0,
      quant: 0,
      swa: 0,
      encoder_vision: 0,
    };
    for (const f of FACETS) {
      if (f.id === 'all') continue;
      counts[f.id] = presetsMatchingQuery.filter(f.match).length;
    }
    return counts;
  }, [presetsMatchingQuery]);

  const filteredPresets = useMemo(() => {
    const facet = FACETS.find((f) => f.id === activeFacet) || FACETS[0];
    return presetsMatchingQuery.filter(facet.match);
  }, [presetsMatchingQuery, activeFacet]);

  const groupedPresets = useMemo(() => {
    const map = new Map<PresetCategory, PresetSummary[]>();
    for (const cat of CATEGORY_ORDER) {
      map.set(cat.id, []);
    }
    for (const p of filteredPresets) {
      const list = map.get(p.category) || [];
      list.push(p);
      map.set(p.category, list);
    }
    return CATEGORY_ORDER.map((c) => ({
      ...c,
      items: map.get(c.id) || [],
    })).filter((g) => g.items.length > 0);
  }, [filteredPresets]);

  // Flat navigable list for ArrowUp / ArrowDown / Enter keyboard ergonomics
  const selectableItems = useMemo<SelectableItem[]>(() => {
    const out: SelectableItem[] = [];
    for (const hit of hubHits) {
      out.push({ kind: 'hub', hit });
    }
    for (const g of groupedPresets) {
      for (const preset of g.items) {
        out.push({ kind: 'preset', preset });
      }
    }
    return out;
  }, [hubHits, groupedPresets]);

  // Reset keyboard cursor when list changes
  useEffect(() => {
    setCursorIndex(-1);
  }, [query, activeFacet]);

  const itemKey = (item: SelectableItem) =>
    item.kind === 'hub' ? `hub:${item.hit.id}` : `preset:${item.preset.id}`;

  const triggerSelect = (target: string, probeSt: boolean, rev?: string) => {
    const { target: normTarget, revFromQuery } = normalizeClientQuery(target);
    const chosenRev = revFromQuery || (rev && rev.trim()) || 'main';
    onSelectModel(normTarget, probeSt, chosenRev);
    onClose?.();
  };

  const handleInputKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      if (selectableItems.length === 0) return;
      e.preventDefault();
      const next = cursorIndex < selectableItems.length - 1 ? cursorIndex + 1 : 0;
      setCursorIndex(next);
      const key = itemKey(selectableItems[next]);
      rowRefs.current[key]?.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'ArrowUp') {
      if (selectableItems.length === 0) return;
      e.preventDefault();
      const next = cursorIndex > 0 ? cursorIndex - 1 : selectableItems.length - 1;
      setCursorIndex(next);
      const key = itemKey(selectableItems[next]);
      rowRefs.current[key]?.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'Enter' && cursorIndex >= 0 && cursorIndex < selectableItems.length) {
      e.preventDefault();
      const item = selectableItems[cursorIndex];
      if (item.kind === 'preset') {
        triggerSelect(item.preset.id, false, 'main');
      } else {
        triggerSelect(item.hit.id, fetchSafetensors, revision);
      }
    }
  };

  const handleSubmitDirect = (e: React.FormEvent) => {
    e.preventDefault();
    const raw = query.trim();
    if (!raw) return;
    // If user typed an exact preset ID, route cleanly as offline preset
    const exactPreset = presets.find((p) => p.id.toLowerCase() === raw.toLowerCase());
    if (exactPreset) {
      triggerSelect(exactPreset.id, false, 'main');
      return;
    }
    triggerSelect(raw, fetchSafetensors, revision);
  };

  const filteredRecent = useMemo(() => {
    if (!queryTokens.length) return recent;
    return recent.filter((r) => {
      const hay = `${r.target} ${r.display_name} ${r.weight_dtype_summary}`.toLowerCase();
      return queryTokens.every((t) => hay.includes(t));
    });
  }, [recent, queryTokens]);

  const isModal = mode === 'modal';

  return (
    <div
      className={
        isModal
          ? 'w-full max-w-5xl bg-[var(--bg-surface)] rounded-xl border border-[var(--border-strong)] shadow-2xl overflow-hidden flex flex-col max-h-[86vh]'
          : 'flex-1 w-full overflow-y-auto bg-[var(--bg-canvas)]'
      }
      data-testid={isModal ? 'model-picker-modal' : 'launchpad-view'}
    >
      <div className={isModal ? 'flex flex-col min-h-0 flex-1' : 'max-w-5xl mx-auto px-5 py-6'}>
        {/* Header + Omni-Input Bar */}
        <div
          className={
            isModal
              ? 'p-4 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)] shrink-0'
              : 'pb-5 border-b border-[var(--border-hairline)]'
          }
        >
          <div className="flex items-start justify-between gap-3 mb-3">
            <div>
              <div className="flex items-center gap-2">
                <h1
                  className={
                    isModal
                      ? 'font-display font-semibold text-[15px] text-[var(--ink-primary)]'
                      : 'font-display font-semibold text-xl tracking-tight text-[var(--ink-primary)]'
                  }
                >
                  {isModal ? 'Switch or Import Hugging Face Model' : 'LLM Performance & Architecture X-Ray Workbench'}
                </h1>
                {transformersVersion && (
                  <span className="font-mono-code text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-muted)] border border-[var(--border-hairline)]">
                    transformers {transformersVersion}
                  </span>
                )}
              </div>
              <p className="text-xs text-[var(--ink-muted)] mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5">
                <span className="inline-flex items-center gap-1">
                  <ShieldCheck className="w-3.5 h-3.5 text-[var(--accent-teal)]" />
                  Zero weight downloads — explore 2D Pareto sweeps, SoL Roofline bottlenecks, and verified Architecture X-Ray from config &amp; safetensors headers.
                </span>
              </p>
            </div>

            {isModal && onClose && (
              <button
                type="button"
                onClick={onClose}
                className="p-1.5 rounded-md text-[var(--ink-muted)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] transition-colors"
                aria-label="Close model picker"
                title="Close (Esc)"
              >
                <X className="w-4 h-4" />
              </button>
            )}
          </div>

          <form onSubmit={handleSubmitDirect} className="flex items-center gap-2">
            <div className="relative flex-1 min-w-0">
              <Search className="w-4 h-4 text-[var(--ink-muted)] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={handleInputKeyDown}
                placeholder="Filter presets (e.g. mla, fp4, ssm, deepseek) or trace HF repo_id, URL, or /local/path…"
                className="w-full pl-9 pr-8 py-2 text-[13px] bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-strong)] rounded-lg focus:outline-none focus:border-[var(--accent-blue)] font-mono-code"
                data-testid="model-omni-input"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => {
                    setQuery('');
                    inputRef.current?.focus();
                  }}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 p-0.5 rounded text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                  aria-label="Clear search"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            {showRevision ? (
              <div className="flex items-center gap-1 px-2 py-2 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] shrink-0">
                <GitBranch className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
                <input
                  type="text"
                  value={revision}
                  onChange={(e) => setRevision(e.target.value)}
                  placeholder="main"
                  aria-label="Hugging Face revision or branch"
                  className="w-24 text-xs font-mono-code bg-transparent text-[var(--ink-primary)] focus:outline-none"
                  data-testid="model-revision-input"
                />
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setShowRevision(true)}
                className="inline-flex items-center gap-1 px-2.5 py-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] text-xs font-mono-code text-[var(--ink-secondary)] shrink-0 transition-colors"
                title="Specify Hugging Face branch, tag, or commit revision (or append @rev to repo_id)"
              >
                <GitBranch className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
                <span>@{revision || 'main'}</span>
              </button>
            )}

            <button
              type="submit"
              disabled={!query.trim()}
              className="px-4 py-2 rounded-lg bg-[var(--accent)] text-[var(--accent-fg)] text-xs font-semibold hover:opacity-90 disabled:opacity-35 transition-opacity shrink-0"
              data-testid="model-trace-submit"
            >
              Trace
            </button>
          </form>

          <div className="flex flex-wrap items-center justify-between gap-2 mt-2.5 text-[11px] text-[var(--ink-muted)]">
            <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={fetchSafetensors}
                onChange={(e) => setFetchSafetensors(e.target.checked)}
                className="rounded border-gray-300"
              />
              <span>Probe safetensors headers (checkpoint packed dtypes & shards via HTTP Range)</span>
            </label>
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center gap-1">
                <FolderOpen className="w-3 h-3" /> Local dirs & HF URLs supported
              </span>
              <span className="hidden sm:inline font-mono-code text-[10.5px]">
                ↑↓ navigate · ↵ trace{isModal ? ' · Esc close' : ''}
              </span>
            </div>
          </div>
        </div>

        {/* Scrollable Catalog Body */}
        <div
          className={
            isModal
              ? 'overflow-y-auto p-4 space-y-5 flex-1 min-h-0'
              : 'pt-5 pb-10 space-y-6'
          }
        >
          {/* Recent & Cached Strip */}
          {filteredRecent.length > 0 && (
            <section aria-label="Recent and cached models">
              <div className="flex items-center justify-between mb-2">
                <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] flex items-center gap-1.5">
                  <Clock className="w-3 h-3" />
                  Recent & Disk-Cached (Instant)
                </div>
                {onClearCache && (
                  <button
                    type="button"
                    disabled={clearingCache}
                    data-testid="clear-cache-btn"
                    onClick={async () => {
                      if (!confirmClear) {
                        setConfirmClear(true);
                        return;
                      }
                      setConfirmClear(false);
                      setClearingCache(true);
                      try {
                        await onClearCache();
                      } finally {
                        setClearingCache(false);
                      }
                    }}
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${
                      confirmClear
                        ? 'border border-red-500/40 bg-red-500/10 text-red-600 dark:text-red-400'
                        : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]'
                    }`}
                    title="Purge hf-explorer IR traces, safetensors header cache, and recent list"
                  >
                    <Trash2 className="w-3 h-3" />
                    {clearingCache
                      ? 'Clearing…'
                      : confirmClear
                        ? 'Confirm clear cache?'
                        : 'Clear cache'}
                  </button>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {filteredRecent.map((r) => {
                  const isActive = r.target === currentModelId;
                  return (
                    <div
                      key={`${r.target}@${r.revision}`}
                      className={`inline-flex items-stretch rounded-md border transition-colors overflow-hidden ${
                        isActive
                          ? 'border-[var(--lit-stroke)] bg-[var(--accent-amber-soft)]'
                          : 'border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() =>
                          triggerSelect(
                            r.target,
                            r.source_kind === 'preset' ? false : r.fetch_safetensors_meta,
                            r.revision
                          )
                        }
                        className="inline-flex items-center gap-2 px-2.5 py-1.5 text-left hover:bg-[var(--bg-chrome)] transition-colors"
                        title={`${r.target}${r.revision !== 'main' ? `@${r.revision}` : ''} · ${r.weight_dtype_summary || 'cached'}`}
                      >
                        <Zap className="w-3 h-3 text-[var(--accent-teal)] shrink-0" />
                        <span className="font-display font-medium text-xs text-[var(--ink-primary)] truncate max-w-[190px]">
                          {r.display_name}
                        </span>
                        {r.total_params > 0 && (
                          <span className="font-mono-code text-[10.5px] text-[var(--ink-muted)]">
                            {formatCount(r.total_params)}
                            {r.active_params > 0 && r.active_params < r.total_params * 0.9
                              ? ` / ${formatCount(r.active_params)}`
                              : ''}
                          </span>
                        )}
                      </button>
                      {onRemoveCachedModel && (
                        <button
                          type="button"
                          onClick={() => void onRemoveCachedModel(r.target, r.revision)}
                          className="px-1.5 inline-flex items-center justify-center border-l border-[var(--border-hairline)] text-[var(--ink-muted)] hover:text-red-600 dark:hover:text-red-400 hover:bg-[var(--bg-hover)] transition-colors"
                          title={`Remove ${r.display_name} from cache`}
                          aria-label={`Remove ${r.display_name} from cache`}
                        >
                          <X className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {/* Live Hugging Face Hub Search Hits */}
          {(searching || hubHits.length > 0) && (
            <section aria-label="Hugging Face Hub matches">
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-2 flex items-center gap-1.5">
                <Globe className="w-3 h-3" />
                Hugging Face Hub Matches {searching && '…'}
              </div>
              <div className="divide-y divide-[var(--border-hairline)] border border-[var(--border-hairline)] rounded-lg overflow-hidden">
                {hubHits.map((hit, idx) => {
                  const isFocused = cursorIndex === idx;
                  return (
                    <button
                      key={hit.id}
                      ref={(el) => {
                        rowRefs.current[`hub:${hit.id}`] = el;
                      }}
                      type="button"
                      onClick={() => triggerSelect(hit.id, fetchSafetensors, revision)}
                      className={`w-full px-3 py-2 flex items-center justify-between text-left transition-colors ${
                        isFocused
                          ? 'bg-[var(--accent-blue-soft)]'
                          : 'bg-[var(--bg-surface)] hover:bg-[var(--bg-chrome)]'
                      }`}
                    >
                      <span className="font-mono-code text-xs font-medium text-[var(--ink-primary)] truncate">
                        {hit.id}
                      </span>
                      <span className="text-[11px] font-mono-code text-[var(--ink-muted)] flex items-center gap-2 shrink-0 ml-3">
                        {hit.pipeline_tag && (
                          <span className="px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[10px]">
                            {hit.pipeline_tag}
                          </span>
                        )}
                        <span>{hit.downloads.toLocaleString()} dl</span>
                      </span>
                    </button>
                  );
                })}
              </div>
            </section>
          )}

          {/* Faceted Trait Filter Chips */}
          <section aria-label="Offline architecture presets">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div className="flex flex-wrap items-center gap-1" role="tablist" aria-label="Filter presets by architectural trait">
                {FACETS.map((f) => {
                  const active = activeFacet === f.id;
                  const count = facetCounts[f.id];
                  return (
                    <button
                      key={f.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      data-testid={`facet-${f.id}`}
                      onClick={() => setActiveFacet(f.id)}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11.5px] font-medium border transition-colors ${
                        active
                          ? 'bg-[var(--accent)] text-[var(--accent-fg)] border-[var(--accent)]'
                          : 'bg-[var(--bg-surface)] text-[var(--ink-secondary)] border-[var(--border-hairline)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]'
                      }`}
                    >
                      <span>{f.label}</span>
                      <span
                        className={`font-mono-code text-[10px] ${
                          active ? 'opacity-80' : 'text-[var(--ink-muted)]'
                        }`}
                      >
                        {count}
                      </span>
                    </button>
                  );
                })}
              </div>
              <span className="text-[11px] font-mono-code text-[var(--ink-muted)]">
                {filteredPresets.length} of {presets.length} offline presets
              </span>
            </div>

            {groupedPresets.length === 0 ? (
              <div className="border border-[var(--border-hairline)] rounded-lg px-4 py-8 text-center bg-[var(--bg-chrome)]">
                <p className="text-xs text-[var(--ink-secondary)]">
                  No offline presets match <span className="font-mono-code font-semibold">"{query}"</span>
                  {activeFacet !== 'all' ? ` in ${FACETS.find((f) => f.id === activeFacet)?.label}` : ''}.
                </p>
                <p className="text-[11px] text-[var(--ink-muted)] mt-1">
                  Press <span className="font-mono-code font-semibold">Enter</span> to trace directly from Hugging Face Hub or clear the filter.
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                {groupedPresets.map((group) => (
                  <div
                    key={group.id}
                    className="border border-[var(--border-hairline)] rounded-lg overflow-hidden bg-[var(--bg-surface)]"
                    data-testid={`preset-group-${group.id}`}
                  >
                    {/* Group Header + Column Labels */}
                    <div className="px-3 py-2 bg-[var(--bg-chrome)] border-b border-[var(--border-hairline)] grid grid-cols-12 gap-2 items-baseline">
                      <div className="col-span-12 md:col-span-5 flex items-baseline gap-2 min-w-0">
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-primary)]">
                          {group.title}
                        </span>
                        <span className="text-[10.5px] font-mono-code text-[var(--ink-muted)]">
                          ({group.items.length})
                        </span>
                        <span className="text-[10.5px] text-[var(--ink-muted)] truncate hidden xl:inline">
                          · {group.subtitle}
                        </span>
                      </div>
                      <div className="hidden md:block md:col-span-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                        Params (Act)
                      </div>
                      <div className="hidden md:block md:col-span-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                        Prec
                      </div>
                      <div className="hidden md:block md:col-span-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                        Attn / Mixer
                      </div>
                      <div className="hidden md:block md:col-span-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                        Routing / FFN
                      </div>
                    </div>

                    {/* Dense Engineering Rows */}
                    <div className="divide-y divide-[var(--border-hairline)]">
                      {group.items.map((p) => {
                        const active = p.id === currentModelId;
                        const flatIdx = selectableItems.findIndex(
                          (it) => it.kind === 'preset' && it.preset.id === p.id
                        );
                        const isFocused = flatIdx >= 0 && flatIdx === cursorIndex;
                        return (
                          <button
                            key={p.id}
                            ref={(el) => {
                              rowRefs.current[`preset:${p.id}`] = el;
                            }}
                            type="button"
                            data-testid={`preset-${p.id}`}
                            onClick={() => triggerSelect(p.id, false, 'main')}
                            title={p.description}
                            className={`w-full px-3 py-2.5 grid grid-cols-12 gap-2 items-center text-left transition-colors group ${
                              active
                                ? 'bg-[var(--accent-amber-soft)]'
                                : isFocused
                                ? 'bg-[var(--accent-blue-soft)]'
                                : 'bg-[var(--bg-surface)] hover:bg-[var(--bg-chrome)]'
                            }`}
                          >
                            {/* Name + Repo / Desc */}
                            <div className="col-span-12 md:col-span-5 min-w-0 pr-2">
                              <div className="flex items-center gap-1.5 min-w-0">
                                <span className="font-display font-semibold text-[13px] text-[var(--ink-primary)] truncate">
                                  {p.display_name}
                                </span>
                                {p.cached && (
                                  <span
                                    className="inline-flex items-center gap-0.5 text-[9.5px] font-mono-code px-1 py-[1px] rounded bg-[var(--fam-linear-fill)] text-[var(--accent-teal)] shrink-0"
                                    title="Cached on disk — loads instantly"
                                  >
                                    <Zap className="w-2.5 h-2.5" />
                                    cached
                                  </span>
                                )}
                                {active && (
                                  <span className="text-[9.5px] font-mono-code px-1 py-[1px] rounded bg-[var(--lit-fill)] text-[var(--accent-amber)] shrink-0">
                                    active
                                  </span>
                                )}
                              </div>
                              <div className="text-[11px] text-[var(--ink-muted)] truncate mt-0.5">
                                {p.description}
                              </div>
                            </div>

                            {/* Params (Total / Active) */}
                            <div className="col-span-4 md:col-span-2 font-mono-code text-[11.5px] min-w-0">
                              <span className="font-semibold text-[var(--ink-primary)]">
                                {p.total_params_label || p.approx_params}
                              </span>
                              {p.active_params_label && (
                                <span className="text-[var(--ink-muted)]">
                                  {' '}
                                  / {p.active_params_label}
                                </span>
                              )}
                            </div>

                            {/* Precision */}
                            <div className="col-span-3 md:col-span-1 min-w-0">
                              <span
                                className={`inline-block font-mono-code text-[10px] font-medium px-1.5 py-0.5 rounded border truncate max-w-full ${precisionBadgeClass(
                                  p.precision
                                )}`}
                                title={p.precision}
                              >
                                {p.precision}
                              </span>
                            </div>

                            {/* Attention / Mixer */}
                            <div className="col-span-5 md:col-span-2 font-mono-code text-[11px] text-[var(--ink-secondary)] truncate">
                              {p.attention_kind}
                            </div>

                            {/* Routing / FFN */}
                            <div className="col-span-12 md:col-span-2 font-mono-code text-[11px] text-[var(--ink-secondary)] truncate hidden md:block">
                              {p.routing_summary}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
};
