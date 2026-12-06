import React, { useEffect, useState } from 'react';
import { FolderOpen, Globe, Search, ShieldCheck, X } from 'lucide-react';
import type { HubSearchHit, PresetSummary } from '../types/ir';

interface ModelPickerProps {
  open: boolean;
  presets: PresetSummary[];
  currentModelId: string | null;
  onClose: () => void;
  onSelectModel: (target: string, fetchSafetensors: boolean) => void;
}

export const ModelPicker: React.FC<ModelPickerProps> = ({
  open,
  presets,
  currentModelId,
  onClose,
  onSelectModel,
}) => {
  const [query, setQuery] = useState('');
  const [hubHits, setHubHits] = useState<HubSearchHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [fetchSafetensors, setFetchSafetensors] = useState(true);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  useEffect(() => {
    const q = query.trim();
    if (q.length < 3 || q.startsWith('/') || q.startsWith('~') || q.startsWith('.')) {
      setHubHits([]);
      return;
    }
    const timer = setTimeout(async () => {
      setSearching(true);
      try {
        const res = await fetch(`/api/hub/search?q=${encodeURIComponent(q)}&limit=8`);
        if (res.ok) {
          const data: HubSearchHit[] = await res.json();
          setHubHits(data);
        }
      } catch {
        setHubHits([]);
      } finally {
        setSearching(false);
      }
    }, 280);
    return () => clearTimeout(timer);
  }, [query]);

  if (!open) return null;

  const submitDirect = (e: React.FormEvent) => {
    e.preventDefault();
    const val = query.trim();
    if (!val) return;
    onSelectModel(val, fetchSafetensors);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/30 backdrop-blur-[1px] flex items-start justify-center pt-14 px-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl bg-[var(--bg-surface)] rounded-xl border border-[var(--border-strong)] shadow-2xl overflow-hidden flex flex-col max-h-[82vh]"
        onClick={(e) => e.stopPropagation()}
        data-testid="model-picker-modal"
      >
        {/* Header + Direct Input */}
        <div className="p-4 border-b border-[var(--border-hairline)] bg-[var(--bg-chrome)]">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="font-display font-semibold text-base text-[var(--ink-primary)]">
                Load Hugging Face Model
              </h2>
              <p className="text-xs text-[var(--ink-muted)] mt-0.5 flex items-center gap-1.5">
                <ShieldCheck className="w-3.5 h-3.5 text-[#0f766e]" />
                Zero weight downloads — reads only config.json, modeling_*.py, and safetensors headers.
              </p>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="p-1 rounded-md text-[var(--ink-muted)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
              aria-label="Close"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <form onSubmit={submitDirect} className="flex items-center gap-2">
            <div className="relative flex-1">
              <Search className="w-4 h-4 text-[var(--ink-muted)] absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Enter HF repo_id (e.g. Qwen/Qwen3-30B-A3B), local path, or search Hub…"
                className="w-full pl-9 pr-3 py-2 text-sm bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-strong)] rounded-lg focus:outline-none focus:border-[var(--accent-blue)] font-mono-code"
              />
            </div>
            <button
              type="submit"
              disabled={!query.trim()}
              className="px-4 py-2 rounded-lg bg-[var(--accent)] text-[var(--accent-fg)] text-sm font-medium hover:opacity-90 disabled:opacity-40 transition-opacity"
            >
              Trace
            </button>
          </form>

          <div className="flex items-center justify-between mt-2 text-[11.5px] text-[var(--ink-muted)]">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={fetchSafetensors}
                onChange={(e) => setFetchSafetensors(e.target.checked)}
                className="rounded border-gray-300"
              />
              <span>Probe safetensors headers (checkpoint dtypes & shards via HTTP Range)</span>
            </label>
            <span className="inline-flex items-center gap-1">
              <FolderOpen className="w-3.5 h-3.5" /> Local directories supported
            </span>
          </div>
        </div>

        {/* Body */}
        <div className="overflow-y-auto p-4 space-y-5">
          {/* Hub Search Hits */}
          {(searching || hubHits.length > 0) && (
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-2 flex items-center gap-1.5">
                <Globe className="w-3.5 h-3.5" />
                Hugging Face Hub Matches {searching && '…'}
              </div>
              <div className="divide-y divide-[var(--border-hairline)] border border-[var(--border-hairline)] rounded-lg overflow-hidden">
                {hubHits.map((hit) => (
                  <button
                    key={hit.id}
                    type="button"
                    onClick={() => {
                      onSelectModel(hit.id, fetchSafetensors);
                      onClose();
                    }}
                    className="w-full px-3 py-2 bg-[var(--bg-surface)] hover:bg-[var(--bg-subtle)] flex items-center justify-between text-left transition-colors"
                  >
                    <span className="font-mono-code text-xs font-medium text-[var(--ink-primary)]">
                      {hit.id}
                    </span>
                    <span className="text-[11px] font-mono-code text-[var(--ink-muted)] flex items-center gap-2">
                      {hit.pipeline_tag && (
                        <span className="px-1.5 py-0.5 rounded bg-[var(--bg-subtle)]">
                          {hit.pipeline_tag}
                        </span>
                      )}
                      <span>{hit.downloads.toLocaleString()} dl</span>
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Built-in Offline Architecture Presets */}
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-2.5">
              Instant Offline Architecture Presets (transformers 5.26)
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              {presets.map((p) => {
                const active = p.id === currentModelId;
                return (
                  <button
                    key={p.id}
                    type="button"
                    data-testid={`preset-${p.id}`}
                    onClick={() => {
                      onSelectModel(p.id, false);
                      onClose();
                    }}
                    className={`p-3 rounded-lg border text-left transition-all ${
                      active
                        ? 'border-[var(--lit-stroke)] bg-[var(--accent-amber-soft)]'
                        : 'border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-chrome)]'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-display font-semibold text-[13.5px] text-[var(--ink-primary)] leading-tight">
                        {p.display_name}
                      </span>
                      <span className="font-mono-code text-[11px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
                        {p.approx_params}
                      </span>
                    </div>
                    <p className="text-[11.5px] text-[var(--ink-secondary)] mt-1 leading-snug">
                      {p.description}
                    </p>
                    <div className="flex flex-wrap gap-1 mt-2">
                      {p.highlights.map((h) => (
                        <span
                          key={h}
                          className="text-[10.5px] font-mono-code px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)]"
                        >
                          {h}
                        </span>
                      ))}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
