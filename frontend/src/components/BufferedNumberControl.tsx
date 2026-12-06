import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown } from 'lucide-react';

export const BATCH_PRESETS: { label: string; value: number }[] = [
  { label: '1', value: 1 },
  { label: '4', value: 4 },
  { label: '8', value: 8 },
  { label: '16', value: 16 },
  { label: '32', value: 32 },
  { label: '64', value: 64 },
  { label: '128', value: 128 },
  { label: '256', value: 256 },
];

export const SEQ_PRESETS: { label: string; value: number }[] = [
  { label: '512', value: 512 },
  { label: '1K', value: 1024 },
  { label: '4K', value: 4096 },
  { label: '8K', value: 8192 },
  { label: '16K', value: 16384 },
  { label: '32K', value: 32768 },
  { label: '64K', value: 65536 },
  { label: '128K', value: 131072 },
  { label: '256K', value: 262144 },
  { label: '512K', value: 524288 },
  { label: '1M', value: 1048576 },
];

export const PREFIX_PRESETS: { label: string; value: number }[] = [
  { label: '0', value: 0 },
  { label: '1K', value: 1024 },
  { label: '4K', value: 4096 },
  { label: '16K', value: 16384 },
  { label: '32K', value: 32768 },
  { label: '128K', value: 131072 },
  { label: '256K', value: 262144 },
  { label: '512K', value: 524288 },
];

/**
 * Buffered numeric input with power-of-2 preset popover.
 * Avoids cursor/backspace fighting while typing custom values.
 */
export const BufferedNumberControl: React.FC<{
  label: string;
  title?: string;
  value: number;
  min: number;
  max: number;
  widthClass?: string;
  presets: { label: string; value: number }[];
  onCommit: (val: number) => void;
  testId?: string;
}> = ({
  label,
  title,
  value,
  min,
  max,
  widthClass = 'w-11',
  presets,
  onCommit,
  testId,
}) => {
  const [draft, setDraft] = useState(String(value));
  const [menuOpen, setMenuOpen] = useState(false);
  const [menuPos, setMenuPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const triggerRef = useRef<HTMLDivElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setDraft(String(value));
  }, [value]);

  useEffect(() => {
    if (!menuOpen) return;
    const onDocDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (menuRef.current?.contains(target) || triggerRef.current?.contains(target)) {
        return;
      }
      setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('mousedown', onDocDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDocDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [menuOpen]);

  const commitDraft = (raw: string) => {
    const parsed = parseInt(raw.trim(), 10);
    if (Number.isFinite(parsed)) {
      const clamped = Math.max(min, Math.min(max, parsed));
      onCommit(clamped);
      setDraft(String(clamped));
    } else {
      setDraft(String(value));
    }
  };

  const toggleMenu = () => {
    if (!menuOpen && triggerRef.current) {
      const rect = triggerRef.current.getBoundingClientRect();
      const menuW = 188;
      const clampedLeft = Math.max(8, Math.min(window.innerWidth - menuW - 8, rect.left));
      setMenuPos({ top: rect.bottom + 6, left: clampedLeft });
    }
    setMenuOpen((v) => !v);
  };

  return (
    <div ref={triggerRef} className="inline-flex items-center gap-0.5" title={title}>
      <label className="inline-flex items-center gap-1 text-[var(--ink-muted)]">
        <span className="text-[10.5px] font-medium">{label}</span>
        <input
          type="text"
          inputMode="numeric"
          data-testid={testId}
          value={draft}
          onChange={(e) => {
            const next = e.target.value.replace(/[^\d]/g, '');
            setDraft(next);
            const parsed = parseInt(next, 10);
            if (Number.isFinite(parsed) && parsed >= min && parsed <= max) {
              onCommit(parsed);
            }
          }}
          onBlur={() => commitDraft(draft)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              commitDraft(draft);
              (e.target as HTMLInputElement).blur();
            } else if (e.key === 'Escape') {
              setDraft(String(value));
              (e.target as HTMLInputElement).blur();
            }
          }}
          className={`${widthClass} text-right font-mono-code text-[11.5px] text-[var(--ink-primary)] bg-transparent focus:outline-none border-b border-transparent focus:border-[var(--accent-blue)]`}
        />
      </label>
      <button
        type="button"
        onClick={toggleMenu}
        className="p-0.5 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] transition-colors"
        aria-label={`Quick ${label} presets`}
        title={`Quick ${label} presets`}
      >
        <ChevronDown className="w-3 h-3" />
      </button>

      {menuOpen && (
        <div
          ref={menuRef}
          style={{ top: menuPos.top, left: menuPos.left }}
          className="fixed z-50 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-lg p-2 min-w-[184px]"
        >
          <div className="px-1 pb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
            {label} Presets
          </div>
          <div className="grid grid-cols-4 gap-1">
            {presets.map((p) => {
              const active = p.value === value;
              const disabled = p.value < min || p.value > max;
              return (
                <button
                  key={p.value}
                  type="button"
                  disabled={disabled}
                  onClick={() => {
                    onCommit(p.value);
                    setMenuOpen(false);
                  }}
                  className={`px-1.5 py-1 rounded text-[11px] font-mono-code transition-colors disabled:opacity-35 ${
                    active
                      ? 'bg-[var(--accent)] text-[var(--accent-fg)] font-semibold'
                      : 'bg-[var(--bg-chrome)] text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
