import React, { useEffect } from 'react';
import type { PresetSummary, RecentModelSummary } from '../types/ir';
import { ModelCatalog } from './ModelCatalog';

interface ModelPickerProps {
  open: boolean;
  presets: PresetSummary[];
  recent: RecentModelSummary[];
  transformersVersion: string;
  currentModelId: string | null;
  onClose: () => void;
  onSelectModel: (target: string, fetchSafetensors: boolean, revision?: string) => void;
  onRemoveCachedModel?: (target: string, revision?: string) => void | Promise<void>;
  onClearCache?: () => void | Promise<void>;
}

export const ModelPicker: React.FC<ModelPickerProps> = ({
  open,
  presets,
  recent,
  transformersVersion,
  currentModelId,
  onClose,
  onSelectModel,
  onRemoveCachedModel,
  onClearCache,
}) => {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[1.5px] flex items-start justify-center pt-10 px-4"
      onClick={onClose}
    >
      <div className="w-full max-w-5xl" onClick={(e) => e.stopPropagation()}>
        <ModelCatalog
          mode="modal"
          presets={presets}
          recent={recent}
          transformersVersion={transformersVersion}
          currentModelId={currentModelId}
          onSelectModel={onSelectModel}
          onRemoveCachedModel={onRemoveCachedModel}
          onClearCache={onClearCache}
          onClose={onClose}
        />
      </div>
    </div>
  );
};
