import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  Cpu,
  Database,
  Layers,
  Share2,
} from 'lucide-react';
import type {
  GraphEdge,
  GraphNode,
  ModelIR,
  ParameterInfo,
  SemanticFamily,
  SourceRef,
  TensorSpec,
  WhatIfState,
} from '../types/ir';
import {
  describeArithmeticIntensity,
  evalGemmM,
  evalModelFamilyBreakdown,
  evalModelTotals,
  evalNodeCost,
  evalShapeParts,
  evalTensorBytes,
  evalTopBottlenecks,
  formatArithmeticIntensity,
  formatBytes,
  formatCount,
  formatFlops,
  formatPct,
  getAncestorRepeatMultiplier,
  type EvaluatedNodeCost,
} from '../lib/metricsEval';
import { getAncestorIds } from '../lib/sourceSync';
import { copyToClipboard } from '../lib/clipboard';

interface InspectorDetailsProps {
  ir: ModelIR;
  node: GraphNode | null;
  edge: GraphEdge | null;
  whatIf: WhatIfState;
  callChain: SourceRef[];
  onSelectNode: (nodeId: string) => void;
  onClearSelection: () => void;
  onOpenCodeForNode: (nodeId: string) => void;
  onJumpToCodeRef: (ref: SourceRef) => void;
}

type BreakdownMetric = 'flops' | 'bytes' | 'params';

function familyStrokeVar(family: SemanticFamily): string {
  if (family === 'param') return 'var(--ink-muted)';
  return `var(--fam-${family}-stroke)`;
}

/* -------------------------------------------------------------------------- */
/* Shared Visual Primitives (Hairline-divided, zero nested-card soup)         */
/* -------------------------------------------------------------------------- */

const MemoryTrafficBar: React.FC<{
  weightReadBytes: number;
  kvBytes: number;
  stateBytes: number;
}> = ({ weightReadBytes, kvBytes, stateBytes }) => {
  const total = weightReadBytes + kvBytes + stateBytes;
  if (total <= 0) return null;
  const wPct = (weightReadBytes / total) * 100;
  const kvPct = (kvBytes / total) * 100;
  const stPct = (stateBytes / total) * 100;

  return (
    <div className="mt-1.5 space-y-1">
      <div className="h-1.5 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden flex">
        {wPct > 0 && (
          <div
            style={{ width: `${wPct}%`, background: 'var(--accent-teal)' }}
            title={`Weights: ${formatBytes(weightReadBytes)}`}
          />
        )}
        {kvPct > 0 && (
          <div
            style={{ width: `${kvPct}%`, background: 'var(--accent-purple)' }}
            title={`KV Cache: ${formatBytes(kvBytes)}`}
          />
        )}
        {stPct > 0 && (
          <div
            style={{ width: `${stPct}%`, background: 'var(--accent-cyan)' }}
            title={`SSM State: ${formatBytes(stateBytes)}`}
          />
        )}
      </div>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px] font-mono-code text-[var(--ink-muted)]">
        {weightReadBytes > 0 && (
          <span className="inline-flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--accent-teal)' }} />
            W {formatBytes(weightReadBytes)}
          </span>
        )}
        {kvBytes > 0 && (
          <span className="inline-flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--accent-purple)' }} />
            KV {formatBytes(kvBytes)}
          </span>
        )}
        {stateBytes > 0 && (
          <span className="inline-flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--accent-cyan)' }} />
            SSM {formatBytes(stateBytes)}
          </span>
        )}
      </div>
    </div>
  );
};

const ArithmeticIntensityStrip: React.FC<{ ai: number; activationBytes?: number }> = ({
  ai,
  activationBytes,
}) => {
  const { pct, regime, tone } = describeArithmeticIntensity(ai);
  const markerColor =
    tone === 'bw'
      ? 'var(--accent-amber)'
      : tone === 'mid'
      ? 'var(--accent-blue)'
      : 'var(--accent-teal)';

  return (
    <div
      className="px-4 py-2.5 bg-[var(--bg-surface)]"
      title={`HW-independent Arithmetic Intensity = Step FLOPs / (Weight Read + KV + State Bytes)${
        activationBytes ? ` · Output activation: ${formatBytes(activationBytes)}` : ''
      }`}
    >
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[11px] font-medium text-[var(--ink-secondary)]">
          Arithmetic Intensity
        </span>
        <div className="flex items-baseline gap-2">
          <span
            className="text-[10.5px] font-medium"
            style={{ color: ai > 0 ? markerColor : 'var(--ink-muted)' }}
          >
            {regime}
          </span>
          <span className="font-mono-code text-[13px] font-semibold text-[var(--ink-primary)]">
            {formatArithmeticIntensity(ai)}
          </span>
        </div>
      </div>

      {ai > 0 && (
        <div className="mt-2">
          <div className="relative h-1.5 w-full rounded-full bg-[var(--bg-subtle)]">
            <div
              className="absolute inset-y-0 left-0 rounded-full transition-all duration-200"
              style={{ width: `${Math.max(3, pct)}%`, background: markerColor, opacity: 0.75 }}
            />
            <div
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-full border-2 border-[var(--bg-surface)] transition-all duration-200"
              style={{ left: `${Math.max(2, Math.min(98, pct))}%`, background: markerColor }}
            />
          </div>
          <div className="flex items-center justify-between mt-1 text-[9.5px] font-mono-code text-[var(--ink-muted)]">
            <span>0.5</span>
            <span>10</span>
            <span>100</span>
            <span>2K F/B</span>
          </div>
        </div>
      )}
    </div>
  );
};

const TelemetryHeroGrid: React.FC<{
  cost: EvaluatedNodeCost;
  modelTotals?: EvaluatedNodeCost | null;
  ancestorMult?: number;
  whatIf: WhatIfState;
  kvWindowSize?: number | null;
}> = ({ cost, modelTotals, ancestorMult = 1, whatIf, kvWindowSize }) => {
  const aggFlops = cost.flops * ancestorMult;
  const aggMem = cost.totalMemoryBytes * ancestorMult;
  const kvOrState = cost.kvBytes + cost.stateBytes;
  const showStateCard = kvOrState > 0;
  const linearShare = cost.flops > 0 ? Math.round((cost.linearFlops / cost.flops) * 100) : 0;
  const attnShare = cost.flops > 0 ? 100 - linearShare : 0;

  return (
    <div className="divide-y divide-[var(--border-hairline)]">
      <div className="grid grid-cols-2 divide-x divide-[var(--border-hairline)] bg-[var(--bg-surface)]">
        {/* Step FLOPs */}
        <div
          className="px-4 py-3 min-w-0"
          title={`Linear: ${formatFlops(cost.linearFlops)} · Attention: ${formatFlops(cost.attentionFlops)}${
            ancestorMult > 1 ? ` · ×${ancestorMult} total: ${formatFlops(aggFlops)}` : ''
          }`}
        >
          <div className="flex items-center justify-between gap-1">
            <span className="text-[11px] font-medium text-[var(--ink-muted)] truncate">
              {whatIf.execMode === 'decode' ? 'Decode FLOPs' : 'Prefill FLOPs'}
            </span>
            {modelTotals && modelTotals.flops > 0 && aggFlops > 0 && (
              <span className="font-mono-code text-[10px] px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
                {formatPct(aggFlops, modelTotals.flops)}
                {ancestorMult > 1 ? ` · ×${ancestorMult}` : ''}
              </span>
            )}
          </div>
          <div className="font-mono-code text-[15px] font-semibold text-[var(--ink-primary)] mt-1 truncate">
            {cost.flops > 0 ? formatFlops(cost.flops) : '—'}
          </div>
          <div className="text-[10.5px] font-mono-code text-[var(--ink-muted)] mt-0.5 truncate">
            {cost.linearFlops > 0 && cost.attentionFlops > 0
              ? `Lin ${linearShare}% · Attn ${attnShare}%`
              : ancestorMult > 1 && cost.flops > 0
              ? `×${ancestorMult} = ${formatFlops(aggFlops)}`
              : cost.attentionFlops > 0
              ? 'Attention score + V'
              : cost.linearFlops > 0
              ? 'GEMM / Linear'
              : 'Non-compute op'}
          </div>
        </div>

        {/* Memory Traffic */}
        <div
          className="px-4 py-3 min-w-0"
          title={`Weight read: ${formatBytes(cost.weightReadBytes)} · KV: ${formatBytes(
            cost.kvBytes
          )} · SSM State: ${formatBytes(cost.stateBytes)}${
            ancestorMult > 1 ? ` · ×${ancestorMult} total: ${formatBytes(aggMem)}` : ''
          }`}
        >
          <div className="flex items-center justify-between gap-1">
            <span className="text-[11px] font-medium text-[var(--ink-muted)] truncate">
              Memory Traffic
            </span>
            {modelTotals && modelTotals.totalMemoryBytes > 0 && aggMem > 0 && (
              <span className="font-mono-code text-[10px] px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
                {formatPct(aggMem, modelTotals.totalMemoryBytes)}
                {ancestorMult > 1 ? ` · ×${ancestorMult}` : ''}
              </span>
            )}
          </div>
          <div className="font-mono-code text-[15px] font-semibold text-[var(--ink-primary)] mt-1 truncate">
            {cost.totalMemoryBytes > 0 ? formatBytes(cost.totalMemoryBytes) : '—'}
          </div>
          <MemoryTrafficBar
            weightReadBytes={cost.weightReadBytes}
            kvBytes={cost.kvBytes}
            stateBytes={cost.stateBytes}
          />
        </div>
      </div>

      <div className="grid grid-cols-2 divide-x divide-[var(--border-hairline)] bg-[var(--bg-surface)]">
        {/* Parameters & Owned Storage */}
        <div className="px-4 py-2.5 min-w-0">
          <div className="text-[11px] font-medium text-[var(--ink-muted)]">Parameters</div>
          <div className="font-mono-code text-[13.5px] font-semibold text-[var(--ink-primary)] mt-0.5 flex items-baseline gap-1.5 flex-wrap">
            <span>{cost.totalParams > 0 ? formatCount(cost.totalParams) : '—'}</span>
            {cost.activeParams < cost.totalParams * 0.95 && cost.activeParams > 0 && (
              <span
                className="text-[10.5px] font-medium"
                style={{ color: 'var(--accent-amber)' }}
              >
                {formatCount(cost.activeParams)} act
              </span>
            )}
          </div>
          <div className="text-[10.5px] font-mono-code text-[var(--ink-muted)] mt-0.5 truncate">
            {cost.ownedWeightBytes > 0
              ? `Storage ${formatBytes(cost.ownedWeightBytes)}`
              : 'Stateless / no weights'}
          </div>
        </div>

        {/* KV / SSM State or Output Activations */}
        <div className="px-4 py-2.5 min-w-0">
          <div className="flex items-center justify-between gap-1">
            <span className="text-[11px] font-medium text-[var(--ink-muted)] truncate">
              {showStateCard
                ? cost.stateBytes > 0 && cost.kvBytes === 0
                  ? 'SSM Recurrent State'
                  : 'KV / State Traffic'
                : 'Output Activations'}
            </span>
            {kvWindowSize && cost.kvBytes > 0 && (
              <span className="font-mono-code text-[10px] px-1 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
                win {kvWindowSize}
              </span>
            )}
          </div>
          <div className="font-mono-code text-[13.5px] font-semibold text-[var(--ink-primary)] mt-0.5 truncate">
            {showStateCard
              ? formatBytes(kvOrState)
              : cost.activationBytes > 0
              ? formatBytes(cost.activationBytes)
              : '—'}
          </div>
          <div className="text-[10.5px] font-mono-code text-[var(--ink-muted)] mt-0.5 truncate">
            {showStateCard
              ? cost.activationBytes > 0
                ? `Out act ${formatBytes(cost.activationBytes)}`
                : whatIf.execMode === 'decode'
                ? `KV len ${whatIf.kvLen.toLocaleString()}`
                : `Seq len ${whatIf.seqLen.toLocaleString()}`
              : `${whatIf.execMode === 'decode' ? 'S=1' : `S=${whatIf.seqLen}`} · B=${whatIf.batchSize}`}
          </div>
        </div>
      </div>

      <ArithmeticIntensityStrip ai={cost.arithmeticIntensity} activationBytes={cost.activationBytes} />
    </div>
  );
};

const ParameterRow: React.FC<{ param: ParameterInfo }> = ({ param }) => {
  const [expanded, setExpanded] = useState(false);
  const isPacked = param.pack_factor > 1 || param.aux_bytes > 0;
  const hasAux = param.aux_tensors && param.aux_tensors.length > 0;
  const leafName = param.name.split('.').slice(-2).join('.');
  const effBits =
    param.effective_bits_per_elem % 1 === 0
      ? `${param.effective_bits_per_elem}`
      : param.effective_bits_per_elem.toFixed(2);

  return (
    <div className="py-2 px-4">
      <div className="flex items-baseline justify-between gap-2">
        <div className="flex items-center gap-1 min-w-0">
          {hasAux ? (
            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              className="p-0.5 -ml-1 rounded hover:bg-[var(--bg-subtle)] text-[var(--ink-muted)] shrink-0"
              aria-label={expanded ? 'Hide auxiliary quantization tensors' : 'Show auxiliary quantization tensors'}
            >
              {expanded ? (
                <ChevronDown className="w-3 h-3" />
              ) : (
                <ChevronRight className="w-3 h-3" />
              )}
            </button>
          ) : null}
          <span
            className="font-mono-code text-[11.5px] font-medium text-[var(--ink-primary)] truncate"
            title={param.name}
          >
            {leafName}
          </span>
        </div>
        <div className="font-mono-code text-[11.5px] text-[var(--ink-primary)] shrink-0">
          <span className="font-semibold">{formatBytes(param.total_bytes)}</span>
          <span className="text-[var(--ink-muted)] text-[10.5px] ml-1.5">{effBits} b/w</span>
        </div>
      </div>

      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 font-mono-code text-[10.5px] text-[var(--ink-secondary)]">
        <span>
          [{param.shape.join('×')}]{' '}
          <span className="text-[var(--ink-primary)] font-medium">{param.logical_dtype}</span>
        </span>
        {isPacked ? (
          <span className="text-[var(--ink-muted)]">
            → [{param.storage_shape.join('×')}] {param.storage_dtype}
            {param.pack_factor > 1 ? ` (${param.pack_factor}×)` : ''}
            {param.group_size ? ` g${param.group_size}` : ''}
            {param.aux_bytes > 0 ? ` +${formatBytes(param.aux_bytes)} aux` : ''}
          </span>
        ) : (
          <span className="text-[var(--ink-muted)]">unpacked</span>
        )}
        {param.tied_to ? (
          <span
            className="px-1.5 py-[1px] rounded bg-[var(--accent-blue-soft)] text-[10px]"
            style={{ color: 'var(--accent-blue)' }}
            title={`Weight tied to ${param.tied_to}`}
          >
            tied → {param.tied_to.split('.').slice(-2).join('.')}
          </span>
        ) : param.shard ? (
          <span
            className="px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-muted)] text-[10px] truncate max-w-[160px]"
            title={param.shard}
          >
            {param.shard}
          </span>
        ) : null}
      </div>

      {expanded && hasAux && (
        <div className="mt-2 pl-3 border-l border-[var(--border-strong)] space-y-1">
          {param.aux_tensors.map((aux) => (
            <div
              key={aux.name}
              className="flex items-center justify-between gap-2 font-mono-code text-[10px] text-[var(--ink-secondary)]"
            >
              <span className="truncate" title={aux.name}>
                <span className="px-1 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-muted)] mr-1.5">
                  {aux.role}
                </span>
                [{aux.shape.join('×')}] {aux.dtype}
              </span>
              <span className="text-[var(--ink-muted)] shrink-0">{formatBytes(aux.byte_size)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

const TensorListRow: React.FC<{
  tensor: TensorSpec;
  portName?: string | null;
  direction: 'in' | 'out';
  whatIf: WhatIfState;
}> = ({ tensor, portName, direction, whatIf }) => {
  const { names, nums, hasSym } = evalShapeParts(tensor.shape, tensor.sym_shape, whatIf);
  const { bytes } = evalTensorBytes(tensor.shape, tensor.sym_shape, tensor.dtype, whatIf);
  const lbl = portName || tensor.name || (direction === 'in' ? 'input' : 'output');
  const isControl = direction === 'in' && tensor.role === 'control';
  const badgeText = isControl ? 'CTRL' : direction === 'in' ? 'IN' : 'OUT';
  const badgeStyle = isControl
    ? { background: 'var(--bg-subtle)', color: 'var(--ink-muted)' }
    : direction === 'in'
    ? { background: 'var(--accent-blue-soft)', color: 'var(--accent-blue)' }
    : { background: 'var(--fam-output-fill)', color: 'var(--accent-teal)' };

  return (
    <div className="py-1.5 px-4 flex flex-col gap-0.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <span
            className="text-[9.5px] font-mono-code font-semibold px-1 py-[1px] rounded shrink-0"
            style={badgeStyle}
          >
            {badgeText}
          </span>
          <span className="font-mono-code text-[11.5px] font-medium text-[var(--ink-primary)] truncate">
            {lbl}
          </span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0 font-mono-code text-[10.5px]">
          <span className="px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)]">
            {tensor.dtype}
          </span>
          {bytes > 0 && <span className="text-[var(--ink-muted)]">{formatBytes(bytes)}</span>}
        </div>
      </div>
      <div className="font-mono-code text-[11px] text-[var(--ink-secondary)] pl-7 break-all">
        {hasSym ? (
          <>
            <span>({names.join(', ')})</span>
            <span className="text-[var(--ink-muted)] mx-1.5">=</span>
            <span className="text-[var(--ink-primary)]">({nums.join(', ')})</span>
          </>
        ) : (
          <span className="text-[var(--ink-primary)]">({nums.join(', ')})</span>
        )}
      </div>
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* Main InspectorDetails Component                                            */
/* -------------------------------------------------------------------------- */

export const InspectorDetails: React.FC<InspectorDetailsProps> = ({
  ir,
  node,
  edge,
  whatIf,
  callChain,
  onSelectNode,
  onClearSelection,
  onOpenCodeForNode,
  onJumpToCodeRef,
}) => {
  const [breakdownMetric, setBreakdownMetric] = useState<BreakdownMetric>('flops');
  const [showAllIO, setShowAllIO] = useState(false);
  const [copiedPath, setCopiedPath] = useState(false);

  useEffect(() => {
    setShowAllIO(false);
    setCopiedPath(false);
  }, [node?.id]);

  const nodesById = useMemo(() => new Map(ir.nodes.map((n) => [n.id, n])), [ir.nodes]);
  const modelTotals = useMemo(() => evalModelTotals(ir, whatIf), [ir, whatIf]);

  const familyBreakdown = useMemo(
    () => (node || edge ? [] : evalModelFamilyBreakdown(ir, whatIf)),
    [ir, whatIf, node, edge]
  );

  const topBottlenecks = useMemo(
    () => (node || edge ? [] : evalTopBottlenecks(ir, whatIf, breakdownMetric, 6)),
    [ir, whatIf, node, edge, breakdownMetric]
  );

  const handleCopyPath = async (text: string) => {
    const ok = await copyToClipboard(text);
    if (ok) {
      setCopiedPath(true);
      setTimeout(() => setCopiedPath(false), 1400);
    }
  };

  /* ------------------------------------------------------------------------ */
  /* STATE 3: Edge / Activation Tensor Selected                               */
  /* ------------------------------------------------------------------------ */
  if (edge && !node) {
    const srcNode = nodesById.get(edge.source);
    const dstNode = nodesById.get(edge.target);
    const { names, nums, hasSym } = evalShapeParts(edge.shape, edge.sym_shape, whatIf);
    const { numel, bytes } = evalTensorBytes(edge.shape, edge.sym_shape, edge.dtype, whatIf);

    return (
      <div className="h-full overflow-y-auto bg-[var(--bg-surface)]" data-testid="inspector-drawer">
        {/* Sticky Entity Header */}
        <div className="sticky top-0 z-10 px-4 py-3 bg-[var(--bg-surface)] border-b border-[var(--border-hairline)]">
          <div className="flex items-center gap-1 text-[11px] text-[var(--ink-muted)] mb-1">
            <button
              type="button"
              onClick={onClearSelection}
              className="hover:text-[var(--ink-primary)] transition-colors"
            >
              Model
            </button>
            <ChevronRight className="w-3 h-3 shrink-0" />
            <span className="text-[var(--ink-secondary)]">Activation Edge</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <Share2 className="w-4 h-4 shrink-0" style={{ color: 'var(--accent-blue)' }} />
              <h2 className="font-display font-semibold text-[15px] text-[var(--ink-primary)] truncate">
                {edge.arg_name || 'Activation Tensor'}
              </h2>
            </div>
            <span className="font-mono-code text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
              {edge.kind}
            </span>
          </div>
        </div>

        <div className="divide-y divide-[var(--border-hairline)]">
          {/* Producer -> Consumer Hop */}
          <div className="px-4 py-3">
            <div className="text-[11px] font-medium text-[var(--ink-muted)] mb-2">Dataflow Hop</div>
            <div className="flex flex-col items-stretch gap-1.5 font-mono-code text-[11.5px]">
              <button
                type="button"
                onClick={() => srcNode && onSelectNode(srcNode.id)}
                className="w-full px-3 py-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:bg-[var(--bg-hover)] text-left flex items-center justify-between gap-2 transition-colors"
              >
                <span className="truncate text-[var(--ink-primary)] font-medium">
                  {srcNode?.label || edge.source}
                  {edge.source_port ? ` [${edge.source_port}]` : ''}
                </span>
                <ArrowUpRight className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" />
              </button>
              <div className="flex justify-center">
                <ArrowDown className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
              </div>
              <button
                type="button"
                onClick={() => dstNode && onSelectNode(dstNode.id)}
                className="w-full px-3 py-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:bg-[var(--bg-hover)] text-left flex items-center justify-between gap-2 transition-colors"
              >
                <span className="truncate text-[var(--ink-primary)] font-medium">
                  {dstNode?.label || edge.target}
                  {edge.target_port ? ` [${edge.target_port}]` : ''}
                </span>
                <ArrowUpRight className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" />
              </button>
            </div>
          </div>

          {/* Shape */}
          <div className="px-4 py-3">
            <div className="text-[11px] font-medium text-[var(--ink-muted)]">
              Tensor Shape ({whatIf.execMode})
            </div>
            <div className="font-mono-code text-[13px] font-semibold text-[var(--ink-primary)] mt-1 break-all">
              {nums.length > 0 ? `(${nums.join(', ')})` : '—'}
            </div>
            {hasSym && (
              <div className="font-mono-code text-[11px] text-[var(--ink-muted)] mt-0.5">
                Symbolic: ({names.join(', ')})
              </div>
            )}
          </div>

          {/* Dtype + Footprint */}
          <div className="grid grid-cols-2 divide-x divide-[var(--border-hairline)]">
            <div className="px-4 py-3">
              <div className="text-[11px] font-medium text-[var(--ink-muted)]">Dtype</div>
              <div className="font-mono-code text-[13.5px] font-semibold text-[var(--ink-primary)] mt-1">
                {edge.dtype || '—'}
              </div>
            </div>
            <div className="px-4 py-3">
              <div className="text-[11px] font-medium text-[var(--ink-muted)]">Activation Size</div>
              <div className="font-mono-code text-[13.5px] font-semibold text-[var(--ink-primary)] mt-1">
                {bytes > 0 ? formatBytes(bytes) : '—'}
              </div>
              {numel > 0 && (
                <div className="font-mono-code text-[10.5px] text-[var(--ink-muted)] mt-0.5">
                  {formatCount(numel)} elements
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  }

  /* ------------------------------------------------------------------------ */
  /* STATE 2: Node Selected (Operator / Block Details)                        */
  /* ------------------------------------------------------------------------ */
  if (node) {
    const cost = evalNodeCost(node, whatIf);
    const ancestorIds = getAncestorIds(nodesById, node.id);
    const ancestorMult = getAncestorRepeatMultiplier(nodesById, node.id);

    const directChildren = ir.nodes
      .filter((n) => n.parent_id === node.id && !n.is_plumbing && n.kind !== 'io' && n.kind !== 'param')
      .map((child) => ({ child, cost: evalNodeCost(child, whatIf) }))
      .filter((entry) => entry.cost.flops > 0 || entry.cost.totalMemoryBytes > 0 || entry.cost.totalParams > 0);

    const childTotals = directChildren.reduce(
      (acc, e) => ({
        flops: acc.flops + e.cost.flops,
        bytes: acc.bytes + e.cost.totalMemoryBytes,
        params: acc.params + e.cost.totalParams,
      }),
      { flops: 0, bytes: 0, params: 0 }
    );

    const sortedChildren = [...directChildren].sort((a, b) => {
      if (breakdownMetric === 'bytes') return b.cost.totalMemoryBytes - a.cost.totalMemoryBytes;
      if (breakdownMetric === 'params') return b.cost.totalParams - a.cost.totalParams;
      return b.cost.flops - a.cost.flops;
    });

    const visibleInputs = showAllIO ? node.inputs : node.inputs.slice(0, 6);
    const visibleOutputs = showAllIO ? node.outputs : node.outputs.slice(0, 6);
    const hiddenIOCount =
      Math.max(0, node.inputs.length - visibleInputs.length) +
      Math.max(0, node.outputs.length - visibleOutputs.length);

    return (
      <div className="h-full overflow-y-auto bg-[var(--bg-surface)]" data-testid="inspector-drawer">
        {/* Sticky 2-Line Context Header */}
        <div className="sticky top-0 z-10 px-4 py-2.5 bg-[var(--bg-surface)] border-b border-[var(--border-hairline)]">
          {/* Line 1: Clickable Hierarchy Breadcrumb */}
          <div className="flex items-center gap-1 text-[11px] text-[var(--ink-muted)] overflow-x-auto whitespace-nowrap pb-0.5">
            <button
              type="button"
              onClick={onClearSelection}
              className="hover:text-[var(--ink-primary)] transition-colors shrink-0"
              title="Back to Model Overview"
            >
              Model
            </button>
            {ancestorIds.map((aid) => {
              const anc = nodesById.get(aid);
              if (!anc) return null;
              return (
                <React.Fragment key={aid}>
                  <ChevronRight className="w-3 h-3 shrink-0 opacity-60" />
                  <button
                    type="button"
                    onClick={() => onSelectNode(aid)}
                    className="hover:text-[var(--ink-primary)] transition-colors truncate max-w-[130px]"
                    title={anc.label}
                  >
                    {anc.label}
                    {anc.repeat_count > 1 ? ` ×${anc.repeat_count}` : ''}
                  </button>
                </React.Fragment>
              );
            })}
          </div>

          {/* Line 2: Entity Identity + View in Code Action */}
          <div className="flex items-center justify-between gap-2 mt-0.5">
            <div className="flex items-center gap-2 min-w-0">
              <span
                className="w-2.5 h-2.5 rounded-full shrink-0"
                style={{ background: familyStrokeVar(node.family) }}
              />
              <h2 className="font-display font-semibold text-[15px] text-[var(--ink-primary)] truncate">
                {node.label}
                {node.repeat_count > 1 ? ` ×${node.repeat_count}` : ''}
              </h2>
            </div>

            {node.source_refs.length > 0 && (
              <button
                type="button"
                onClick={() => onOpenCodeForNode(node.id)}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:bg-[var(--bg-hover)] text-[11px] font-medium text-[var(--ink-primary)] shrink-0 transition-colors"
                title="Switch right pane to synced HF source code (C)"
              >
                <Code2 className="w-3 h-3" />
                <span>Code</span>
              </button>
            )}
          </div>

          {/* Line 3: Class/Op badge + Copyable Module Path + Repeat Scope Pill */}
          <div className="flex items-center flex-wrap gap-1.5 mt-1.5">
            {(node.module_class || node.op_name) && (
              <span className="font-mono-code text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)]">
                {node.module_class || node.op_name}
              </span>
            )}
            {node.module_path && (
              <button
                type="button"
                onClick={() => handleCopyPath(node.module_path!)}
                className="inline-flex items-center gap-1 font-mono-code text-[10.5px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] truncate max-w-full transition-colors"
                title={`Copy module path: ${node.module_path}`}
              >
                <span className="truncate">{node.module_path}</span>
                {copiedPath ? (
                  <Check className="w-3 h-3 shrink-0" style={{ color: 'var(--accent-teal)' }} />
                ) : (
                  <Copy className="w-3 h-3 shrink-0 opacity-60" />
                )}
              </button>
            )}
            {node.repeat_count > 1 && (
              <span className="font-mono-code text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-blue-soft)] text-[var(--accent-blue)]">
                Totals include ×{node.repeat_count} layers
              </span>
            )}
            {ancestorMult > 1 && (
              <span
                className="font-mono-code text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-amber-soft)]"
                style={{ color: 'var(--accent-amber)' }}
                title={`Metrics below are per single layer; % badges reflect ×${ancestorMult} aggregate share of total model.`}
              >
                1 layer (×{ancestorMult} in model)
              </span>
            )}
          </div>
        </div>

        {/* Hairline-Divided Vertical Sections */}
        <div className="divide-y divide-[var(--border-hairline)]">
          {/* Tier 1: Performance & Memory Hero */}
          <TelemetryHeroGrid
            cost={cost}
            modelTotals={modelTotals}
            ancestorMult={ancestorMult}
            whatIf={whatIf}
            kvWindowSize={node.metrics.kv_window_size}
          />

          {/* Tier 2: Matrix / GEMM Geometry */}
          {node.metrics.gemm_shapes.length > 0 && (
            <section className="py-3">
              <div className="px-4 pb-2 flex items-center justify-between gap-2">
                <h3 className="text-[11.5px] font-semibold text-[var(--ink-primary)] flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
                  <span>Matrix Geometry</span>
                </h3>
                <span className="font-mono-code text-[10.5px] text-[var(--ink-muted)]">
                  {whatIf.execMode === 'decode'
                    ? `Decode · B=${whatIf.batchSize}, S=1`
                    : `Prefill · B=${whatIf.batchSize}, S=${whatIf.seqLen}`}
                </span>
              </div>

              <div className="divide-y divide-[var(--border-hairline)]">
                {node.metrics.gemm_shapes.map((g, idx) => {
                  const evalM = evalGemmM(g.m_expr, whatIf);
                  const isGemv = evalM === 1 && g.groups <= 1;
                  return (
                    <div key={`${g.name || g.op}-${idx}`} className="px-4 py-2">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 min-w-0 font-mono-code text-[11.5px]">
                          <span className="font-semibold text-[var(--ink-primary)] truncate">
                            {g.name || g.op}
                          </span>
                          {g.name && (
                            <span className="text-[10.5px] text-[var(--ink-muted)]">{g.op}</span>
                          )}
                          {g.groups > 1 && (
                            <span
                              className="text-[10px] px-1.5 py-[1px] rounded bg-[var(--accent-amber-soft)] shrink-0"
                              style={{ color: 'var(--accent-amber)' }}
                            >
                              G={g.groups}
                              {g.active_groups < g.groups ? ` top-${g.active_groups}` : ''}
                            </span>
                          )}
                          {isGemv && (
                            <span
                              className="text-[10px] px-1.5 py-[1px] rounded bg-[var(--accent-amber-soft)] shrink-0"
                              style={{ color: 'var(--accent-amber)' }}
                            >
                              GEMV
                            </span>
                          )}
                        </div>
                        {g.dtype && (
                          <span className="font-mono-code text-[10px] px-1.5 py-[1px] rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
                            {g.dtype}
                          </span>
                        )}
                      </div>

                      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono-code text-[11px] text-[var(--ink-secondary)]">
                        <span>
                          <span className="text-[var(--ink-muted)]">M=</span>
                          {g.m_expr}
                          {evalM != null && String(evalM) !== g.m_expr && (
                            <span className="text-[var(--ink-primary)] font-semibold ml-1">
                              ({evalM.toLocaleString()})
                            </span>
                          )}
                        </span>
                        <span className="text-[var(--ink-muted)]">×</span>
                        <span>
                          <span className="text-[var(--ink-muted)]">K=</span>
                          <span className="text-[var(--ink-primary)] font-medium">
                            {g.k.toLocaleString()}
                          </span>
                        </span>
                        <span className="text-[var(--ink-muted)]">×</span>
                        <span>
                          <span className="text-[var(--ink-muted)]">N=</span>
                          <span className="text-[var(--ink-primary)] font-medium">
                            {g.n.toLocaleString()}
                          </span>
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {/* Tier 3: Tensor Dataflow (Stacked Inputs -> Outputs) */}
          {(node.inputs.length > 0 || node.outputs.length > 0) && (
            <section className="py-3">
              <div className="px-4 pb-1.5 flex items-center justify-between gap-2">
                <h3 className="text-[11.5px] font-semibold text-[var(--ink-primary)]">
                  Tensor Dataflow
                </h3>
                <span className="font-mono-code text-[10.5px] text-[var(--ink-muted)]">
                  {node.inputs.length} in · {node.outputs.length} out
                </span>
              </div>
              <div className="divide-y divide-[var(--border-hairline)]">
                {visibleInputs.map((t, idx) => {
                  const port = node.input_ports.find((p) => p.tensor_id === t.tensor_id);
                  return (
                    <TensorListRow
                      key={`in-${t.tensor_id}-${idx}`}
                      tensor={t}
                      portName={port?.name}
                      direction="in"
                      whatIf={whatIf}
                    />
                  );
                })}
                {visibleOutputs.map((t, idx) => {
                  const port = node.output_ports.find((p) => p.tensor_id === t.tensor_id);
                  return (
                    <TensorListRow
                      key={`out-${t.tensor_id}-${idx}`}
                      tensor={t}
                      portName={port?.name}
                      direction="out"
                      whatIf={whatIf}
                    />
                  );
                })}
              </div>
              {(hiddenIOCount > 0 || showAllIO) && node.inputs.length + node.outputs.length > 12 && (
                <div className="px-4 pt-2">
                  <button
                    type="button"
                    onClick={() => setShowAllIO((v) => !v)}
                    className="text-[11px] font-medium hover:underline"
                    style={{ color: 'var(--accent-blue)' }}
                  >
                    {showAllIO ? 'Show fewer tensors' : `Show ${hiddenIOCount} more tensors`}
                  </button>
                </div>
              )}
            </section>
          )}

          {/* Tier 4: Parameters, Packing & Storage */}
          {node.parameters.length > 0 && (
            <section className="py-3">
              <div className="px-4 pb-1.5 flex items-center justify-between gap-2">
                <h3 className="text-[11.5px] font-semibold text-[var(--ink-primary)] flex items-center gap-1.5">
                  <Database className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
                  <span>Parameters & Packing ({node.parameters.length})</span>
                </h3>
                <span className="font-mono-code text-[10.5px] text-[var(--ink-muted)]">
                  {ir.model.checkpoint.available
                    ? `${ir.model.checkpoint.num_shards} shard${ir.model.checkpoint.num_shards === 1 ? '' : 's'}`
                    : ir.model.dtype_source}
                </span>
              </div>
              <div className="divide-y divide-[var(--border-hairline)]">
                {node.parameters.map((p) => (
                  <ParameterRow key={p.name} param={p} />
                ))}
              </div>
            </section>
          )}

          {/* Tier 5a: Sub-Block Breakdown (for Containers / Repeat Blocks) */}
          {sortedChildren.length > 0 && (
            <section className="py-3">
              <div className="px-4 pb-2 flex items-center justify-between gap-2">
                <h3 className="text-[11.5px] font-semibold text-[var(--ink-primary)] flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-[var(--ink-muted)]" />
                  <span>Sub-Block Breakdown</span>
                </h3>
                <div className="inline-flex rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] p-0.5 text-[10px] font-medium">
                  {(['flops', 'bytes', 'params'] as BreakdownMetric[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setBreakdownMetric(m)}
                      className={`px-1.5 py-0.5 rounded transition-colors ${
                        breakdownMetric === m
                          ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                          : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                      }`}
                    >
                      {m === 'flops' ? 'FLOPs' : m === 'bytes' ? 'Bytes' : 'Params'}
                    </button>
                  ))}
                </div>
              </div>

              <div className="divide-y divide-[var(--border-hairline)]">
                {sortedChildren.map(({ child, cost: c }) => {
                  const val =
                    breakdownMetric === 'bytes'
                      ? c.totalMemoryBytes
                      : breakdownMetric === 'params'
                      ? c.totalParams
                      : c.flops;
                  const denom =
                    breakdownMetric === 'bytes'
                      ? childTotals.bytes
                      : breakdownMetric === 'params'
                      ? childTotals.params
                      : childTotals.flops;
                  const pctNum = denom > 0 ? Math.min(100, (val / denom) * 100) : 0;
                  const valStr =
                    breakdownMetric === 'bytes'
                      ? formatBytes(val)
                      : breakdownMetric === 'params'
                      ? formatCount(val)
                      : formatFlops(val);

                  return (
                    <button
                      key={child.id}
                      type="button"
                      onClick={() => onSelectNode(child.id)}
                      className="w-full px-4 py-2 text-left hover:bg-[var(--bg-chrome)] transition-colors"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span
                            className="w-2 h-2 rounded-full shrink-0"
                            style={{ background: familyStrokeVar(child.family) }}
                          />
                          <span className="text-[12px] font-medium text-[var(--ink-primary)] truncate">
                            {child.label}
                            {child.repeat_count > 1 ? ` ×${child.repeat_count}` : ''}
                          </span>
                        </div>
                        <div className="font-mono-code text-[11px] text-[var(--ink-primary)] shrink-0">
                          <span>{val > 0 ? valStr : '—'}</span>
                          <span className="text-[var(--ink-muted)] text-[10px] ml-1.5">
                            {formatPct(val, denom)}
                          </span>
                        </div>
                      </div>
                      <div className="mt-1 h-1 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${pctNum}%`,
                            background: familyStrokeVar(child.family),
                          }}
                        />
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          )}

          {/* Tier 5b: Source Call Stack */}
          {callChain.length > 0 && (
            <section className="px-4 py-3">
              <div className="text-[11.5px] font-semibold text-[var(--ink-primary)] mb-2">
                Source Call Stack
              </div>
              <div className="flex flex-wrap items-center gap-1.5 font-mono-code text-[11px]">
                {callChain.map((ref, idx) => (
                  <React.Fragment key={`${ref.file}:${ref.start_line}:${idx}`}>
                    {idx > 0 && <ChevronRight className="w-3 h-3 text-[var(--ink-muted)] shrink-0" />}
                    <button
                      type="button"
                      onClick={() => onJumpToCodeRef(ref)}
                      className="px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] hover:bg-[var(--bg-hover)] text-[var(--ink-primary)] transition-colors"
                      title={`Open ${ref.file}:${ref.start_line}${ref.symbol ? ` (${ref.symbol})` : ''} in Code tab`}
                    >
                      {ref.file}:{ref.start_line}
                      {ref.symbol ? ` · ${ref.symbol}` : ''}
                    </button>
                  </React.Fragment>
                ))}
              </div>
            </section>
          )}
        </div>
      </div>
    );
  }

  /* ------------------------------------------------------------------------ */
  /* STATE 1: Nothing Selected -> Model Overview Dashboard                    */
  /* ------------------------------------------------------------------------ */
  const familyDenom = familyBreakdown.reduce((acc, f) => {
    if (breakdownMetric === 'bytes') return acc + f.totalMemoryBytes;
    if (breakdownMetric === 'params') return acc + f.totalParams;
    return acc + f.flops;
  }, 0);

  const sortedFamilies = [...familyBreakdown].sort((a, b) => {
    if (breakdownMetric === 'bytes') return b.totalMemoryBytes - a.totalMemoryBytes;
    if (breakdownMetric === 'params') return b.totalParams - a.totalParams;
    return b.flops - a.flops;
  });

  const nonEditableAxes = ir.model.named_axes.filter((a) => !a.editable);

  return (
    <div className="h-full overflow-y-auto bg-[var(--bg-surface)]" data-testid="inspector-overview">
      {/* Sticky Model Header */}
      <div className="sticky top-0 z-10 px-4 py-3 bg-[var(--bg-surface)] border-b border-[var(--border-hairline)]">
        <div className="flex items-center justify-between gap-2">
          <h2 className="font-display font-semibold text-[15px] text-[var(--ink-primary)] truncate">
            {ir.model.display_name}
          </h2>
          <span className="font-mono-code text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--ink-secondary)] shrink-0">
            {ir.model.task_archetype}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 mt-1 font-mono-code text-[11px] text-[var(--ink-secondary)]">
          <span>{ir.model.architecture}</span>
          <span className="text-[var(--border-strong)]">·</span>
          <span title={`Weight precision source: ${ir.model.dtype_source}`}>
            W: <span className="text-[var(--ink-primary)] font-medium">{ir.model.weight_dtype_summary}</span>
          </span>
          <span className="text-[var(--border-strong)]">·</span>
          <span>
            A: <span className="text-[var(--ink-primary)]">{ir.model.activation_dtype}</span>
          </span>
          {ir.model.checkpoint.available && (
            <>
              <span className="text-[var(--border-strong)]">·</span>
              <span>{ir.model.checkpoint.num_shards} shards</span>
            </>
          )}
        </div>
      </div>

      {/* Trace / Parameter Audit Warning */}
      {(ir.model.untraced_params > 0 || ir.model.trace_mode === 'static_fallback') && (
        <div
          className="px-4 py-2 border-b border-[var(--border-hairline)] flex items-start gap-2 text-[11px]"
          style={{ background: 'var(--accent-amber-soft)', color: 'var(--accent-amber)' }}
        >
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <span>
            {ir.model.trace_mode === 'static_fallback'
              ? 'Static fallback trace active — dynamic hooks were unavailable for this architecture.'
              : `${formatCount(ir.model.untraced_params)} parameters were not executed during the forward trace.`}
          </span>
        </div>
      )}

      <div className="divide-y divide-[var(--border-hairline)]">
        {/* Global Prefill / Decode Hero */}
        <TelemetryHeroGrid cost={modelTotals} whatIf={whatIf} />

        {/* Family Cost Breakdown */}
        {sortedFamilies.length > 0 && (
          <section className="py-3">
            <div className="px-4 pb-2 flex items-center justify-between gap-2">
              <h3 className="text-[11.5px] font-semibold text-[var(--ink-primary)]">
                Cost by Architecture Family
              </h3>
              <div className="inline-flex rounded border border-[var(--border-hairline)] bg-[var(--bg-chrome)] p-0.5 text-[10px] font-medium">
                {(['flops', 'bytes', 'params'] as BreakdownMetric[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setBreakdownMetric(m)}
                    className={`px-1.5 py-0.5 rounded transition-colors ${
                      breakdownMetric === m
                        ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                        : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                    }`}
                  >
                    {m === 'flops' ? 'FLOPs' : m === 'bytes' ? 'Bytes' : 'Params'}
                  </button>
                ))}
              </div>
            </div>

            <div className="px-4 space-y-2">
              {sortedFamilies.map((f) => {
                const val =
                  breakdownMetric === 'bytes'
                    ? f.totalMemoryBytes
                    : breakdownMetric === 'params'
                    ? f.totalParams
                    : f.flops;
                if (val <= 0) return null;
                const pctNum = familyDenom > 0 ? Math.min(100, (val / familyDenom) * 100) : 0;
                const valStr =
                  breakdownMetric === 'bytes'
                    ? formatBytes(val)
                    : breakdownMetric === 'params'
                    ? formatCount(val)
                    : formatFlops(val);

                return (
                  <div key={f.family}>
                    <div className="flex items-center justify-between gap-2 text-[11.5px]">
                      <span className="inline-flex items-center gap-1.5 text-[var(--ink-primary)] font-medium">
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ background: familyStrokeVar(f.family) }}
                        />
                        {f.label}
                      </span>
                      <span className="font-mono-code text-[11px] text-[var(--ink-primary)]">
                        {valStr}
                        <span className="text-[var(--ink-muted)] text-[10px] ml-1.5">
                          {formatPct(val, familyDenom)}
                        </span>
                      </span>
                    </div>
                    <div className="mt-1 h-1.5 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-200"
                        style={{
                          width: `${Math.max(1.5, pctNum)}%`,
                          background: familyStrokeVar(f.family),
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        )}

        {/* Top Cost Blocks (Click to Jump & Expand) */}
        {topBottlenecks.length > 0 && (
          <section className="py-3">
            <div className="px-4 pb-1.5 flex items-center justify-between gap-2">
              <h3 className="text-[11.5px] font-semibold text-[var(--ink-primary)]">
                Top Cost Blocks
              </h3>
              <span className="text-[10.5px] text-[var(--ink-muted)]">Click to inspect</span>
            </div>

            <div className="divide-y divide-[var(--border-hairline)]">
              {topBottlenecks.map((item) => {
                const val =
                  breakdownMetric === 'bytes'
                    ? item.aggregateMemoryBytes
                    : breakdownMetric === 'params'
                    ? item.aggregateParams
                    : item.aggregateFlops;
                const denom =
                  breakdownMetric === 'bytes'
                    ? modelTotals.totalMemoryBytes
                    : breakdownMetric === 'params'
                    ? modelTotals.totalParams
                    : modelTotals.flops;
                const valStr =
                  breakdownMetric === 'bytes'
                    ? formatBytes(val)
                    : breakdownMetric === 'params'
                    ? formatCount(val)
                    : formatFlops(val);

                return (
                  <button
                    key={item.node.id}
                    type="button"
                    onClick={() => onSelectNode(item.node.id)}
                    className="w-full px-4 py-2 text-left hover:bg-[var(--bg-chrome)] transition-colors flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ background: familyStrokeVar(item.node.family) }}
                        />
                        <span className="text-[12px] font-medium text-[var(--ink-primary)] truncate">
                          {item.node.label}
                        </span>
                        {item.multiplier > 1 && (
                          <span className="font-mono-code text-[10px] px-1 rounded bg-[var(--bg-subtle)] text-[var(--ink-muted)] shrink-0">
                            ×{item.multiplier}
                          </span>
                        )}
                      </div>
                      <div className="font-mono-code text-[10px] text-[var(--ink-muted)] mt-0.5 pl-3.5">
                        {formatArithmeticIntensity(item.arithmeticIntensity)}
                        {item.node.module_class ? ` · ${item.node.module_class}` : ''}
                      </div>
                    </div>
                    <div className="text-right font-mono-code shrink-0">
                      <div className="text-[11.5px] font-semibold text-[var(--ink-primary)]">
                        {valStr}
                      </div>
                      <div className="text-[10px] text-[var(--ink-muted)]">
                        {formatPct(val, denom)}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </section>
        )}

        {/* Model Dimensions / Named Axes */}
        {nonEditableAxes.length > 0 && (
          <section className="px-4 py-3">
            <h3 className="text-[11.5px] font-semibold text-[var(--ink-primary)] mb-2">
              Architecture Dimensions
            </h3>
            <div className="flex flex-wrap gap-1.5">
              {nonEditableAxes.map((ax) => (
                <div
                  key={ax.symbol}
                  className="inline-flex items-baseline gap-1 px-2 py-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-chrome)] font-mono-code text-[11px]"
                  title={ax.label}
                >
                  <span className="text-[var(--ink-muted)]">{ax.symbol}</span>
                  <span className="font-semibold text-[var(--ink-primary)]">
                    {ax.value.toLocaleString()}
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Subtle Onboarding Hint for Novice Users */}
        <div className="px-4 py-3 text-[11px] text-[var(--ink-muted)] bg-[var(--bg-chrome)]/60">
          Select any block or activation arrow on the X-Ray canvas to inspect exact GEMM geometry, packed weight storage, and linked Hugging Face Python source.
        </div>
      </div>
    </div>
  );
};
