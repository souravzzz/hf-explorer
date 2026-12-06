import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type React from 'react';

export interface LogDomain {
  xMin: number; // base-10 exponent
  xMax: number;
  yMin: number;
  yMax: number;
}

export type PlotInteractionMode = 'box' | 'pan';

export interface MarqueeRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface LogPlotLayout {
  width: number;
  height: number;
  padL: number;
  padR: number;
  padT: number;
  padB: number;
}

export function computeLogTicks(minExp: number, maxExp: number, maxTicks = 8): number[] {
  const span = Math.max(0.05, maxExp - minExp);
  const loDec = Math.floor(minExp);
  const hiDec = Math.ceil(maxExp);

  // Try dense 1-2-5, then 1-5, then 1 per decade, then strided decades
  const multiplierSets: number[][] = [
    [1, 2, 5],
    [1, 5],
    [1],
  ];
  for (const mults of multiplierSets) {
    const ticks: number[] = [];
    for (let p = loDec; p <= hiDec; p++) {
      for (const m of mults) {
        const val = m * 10 ** p;
        const lv = Math.log10(val);
        if (lv >= minExp - 1e-6 && lv <= maxExp + 1e-6) {
          ticks.push(val);
        }
      }
    }
    if (ticks.length <= maxTicks && ticks.length >= 2) {
      return ticks;
    }
  }

  // Fallback for very wide spans: stride decades cleanly
  const decSpan = Math.max(1, hiDec - loDec);
  const stride = Math.max(1, Math.ceil(decSpan / Math.max(2, maxTicks - 1)));
  const ticks: number[] = [];
  for (let p = loDec; p <= hiDec; p += stride) {
    const val = 10 ** p;
    if (p >= minExp - 1e-6 && p <= maxExp + 1e-6) {
      ticks.push(val);
    }
  }
  if (ticks.length >= 2) return ticks;

  // Fallback for very tight zoomed-in spans (< 0.4 decades): 4 evenly spaced log ticks
  const count = Math.min(5, Math.max(3, Math.round(span * 10)));
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const frac = i / Math.max(1, count - 1);
    out.push(10 ** (minExp + frac * span));
  }
  return out;
}

export function formatLogTick(val: number): string {
  if (!Number.isFinite(val) || val <= 0) return '0';
  if (val >= 1_000_000) {
    const m = val / 1_000_000;
    return `${Math.abs(m - Math.round(m)) < 0.05 ? m.toFixed(0) : m.toFixed(1)}M`;
  }
  if (val >= 1_000) {
    const k = val / 1_000;
    return `${Math.abs(k - Math.round(k)) < 0.05 ? k.toFixed(0) : k.toFixed(1)}K`;
  }
  if (val >= 10) return Math.abs(val - Math.round(val)) < 0.05 ? String(Math.round(val)) : val.toFixed(1);
  if (val >= 1) return Math.abs(val - Math.round(val)) < 0.02 ? String(Math.round(val)) : val.toFixed(1);
  if (val >= 0.1) return val.toFixed(1);
  if (val >= 0.01) return val.toFixed(2);
  return val.toExponential(0);
}

const MIN_SPAN = 0.08;
const MAX_SPAN = 10;

function clampDomain(next: LogDomain, base: LogDomain): LogDomain {
  let { xMin, xMax, yMin, yMax } = next;
  if (xMax - xMin < MIN_SPAN) {
    const mid = (xMin + xMax) / 2;
    xMin = mid - MIN_SPAN / 2;
    xMax = mid + MIN_SPAN / 2;
  }
  if (yMax - yMin < MIN_SPAN) {
    const mid = (yMin + yMax) / 2;
    yMin = mid - MIN_SPAN / 2;
    yMax = mid + MIN_SPAN / 2;
  }
  if (xMax - xMin > MAX_SPAN) {
    const mid = (xMin + xMax) / 2;
    xMin = mid - MAX_SPAN / 2;
    xMax = mid + MAX_SPAN / 2;
  }
  if (yMax - yMin > MAX_SPAN) {
    const mid = (yMin + yMax) / 2;
    yMin = mid - MAX_SPAN / 2;
    yMax = mid + MAX_SPAN / 2;
  }
  // Keep within reasonable +/- 3 decades of default bounds
  const padX = Math.max(2, base.xMax - base.xMin);
  const padY = Math.max(2, base.yMax - base.yMin);
  const loX = base.xMin - padX;
  const hiX = base.xMax + padX;
  const loY = base.yMin - padY;
  const hiY = base.yMax + padY;
  if (xMin < loX) {
    const shift = loX - xMin;
    xMin += shift;
    xMax = Math.min(hiX, xMax + shift);
  }
  if (xMax > hiX) {
    const shift = xMax - hiX;
    xMax -= shift;
    xMin = Math.max(loX, xMin - shift);
  }
  if (yMin < loY) {
    const shift = loY - yMin;
    yMin += shift;
    yMax = Math.min(hiY, yMax + shift);
  }
  if (yMax > hiY) {
    const shift = yMax - hiY;
    yMax -= shift;
    yMin = Math.max(loY, yMin - shift);
  }
  return { xMin, xMax, yMin, yMax };
}

export function useLogPlotViewport(params: {
  layout: LogPlotLayout;
  defaultDomain: LogDomain;
  resetKey: string;
  onViewportChange?: () => void;
}) {
  const { layout, defaultDomain, resetKey, onViewportChange } = params;
  const innerW = layout.width - layout.padL - layout.padR;
  const innerH = layout.height - layout.padT - layout.padB;

  const [domain, setDomain] = useState<LogDomain>(defaultDomain);
  const [mode, setMode] = useState<PlotInteractionMode>('box');
  const [marquee, setMarquee] = useState<MarqueeRect | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const domainRef = useRef(domain);
  domainRef.current = domain;
  const defaultDomainRef = useRef(defaultDomain);
  defaultDomainRef.current = defaultDomain;
  const onViewportChangeRef = useRef(onViewportChange);
  onViewportChangeRef.current = onViewportChange;

  const isCustomRef = useRef(false);
  const lastResetKeyRef = useRef(resetKey);
  const didDragRef = useRef(false);
  const dragRef = useRef<{
    kind: 'box' | 'pan';
    pointerId: number;
    startSvgX: number;
    startSvgY: number;
    startDomain: LogDomain;
    moved: boolean;
  } | null>(null);

  // Sync with defaultDomain whenever resetKey changes, or while user hasn't zoomed manually
  useEffect(() => {
    if (lastResetKeyRef.current !== resetKey) {
      lastResetKeyRef.current = resetKey;
      isCustomRef.current = false;
      setDomain(defaultDomain);
      return;
    }
    if (!isCustomRef.current) {
      setDomain(defaultDomain);
    }
  }, [
    resetKey,
    defaultDomain.xMin,
    defaultDomain.xMax,
    defaultDomain.yMin,
    defaultDomain.yMax,
  ]);

  const toSvgX = useCallback(
    (val: number) => {
      const lv = Math.log10(Math.max(1e-9, val));
      const span = Math.max(1e-6, domain.xMax - domain.xMin);
      return layout.padL + ((lv - domain.xMin) / span) * innerW;
    },
    [domain.xMin, domain.xMax, layout.padL, innerW]
  );

  const toSvgY = useCallback(
    (val: number) => {
      const lv = Math.log10(Math.max(1e-9, val));
      const span = Math.max(1e-6, domain.yMax - domain.yMin);
      return layout.padT + innerH - ((lv - domain.yMin) / span) * innerH;
    },
    [domain.yMin, domain.yMax, layout.padT, innerH]
  );

  const clientToSvg = useCallback(
    (clientX: number, clientY: number): { x: number; y: number } | null => {
      const el = svgRef.current;
      if (!el) return null;
      // Use native SVG CTM so preserveAspectRatio letterboxing (e.g. w-full + max-h) is exact!
      const ctm = el.getScreenCTM?.();
      if (ctm) {
        try {
          const pt = el.createSVGPoint();
          pt.x = clientX;
          pt.y = clientY;
          const svgPt = pt.matrixTransform(ctm.inverse());
          if (Number.isFinite(svgPt.x) && Number.isFinite(svgPt.y)) {
            return { x: svgPt.x, y: svgPt.y };
          }
        } catch {
          // fall back below
        }
      }
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      return {
        x: ((clientX - rect.left) / rect.width) * layout.width,
        y: ((clientY - rect.top) / rect.height) * layout.height,
      };
    },
    [layout.width, layout.height]
  );

  const zoomAround = useCallback(
    (factor: number, svgX?: number, svgY?: number) => {
      const cur = domainRef.current;
      const fx =
        svgX != null
          ? Math.max(0, Math.min(1, (svgX - layout.padL) / Math.max(1, innerW)))
          : 0.5;
      const fy =
        svgY != null
          ? Math.max(0, Math.min(1, (layout.padT + innerH - svgY) / Math.max(1, innerH)))
          : 0.5;
      const anchorX = cur.xMin + fx * (cur.xMax - cur.xMin);
      const anchorY = cur.yMin + fy * (cur.yMax - cur.yMin);
      const newSpanX = (cur.xMax - cur.xMin) * factor;
      const newSpanY = (cur.yMax - cur.yMin) * factor;
      const next = clampDomain(
        {
          xMin: anchorX - fx * newSpanX,
          xMax: anchorX + (1 - fx) * newSpanX,
          yMin: anchorY - fy * newSpanY,
          yMax: anchorY + (1 - fy) * newSpanY,
        },
        defaultDomainRef.current
      );
      isCustomRef.current = true;
      setDomain(next);
      onViewportChangeRef.current?.();
    },
    [layout.padL, layout.padT, innerW, innerH]
  );

  const zoomIn = useCallback(() => zoomAround(0.65), [zoomAround]);
  const zoomOut = useCallback(() => zoomAround(1 / 0.65), [zoomAround]);

  const reset = useCallback(() => {
    isCustomRef.current = false;
    setDomain(defaultDomainRef.current);
    onViewportChangeRef.current?.();
  }, []);

  const fitToPoints = useCallback((xs: number[], ys: number[], padFrac = 0.14) => {
    const validX = xs.filter((v) => Number.isFinite(v) && v > 0);
    const validY = ys.filter((v) => Number.isFinite(v) && v > 0);
    if (!validX.length || !validY.length) return;
    const lxs = validX.map((v) => Math.log10(v));
    const lys = validY.map((v) => Math.log10(v));
    const minX = Math.min(...lxs);
    const maxX = Math.max(...lxs);
    const minY = Math.min(...lys);
    const maxY = Math.max(...lys);
    const sx = Math.max(0.35, maxX - minX);
    const sy = Math.max(0.35, maxY - minY);
    const next = clampDomain(
      {
        xMin: minX - sx * padFrac,
        xMax: maxX + sx * padFrac,
        yMin: minY - sy * padFrac,
        yMax: maxY + sy * padFrac,
      },
      defaultDomainRef.current
    );
    isCustomRef.current = true;
    setDomain(next);
    onViewportChangeRef.current?.();
  }, []);

  // Native non-passive Ctrl/Meta + Wheel zoom (preserves normal page scroll!)
  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const handleWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const pt = clientToSvg(e.clientX, e.clientY);
      if (!pt) return;
      const factor = Math.exp(e.deltaY * 0.0025);
      zoomAround(Math.max(0.5, Math.min(2.0, factor)), pt.x, pt.y);
    };
    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => el.removeEventListener('wheel', handleWheel);
  }, [clientToSvg, zoomAround]);

  const onPointerDown = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      if (e.button !== 0 && e.button !== 1) return;
      const pt = clientToSvg(e.clientX, e.clientY);
      if (!pt) return;
      // Only initiate drag inside plot area
      if (
        pt.x < layout.padL ||
        pt.x > layout.padL + innerW ||
        pt.y < layout.padT ||
        pt.y > layout.padT + innerH
      ) {
        return;
      }
      const kind: 'box' | 'pan' = e.button === 1 || e.shiftKey || mode === 'pan' ? 'pan' : 'box';
      dragRef.current = {
        kind,
        pointerId: e.pointerId,
        startSvgX: pt.x,
        startSvgY: pt.y,
        startDomain: domainRef.current,
        moved: false,
      };
      didDragRef.current = false;
    },
    [clientToSvg, layout.padL, layout.padT, innerW, innerH, mode]
  );

  const onPointerMove = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      const drag = dragRef.current;
      if (!drag) return;
      const pt = clientToSvg(e.clientX, e.clientY);
      if (!pt) return;
      const dx = pt.x - drag.startSvgX;
      const dy = pt.y - drag.startSvgY;
      if (!drag.moved && Math.hypot(dx, dy) > 4) {
        drag.moved = true;
        didDragRef.current = true;
        setIsDragging(true);
        // Acquire pointer capture ONLY once an actual drag starts so child dot clicks never retarget!
        try {
          e.currentTarget.setPointerCapture(drag.pointerId);
        } catch {
          // ignore if pointer capture unsupported
        }
      }
      if (!drag.moved) return;

      if (drag.kind === 'pan') {
        const spanX = drag.startDomain.xMax - drag.startDomain.xMin;
        const spanY = drag.startDomain.yMax - drag.startDomain.yMin;
        const shiftX = -(dx / Math.max(1, innerW)) * spanX;
        const shiftY = (dy / Math.max(1, innerH)) * spanY;
        const next = clampDomain(
          {
            xMin: drag.startDomain.xMin + shiftX,
            xMax: drag.startDomain.xMax + shiftX,
            yMin: drag.startDomain.yMin + shiftY,
            yMax: drag.startDomain.yMax + shiftY,
          },
          defaultDomainRef.current
        );
        isCustomRef.current = true;
        setDomain(next);
        onViewportChangeRef.current?.();
      } else {
        const x1 = Math.max(layout.padL, Math.min(layout.padL + innerW, drag.startSvgX));
        const x2 = Math.max(layout.padL, Math.min(layout.padL + innerW, pt.x));
        const y1 = Math.max(layout.padT, Math.min(layout.padT + innerH, drag.startSvgY));
        const y2 = Math.max(layout.padT, Math.min(layout.padT + innerH, pt.y));
        setMarquee({
          x: Math.min(x1, x2),
          y: Math.min(y1, y2),
          width: Math.abs(x2 - x1),
          height: Math.abs(y2 - y1),
        });
      }
    },
    [clientToSvg, innerW, innerH, layout.padL, layout.padT]
  );

  const onPointerUp = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      const drag = dragRef.current;
      if (!drag) return;
      dragRef.current = null;
      setIsDragging(false);
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }

      if (drag.kind === 'box' && drag.moved) {
        const pt = clientToSvg(e.clientX, e.clientY);
        setMarquee(null);
        if (pt) {
          const x1 = Math.max(layout.padL, Math.min(layout.padL + innerW, drag.startSvgX));
          const x2 = Math.max(layout.padL, Math.min(layout.padL + innerW, pt.x));
          const y1 = Math.max(layout.padT, Math.min(layout.padT + innerH, drag.startSvgY));
          const y2 = Math.max(layout.padT, Math.min(layout.padT + innerH, pt.y));
          if (Math.abs(x2 - x1) > 8 && Math.abs(y2 - y1) > 8) {
            const cur = drag.startDomain;
            const spanX = cur.xMax - cur.xMin;
            const spanY = cur.yMax - cur.yMin;
            const loX = cur.xMin + ((Math.min(x1, x2) - layout.padL) / innerW) * spanX;
            const hiX = cur.xMin + ((Math.max(x1, x2) - layout.padL) / innerW) * spanX;
            const hiY = cur.yMax - ((Math.min(y1, y2) - layout.padT) / innerH) * spanY;
            const loY = cur.yMax - ((Math.max(y1, y2) - layout.padT) / innerH) * spanY;
            isCustomRef.current = true;
            setDomain(
              clampDomain({ xMin: loX, xMax: hiX, yMin: loY, yMax: hiY }, defaultDomainRef.current)
            );
            onViewportChangeRef.current?.();
          }
        }
      } else {
        setMarquee(null);
      }

      // Reset didDrag on next tick so click handler can check consumeDidDrag()
      window.setTimeout(() => {
        didDragRef.current = false;
      }, 0);
    },
    [clientToSvg, innerW, innerH, layout.padL, layout.padT]
  );

  const consumeDidDrag = useCallback(() => {
    const was = didDragRef.current;
    didDragRef.current = false;
    return was;
  }, []);

  const isZoomed = useMemo(() => {
    const eps = 1e-3;
    return (
      Math.abs(domain.xMin - defaultDomain.xMin) > eps ||
      Math.abs(domain.xMax - defaultDomain.xMax) > eps ||
      Math.abs(domain.yMin - defaultDomain.yMin) > eps ||
      Math.abs(domain.yMax - defaultDomain.yMax) > eps
    );
  }, [domain, defaultDomain]);

  const xTicks = useMemo(
    () => computeLogTicks(domain.xMin, domain.xMax, 7),
    [domain.xMin, domain.xMax]
  );
  const yTicks = useMemo(
    () => computeLogTicks(domain.yMin, domain.yMax, 6),
    [domain.yMin, domain.yMax]
  );

  return {
    svgRef,
    domain,
    mode,
    setMode,
    marquee,
    isDragging,
    isZoomed,
    xTicks,
    yTicks,
    toSvgX,
    toSvgY,
    clientToSvg,
    zoomIn,
    zoomOut,
    fitToPoints,
    reset,
    consumeDidDrag,
    handlers: {
      onPointerDown,
      onPointerMove,
      onPointerUp,
      onPointerCancel: onPointerUp,
    },
  };
}
