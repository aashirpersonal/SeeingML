import { useRef, useEffect, useCallback, useMemo } from 'react';
import * as d3 from 'd3';
import { useContainerSize } from '@lib/hooks/useContainerSize';
import type { PlaygroundContent } from '@lib/types';

const MARGIN = { top: 24, right: 24, bottom: 24, left: 24 };
const AXIS_RANGE = 5;
const DERIV_RANGE = 4;

const CHAIN_FUNCTIONS: Record<string, { f: (x: number) => number; df: (x: number) => number }> = {
  sin:    { f: Math.sin,                                           df: Math.cos },
  exp:    { f: Math.exp,                                           df: Math.exp },
  square: { f: (x) => x * x,                                      df: (x) => 2 * x },
  cube:   { f: (x) => x ** 3,                                     df: (x) => 3 * x ** 2 },
  linear: { f: (x) => x,                                          df: (_x) => 1 },
  sqrt:   { f: (x) => Math.sqrt(Math.abs(x)),                     df: (x) => 0.5 / Math.sqrt(Math.abs(x) + 0.001) },
};

// ── Histogram mode: synthetic house price + build year data (feature-engineering) ──
// Module-level so they are computed once, not on every draw call.
function _seededLCG(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return (s >>> 0) / 4294967295; };
}
function _generatePrices(): number[] {
  const r = _seededLCG(42);
  const logMu = Math.log(380000), logSig = 0.60;
  return Array.from({ length: 500 }, () => {
    let z = -6; for (let i = 0; i < 12; i++) z += r();
    return Math.exp(logMu + logSig * z);
  });
}
function _generateYears(): number[] {
  const r = _seededLCG(137);
  return Array.from({ length: 500 }, () => {
    const u = r();
    if (u < 0.22) return 1850 + Math.floor(r() * 89);
    if (u < 0.52) return 1939 + Math.floor(r() * 40);
    if (u < 0.75) return 1979 + Math.floor(r() * 21);
    return 2000 + Math.floor(r() * 23);
  });
}
const HIST_PRICES = _generatePrices();
const HIST_YEARS  = _generateYears();

function evalFn(fn: string, x: number): number {
  switch (fn) {
    case 'x2':  return x * x;
    case 'x3':  return x * x * x;
    case 'sin': return Math.sin(x);
    case 'exp': return Math.exp(x);
    case 'ln':  return x > 0.01 ? Math.log(x) : NaN;
    default:    return x * x;
  }
}

function evalDeriv(fn: string, x: number): number {
  switch (fn) {
    case 'x2':  return 2 * x;
    case 'x3':  return 3 * x * x;
    case 'sin': return Math.cos(x);
    case 'exp': return Math.exp(x);
    case 'ln':  return x > 0.01 ? 1 / x : NaN;
    default:    return 2 * x;
  }
}

interface FunctionPlaygroundProps {
  config: PlaygroundContent;
  values: Record<string, unknown>;
  setParameter: (id: string, value: unknown) => void;
}

export function FunctionPlayground({ config, values, setParameter }: FunctionPlaygroundProps) {
  const vecAx = values['vec_a_x'] as number;
  const vecAy = values['vec_a_y'] as number;
  const vecBx = values['vec_b_x'] as number;
  const vecBy = values['vec_b_y'] as number;
  const displayMode  = values['display_mode'] as string;
  const scalarValue  = (values['scalar_value'] as number) ?? 2;

  // Distance-concentration mode — detected via playgroundMode field in initialState.
  const isDistanceConcentrationMode = useMemo(
    () => (values['playgroundMode'] as string) === 'distance-concentration',
    [values],
  );
  const dcNumSongs     = (values['numSongs']      as number)  ?? 120;
  const dcMetric       = (values['metric']        as string)  ?? 'euclidean';
  const dcShowContrast = (values['showContrast']  as boolean) ?? false;

  // Histogram mode — detected first via explicit playgroundMode field in initialState.
  // This prevents feature-engineering playgrounds falling through to ocean/boat rendering.
  const isHistogramMode = useMemo(
    () => (values['playgroundMode'] as string) === 'histogram',
    [values],
  );
  const histTransformation = (values['transformation'] as string) ?? 'none';
  const histShowCurve      = (values['showNormalCurve'] as boolean) ?? false;
  const histBinCount       = Math.max(8, Math.min(30, (values['binCount'] as number) ?? 18));

  // CV error mode — detected via playgroundMode field in initialState.
  const isCVErrorMode = useMemo(
    () => (values['playgroundMode'] as string) === 'cv-error',
    [values],
  );
  const cvKFolds     = Math.max(2, Math.min(20, (values['kFolds']      as number)  ?? 5));
  const cvModelType  = (values['modelType']   as string)  ?? 'logistic';
  const cvShowStdBand = (values['showStdBand'] as boolean) ?? true;

  // Chain rule mode is detected first — it also has an x-position param.
  const isChainRuleMode = useMemo(
    () => config.parameters.some((p) => p.id === 'outer-function'),
    [config],
  );

  // Derivative mode excludes chain rule mode.
  const isDerivativeMode = useMemo(
    () => !isChainRuleMode && config.parameters.some((p) => p.id === 'x-position'),
    [config, isChainRuleMode],
  );

  // ── Derivative-mode state ─────────────────────────────────────────────────
  const fnId = (values['function'] as string) ?? 'x2';
  const xPosition = (values['x-position'] as number) ?? 0;
  const showTangent = (values['show_tangent'] as boolean) ?? true;
  const showDerivValue = (values['show_derivative_value'] as boolean) ?? true;
  const showGdStep = (values['show_gd_step'] as boolean) ?? false;

  // ── Chain-rule-mode state ─────────────────────────────────────────────────
  const outerFnId        = (values['outer-function']    as string)  ?? 'sin';
  const innerFnId        = (values['inner-function']    as string)  ?? 'square';
  const showComponents   = (values['show-components']   as boolean) ?? true;
  const compositionDepth = Math.max(1, Math.min(10, (values['composition_depth'] as number) ?? 1));

  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const { width: containerWidth } = useContainerSize(containerRef);

  // Stable ref so drag callbacks always call the latest setParameter.
  const setParameterRef = useRef(setParameter);
  useEffect(() => {
    setParameterRef.current = setParameter;
  }, [setParameter]);

  const draw = useCallback(() => {
    if (!svgRef.current || containerWidth === 0) return;

    const innerW = containerWidth - MARGIN.left - MARGIN.right;
    const innerH = containerWidth - MARGIN.top - MARGIN.bottom; // square canvas

    const style = getComputedStyle(document.documentElement);
    const colorA      = style.getPropertyValue('--color-accent').trim()       || '#7c6fcd';
    const colorB      = style.getPropertyValue('--color-warning').trim()       || '#e07b54';
    const domain5     = style.getPropertyValue('--color-domain-5').trim()      || '#d4904a';
    const colorDomain4= style.getPropertyValue('--color-domain-4').trim()      || '#52b788';
    const textMuted   = style.getPropertyValue('--color-text-muted').trim()    || '#888';
    const textSubtle  = style.getPropertyValue('--color-text-subtle').trim()   || '#aaa';
    const border      = style.getPropertyValue('--color-border').trim()        || '#333';
    const borderSubtle= style.getPropertyValue('--color-border-subtle').trim() || '#222';

    const xScale = d3.scaleLinear([-AXIS_RANGE, AXIS_RANGE], [0, innerW]);
    const yScale = d3.scaleLinear([-AXIS_RANGE, AXIS_RANGE], [innerH, 0]);

    const svg = d3.select(svgRef.current);
    svg.selectAll('*').remove();

    // ── Arrowhead markers ─────────────────────────────────────────────────────
    const defs = svg.append('defs');

    function addArrow(id: string, fill: string) {
      defs.append('marker')
        .attr('id', id)
        .attr('viewBox', '0 -5 10 10')
        .attr('refX', 8)
        .attr('refY', 0)
        .attr('markerWidth', 6)
        .attr('markerHeight', 6)
        .attr('orient', 'auto')
        .append('path')
        .attr('d', 'M0,-5L10,0L0,5')
        .attr('fill', fill);
    }

    addArrow('fn-arrow-a', colorA);
    addArrow('fn-arrow-b', colorB);
    addArrow('fn-arrow-result', textMuted);

    const g = svg
      .append('g')
      .attr('transform', `translate(${MARGIN.left},${MARGIN.top})`);

    // ── Chain rule mode — completely separate rendering path ─────────────────
    if (isChainRuleMode) {
      const xScaleC = d3.scaleLinear([-DERIV_RANGE, DERIV_RANGE], [0, innerW]);
      const yScaleC = d3.scaleLinear([-DERIV_RANGE, DERIV_RANGE], [innerH, 0]);

      // Grid
      d3.range(-DERIV_RANGE, DERIV_RANGE + 1, 1).forEach((v) => {
        g.append('line')
          .attr('x1', xScaleC(v)).attr('y1', 0)
          .attr('x2', xScaleC(v)).attr('y2', innerH)
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
        g.append('line')
          .attr('x1', 0).attr('y1', yScaleC(v))
          .attr('x2', innerW).attr('y2', yScaleC(v))
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
      });

      // Axes
      g.append('line')
        .attr('x1', 0).attr('y1', yScaleC(0))
        .attr('x2', innerW).attr('y2', yScaleC(0))
        .attr('stroke', border).attr('stroke-width', 1);
      g.append('line')
        .attr('x1', xScaleC(0)).attr('y1', 0)
        .attr('x2', xScaleC(0)).attr('y2', innerH)
        .attr('stroke', border).attr('stroke-width', 1);

      g.append('text').attr('x', innerW + 4).attr('y', yScaleC(0) + 4)
        .attr('font-size', 11).attr('fill', textSubtle).text(config.context?.axes?.x ?? 'x');
      g.append('text').attr('x', xScaleC(0) + 4).attr('y', -6)
        .attr('font-size', 11).attr('fill', textSubtle).text(config.context?.axes?.y ?? 'y');

      const outer = CHAIN_FUNCTIONS[outerFnId] ?? CHAIN_FUNCTIONS['sin'];
      const inner = CHAIN_FUNCTIONS[innerFnId] ?? CHAIN_FUNCTIONS['square'];

      // Composed curve — 200 sampled points using g_N(x)
      const composedPoints: [number, number][] = d3.range(0, 200).map((i) => {
        const x = -DERIV_RANGE + i * (2 * DERIV_RANGE / 199);
        let u = x;
        for (let d = 0; d < compositionDepth; d++) u = inner.f(u);
        const y = outer.f(u);
        return [xScaleC(x), yScaleC(y)];
      });

      const lineGen = d3.line<[number, number]>()
        .x((d) => d[0])
        .y((d) => d[1])
        .defined((d) => isFinite(d[1]) && d[1] >= -20 && d[1] <= innerH + 20)
        .curve(d3.curveCatmullRom);

      g.append('path')
        .datum(composedPoints)
        .attr('d', lineGen)
        .attr('stroke', textMuted)
        .attr('stroke-width', 2.5)
        .attr('fill', 'none')
        .attr('stroke-linecap', 'round');

      // Compute derivatives at current x via N+1 factor chain rule
      const clampedX = Math.max(-DERIV_RANGE + 0.05, Math.min(DERIV_RANGE - 0.05, xPosition));
      // Build intermediate values: [x, g(x), g(g(x)), ..., g_N(x)]
      const intermediateUs: number[] = [clampedX];
      for (let d = 0; d < compositionDepth; d++) {
        intermediateUs.push(inner.f(intermediateUs[intermediateUs.length - 1]));
      }
      const gNx = intermediateUs[compositionDepth];
      const y   = outer.f(gNx);
      // Outer derivative f′(g_N(x)); inner product = g′(g_{N-1}) × ... × g′(x)
      const dyDgN  = outer.df(gNx);
      let innerProd = 1;
      for (let d = 0; d < compositionDepth; d++) innerProd *= inner.df(intermediateUs[d]);
      const dyDx = dyDgN * innerProd;
      // Backward compat aliases for depth=1 annotation (duDx = innerProd, dyDu = dyDgN)
      const duDx = innerProd;
      const dyDu = dyDgN;
      const isVanishing = Math.abs(dyDx) < 0.01;

      const ptPx = xScaleC(clampedX);
      const ptPy = isFinite(y) ? yScaleC(y) : yScaleC(0);

      // Tangent line — amber when vanishing
      if (isFinite(y) && isFinite(dyDx)) {
        const tangentColor = isVanishing ? domain5 : colorA;
        const tx1 = clampedX - 2;
        const ty1 = y + dyDx * (tx1 - clampedX);
        const tx2 = clampedX + 2;
        const ty2 = y + dyDx * (tx2 - clampedX);
        g.append('line')
          .attr('x1', xScaleC(tx1)).attr('y1', yScaleC(ty1))
          .attr('x2', xScaleC(tx2)).attr('y2', yScaleC(ty2))
          .attr('stroke', tangentColor).attr('stroke-width', 2)
          .attr('opacity', 0.85);
      }

      // Function label
      const outerLabel = outerFnId === 'sin' ? 'sin' : outerFnId === 'exp' ? 'e' : outerFnId === 'square' ? 'u²' : 'u³';
      const innerLabel = innerFnId === 'square' ? 'x²' : innerFnId === 'linear' ? 'x' : innerFnId === 'cube' ? 'x³' : '√|x|';
      const composedLabel = outerFnId === 'exp' ? `e^(${innerLabel})` : `${outerLabel}(${innerLabel})`;
      g.append('text')
        .attr('x', 6).attr('y', 18)
        .attr('fill', textSubtle).attr('font-size', 11)
        .attr('font-family', 'var(--font-mono, monospace)')
        .text('Composed output');

      // Component derivatives annotation panel
      if (showComponents && isFinite(y) && isFinite(dyDx)) {
        const panelX = ptPx < innerW * 0.55 ? ptPx + 14 : ptPx - 110;
        const anchor = 'start';
        const lineH = 16;
        const rows = compositionDepth === 1
          ? [
              { label: `Inner rate: ×${duDx.toFixed(3)}`,  color: colorA },
              { label: `Outer rate: ×${dyDu.toFixed(3)}`,  color: colorB },
              { label: `Total rate: ×${dyDx.toFixed(3)}`,  color: isVanishing ? domain5 : textMuted },
            ]
          : [
              { label: `Outer: f′(gₙ) = ${dyDgN.toFixed(3)}`,            color: colorB },
              { label: `Inner (×${compositionDepth}): ${innerProd.toFixed(4)}`, color: colorA },
              { label: `Total rate: ×${dyDx.toFixed(4)}`,                  color: isVanishing ? domain5 : textMuted },
            ];
        const baseY = ptPy - rows.length * lineH - 4;
        rows.forEach((row, i) => {
          g.append('text')
            .attr('x', panelX).attr('y', baseY + i * lineH)
            .attr('fill', row.color).attr('font-size', 10)
            .attr('text-anchor', anchor)
            .attr('font-family', 'var(--font-mono, monospace)')
            .text(row.label);
        });
      }

      // Draggable point
      if (isFinite(y)) {
        const svgEl = svgRef.current;
        const drag = d3.drag<SVGCircleElement, unknown>()
          .on('drag', function (event) {
            if (!svgEl) return;
            const [px] = d3.pointer(event.sourceEvent ?? event, svgEl);
            const gx = px - MARGIN.left;
            const rawX = xScaleC.invert(gx);
            const bounded = Math.max(-DERIV_RANGE, Math.min(DERIV_RANGE, rawX));
            setParameterRef.current('x-position', Math.round(bounded * 100) / 100);
          });
        g.append('circle')
          .attr('cx', ptPx).attr('cy', ptPy)
          .attr('r', 7).attr('fill', isVanishing ? domain5 : colorA).attr('opacity', 0.9)
          .attr('cursor', 'grab')
          .call(drag);
      }

      return; // skip derivative and vector-ops rendering
    }

    // ── Derivative mode — completely separate rendering path ─────────────────
    if (isDerivativeMode) {
      const xScaleD = d3.scaleLinear([-DERIV_RANGE, DERIV_RANGE], [0, innerW]);
      const yScaleD = d3.scaleLinear([-DERIV_RANGE, DERIV_RANGE], [innerH, 0]);

      // Grid
      d3.range(-DERIV_RANGE, DERIV_RANGE + 1, 1).forEach((v) => {
        g.append('line')
          .attr('x1', xScaleD(v)).attr('y1', 0)
          .attr('x2', xScaleD(v)).attr('y2', innerH)
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
        g.append('line')
          .attr('x1', 0).attr('y1', yScaleD(v))
          .attr('x2', innerW).attr('y2', yScaleD(v))
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
      });

      // Axes
      g.append('line')
        .attr('x1', 0).attr('y1', yScaleD(0))
        .attr('x2', innerW).attr('y2', yScaleD(0))
        .attr('stroke', border).attr('stroke-width', 1);
      g.append('line')
        .attr('x1', xScaleD(0)).attr('y1', 0)
        .attr('x2', xScaleD(0)).attr('y2', innerH)
        .attr('stroke', border).attr('stroke-width', 1);

      g.append('text').attr('x', innerW + 4).attr('y', yScaleD(0) + 4)
        .attr('font-size', 11).attr('fill', textSubtle).text(config.context?.axes?.x ?? 'x');
      g.append('text').attr('x', xScaleD(0) + 4).attr('y', -6)
        .attr('font-size', 11).attr('fill', textSubtle).text(config.context?.axes?.y ?? 'y');

      // Function curve — 200 sampled points with NaN handling for ln
      const curvePoints: [number, number][] = d3.range(0, 200).map((i) => {
        const x = -DERIV_RANGE + i * (2 * DERIV_RANGE / 199);
        const y = evalFn(fnId, x);
        return [xScaleD(x), yScaleD(y)];
      });

      const lineGen = d3.line<[number, number]>()
        .x((d) => d[0])
        .y((d) => d[1])
        .defined((d) => isFinite(d[1]) && d[1] >= -20 && d[1] <= innerH + 20)
        .curve(d3.curveCatmullRom);

      g.append('path')
        .datum(curvePoints)
        .attr('d', lineGen)
        .attr('stroke', textMuted)
        .attr('stroke-width', 2.5)
        .attr('fill', 'none')
        .attr('stroke-linecap', 'round');

      // Clamp x for ln (undefined at x ≤ 0)
      const clampedX = fnId === 'ln' ? Math.max(0.05, xPosition) : xPosition;
      const yAtX = evalFn(fnId, clampedX);
      const derivAtX = evalDeriv(fnId, clampedX);
      const ptPx = xScaleD(clampedX);
      const ptPy = isFinite(yAtX) ? yScaleD(yAtX) : yScaleD(0);

      // Tangent line coloured by sign of derivative
      if (showTangent && isFinite(derivAtX) && isFinite(yAtX)) {
        const tangentColor =
          derivAtX > 0.1 ? colorA :
          derivAtX < -0.1 ? colorB :
          textMuted;
        const tx1 = clampedX - 2;
        const ty1 = yAtX + derivAtX * (tx1 - clampedX);
        const tx2 = clampedX + 2;
        const ty2 = yAtX + derivAtX * (tx2 - clampedX);
        g.append('line')
          .attr('x1', xScaleD(tx1)).attr('y1', yScaleD(ty1))
          .attr('x2', xScaleD(tx2)).attr('y2', yScaleD(ty2))
          .attr('stroke', tangentColor).attr('stroke-width', 2)
          .attr('opacity', 0.85);
      }

      // Function name label (top-left) and derivative readout near point
      if (showDerivValue && isFinite(yAtX)) {
        const fnLabel =
          fnId === 'x2'  ? 'Accelerating'       :
          fnId === 'x3'  ? 'Cubic curve'        :
          fnId === 'sin' ? 'Oscillating'        :
          fnId === 'exp' ? 'Exponential growth' :
                           'Logarithmic';
        g.append('text')
          .attr('x', 6).attr('y', 18)
          .attr('fill', textSubtle).attr('font-size', 11)
          .attr('font-family', 'var(--font-mono, monospace)')
          .text(fnLabel);

        if (isFinite(derivAtX)) {
          const labelX = ptPx < innerW * 0.75 ? ptPx + 14 : ptPx - 14;
          const labelAnchor = ptPx < innerW * 0.75 ? 'start' : 'end';
          const speedLabel = Math.abs(derivAtX) < 0.15 ? 'Flat road' :
            derivAtX > 2  ? 'Climbing fast'    :
            derivAtX > 0  ? 'Climbing'         :
            derivAtX < -2 ? 'Descending fast'  : 'Descending';
          g.append('text')
            .attr('x', labelX).attr('y', ptPy - 12)
            .attr('fill', textMuted).attr('font-size', 11)
            .attr('text-anchor', labelAnchor)
            .attr('font-family', 'var(--font-mono, monospace)')
            .text(speedLabel);
        }
      }

      // Draggable point on the curve
      if (isFinite(yAtX)) {
        const svgEl = svgRef.current;
        const drag = d3.drag<SVGCircleElement, unknown>()
          .on('drag', function (event) {
            if (!svgEl) return;
            const [px] = d3.pointer(event.sourceEvent ?? event, svgEl);
            const gx = px - MARGIN.left;
            const rawX = xScaleD.invert(gx);
            const bounded = Math.max(-DERIV_RANGE, Math.min(DERIV_RANGE, rawX));
            const finalX = fnId === 'ln' ? Math.max(0.05, bounded) : bounded;
            setParameterRef.current('x-position', Math.round(finalX * 100) / 100);
          });
        g.append('circle')
          .attr('cx', ptPx).attr('cy', ptPy)
          .attr('r', 7).attr('fill', colorA).attr('opacity', 0.9)
          .attr('cursor', 'grab')
          .call(drag);
      }

      // ── Gradient descent step overlay ──────────────────────────────────────
      if (showGdStep && isFinite(yAtX) && isFinite(derivAtX)) {
        const LR = 0.1;
        const xNew = clampedX - LR * derivAtX;
        const xNewClamped = fnId === 'ln' ? Math.max(0.05, xNew) : xNew;
        const yNew = evalFn(fnId, xNewClamped);
        const step = Math.abs(xNewClamped - clampedX);

        if (step < 0.01) {
          // Converged — draw a ring and label
          g.append('circle')
            .attr('cx', ptPx).attr('cy', ptPy)
            .attr('r', 14).attr('fill', 'none')
            .attr('stroke', colorA).attr('stroke-width', 2).attr('opacity', 0.6);
          g.append('circle')
            .attr('cx', ptPx).attr('cy', ptPy)
            .attr('r', 20).attr('fill', 'none')
            .attr('stroke', colorA).attr('stroke-width', 1).attr('opacity', 0.3);
          g.append('text')
            .attr('x', ptPx).attr('y', ptPy - 28)
            .attr('text-anchor', 'middle').attr('fill', colorA)
            .attr('font-size', 11)
            .attr('font-family', 'var(--font-mono, monospace)')
            .attr('paint-order', 'stroke')
            .attr('stroke', style.getPropertyValue('--color-bg-subtle').trim() || '#1e1e1e')
            .attr('stroke-width', 4)
            .text('converged');
        } else if (isFinite(yNew)) {
          const destPx = xScaleD(xNewClamped);
          const destPy = yScaleD(yNew);
          const dx = destPx - ptPx;
          const dy = destPy - ptPy;
          const len = Math.sqrt(dx * dx + dy * dy);
          if (len > 4) {
            const ux = dx / len, uy = dy / len;
            const AH = 8; // arrowhead size
            // Arrow shaft — stop short of the tip so arrowhead is clean
            const shaftEndX = destPx - ux * AH * 0.8;
            const shaftEndY = destPy - uy * AH * 0.8;
            g.append('line')
              .attr('x1', ptPx).attr('y1', ptPy)
              .attr('x2', shaftEndX).attr('y2', shaftEndY)
              .attr('stroke', colorA).attr('stroke-width', 2.5)
              .attr('stroke-linecap', 'round');
            // Arrowhead triangle
            const perpX = -uy, perpY = ux;
            const tipX = destPx, tipY = destPy;
            const baseX = destPx - ux * AH, baseY = destPy - uy * AH;
            const pts = [
              [tipX, tipY],
              [baseX + perpX * AH * 0.5, baseY + perpY * AH * 0.5],
              [baseX - perpX * AH * 0.5, baseY - perpY * AH * 0.5],
            ];
            g.append('polygon')
              .attr('points', pts.map((p) => p.join(',')).join(' '))
              .attr('fill', colorA);
            // Destination point
            g.append('circle')
              .attr('cx', destPx).attr('cy', destPy)
              .attr('r', 4).attr('fill', colorA).attr('opacity', 0.7);
          }
        }
      }

      return; // skip vector-ops rendering
    }

    // ── Distance concentration mode ───────────────────────────────────────────
    if (isDistanceConcentrationMode) {
      type DCDataSet = { nearestMean: number[]; farthestMean: number[]; contrast: number[] };
      type DCInlineData = {
        dimensions: number[];
        euclidean: { n50: DCDataSet; n120: DCDataSet; n300: DCDataSet };
        manhattan: { n120: DCDataSet };
      };

      const inlineData = config.dataSource.inlineData as DCInlineData;
      const dims = inlineData.dimensions;

      let dataset: DCDataSet;
      if (dcMetric === 'manhattan') {
        dataset = inlineData.manhattan.n120;
      } else if (dcNumSongs <= 75) {
        dataset = inlineData.euclidean.n50;
      } else if (dcNumSongs >= 200) {
        dataset = inlineData.euclidean.n300;
      } else {
        dataset = inlineData.euclidean.n120;
      }

      const xMargin = { left: 52, right: 28, top: 28, bottom: 48 };
      const plotW = innerW - xMargin.left - xMargin.right;
      const plotH = innerH - xMargin.top - xMargin.bottom;

      const xScaleDC = d3.scaleLinear([2, 50], [0, plotW]);
      const yData = dcShowContrast ? dataset.contrast : dataset.farthestMean;
      const yMax = Math.max(...yData) * 1.12;
      const yScaleDC = d3.scaleLinear([0, yMax], [plotH, 0]);

      const g2 = g.append('g').attr('transform', `translate(${xMargin.left},${xMargin.top})`);

      const bgElevated = style.getPropertyValue('--color-bg-elevated').trim() || '#2a2420';
      g2.append('rect').attr('width', plotW).attr('height', plotH)
        .attr('fill', bgElevated).attr('rx', 3);

      // Grid lines
      yScaleDC.ticks(5).forEach((t) => {
        g2.append('line')
          .attr('x1', 0).attr('y1', yScaleDC(t))
          .attr('x2', plotW).attr('y2', yScaleDC(t))
          .attr('stroke', border).attr('stroke-width', 0.5).attr('opacity', 0.4);
      });

      // Axes
      g2.append('line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', plotH)
        .attr('stroke', border).attr('stroke-width', 1.5);
      g2.append('line').attr('x1', 0).attr('y1', plotH).attr('x2', plotW).attr('y2', plotH)
        .attr('stroke', border).attr('stroke-width', 1.5);

      // X-axis ticks
      [2, 5, 10, 20, 30, 50].forEach((t) => {
        const px = xScaleDC(t);
        g2.append('line').attr('x1', px).attr('y1', plotH).attr('x2', px).attr('y2', plotH + 4)
          .attr('stroke', border).attr('stroke-width', 1);
        g2.append('text').attr('x', px).attr('y', plotH + 16).attr('text-anchor', 'middle')
          .attr('font-size', 10).attr('fill', textSubtle).text(t);
      });

      // Y-axis ticks
      yScaleDC.ticks(5).forEach((t) => {
        g2.append('line').attr('x1', -3).attr('y1', yScaleDC(t)).attr('x2', 0).attr('y2', yScaleDC(t))
          .attr('stroke', border).attr('stroke-width', 1);
        g2.append('text').attr('x', -8).attr('y', yScaleDC(t)).attr('text-anchor', 'end')
          .attr('dominant-baseline', 'middle').attr('font-size', 10).attr('fill', textSubtle)
          .text(t.toFixed(1));
      });

      // Axis labels
      const xAxisLabel = config.context?.axes?.x ?? 'Audio features (dimensions)';
      const yAxisLabel = config.context?.axes?.y ?? 'Average neighbour distance';
      g2.append('text').attr('x', plotW / 2).attr('y', plotH + 38)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text(xAxisLabel);
      g2.append('text')
        .attr('transform', `translate(-40,${plotH / 2}) rotate(-90)`)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text(yAxisLabel);

      const lineGenDC = d3.line<[number, number]>()
        .x((d) => d[0]).y((d) => d[1])
        .defined((d) => isFinite(d[1]))
        .curve(d3.curveCatmullRom);

      if (!dcShowContrast) {
        // Two curves: nearest and farthest
        const nearPts: [number, number][] = dims.map((d, i) => [xScaleDC(d), yScaleDC(dataset.nearestMean[i])]);
        const farPts: [number, number][]  = dims.map((d, i) => [xScaleDC(d), yScaleDC(dataset.farthestMean[i])]);

        // Shaded band between curves
        const bandD = [
          ...dims.map((d, i) => `${i === 0 ? 'M' : 'L'} ${xScaleDC(d)} ${yScaleDC(dataset.nearestMean[i])}`),
          ...[...dims].reverse().map((d, ri) => `L ${xScaleDC(d)} ${yScaleDC(dataset.farthestMean[dims.length - 1 - ri])}`),
          'Z',
        ].join(' ');
        g2.append('path').attr('d', bandD).attr('fill', colorA).attr('opacity', 0.07);

        g2.append('path').datum(nearPts).attr('d', lineGenDC)
          .attr('stroke', colorA).attr('stroke-width', 2.5)
          .attr('fill', 'none').attr('stroke-linecap', 'round');
        g2.append('path').datum(farPts).attr('d', lineGenDC)
          .attr('stroke', '#e07b54').attr('stroke-width', 2.5)
          .attr('fill', 'none').attr('stroke-linecap', 'round');

        // Legend
        g2.append('circle').attr('cx', 8).attr('cy', 10).attr('r', 5).attr('fill', colorA);
        g2.append('text').attr('x', 18).attr('y', 10).attr('dominant-baseline', 'middle')
          .attr('font-size', 10).attr('fill', textMuted).text('Nearest neighbour');
        g2.append('circle').attr('cx', 8).attr('cy', 26).attr('r', 5).attr('fill', '#e07b54');
        g2.append('text').attr('x', 18).attr('y', 26).attr('dominant-baseline', 'middle')
          .attr('font-size', 10).attr('fill', textMuted).text('Farthest neighbour');
      } else {
        // Single contrast ratio curve
        const contrastPts: [number, number][] = dims.map((d, i) => [xScaleDC(d), yScaleDC(dataset.contrast[i])]);
        g2.append('path').datum(contrastPts).attr('d', lineGenDC)
          .attr('stroke', '#7cc47c').attr('stroke-width', 2.5)
          .attr('fill', 'none').attr('stroke-linecap', 'round');

        // Reference threshold at y=0.5
        const refY = yScaleDC(0.5);
        if (refY >= 0 && refY <= plotH) {
          g2.append('line')
            .attr('x1', 0).attr('y1', refY).attr('x2', plotW).attr('y2', refY)
            .attr('stroke', border).attr('stroke-width', 1.5).attr('stroke-dasharray', '5,4');
          g2.append('text').attr('x', 6).attr('y', refY - 5)
            .attr('font-size', 9).attr('fill', textSubtle).text('Practical reliability threshold');
        }

        // Legend
        g2.append('circle').attr('cx', 8).attr('cy', 10).attr('r', 5).attr('fill', '#7cc47c');
        g2.append('text').attr('x', 18).attr('y', 10).attr('dominant-baseline', 'middle')
          .attr('font-size', 10).attr('fill', textMuted).text('Relative contrast ratio');
      }

      return;
    }

    // ── Histogram mode (feature-engineering playground) ──────────────────────
    if (isHistogramMode) {
      if (histTransformation === 'bin_era') {
        // Categorical bar chart — property count by construction era
        const eras: string[]   = ['Pre-war', 'Post-war', 'Modern', 'New build'];
        const eraColors        = [colorB, colorA, textMuted, colorDomain4];
        const counts           = [0, 0, 0, 0];
        for (const yr of HIST_YEARS) {
          if (yr < 1939) counts[0]++;
          else if (yr < 1979) counts[1]++;
          else if (yr < 2000) counts[2]++;
          else counts[3]++;
        }
        const maxCnt   = Math.max(...counts);
        const xBand    = d3.scaleBand<string>().domain(eras).range([0, innerW]).padding(0.28);
        const yHist    = d3.scaleLinear([0, maxCnt * 1.18], [innerH, 0]);

        g.append('line').attr('x1', 0).attr('y1', innerH).attr('x2', innerW).attr('y2', innerH)
          .attr('stroke', border).attr('stroke-width', 1);

        eras.forEach((era, i) => {
          const bx  = xBand(era) ?? 0;
          const bw  = xBand.bandwidth();
          const byt = yHist(counts[i]);
          g.append('rect')
            .attr('x', bx).attr('y', byt).attr('width', bw).attr('height', innerH - byt)
            .attr('fill', eraColors[i]).attr('opacity', 0.68).attr('rx', 3);
          g.append('text')
            .attr('x', bx + bw / 2).attr('y', innerH + 16).attr('text-anchor', 'middle')
            .attr('font-size', Math.max(9, innerW * 0.022)).attr('fill', textMuted).text(era);
          g.append('text')
            .attr('x', bx + bw / 2).attr('y', byt - 5).attr('text-anchor', 'middle')
            .attr('font-size', 10).attr('fill', textSubtle).text(counts[i].toString());
        });

        g.append('text').attr('x', innerW / 2).attr('y', -10)
          .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textSubtle)
          .text('Properties by construction era — four discrete groups');
        return;
      }

      // Continuous transformation histogram
      const transformFn: (v: number) => number =
        histTransformation === 'log'    ? (v) => Math.log10(v) :
        histTransformation === 'log1p'  ? (v) => Math.log10(v + 1) :
        histTransformation === 'square' ? (v) => (v / 1e6) * (v / 1e6) :
        (v) => v; // none — raw price

      const data    = HIST_PRICES.map(transformFn).filter(isFinite);
      const ext     = d3.extent(data) as [number, number];
      const numBins = histBinCount;
      const step    = (ext[1] - ext[0]) / numBins;
      const thresholds = d3.range(ext[0], ext[1], step);
      const bins    = d3.bin().thresholds(thresholds)(data);
      const xHist   = d3.scaleLinear(ext, [0, innerW]);
      const maxLen  = d3.max(bins, (b) => b.length) ?? 1;
      const yHist   = d3.scaleLinear([0, maxLen * 1.15], [innerH, 0]);

      // Axes
      g.append('line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', innerH)
        .attr('stroke', border).attr('stroke-width', 1);
      g.append('line').attr('x1', 0).attr('y1', innerH).attr('x2', innerW).attr('y2', innerH)
        .attr('stroke', border).attr('stroke-width', 1);

      // Bars
      bins.forEach((bin) => {
        if (bin.x0 == null || bin.x1 == null || bin.length === 0) return;
        const bx = xHist(bin.x0);
        const bw = Math.max(1, xHist(bin.x1) - xHist(bin.x0) - 1);
        g.append('rect')
          .attr('x', bx).attr('y', yHist(bin.length)).attr('width', bw)
          .attr('height', innerH - yHist(bin.length))
          .attr('fill', colorA).attr('opacity', 0.70).attr('rx', 1);
      });

      // X-axis ticks
      xHist.ticks(6).forEach((tick) => {
        const px = xHist(tick);
        g.append('line').attr('x1', px).attr('y1', innerH).attr('x2', px).attr('y2', innerH + 4)
          .attr('stroke', border).attr('stroke-width', 0.5);
        const lbl =
          histTransformation === 'none'   ? `\u00a3${(tick / 1e3).toFixed(0)}k` :
          histTransformation === 'square' ? tick.toFixed(1) :
          tick.toFixed(2);
        g.append('text').attr('x', px).attr('y', innerH + 16).attr('text-anchor', 'middle')
          .attr('font-size', 9).attr('fill', textSubtle).text(lbl);
      });

      // X-axis label
      const xLabels: Record<string, string> = {
        none:   'Sale price',
        log:    'log\u2081\u2080(price)',
        log1p:  'log\u2081\u2080(price + 1)',
        square: 'Price\u00b2 (scaled)',
      };
      g.append('text').attr('x', innerW / 2).attr('y', innerH + 38)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text(xLabels[histTransformation] ?? 'Value');

      // Normal curve overlay
      if (histShowCurve) {
        const mean = d3.mean(data) ?? 0;
        const std  = d3.deviation(data) ?? 1;
        const bw   = (ext[1] - ext[0]) / numBins;
        const normScale = data.length * bw;
        const curvePts: [number, number][] = d3.range(0, 200).map((i) => {
          const x = ext[0] + (i / 199) * (ext[1] - ext[0]);
          const z = (x - mean) / std;
          const density = Math.exp(-0.5 * z * z) / (std * Math.sqrt(2 * Math.PI));
          return [xHist(x), yHist(density * normScale)];
        });
        const lg = d3.line<[number, number]>().x((d) => d[0]).y((d) => d[1])
          .defined((d) => isFinite(d[1]));
        g.append('path').datum(curvePts).attr('d', lg)
          .attr('stroke', colorA).attr('stroke-width', 2.5).attr('fill', 'none').attr('opacity', 0.9);
      }

      // Title
      const titles: Record<string, string> = {
        none:   'Raw prices \u2014 right-skewed',
        log:    'log\u2081\u2080(price) \u2014 approximately Gaussian',
        log1p:  'log\u2081\u2080(price + 1) \u2014 zero-safe log',
        square: 'price\u00b2 \u2014 amplified right skew',
      };
      g.append('text').attr('x', innerW / 2).attr('y', -8)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textSubtle)
        .text(titles[histTransformation] ?? 'Distribution');

      return;
    }

    // ── CV error mode ─────────────────────────────────────────────────────────
    if (isCVErrorMode) {
      type CVModelData = { mean: number[]; std: number[] };
      type CVInlineData = {
        kValues: number[];
        logistic: CVModelData;
        tree: CVModelData;
        knn: CVModelData;
      };

      const inlineData = config.dataSource.inlineData as CVInlineData;
      const kValues = inlineData.kValues;
      const modelKey = cvModelType as keyof CVInlineData;
      const modelData: CVModelData =
        (typeof inlineData[modelKey] === 'object' && inlineData[modelKey] !== null && 'mean' in (inlineData[modelKey] as object))
          ? (inlineData[modelKey] as CVModelData)
          : inlineData.logistic;

      const allMean = modelData.mean;
      const allStd  = modelData.std;

      const xMargin = { left: 56, right: 28, top: 28, bottom: 56 };
      const plotW = innerW - xMargin.left - xMargin.right;
      const plotH = innerH - xMargin.top - xMargin.bottom;

      const xScaleCV = d3.scaleLinear([2, 20], [0, plotW]);

      const yMax = Math.max(...allMean.map((m, i) => m + allStd[i])) * 1.15;
      const yMin = Math.max(0, Math.min(...allMean.map((m, i) => m - allStd[i])) * 0.88);
      const yScaleCV = d3.scaleLinear([yMin, yMax], [plotH, 0]);

      const g2 = g.append('g').attr('transform', `translate(${xMargin.left},${xMargin.top})`);

      const bgElevated = style.getPropertyValue('--color-bg-elevated').trim() || '#2a2420';
      g2.append('rect').attr('width', plotW).attr('height', plotH)
        .attr('fill', bgElevated).attr('rx', 3);

      yScaleCV.ticks(5).forEach((t) => {
        g2.append('line')
          .attr('x1', 0).attr('y1', yScaleCV(t))
          .attr('x2', plotW).attr('y2', yScaleCV(t))
          .attr('stroke', border).attr('stroke-width', 0.5).attr('opacity', 0.4);
      });

      g2.append('line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', plotH)
        .attr('stroke', border).attr('stroke-width', 1.5);
      g2.append('line').attr('x1', 0).attr('y1', plotH).attr('x2', plotW).attr('y2', plotH)
        .attr('stroke', border).attr('stroke-width', 1.5);

      // X-axis ticks at specific k values
      [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20].forEach((k) => {
        const px = xScaleCV(k);
        g2.append('line').attr('x1', px).attr('y1', plotH).attr('x2', px).attr('y2', plotH + 4)
          .attr('stroke', border).attr('stroke-width', 0.8);
        if ([2, 5, 10, 15, 20].includes(k)) {
          g2.append('text').attr('x', px).attr('y', plotH + 16).attr('text-anchor', 'middle')
            .attr('font-size', 10).attr('fill', textSubtle).text(String(k));
        }
      });

      yScaleCV.ticks(5).forEach((t) => {
        g2.append('line').attr('x1', -3).attr('y1', yScaleCV(t)).attr('x2', 0).attr('y2', yScaleCV(t))
          .attr('stroke', border).attr('stroke-width', 1);
        g2.append('text').attr('x', -8).attr('y', yScaleCV(t)).attr('text-anchor', 'end')
          .attr('dominant-baseline', 'middle').attr('font-size', 10).attr('fill', textSubtle)
          .text(`${(t * 100).toFixed(0)}%`);
      });

      g2.append('text').attr('x', plotW / 2).attr('y', plotH + 42)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text('Number of folds (k)');
      g2.append('text')
        .attr('transform', `translate(-44,${plotH / 2}) rotate(-90)`)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text('CV error (1 − accuracy)');

      const lineGenCV = d3.line<[number, number]>()
        .x((d) => d[0]).y((d) => d[1])
        .curve(d3.curveCatmullRom);

      const meanPts:  [number, number][] = kValues.map((k, i) => [xScaleCV(k), yScaleCV(allMean[i])]);
      const upperPts: [number, number][] = kValues.map((k, i) => [xScaleCV(k), yScaleCV(allMean[i] + allStd[i])]);
      const lowerPts: [number, number][] = kValues.map((k, i) => [xScaleCV(k), yScaleCV(allMean[i] - allStd[i])]);

      if (cvShowStdBand) {
        const bandD = [
          ...kValues.map((k, i) => `${i === 0 ? 'M' : 'L'} ${xScaleCV(k).toFixed(1)} ${yScaleCV(allMean[i] + allStd[i]).toFixed(1)}`),
          ...[...kValues].reverse().map((k, ri) => {
            const origIdx = kValues.length - 1 - ri;
            return `L ${xScaleCV(k).toFixed(1)} ${yScaleCV(allMean[origIdx] - allStd[origIdx]).toFixed(1)}`;
          }),
          'Z',
        ].join(' ');
        g2.append('path').attr('d', bandD).attr('fill', colorA).attr('opacity', 0.13);

        g2.append('path').datum(upperPts).attr('d', lineGenCV)
          .attr('stroke', colorA).attr('stroke-width', 1.2)
          .attr('fill', 'none').attr('stroke-dasharray', '3,3').attr('opacity', 0.55);
        g2.append('path').datum(lowerPts).attr('d', lineGenCV)
          .attr('stroke', colorA).attr('stroke-width', 1.2)
          .attr('fill', 'none').attr('stroke-dasharray', '3,3').attr('opacity', 0.55);
      }

      g2.append('path').datum(meanPts).attr('d', lineGenCV)
        .attr('stroke', colorA).attr('stroke-width', 2.5)
        .attr('fill', 'none').attr('stroke-linecap', 'round');

      // Vertical hairline at current kFolds — find nearest data point
      const nearestIdx = kValues.reduce((closest, k, i) =>
        Math.abs(k - cvKFolds) < Math.abs(kValues[closest] - cvKFolds) ? i : closest, 0);
      const hairlineX = xScaleCV(cvKFolds);

      g2.append('line')
        .attr('x1', hairlineX).attr('y1', 0)
        .attr('x2', hairlineX).attr('y2', plotH)
        .attr('stroke', colorB).attr('stroke-width', 1.5)
        .attr('stroke-dasharray', '4,3');

      const meanAtK = allMean[nearestIdx];
      const stdAtK  = allStd[nearestIdx];
      const labelX  = hairlineX < plotW * 0.62 ? hairlineX + 8 : hairlineX - 8;
      const labelAnchor = hairlineX < plotW * 0.62 ? 'start' : 'end';

      g2.append('text').attr('x', labelX).attr('y', yScaleCV(meanAtK) - 12)
        .attr('fill', colorB).attr('font-size', 10).attr('text-anchor', labelAnchor)
        .attr('font-family', 'var(--font-mono, monospace)')
        .text(`k=${cvKFolds}: ${(meanAtK * 100).toFixed(1)}% ± ${(stdAtK * 100).toFixed(1)}%`);

      // Legend
      g2.append('circle').attr('cx', 8).attr('cy', 10).attr('r', 5).attr('fill', colorA);
      g2.append('text').attr('x', 18).attr('y', 10).attr('dominant-baseline', 'middle')
        .attr('font-size', 10).attr('fill', textMuted).text('Mean CV error');
      if (cvShowStdBand) {
        g2.append('rect').attr('x', 3).attr('y', 22).attr('width', 10).attr('height', 8)
          .attr('fill', colorA).attr('opacity', 0.25);
        g2.append('text').attr('x', 18).attr('y', 26).attr('dominant-baseline', 'middle')
          .attr('font-size', 10).attr('fill', textMuted).text('\u00b11 std band');
      }

      const modelLabels: Record<string, string> = { logistic: 'Logistic regression', tree: 'Decision tree', knn: 'k-NN' };
      g2.append('text').attr('x', plotW - 4).attr('y', 12)
        .attr('text-anchor', 'end').attr('font-size', 10).attr('fill', textSubtle)
        .text(modelLabels[cvModelType] ?? cvModelType);

      return;
    }

    // ── OCEAN NAVIGATION CHART ───────────────────────────────────────────────
    const OCEAN_BG = '#0a2a3a';
    const COLOR_WIND      = '#5ba4cf';
    const COLOR_CURRENT   = '#52b788';
    const COLOR_RESULTANT = '#f4a261';
    const SCALAR_BLUE     = '#4a9eff';

    // Full-SVG ocean background, inserted before defs so it sits behind everything
    svg.insert('rect', 'defs')
      .attr('x', 0).attr('y', 0)
      .attr('width', '100%').attr('height', '100%')
      .attr('fill', OCEAN_BG);

    // Ocean-specific arrowhead markers
    function addOceanArrow(id: string, fill: string, mw: number, mh: number) {
      defs.append('marker')
        .attr('id', id)
        .attr('viewBox', '0 -5 10 10')
        .attr('refX', 8)
        .attr('refY', 0)
        .attr('markerWidth', mw)
        .attr('markerHeight', mh)
        .attr('orient', 'auto')
        .append('path')
        .attr('d', 'M0,-5L10,0L0,5')
        .attr('fill', fill);
    }
    addOceanArrow('oc-wind',     COLOR_WIND,      10, 7);
    addOceanArrow('oc-current',  COLOR_CURRENT,   10, 7);
    addOceanArrow('oc-resultant',COLOR_RESULTANT, 12, 9);
    addOceanArrow('oc-scalar',   SCALAR_BLUE,     10, 7);

    // ── Wave texture ──────────────────────────────────────────────────────────
    const waveCount = 14;
    const amplitude = 4;
    const wavelength = innerW / 3;
    const waveLineGen = d3.line<[number, number]>()
      .x((d) => d[0])
      .y((d) => d[1])
      .curve(d3.curveCatmullRom);

    for (let row = 0; row <= waveCount; row++) {
      const rowY = (row / waveCount) * innerH;
      const phaseOffset = row * 0.7;
      const wavePoints: [number, number][] = d3.range(0, 81).map((i) => {
        const wx = (i / 80) * innerW;
        const wy = rowY + amplitude * Math.sin((wx / wavelength) * 2 * Math.PI + phaseOffset);
        return [wx, wy];
      });
      g.append('path')
        .datum(wavePoints)
        .attr('d', waveLineGen)
        .attr('stroke', 'rgba(255,255,255,0.06)')
        .attr('stroke-width', 1)
        .attr('fill', 'none');
    }

    // ── Compass grid (centre H + V lines only) ────────────────────────────────
    const ox = xScale(0);
    const oy = yScale(0);

    g.append('line')
      .attr('x1', 0).attr('y1', oy)
      .attr('x2', innerW).attr('y2', oy)
      .attr('stroke', 'rgba(255,255,255,0.15)')
      .attr('stroke-width', 1);
    g.append('line')
      .attr('x1', ox).attr('y1', 0)
      .attr('x2', ox).attr('y2', innerH)
      .attr('stroke', 'rgba(255,255,255,0.15)')
      .attr('stroke-width', 1);

    g.append('text')
      .attr('x', innerW - 4).attr('y', oy - 6)
      .attr('fill', 'rgba(255,255,255,0.4)').attr('font-size', 10)
      .attr('text-anchor', 'end')
      .text('East →');
    g.append('text')
      .attr('x', ox + 6).attr('y', 14)
      .attr('fill', 'rgba(255,255,255,0.4)').attr('font-size', 10)
      .text('↑ North');

    // ── Boat at origin ────────────────────────────────────────────────────────
    const boatG = g.append('g').attr('transform', `translate(${ox}, ${oy})`);
    boatG.append('path')
      .attr('d', 'M -8,5 C -10,5 -10,-5 0,-6 C 10,-5 10,5 8,5 Z')
      .attr('fill', '#f0e6d3')
      .attr('stroke', 'rgba(0,0,0,0.3)')
      .attr('stroke-width', 0.5);
    boatG.append('line')
      .attr('x1', 0).attr('y1', -6)
      .attr('x2', 0).attr('y2', -14)
      .attr('stroke', '#f0e6d3')
      .attr('stroke-width', 1);
    boatG.append('path')
      .attr('d', 'M 0,-13 L 7,-6 L 0,-6 Z')
      .attr('fill', '#e8d5b7')
      .attr('stroke', 'rgba(0,0,0,0.3)')
      .attr('stroke-width', 0.5);
    boatG.append('text')
      .attr('x', 0).attr('y', 20)
      .attr('fill', 'rgba(255,255,255,0.6)')
      .attr('font-size', 10)
      .attr('text-anchor', 'middle')
      .text('Boat');

    // ── Mode-specific layer ───────────────────────────────────────────────────
    const aTipX = xScale(vecAx);
    const aTipY = yScale(vecAy);
    const bTipX = xScale(vecBx);
    const bTipY = yScale(vecBy);

    if (displayMode === 'addition') {
      const sumX = vecAx + vecBx;
      const sumY = vecAy + vecBy;
      const sumTipX = xScale(sumX);
      const sumTipY = yScale(sumY);

      // Dashed parallelogram construction lines (no arrowhead)
      g.append('line')
        .attr('x1', aTipX).attr('y1', aTipY)
        .attr('x2', sumTipX).attr('y2', sumTipY)
        .attr('stroke', 'rgba(255,255,255,0.2)')
        .attr('stroke-width', 1)
        .attr('stroke-dasharray', '4,4');
      g.append('line')
        .attr('x1', bTipX).attr('y1', bTipY)
        .attr('x2', sumTipX).attr('y2', sumTipY)
        .attr('stroke', 'rgba(255,255,255,0.2)')
        .attr('stroke-width', 1)
        .attr('stroke-dasharray', '4,4');

      // Resultant arrow
      g.append('line')
        .attr('x1', ox).attr('y1', oy)
        .attr('x2', sumTipX).attr('y2', sumTipY)
        .attr('stroke', COLOR_RESULTANT)
        .attr('stroke-width', 4)
        .attr('stroke-linecap', 'round')
        .attr('marker-end', 'url(#oc-resultant)');
      g.append('text')
        .attr('x', sumTipX + 10).attr('y', sumTipY - 6)
        .attr('fill', COLOR_RESULTANT).attr('font-size', 11).attr('font-weight', 'bold')
        .text('Where the boat moves');
    }

    if (displayMode === 'dot-product') {
      const magA = Math.sqrt(vecAx ** 2 + vecAy ** 2);
      if (magA > 0.01) {
        // Projection of B onto A (foot of perpendicular from B tip onto A line)
        const dot = vecAx * vecBx + vecAy * vecBy;
        const projScalar = dot / (magA * magA);
        const projX = projScalar * vecAx;
        const projY = projScalar * vecAy;
        const projTipX = xScale(projX);
        const projTipY = yScale(projY);

        // Dashed line from B tip to projection foot
        g.append('line')
          .attr('x1', bTipX).attr('y1', bTipY)
          .attr('x2', projTipX).attr('y2', projTipY)
          .attr('stroke', 'rgba(255,255,255,0.35)')
          .attr('stroke-width', 1)
          .attr('stroke-dasharray', '3,3');
        // Foot circle
        g.append('circle')
          .attr('cx', projTipX).attr('cy', projTipY)
          .attr('r', 3)
          .attr('fill', 'rgba(255,255,255,0.5)');
        // Label at midpoint of projection line
        const midX = (bTipX + projTipX) / 2 + 8;
        const midY = (bTipY + projTipY) / 2;
        g.append('text')
          .attr('x', midX).attr('y', midY)
          .attr('fill', 'rgba(255,255,255,0.6)').attr('font-size', 10)
          .text('How much current helps wind direction');
      }
    }

    if (displayMode === 'cosine-similarity') {
      const magA = Math.sqrt(vecAx ** 2 + vecAy ** 2);
      const magB = Math.sqrt(vecBx ** 2 + vecBy ** 2);
      if (magA > 0.01 && magB > 0.01) {
        const angleA = Math.atan2(yScale(vecAy) - oy, xScale(vecAx) - ox);
        const angleB = Math.atan2(yScale(vecBy) - oy, xScale(vecBx) - ox);
        const arcR = Math.min(innerW, innerH) * 0.15;

        let diff = angleB - angleA;
        while (diff > Math.PI) diff -= 2 * Math.PI;
        while (diff < -Math.PI) diff += 2 * Math.PI;
        const sweep = diff > 0 ? 1 : 0;
        const largeArc = Math.abs(diff) > Math.PI ? 1 : 0;
        const x1 = ox + arcR * Math.cos(angleA);
        const y1 = oy + arcR * Math.sin(angleA);
        const x2 = ox + arcR * Math.cos(angleB);
        const y2 = oy + arcR * Math.sin(angleB);
        const midAngle = angleA + diff / 2;

        g.append('path')
          .attr('d', `M ${ox} ${oy} L ${x1} ${y1} A ${arcR} ${arcR} 0 ${largeArc} ${sweep} ${x2} ${y2} Z`)
          .attr('fill', COLOR_WIND).attr('opacity', 0.15);
        const labelR = arcR + 18;
        g.append('text')
          .attr('x', ox + Math.cos(midAngle) * labelR)
          .attr('y', oy + Math.sin(midAngle) * labelR)
          .attr('fill', 'rgba(255,255,255,0.5)').attr('font-size', 10)
          .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
          .text('Alignment angle');
      }
    }

    // ── Draggable Wind and Current arrows ─────────────────────────────────────
    const svgEl = svgRef.current;

    function drawOceanVector(
      color: string,
      tipX: number,
      tipY: number,
      arrowMarkerId: string,
      label: string,
      paramX: string,
      paramY: string,
    ) {
      g.append('line')
        .attr('x1', ox).attr('y1', oy)
        .attr('x2', tipX).attr('y2', tipY)
        .attr('stroke', color).attr('stroke-width', 3)
        .attr('stroke-linecap', 'round')
        .attr('marker-end', `url(#${arrowMarkerId})`);

      const drag = d3.drag<SVGCircleElement, unknown>()
        .on('drag', function (event) {
          if (!svgEl) return;
          const [px, py] = d3.pointer(event.sourceEvent ?? event, svgEl);
          const gx = px - MARGIN.left;
          const gy = py - MARGIN.top;
          const nx = Math.max(-AXIS_RANGE, Math.min(AXIS_RANGE, xScale.invert(gx)));
          const ny = Math.max(-AXIS_RANGE, Math.min(AXIS_RANGE, yScale.invert(gy)));
          setParameterRef.current(paramX, Math.round(nx * 10) / 10);
          setParameterRef.current(paramY, Math.round(ny * 10) / 10);
        });

      g.append('circle')
        .attr('cx', tipX).attr('cy', tipY)
        .attr('r', 7).attr('fill', color).attr('opacity', 0.85)
        .attr('cursor', 'grab')
        .call(drag);

      g.append('text')
        .attr('x', tipX + 10).attr('y', tipY - 5)
        .attr('fill', color).attr('font-size', 12).attr('font-weight', 'bold')
        .text(label);
    }

    drawOceanVector(COLOR_WIND, aTipX, aTipY, 'oc-wind', 'Wind', 'vec_a_x', 'vec_a_y');

    if (displayMode !== 'scalar-multiplication') {
      drawOceanVector(COLOR_CURRENT, bTipX, bTipY, 'oc-current', 'Current', 'vec_b_x', 'vec_b_y');
    }

    // ── Scalar multiplication mode ────────────────────────────────────────────
    if (displayMode === 'scalar-multiplication') {
      const scaledTipX = xScale(vecAx * scalarValue);
      const scaledTipY = yScale(vecAy * scalarValue);
      g.append('line')
        .attr('x1', ox).attr('y1', oy)
        .attr('x2', scaledTipX).attr('y2', scaledTipY)
        .attr('stroke', SCALAR_BLUE).attr('stroke-width', 3)
        .attr('stroke-linecap', 'round')
        .attr('marker-end', 'url(#oc-scalar)');
      g.append('circle')
        .attr('cx', scaledTipX).attr('cy', scaledTipY)
        .attr('r', 6).attr('fill', SCALAR_BLUE).attr('opacity', 0.85);
      g.append('text')
        .attr('x', scaledTipX + 10).attr('y', scaledTipY - 5)
        .attr('fill', SCALAR_BLUE).attr('font-size', 12).attr('font-weight', 'bold')
        .text(`${scalarValue}× Wind`);
    }

    // ── Dual readout panel (visible in all ocean display modes) ───────────────
    const dot    = vecAx * vecBx + vecAy * vecBy;
    const magA   = Math.sqrt(vecAx ** 2 + vecAy ** 2);
    const magB   = Math.sqrt(vecBx ** 2 + vecBy ** 2);
    const cosSim = (magA > 0.01 && magB > 0.01) ? dot / (magA * magB) : 0;
    const angleDeg = (magA > 0.01 && magB > 0.01)
      ? Math.round(Math.acos(Math.max(-1, Math.min(1, cosSim))) * 180 / Math.PI)
      : 0;
    const panelW = Math.max(110, innerW * 0.28);
    const panelH = 60;
    const panelX = innerW - panelW - 4;
    const panelY = 4;
    g.append('rect')
      .attr('x', panelX).attr('y', panelY)
      .attr('width', panelW).attr('height', panelH)
      .attr('rx', 4)
      .attr('fill', 'rgba(0,0,0,0.55)')
      .attr('stroke', 'rgba(255,255,255,0.15)')
      .attr('stroke-width', 1);
    g.append('text')
      .attr('x', panelX + panelW / 2).attr('y', panelY + 17)
      .attr('fill', COLOR_WIND).attr('font-size', 11)
      .attr('text-anchor', 'middle')
      .attr('font-family', 'var(--font-mono, monospace)')
      .text(`a·b = ${dot.toFixed(2)}`);
    g.append('text')
      .attr('x', panelX + panelW / 2).attr('y', panelY + 35)
      .attr('fill', SCALAR_BLUE).attr('font-size', 11)
      .attr('text-anchor', 'middle')
      .attr('font-family', 'var(--font-mono, monospace)')
      .text(`cos sim = ${cosSim.toFixed(2)}`);
    g.append('text')
      .attr('x', panelX + panelW / 2).attr('y', panelY + 53)
      .attr('fill', 'rgba(255,255,255,0.6)').attr('font-size', 11)
      .attr('text-anchor', 'middle')
      .attr('font-family', 'var(--font-mono, monospace)')
      .text(`θ = ${angleDeg}°`);

  }, [vecAx, vecAy, vecBx, vecBy, displayMode, scalarValue, containerWidth,
      isDerivativeMode, fnId, xPosition, showTangent, showDerivValue, showGdStep,
      isChainRuleMode, outerFnId, innerFnId, showComponents, compositionDepth,
      isHistogramMode, histTransformation, histShowCurve, histBinCount,
      isDistanceConcentrationMode, dcNumSongs, dcMetric, dcShowContrast,
      isCVErrorMode, cvKFolds, cvModelType, cvShowStdBand]);

  useEffect(() => {
    draw();
  }, [draw]);

  useEffect(() => {
    const observer = new MutationObserver(() => draw());
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    return () => observer.disconnect();
  }, [draw]);

  return (
    <div ref={containerRef} className="w-full">
      <div style={{ position: 'relative', paddingBottom: '100%' }}>
        <svg
          ref={svgRef}
          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block' }}
          role="img"
          aria-label={config.a11yDescription}
        />
        <noscript>
          <p className="p-4 text-sm text-[var(--color-text-muted)]">{config.noscriptFallback}</p>
        </noscript>
      </div>
    </div>
  );
}
