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
  const displayMode = values['display_mode'] as string;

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

  // ── Chain-rule-mode state ─────────────────────────────────────────────────
  const outerFnId = (values['outer-function'] as string) ?? 'sin';
  const innerFnId = (values['inner-function'] as string) ?? 'square';
  const showComponents = (values['show-components'] as boolean) ?? true;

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
    const colorA = style.getPropertyValue('--color-accent').trim() || '#7c6fcd';
    const colorB = style.getPropertyValue('--color-warning').trim() || '#e07b54';
    const domain5 = style.getPropertyValue('--color-domain-5').trim() || '#d4904a';
    const textMuted = style.getPropertyValue('--color-text-muted').trim() || '#888';
    const textSubtle = style.getPropertyValue('--color-text-subtle').trim() || '#aaa';
    const border = style.getPropertyValue('--color-border').trim() || '#333';
    const borderSubtle = style.getPropertyValue('--color-border-subtle').trim() || '#222';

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

      // Composed curve — 200 sampled points
      const composedPoints: [number, number][] = d3.range(0, 200).map((i) => {
        const x = -DERIV_RANGE + i * (2 * DERIV_RANGE / 199);
        const u = inner.f(x);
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

      // Compute derivatives at current x
      const clampedX = Math.max(-DERIV_RANGE + 0.05, Math.min(DERIV_RANGE - 0.05, xPosition));
      const u = inner.f(clampedX);
      const y = outer.f(u);
      const duDx = inner.df(clampedX);
      const dyDu = outer.df(u);
      const dyDx = duDx * dyDu;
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
        const anchor = ptPx < innerW * 0.55 ? 'start' : 'start';
        const baseY = ptPy - 48;
        const lineH = 16;
        const rows = [
          { label: `Inner rate: ×${duDx.toFixed(3)}`, color: colorA },
          { label: `Outer rate: ×${dyDu.toFixed(3)}`, color: colorB },
          { label: `Total rate: ×${dyDx.toFixed(3)}`, color: isVanishing ? domain5 : textMuted },
        ];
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

      return; // skip vector-ops rendering
    }

    // ── OCEAN NAVIGATION CHART ───────────────────────────────────────────────
    const OCEAN_BG = '#0a2a3a';
    const COLOR_WIND = '#5ba4cf';
    const COLOR_CURRENT = '#52b788';
    const COLOR_RESULTANT = '#f4a261';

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
    addOceanArrow('oc-wind', COLOR_WIND, 10, 7);
    addOceanArrow('oc-current', COLOR_CURRENT, 10, 7);
    addOceanArrow('oc-resultant', COLOR_RESULTANT, 12, 9);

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
    drawOceanVector(COLOR_CURRENT, bTipX, bTipY, 'oc-current', 'Current', 'vec_b_x', 'vec_b_y');

  }, [vecAx, vecAy, vecBx, vecBy, displayMode, containerWidth,
      isDerivativeMode, fnId, xPosition, showTangent, showDerivValue,
      isChainRuleMode, outerFnId, innerFnId, showComponents]);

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
