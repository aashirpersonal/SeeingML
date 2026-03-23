import { useMemo, useRef, useEffect, useCallback } from 'react';
import * as d3 from 'd3';
import { gradientDescent } from '@lib/engines/browser-math';
import type { SurfaceType, DescentPoint } from '@lib/engines/browser-math';
import { lossSurface, SURFACE_FNS } from '@lib/generators/lossSurface';
import { useContainerSize } from '@lib/hooks/useContainerSize';
import type { PlaygroundContent } from '@lib/types';

// Fixed starting position for the original gradient-descent mode.
const START_X = 2.0;
const START_Y = 2.0;
const RESOLUTION = 50;
const MARGIN = { top: 12, right: 12, bottom: 12, left: 12 };

interface GradientDescentPlaygroundProps {
  config: PlaygroundContent;
  values: Record<string, unknown>;
  setParameter: (id: string, value: unknown) => void;
}

export function GradientDescentPlayground({
  config,
  values,
  setParameter,
}: GradientDescentPlaygroundProps) {
  const learningRate = values['learning_rate'] as number;
  const lossFunction = values['loss_function'] as SurfaceType;
  const steps = values['steps'] as number;
  const showGradient = values['show_gradient'] as boolean;

  // Explorer mode (Chapter 2 — the-gradient): detected by both x-position and y-position params.
  const isGradientExplorerMode = useMemo(
    () =>
      config.parameters.some((p) => p.id === 'x-position') &&
      config.parameters.some((p) => p.id === 'y-position'),
    [config],
  );

  const surfaceType = (values['surface_type'] as SurfaceType) ?? 'bowl';
  const xPos = (values['x-position'] as number) ?? 0;
  const yPos = (values['y-position'] as number) ?? 0;
  const showContours = (values['show_contours'] as boolean) ?? true;

  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const { width: containerWidth } = useContainerSize(containerRef);

  // Stable ref so drag callbacks never close over a stale setParameter.
  const setParameterRef = useRef(setParameter);
  useEffect(() => {
    setParameterRef.current = setParameter;
  }, [setParameter]);

  const activeSurface: SurfaceType = isGradientExplorerMode
    ? (surfaceType ?? 'bowl')
    : (lossFunction ?? 'bowl');

  const { surfacePoints, descentPath } = useMemo(() => {
    const sp = lossSurface({ type: activeSurface, resolution: RESOLUTION });
    const dp: DescentPoint[] = isGradientExplorerMode
      ? []
      : gradientDescent({
          surfaceType: lossFunction ?? 'bowl',
          learningRate,
          startX: START_X,
          startY: START_Y,
          steps: steps ?? 20,
        });
    return { surfacePoints: sp, descentPath: dp };
  }, [activeSurface, isGradientExplorerMode, lossFunction, learningRate, steps]);

  const draw = useCallback(() => {
    if (!svgRef.current || containerWidth === 0) return;

    const innerW = containerWidth - MARGIN.left - MARGIN.right;
    const innerH = containerWidth - MARGIN.top - MARGIN.bottom; // square: height = width

    // Read CSS vars so colours update when theme changes.
    const style = getComputedStyle(document.documentElement);
    const accent = style.getPropertyValue('--color-accent').trim();
    const domain5 = style.getPropertyValue('--color-domain-5').trim();
    const textMuted = style.getPropertyValue('--color-text-muted').trim();
    const textSubtle = style.getPropertyValue('--color-text-subtle').trim();
    const border = style.getPropertyValue('--color-border').trim();

    const svg = d3.select(svgRef.current);
    svg.selectAll('*').remove();

    const defs = svg.append('defs');

    if (showGradient && !isGradientExplorerMode) {
      defs
        .append('marker')
        .attr('id', 'gd-arrowhead')
        .attr('viewBox', '0 -5 10 10')
        .attr('refX', 8)
        .attr('refY', 0)
        .attr('markerWidth', 6)
        .attr('markerHeight', 6)
        .attr('orient', 'auto')
        .append('path')
        .attr('d', 'M0,-5L10,0L0,5')
        .attr('fill', accent);
    }

    if (isGradientExplorerMode && showGradient) {
      defs
        .append('marker')
        .attr('id', 'gd-uphill')
        .attr('viewBox', '0 -5 10 10')
        .attr('refX', 8)
        .attr('refY', 0)
        .attr('markerWidth', 5)
        .attr('markerHeight', 5)
        .attr('orient', 'auto')
        .append('path')
        .attr('d', 'M0,-5L10,0L0,5')
        .attr('fill', accent);
      defs
        .append('marker')
        .attr('id', 'gd-downhill')
        .attr('viewBox', '0 -5 10 10')
        .attr('refX', 8)
        .attr('refY', 0)
        .attr('markerWidth', 5)
        .attr('markerHeight', 5)
        .attr('orient', 'auto')
        .append('path')
        .attr('d', 'M0,-5L10,0L0,5')
        .attr('fill', domain5);
    }

    const g = svg.append('g').attr('transform', `translate(${MARGIN.left},${MARGIN.top})`);

    // ── Contour layer (both modes; skipped in explorer when showContours=false) ─
    if (!isGradientExplorerMode || showContours) {
      const zValues = surfacePoints.map((p) => p.z);
      const thresholds = d3.range(0, 1.05, 0.08);
      const contourData = d3
        .contours()
        .size([RESOLUTION, RESOLUTION])
        .thresholds(thresholds)(zValues);

      const geoProjection = d3.geoTransform({
        point(px, py) {
          this.stream.point((px / RESOLUTION) * innerW, (py / RESOLUTION) * innerH);
        },
      });
      const geoPath = d3.geoPath(geoProjection);
      const colorScale = d3.scaleSequential(d3.interpolateViridis).domain([0, 1]);

      g.selectAll<SVGPathElement, d3.ContourMultiPolygon>('path.contour')
        .data(contourData)
        .enter()
        .append('path')
        .attr('class', 'contour')
        .attr('d', geoPath)
        .attr('fill', (d) => colorScale(d.value))
        .attr('stroke', border)
        .attr('stroke-width', 0.5);
    }

    const xScale = d3.scaleLinear([-3, 3], [0, innerW]);
    const yScale = d3.scaleLinear([-3, 3], [innerH, 0]);

    if (isGradientExplorerMode) {
      // ── Axes ──────────────────────────────────────────────────────────────
      g.append('line')
        .attr('x1', 0)
        .attr('y1', yScale(0))
        .attr('x2', innerW)
        .attr('y2', yScale(0))
        .attr('stroke', textSubtle)
        .attr('stroke-width', 1)
        .attr('opacity', 0.5);
      g.append('line')
        .attr('x1', xScale(0))
        .attr('y1', 0)
        .attr('x2', xScale(0))
        .attr('y2', innerH)
        .attr('stroke', textSubtle)
        .attr('stroke-width', 1)
        .attr('opacity', 0.5);

      // ── Gradient computation (inline central finite differences) ──────────
      const fn = SURFACE_FNS[activeSurface];
      const eps = 0.001;
      const gX = (fn(xPos + eps, yPos) - fn(xPos - eps, yPos)) / (2 * eps);
      const gY = (fn(xPos, yPos + eps) - fn(xPos, yPos - eps)) / (2 * eps);
      const gradMag = Math.sqrt(gX * gX + gY * gY);

      const ptX = xScale(xPos);
      const ptY = yScale(yPos);

      if (showGradient && gradMag > 0.01) {
        const nX = gX / gradMag;
        const nY = gY / gradMag;
        const arrowPx = Math.min(55, gradMag * 18);
        const stepPx = Math.min(55, gradMag * (learningRate ?? 0.2) * 18);

        // ∇L — uphill arrow
        g.append('line')
          .attr('x1', ptX)
          .attr('y1', ptY)
          .attr('x2', ptX + nX * arrowPx)
          .attr('y2', ptY - nY * arrowPx)
          .attr('stroke', accent)
          .attr('stroke-width', 2.5)
          .attr('marker-end', 'url(#gd-uphill)');
        g.append('text')
          .attr('x', ptX + nX * (arrowPx + 14))
          .attr('y', ptY - nY * (arrowPx + 14))
          .attr('fill', accent)
          .attr('font-size', 11)
          .attr('font-family', 'serif')
          .attr('font-style', 'italic')
          .attr('text-anchor', 'middle')
          .text('∇L');

        // −η∇L — downhill step arrow
        g.append('line')
          .attr('x1', ptX)
          .attr('y1', ptY)
          .attr('x2', ptX - nX * stepPx)
          .attr('y2', ptY + nY * stepPx)
          .attr('stroke', domain5)
          .attr('stroke-width', 2.5)
          .attr('marker-end', 'url(#gd-downhill)');
        g.append('text')
          .attr('x', ptX - nX * (stepPx + 18))
          .attr('y', ptY + nY * (stepPx + 18))
          .attr('fill', domain5)
          .attr('font-size', 11)
          .attr('font-family', 'serif')
          .attr('font-style', 'italic')
          .attr('text-anchor', 'middle')
          .text('−η∇L');
      }

      // ── Draggable point ────────────────────────────────────────────────────
      const svgEl = svgRef.current;
      const dragBehaviour = d3
        .drag<SVGCircleElement, unknown>()
        .on('drag', function (event) {
          if (!svgEl) return;
          const [px, py] = d3.pointer(event.sourceEvent ?? event, svgEl);
          const nx = Math.max(-2.8, Math.min(2.8, xScale.invert(px - MARGIN.left)));
          const ny = Math.max(-2.8, Math.min(2.8, yScale.invert(py - MARGIN.top)));
          setParameterRef.current('x-position', Math.round(nx * 100) / 100);
          setParameterRef.current('y-position', Math.round(ny * 100) / 100);
        });

      g.append('circle')
        .attr('cx', ptX)
        .attr('cy', ptY)
        .attr('r', 8)
        .attr('fill', accent)
        .attr('opacity', 0.85)
        .attr('cursor', 'grab')
        .call(dragBehaviour);

      return; // Explorer mode complete — skip descent path rendering.
    }

    // ── Original gradient-descent mode ────────────────────────────────────────
    const lineGen = d3
      .line<{ x: number; y: number }>()
      .x((d) => xScale(d.x))
      .y((d) => yScale(d.y));

    const pathEl = g
      .append('path')
      .datum(descentPath)
      .attr('fill', 'none')
      .attr('stroke', accent)
      .attr('stroke-width', 2)
      .attr('stroke-linecap', 'round')
      .attr('stroke-linejoin', 'round')
      .attr('d', lineGen);

    const totalLength = (pathEl.node() as SVGPathElement | null)?.getTotalLength() ?? 0;
    if (totalLength > 0) {
      pathEl
        .attr('stroke-dasharray', totalLength)
        .attr('stroke-dashoffset', totalLength)
        .transition()
        .duration(600)
        .ease(d3.easeLinear)
        .attr('stroke-dashoffset', 0);
    }

    g.selectAll<SVGCircleElement, (typeof descentPath)[number]>('circle.step')
      .data(descentPath)
      .enter()
      .append('circle')
      .attr('class', 'step')
      .attr('cx', (d) => xScale(d.x))
      .attr('cy', (d) => yScale(d.y))
      .attr('r', 2.5)
      .attr('fill', textMuted)
      .attr('opacity', (_, i) => (i === 0 ? 1 : 0.5));

    const first = descentPath[0];
    const last = descentPath[descentPath.length - 1];

    if (first) {
      g.append('circle')
        .attr('cx', xScale(first.x))
        .attr('cy', yScale(first.y))
        .attr('r', 5)
        .attr('fill', textMuted)
        .attr('stroke', textSubtle)
        .attr('stroke-width', 1.5);
    }

    if (last) {
      g.append('circle')
        .attr('cx', xScale(last.x))
        .attr('cy', yScale(last.y))
        .attr('r', 5)
        .attr('fill', accent)
        .attr('stroke', textSubtle)
        .attr('stroke-width', 1.5);
    }

    if (showGradient && last) {
      const gradMag = Math.sqrt(last.gradX ** 2 + last.gradY ** 2);
      const arrowPx = Math.min(60, gradMag * 20);
      const normX = gradMag > 0 ? last.gradX / gradMag : 0;
      const normY = gradMag > 0 ? last.gradY / gradMag : 0;

      const ax = xScale(last.x);
      const ay = yScale(last.y);
      const dx = normX * arrowPx;
      const dy = -normY * arrowPx;

      g.append('line')
        .attr('x1', ax)
        .attr('y1', ay)
        .attr('x2', ax + dx)
        .attr('y2', ay + dy)
        .attr('stroke', accent)
        .attr('stroke-width', 2)
        .attr('marker-end', 'url(#gd-arrowhead)');
    }
  }, [
    surfacePoints,
    descentPath,
    showGradient,
    containerWidth,
    isGradientExplorerMode,
    showContours,
    xPos,
    yPos,
    learningRate,
    activeSurface,
  ]);

  useEffect(() => {
    draw();
  }, [draw]);

  // Redraw when theme class changes on <html>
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
