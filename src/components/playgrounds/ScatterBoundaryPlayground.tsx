// LAYOUT RULE: This component renders canvas only. No layout wrappers.
// PlaygroundSection.tsx owns the 3-column layout.

import { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import * as d3 from 'd3';
import { randomClassificationDataset } from '@lib/generators/randomClassificationDataset';
import type { ClassificationPoint } from '@lib/generators/randomClassificationDataset';
import { generatePatientDataset } from '@lib/generators/patientDataset';
import type { PatientPoint } from '@lib/generators/patientDataset';
import { useContainerSize } from '@lib/hooks/useContainerSize';
import type { PlaygroundContent } from '@lib/types';

// ─── Constants ────────────────────────────────────────────────────────────────

const MARGIN = { top: 16, right: 16, bottom: 44, left: 44 };
const ASPECT = 0.88; // rendered height = containerWidth * ASPECT

// CSS custom property names for each class — never hardcoded hex.
const CLASS_COLOR_VARS = [
  '--color-domain-5', // Class 0 — warm amber
  '--color-domain-3', // Class 1 — teal
  '--color-domain-6', // Class 2 — muted red
] as const;

// Fixed axis domains for patient mode — wide enough to show impossible values at the extremes.
const PT_X: [number, number] = [-30, 145];
const PT_Y: [number, number] = [-10, 305];
const PT_X_TICKS = [0, 20, 40, 60, 80, 100, 120, 140];
const PT_Y_TICKS = [0, 50, 100, 150, 200, 250, 300];

// ─── Boundary helpers ─────────────────────────────────────────────────────────

interface BoundarySegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function computeCentroids(data: ClassificationPoint[], numClasses: number): [number, number][] {
  return Array.from({ length: numClasses }, (_, c) => {
    const pts = data.filter((d) => d.classLabel === c);
    if (pts.length === 0) return [0, 0] as [number, number];
    const mx = pts.reduce((s, d) => s + d.x, 0) / pts.length;
    const my = pts.reduce((s, d) => s + d.y, 0) / pts.length;
    return [mx, my] as [number, number];
  });
}

// Perpendicular bisector between each pair of class centroids.
function bisectorSegments(centroids: [number, number][]): BoundarySegment[] {
  const segments: BoundarySegment[] = [];
  const T = 10;
  for (let i = 0; i < centroids.length; i++) {
    for (let j = i + 1; j < centroids.length; j++) {
      const [ax, ay] = centroids[i]!;
      const [bx, by] = centroids[j]!;
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2;
      const dx = bx - ax;
      const dy = by - ay;
      const len = Math.sqrt(dx * dx + dy * dy) || 1;
      const px = (-dy / len) * T;
      const py = (dx / len) * T;
      segments.push({ x1: mx + px, y1: my + py, x2: mx - px, y2: my - py });
    }
  }
  return segments;
}

// ─── Patient outlier detection ────────────────────────────────────────────────

// Returns a Set of indices into the patientData array where the point is a statistical outlier.
// Outlier = z-score > 2.5 on age OR bp, computed only over non-missing points.
function computeOutlierFlags(points: PatientPoint[]): Set<number> {
  const visible = points.filter((p) => !p.missing);
  if (visible.length < 2) return new Set();

  const ages = visible.map((p) => p.age);
  const bps = visible.map((p) => p.bp);

  const meanAge = ages.reduce((s, v) => s + v, 0) / ages.length;
  const meanBP = bps.reduce((s, v) => s + v, 0) / bps.length;
  const stdAge = Math.sqrt(ages.reduce((s, v) => s + (v - meanAge) ** 2, 0) / ages.length) || 1;
  const stdBP = Math.sqrt(bps.reduce((s, v) => s + (v - meanBP) ** 2, 0) / bps.length) || 1;

  const flagged = new Set<number>();
  points.forEach((p, i) => {
    if (p.missing) return;
    if (Math.abs(p.age - meanAge) / stdAge > 2.5 || Math.abs(p.bp - meanBP) / stdBP > 2.5) {
      flagged.add(i);
    }
  });
  return flagged;
}

// ─── Component ────────────────────────────────────────────────────────────────

interface ScatterBoundaryPlaygroundProps {
  config: PlaygroundContent;
  values: Record<string, unknown>;
  setParameter: (id: string, value: unknown) => void;
}

export function ScatterBoundaryPlayground({ config, values }: ScatterBoundaryPlaygroundProps) {
  // ── Mode detection ───────────────────────────────────────────────────────────
  const isPatientMode = 'outlierCount' in values;

  // ── Classification mode parameters ──────────────────────────────────────────
  const pointsPerClass = (values['pointsPerClass'] as number) ?? 60;
  const noiseLevel = (values['noiseLevel'] as number) ?? 0.1;
  const numClasses = Number((values['numClasses'] as string | number) ?? 2);
  const showBoundary = (values['showBoundary'] as boolean) ?? false;

  // ── Patient mode parameters ──────────────────────────────────────────────────
  const ptNoiseLevel = (values['noiseLevel'] as number) ?? 0;
  const ptOutlierCount = (values['outlierCount'] as number) ?? 0;
  const ptMissingFraction = (values['missingFraction'] as number) ?? 0;
  const ptShowOutlierFlags = (values['showOutlierFlags'] as boolean) ?? true;
  const ptSystematicBias = (values['systematicBias'] as number) ?? 0;

  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const { width: cw } = useContainerSize(containerRef);

  const [tooltip, setTooltip] = useState<{ label: string; px: number; py: number } | null>(null);

  // ── Classification data ──────────────────────────────────────────────────────
  const classData = useMemo(
    () =>
      randomClassificationDataset({
        numClasses,
        pointsPerClass,
        noiseLevel,
      }),
    [numClasses, pointsPerClass, noiseLevel],
  );

  // ── Patient data ─────────────────────────────────────────────────────────────
  const patientData = useMemo(
    () =>
      isPatientMode
        ? generatePatientDataset({
            noiseLevel: ptNoiseLevel,
            outlierCount: ptOutlierCount,
            missingFraction: ptMissingFraction,
            systematicBias: ptSystematicBias,
          })
        : [],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [isPatientMode, ptNoiseLevel, ptOutlierCount, ptMissingFraction, ptSystematicBias],
  );

  const draw = useCallback(() => {
    if (!svgRef.current || cw === 0) return;

    const iW = cw - MARGIN.left - MARGIN.right;
    const iH = Math.round(cw * ASPECT) - MARGIN.top - MARGIN.bottom;

    const style = getComputedStyle(document.documentElement);
    const accent = style.getPropertyValue('--color-accent').trim() || '#7c6fcd';
    const errorColor = style.getPropertyValue('--color-domain-6').trim() || '#e05252';
    const classColors = CLASS_COLOR_VARS.map((v) => style.getPropertyValue(v).trim());
    const textMuted = style.getPropertyValue('--color-text-muted').trim();
    const textSubtle = style.getPropertyValue('--color-text-subtle').trim();
    const border = style.getPropertyValue('--color-border').trim();
    const borderSubtle = style.getPropertyValue('--color-border-subtle').trim();
    const bgElevated = style.getPropertyValue('--color-bg-elevated').trim();

    const svg = d3.select(svgRef.current);

    let defs = svg.select<SVGDefsElement>('defs');
    if (defs.empty()) defs = svg.insert('defs', ':first-child');
    if (defs.select('#sbc-clip').empty()) {
      defs.append('clipPath').attr('id', 'sbc-clip').append('rect');
    }
    defs.select('#sbc-clip rect').attr('width', iW).attr('height', iH);

    let g = svg.select<SVGGElement>('g.sbc-root');
    if (g.empty()) g = svg.append('g').attr('class', 'sbc-root');
    g.attr('transform', `translate(${MARGIN.left},${MARGIN.top})`);

    let bgRect = g.select<SVGRectElement>('rect.sbc-bg');
    if (bgRect.empty()) bgRect = g.append('rect').attr('class', 'sbc-bg');
    bgRect.attr('width', iW).attr('height', iH).attr('fill', bgElevated).attr('rx', 4);

    // ── Axis labels — always read from context.axes ────────────────────────────
    const xLabel = config.context?.axes?.x ?? 'Feature 1';
    const yLabel = config.context?.axes?.y ?? 'Feature 2';
    let axG = g.select<SVGGElement>('g.sbc-ax');
    if (axG.empty()) axG = g.append('g').attr('class', 'sbc-ax');
    axG
      .selectAll<SVGTextElement, string>('text.axlx')
      .data([xLabel])
      .join('text')
      .attr('class', 'axlx')
      .attr('x', iW / 2)
      .attr('y', iH + 34)
      .attr('text-anchor', 'middle')
      .attr('font-size', 11)
      .attr('fill', textMuted)
      .text((d) => d);
    axG
      .selectAll<SVGTextElement, string>('text.axly')
      .data([yLabel])
      .join('text')
      .attr('class', 'axly')
      .attr('transform', 'rotate(-90)')
      .attr('x', -iH / 2)
      .attr('y', -34)
      .attr('text-anchor', 'middle')
      .attr('font-size', 11)
      .attr('fill', textMuted)
      .text((d) => d);

    // ══════════════════════════════════════════════════════════════════════════
    // PATIENT MODE
    // ══════════════════════════════════════════════════════════════════════════
    if (isPatientMode) {
      const xScale = d3.scaleLinear(PT_X, [0, iW]);
      const yScale = d3.scaleLinear(PT_Y, [iH, 0]);

      // ── Grid ────────────────────────────────────────────────────────────────
      let gridG = g.select<SVGGElement>('g.sbc-grid');
      if (gridG.empty()) gridG = g.append('g').attr('class', 'sbc-grid').attr('clip-path', 'url(#sbc-clip)');
      gridG
        .selectAll<SVGLineElement, number>('line.gx')
        .data(PT_X_TICKS)
        .join('line')
        .attr('class', 'gx')
        .attr('x1', (d) => xScale(d)).attr('x2', (d) => xScale(d))
        .attr('y1', 0).attr('y2', iH)
        .attr('stroke', (d) => d === 0 ? border : borderSubtle)
        .attr('stroke-width', (d) => d === 0 ? 1 : 0.5);
      gridG
        .selectAll<SVGLineElement, number>('line.gy')
        .data(PT_Y_TICKS)
        .join('line')
        .attr('class', 'gy')
        .attr('x1', 0).attr('x2', iW)
        .attr('y1', (d) => yScale(d)).attr('y2', (d) => yScale(d))
        .attr('stroke', (d) => d === 0 ? border : borderSubtle)
        .attr('stroke-width', (d) => d === 0 ? 1 : 0.5);

      // ── Ticks ───────────────────────────────────────────────────────────────
      let tickG = g.select<SVGGElement>('g.sbc-ticks');
      if (tickG.empty()) tickG = g.append('g').attr('class', 'sbc-ticks');
      tickG
        .selectAll<SVGTextElement, number>('text.tx')
        .data(PT_X_TICKS)
        .join('text').attr('class', 'tx')
        .attr('x', (d) => xScale(d)).attr('y', iH + 14)
        .attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));
      tickG
        .selectAll<SVGTextElement, number>('text.ty')
        .data(PT_Y_TICKS)
        .join('text').attr('class', 'ty')
        .attr('x', -8).attr('y', (d) => yScale(d) + 3.5)
        .attr('text-anchor', 'end').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));

      // Clear unused classification boundary.
      g.select<SVGGElement>('g.sbc-boundary').selectAll('line.bl').remove();

      // ── Statistical outlier flags ────────────────────────────────────────────
      const flagged = ptShowOutlierFlags ? computeOutlierFlags(patientData) : new Set<number>();

      // ── Scatter points ───────────────────────────────────────────────────────
      let pointsG = g.select<SVGGElement>('g.sbc-points');
      if (pointsG.empty()) {
        pointsG = g.append('g').attr('class', 'sbc-points').attr('clip-path', 'url(#sbc-clip)');
      }

      interface IndexedPatient extends PatientPoint { _idx: number; }
      const indexed: IndexedPatient[] = patientData.map((p, i) => ({ ...p, _idx: i }));

      const pts = pointsG
        .selectAll<SVGCircleElement, IndexedPatient>('circle.sp')
        .data(indexed, (d) => String(d._idx));

      pts.exit().transition().duration(300).attr('r', 0).remove();

      const entered = pts.enter()
        .append('circle').attr('class', 'sp')
        .attr('r', 0)
        .attr('cx', (d) => xScale(d.age))
        .attr('cy', (d) => yScale(d.bp));

      const all = entered.merge(pts);

      all
        .on('mouseover', function (event, d) {
          d3.select(this).raise().attr('r', 8);
          const [px, py] = d3.pointer(event, svgRef.current!);
          const ageStr = `Age: ${d.age.toFixed(0)}`;
          const bpStr = d.missing ? 'BP: missing' : `BP: ${d.bp.toFixed(0)} mmHg`;
          const tag = d.isInjectedError ? '  ⚠ impossible value' : '';
          setTooltip({ label: `${ageStr}  |  ${bpStr}${tag}`, px, py });
        })
        .on('mouseout', function () {
          d3.select(this).attr('r', 5.5);
          setTooltip(null);
        });

      all.transition().duration(300)
        .attr('cx', (d) => xScale(d.age))
        .attr('cy', (d) => yScale(d.bp))
        .attr('r', 5.5)
        .attr('fill', (d) => {
          if (d.missing) return 'none';
          if (d.isInjectedError || flagged.has(d._idx)) return errorColor;
          return accent;
        })
        .attr('fill-opacity', (d) => {
          if (d.missing) return 0;
          return 0.6;
        })
        .attr('stroke', (d) => (d.isInjectedError || flagged.has(d._idx)) ? errorColor : accent)
        .attr('stroke-width', (d) => d.missing ? 1.5 : 1.2)
        .attr('stroke-dasharray', (d) => d.missing ? '3 2' : 'none')
        .attr('cursor', 'pointer');

      return;
    }

    // ══════════════════════════════════════════════════════════════════════════
    // CLASSIFICATION MODE (original code path)
    // ══════════════════════════════════════════════════════════════════════════

    const xScale = d3.scaleLinear([-3, 3], [0, iW]);
    const yScale = d3.scaleLinear([-3, 3], [iH, 0]);

    let gridG = g.select<SVGGElement>('g.sbc-grid');
    if (gridG.empty()) {
      gridG = g.insert('g', 'g.sbc-boundary').attr('class', 'sbc-grid').attr('clip-path', 'url(#sbc-clip)');
    }
    const gridTicks = [-2, -1, 0, 1, 2];
    gridG
      .selectAll<SVGLineElement, number>('line.gx')
      .data(gridTicks)
      .join('line')
      .attr('class', 'gx')
      .attr('x1', (d) => xScale(d)).attr('x2', (d) => xScale(d))
      .attr('y1', 0).attr('y2', iH)
      .attr('stroke', (d) => (d === 0 ? border : borderSubtle))
      .attr('stroke-width', (d) => (d === 0 ? 1 : 0.5));
    gridG
      .selectAll<SVGLineElement, number>('line.gy')
      .data(gridTicks)
      .join('line')
      .attr('class', 'gy')
      .attr('x1', 0).attr('x2', iW)
      .attr('y1', (d) => yScale(d)).attr('y2', (d) => yScale(d))
      .attr('stroke', (d) => (d === 0 ? border : borderSubtle))
      .attr('stroke-width', (d) => (d === 0 ? 1 : 0.5));

    let tickG = g.select<SVGGElement>('g.sbc-ticks');
    if (tickG.empty()) tickG = g.append('g').attr('class', 'sbc-ticks');
    tickG
      .selectAll<SVGTextElement, number>('text.tx')
      .data(gridTicks)
      .join('text')
      .attr('class', 'tx')
      .attr('x', (d) => xScale(d)).attr('y', iH + 14)
      .attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', textSubtle)
      .text((d) => String(d));
    tickG
      .selectAll<SVGTextElement, number>('text.ty')
      .data(gridTicks)
      .join('text')
      .attr('class', 'ty')
      .attr('x', -8).attr('y', (d) => yScale(d) + 3.5)
      .attr('text-anchor', 'end').attr('font-size', 10).attr('fill', textSubtle)
      .text((d) => String(d));

    let boundaryG = g.select<SVGGElement>('g.sbc-boundary');
    if (boundaryG.empty()) {
      boundaryG = g
        .insert('g', 'g.sbc-points')
        .attr('class', 'sbc-boundary')
        .attr('clip-path', 'url(#sbc-clip)');
    }
    if (showBoundary) {
      const centroids = computeCentroids(classData, numClasses);
      const segments = bisectorSegments(centroids);
      boundaryG
        .selectAll<SVGLineElement, BoundarySegment>('line.bl')
        .data(segments)
        .join('line')
        .attr('class', 'bl')
        .attr('x1', (d) => xScale(d.x1)).attr('y1', (d) => yScale(d.y1))
        .attr('x2', (d) => xScale(d.x2)).attr('y2', (d) => yScale(d.y2))
        .attr('stroke', textMuted)
        .attr('stroke-width', 1.5)
        .attr('stroke-dasharray', '6 3')
        .attr('opacity', 0.7);
    } else {
      boundaryG.selectAll('line.bl').remove();
    }

    let pointsG = g.select<SVGGElement>('g.sbc-points');
    if (pointsG.empty()) {
      pointsG = g.append('g').attr('class', 'sbc-points').attr('clip-path', 'url(#sbc-clip)');
    }

    const pts = pointsG
      .selectAll<SVGCircleElement, ClassificationPoint>('circle.sp')
      .data(classData, (_d, i) => String(i));

    pts.exit().transition().duration(300).attr('r', 0).remove();

    const entered = pts
      .enter()
      .append('circle')
      .attr('class', 'sp')
      .attr('r', 0)
      .attr('cx', (d) => xScale(d.x))
      .attr('cy', (d) => yScale(d.y))
      .attr('fill', (d) => classColors[d.classLabel] ?? classColors[0]!)
      .attr('fill-opacity', 0.5)
      .attr('stroke', (d) => classColors[d.classLabel] ?? classColors[0]!)
      .attr('stroke-width', 1.5)
      .attr('cursor', 'pointer');

    const all = entered.merge(pts);

    all
      .on('mouseover', function (event, d) {
        d3.select(this).raise().attr('r', 8).attr('fill-opacity', 0.9);
        const [px, py] = d3.pointer(event, svgRef.current!);
        setTooltip({
          label: `(${d.x.toFixed(2)}, ${d.y.toFixed(2)})  class ${d.classLabel}`,
          px,
          py,
        });
      })
      .on('mouseout', function () {
        d3.select(this).attr('r', 6).attr('fill-opacity', 0.5);
        setTooltip(null);
      });

    all
      .transition()
      .duration(300)
      .attr('cx', (d) => xScale(d.x))
      .attr('cy', (d) => yScale(d.y))
      .attr('r', 6)
      .attr('fill', (d) => classColors[d.classLabel] ?? classColors[0]!)
      .attr('stroke', (d) => classColors[d.classLabel] ?? classColors[0]!);
  }, [config, classData, patientData, isPatientMode, showBoundary, ptShowOutlierFlags, cw, numClasses]);

  useEffect(() => {
    draw();
  }, [draw]);

  useEffect(() => {
    const observer = new MutationObserver(() => draw());
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    return () => observer.disconnect();
  }, [draw]);

  return (
    <div ref={containerRef} className="relative w-full">
      <div style={{ position: 'relative', paddingBottom: `${ASPECT * 100}%` }}>
        <svg
          ref={svgRef}
          style={{ position: 'absolute', inset: 0, display: 'block', width: '100%', height: '100%' }}
          role="img"
          aria-label={config.a11yDescription}
        >
          <noscript>
            <foreignObject width="100%" height="100%">
              <p className="p-4 text-sm text-[var(--color-text-muted)]">{config.noscriptFallback}</p>
            </foreignObject>
          </noscript>
        </svg>
      </div>

      {tooltip && (
        <div
          className="pointer-events-none absolute rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-overlay)] px-2.5 py-1.5 font-mono text-xs text-[var(--color-text-muted)]"
          style={{ left: tooltip.px + 14, top: tooltip.py - 32 }}
          aria-hidden="true"
        >
          {tooltip.label}
        </div>
      )}
    </div>
  );
}
