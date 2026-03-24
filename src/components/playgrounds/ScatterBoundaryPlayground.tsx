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
import { generateMusicFeatureDataset } from '@lib/generators/musicFeatureDataset';
import type { MusicPoint } from '@lib/generators/musicFeatureDataset';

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

// ─── Music mode feature definitions ───────────────────────────────────────────

const MUSIC_FEATURE_DOMAINS: Record<string, [number, number]> = {
  energy: [0, 1], acousticness: [0, 1], danceability: [0, 1],
  tempo: [60, 200], loudness: [-40, 0], duration: [90, 600],
};

const MUSIC_FEATURE_LABELS: Record<string, string> = {
  energy: 'Energy (0–1)', acousticness: 'Acousticness (0–1)',
  danceability: 'Danceability (0–1)', tempo: 'Tempo (BPM)', loudness: 'Loudness (dB)',
  duration: 'Duration (sec)',
};

const MUSIC_FEATURE_TICKS: Record<string, number[]> = {
  energy: [0, 0.25, 0.5, 0.75, 1], acousticness: [0, 0.25, 0.5, 0.75, 1],
  danceability: [0, 0.25, 0.5, 0.75, 1], tempo: [60, 100, 140, 180],
  loudness: [-40, -30, -20, -10, 0], duration: [90, 200, 300, 400, 500, 600],
};

// CSS variable names for each genre colour — resolved via getComputedStyle in draw().
const MUSIC_GENRE_COLOR_VARS: Record<string, string> = {
  jazz: '--color-domain-3', pop: '--color-domain-5',
  classical: '--color-accent', rock: '--color-domain-6',
};

// Categorical encoding mode — genre integer assignment.
const CAT_GENRE_INT_MAP: Record<string, number> = { jazz: 1, pop: 2, classical: 3, rock: 4 };
// Short genre labels for y-axis ticks in integer encoding mode (left margin is 44px).
const CAT_INT_TICK_LABELS: Record<number, string> = { 1: 'Jazz', 2: 'Pop', 3: 'Class.', 4: 'Rock' };
// All four genres in fixed order for centroid iteration.
const CAT_GENRES = ['jazz', 'pop', 'classical', 'rock'] as const;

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
  // Check most-specific keys first to avoid false matches.
  // Cat mode also has 'xFeature'; scaling mode also has 'xFeature' and 'yFeature'.
  const isCatMode = 'encodingMethod' in values;
  const isScalingMode = 'scalingMethod' in values;
  const isDistanceMode = 'distanceMetric' in values;
  const isMusicMode = 'xFeature' in values && !isCatMode && !isScalingMode;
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

  // ── Music mode parameters ─────────────────────────────────────────────────
  const mXFeature = (values['xFeature'] as string) ?? 'energy';
  const mYFeature = (values['yFeature'] as string) ?? 'acousticness';
  const mShowGenreLabels = (values['showGenreLabels'] as boolean) ?? true;
  const mHighlightSong = (values['highlightSong'] as boolean) ?? false;

  // ── Categorical encoding mode parameters ─────────────────────────────────
  const catEncoding = (values['encodingMethod'] as string) ?? 'integer';
  const catXFeature = (values['xFeature'] as string) ?? 'energy';
  const catShowDistances = (values['showDistances'] as boolean) ?? false;
  const catReferenceGenre = (values['referenceGenre'] as string) ?? 'none';

  // ── Scaling mode parameters ──────────────────────────────────────────────
  const scScalingMethod = (values['scalingMethod'] as string) ?? 'raw';
  const scXFeature = (values['xFeature'] as string) ?? 'tempo';
  const scYFeature = (values['yFeature'] as string) ?? 'energy';
  const scShowDistanceLine = (values['showDistanceLine'] as boolean) ?? false;

  // ── Distance metric mode parameters ──────────────────────────────────────
  const dmMetric = (values['distanceMetric'] as string) ?? 'euclidean';
  const dmNumNeighbours = (values['numNeighbours'] as number) ?? 5;
  const dmReferenceGenre = (values['referenceGenre'] as string) ?? 'jazz';
  const dmShowAllDistances = (values['showAllDistances'] as boolean) ?? false;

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

  // ── Music data (static — seed fixed at 42, no parameters affect generation) ─
  const musicData = useMemo(() => generateMusicFeatureDataset(42), []);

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
    // MUSIC MODE
    // ══════════════════════════════════════════════════════════════════════════
    if (isMusicMode) {
      type MusicFeatureKey = keyof Omit<MusicPoint, 'label'>;
      const getVal = (p: MusicPoint, feat: string): number =>
        p[feat as MusicFeatureKey] as number;

      // Override static axis labels with dynamic feature labels.
      axG
        .selectAll<SVGTextElement, string>('text.axlx')
        .data([MUSIC_FEATURE_LABELS[mXFeature] ?? mXFeature])
        .join('text')
        .attr('class', 'axlx')
        .attr('x', iW / 2).attr('y', iH + 34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);
      axG
        .selectAll<SVGTextElement, string>('text.axly')
        .data([MUSIC_FEATURE_LABELS[mYFeature] ?? mYFeature])
        .join('text')
        .attr('class', 'axly')
        .attr('transform', 'rotate(-90)')
        .attr('x', -iH / 2).attr('y', -34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);

      const xDomain = MUSIC_FEATURE_DOMAINS[mXFeature] ?? ([0, 1] as [number, number]);
      const yDomain = MUSIC_FEATURE_DOMAINS[mYFeature] ?? ([0, 1] as [number, number]);
      const xScale = d3.scaleLinear(xDomain, [0, iW]);
      const yScale = d3.scaleLinear(yDomain, [iH, 0]);
      const xTicks = MUSIC_FEATURE_TICKS[mXFeature] ?? [0, 0.5, 1];
      const yTicks = MUSIC_FEATURE_TICKS[mYFeature] ?? [0, 0.5, 1];

      // ── Grid ────────────────────────────────────────────────────────────────
      let gridG = g.select<SVGGElement>('g.sbc-grid');
      if (gridG.empty()) gridG = g.append('g').attr('class', 'sbc-grid').attr('clip-path', 'url(#sbc-clip)');
      gridG
        .selectAll<SVGLineElement, number>('line.gx')
        .data(xTicks).join('line').attr('class', 'gx')
        .attr('x1', (d) => xScale(d)).attr('x2', (d) => xScale(d))
        .attr('y1', 0).attr('y2', iH)
        .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
      gridG
        .selectAll<SVGLineElement, number>('line.gy')
        .data(yTicks).join('line').attr('class', 'gy')
        .attr('x1', 0).attr('x2', iW)
        .attr('y1', (d) => yScale(d)).attr('y2', (d) => yScale(d))
        .attr('stroke', borderSubtle).attr('stroke-width', 0.5);

      // ── Ticks ───────────────────────────────────────────────────────────────
      let tickG = g.select<SVGGElement>('g.sbc-ticks');
      if (tickG.empty()) tickG = g.append('g').attr('class', 'sbc-ticks');
      tickG
        .selectAll<SVGTextElement, number>('text.tx')
        .data(xTicks).join('text').attr('class', 'tx')
        .attr('x', (d) => xScale(d)).attr('y', iH + 14)
        .attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));
      tickG
        .selectAll<SVGTextElement, number>('text.ty')
        .data(yTicks).join('text').attr('class', 'ty')
        .attr('x', -8).attr('y', (d) => yScale(d) + 3.5)
        .attr('text-anchor', 'end').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));

      // Clear classification boundary artefacts.
      g.select<SVGGElement>('g.sbc-boundary').selectAll('line.bl').remove();

      // ── Genre colour lookup ──────────────────────────────────────────────────
      const genreColors: Record<string, string> = {};
      for (const [genre, cssVar] of Object.entries(MUSIC_GENRE_COLOR_VARS)) {
        genreColors[genre] = style.getPropertyValue(cssVar).trim();
      }

      // ── Nearest-neighbour lines ──────────────────────────────────────────────
      const refSong = musicData[0]!; // first jazz song (index 0)
      const xSpan = xDomain[1] - xDomain[0] || 1;
      const ySpan = yDomain[1] - yDomain[0] || 1;
      const normX = (p: MusicPoint) => (getVal(p, mXFeature) - xDomain[0]) / xSpan;
      const normY = (p: MusicPoint) => (getVal(p, mYFeature) - yDomain[0]) / ySpan;

      type IndexedMusic = MusicPoint & { _idx: number };
      const indexed: IndexedMusic[] = musicData.map((p, i) => ({ ...p, _idx: i }));

      const neighbours = indexed
        .filter((p) => p._idx !== 0)
        .map((p) => ({ ...p, dist: Math.hypot(normX(p) - normX(refSong), normY(p) - normY(refSong)) }))
        .sort((a, b) => a.dist - b.dist)
        .slice(0, 3);

      let nnG = g.select<SVGGElement>('g.sbc-nn');
      if (nnG.empty()) {
        nnG = g.insert('g', 'g.sbc-points').attr('class', 'sbc-nn').attr('clip-path', 'url(#sbc-clip)');
      }
      if (mHighlightSong) {
        nnG
          .selectAll<SVGLineElement, (typeof neighbours)[0]>('line.nn')
          .data(neighbours, (d) => String(d._idx))
          .join('line').attr('class', 'nn')
          .attr('x1', xScale(getVal(refSong, mXFeature)))
          .attr('y1', yScale(getVal(refSong, mYFeature)))
          .attr('x2', (d) => xScale(getVal(d, mXFeature)))
          .attr('y2', (d) => yScale(getVal(d, mYFeature)))
          .attr('stroke', textMuted).attr('stroke-width', 1.5)
          .attr('stroke-dasharray', '4 3').attr('opacity', 0.65);
      } else {
        nnG.selectAll('line.nn').remove();
      }

      // ── Scatter points ───────────────────────────────────────────────────────
      let pointsG = g.select<SVGGElement>('g.sbc-points');
      if (pointsG.empty()) {
        pointsG = g.append('g').attr('class', 'sbc-points').attr('clip-path', 'url(#sbc-clip)');
      }

      const pts = pointsG
        .selectAll<SVGCircleElement, IndexedMusic>('circle.sp')
        .data(indexed, (d) => String(d._idx));

      pts.exit().remove();

      const entered = pts
        .enter()
        .append('circle').attr('class', 'sp')
        .attr('r', 0)
        .attr('cx', (d) => xScale(getVal(d, mXFeature)))
        .attr('cy', (d) => yScale(getVal(d, mYFeature)))
        .attr('cursor', 'pointer');

      const all = entered.merge(pts);

      all
        .on('mouseover', function (event, d) {
          d3.select(this).raise().attr('r', 8).attr('fill-opacity', 0.9);
          const [px, py] = d3.pointer(event, svgRef.current!);
          const xVal = getVal(d, mXFeature).toFixed(mXFeature === 'tempo' || mXFeature === 'loudness' ? 0 : 2);
          const yVal = getVal(d, mYFeature).toFixed(mYFeature === 'tempo' || mYFeature === 'loudness' ? 0 : 2);
          setTooltip({ label: `${d.label}  |  ${mXFeature}: ${xVal}  ${mYFeature}: ${yVal}`, px, py });
        })
        .on('mouseout', function () {
          d3.select(this).attr('r', 5.5).attr('fill-opacity', 0.65);
          setTooltip(null);
        });

      all
        .transition().duration(400)
        .attr('cx', (d) => xScale(getVal(d, mXFeature)))
        .attr('cy', (d) => yScale(getVal(d, mYFeature)))
        .attr('r', (d) => (mHighlightSong && d._idx === 0 ? 8 : 5.5))
        .attr('fill', (d) => (mShowGenreLabels ? (genreColors[d.label] ?? textMuted) : textMuted))
        .attr('fill-opacity', 0.65)
        .attr('stroke', (d) => {
          if (mHighlightSong && d._idx === 0) return accent;
          return mShowGenreLabels ? (genreColors[d.label] ?? textMuted) : textMuted;
        })
        .attr('stroke-width', (d) => (mHighlightSong && d._idx === 0 ? 2.5 : 1.2));

      return;
    }

    // ══════════════════════════════════════════════════════════════════════════
    // CATEGORICAL ENCODING MODE
    // ══════════════════════════════════════════════════════════════════════════
    if (isCatMode) {
      type MFKey = keyof Omit<MusicPoint, 'label'>;
      const getXVal = (p: MusicPoint): number => p[catXFeature as MFKey] as number;
      const getYVal = (p: MusicPoint): number => {
        if (catEncoding === 'integer') return CAT_GENRE_INT_MAP[p.label] ?? 1;
        if (catEncoding === 'one_hot_energy') return p.energy;
        return p.acousticness; // one_hot_acousticness
      };

      const xDomain = MUSIC_FEATURE_DOMAINS[catXFeature] ?? ([0, 1] as [number, number]);
      const yDomain: [number, number] = catEncoding === 'integer' ? [0.5, 4.5] : [0, 1];
      const xTicks = MUSIC_FEATURE_TICKS[catXFeature] ?? [0, 0.5, 1];
      const yTicks = catEncoding === 'integer' ? [1, 2, 3, 4] : [0, 0.25, 0.5, 0.75, 1];
      const xScale = d3.scaleLinear(xDomain, [0, iW]);
      const yScale = d3.scaleLinear(yDomain, [iH, 0]);

      // ── Override axis labels ───────────────────────────────────────────────
      const catXLabel = MUSIC_FEATURE_LABELS[catXFeature] ?? catXFeature;
      const catYLabel =
        catEncoding === 'integer'
          ? 'Encoded genre (integer)'
          : catEncoding === 'one_hot_energy'
          ? 'Energy (one-hot proxy)'
          : 'Acousticness (one-hot proxy)';
      axG
        .selectAll<SVGTextElement, string>('text.axlx')
        .data([catXLabel]).join('text').attr('class', 'axlx')
        .attr('x', iW / 2).attr('y', iH + 34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);
      axG
        .selectAll<SVGTextElement, string>('text.axly')
        .data([catYLabel]).join('text').attr('class', 'axly')
        .attr('transform', 'rotate(-90)').attr('x', -iH / 2).attr('y', -34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);

      // ── Grid ────────────────────────────────────────────────────────────────
      let gridG = g.select<SVGGElement>('g.sbc-grid');
      if (gridG.empty()) gridG = g.append('g').attr('class', 'sbc-grid').attr('clip-path', 'url(#sbc-clip)');
      gridG
        .selectAll<SVGLineElement, number>('line.gx')
        .data(xTicks).join('line').attr('class', 'gx')
        .attr('x1', (d) => xScale(d)).attr('x2', (d) => xScale(d))
        .attr('y1', 0).attr('y2', iH)
        .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
      gridG
        .selectAll<SVGLineElement, number>('line.gy')
        .data(yTicks).join('line').attr('class', 'gy')
        .attr('x1', 0).attr('x2', iW)
        .attr('y1', (d) => yScale(d)).attr('y2', (d) => yScale(d))
        .attr('stroke', (d) =>
          catEncoding === 'integer' && Number.isInteger(d) ? border : borderSubtle)
        .attr('stroke-width', (d) =>
          catEncoding === 'integer' && Number.isInteger(d) ? 0.75 : 0.5);

      // ── Ticks ───────────────────────────────────────────────────────────────
      let tickG = g.select<SVGGElement>('g.sbc-ticks');
      if (tickG.empty()) tickG = g.append('g').attr('class', 'sbc-ticks');
      tickG
        .selectAll<SVGTextElement, number>('text.tx')
        .data(xTicks).join('text').attr('class', 'tx')
        .attr('x', (d) => xScale(d)).attr('y', iH + 14)
        .attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));
      tickG
        .selectAll<SVGTextElement, number>('text.ty')
        .data(yTicks).join('text').attr('class', 'ty')
        .attr('x', -8).attr('y', (d) => yScale(d) + 3.5)
        .attr('text-anchor', 'end')
        .attr('font-size', catEncoding === 'integer' ? 9 : 10)
        .attr('fill', textSubtle)
        .text((d) =>
          catEncoding === 'integer' ? (CAT_INT_TICK_LABELS[d] ?? String(d)) : String(d));

      // Clear classification boundary artefacts.
      g.select<SVGGElement>('g.sbc-boundary').selectAll('line.bl').remove();

      // ── Genre colour lookup ──────────────────────────────────────────────────
      const genreColors: Record<string, string> = {};
      for (const [genre, cssVar] of Object.entries(MUSIC_GENRE_COLOR_VARS)) {
        genreColors[genre] = style.getPropertyValue(cssVar).trim();
      }

      type IndexedMusic = MusicPoint & { _idx: number };
      const indexed: IndexedMusic[] = musicData.map((p, i) => ({ ...p, _idx: i }));

      // ── Genre centroids ──────────────────────────────────────────────────────
      const centroids = CAT_GENRES.map((genre) => {
        const pts = indexed.filter((p) => p.label === genre);
        const cx = pts.reduce((s, p) => s + getXVal(p), 0) / (pts.length || 1);
        const cy = pts.reduce((s, p) => s + getYVal(p), 0) / (pts.length || 1);
        return { genre, cx, cy };
      });

      // ── Centroid distance lines ──────────────────────────────────────────────
      let clG = g.select<SVGGElement>('g.sbc-centroids');
      if (clG.empty()) {
        clG = g.insert('g', 'g.sbc-points').attr('class', 'sbc-centroids').attr('clip-path', 'url(#sbc-clip)');
      }

      if (catShowDistances) {
        interface DistLine { id: string; ax: number; ay: number; bx: number; by: number; dist: number; }
        const distLines: DistLine[] = [];
        for (let i = 0; i < centroids.length; i++) {
          for (let j = i + 1; j < centroids.length; j++) {
            const ca = centroids[i]!;
            const cb = centroids[j]!;
            const dx = ca.cx - cb.cx;
            const dy = ca.cy - cb.cy;
            distLines.push({
              id: `${ca.genre}-${cb.genre}`,
              ax: ca.cx, ay: ca.cy, bx: cb.cx, by: cb.cy,
              dist: Math.sqrt(dx * dx + dy * dy),
            });
          }
        }
        clG.selectAll<SVGLineElement, DistLine>('line.cl')
          .data(distLines, (d) => d.id)
          .join('line').attr('class', 'cl')
          .attr('x1', (d) => xScale(d.ax)).attr('y1', (d) => yScale(d.ay))
          .attr('x2', (d) => xScale(d.bx)).attr('y2', (d) => yScale(d.by))
          .attr('stroke', textMuted).attr('stroke-width', 1.5)
          .attr('stroke-dasharray', '5 3').attr('opacity', 0.6);
        clG.selectAll<SVGTextElement, DistLine>('text.cl')
          .data(distLines, (d) => d.id)
          .join('text').attr('class', 'cl')
          .attr('x', (d) => xScale((d.ax + d.bx) / 2) + 6)
          .attr('y', (d) => yScale((d.ay + d.by) / 2) - 4)
          .attr('font-size', 9).attr('fill', textMuted)
          .attr('font-family', 'var(--font-mono)')
          .text((d) => d.dist.toFixed(2));
      } else {
        clG.selectAll('line.cl, text.cl').remove();
      }

      // ── Reference genre nearest-neighbour lines ──────────────────────────────
      let nnG = g.select<SVGGElement>('g.sbc-nn');
      if (nnG.empty()) {
        nnG = g.insert('g', 'g.sbc-points').attr('class', 'sbc-nn').attr('clip-path', 'url(#sbc-clip)');
      }
      const refSong: IndexedMusic | undefined =
        catReferenceGenre !== 'none'
          ? indexed.find((p) => p.label === catReferenceGenre)
          : undefined;

      if (refSong) {
        const xSpan = xDomain[1] - xDomain[0] || 1;
        const ySpan = yDomain[1] - yDomain[0] || 1;
        const normX = (p: MusicPoint) => (getXVal(p) - xDomain[0]) / xSpan;
        const normY = (p: MusicPoint) => (getYVal(p) - yDomain[0]) / ySpan;
        const neighbours = indexed
          .filter((p) => p._idx !== refSong._idx)
          .map((p) => ({ ...p, dist: Math.hypot(normX(p) - normX(refSong), normY(p) - normY(refSong)) }))
          .sort((a, b) => a.dist - b.dist)
          .slice(0, 3);
        nnG
          .selectAll<SVGLineElement, (typeof neighbours)[0]>('line.nn')
          .data(neighbours, (d) => String(d._idx))
          .join('line').attr('class', 'nn')
          .attr('x1', xScale(getXVal(refSong))).attr('y1', yScale(getYVal(refSong)))
          .attr('x2', (d) => xScale(getXVal(d))).attr('y2', (d) => yScale(getYVal(d)))
          .attr('stroke', textMuted).attr('stroke-width', 1.5)
          .attr('stroke-dasharray', '4 3').attr('opacity', 0.65);
      } else {
        nnG.selectAll('line.nn').remove();
      }

      // ── Scatter points ───────────────────────────────────────────────────────
      let pointsG = g.select<SVGGElement>('g.sbc-points');
      if (pointsG.empty()) {
        pointsG = g.append('g').attr('class', 'sbc-points').attr('clip-path', 'url(#sbc-clip)');
      }
      const pts = pointsG
        .selectAll<SVGCircleElement, IndexedMusic>('circle.sp')
        .data(indexed, (d) => String(d._idx));
      pts.exit().remove();
      const entered = pts
        .enter()
        .append('circle').attr('class', 'sp')
        .attr('r', 0)
        .attr('cx', (d) => xScale(getXVal(d)))
        .attr('cy', (d) => yScale(getYVal(d)))
        .attr('cursor', 'pointer');
      const all = entered.merge(pts);

      all
        .on('mouseover', function (event, d) {
          d3.select(this).raise().attr('r', 8).attr('fill-opacity', 0.9);
          const [px, py] = d3.pointer(event, svgRef.current!);
          const xStr = getXVal(d).toFixed(catXFeature === 'tempo' ? 0 : 2);
          const encStr =
            catEncoding === 'integer'
              ? `genre: ${CAT_GENRE_INT_MAP[d.label] ?? '?'}`
              : catEncoding === 'one_hot_energy'
              ? `energy: ${d.energy.toFixed(2)}`
              : `acousticness: ${d.acousticness.toFixed(2)}`;
          setTooltip({ label: `${d.label}  |  ${catXFeature}: ${xStr}  ${encStr}`, px, py });
        })
        .on('mouseout', function () {
          d3.select(this).attr('r', 5.5).attr('fill-opacity', 0.65);
          setTooltip(null);
        });

      all
        .transition().duration(400)
        .attr('cx', (d) => xScale(getXVal(d)))
        .attr('cy', (d) => yScale(getYVal(d)))
        .attr('r', (d) => (refSong && d._idx === refSong._idx ? 8 : 5.5))
        .attr('fill', (d) => genreColors[d.label] ?? textMuted)
        .attr('fill-opacity', 0.65)
        .attr('stroke', (d) => {
          if (refSong && d._idx === refSong._idx) return accent;
          return genreColors[d.label] ?? textMuted;
        })
        .attr('stroke-width', (d) => (refSong && d._idx === refSong._idx ? 2.5 : 1.2));

      return;
    }

    // ══════════════════════════════════════════════════════════════════════════
    // SCALING MODE
    // ══════════════════════════════════════════════════════════════════════════
    if (isScalingMode) {
      type MFKey = keyof Omit<MusicPoint, 'label'>;
      const getRaw = (p: MusicPoint, feat: string): number => p[feat as MFKey] as number;

      // Compute per-feature statistics from the full 120-song dataset.
      const computeStats = (feat: string) => {
        const vals = musicData.map((p) => getRaw(p, feat));
        const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
        const std = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / vals.length) || 1;
        const min = Math.min(...vals);
        const max = Math.max(...vals);
        return { mean, std, min, max };
      };

      const scaleVal = (v: number, stats: ReturnType<typeof computeStats>): number => {
        if (scScalingMethod === 'z_score') return (v - stats.mean) / stats.std;
        if (scScalingMethod === 'min_max') return (v - stats.min) / (stats.max - stats.min || 1);
        return v;
      };

      const xStats = computeStats(scXFeature);
      const yStats = computeStats(scYFeature);
      const getScX = (p: MusicPoint) => scaleVal(getRaw(p, scXFeature), xStats);
      const getScY = (p: MusicPoint) => scaleVal(getRaw(p, scYFeature), yStats);

      // Axis domains change with scaling method.
      const rawXDom = MUSIC_FEATURE_DOMAINS[scXFeature] ?? ([0, 1] as [number, number]);
      const rawYDom = MUSIC_FEATURE_DOMAINS[scYFeature] ?? ([0, 1] as [number, number]);
      const xDomain: [number, number] =
        scScalingMethod === 'raw' ? rawXDom :
        scScalingMethod === 'z_score' ? [-3.5, 3.5] :
        [-0.05, 1.05];
      const yDomain: [number, number] =
        scScalingMethod === 'raw' ? rawYDom :
        scScalingMethod === 'z_score' ? [-3.5, 3.5] :
        [-0.05, 1.05];

      const rawXTicks = MUSIC_FEATURE_TICKS[scXFeature] ?? [0, 0.5, 1];
      const rawYTicks = MUSIC_FEATURE_TICKS[scYFeature] ?? [0, 0.5, 1];
      const xTicks = scScalingMethod === 'raw' ? rawXTicks :
        scScalingMethod === 'z_score' ? [-3, -2, -1, 0, 1, 2, 3] :
        [0, 0.25, 0.5, 0.75, 1];
      const yTicks = scScalingMethod === 'raw' ? rawYTicks :
        scScalingMethod === 'z_score' ? [-3, -2, -1, 0, 1, 2, 3] :
        [0, 0.25, 0.5, 0.75, 1];

      const rawXLabel = MUSIC_FEATURE_LABELS[scXFeature] ?? scXFeature;
      const rawYLabel = MUSIC_FEATURE_LABELS[scYFeature] ?? scYFeature;
      const scXLabel = scScalingMethod === 'raw' ? rawXLabel :
        scScalingMethod === 'z_score' ? `${rawXLabel} (z-score)` :
        `${rawXLabel} (min-max)`;
      const scYLabel = scScalingMethod === 'raw' ? rawYLabel :
        scScalingMethod === 'z_score' ? `${rawYLabel} (z-score)` :
        `${rawYLabel} (min-max)`;

      const xScale = d3.scaleLinear(xDomain, [0, iW]);
      const yScale = d3.scaleLinear(yDomain, [iH, 0]);

      // Override axis labels.
      axG.selectAll<SVGTextElement, string>('text.axlx')
        .data([scXLabel]).join('text').attr('class', 'axlx')
        .attr('x', iW / 2).attr('y', iH + 34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);
      axG.selectAll<SVGTextElement, string>('text.axly')
        .data([scYLabel]).join('text').attr('class', 'axly')
        .attr('transform', 'rotate(-90)').attr('x', -iH / 2).attr('y', -34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);

      // Grid.
      let gridG = g.select<SVGGElement>('g.sbc-grid');
      if (gridG.empty()) gridG = g.append('g').attr('class', 'sbc-grid').attr('clip-path', 'url(#sbc-clip)');
      gridG.selectAll<SVGLineElement, number>('line.gx')
        .data(xTicks).join('line').attr('class', 'gx')
        .attr('x1', (d) => xScale(d)).attr('x2', (d) => xScale(d))
        .attr('y1', 0).attr('y2', iH)
        .attr('stroke', (d) => (scScalingMethod === 'z_score' && d === 0) ? border : borderSubtle)
        .attr('stroke-width', (d) => (scScalingMethod === 'z_score' && d === 0) ? 1 : 0.5);
      gridG.selectAll<SVGLineElement, number>('line.gy')
        .data(yTicks).join('line').attr('class', 'gy')
        .attr('x1', 0).attr('x2', iW)
        .attr('y1', (d) => yScale(d)).attr('y2', (d) => yScale(d))
        .attr('stroke', (d) => (scScalingMethod === 'z_score' && d === 0) ? border : borderSubtle)
        .attr('stroke-width', (d) => (scScalingMethod === 'z_score' && d === 0) ? 1 : 0.5);

      // Ticks.
      let tickG = g.select<SVGGElement>('g.sbc-ticks');
      if (tickG.empty()) tickG = g.append('g').attr('class', 'sbc-ticks');
      tickG.selectAll<SVGTextElement, number>('text.tx')
        .data(xTicks).join('text').attr('class', 'tx')
        .attr('x', (d) => xScale(d)).attr('y', iH + 14)
        .attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));
      tickG.selectAll<SVGTextElement, number>('text.ty')
        .data(yTicks).join('text').attr('class', 'ty')
        .attr('x', -8).attr('y', (d) => yScale(d) + 3.5)
        .attr('text-anchor', 'end').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));

      // Clear classification boundary artefacts.
      g.select<SVGGElement>('g.sbc-boundary').selectAll('line.bl').remove();

      // Genre colour lookup.
      const genreColors: Record<string, string> = {};
      for (const [genre, cssVar] of Object.entries(MUSIC_GENRE_COLOR_VARS)) {
        genreColors[genre] = style.getPropertyValue(cssVar).trim();
      }

      type IndexedMusic = MusicPoint & { _idx: number };
      const indexed: IndexedMusic[] = musicData.map((p, i) => ({ ...p, _idx: i }));

      // Reference distance line between jazz[0] (index 0) and pop[0] (index 30).
      let dlG = g.select<SVGGElement>('g.sbc-dl');
      if (dlG.empty()) {
        dlG = g.insert('g', 'g.sbc-points').attr('class', 'sbc-dl').attr('clip-path', 'url(#sbc-clip)');
      }
      if (scShowDistanceLine) {
        const jazzRef = indexed[0]!;     // first jazz song
        const popRef = indexed[30]!;     // first pop song (30 jazz songs come first)
        const jx = getScX(jazzRef); const jy = getScY(jazzRef);
        const px2 = getScX(popRef);  const py2 = getScY(popRef);
        const dist = Math.sqrt((jx - px2) ** 2 + (jy - py2) ** 2);
        const midX = (xScale(jx) + xScale(px2)) / 2;
        const midY = (yScale(jy) + yScale(py2)) / 2;
        dlG.selectAll<SVGLineElement, number>('line.dl')
          .data([1]).join('line').attr('class', 'dl')
          .attr('x1', xScale(jx)).attr('y1', yScale(jy))
          .attr('x2', xScale(px2)).attr('y2', yScale(py2))
          .attr('stroke', textMuted).attr('stroke-width', 2)
          .attr('stroke-dasharray', '5 3').attr('opacity', 0.7);
        dlG.selectAll<SVGTextElement, number>('text.dl')
          .data([1]).join('text').attr('class', 'dl')
          .attr('x', midX + 6).attr('y', midY - 6)
          .attr('font-size', 10).attr('fill', textMuted)
          .attr('font-family', 'var(--font-mono)')
          .text(`d = ${dist.toFixed(2)}`);
      } else {
        dlG.selectAll('line.dl, text.dl').remove();
      }

      // Scatter points.
      let pointsG = g.select<SVGGElement>('g.sbc-points');
      if (pointsG.empty()) {
        pointsG = g.append('g').attr('class', 'sbc-points').attr('clip-path', 'url(#sbc-clip)');
      }
      const pts = pointsG
        .selectAll<SVGCircleElement, IndexedMusic>('circle.sp')
        .data(indexed, (d) => String(d._idx));
      pts.exit().remove();
      const entered = pts.enter()
        .append('circle').attr('class', 'sp')
        .attr('r', 0)
        .attr('cx', (d) => xScale(getScX(d)))
        .attr('cy', (d) => yScale(getScY(d)))
        .attr('cursor', 'pointer');
      const all = entered.merge(pts);

      all
        .on('mouseover', function (event, d) {
          d3.select(this).raise().attr('r', 8).attr('fill-opacity', 0.9);
          const [px, py] = d3.pointer(event, svgRef.current!);
          const xDP = scScalingMethod === 'raw' && (scXFeature === 'tempo' || scXFeature === 'duration' || scXFeature === 'loudness') ? 0 : 2;
          const yDP = scScalingMethod === 'raw' && (scYFeature === 'tempo' || scYFeature === 'duration' || scYFeature === 'loudness') ? 0 : 2;
          setTooltip({ label: `${d.label}  |  ${scXFeature}: ${getScX(d).toFixed(xDP)}  ${scYFeature}: ${getScY(d).toFixed(yDP)}`, px, py });
        })
        .on('mouseout', function () {
          d3.select(this).attr('r', 5.5).attr('fill-opacity', 0.65);
          setTooltip(null);
        });

      all.transition().duration(400)
        .attr('cx', (d) => xScale(getScX(d)))
        .attr('cy', (d) => yScale(getScY(d)))
        .attr('r', 5.5)
        .attr('fill', (d) => genreColors[d.label] ?? textMuted)
        .attr('fill-opacity', 0.65)
        .attr('stroke', (d) => genreColors[d.label] ?? textMuted)
        .attr('stroke-width', 1.2);

      return;
    }

    // ══════════════════════════════════════════════════════════════════════════
    // DISTANCE METRIC MODE
    // ══════════════════════════════════════════════════════════════════════════
    if (isDistanceMode) {
      // 5 original features used for distance computation (not including duration).
      const DM_FEATS = ['energy', 'acousticness', 'tempo', 'danceability', 'loudness'] as const;
      type DMFeat = (typeof DM_FEATS)[number];

      // Z-score stats per feature (computed from full 120-song set).
      const dmStats: Record<string, { mean: number; std: number }> = {};
      for (const feat of DM_FEATS) {
        const vals = musicData.map((p) => p[feat as keyof MusicPoint] as number);
        const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
        const std = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / vals.length) || 1;
        dmStats[feat] = { mean, std };
      }

      const zScore = (v: number, feat: string) =>
        (v - dmStats[feat]!.mean) / dmStats[feat]!.std;
      const vec5d = (p: MusicPoint): number[] =>
        DM_FEATS.map((f) => zScore(p[f as DMFeat], f));

      // Distance functions in 5D z-score space.
      const euclidean5d = (a: number[], b: number[]) =>
        Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]!) ** 2, 0));
      const manhattan5d = (a: number[], b: number[]) =>
        a.reduce((s, v, i) => s + Math.abs(v - b[i]!), 0);
      const cosineDistance5d = (a: number[], b: number[]) => {
        const dot = a.reduce((s, v, i) => s + v * b[i]!, 0);
        const magA = Math.sqrt(a.reduce((s, v) => s + v * v, 0)) || 1;
        const magB = Math.sqrt(b.reduce((s, v) => s + v * v, 0)) || 1;
        return 1 - dot / (magA * magB);
      };
      const dist5d = (a: number[], b: number[]) => {
        if (dmMetric === 'euclidean') return euclidean5d(a, b);
        if (dmMetric === 'manhattan') return manhattan5d(a, b);
        return cosineDistance5d(a, b);
      };

      // Reference song: first of selected genre.
      const GENRE_START: Record<string, number> = { jazz: 0, pop: 30, classical: 60, rock: 90 };
      const refIdx = GENRE_START[dmReferenceGenre] ?? 0;
      const refSong = musicData[refIdx]!;
      const refVec = vec5d(refSong);

      type IndexedMusic = MusicPoint & { _idx: number; dist: number };
      const withDist: IndexedMusic[] = musicData.map((p, i) => ({
        ...p, _idx: i, dist: i === refIdx ? 0 : dist5d(refVec, vec5d(p)),
      }));

      // k nearest neighbours (excluding reference itself).
      const neighbours = withDist
        .filter((p) => p._idx !== refIdx)
        .sort((a, b) => a.dist - b.dist)
        .slice(0, dmNumNeighbours);
      const neighbourIdxSet = new Set(neighbours.map((n) => n._idx));
      const maxDist = withDist.filter((p) => p._idx !== refIdx).reduce((m, p) => Math.max(m, p.dist), 0) || 1;

      // 2D projection: energy z-score on x, acousticness z-score on y.
      const projX = (p: MusicPoint) => zScore(p.energy, 'energy');
      const projY = (p: MusicPoint) => zScore(p.acousticness, 'acousticness');
      const xDomain: [number, number] = [-3.5, 3.5];
      const yDomain: [number, number] = [-3.5, 3.5];
      const xScale = d3.scaleLinear(xDomain, [0, iW]);
      const yScale = d3.scaleLinear(yDomain, [iH, 0]);
      const zTicks = [-3, -2, -1, 0, 1, 2, 3];

      // Override axis labels.
      axG.selectAll<SVGTextElement, string>('text.axlx')
        .data(['Energy (z-score)']).join('text').attr('class', 'axlx')
        .attr('x', iW / 2).attr('y', iH + 34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);
      axG.selectAll<SVGTextElement, string>('text.axly')
        .data(['Acousticness (z-score)']).join('text').attr('class', 'axly')
        .attr('transform', 'rotate(-90)').attr('x', -iH / 2).attr('y', -34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);

      // Grid.
      let gridG = g.select<SVGGElement>('g.sbc-grid');
      if (gridG.empty()) gridG = g.append('g').attr('class', 'sbc-grid').attr('clip-path', 'url(#sbc-clip)');
      gridG.selectAll<SVGLineElement, number>('line.gx')
        .data(zTicks).join('line').attr('class', 'gx')
        .attr('x1', (d) => xScale(d)).attr('x2', (d) => xScale(d))
        .attr('y1', 0).attr('y2', iH)
        .attr('stroke', (d) => d === 0 ? border : borderSubtle)
        .attr('stroke-width', (d) => d === 0 ? 1 : 0.5);
      gridG.selectAll<SVGLineElement, number>('line.gy')
        .data(zTicks).join('line').attr('class', 'gy')
        .attr('x1', 0).attr('x2', iW)
        .attr('y1', (d) => yScale(d)).attr('y2', (d) => yScale(d))
        .attr('stroke', (d) => d === 0 ? border : borderSubtle)
        .attr('stroke-width', (d) => d === 0 ? 1 : 0.5);

      // Ticks.
      let tickG = g.select<SVGGElement>('g.sbc-ticks');
      if (tickG.empty()) tickG = g.append('g').attr('class', 'sbc-ticks');
      tickG.selectAll<SVGTextElement, number>('text.tx')
        .data(zTicks).join('text').attr('class', 'tx')
        .attr('x', (d) => xScale(d)).attr('y', iH + 14)
        .attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));
      tickG.selectAll<SVGTextElement, number>('text.ty')
        .data(zTicks).join('text').attr('class', 'ty')
        .attr('x', -8).attr('y', (d) => yScale(d) + 3.5)
        .attr('text-anchor', 'end').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => String(d));

      g.select<SVGGElement>('g.sbc-boundary').selectAll('line.bl').remove();

      // Genre colour lookup.
      const genreColors: Record<string, string> = {};
      for (const [genre, cssVar] of Object.entries(MUSIC_GENRE_COLOR_VARS)) {
        genreColors[genre] = style.getPropertyValue(cssVar).trim();
      }

      // All-distances background lines.
      let alG = g.select<SVGGElement>('g.sbc-al');
      if (alG.empty()) {
        alG = g.insert('g', 'g.sbc-nn').attr('class', 'sbc-al').attr('clip-path', 'url(#sbc-clip)');
      }
      const nonRefSongs = withDist.filter((p) => p._idx !== refIdx);
      if (dmShowAllDistances) {
        alG.selectAll<SVGLineElement, IndexedMusic>('line.al')
          .data(nonRefSongs, (d) => String(d._idx))
          .join('line').attr('class', 'al')
          .attr('x1', xScale(projX(refSong))).attr('y1', yScale(projY(refSong)))
          .attr('x2', (d) => xScale(projX(d))).attr('y2', (d) => yScale(projY(d)))
          .attr('stroke', textSubtle)
          .attr('stroke-width', 0.8)
          .attr('opacity', (d) => Math.max(0.04, 0.45 * (1 - d.dist / maxDist)));
      } else {
        alG.selectAll('line.al').remove();
      }

      // Nearest-neighbour connecting lines.
      let nnG = g.select<SVGGElement>('g.sbc-nn');
      if (nnG.empty()) {
        nnG = g.insert('g', 'g.sbc-points').attr('class', 'sbc-nn').attr('clip-path', 'url(#sbc-clip)');
      }
      nnG.selectAll<SVGLineElement, IndexedMusic>('line.nn')
        .data(neighbours, (d) => String(d._idx))
        .join('line').attr('class', 'nn')
        .attr('x1', xScale(projX(refSong))).attr('y1', yScale(projY(refSong)))
        .attr('x2', (d) => xScale(projX(d))).attr('y2', (d) => yScale(projY(d)))
        .attr('stroke', accent).attr('stroke-width', 1.5)
        .attr('stroke-dasharray', '4 3').attr('opacity', 0.7);

      // Scatter points.
      let pointsG = g.select<SVGGElement>('g.sbc-points');
      if (pointsG.empty()) {
        pointsG = g.append('g').attr('class', 'sbc-points').attr('clip-path', 'url(#sbc-clip)');
      }
      const pts = pointsG
        .selectAll<SVGCircleElement, IndexedMusic>('circle.sp')
        .data(withDist, (d) => String(d._idx));
      pts.exit().remove();

      const entered = pts.enter()
        .append('circle').attr('class', 'sp')
        .attr('r', 0)
        .attr('cx', (d) => xScale(projX(d)))
        .attr('cy', (d) => yScale(projY(d)))
        .attr('cursor', 'pointer');
      const all = entered.merge(pts);

      all
        .on('mouseover', function (event, d) {
          d3.select(this).raise().attr('r', 9).attr('fill-opacity', 0.9);
          const [px, py] = d3.pointer(event, svgRef.current!);
          const distLabel = d._idx === refIdx ? 'reference' : `dist: ${d.dist.toFixed(3)}`;
          setTooltip({ label: `${d.label}  |  ${distLabel}`, px, py });
        })
        .on('mouseout', function (_, d) {
          const r = d._idx === refIdx ? 10 : neighbourIdxSet.has(d._idx) ? 7 : 5.5;
          d3.select(this).attr('r', r).attr('fill-opacity', d._idx === refIdx ? 0.95 : 0.65);
          setTooltip(null);
        });

      all.transition().duration(400)
        .attr('cx', (d) => xScale(projX(d)))
        .attr('cy', (d) => yScale(projY(d)))
        .attr('r', (d) => d._idx === refIdx ? 10 : neighbourIdxSet.has(d._idx) ? 7 : 5.5)
        .attr('fill', (d) => d._idx === refIdx ? accent : (genreColors[d.label] ?? textMuted))
        .attr('fill-opacity', (d) => d._idx === refIdx ? 0.95 : 0.65)
        .attr('stroke', (d) => {
          if (d._idx === refIdx) return accent;
          if (neighbourIdxSet.has(d._idx)) return accent;
          return genreColors[d.label] ?? textMuted;
        })
        .attr('stroke-width', (d) => {
          if (d._idx === refIdx) return 2.5;
          if (neighbourIdxSet.has(d._idx)) return 2.5;
          return 1.2;
        });

      // Reference song label.
      let refLabelG = g.select<SVGGElement>('g.sbc-reflabel');
      if (refLabelG.empty()) refLabelG = g.append('g').attr('class', 'sbc-reflabel');
      refLabelG.selectAll<SVGTextElement, MusicPoint>('text.ref')
        .data([refSong])
        .join('text').attr('class', 'ref')
        .attr('x', xScale(projX(refSong)) + 14)
        .attr('y', yScale(projY(refSong)) - 6)
        .attr('font-size', 10).attr('font-weight', '600')
        .attr('fill', accent)
        .attr('font-family', 'var(--font-display, system-ui)')
        .text('Reference song');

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
  }, [config, classData, patientData, musicData, isPatientMode, isMusicMode, isCatMode, isScalingMode, isDistanceMode, mXFeature, mYFeature, mShowGenreLabels, mHighlightSong, catEncoding, catXFeature, catShowDistances, catReferenceGenre, scScalingMethod, scXFeature, scYFeature, scShowDistanceLine, dmMetric, dmNumNeighbours, dmReferenceGenre, dmShowAllDistances, showBoundary, ptShowOutlierFlags, cw, numClasses]);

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
