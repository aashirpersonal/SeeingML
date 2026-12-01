// LAYOUT RULE: This component renders canvas only. No layout wrappers.
// PlaygroundSection.tsx owns the 3-column layout.
//
// Pure helpers and mode-specific constants live in @lib/utils/scatterBoundary.
// This file keeps the React/D3 rendering glue. Splitting per-mode sub-components
// is the next step — intentionally deferred to keep this change safely minimal.

import { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import * as d3 from 'd3';
import { randomClassificationDataset } from '@lib/generators/randomClassificationDataset';
import type { ClassificationPoint } from '@lib/generators/randomClassificationDataset';
import { generatePatientDataset, generateFeatureSelectionDataset } from '@lib/generators/patientDataset';
import type { PatientPoint, FeatureSelectionPoint } from '@lib/generators/patientDataset';
import { useContainerSize } from '@lib/hooks/useContainerSize';
import type { PlaygroundContent } from '@lib/types';
import { generateMusicFeatureDataset } from '@lib/generators/musicFeatureDataset';
import type { MusicPoint } from '@lib/generators/musicFeatureDataset';
import {
  MARGIN,
  ASPECT,
  CLASS_COLOR_VARS,
  PT_X,
  PT_Y,
  PT_X_TICKS,
  PT_Y_TICKS,
  MUSIC_FEATURE_DOMAINS,
  MUSIC_FEATURE_LABELS,
  MUSIC_FEATURE_TICKS,
  MUSIC_GENRE_COLOR_VARS,
  CAT_GENRE_INT_MAP,
  CAT_INT_TICK_LABELS,
  CAT_GENRES,
  computeCentroids,
  bisectorSegments,
  computeOutlierFlags,
} from '@lib/utils/scatterBoundary';
import type { BoundarySegment } from '@lib/utils/scatterBoundary';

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
  const isFeatureSelectionMode = 'featureX' in values && 'scoringMethod' in values;
  // Splits mode: runs alongside classification mode, styles each point by its
  // train/val/test assignment and trains the boundary on train points only.
  const isSplitsMode = 'trainRatio' in values;

  // ── Classification mode parameters ──────────────────────────────────────────
  const pointsPerClass = (values['pointsPerClass'] as number) ?? 60;
  const noiseLevel = (values['noiseLevel'] as number) ?? 0.1;
  const numClasses = Number((values['numClasses'] as string | number) ?? 2);
  const showBoundary = (values['showBoundary'] as boolean) ?? false;
  const showTable = (values['showTable'] as boolean) ?? false;

  // ── Splits mode parameters (only meaningful when isSplitsMode) ──────────────
  const trainRatio = (values['trainRatio'] as number) ?? 0.7;
  const stratify = (values['stratify'] as boolean) ?? true;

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

  // ── Feature selection mode parameters ────────────────────────────────────
  const fsFeatureX = (values['featureX'] as string) ?? 'prior_admissions';
  const fsFeatureY = (values['featureY'] as string) ?? 'length_of_stay';
  const fsScoringMethod = (values['scoringMethod'] as string) ?? 'pearson';
  const fsFsBoundary = (values['showBoundary'] as boolean) ?? true;

  // ── Distance metric mode parameters ──────────────────────────────────────
  const dmMetric = (values['distanceMetric'] as string) ?? 'euclidean';
  const dmNumNeighbours = (values['numNeighbours'] as number) ?? 5;
  const dmReferenceGenre = (values['referenceGenre'] as string) ?? 'jazz';
  const dmShowAllDistances = (values['showAllDistances'] as boolean) ?? false;

  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const { width: cw } = useContainerSize(containerRef);

  const [tooltip, setTooltip] = useState<{ label: string; px: number; py: number } | null>(null);
  const [hoveredRow, setHoveredRow] = useState<number | null>(null);
  const [resolvedClassColors, setResolvedClassColors] = useState<string[]>([]);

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

  // ── Splits mode: per-point train/val/test assignment ────────────────────────
  // Stratified path splits each class independently so the class ratio is
  // preserved in every subset. Unstratified path does a deterministic
  // pseudo-shuffle then slices by position, which lets class proportions drift
  // — exactly what the stratify toggle is there to demonstrate.
  type Split = 'train' | 'val' | 'test';
  const splitAssignments = useMemo<Split[]>(() => {
    if (!isSplitsMode) return [];
    const valRatio = (1 - trainRatio) / 2;
    const N = classData.length;
    const assignments = new Array<Split>(N);

    if (stratify) {
      const byClass = new Map<number, number[]>();
      classData.forEach((p, i) => {
        const bucket = byClass.get(p.classLabel) ?? [];
        bucket.push(i);
        byClass.set(p.classLabel, bucket);
      });
      byClass.forEach((indices) => {
        const nc = indices.length;
        const nTrain = Math.round(nc * trainRatio);
        const nVal = Math.round(nc * valRatio);
        indices.forEach((origIdx, j) => {
          if (j < nTrain) assignments[origIdx] = 'train';
          else if (j < nTrain + nVal) assignments[origIdx] = 'val';
          else assignments[origIdx] = 'test';
        });
      });
    } else {
      const nTrain = Math.round(N * trainRatio);
      const nVal = Math.round(N * valRatio);
      // Deterministic pseudo-random order independent of class. Hash is seeded
      // by index so the same ratio+stratify combination always produces the
      // same shuffle — no flickering on re-renders.
      const order = Array.from({ length: N }, (_v, i) => i).sort((a, b) => {
        const ha = Math.sin(a * 12.9898 + 78.233) * 43758.5453;
        const hb = Math.sin(b * 12.9898 + 78.233) * 43758.5453;
        return (ha - Math.floor(ha)) - (hb - Math.floor(hb));
      });
      order.forEach((pointIdx, position) => {
        if (position < nTrain) assignments[pointIdx] = 'train';
        else if (position < nTrain + nVal) assignments[pointIdx] = 'val';
        else assignments[pointIdx] = 'test';
      });
    }
    return assignments;
  }, [isSplitsMode, classData, trainRatio, stratify]);

  // ── Resolve CSS-var class colours for the table panel ───────────────────────
  useEffect(() => {
    const resolve = () => {
      const style = getComputedStyle(document.documentElement);
      setResolvedClassColors(
        CLASS_COLOR_VARS.map((v) => style.getPropertyValue(v).trim()),
      );
    };
    resolve();
    const observer = new MutationObserver(resolve);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    return () => observer.disconnect();
  }, []);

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

  // ── Feature selection data (static — deterministic, seed=42, n=200) ─────────
  const fsData = useMemo<FeatureSelectionPoint[]>(
    () => isFeatureSelectionMode ? generateFeatureSelectionDataset(42, 200) : [],
    [isFeatureSelectionMode],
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
    // FEATURE SELECTION MODE
    // ══════════════════════════════════════════════════════════════════════════
    if (isFeatureSelectionMode) {
      type FSKey = keyof Omit<FeatureSelectionPoint, 'readmitted'>;
      const getFSVal = (p: FeatureSelectionPoint, feat: string) =>
        (p as unknown as Record<string, number>)[feat] ?? 0;

      const FS_FEATURES: FSKey[] = [
        'prior_admissions', 'length_of_stay', 'medications',
        'age', 'distance_km', 'id_digit_sum',
      ];
      const FS_LABELS: Record<string, string> = {
        prior_admissions: 'Prior Admissions',
        length_of_stay: 'Length of Stay',
        medications: 'Medications',
        age: 'Age',
        distance_km: 'Distance',
        id_digit_sum: 'ID Digit Sum',
      };

      // ── Layout ─────────────────────────────────────────────────────────────
      const scatterW = Math.floor(iW * 0.58);
      const barPanelX = Math.floor(iW * 0.63);
      const barW = iW - barPanelX;

      // ── Scales ─────────────────────────────────────────────────────────────
      const xScale = d3.scaleLinear([0, 1], [0, scatterW]);
      const yScale = d3.scaleLinear([0, 1], [iH, 0]);

      // ── Score helpers ───────────────────────────────────────────────────────
      const tgt = fsData.map((p) => p.readmitted);

      function pearsonAbs(vals: number[]): number {
        const n = vals.length;
        if (n === 0) return 0;
        const mx = vals.reduce((s, v) => s + v, 0) / n;
        const my = tgt.reduce((s, v) => s + v, 0) / n;
        const num = vals.reduce((s, v, i) => s + (v - mx) * ((tgt[i] ?? 0) - my), 0);
        const denX = Math.sqrt(vals.reduce((s, v) => s + (v - mx) ** 2, 0));
        const denY = Math.sqrt(tgt.reduce((s, v) => s + (v - my) ** 2, 0));
        return denX === 0 || denY === 0 ? 0 : Math.abs(num / (denX * denY));
      }

      function mutualInfo(vals: number[]): number {
        const n = vals.length;
        if (n === 0) return 0;
        const BINS = 5;
        const binned = vals.map((v) => Math.min(BINS - 1, Math.floor(v * BINS)));
        const joint: [number, number][] = Array.from({ length: BINS }, () => [0, 0]);
        const margX = Array(BINS).fill(0) as number[];
        const margY = [0, 0] as [number, number];
        for (let i = 0; i < n; i++) {
          const b = binned[i]!;
          const t = tgt[i]!;
          joint[b]![t] += 1;
          margX[b] += 1;
          margY[t] += 1;
        }
        let mi = 0;
        for (let b = 0; b < BINS; b++) {
          for (let t = 0; t < 2; t++) {
            const pxy = joint[b]![t]! / n;
            const px = margX[b]! / n;
            const py = margY[t]! / n;
            if (pxy > 0 && px > 0 && py > 0) {
              mi += pxy * Math.log2(pxy / (px * py));
            }
          }
        }
        return Math.max(0, mi);
      }

      function varianceSc(vals: number[]): number {
        const n = vals.length;
        if (n === 0) return 0;
        const mean = vals.reduce((s, v) => s + v, 0) / n;
        return vals.reduce((s, v) => s + (v - mean) ** 2, 0) / n;
      }

      function computeScore(feat: string): number {
        const vals = fsData.map((p) => getFSVal(p, feat));
        if (fsScoringMethod === 'pearson') return pearsonAbs(vals);
        if (fsScoringMethod === 'mutual_info') return mutualInfo(vals);
        return varianceSc(vals);
      }

      interface BarDatum { feature: string; label: string; score: number; selected: boolean; rank: number }
      const scored = FS_FEATURES
        .map((feat) => ({ feature: feat, label: FS_LABELS[feat] ?? feat, score: computeScore(feat) }))
        .sort((a, b) => b.score - a.score);
      const barData: BarDatum[] = scored.map((s, rank) => ({
        ...s,
        selected: s.feature === fsFeatureX || s.feature === fsFeatureY,
        rank,
      }));
      const maxScore = barData[0]?.score ?? 0.001;

      // ── Grid ───────────────────────────────────────────────────────────────
      let fsGridG = g.select<SVGGElement>('g.sbc-fsgrid');
      if (fsGridG.empty()) {
        fsGridG = g.insert('g', 'g.sbc-fsboundary').attr('class', 'sbc-fsgrid').attr('clip-path', 'url(#sbc-clip)');
      }
      const fsTicks = [0, 0.25, 0.5, 0.75, 1.0];
      fsGridG.selectAll<SVGLineElement, number>('line.fsgx')
        .data(fsTicks).join('line').attr('class', 'fsgx')
        .attr('x1', (d) => xScale(d)).attr('x2', (d) => xScale(d))
        .attr('y1', 0).attr('y2', iH)
        .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
      fsGridG.selectAll<SVGLineElement, number>('line.fsgy')
        .data(fsTicks).join('line').attr('class', 'fsgy')
        .attr('x1', 0).attr('x2', scatterW)
        .attr('y1', (d) => yScale(d)).attr('y2', (d) => yScale(d))
        .attr('stroke', borderSubtle).attr('stroke-width', 0.5);

      // ── Axis labels ────────────────────────────────────────────────────────
      axG.selectAll<SVGTextElement, string>('text.axlx')
        .data([FS_LABELS[fsFeatureX] ?? fsFeatureX]).join('text').attr('class', 'axlx')
        .attr('x', scatterW / 2).attr('y', iH + 34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);
      axG.selectAll<SVGTextElement, string>('text.axly')
        .data([FS_LABELS[fsFeatureY] ?? fsFeatureY]).join('text').attr('class', 'axly')
        .attr('transform', 'rotate(-90)').attr('x', -iH / 2).attr('y', -34)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);

      // ── Tick labels ────────────────────────────────────────────────────────
      let fsTickG = g.select<SVGGElement>('g.sbc-fsticks');
      if (fsTickG.empty()) fsTickG = g.append('g').attr('class', 'sbc-fsticks');
      fsTickG.selectAll<SVGTextElement, number>('text.fstx')
        .data([0, 0.5, 1.0]).join('text').attr('class', 'fstx')
        .attr('x', (d) => xScale(d)).attr('y', iH + 14)
        .attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => d.toFixed(1));
      fsTickG.selectAll<SVGTextElement, number>('text.fsty')
        .data([0, 0.5, 1.0]).join('text').attr('class', 'fsty')
        .attr('x', -8).attr('y', (d) => yScale(d) + 3.5)
        .attr('text-anchor', 'end').attr('font-size', 10).attr('fill', textSubtle)
        .text((d) => d.toFixed(1));

      // ── Decision boundary ─────────────────────────────────────────────────
      let fsBoundG = g.select<SVGGElement>('g.sbc-fsboundary');
      if (fsBoundG.empty()) {
        fsBoundG = g.insert('g', 'g.sbc-fspoints').attr('class', 'sbc-fsboundary').attr('clip-path', 'url(#sbc-clip)');
      }
      if (fsFsBoundary && fsData.length > 0) {
        const c0pts = fsData.filter((p) => p.readmitted === 0);
        const c1pts = fsData.filter((p) => p.readmitted === 1);
        const c0x = c0pts.reduce((s, p) => s + getFSVal(p, fsFeatureX), 0) / (c0pts.length || 1);
        const c0y = c0pts.reduce((s, p) => s + getFSVal(p, fsFeatureY), 0) / (c0pts.length || 1);
        const c1x = c1pts.reduce((s, p) => s + getFSVal(p, fsFeatureX), 0) / (c1pts.length || 1);
        const c1y = c1pts.reduce((s, p) => s + getFSVal(p, fsFeatureY), 0) / (c1pts.length || 1);
        const mx = (c0x + c1x) / 2;
        const my = (c0y + c1y) / 2;
        const dx = c1x - c0x;
        const dy = c1y - c0y;
        const len = Math.sqrt(dx * dx + dy * dy) || 1;
        const T = 2.0;
        const px = (-dy / len) * T;
        const py = (dx / len) * T;
        fsBoundG.selectAll<SVGLineElement, number>('line.fsbl')
          .data([1]).join('line').attr('class', 'fsbl')
          .attr('x1', xScale(mx + px)).attr('y1', yScale(my + py))
          .attr('x2', xScale(mx - px)).attr('y2', yScale(my - py))
          .attr('stroke', textMuted).attr('stroke-width', 1.5)
          .attr('stroke-dasharray', '6 3').attr('opacity', 0.7);
      } else {
        fsBoundG.selectAll('line.fsbl').remove();
      }

      // ── Scatter points ─────────────────────────────────────────────────────
      const class0Color = style.getPropertyValue('--color-domain-5').trim() || '#f5a623';
      const class1Color = style.getPropertyValue('--color-domain-3').trim() || '#4a9eff';

      let fsPointsG = g.select<SVGGElement>('g.sbc-fspoints');
      if (fsPointsG.empty()) {
        fsPointsG = g.append('g').attr('class', 'sbc-fspoints').attr('clip-path', 'url(#sbc-clip)');
      }

      type IndexedFS = FeatureSelectionPoint & { _idx: number };
      const indexedFS: IndexedFS[] = fsData.map((p, i) => ({ ...p, _idx: i }));

      const fsPts = fsPointsG
        .selectAll<SVGCircleElement, IndexedFS>('circle.sp')
        .data(indexedFS, (d) => String(d._idx));
      fsPts.exit().remove();
      const fsEntered = fsPts.enter()
        .append('circle').attr('class', 'sp')
        .attr('r', 0)
        .attr('cx', (d) => xScale(getFSVal(d, fsFeatureX)))
        .attr('cy', (d) => yScale(getFSVal(d, fsFeatureY)))
        .attr('cursor', 'pointer');
      const fsAll = fsEntered.merge(fsPts);

      fsAll
        .on('mouseover', function (event, d) {
          d3.select(this).raise().attr('r', 8).attr('fill-opacity', 0.9);
          const [px2, py2] = d3.pointer(event, svgRef.current!);
          const xVal = getFSVal(d, fsFeatureX).toFixed(2);
          const yVal = getFSVal(d, fsFeatureY).toFixed(2);
          const outcome = d.readmitted === 1 ? 'Readmitted' : 'Not Readmitted';
          setTooltip({ label: `${outcome}  |  ${FS_LABELS[fsFeatureX] ?? fsFeatureX}: ${xVal}  ${FS_LABELS[fsFeatureY] ?? fsFeatureY}: ${yVal}`, px: px2, py: py2 });
        })
        .on('mouseout', function () {
          d3.select(this).attr('r', 5).attr('fill-opacity', 0.72);
          setTooltip(null);
        });

      fsAll.transition().duration(300)
        .attr('cx', (d) => xScale(getFSVal(d, fsFeatureX)))
        .attr('cy', (d) => yScale(getFSVal(d, fsFeatureY)))
        .attr('r', 5)
        .attr('fill', (d) => d.readmitted === 1 ? class1Color : class0Color)
        .attr('fill-opacity', 0.72)
        .attr('stroke', (d) => d.readmitted === 1 ? class1Color : class0Color)
        .attr('stroke-width', 1.0);

      // ── Importance bar chart ───────────────────────────────────────────────
      const BAR_H = 22;
      const BAR_GAP = 10;
      const BAR_LABEL_W = 84;
      const BAR_VALUE_W = 40;
      const BAR_AREA_W = Math.max(20, barW - BAR_LABEL_W - BAR_VALUE_W - 6);
      const totalBarH = barData.length * (BAR_H + BAR_GAP) - BAR_GAP;
      const barOffsetY = Math.max(24, (iH - totalBarH) / 2);
      const barScale = d3.scaleLinear([0, maxScore], [0, BAR_AREA_W]);

      let fsPanelG = g.select<SVGGElement>('g.sbc-fspanel');
      if (fsPanelG.empty()) fsPanelG = g.append('g').attr('class', 'sbc-fspanel');

      fsPanelG.selectAll<SVGTextElement, string>('text.fstitle')
        .data(['Feature Importance']).join('text').attr('class', 'fstitle')
        .attr('x', barPanelX + barW / 2).attr('y', barOffsetY - 18)
        .attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', textMuted)
        .text((d) => d);

      const methodLabel = fsScoringMethod === 'pearson' ? 'Pearson |r|'
        : fsScoringMethod === 'mutual_info' ? 'Mutual Info' : 'Variance';
      fsPanelG.selectAll<SVGTextElement, string>('text.fsmethod')
        .data([methodLabel]).join('text').attr('class', 'fsmethod')
        .attr('x', barPanelX + barW / 2).attr('y', barOffsetY - 5)
        .attr('text-anchor', 'middle').attr('font-size', 9).attr('fill', textSubtle)
        .attr('font-family', 'var(--font-mono, monospace)')
        .text((d) => d);

      const barsG = fsPanelG.selectAll<SVGGElement, BarDatum>('g.fsbar')
        .data(barData, (d) => d.feature)
        .join(
          (enter) => enter.append('g').attr('class', 'fsbar')
            .attr('transform', (d) => `translate(${barPanelX},${barOffsetY + d.rank * (BAR_H + BAR_GAP)})`),
          (update) => update,
          (exit) => exit.remove(),
        );

      barsG.transition().duration(300)
        .attr('transform', (d) => `translate(${barPanelX},${barOffsetY + d.rank * (BAR_H + BAR_GAP)})`);

      barsG.selectAll<SVGTextElement, BarDatum>('text.fslabel')
        .data((d) => [d]).join('text').attr('class', 'fslabel')
        .attr('x', BAR_LABEL_W - 4).attr('y', BAR_H / 2)
        .attr('text-anchor', 'end').attr('dominant-baseline', 'middle')
        .attr('font-size', 10)
        .attr('fill', (d) => d.selected ? accent : textMuted)
        .attr('font-weight', (d) => d.selected ? '600' : '400')
        .text((d) => d.label.length > 12 ? d.label.slice(0, 11) + '…' : d.label);

      barsG.selectAll<SVGRectElement, BarDatum>('rect.fsbg')
        .data((d) => [d]).join('rect').attr('class', 'fsbg')
        .attr('x', BAR_LABEL_W).attr('y', (BAR_H - 14) / 2)
        .attr('width', BAR_AREA_W).attr('height', 14)
        .attr('rx', 2).attr('fill', bgElevated);

      barsG.selectAll<SVGRectElement, BarDatum>('rect.fsfill')
        .data((d) => [d]).join('rect').attr('class', 'fsfill')
        .attr('x', BAR_LABEL_W).attr('y', (BAR_H - 14) / 2)
        .attr('height', 14).attr('rx', 2)
        .attr('fill', accent)
        .attr('fill-opacity', (d) => d.selected ? 0.9 : 0.28)
        .transition().duration(300)
        .attr('width', (d) => barScale(d.score));

      const dps = fsScoringMethod === 'variance' ? 3 : 2;
      barsG.selectAll<SVGTextElement, BarDatum>('text.fsscore')
        .data((d) => [d]).join('text').attr('class', 'fsscore')
        .attr('x', BAR_LABEL_W + BAR_AREA_W + 4).attr('y', BAR_H / 2)
        .attr('dominant-baseline', 'middle').attr('font-size', 9)
        .attr('fill', (d) => d.selected ? accent : textSubtle)
        .attr('font-family', 'var(--font-mono, monospace)')
        .text((d) => d.score.toFixed(dps));

      // ── Legend ─────────────────────────────────────────────────────────────
      let fsLegG = g.select<SVGGElement>('g.sbc-fsleg');
      if (fsLegG.empty()) fsLegG = g.append('g').attr('class', 'sbc-fsleg');
      const legY = iH + 22;
      type LegItem = { label: string; color: string; ox: number };
      const legItems: LegItem[] = [
        { label: 'Not Readmitted', color: class0Color, ox: 0 },
        { label: 'Readmitted', color: class1Color, ox: 130 },
      ];
      const legGroups = fsLegG.selectAll<SVGGElement, LegItem>('g.fslg')
        .data(legItems).join('g').attr('class', 'fslg')
        .attr('transform', (d) => `translate(${d.ox},0)`);
      legGroups.selectAll<SVGCircleElement, LegItem>('circle').data((d) => [d]).join('circle')
        .attr('cx', 6).attr('cy', legY).attr('r', 4)
        .attr('fill', (d) => d.color).attr('fill-opacity', 0.8);
      legGroups.selectAll<SVGTextElement, LegItem>('text').data((d) => [d]).join('text')
        .attr('x', 14).attr('y', legY + 1).attr('dominant-baseline', 'middle')
        .attr('font-size', 10).attr('fill', textMuted).text((d) => d.label);

      // Clear artefacts from other modes
      g.select<SVGGElement>('g.sbc-boundary').selectAll('line.bl').remove();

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
    const showBoundaryNow = showBoundary || isSplitsMode;
    if (showBoundaryNow) {
      // In splits mode the decision boundary is learned from TRAIN points only.
      // That is the whole pedagogical point: moving the train ratio slider
      // subtly shifts the boundary because the centroids are computed on a
      // different subset, which is the same mechanism that makes a real model's
      // parameters change when the training set changes.
      const dataForBoundary = isSplitsMode
        ? classData.filter((_p, i) => splitAssignments[i] === 'train')
        : classData;
      const centroids = computeCentroids(dataForBoundary, numClasses);
      const segments = bisectorSegments(centroids);
      boundaryG
        .selectAll<SVGLineElement, BoundarySegment>('line.bl')
        .data(segments)
        .join('line')
        .attr('class', 'bl')
        .attr('x1', (d) => xScale(d.x1)).attr('y1', (d) => yScale(d.y1))
        .attr('x2', (d) => xScale(d.x2)).attr('y2', (d) => yScale(d.y2))
        .attr('stroke', isSplitsMode ? accent : textMuted)
        .attr('stroke-width', isSplitsMode ? 2.25 : 1.5)
        .attr('stroke-dasharray', isSplitsMode ? null : '6 3')
        .attr('opacity', isSplitsMode ? 0.9 : 0.7);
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

    all.attr('data-idx', (_d, i) => i);

    all
      .on('mouseover', function (event, d) {
        d3.select(this).raise().attr('r', 8).attr('fill-opacity', 0.9);
        const [px, py] = d3.pointer(event, svgRef.current!);
        setTooltip({
          label: `(${d.x.toFixed(2)}, ${d.y.toFixed(2)})  class ${d.classLabel}`,
          px,
          py,
        });
        const idx = Number(d3.select(this).attr('data-idx'));
        setHoveredRow(idx < 10 ? idx : null);
      })
      .on('mouseout', function () {
        d3.select(this).attr('r', 6).attr('fill-opacity', 0.5);
        setTooltip(null);
        setHoveredRow(null);
      });

    // Per-split visual style lookups. Same table is used for point radius,
    // fill opacity, stroke width and stroke dash — so reading a single
    // "style[s]" object keeps the transition calls below compact.
    const splitStyle: Record<Split, { r: number; op: number; sw: number; dash: string | null }> = {
      train: { r: 6.5, op: 0.65, sw: 1.8, dash: null },
      val:   { r: 5.0, op: 0.32, sw: 1.2, dash: null },
      test:  { r: 4.5, op: 0.10, sw: 1.2, dash: '3 2' },
    };

    all
      .transition()
      .duration(300)
      .attr('cx', (d) => xScale(d.x))
      .attr('cy', (d) => yScale(d.y))
      .attr('r', (_d, i) => (isSplitsMode ? splitStyle[splitAssignments[i]!].r : 6))
      .attr('fill', (d) => classColors[d.classLabel] ?? classColors[0]!)
      .attr('fill-opacity', (_d, i) => (isSplitsMode ? splitStyle[splitAssignments[i]!].op : 0.5))
      .attr('stroke', (d) => classColors[d.classLabel] ?? classColors[0]!)
      .attr('stroke-width', (_d, i) => (isSplitsMode ? splitStyle[splitAssignments[i]!].sw : 1.5))
      .attr('stroke-dasharray', (_d, i) => (isSplitsMode ? splitStyle[splitAssignments[i]!].dash : null));

    // ── Split legend (splits mode only) ──────────────────────────────────────
    // Three rows in the top-right corner of the plot showing split counts.
    // Each row's swatch uses the same opacity/dash style as the points so the
    // legend reads as "the dim/dashed dots are test applicants".
    let legendG = g.select<SVGGElement>('g.sbc-split-legend');
    if (isSplitsMode) {
      if (legendG.empty()) legendG = g.append('g').attr('class', 'sbc-split-legend');
      legendG.selectAll('*').remove();

      const counts: Record<Split, number> = { train: 0, val: 0, test: 0 };
      splitAssignments.forEach((s) => { counts[s] += 1; });

      // Stratified flag — show whether each class is balanced across splits.
      // When stratify=false and trainRatio is extreme, class counts within
      // val/test can drift from the 50/50 underlying ratio; surfacing this
      // makes the stratify toggle visually meaningful.
      const perClass: Record<Split, number[]> = {
        train: new Array(numClasses).fill(0),
        val:   new Array(numClasses).fill(0),
        test:  new Array(numClasses).fill(0),
      };
      classData.forEach((p, i) => { perClass[splitAssignments[i]!][p.classLabel] += 1; });

      const LEGEND_W = 138;
      const ROW_H = 18;
      const rowsData: { label: string; key: Split }[] = [
        { label: 'Train',      key: 'train' },
        { label: 'Validation', key: 'val'   },
        { label: 'Test',       key: 'test'  },
      ];
      const legendX = iW - LEGEND_W - 6;
      const legendY = 6;
      const legendH = rowsData.length * ROW_H + 10;

      legendG.append('rect')
        .attr('x', legendX).attr('y', legendY)
        .attr('width', LEGEND_W).attr('height', legendH)
        .attr('rx', 4)
        .attr('fill', bgElevated).attr('opacity', 0.9)
        .attr('stroke', border).attr('stroke-width', 0.75);

      rowsData.forEach((row, rowIdx) => {
        const y = legendY + 12 + rowIdx * ROW_H;
        const style = splitStyle[row.key];
        // Swatch — a small filled-and-stroked circle echoing the point style
        legendG.append('circle')
          .attr('cx', legendX + 12).attr('cy', y - 3)
          .attr('r', 5)
          .attr('fill', textMuted).attr('fill-opacity', Math.max(style.op, 0.25))
          .attr('stroke', textMuted).attr('stroke-width', style.sw)
          .attr('stroke-dasharray', style.dash);
        // Label + count
        const cls = perClass[row.key];
        const cStr = numClasses === 2 ? ` (${cls[0]}/${cls[1]})` : '';
        legendG.append('text')
          .attr('x', legendX + 24).attr('y', y)
          .attr('font-size', 10)
          .attr('fill', textMuted)
          .text(`${row.label}: ${counts[row.key]}${cStr}`);
      });
    } else {
      legendG.remove();
    }
  }, [config, classData, patientData, musicData, fsData, splitAssignments, isPatientMode, isMusicMode, isCatMode, isScalingMode, isDistanceMode, isFeatureSelectionMode, isSplitsMode, mXFeature, mYFeature, mShowGenreLabels, mHighlightSong, catEncoding, catXFeature, catShowDistances, catReferenceGenre, scScalingMethod, scXFeature, scYFeature, scShowDistanceLine, dmMetric, dmNumNeighbours, dmReferenceGenre, dmShowAllDistances, showBoundary, ptShowOutlierFlags, fsFeatureX, fsFeatureY, fsScoringMethod, fsFsBoundary, cw, numClasses]);

  useEffect(() => {
    draw();
  }, [draw]);

  useEffect(() => {
    const observer = new MutationObserver(() => draw());
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    return () => observer.disconnect();
  }, [draw]);

  // ── Sync table-row hover → SVG circle highlight ──────────────────────────────
  useEffect(() => {
    if (!svgRef.current) return;
    d3.select(svgRef.current)
      .selectAll<SVGCircleElement, ClassificationPoint>('circle.sp')
      .attr('r', function () {
        const idx = Number(d3.select(this).attr('data-idx'));
        return hoveredRow !== null && idx === hoveredRow ? 8 : 6;
      })
      .attr('fill-opacity', function () {
        const idx = Number(d3.select(this).attr('data-idx'));
        return hoveredRow !== null && idx === hoveredRow ? 0.9 : 0.5;
      });
  }, [hoveredRow]);

  return (
    <div className={showTable ? 'flex items-start gap-4 w-full' : undefined}>
      <div
        ref={containerRef}
        className="relative w-full"
        style={showTable ? { flex: '0 0 60%', minWidth: 0 } : undefined}
      >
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

      {showTable && (
        <div
          className="flex-1 overflow-auto rounded-[var(--radius-sm)] border border-[var(--color-border)]"
          style={{ minWidth: 0 }}
        >
          <table className="w-full font-mono text-xs">
            <thead>
              <tr className="border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)]">
                <th className="px-3 py-2 text-left font-semibold text-[var(--color-text-subtle)]">#</th>
                <th className="px-3 py-2 text-right font-semibold text-[var(--color-text-subtle)]">Meas. A</th>
                <th className="px-3 py-2 text-right font-semibold text-[var(--color-text-subtle)]">Meas. B</th>
                <th className="px-3 py-2 text-left font-semibold text-[var(--color-text-subtle)]">Outcome</th>
              </tr>
            </thead>
            <tbody>
              {classData.slice(0, 10).map((pt, i) => {
                const color = resolvedClassColors[pt.classLabel] ?? '';
                const label = pt.classLabel === 0 ? 'Rejected' : 'Approved';
                const isHovered = hoveredRow === i;
                return (
                  <tr
                    key={i}
                    className="border-b border-[var(--color-border)] transition-colors"
                    style={{ background: isHovered ? 'var(--color-bg-elevated)' : undefined }}
                    onMouseEnter={() => setHoveredRow(i)}
                    onMouseLeave={() => setHoveredRow(null)}
                  >
                    <td className="px-3 py-1.5 text-[var(--color-text-subtle)]">{i + 1}</td>
                    <td className="px-3 py-1.5 text-right text-[var(--color-text-muted)]">{pt.x.toFixed(2)}</td>
                    <td className="px-3 py-1.5 text-right text-[var(--color-text-muted)]">{pt.y.toFixed(2)}</td>
                    <td className="px-3 py-1.5" style={{ color }}>{label}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
