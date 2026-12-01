import { useMemo, useRef, useEffect, useCallback, useState } from 'react';
import * as d3 from 'd3';
import { useContainerSize } from '@lib/hooks/useContainerSize';
import type { PlaygroundContent } from '@lib/types';

const MARGIN = { top: 24, right: 24, bottom: 24, left: 24 };
const DOMAIN = 5; // coordinate range [-5, 5]
const BASIS_CLAMP = 3; // max drag extent for basis vectors
const GRID_EXT = DOMAIN * 2; // how far grid lines extend past domain

/** Convert a PointerEvent to SVG-local coordinates (no viewBox assumed). */
function getSVGPoint(svg: SVGSVGElement, e: PointerEvent): { x: number; y: number } {
  const rect = svg.getBoundingClientRect();
  return { x: e.clientX - rect.left, y: e.clientY - rect.top };
}

interface MatrixTransformPlaygroundProps {
  config: PlaygroundContent;
  values: Record<string, unknown>;
  setParameter: (id: string, value: unknown) => void;
}

export function MatrixTransformPlayground({ config, values, setParameter }: MatrixTransformPlaygroundProps) {
  // Determine mode once from config — stable for the component's lifetime.
  const isBasisMode = useMemo(
    () => config.parameters.some((p) => p.id === 'e1_x'),
    [config],
  );

  const isMatrixEntryMode = useMemo(
    () => config.parameters.some((p) => p.id === 'a'),
    [config],
  );

  const isCompositionMode = useMemo(
    () => config.parameters.some((p) => p.id === 'a1'),
    [config],
  );

  const isEigenvectorMode = useMemo(
    () => config.parameters.some((p) => p.id === 'a') && config.parameters.some((p) => p.id === 'show_eigenvectors'),
    [config],
  );

  // ── Vector-mode state ─────────────────────────────────────────────────────
  const showComponents = values['show_components'] as boolean;
  const showMagnitude = values['show_magnitude'] as boolean;
  const showUnitVector = values['show_unit_vector'] as boolean;
  const showComparison = (values['show_comparison'] as boolean) ?? false;

  const initialVx = (config.initialState['vx'] as number) ?? 3;
  const initialVy = (config.initialState['vy'] as number) ?? 2;
  const [vec, setVec] = useState({ vx: initialVx, vy: initialVy });

  // ── Basis-mode state (read from store via values prop) ────────────────────
  const e1x = (values['e1_x'] as number) ?? 1;
  const e1y = (values['e1_y'] as number) ?? 0;
  const e2x = (values['e2_x'] as number) ?? 0;
  const e2y = (values['e2_y'] as number) ?? 1;
  const showGrid = (values['show_grid'] as boolean) ?? true;
  const showSpanShading = (values['show_span_shading'] as boolean) ?? true;
  const showTargetPoint = (values['show_target_point'] as boolean) ?? false;
  const showIndependenceScore = (values['show_independence_score'] as boolean) ?? false;

  // ── Matrix-entry-mode state (read from store via values prop) ────────────────
  const a = (values['a'] as number) ?? 1;
  const b = (values['b'] as number) ?? 0;
  const c = (values['c'] as number) ?? 0;
  const d = (values['d'] as number) ?? 1;
  const matPreset = (values['preset'] as string) ?? 'identity';
  const showTestVector = (values['show_test_vector'] as boolean) ?? false;
  const testVx = (values['test_vx'] as number) ?? 1;
  const testVy = (values['test_vy'] as number) ?? 1;

  // ── Composition-mode state (read from store via values prop) ─────────────────
  const a1 = (values['a1'] as number) ?? 1;
  const b1 = (values['b1'] as number) ?? 0;
  const c1 = (values['c1'] as number) ?? 0;
  const d1 = (values['d1'] as number) ?? 1;
  const a2 = (values['a2'] as number) ?? 1;
  const b2 = (values['b2'] as number) ?? 0;
  const c2 = (values['c2'] as number) ?? 0;
  const d2 = (values['d2'] as number) ?? 1;
  const swapOrder = (values['swap_order'] as boolean) ?? false;
  const showIntermediate = (values['show_intermediate'] as boolean) ?? false;
  const comboPreset = (values['combo_preset'] as string) ?? 'identity-both';

  // ── Eigenvector-mode state (read from store via values prop) ─────────────────
  const showVectorField = (values['show_vector_field'] as boolean) ?? true;
  const showEigenvectors = (values['show_eigenvectors'] as boolean) ?? true;
  const evPreset = (values['ev_preset'] as string) ?? 'symmetric';

  // ── Shared refs ───────────────────────────────────────────────────────────
  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const { width: containerWidth } = useContainerSize(containerRef);

  const containerWidthRef = useRef(containerWidth);
  useEffect(() => { containerWidthRef.current = containerWidth; }, [containerWidth]);

  // ── Vector-mode refs ──────────────────────────────────────────────────────
  const vecRef = useRef(vec);
  const dragOffset = useRef<{ x: number; y: number } | null>(null);
  useEffect(() => { vecRef.current = vec; }, [vec]);

  // ── Basis-mode refs ───────────────────────────────────────────────────────
  const e1Ref = useRef({ x: e1x, y: e1y });
  const e2Ref = useRef({ x: e2x, y: e2y });
  const setParameterRef = useRef(setParameter);
  const basisDragTarget = useRef<'e1' | 'e2' | null>(null);
  useEffect(() => { e1Ref.current = { x: e1x, y: e1y }; }, [e1x, e1y]);
  useEffect(() => { e2Ref.current = { x: e2x, y: e2y }; }, [e2x, e2y]);
  useEffect(() => { setParameterRef.current = setParameter; }, [setParameter]);

  // ── Basis-mode target point state ─────────────────────────────────────────
  const [targetPoint, setTargetPoint] = useState<{ x: number; y: number } | null>(null);
  const targetPointRef = useRef(targetPoint);
  const showTargetPointRef = useRef(showTargetPoint);
  const setTargetPointRef = useRef(setTargetPoint);
  useEffect(() => { targetPointRef.current = targetPoint; }, [targetPoint]);
  useEffect(() => { showTargetPointRef.current = showTargetPoint; }, [showTargetPoint]);

  // ── Preset effect — apply canonical matrix when preset select changes ────────
  const lastPresetRef = useRef<string | null>(null);
  useEffect(() => {
    if (!isMatrixEntryMode || isEigenvectorMode) return;
    if (matPreset === lastPresetRef.current) return;
    lastPresetRef.current = matPreset;
    const PRESETS: Record<string, [number, number, number, number]> = {
      'identity':     [1,  0, 0,  1],
      'rotation-90':  [0, -1, 1,  0],
      'scale-2':      [2,  0, 0,  2],
      'shear':        [1,  1, 0,  1],
      'reflection-x': [1,  0, 0, -1],
    };
    const vals = PRESETS[matPreset];
    if (!vals) return;
    const [na, nb, nc, nd] = vals;
    setParameterRef.current('a', na);
    setParameterRef.current('b', nb);
    setParameterRef.current('c', nc);
    setParameterRef.current('d', nd);
  }, [matPreset, isMatrixEntryMode]);

  // ── Combo preset effect — set both A and B when combo_preset changes ────────
  const lastComboPresetRef = useRef<string | null>(null);
  useEffect(() => {
    if (!isCompositionMode) return;
    if (comboPreset === lastComboPresetRef.current) return;
    lastComboPresetRef.current = comboPreset;
    const COMBO_PRESETS: Record<string, [number, number, number, number, number, number, number, number]> = {
      'identity-both':       [1,  0, 0, 1,  1,  0, 0, 1],
      'rotation-then-shear': [0, -1, 1, 0,  1,  1, 0, 1],
      'shear-then-rotation': [1,  1, 0, 1,  0, -1, 1, 0],
      'scale-and-rotate':    [2,  0, 0, 2,  0, -1, 1, 0],
    };
    const vals = COMBO_PRESETS[comboPreset];
    if (!vals) return;
    const [na1, nb1, nc1, nd1, na2, nb2, nc2, nd2] = vals;
    setParameterRef.current('a1', na1);
    setParameterRef.current('b1', nb1);
    setParameterRef.current('c1', nc1);
    setParameterRef.current('d1', nd1);
    setParameterRef.current('a2', na2);
    setParameterRef.current('b2', nb2);
    setParameterRef.current('c2', nc2);
    setParameterRef.current('d2', nd2);
  }, [comboPreset, isCompositionMode]);

  // ── Eigenvector preset effect ─────────────────────────────────────────────
  const lastEigenPresetRef = useRef<string | null>(null);
  useEffect(() => {
    if (!isEigenvectorMode) return;
    if (evPreset === lastEigenPresetRef.current) return;
    lastEigenPresetRef.current = evPreset;
    const EV_PRESETS: Record<string, [number, number, number, number]> = {
      // Symmetric matrices are the PCA / covariance case — real, perpendicular
      // eigenvectors, positive eigenvalues.
      'symmetric':     [ 2,  1, 1,  2],
      // Diagonal matrices already have their eigenvectors along the axes.
      'diagonal':      [ 3,  0, 0,  1],
      // Rotation matrix — 90° rotation has complex eigenvalues, so no real
      // eigenvectors survive (every direction moves). Both aliases work.
      'rotation':      [ 0, -1, 1,  0],
      'rotation-90':   [ 0, -1, 1,  0],
      // Reflection across the x-axis — one eigenvalue +1 (fixed axis), one -1
      // (flipped axis). Demonstrates negative eigenvalues.
      'reflection':    [ 1,  0, 0, -1],
      // Shear matrix — one eigenvector repeated (degenerate eigenstructure).
      'shear':         [ 1,  1, 0,  1],
    };
    const vals = EV_PRESETS[evPreset];
    if (!vals) return;
    const [na, nb, nc, nd] = vals;
    setParameterRef.current('a', na);
    setParameterRef.current('b', nb);
    setParameterRef.current('c', nc);
    setParameterRef.current('d', nd);
  }, [evPreset, isEigenvectorMode]);

  // ── Draw ──────────────────────────────────────────────────────────────────
  const draw = useCallback(() => {
    if (!svgRef.current || containerWidth === 0) return;

    const size = containerWidth - MARGIN.left - MARGIN.right;
    const style = getComputedStyle(document.documentElement);
    const accent = style.getPropertyValue('--color-accent').trim();
    const domain5 = style.getPropertyValue('--color-domain-5').trim();
    const textMuted = style.getPropertyValue('--color-text-muted').trim();
    const textSubtle = style.getPropertyValue('--color-text-subtle').trim();
    const borderSubtle = style.getPropertyValue('--color-border-subtle').trim();
    const bgSubtle = style.getPropertyValue('--color-bg-subtle').trim();

    const svg = d3.select(svgRef.current);
    svg.selectAll('*').remove();

    const xScale = d3.scaleLinear([-DOMAIN, DOMAIN], [0, size]);
    const yScale = d3.scaleLinear([-DOMAIN, DOMAIN], [size, 0]);
    const ppu = size / (2 * DOMAIN);

    // ── Shared defs ────────────────────────────────────────────────────────
    const defs = svg.append('defs');

    defs
      .append('marker').attr('id', 'mt-vec-arrow')
      .attr('viewBox', '0 -5 10 10').attr('refX', 9).attr('refY', 0)
      .attr('markerWidth', 6).attr('markerHeight', 6).attr('orient', 'auto')
      .append('path').attr('d', 'M0,-5L10,0L0,5').attr('fill', accent);

    defs
      .append('marker').attr('id', 'mt-unit-arrow')
      .attr('viewBox', '0 -5 10 10').attr('refX', 9).attr('refY', 0)
      .attr('markerWidth', 6).attr('markerHeight', 6).attr('orient', 'auto')
      .append('path').attr('d', 'M0,-5L10,0L0,5').attr('fill', textMuted);

    defs
      .append('marker').attr('id', 'mt-e2-arrow')
      .attr('viewBox', '0 -5 10 10').attr('refX', 9).attr('refY', 0)
      .attr('markerWidth', 6).attr('markerHeight', 6).attr('orient', 'auto')
      .append('path').attr('d', 'M0,-5L10,0L0,5').attr('fill', domain5);

    const g = svg.append('g').attr('transform', `translate(${MARGIN.left},${MARGIN.top})`);

    if (isBasisMode) {
      // ── Basis mode ─────────────────────────────────────────────────────
      const ox = xScale(0);
      const oy = yScale(0);
      const det = e1x * e2y - e1y * e2x;
      const isDependent = Math.abs(det) < 0.1;

      // ── Span shading ───────────────────────────────────────────────────
      if (showSpanShading) {
        if (isDependent) {
          const mx = Math.abs(e1x) + Math.abs(e1y) > 0.01 ? e1x : e2x;
          const my = Math.abs(e1x) + Math.abs(e1y) > 0.01 ? e1y : e2y;
          const spanMag = Math.sqrt(mx * mx + my * my);
          if (spanMag > 0.01) {
            g.append('line')
              .attr('x1', ox - (mx / spanMag) * size)
              .attr('y1', oy + (my / spanMag) * size)
              .attr('x2', ox + (mx / spanMag) * size)
              .attr('y2', oy - (my / spanMag) * size)
              .attr('stroke', accent)
              .attr('stroke-width', 2)
              .attr('opacity', 0.4);
          }
        } else {
          g.append('rect')
            .attr('x', 0).attr('y', 0)
            .attr('width', size).attr('height', size)
            .attr('fill', accent)
            .attr('fill-opacity', 0.08);
        }
      }

      // ── Deformed grid ──────────────────────────────────────────────────
      if (showGrid) {
        const gridNs = d3.range(-DOMAIN, DOMAIN + 1);

        gridNs.forEach((n) => {
          const basePxX = ox + n * e1x * ppu;
          const basePxY = oy - n * e1y * ppu;
          g.append('line')
            .attr('x1', basePxX - GRID_EXT * e2x * ppu)
            .attr('y1', basePxY + GRID_EXT * e2y * ppu)
            .attr('x2', basePxX + GRID_EXT * e2x * ppu)
            .attr('y2', basePxY - GRID_EXT * e2y * ppu)
            .attr('stroke', borderSubtle)
            .attr('stroke-width', 0.6);
        });

        gridNs.forEach((n) => {
          const basePxX = ox + n * e2x * ppu;
          const basePxY = oy - n * e2y * ppu;
          g.append('line')
            .attr('x1', basePxX - GRID_EXT * e1x * ppu)
            .attr('y1', basePxY + GRID_EXT * e1y * ppu)
            .attr('x2', basePxX + GRID_EXT * e1x * ppu)
            .attr('y2', basePxY - GRID_EXT * e1y * ppu)
            .attr('stroke', borderSubtle)
            .attr('stroke-width', 0.6);
        });
      }

      // ── Coordinate axes ────────────────────────────────────────────────
      g.append('line')
        .attr('x1', 0).attr('x2', size)
        .attr('y1', oy).attr('y2', oy)
        .attr('stroke', textSubtle).attr('stroke-width', 1);

      g.append('line')
        .attr('x1', ox).attr('x2', ox)
        .attr('y1', 0).attr('y2', size)
        .attr('stroke', textSubtle).attr('stroke-width', 1);

      if (isDependent) {
        g.append('text')
          .attr('x', size / 2)
          .attr('y', 14)
          .attr('text-anchor', 'middle')
          .attr('font-size', 10)
          .attr('fill', accent)
          .attr('opacity', 0.8)
          .text('Streets are parallel — whole neighbourhoods become unreachable');
      }

      // ── e₁ arrow ───────────────────────────────────────────────────────
      const tip1x = ox + e1x * ppu;
      const tip1y = oy - e1y * ppu;
      const mag1 = Math.sqrt(e1x * e1x + e1y * e1y);
      if (mag1 > 0.05) {
        const shrink = 12;
        const d1x = (e1x / mag1) * ppu;
        const d1y = (-e1y / mag1) * ppu;
        const norm1 = Math.sqrt(d1x * d1x + d1y * d1y);
        g.append('line')
          .attr('x1', ox).attr('y1', oy)
          .attr('x2', tip1x - (d1x / norm1) * shrink)
          .attr('y2', tip1y - (d1y / norm1) * shrink)
          .attr('stroke', accent).attr('stroke-width', 2.5)
          .attr('marker-end', 'url(#mt-vec-arrow)');
      }

      g.append('circle')
        .attr('cx', tip1x).attr('cy', tip1y)
        .attr('r', 12)
        .attr('fill', 'transparent')
        .attr('stroke', accent).attr('stroke-width', 1.5)
        .attr('cursor', 'grab');

      g.append('text')
        .attr('x', tip1x + 6).attr('y', tip1y - 6)
        .attr('font-size', 11).attr('fill', accent).attr('font-weight', '600')
        .text('Street A');

      // ── e₂ arrow ───────────────────────────────────────────────────────
      const tip2x = ox + e2x * ppu;
      const tip2y = oy - e2y * ppu;
      const mag2 = Math.sqrt(e2x * e2x + e2y * e2y);
      if (mag2 > 0.05) {
        const shrink = 12;
        const d2x = (e2x / mag2) * ppu;
        const d2y = (-e2y / mag2) * ppu;
        const norm2 = Math.sqrt(d2x * d2x + d2y * d2y);
        g.append('line')
          .attr('x1', ox).attr('y1', oy)
          .attr('x2', tip2x - (d2x / norm2) * shrink)
          .attr('y2', tip2y - (d2y / norm2) * shrink)
          .attr('stroke', domain5).attr('stroke-width', 2.5)
          .attr('marker-end', 'url(#mt-e2-arrow)');
      }

      g.append('circle')
        .attr('cx', tip2x).attr('cy', tip2y)
        .attr('r', 12)
        .attr('fill', 'transparent')
        .attr('stroke', domain5).attr('stroke-width', 1.5)
        .attr('cursor', 'grab');

      g.append('text')
        .attr('x', tip2x + 6).attr('y', tip2y - 6)
        .attr('font-size', 11).attr('fill', domain5).attr('font-weight', '600')
        .text('Street B');

      // ── Independence score indicator ──────────────────────────────────────
      if (showIndependenceScore) {
        const absDet = Math.abs(det);
        const scoreColor = absDet > 0.2 ? accent : absDet > 0.05 ? '#f5a623' : '#e05c5c';
        const scoreLabel = absDet <= 0.05
          ? `|det| = ${absDet.toFixed(2)} — near collapse`
          : absDet <= 0.2
          ? `|det| = ${absDet.toFixed(2)} — approaching parallel`
          : `|det| = ${absDet.toFixed(2)} — independent`;
        g.append('text')
          .attr('x', size / 2).attr('y', size - 8)
          .attr('text-anchor', 'middle').attr('font-size', 10)
          .attr('fill', scoreColor).attr('opacity', 0.9)
          .text(scoreLabel);
      }

      // ── Target point with Cramer's rule decomposition ─────────────────────
      if (showTargetPoint && targetPoint) {
        const tpx = ox + targetPoint.x * ppu;
        const tpy = oy - targetPoint.y * ppu;
        const absDet = Math.abs(det);
        if (absDet < 0.05) {
          g.append('circle').attr('cx', tpx).attr('cy', tpy).attr('r', 6)
            .attr('fill', '#e05c5c').attr('opacity', 0.8);
          g.append('text').attr('x', tpx + 8).attr('y', tpy - 6)
            .attr('font-size', 10).attr('fill', '#e05c5c')
            .text('Unreachable');
        } else {
          const c1coord = (targetPoint.x * e2y - targetPoint.y * e2x) / det;
          const c2coord = (e1x * targetPoint.y - e1y * targetPoint.x) / det;
          const midX = ox + c1coord * e1x * ppu;
          const midY = oy - c1coord * e1y * ppu;
          g.append('line').attr('x1', ox).attr('y1', oy).attr('x2', midX).attr('y2', midY)
            .attr('stroke', accent).attr('stroke-width', 1.5).attr('stroke-dasharray', '5,3')
            .attr('opacity', 0.7);
          g.append('line').attr('x1', midX).attr('y1', midY).attr('x2', tpx).attr('y2', tpy)
            .attr('stroke', domain5).attr('stroke-width', 1.5).attr('stroke-dasharray', '5,3')
            .attr('opacity', 0.7);
          g.append('circle').attr('cx', tpx).attr('cy', tpy).attr('r', 6)
            .attr('fill', '#e05c5c').attr('opacity', 0.85);
          g.append('text').attr('x', tpx + 8).attr('y', tpy - 4)
            .attr('font-size', 10).attr('fill', '#e05c5c')
            .text(`(${c1coord.toFixed(1)}, ${c2coord.toFixed(1)})`);
        }
      }

    } else if (isEigenvectorMode) {
      // ── Eigenvector mode ─────────────────────────────────────────────
      const ox = xScale(0);
      const oy = yScale(0);

      // Coordinate grid
      d3.range(-DOMAIN, DOMAIN + 1).forEach((n) => {
        g.append('line')
          .attr('x1', xScale(n)).attr('x2', xScale(n))
          .attr('y1', 0).attr('y2', size)
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
        g.append('line')
          .attr('x1', 0).attr('x2', size)
          .attr('y1', yScale(n)).attr('y2', yScale(n))
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
      });

      // Coordinate axes
      g.append('line')
        .attr('x1', 0).attr('x2', size).attr('y1', oy).attr('y2', oy)
        .attr('stroke', textSubtle).attr('stroke-width', 1.5);
      g.append('line')
        .attr('x1', ox).attr('x2', ox).attr('y1', 0).attr('y2', size)
        .attr('stroke', textSubtle).attr('stroke-width', 1.5);

      // Dashed unit circle
      g.append('circle')
        .attr('cx', ox).attr('cy', oy).attr('r', ppu)
        .attr('fill', 'none')
        .attr('stroke', textSubtle).attr('stroke-width', 1)
        .attr('stroke-dasharray', '4 3').attr('opacity', 0.45);

      // Vector field: 16 arrows showing where unit-circle points map under M
      if (showVectorField) {
        for (let k = 0; k < 16; k++) {
          const theta = (k / 16) * 2 * Math.PI;
          const ix = Math.cos(theta);
          const iy = Math.sin(theta);
          const ox2 = a * ix + b * iy;
          const oy2 = c * ix + d * iy;
          const outMag = Math.sqrt(ox2 * ox2 + oy2 * oy2);
          const sinTheta = outMag > 0.001 ? (ix * oy2 - iy * ox2) / outMag : 0;
          const rotAmt = Math.abs(sinTheta);
          const arrowColor = rotAmt > 0.25 ? domain5 : textSubtle;
          const arrowOpacity = 0.35 + rotAmt * 0.55;
          const startPx = ox + ix * ppu;
          const startPy = oy - iy * ppu;
          const endPx = ox + ox2 * ppu;
          const endPy = oy - oy2 * ppu;
          const segLen = Math.hypot(endPx - startPx, endPy - startPy);
          g.append('circle').attr('cx', startPx).attr('cy', startPy).attr('r', 2.5)
            .attr('fill', arrowColor).attr('opacity', arrowOpacity);
          if (segLen > 5) {
            const shrink = Math.min(8, segLen * 0.3);
            const dxN = (endPx - startPx) / segLen;
            const dyN = (endPy - startPy) / segLen;
            g.append('line')
              .attr('x1', startPx).attr('y1', startPy)
              .attr('x2', endPx - dxN * shrink).attr('y2', endPy - dyN * shrink)
              .attr('stroke', arrowColor).attr('stroke-width', 1.5)
              .attr('opacity', arrowOpacity);
          }
        }
      }

      // Eigenvalues
      const evTr = a + d;
      const evDt = a * d - b * c;
      const evDsc = evTr * evTr - 4 * evDt;

      if (showEigenvectors) {
        if (evDsc >= 0) {
          const sqrtD = Math.sqrt(evDsc);
          const lambdas = [(evTr + sqrtD) / 2, (evTr - sqrtD) / 2];
          const evColors = [accent, domain5];
          const markerIds = ['url(#mt-vec-arrow)', 'url(#mt-e2-arrow)'];

          lambdas.forEach((lam, idx) => {
            const r1x = a - lam;
            const r1b = b;
            const r2c = c;
            const r2y = d - lam;
            const mag1r = Math.sqrt(r1x * r1x + r1b * r1b);
            const mag2r = Math.sqrt(r2c * r2c + r2y * r2y);
            let evx: number, evy: number;
            if (mag1r >= mag2r) {
              evx = r1b; evy = -r1x;
            } else {
              evx = r2y; evy = -r2c;
            }
            const evNorm = Math.sqrt(evx * evx + evy * evy);
            if (evNorm < 0.001) return;
            evx /= evNorm; evy /= evNorm;

            const reach = DOMAIN * 0.82 * ppu;
            const col = evColors[idx];
            const mid = markerIds[idx];

            g.append('line')
              .attr('x1', ox - evx * reach).attr('y1', oy + evy * reach)
              .attr('x2', ox + evx * (reach - 12)).attr('y2', oy - evy * (reach - 12))
              .attr('stroke', col).attr('stroke-width', 2.5)
              .attr('marker-end', mid);

            const labelOffX = evx >= 0 ? 6 : -6;
            const lamAbs = Math.abs(lam);
            const lamLabel = lam > 1.05 ? `Stretches ×${lamAbs.toFixed(1)}` :
              lam > 0.95 ? `Unchanged` :
              lam >= 0 ? `Compresses ×${lamAbs.toFixed(2)}` :
              `Flips ×${lamAbs.toFixed(1)}`;
            g.append('text')
              .attr('x', ox + evx * reach + labelOffX)
              .attr('y', oy - evy * reach - 4)
              .attr('text-anchor', evx >= 0 ? 'start' : 'end')
              .attr('font-size', 10).attr('fill', col).attr('font-weight', '700')
              .text(lamLabel);
          });
        } else {
          g.append('text')
            .attr('x', size / 2).attr('y', 20)
            .attr('text-anchor', 'middle')
            .attr('font-size', 10).attr('fill', textMuted).attr('opacity', 0.75)
            .text('No stable directions — every direction rotates under this transformation');
        }
      }

      // ── Eigenvalue readout box (top-right corner) ────────────────────────
      {
        const EV_AMBER = '#f5a623';
        const EV_RED   = '#e05c5c';
        const getEvColor = (lam: number): string => {
          const abs = Math.abs(lam);
          if (abs < 0.1) return EV_RED;
          if (abs < 1.0) return EV_AMBER;
          return accent;
        };

        const bW = 140; const bH = evDsc >= 0 ? 52 : 34;
        const bX = size - bW - 6; const bY = 6;

        g.append('rect')
          .attr('x', bX).attr('y', bY)
          .attr('width', bW).attr('height', bH)
          .attr('rx', 4)
          .attr('fill', bgSubtle || '#f8f8f8').attr('opacity', 0.9)
          .attr('stroke', borderSubtle).attr('stroke-width', 1);

        if (evDsc >= 0) {
          const sqrtDr = Math.sqrt(evDsc);
          const lam1 = (evTr + sqrtDr) / 2;
          const lam2 = (evTr - sqrtDr) / 2;
          const lam1Text = Math.abs(lam1) < 0.01 ? 'λ₁ ≈ 0 (singular)' : `λ₁ = ${lam1.toFixed(2)}`;
          const lam2Text = Math.abs(lam2) < 0.01 ? 'λ₂ ≈ 0 (singular)' : `λ₂ = ${lam2.toFixed(2)}`;
          g.append('text').attr('x', bX + 9).attr('y', bY + 18)
            .attr('font-size', 10).attr('fill', getEvColor(lam1))
            .attr('font-family', 'monospace').text(lam1Text);
          g.append('text').attr('x', bX + 9).attr('y', bY + 35)
            .attr('font-size', 10).attr('fill', getEvColor(lam2))
            .attr('font-family', 'monospace').text(lam2Text);
        } else {
          g.append('text').attr('x', bX + 9).attr('y', bY + 21)
            .attr('font-size', 9.5).attr('fill', textMuted)
            .attr('font-family', 'monospace').text('Complex eigenvalues');
        }
      }

    } else if (isMatrixEntryMode) {
      // ── Matrix-entry mode ─────────────────────────────────────────────
      const ox = xScale(0);
      const oy = yScale(0);
      const mDet = a * d - b * c;
      const isCollapsed = Math.abs(mDet) < 0.05;

      // Coordinate grid
      const meGridTicks = d3.range(-DOMAIN, DOMAIN + 1);
      meGridTicks.forEach((n) => {
        g.append('line')
          .attr('x1', xScale(n)).attr('x2', xScale(n))
          .attr('y1', 0).attr('y2', size)
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
        g.append('line')
          .attr('x1', 0).attr('x2', size)
          .attr('y1', yScale(n)).attr('y2', yScale(n))
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
      });

      // Coordinate axes
      g.append('line')
        .attr('x1', 0).attr('x2', size).attr('y1', oy).attr('y2', oy)
        .attr('stroke', textSubtle).attr('stroke-width', 1.5);
      g.append('line')
        .attr('x1', ox).attr('x2', ox).attr('y1', 0).attr('y2', size)
        .attr('stroke', textSubtle).attr('stroke-width', 1.5);

      // Ghost unit square: corners (0,0), (1,0), (1,1), (0,1) — dashed outline
      const ghostCorners: [number, number][] = [
        [ox,       oy      ],
        [ox + ppu, oy      ],
        [ox + ppu, oy - ppu],
        [ox,       oy - ppu],
      ];
      g.append('path')
        .attr('d', `M${ghostCorners.map(([px, py]) => `${px},${py}`).join('L')}Z`)
        .attr('fill', textSubtle).attr('fill-opacity', 0.07)
        .attr('stroke', textSubtle).attr('stroke-width', 1)
        .attr('stroke-opacity', 0.35)
        .attr('stroke-dasharray', '4 3');

      // Transform helpers: apply matrix M to (mx, my) → pixel
      const transformX = (mx: number, my: number) => ox + (a * mx + b * my) * ppu;
      const transformY = (mx: number, my: number) => oy - (c * mx + d * my) * ppu;

      // Transformed unit square
      const txCorners: [number, number][] = [
        [transformX(0, 0), transformY(0, 0)],
        [transformX(1, 0), transformY(1, 0)],
        [transformX(1, 1), transformY(1, 1)],
        [transformX(0, 1), transformY(0, 1)],
      ];
      g.append('path')
        .attr('d', `M${txCorners.map(([px, py]) => `${px},${py}`).join('L')}Z`)
        .attr('fill', accent).attr('fill-opacity', 0.15)
        .attr('stroke', accent).attr('stroke-width', 2);

      // col₁ arrow: origin → (a, c) — where e₁ = (1, 0) lands
      const col1px = transformX(1, 0);
      const col1py = transformY(1, 0);
      const mag1 = Math.hypot(col1px - ox, col1py - oy);
      if (mag1 > 10) {
        const shrink = 12;
        const dx1 = (col1px - ox) / mag1;
        const dy1 = (col1py - oy) / mag1;
        g.append('line')
          .attr('x1', ox).attr('y1', oy)
          .attr('x2', col1px - dx1 * shrink)
          .attr('y2', col1py - dy1 * shrink)
          .attr('stroke', accent).attr('stroke-width', 2.5)
          .attr('marker-end', 'url(#mt-vec-arrow)');
      }
      g.append('text')
        .attr('x', col1px + 6).attr('y', col1py - 4)
        .attr('font-size', 11).attr('fill', accent).attr('font-weight', '600')
        .text('Right edge →');

      // col₂ arrow: origin → (b, d) — where e₂ = (0, 1) lands
      const col2px = transformX(0, 1);
      const col2py = transformY(0, 1);
      const mag2 = Math.hypot(col2px - ox, col2py - oy);
      if (mag2 > 10) {
        const shrink = 12;
        const dx2 = (col2px - ox) / mag2;
        const dy2 = (col2py - oy) / mag2;
        g.append('line')
          .attr('x1', ox).attr('y1', oy)
          .attr('x2', col2px - dx2 * shrink)
          .attr('y2', col2py - dy2 * shrink)
          .attr('stroke', domain5).attr('stroke-width', 2.5)
          .attr('marker-end', 'url(#mt-e2-arrow)');
      }
      g.append('text')
        .attr('x', col2px + 6).attr('y', col2py - 4)
        .attr('font-size', 11).attr('fill', domain5).attr('font-weight', '600')
        .text('Top edge ↑');

      // Collapse warning
      if (isCollapsed) {
        g.append('text')
          .attr('x', size / 2).attr('y', 14)
          .attr('text-anchor', 'middle')
          .attr('font-size', 10).attr('fill', accent).attr('opacity', 0.85)
          .text('Area → 0 — image flattens to a line');
      }

      // ── Determinant on-canvas readout (top-right) ─────────────────────
      const detColor = Math.abs(mDet) > 0.5 ? accent : Math.abs(mDet) > 0.05 ? '#f5a623' : '#e05c5c';
      const detLabel = Math.abs(mDet) < 0.01 ? 'Singular' : mDet.toFixed(2);
      const rdW = 148;
      const rdH = Math.abs(mDet) <= 0.1 ? 38 : 24;
      const rdX = size - rdW - 6;
      const rdY = isCollapsed ? 26 : 6;
      g.append('rect')
        .attr('x', rdX).attr('y', rdY)
        .attr('width', rdW).attr('height', rdH)
        .attr('rx', 4)
        .attr('fill', 'var(--color-bg-elevated)').attr('fill-opacity', 0.88)
        .attr('stroke', detColor).attr('stroke-width', 1);
      g.append('text')
        .attr('x', rdX + rdW / 2).attr('y', rdY + 14)
        .attr('text-anchor', 'middle').attr('font-size', 10)
        .attr('fill', detColor)
        .text(`Area factor (det): ${detLabel}`);
      if (Math.abs(mDet) <= 0.1) {
        g.append('text')
          .attr('x', rdX + rdW / 2).attr('y', rdY + 28)
          .attr('text-anchor', 'middle').attr('font-size', 9)
          .attr('fill', textMuted)
          .text('Collapsing — dimension lost');
      }

      // ── Test vector ────────────────────────────────────────────────────
      if (showTestVector) {
        const TV_BLUE = '#4a9eff';
        const tvx = testVx;
        const tvy = testVy;
        const outX = a * tvx + b * tvy;
        const outY = c * tvx + d * tvy;

        const tvInX = xScale(tvx);
        const tvInY = yScale(tvy);
        const tvOutX = xScale(outX);
        const tvOutY = yScale(outY);

        defs.append('marker').attr('id', 'mt-tv-in')
          .attr('viewBox', '0 -5 10 10').attr('refX', 9).attr('refY', 0)
          .attr('markerWidth', 6).attr('markerHeight', 6).attr('orient', 'auto')
          .append('path').attr('d', 'M0,-5L10,0L0,5').attr('fill', textMuted);

        defs.append('marker').attr('id', 'mt-tv-out')
          .attr('viewBox', '0 -5 10 10').attr('refX', 9).attr('refY', 0)
          .attr('markerWidth', 6).attr('markerHeight', 6).attr('orient', 'auto')
          .append('path').attr('d', 'M0,-5L10,0L0,5').attr('fill', TV_BLUE);

        const inMag = Math.hypot(tvInX - ox, tvInY - oy);
        if (inMag > 8) {
          const shrinkIn = 12;
          const dxIn = (tvInX - ox) / inMag;
          const dyIn = (tvInY - oy) / inMag;
          g.append('line')
            .attr('x1', ox).attr('y1', oy)
            .attr('x2', tvInX - dxIn * shrinkIn)
            .attr('y2', tvInY - dyIn * shrinkIn)
            .attr('stroke', textMuted).attr('stroke-width', 2.5)
            .attr('stroke-dasharray', '5 3')
            .attr('marker-end', 'url(#mt-tv-in)');
          g.append('text')
            .attr('x', tvInX + 6).attr('y', tvInY - 6)
            .attr('font-size', 10).attr('fill', textMuted)
            .attr('paint-order', 'stroke')
            .attr('stroke', 'var(--color-bg)').attr('stroke-width', 3)
            .text(`(${tvx.toFixed(1)}, ${tvy.toFixed(1)})`);
        }

        const outMagPx = Math.hypot(tvOutX - ox, tvOutY - oy);
        if (outMagPx > 8) {
          const shrinkOut = 12;
          const dxOut = (tvOutX - ox) / outMagPx;
          const dyOut = (tvOutY - oy) / outMagPx;
          g.append('line')
            .attr('x1', ox).attr('y1', oy)
            .attr('x2', tvOutX - dxOut * shrinkOut)
            .attr('y2', tvOutY - dyOut * shrinkOut)
            .attr('stroke', TV_BLUE).attr('stroke-width', 3)
            .attr('marker-end', 'url(#mt-tv-out)');
          g.append('text')
            .attr('x', tvOutX + 6).attr('y', tvOutY - 6)
            .attr('font-size', 10).attr('fill', TV_BLUE)
            .attr('paint-order', 'stroke')
            .attr('stroke', 'var(--color-bg)').attr('stroke-width', 3)
            .text(`M·v = (${outX.toFixed(2)}, ${outY.toFixed(2)})`);
        }
      }

    } else if (isCompositionMode) {
      // ── Composition mode ─────────────────────────────────────────────
      const ox = xScale(0);
      const oy = yScale(0);

      // AB: B first (a2,b2,c2,d2) then A (a1,b1,c1,d1)
      const abA = a1 * a2 + b1 * c2;
      const abB = a1 * b2 + b1 * d2;
      const abC = c1 * a2 + d1 * c2;
      const abD = c1 * b2 + d1 * d2;
      // BA: A first (a1,b1,c1,d1) then B (a2,b2,c2,d2)
      const baA = a2 * a1 + b2 * c1;
      const baB = a2 * b1 + b2 * d1;
      const baC = c2 * a1 + d2 * c1;
      const baD = c2 * b1 + d2 * d1;

      const isABCollapsed = Math.abs(abA * abD - abB * abC) < 0.05;
      const isBACollapsed = Math.abs(baA * baD - baB * baC) < 0.05;

      // Coordinate grid
      const compGridTicks = d3.range(-DOMAIN, DOMAIN + 1);
      compGridTicks.forEach((n) => {
        g.append('line')
          .attr('x1', xScale(n)).attr('x2', xScale(n))
          .attr('y1', 0).attr('y2', size)
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
        g.append('line')
          .attr('x1', 0).attr('x2', size)
          .attr('y1', yScale(n)).attr('y2', yScale(n))
          .attr('stroke', borderSubtle).attr('stroke-width', 0.5);
      });

      // Coordinate axes
      g.append('line')
        .attr('x1', 0).attr('x2', size).attr('y1', oy).attr('y2', oy)
        .attr('stroke', textSubtle).attr('stroke-width', 1.5);
      g.append('line')
        .attr('x1', ox).attr('x2', ox).attr('y1', 0).attr('y2', size)
        .attr('stroke', textSubtle).attr('stroke-width', 1.5);

      // Transform (mx, my) by arbitrary 2×2 matrix [ma,mb; mc,md] to pixel coords
      const txBy = (mx: number, my: number, ma: number, mb: number, mc: number, md: number): [number, number] => [
        ox + (ma * mx + mb * my) * ppu,
        oy - (mc * mx + md * my) * ppu,
      ];

      // Ghost A-alone square (domain5, faint dashed)
      const aCorn: [number, number][] = [
        txBy(0, 0, a1, b1, c1, d1), txBy(1, 0, a1, b1, c1, d1),
        txBy(1, 1, a1, b1, c1, d1), txBy(0, 1, a1, b1, c1, d1),
      ];
      g.append('path')
        .attr('d', `M${aCorn.map(([px, py]) => `${px},${py}`).join('L')}Z`)
        .attr('fill', 'none')
        .attr('stroke', domain5).attr('stroke-width', 1)
        .attr('stroke-dasharray', '3 3').attr('opacity', 0.3);

      // Ghost B-alone square (textSubtle, faint dashed)
      const bCorn: [number, number][] = [
        txBy(0, 0, a2, b2, c2, d2), txBy(1, 0, a2, b2, c2, d2),
        txBy(1, 1, a2, b2, c2, d2), txBy(0, 1, a2, b2, c2, d2),
      ];
      g.append('path')
        .attr('d', `M${bCorn.map(([px, py]) => `${px},${py}`).join('L')}Z`)
        .attr('fill', 'none')
        .attr('stroke', textSubtle).attr('stroke-width', 1)
        .attr('stroke-dasharray', '3 3').attr('opacity', 0.3);

      // Intermediate step (B alone) — highlighted when showIntermediate is on
      if (showIntermediate) {
        g.append('path')
          .attr('d', `M${bCorn.map(([px, py]) => `${px},${py}`).join('L')}Z`)
          .attr('fill', domain5).attr('fill-opacity', 0.14)
          .attr('stroke', domain5).attr('stroke-width', 1.8)
          .attr('stroke-dasharray', '5 3').attr('opacity', 0.75);
        const bCx = (bCorn[0][0] + bCorn[1][0] + bCorn[2][0] + bCorn[3][0]) / 4;
        const bCy = (bCorn[0][1] + bCorn[1][1] + bCorn[2][1] + bCorn[3][1]) / 4;
        g.append('text')
          .attr('x', bCx).attr('y', bCy)
          .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
          .attr('font-size', 10).attr('fill', domain5).attr('opacity', 0.85)
          .attr('paint-order', 'stroke').attr('stroke', 'var(--color-bg)').attr('stroke-width', 2)
          .text('after B');
      }

      // AB result (always shown, accent color)
      const abCorn: [number, number][] = [
        txBy(0, 0, abA, abB, abC, abD), txBy(1, 0, abA, abB, abC, abD),
        txBy(1, 1, abA, abB, abC, abD), txBy(0, 1, abA, abB, abC, abD),
      ];
      g.append('path')
        .attr('d', `M${abCorn.map(([px, py]) => `${px},${py}`).join('L')}Z`)
        .attr('fill', accent).attr('fill-opacity', 0.15)
        .attr('stroke', accent).attr('stroke-width', 2);

      // BA result — only in dual-display mode
      if (swapOrder) {
        const baCorn: [number, number][] = [
          txBy(0, 0, baA, baB, baC, baD), txBy(1, 0, baA, baB, baC, baD),
          txBy(1, 1, baA, baB, baC, baD), txBy(0, 1, baA, baB, baC, baD),
        ];
        g.append('path')
          .attr('d', `M${baCorn.map(([px, py]) => `${px},${py}`).join('L')}Z`)
          .attr('fill', domain5).attr('fill-opacity', 0.12)
          .attr('stroke', domain5).attr('stroke-width', 2)
          .attr('stroke-dasharray', '6 3');

        // Label BA at centroid
        const baCx = (baCorn[0][0] + baCorn[1][0] + baCorn[2][0] + baCorn[3][0]) / 4;
        const baCy = (baCorn[0][1] + baCorn[1][1] + baCorn[2][1] + baCorn[3][1]) / 4;
        g.append('text')
          .attr('x', baCx).attr('y', baCy)
          .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
          .attr('font-size', 11).attr('fill', domain5).attr('font-weight', '600')
          .attr('paint-order', 'stroke').attr('stroke', 'var(--color-bg)').attr('stroke-width', 3)
          .text('BA');

        if (isBACollapsed) {
          g.append('text')
            .attr('x', size / 2).attr('y', 42)
            .attr('text-anchor', 'middle')
            .attr('font-size', 10).attr('fill', domain5).attr('opacity', 0.8)
            .text('BA: area → 0');
        }
      }

      // Label AB at centroid (only in dual-display so it's not redundant)
      if (swapOrder) {
        const abCx = (abCorn[0][0] + abCorn[1][0] + abCorn[2][0] + abCorn[3][0]) / 4;
        const abCy = (abCorn[0][1] + abCorn[1][1] + abCorn[2][1] + abCorn[3][1]) / 4;
        g.append('text')
          .attr('x', abCx).attr('y', abCy)
          .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
          .attr('font-size', 11).attr('fill', accent).attr('font-weight', '600')
          .attr('paint-order', 'stroke').attr('stroke', 'var(--color-bg)').attr('stroke-width', 3)
          .text('AB');
      }

      // col₁ of AB (accent arrow)
      const [comp1px, comp1py] = txBy(1, 0, abA, abB, abC, abD);
      const mag1c = Math.hypot(comp1px - ox, comp1py - oy);
      if (mag1c > 10) {
        const shrink = 12;
        const dx1c = (comp1px - ox) / mag1c;
        const dy1c = (comp1py - oy) / mag1c;
        g.append('line')
          .attr('x1', ox).attr('y1', oy)
          .attr('x2', comp1px - dx1c * shrink)
          .attr('y2', comp1py - dy1c * shrink)
          .attr('stroke', accent).attr('stroke-width', 2.5)
          .attr('marker-end', 'url(#mt-vec-arrow)');
      }
      g.append('text')
        .attr('x', comp1px + 6).attr('y', comp1py - 4)
        .attr('font-size', 11).attr('fill', accent).attr('font-weight', '600')
        .text('c₁');

      // col₂ of AB (domain5 arrow)
      const [comp2px, comp2py] = txBy(0, 1, abA, abB, abC, abD);
      const mag2c = Math.hypot(comp2px - ox, comp2py - oy);
      if (mag2c > 10) {
        const shrink = 12;
        const dx2c = (comp2px - ox) / mag2c;
        const dy2c = (comp2py - oy) / mag2c;
        g.append('line')
          .attr('x1', ox).attr('y1', oy)
          .attr('x2', comp2px - dx2c * shrink)
          .attr('y2', comp2py - dy2c * shrink)
          .attr('stroke', domain5).attr('stroke-width', 2.5)
          .attr('marker-end', 'url(#mt-e2-arrow)');
      }
      g.append('text')
        .attr('x', comp2px + 6).attr('y', comp2py - 4)
        .attr('font-size', 11).attr('fill', domain5).attr('font-weight', '600')
        .text('c₂');

      // Order label
      const orderLabel = swapOrder
        ? 'Showing AB (solid) and BA (dashed) — compare both orders'
        : 'AB: B acts first, then A';
      g.append('text')
        .attr('x', size / 2).attr('y', 14)
        .attr('text-anchor', 'middle')
        .attr('font-size', 10).attr('fill', textMuted).attr('opacity', 0.8)
        .text(orderLabel);

      // Collapse warning (AB)
      if (isABCollapsed) {
        g.append('text')
          .attr('x', size / 2).attr('y', 28)
          .attr('text-anchor', 'middle')
          .attr('font-size', 10).attr('fill', accent).attr('opacity', 0.85)
          .text('AB: area → 0 — combined transformation flattens to a line');
      }

    } else {
      // ── CITY GPS NAVIGATION MAP ────────────────────────────────────────
      const isDark = document.documentElement.classList.contains('dark');
      const MAP_BG = isDark ? '#1a1614' : '#f5f0e8';
      const MAP_MAJOR = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(180,165,145,0.5)';
      const MAP_MINOR = isDark ? 'rgba(255,255,255,0.04)' : 'rgba(180,165,145,0.25)';
      const MAP_AXIS_STROKE = isDark ? 'rgba(255,255,255,0.15)' : 'rgba(140,120,100,0.6)';
      const MAP_LABEL_COLOR = isDark ? '#c4b8aa' : '#8a7060';
      const MAP_TEXT_COLOR = isDark ? '#c4b8aa' : '#5c4a3a';
      const MAP_ROSE_FAINT = isDark ? 'rgba(196,184,170,0.3)' : 'rgba(92,74,58,0.4)';
      const MAP_BEARING_DASH = isDark ? 'rgba(196,184,170,0.2)' : 'rgba(92,74,58,0.35)';
      const MAP_SHADOW = isDark ? 'rgba(255,255,255,0.12)' : 'rgba(0,0,0,0.2)';
      const PIN_COLOR = '#e05c3a';
      const EAST_COLOR = '#c47a3a';
      const NORTH_COLOR = '#3a8a6a';

      const { vx, vy } = vec;
      const ox = xScale(0);
      const oy = yScale(0);
      const tx = xScale(vx);
      const ty = yScale(vy);
      const routeMag = Math.hypot(tx - ox, ty - oy);

      // Full-canvas map background, inserted before defs so it sits behind everything
      svg.insert('rect', 'defs')
        .attr('x', 0).attr('y', 0)
        .attr('width', '100%').attr('height', '100%')
        .attr('fill', MAP_BG);

      // Route arrowhead marker
      defs.append('marker').attr('id', 'mt-route-arrow')
        .attr('viewBox', '0 -5 10 10').attr('refX', 10).attr('refY', 0)
        .attr('markerWidth', 8).attr('markerHeight', 6).attr('orient', 'auto')
        .append('path').attr('d', 'M0,-5L10,0L0,5').attr('fill', accent);

      // ── City block street grid ─────────────────────────────────────────
      const gridSpacing = size / 10;

      // Minor streets at half-grid intervals
      for (let i = 0; i < 10; i++) {
        const px = (i + 0.5) * gridSpacing;
        g.append('line')
          .attr('x1', px).attr('y1', 0).attr('x2', px).attr('y2', size)
          .attr('stroke', MAP_MINOR).attr('stroke-width', 0.75);
        g.append('line')
          .attr('x1', 0).attr('y1', px).attr('x2', size).attr('y2', px)
          .attr('stroke', MAP_MINOR).attr('stroke-width', 0.75);
      }
      // Major streets
      for (let i = 0; i <= 10; i++) {
        const px = i * gridSpacing;
        g.append('line')
          .attr('x1', px).attr('y1', 0).attr('x2', px).attr('y2', size)
          .attr('stroke', MAP_MAJOR).attr('stroke-width', 1.5);
        g.append('line')
          .attr('x1', 0).attr('y1', px).attr('x2', size).attr('y2', px)
          .attr('stroke', MAP_MAJOR).attr('stroke-width', 1.5);
      }

      // ── Compass axes ──────────────────────────────────────────────────
      g.append('line')
        .attr('x1', 0).attr('y1', oy).attr('x2', size).attr('y2', oy)
        .attr('stroke', MAP_AXIS_STROKE).attr('stroke-width', 2);
      g.append('line')
        .attr('x1', ox).attr('y1', 0).attr('x2', ox).attr('y2', size)
        .attr('stroke', MAP_AXIS_STROKE).attr('stroke-width', 2);

      g.append('text').attr('x', size - 4).attr('y', oy - 5)
        .attr('text-anchor', 'end').attr('font-size', 11)
        .attr('fill', MAP_LABEL_COLOR).text('East →');
      g.append('text').attr('x', 4).attr('y', oy - 5)
        .attr('text-anchor', 'start').attr('font-size', 11)
        .attr('fill', MAP_LABEL_COLOR).text('← West');
      g.append('text').attr('x', ox + 5).attr('y', 14)
        .attr('text-anchor', 'start').attr('font-size', 11)
        .attr('fill', MAP_LABEL_COLOR).text('↑ North');
      g.append('text').attr('x', ox + 5).attr('y', size - 5)
        .attr('text-anchor', 'start').attr('font-size', 11)
        .attr('fill', MAP_LABEL_COLOR).text('↓ South');

      // ── Compass rose (top-right corner) ───────────────────────────────
      const roseR = 14;
      const roseCX = size - 20 - roseR;
      const roseCY = 20 + roseR;
      const roseG = g.append('g').attr('transform', `translate(${roseCX}, ${roseCY})`);
      roseG.append('path').attr('d', 'M 0,-12 L -4,0 L 0,-5 L 4,0 Z')
        .attr('fill', MAP_TEXT_COLOR);
      roseG.append('path').attr('d', 'M 0,12 L -4,0 L 0,5 L 4,0 Z')
        .attr('fill', MAP_ROSE_FAINT);
      roseG.append('path').attr('d', 'M 12,0 L 0,-4 L 5,0 L 0,4 Z')
        .attr('fill', MAP_ROSE_FAINT);
      roseG.append('path').attr('d', 'M -12,0 L 0,-4 L -5,0 L 0,4 Z')
        .attr('fill', MAP_ROSE_FAINT);
      roseG.append('text').attr('x', 0).attr('y', -15)
        .attr('text-anchor', 'middle').attr('font-size', 8)
        .attr('fill', MAP_TEXT_COLOR).attr('font-weight', '700')
        .text('N');

      // ── "You are here" marker at origin ───────────────────────────────
      g.append('circle').attr('cx', ox).attr('cy', oy)
        .attr('r', 10).attr('fill', accent).attr('opacity', 0.2);
      g.append('circle').attr('cx', ox).attr('cy', oy)
        .attr('r', 5).attr('fill', accent).attr('opacity', 1);
      g.append('text').attr('x', ox).attr('y', oy + 26)
        .attr('text-anchor', 'middle').attr('font-size', 10)
        .attr('fill', MAP_TEXT_COLOR)
        .text('You are here');

      // ── Bearing line (showUnitVector = "Show compass direction only") ──
      if (showUnitVector && routeMag > 5) {
        const dx_n = (tx - ox) / routeMag;
        const dy_n = (ty - oy) / routeMag;

        const tCandidates: number[] = [];
        if (dx_n > 0.001) tCandidates.push((size - ox) / dx_n);
        if (dx_n < -0.001) tCandidates.push(-ox / dx_n);
        if (dy_n > 0.001) tCandidates.push((size - oy) / dy_n);
        if (dy_n < -0.001) tCandidates.push(-oy / dy_n);
        const tEdge = tCandidates
          .filter((v) => v > 1)
          .reduce((a, b) => Math.min(a, b), Infinity);

        if (isFinite(tEdge)) {
          const edgeX = ox + dx_n * tEdge;
          const edgeY = oy + dy_n * tEdge;
          g.append('line')
            .attr('x1', ox).attr('y1', oy)
            .attr('x2', edgeX).attr('y2', edgeY)
            .attr('stroke', MAP_BEARING_DASH)
            .attr('stroke-width', 1)
            .attr('stroke-dasharray', '8,5');

          const bearing = ((Math.atan2(vx, vy) * 180 / Math.PI) + 360) % 360;
          let cardinal = 'N';
          if (bearing >= 22.5 && bearing < 67.5) cardinal = 'NE';
          else if (bearing >= 67.5 && bearing < 112.5) cardinal = 'E';
          else if (bearing >= 112.5 && bearing < 157.5) cardinal = 'SE';
          else if (bearing >= 157.5 && bearing < 202.5) cardinal = 'S';
          else if (bearing >= 202.5 && bearing < 247.5) cardinal = 'SW';
          else if (bearing >= 247.5 && bearing < 292.5) cardinal = 'W';
          else if (bearing >= 292.5 && bearing < 337.5) cardinal = 'NW';
          const bearingLabel = `${Math.round(bearing)}° ${cardinal}`;

          const lblX = Math.max(35, Math.min(size - 35, edgeX - dx_n * 14));
          const lblY = Math.max(14, Math.min(size - 5, edgeY - dy_n * 14));
          g.append('text')
            .attr('x', lblX).attr('y', lblY)
            .attr('text-anchor', 'middle').attr('font-size', 10)
            .attr('fill', MAP_TEXT_COLOR)
            .text(bearingLabel);
        }
      }

      // ── Component lines (showComponents = "Show east/north readings") ─
      if (showComponents) {
        const axStr = config.context?.axes?.x ?? '';
        const unitMatch = axStr.match(/\(([^)]+)\)/);
        const unit = unitMatch ? unitMatch[1] : '';
        const absVx = Math.abs(vx);
        const absVy = Math.abs(vy);

        if (absVx > 0.05) {
          g.append('line')
            .attr('x1', ox).attr('y1', oy)
            .attr('x2', tx).attr('y2', oy)
            .attr('stroke', EAST_COLOR).attr('stroke-width', 1.5)
            .attr('stroke-dasharray', '5,4');
          const ewDir = vx >= 0 ? 'east' : 'west';
          g.append('text')
            .attr('x', (ox + tx) / 2)
            .attr('y', oy + (vy >= 0 ? 16 : -6))
            .attr('text-anchor', 'middle').attr('font-size', 10)
            .attr('fill', EAST_COLOR)
            .text(`${absVx.toFixed(1)}${unit ? ' ' + unit : ''} ${ewDir}`);
        }

        if (absVy > 0.05) {
          g.append('line')
            .attr('x1', tx).attr('y1', oy)
            .attr('x2', tx).attr('y2', ty)
            .attr('stroke', NORTH_COLOR).attr('stroke-width', 1.5)
            .attr('stroke-dasharray', '5,4');
          const nsDir = vy >= 0 ? 'north' : 'south';
          g.append('text')
            .attr('x', tx + (vx >= 0 ? 8 : -8))
            .attr('y', (oy + ty) / 2 + 3)
            .attr('text-anchor', vx >= 0 ? 'start' : 'end')
            .attr('font-size', 10).attr('fill', NORTH_COLOR)
            .text(`${absVy.toFixed(1)}${unit ? ' ' + unit : ''} ${nsDir}`);
        }

        if (absVx > 0.05 && absVy > 0.05) {
          const sq = 6;
          const sqX = vx >= 0 ? tx - sq : tx;
          const sqY = vy >= 0 ? oy - sq : oy;
          g.append('rect')
            .attr('x', sqX).attr('y', sqY)
            .attr('width', sq).attr('height', sq)
            .attr('fill', 'none')
            .attr('stroke', MAP_SHADOW).attr('stroke-width', 1);
        }
      }

      // ── Navigation route arrow ─────────────────────────────────────────
      if (routeMag > 8) {
        g.append('line')
          .attr('x1', ox).attr('y1', oy)
          .attr('x2', tx).attr('y2', ty)
          .attr('stroke', accent).attr('stroke-width', 5)
          .attr('stroke-linecap', 'round')
          .attr('stroke-linejoin', 'round')
          .attr('marker-end', 'url(#mt-route-arrow)');
      }

      // ── Distance pill (showMagnitude = "Show total distance") ─────────
      if (showMagnitude && routeMag > 8) {
        const midX = (ox + tx) / 2;
        const midY = (oy + ty) / 2;
        const angle = Math.atan2(ty - oy, tx - ox);
        const perpX = -Math.sin(angle) * 14;
        const perpY = Math.cos(angle) * 14;
        const pillCX = midX + perpX;
        const pillCY = midY + perpY;

        const mag = Math.sqrt(vx * vx + vy * vy);
        const axStr = config.context?.axes?.x ?? '';
        const unitMatch = axStr.match(/\(([^)]+)\)/);
        const unit = unitMatch ? unitMatch[1] : '';
        const distText = unit ? `${mag.toFixed(1)} ${unit}` : mag.toFixed(1);
        const pillW = distText.length * 7.5 + 16;
        const pillH = 22;

        g.append('rect')
          .attr('x', pillCX - pillW / 2).attr('y', pillCY - pillH / 2)
          .attr('width', pillW).attr('height', pillH)
          .attr('rx', 10).attr('ry', 10)
          .attr('fill', accent);
        g.append('text')
          .attr('x', pillCX).attr('y', pillCY + 4)
          .attr('text-anchor', 'middle').attr('font-size', 11)
          .attr('fill', 'white').attr('font-weight', '600')
          .text(distText);
      }

      // ── Second vector comparison (showComparison) ─────────────────────
      const AMBER = '#f5a623';
      const V2X = 2;
      const V2Y = 3;
      if (showComparison) {
        const t2x = xScale(V2X);
        const t2y = yScale(V2Y);
        const v2Mag = Math.hypot(t2x - ox, t2y - oy);

        // Second vector arrow marker
        defs.append('marker').attr('id', 'mt-v2-arrow')
          .attr('viewBox', '0 -5 10 10').attr('refX', 10).attr('refY', 0)
          .attr('markerWidth', 8).attr('markerHeight', 6).attr('orient', 'auto')
          .append('path').attr('d', 'M0,-5L10,0L0,5').attr('fill', AMBER);

        if (v2Mag > 8) {
          g.append('line')
            .attr('x1', ox).attr('y1', oy)
            .attr('x2', t2x).attr('y2', t2y)
            .attr('stroke', AMBER).attr('stroke-width', 3)
            .attr('stroke-linecap', 'round')
            .attr('marker-end', 'url(#mt-v2-arrow)');
        }

        // Second vector label
        g.append('text')
          .attr('x', t2x + 10).attr('y', t2y - 6)
          .attr('text-anchor', 'start').attr('font-size', 11)
          .attr('fill', AMBER).attr('font-weight', '600')
          .text(`v₂ = (${V2X}, ${V2Y})`);

        // Angle between v1 and v2
        const v1Mag = Math.sqrt(vx * vx + vy * vy);
        const v2MathMag = Math.sqrt(V2X * V2X + V2Y * V2Y);
        if (v1Mag > 0.01 && v2MathMag > 0.01) {
          const dot = vx * V2X + vy * V2Y;
          const cosTheta = Math.max(-1, Math.min(1, dot / (v1Mag * v2MathMag)));
          const angleDeg = Math.round(Math.acos(cosTheta) * 180 / Math.PI);

          // Angle arc near origin (radius = 24px)
          const arcR = 24;
          const angle1 = Math.atan2(-(vy), vx);
          const angle2 = Math.atan2(-(V2Y), V2X);
          const sweepFlag = angle1 < angle2 ? 1 : 0;
          const arcX1 = ox + arcR * Math.cos(angle1);
          const arcY1 = oy + arcR * Math.sin(angle1);
          const arcX2 = ox + arcR * Math.cos(angle2);
          const arcY2 = oy + arcR * Math.sin(angle2);

          g.append('path')
            .attr('d', `M ${arcX1} ${arcY1} A ${arcR} ${arcR} 0 0 ${sweepFlag} ${arcX2} ${arcY2}`)
            .attr('fill', 'none')
            .attr('stroke', MAP_TEXT_COLOR)
            .attr('stroke-width', 1.5)
            .attr('opacity', 0.7);

          // Angle label midpoint
          const midAngle = (angle1 + angle2) / 2;
          const lblR = arcR + 14;
          g.append('text')
            .attr('x', ox + lblR * Math.cos(midAngle))
            .attr('y', oy + lblR * Math.sin(midAngle))
            .attr('text-anchor', 'middle').attr('font-size', 10)
            .attr('fill', MAP_TEXT_COLOR)
            .text(`${angleDeg}°`);
        }
      }

      // ── Destination pin ────────────────────────────────────────────────
      const pinG = g.append('g').attr('transform', `translate(${tx}, ${ty})`);
      pinG.append('path')
        .attr('d', 'M 0,-14 C -6,-14 -6,-8 0,-8 C 6,-8 6,-14 0,-14 Z M 0,-8 L 0,0')
        .attr('fill', PIN_COLOR)
        .attr('stroke', MAP_SHADOW)
        .attr('stroke-width', 0.5);
      pinG.append('text')
        .attr('x', 10).attr('y', -6)
        .attr('text-anchor', 'start').attr('font-size', 11)
        .attr('fill', MAP_TEXT_COLOR).attr('font-weight', '600')
        .text('Destination');

      // Transparent drag handle — preserves existing pointer hit detection
      g.append('circle').attr('cx', tx).attr('cy', ty)
        .attr('r', 12)
        .attr('fill', 'transparent').attr('stroke', 'none')
        .attr('cursor', 'grab');
    }
  }, [containerWidth, isBasisMode, isMatrixEntryMode, isCompositionMode, isEigenvectorMode,
      vec, showComponents, showMagnitude, showUnitVector, showComparison,
      e1x, e1y, e2x, e2y, showGrid, showSpanShading, showTargetPoint, showIndependenceScore, targetPoint,
      a, b, c, d, showTestVector, testVx, testVy,
      a1, b1, c1, d1, a2, b2, c2, d2, swapOrder, showIntermediate,
      showVectorField, showEigenvectors]);

  useEffect(() => { draw(); }, [draw]);

  useEffect(() => {
    const observer = new MutationObserver(() => draw());
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    return () => observer.disconnect();
  }, [draw]);

  // Pointer-event drag — registered once; reads state via refs.
  useEffect(() => {
    const svgEl = svgRef.current;
    if (!svgEl) return;

    function onPointerDown(e: PointerEvent) {
      const cw = containerWidthRef.current;
      if (cw === 0) return;
      const size = cw - MARGIN.left - MARGIN.right;
      const xScale = d3.scaleLinear([-DOMAIN, DOMAIN], [0, size]);
      const yScale = d3.scaleLinear([-DOMAIN, DOMAIN], [size, 0]);
      const pt = getSVGPoint(svgEl!, e);

      if (isBasisMode) {
        const ox = xScale(0) + MARGIN.left;
        const oy = yScale(0) + MARGIN.top;
        const ppu = size / (2 * DOMAIN);
        const { x: bx1, y: by1 } = e1Ref.current;
        const { x: bx2, y: by2 } = e2Ref.current;
        const tip1x = ox + bx1 * ppu;
        const tip1y = oy - by1 * ppu;
        const tip2x = ox + bx2 * ppu;
        const tip2y = oy - by2 * ppu;

        if (Math.hypot(pt.x - tip1x, pt.y - tip1y) <= 16) {
          e.preventDefault();
          basisDragTarget.current = 'e1';
          svgEl!.setPointerCapture(e.pointerId);
        } else if (Math.hypot(pt.x - tip2x, pt.y - tip2y) <= 16) {
          e.preventDefault();
          basisDragTarget.current = 'e2';
          svgEl!.setPointerCapture(e.pointerId);
        }
      } else {
        const { vx, vy } = vecRef.current;
        const tipX = xScale(vx) + MARGIN.left;
        const tipY = yScale(vy) + MARGIN.top;
        if (Math.hypot(pt.x - tipX, pt.y - tipY) > 16) return;
        e.preventDefault();
        dragOffset.current = { x: pt.x - tipX, y: pt.y - tipY };
        svgEl!.setPointerCapture(e.pointerId);
      }
    }

    function onPointerMove(e: PointerEvent) {
      const cw = containerWidthRef.current;
      if (cw === 0) return;
      const size = cw - MARGIN.left - MARGIN.right;
      const xScale = d3.scaleLinear([-DOMAIN, DOMAIN], [0, size]);
      const yScale = d3.scaleLinear([-DOMAIN, DOMAIN], [size, 0]);
      const pt = getSVGPoint(svgEl!, e);

      if (isBasisMode) {
        if (!basisDragTarget.current) return;
        const groupX = pt.x - MARGIN.left;
        const groupY = pt.y - MARGIN.top;
        const rawX = xScale.invert(groupX);
        const rawY = yScale.invert(groupY);
        const cx = Math.max(-BASIS_CLAMP, Math.min(BASIS_CLAMP, rawX));
        const cy = Math.max(-BASIS_CLAMP, Math.min(BASIS_CLAMP, rawY));
        const rounded = (v: number) => Math.round(v * 10) / 10;
        if (basisDragTarget.current === 'e1') {
          setParameterRef.current('e1_x', rounded(cx));
          setParameterRef.current('e1_y', rounded(cy));
        } else {
          setParameterRef.current('e2_x', rounded(cx));
          setParameterRef.current('e2_y', rounded(cy));
        }
      } else {
        if (!dragOffset.current) return;
        const groupX = pt.x - dragOffset.current.x - MARGIN.left;
        const groupY = pt.y - dragOffset.current.y - MARGIN.top;
        const rawX = xScale.invert(groupX);
        const rawY = yScale.invert(groupY);
        const clampedX = Math.max(-(DOMAIN - 0.5), Math.min(DOMAIN - 0.5, rawX));
        const clampedY = Math.max(-(DOMAIN - 0.5), Math.min(DOMAIN - 0.5, rawY));
        setVec({ vx: Math.round(clampedX * 10) / 10, vy: Math.round(clampedY * 10) / 10 });
      }
    }

    function onPointerUp(e: PointerEvent) {
      if (isBasisMode) {
        if (!basisDragTarget.current) return;
        basisDragTarget.current = null;
        svgEl!.releasePointerCapture(e.pointerId);
      } else {
        if (!dragOffset.current) return;
        dragOffset.current = null;
        svgEl!.releasePointerCapture(e.pointerId);
      }
    }

    function onClick(e: MouseEvent) {
      if (!isBasisMode || !showTargetPointRef.current) return;
      if (basisDragTarget.current !== null) return;
      const cw = containerWidthRef.current;
      if (cw === 0) return;
      const sz = cw - MARGIN.left - MARGIN.right;
      const xScaleC = d3.scaleLinear([-DOMAIN, DOMAIN], [0, sz]);
      const yScaleC = d3.scaleLinear([-DOMAIN, DOMAIN], [sz, 0]);
      const pt = getSVGPoint(svgEl!, e as unknown as PointerEvent);
      const rawX = xScaleC.invert(pt.x - MARGIN.left);
      const rawY = yScaleC.invert(pt.y - MARGIN.top);
      if (rawX < -DOMAIN || rawX > DOMAIN || rawY < -DOMAIN || rawY > DOMAIN) return;
      setTargetPointRef.current({
        x: Math.round(rawX * 10) / 10,
        y: Math.round(rawY * 10) / 10,
      });
    }

    svgEl.addEventListener('pointerdown', onPointerDown);
    svgEl.addEventListener('pointermove', onPointerMove);
    svgEl.addEventListener('pointerup', onPointerUp);
    svgEl.addEventListener('pointercancel', onPointerUp);
    svgEl.addEventListener('click', onClick);
    return () => {
      svgEl.removeEventListener('pointerdown', onPointerDown);
      svgEl.removeEventListener('pointermove', onPointerMove);
      svgEl.removeEventListener('pointerup', onPointerUp);
      svgEl.removeEventListener('pointercancel', onPointerUp);
      svgEl.removeEventListener('click', onClick);
    };
  }, []); // registered once — reads state via refs

  const vecMag = Math.sqrt(vec.vx * vec.vx + vec.vy * vec.vy);
  const det = e1x * e2y - e1y * e2x;
  const matDet = a * d - b * c;
  const evTrace = a + d;
  const evDetVal = a * d - b * c;
  const evDisc = evTrace * evTrace - 4 * evDetVal;
  const evLambda1 = evDisc >= 0 ? (evTrace + Math.sqrt(evDisc)) / 2 : null;
  const evLambda2 = evDisc >= 0 ? (evTrace - Math.sqrt(evDisc)) / 2 : null;
  // Always show AB in readout panel (dual-display mode shows BA on canvas separately)
  const compA = a1 * a2 + b1 * c2;
  const compB = a1 * b2 + b1 * d2;
  const compC = c1 * a2 + d1 * c2;
  const compD = c1 * b2 + d1 * d2;
  const composedDet = compA * compD - compB * compC;

  return (
    <div className="flex w-full flex-1 flex-col">
      {/* Square canvas */}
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

      {/* Readout panel — hidden for vector mode (GPS map canvas is self-labelling) */}
      {(isBasisMode || isEigenvectorMode || isMatrixEntryMode || isCompositionMode) && (
        <div className="border-t border-[var(--color-border-subtle)] px-6 py-3">
          {isBasisMode ? (
            <div className="flex flex-wrap items-center gap-6 font-mono text-xs text-[var(--color-text-subtle)]">
              <span>
                <span className="text-[var(--color-accent)]">Street A</span>
                {' = '}({e1x.toFixed(1)}, {e1y.toFixed(1)})
              </span>
              <span>
                <span className="text-[var(--color-domain-5)]">Street B</span>
                {' = '}({e2x.toFixed(1)}, {e2y.toFixed(1)})
              </span>
              <span>
                <span className="text-[var(--color-text-muted)]">Coverage</span>
                {' = '}
                {Math.abs(det).toFixed(2)}
              </span>
            </div>
          ) : isEigenvectorMode ? (
            <div className="flex flex-wrap items-center gap-6 font-mono text-xs text-[var(--color-text-subtle)]">
              <span>
                <span className="text-[var(--color-text-muted)]">M</span>
                {' = '}[[{a.toFixed(1)}, {b.toFixed(1)}], [{c.toFixed(1)}, {d.toFixed(1)}]]
              </span>
              <span>
                <span className="text-[var(--color-accent)]">Scale 1</span>
                {' = '}{evLambda1 !== null ? `×${evLambda1.toFixed(2)}` : 'none (complex)'}
              </span>
              <span>
                <span className="text-[var(--color-domain-5)]">Scale 2</span>
                {' = '}{evLambda2 !== null ? `×${evLambda2.toFixed(2)}` : 'none (complex)'}
              </span>
            </div>
          ) : isMatrixEntryMode ? (
            <div className="flex flex-wrap items-center gap-6 font-mono text-xs text-[var(--color-text-subtle)]">
              <span>
                <span className="text-[var(--color-text-muted)]">M</span>
                {' = '}[[{a.toFixed(1)}, {b.toFixed(1)}], [{c.toFixed(1)}, {d.toFixed(1)}]]
              </span>
              <span>
                <span className="text-[var(--color-text-muted)]">det</span>
                {' = '}
                {matDet.toFixed(2)}
              </span>
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-6 font-mono text-xs text-[var(--color-text-subtle)]">
              <span>
                <span className="text-[var(--color-accent)]">A</span>
                {' = '}[[{a1.toFixed(1)}, {b1.toFixed(1)}], [{c1.toFixed(1)}, {d1.toFixed(1)}]]
              </span>
              <span>
                <span className="text-[var(--color-domain-5)]">B</span>
                {' = '}[[{a2.toFixed(1)}, {b2.toFixed(1)}], [{c2.toFixed(1)}, {d2.toFixed(1)}]]
              </span>
              <span>
                <span className="text-[var(--color-text-muted)]">AB</span>
                {' = '}[[{compA.toFixed(2)}, {compB.toFixed(2)}], [{compC.toFixed(2)}, {compD.toFixed(2)}]]
              </span>
              <span>
                <span className="text-[var(--color-text-muted)]">det(AB)</span>
                {' = '}
                {composedDet.toFixed(2)}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
