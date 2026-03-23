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

  // ── Matrix-entry-mode state (read from store via values prop) ────────────────
  const a = (values['a'] as number) ?? 1;
  const b = (values['b'] as number) ?? 0;
  const c = (values['c'] as number) ?? 0;
  const d = (values['d'] as number) ?? 1;
  const matPreset = (values['preset'] as string) ?? 'identity';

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
      'symmetric':   [ 2,  1, 1,  2],
      'diagonal':    [ 3,  0, 0,  1],
      'rotation-90': [ 0, -1, 1,  0],
      'shear':       [ 1,  1, 0,  1],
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
          .text('Vectors are linearly dependent — span is 1D');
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
        .text('e₁');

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
        .text('e₂');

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
            g.append('text')
              .attr('x', ox + evx * reach + labelOffX)
              .attr('y', oy - evy * reach - 4)
              .attr('text-anchor', evx >= 0 ? 'start' : 'end')
              .attr('font-size', 10).attr('fill', col).attr('font-weight', '700')
              .text(`λ=${lam.toFixed(2)}`);
          });
        } else {
          g.append('text')
            .attr('x', size / 2).attr('y', 20)
            .attr('text-anchor', 'middle')
            .attr('font-size', 10).attr('fill', textMuted).attr('opacity', 0.75)
            .text('No real eigenvectors — rotation moves every direction');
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
        .text('col₁');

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
        .text('col₂');

      // Collapse warning
      if (isCollapsed) {
        g.append('text')
          .attr('x', size / 2).attr('y', 14)
          .attr('text-anchor', 'middle')
          .attr('font-size', 10).attr('fill', accent).attr('opacity', 0.85)
          .text('Determinant ≈ 0 — space collapses');
      }

    } else if (isCompositionMode) {
      // ── Composition mode ─────────────────────────────────────────────
      const ox = xScale(0);
      const oy = yScale(0);

      // Composed matrix: !swapOrder → AB (B first, then A); swapOrder → BA (A first, then B)
      const ca = swapOrder ? a2 * a1 + b2 * c1 : a1 * a2 + b1 * c2;
      const cb = swapOrder ? a2 * b1 + b2 * d1 : a1 * b2 + b1 * d2;
      const cc = swapOrder ? c2 * a1 + d2 * c1 : c1 * a2 + d1 * c2;
      const cd = swapOrder ? c2 * b1 + d2 * d1 : c1 * b2 + d1 * d2;
      const compDetVal = ca * cd - cb * cc;
      const isCompCollapsed = Math.abs(compDetVal) < 0.05;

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

      // Composed square (solid, accent fill)
      const compCorn: [number, number][] = [
        txBy(0, 0, ca, cb, cc, cd), txBy(1, 0, ca, cb, cc, cd),
        txBy(1, 1, ca, cb, cc, cd), txBy(0, 1, ca, cb, cc, cd),
      ];
      g.append('path')
        .attr('d', `M${compCorn.map(([px, py]) => `${px},${py}`).join('L')}Z`)
        .attr('fill', accent).attr('fill-opacity', 0.15)
        .attr('stroke', accent).attr('stroke-width', 2);

      // col₁ of composed matrix (accent arrow)
      const [comp1px, comp1py] = txBy(1, 0, ca, cb, cc, cd);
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
        .text('col₁');

      // col₂ of composed matrix (domain5 arrow)
      const [comp2px, comp2py] = txBy(0, 1, ca, cb, cc, cd);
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
        .text('col₂');

      // Order label
      const orderLabel = swapOrder ? 'BA: A then B' : 'AB: B then A';
      g.append('text')
        .attr('x', size / 2).attr('y', 14)
        .attr('text-anchor', 'middle')
        .attr('font-size', 10).attr('fill', textMuted).attr('opacity', 0.8)
        .text(orderLabel);

      // Collapse warning
      if (isCompCollapsed) {
        g.append('text')
          .attr('x', size / 2).attr('y', 28)
          .attr('text-anchor', 'middle')
          .attr('font-size', 10).attr('fill', accent).attr('opacity', 0.85)
          .text('Determinant ≈ 0 — composed transformation collapses');
      }

    } else {
      // ── Vector mode ────────────────────────────────────────────────────
      const { vx, vy } = vec;

      const gridTicks = d3.range(-DOMAIN, DOMAIN + 1);

      g.selectAll<SVGLineElement, number>('line.mt-grid-v')
        .data(gridTicks).enter().append('line').attr('class', 'mt-grid-v')
        .attr('x1', (d) => xScale(d)).attr('x2', (d) => xScale(d))
        .attr('y1', 0).attr('y2', size)
        .attr('stroke', borderSubtle).attr('stroke-width', 0.5);

      g.selectAll<SVGLineElement, number>('line.mt-grid-h')
        .data(gridTicks).enter().append('line').attr('class', 'mt-grid-h')
        .attr('x1', 0).attr('x2', size)
        .attr('y1', (d) => yScale(d)).attr('y2', (d) => yScale(d))
        .attr('stroke', borderSubtle).attr('stroke-width', 0.5);

      g.append('line')
        .attr('x1', 0).attr('x2', size)
        .attr('y1', yScale(0)).attr('y2', yScale(0))
        .attr('stroke', textSubtle).attr('stroke-width', 1.5);

      g.append('line')
        .attr('x1', xScale(0)).attr('x2', xScale(0))
        .attr('y1', 0).attr('y2', size)
        .attr('stroke', textSubtle).attr('stroke-width', 1.5);

      g.append('text').attr('x', size + 4).attr('y', yScale(0) + 4)
        .attr('font-size', 11).attr('fill', textSubtle).text('x');
      g.append('text').attr('x', xScale(0) + 4).attr('y', -6)
        .attr('font-size', 11).attr('fill', textSubtle).text('y');

      gridTicks.filter((t) => t !== 0 && Math.abs(t) < DOMAIN).forEach((t) => {
        g.append('text').attr('x', xScale(t)).attr('y', yScale(0) + 14)
          .attr('text-anchor', 'middle').attr('font-size', 9).attr('fill', textSubtle).text(t);
        g.append('text').attr('x', xScale(0) - 8).attr('y', yScale(t) + 3)
          .attr('text-anchor', 'end').attr('font-size', 9).attr('fill', textSubtle).text(t);
      });

      const ox = xScale(0);
      const oy = yScale(0);
      const tx = xScale(vx);
      const ty = yScale(vy);

      if (showComponents) {
        g.append('line').attr('x1', ox).attr('y1', oy).attr('x2', tx).attr('y2', oy)
          .attr('stroke', textSubtle).attr('stroke-width', 1.5).attr('stroke-dasharray', '5 3').attr('opacity', 0.85);
        g.append('line').attr('x1', tx).attr('y1', oy).attr('x2', tx).attr('y2', ty)
          .attr('stroke', textSubtle).attr('stroke-width', 1.5).attr('stroke-dasharray', '5 3').attr('opacity', 0.85);
        g.append('text').attr('x', (ox + tx) / 2).attr('y', oy + 16)
          .attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', textMuted).text(vx.toFixed(1));
        g.append('text').attr('x', tx + (vx >= 0 ? 10 : -10)).attr('y', (oy + ty) / 2 + 3)
          .attr('text-anchor', vx >= 0 ? 'start' : 'end').attr('font-size', 10).attr('fill', textMuted).text(vy.toFixed(1));
      }

      if (showUnitVector) {
        const mag = Math.sqrt(vx * vx + vy * vy);
        if (mag > 0.05) {
          g.append('line').attr('x1', ox).attr('y1', oy)
            .attr('x2', xScale(vx / mag)).attr('y2', yScale(vy / mag))
            .attr('stroke', textMuted).attr('stroke-width', 2)
            .attr('marker-end', 'url(#mt-unit-arrow)').attr('opacity', 0.75);
        }
      }

      const mag = Math.sqrt(vx * vx + vy * vy);
      const arrowShrink = mag > 0.05 ? 12 / Math.max(size, 1) : 0;
      const dirX = mag > 0 ? vx / mag : 0;
      const dirY = mag > 0 ? -vy / mag : 0;

      g.append('line').attr('x1', ox).attr('y1', oy)
        .attr('x2', tx - dirX * arrowShrink * size)
        .attr('y2', ty - dirY * arrowShrink * size)
        .attr('stroke', accent).attr('stroke-width', 2.5)
        .attr('marker-end', 'url(#mt-vec-arrow)');

      if (showMagnitude && mag > 0.05) {
        const midX = (ox + tx) / 2;
        const midY = (oy + ty) / 2;
        const angle = Math.atan2(ty - oy, tx - ox);
        const perpX = -Math.sin(angle) * 18;
        const perpY = Math.cos(angle) * 18;
        g.append('text').attr('x', midX + perpX).attr('y', midY + perpY)
          .attr('text-anchor', 'middle').attr('font-size', 10)
          .attr('fill', accent).attr('font-weight', '500')
          .text(`‖v‖ = ${mag.toFixed(2)}`);
      }

      g.append('circle').attr('cx', tx).attr('cy', ty).attr('r', 12)
        .attr('fill', 'transparent').attr('stroke', accent).attr('stroke-width', 1.5)
        .attr('cursor', 'grab');
    }
  }, [containerWidth, isBasisMode, isMatrixEntryMode, isCompositionMode, isEigenvectorMode,
      vec, showComponents, showMagnitude, showUnitVector,
      e1x, e1y, e2x, e2y, showGrid, showSpanShading, a, b, c, d,
      a1, b1, c1, d1, a2, b2, c2, d2, swapOrder,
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

    svgEl.addEventListener('pointerdown', onPointerDown);
    svgEl.addEventListener('pointermove', onPointerMove);
    svgEl.addEventListener('pointerup', onPointerUp);
    svgEl.addEventListener('pointercancel', onPointerUp);
    return () => {
      svgEl.removeEventListener('pointerdown', onPointerDown);
      svgEl.removeEventListener('pointermove', onPointerMove);
      svgEl.removeEventListener('pointerup', onPointerUp);
      svgEl.removeEventListener('pointercancel', onPointerUp);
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
  const compA = swapOrder ? a2 * a1 + b2 * c1 : a1 * a2 + b1 * c2;
  const compB = swapOrder ? a2 * b1 + b2 * d1 : a1 * b2 + b1 * d2;
  const compC = swapOrder ? c2 * a1 + d2 * c1 : c1 * a2 + d1 * c2;
  const compD = swapOrder ? c2 * b1 + d2 * d1 : c1 * b2 + d1 * d2;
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

      {/* Readout panel */}
      <div className="border-t border-[var(--color-border-subtle)] px-6 py-3">
        {isBasisMode ? (
          <div className="flex flex-wrap items-center gap-6 font-mono text-xs text-[var(--color-text-subtle)]">
            <span>
              <span className="text-[var(--color-accent)]">e₁</span>
              {' = '}({e1x.toFixed(1)}, {e1y.toFixed(1)})
            </span>
            <span>
              <span className="text-[var(--color-domain-5)]">e₂</span>
              {' = '}({e2x.toFixed(1)}, {e2y.toFixed(1)})
            </span>
            <span>
              <span className="text-[var(--color-text-muted)]">det</span>
              {' = '}
              {det.toFixed(2)}
            </span>
          </div>
        ) : isEigenvectorMode ? (
          <div className="flex flex-wrap items-center gap-6 font-mono text-xs text-[var(--color-text-subtle)]">
            <span>
              <span className="text-[var(--color-text-muted)]">M</span>
              {' = '}[[{a.toFixed(1)}, {b.toFixed(1)}], [{c.toFixed(1)}, {d.toFixed(1)}]]
            </span>
            <span>
              <span className="text-[var(--color-accent)]">λ₁</span>
              {' = '}{evLambda1 !== null ? evLambda1.toFixed(2) : 'complex'}
            </span>
            <span>
              <span className="text-[var(--color-domain-5)]">λ₂</span>
              {' = '}{evLambda2 !== null ? evLambda2.toFixed(2) : 'complex'}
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
        ) : isCompositionMode ? (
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
              <span className="text-[var(--color-text-muted)]">det</span>
              {' = '}
              {composedDet.toFixed(2)}
            </span>
          </div>
        ) : (
          <div className="flex items-center gap-6 font-mono text-xs text-[var(--color-text-subtle)]">
            <span>
              <span className="text-[var(--color-text-muted)]">v</span>
              {' = '}({vec.vx.toFixed(1)}, {vec.vy.toFixed(1)})
            </span>
            <span>
              <span className="text-[var(--color-text-muted)]">‖v‖</span>
              {' = '}
              {vecMag.toFixed(3)}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
