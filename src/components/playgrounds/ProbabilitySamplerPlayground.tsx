// LAYOUT RULE: This component renders canvas only. No layout wrappers.
// PlaygroundSection.tsx owns the 3-column layout.

import { useEffect, useRef } from 'react';
import * as d3 from 'd3';
import { useContainerSize } from '@lib/hooks/useContainerSize';
import type { PlaygroundContent } from '@lib/types';
import {
  getDistConfig,
  applyDataFieldPreset,
  valueToBin,
} from '@lib/utils/distributions';

// ─── Layout ───────────────────────────────────────────────────────────────────

const M = { top: 24, right: 16, bottom: 44, left: 16 } as const;
const ASPECT        = 0.72;
const MAX_IN_FLIGHT = 3;
const MAX_BIN_RATIO = 0.80;
const BTN_R         = 16;

// ─── DOM helpers ─────────────────────────────────────────────────────────────

function cssVar(name: string, fallback: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

// ─── Component ────────────────────────────────────────────────────────────────

interface Props {
  config: PlaygroundContent;
  values: Record<string, unknown>;
  setParameter: (id: string, value: unknown) => void;
}

export function ProbabilitySamplerPlayground({ config, values }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const svgRef       = useRef<SVGSVGElement>(null);

  const { width: cw } = useContainerSize(containerRef);

  // ── Animation state — never in React state ───────────────────────────────
  const binCountsRef  = useRef<number[]>([]);
  const totalRef      = useRef(0);
  const isPlayingRef  = useRef(true);
  const intervalRef   = useRef<ReturnType<typeof setInterval> | null>(null);
  const dotIdRef      = useRef(0);
  const inFlightRef   = useRef(0);
  const samplesRef    = useRef<number[]>([]);

  // ── Stable function refs ─────────────────────────────────────────────────
  const drawRef          = useRef<() => void>(() => {});
  const updateBinsRef    = useRef<() => void>(() => {});
  const updateCounterRef = useRef<() => void>(() => {});
  const updateStatsRef   = useRef<() => void>(() => {});
  const startSamplingRef = useRef<() => void>(() => {});
  const tickRef          = useRef<() => void>(() => {});

  // ── Derived values ───────────────────────────────────────────────────────
  const animSpeed  = Math.max(Number(values['animation_speed'] ?? 1), 0.1);
  const sampleSize = Math.max(Number(values['sample_size'] ?? 500), 10);

  // distKey: any distribution parameter change triggers a full reset.
  // animation_speed and sample_size are handled by dedicated effects.
  const distKey = Object.entries(values)
    .filter(([k]) => k !== 'animation_speed' && k !== 'sample_size')
    .map(([k, v]) => `${k}:${String(v)}`)
    .join('|');

  // Derived geometry — updated every render so closures always see latest values.
  const innerW = cw - M.left - M.right;
  const innerH = Math.round(cw * ASPECT) - M.top - M.bottom;

  // ── Assign latest function closures synchronously (before effects run) ───

  updateCounterRef.current = function doUpdateCounter() {
    if (!svgRef.current) return;
    d3.select(svgRef.current)
      .select<SVGTextElement>('text.psp-counter')
      .text(`n = ${totalRef.current.toLocaleString()}`);
  };

  updateStatsRef.current = function doUpdateStats() {
    if (!svgRef.current || cw === 0 || !config.showStatisticsOverlay) return;
    const samples = samplesRef.current;
    const statsG  = d3.select(svgRef.current).select<SVGGElement>('g.psp-stats');
    if (samples.length < 2) { statsG.selectAll('*').remove(); return; }

    const cfg    = getDistConfig(applyDataFieldPreset(values));
    const xScale = d3.scaleLinear().domain(cfg.domain).range([0, innerW]);
    const n      = samples.length;
    const mean   = samples.reduce((s, v) => s + v, 0) / n;
    const sorted = [...samples].sort((a, b) => a - b);
    const median = n % 2 === 0
      ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2
      : sorted[Math.floor(n / 2)];
    const sd = Math.sqrt(samples.reduce((s, v) => s + (v - mean) ** 2, 0) / n);

    const accent    = cssVar('--color-accent', '#7c6fcd');
    const textMuted = cssVar('--color-text-muted', '#aaa');
    const diverged  = Math.abs(mean - median) / Math.max(Math.abs(median), 1) > 0.15;
    const meanColor = diverged ? '#d97706' : accent;
    const fmt       = (v: number) => `£${Math.round(v)}k`;

    statsG.selectAll('*').remove();

    const sdLoX = Math.max(0, xScale(mean - sd));
    const sdHiX = Math.min(innerW, xScale(mean + sd));
    const meanX = xScale(mean);
    const medX  = xScale(median);

    if (sdHiX > sdLoX) {
      statsG.append('rect')
        .attr('x', sdLoX).attr('y', 0)
        .attr('width', sdHiX - sdLoX).attr('height', innerH)
        .attr('fill', accent).attr('opacity', 0.08);
    }

    if (meanX >= 0 && meanX <= innerW) {
      statsG.append('line')
        .attr('x1', meanX).attr('x2', meanX)
        .attr('y1', 0).attr('y2', innerH)
        .attr('stroke', meanColor).attr('stroke-width', 2);
      const lx = meanX > innerW - 42 ? meanX - 40 : meanX + 4;
      statsG.append('text')
        .attr('x', lx).attr('y', 12)
        .attr('font-size', 10).attr('fill', meanColor)
        .text(fmt(mean));
    }

    if (medX >= 0 && medX <= innerW) {
      statsG.append('line')
        .attr('x1', medX).attr('x2', medX)
        .attr('y1', 0).attr('y2', innerH)
        .attr('stroke', textMuted).attr('stroke-width', 2)
        .attr('stroke-dasharray', '6 4');
      const lx = medX > innerW - 42 ? medX - 40 : medX + 4;
      statsG.append('text')
        .attr('x', lx).attr('y', 26)
        .attr('font-size', 10).attr('fill', textMuted)
        .text(fmt(median));
    }
  };

  updateBinsRef.current = function doUpdateBins() {
    if (!svgRef.current || cw === 0) return;
    const cfg   = getDistConfig(applyDataFieldPreset(values));
    const maxCt = d3.max(binCountsRef.current) ?? 0;
    const maxH  = innerH * MAX_BIN_RATIO;
    const binW  = innerW / cfg.bins;
    const accent = cssVar('--color-accent', '#7c6fcd');

    d3.select(svgRef.current)
      .select<SVGGElement>('g.psp-bins')
      .selectAll<SVGRectElement, number>('rect.psp-bin')
      .data(binCountsRef.current)
      .join('rect')
      .attr('class', 'psp-bin')
      .attr('x', (_, i) => i * binW + 0.5)
      .attr('width', Math.max(binW - 1, 1))
      .attr('rx', 1)
      .attr('fill', accent)
      .attr('opacity', 0.65)
      .transition().duration(200).ease(d3.easeQuadOut)
      .attr('y', (d) => maxCt > 0 ? innerH - (d / maxCt) * maxH : innerH)
      .attr('height', (d) => maxCt > 0 ? (d / maxCt) * maxH : 0);

    updateCounterRef.current();
    updateStatsRef.current();
  };

  drawRef.current = function doDraw() {
    if (!svgRef.current || cw === 0) return;
    const svg = d3.select(svgRef.current);
    const cfg  = getDistConfig(applyDataFieldPreset(values));
    const accent     = cssVar('--color-accent', '#7c6fcd');
    const border     = cssVar('--color-border', '#333');
    const textSubtle = cssVar('--color-text-subtle', '#888');
    const textMuted  = cssVar('--color-text-muted', '#aaa');

    // Update counter position (may have changed if cw changed)
    svg.select<SVGTextElement>('text.psp-counter')
      .attr('x', cw - M.right)
      .attr('y', M.top - 8)
      .attr('text-anchor', 'end')
      .attr('font-size', 11)
      .attr('fill', textSubtle)
      .text(`n = ${totalRef.current.toLocaleString()}`);

    // Update root group transform
    svg.select<SVGGElement>('g.psp-root')
      .attr('transform', `translate(${M.left},${M.top})`);

    // ── bg: axis + baseline ──────────────────────────────────────────────
    const bg = svg.select<SVGGElement>('g.psp-bg');
    bg.selectAll('*').remove();

    const xScale = d3.scaleLinear().domain(cfg.domain).range([0, innerW]);

    bg.append('g')
      .attr('transform', `translate(0,${innerH})`)
      .call(d3.axisBottom(xScale).ticks(5).tickSize(4))
      .call((g) => {
        g.selectAll<SVGLineElement | SVGPathElement, unknown>('line,path')
          .attr('stroke', border);
        g.selectAll<SVGTextElement, unknown>('text')
          .attr('fill', textSubtle)
          .attr('font-size', '10');
      });

    bg.append('line')
      .attr('x1', 0).attr('x2', innerW)
      .attr('y1', innerH).attr('y2', innerH)
      .attr('stroke', border).attr('stroke-width', 1);

    // ── curve: PDF (continuous) or PMF spikes (discrete) ────────────────
    const curve = svg.select<SVGGElement>('g.psp-curve');
    curve.selectAll('*').remove();

    const maxH  = innerH * MAX_BIN_RATIO;
    const binW  = innerW / cfg.bins;

    if (cfg.isContinuous) {
      const pts = d3.range(200).map<[number, number]>((i) => {
        const x = cfg.domain[0] + (i / 199) * (cfg.domain[1] - cfg.domain[0]);
        return [xScale(x), cfg.pdf(x)];
      });
      const pdfMax = d3.max(pts, (d) => d[1]) ?? 1;
      curve.append('path')
        .datum(pts)
        .attr('fill', 'none')
        .attr('stroke', accent)
        .attr('stroke-width', 2)
        .attr('opacity', 0.9)
        .attr('stroke-dasharray', '4 3')
        .attr('d', d3.line<[number, number]>()
          .x((d) => d[0])
          .y((d) => innerH - (d[1] / pdfMax) * maxH)
          .curve(d3.curveCatmullRom)
        );
    } else {
      d3.range(cfg.bins).forEach((k) => {
        const x = k * binW + binW / 2;
        const pdfMax = d3.max(d3.range(cfg.bins), (j) => cfg.pdf(j)) ?? 1;
        const h = pdfMax > 0 ? (cfg.pdf(k) / pdfMax) * maxH : 0;
        curve.append('line')
          .attr('x1', x).attr('x2', x)
          .attr('y1', innerH).attr('y2', innerH - h)
          .attr('stroke', accent).attr('stroke-width', 2).attr('opacity', 0.55);
        curve.append('circle')
          .attr('cx', x).attr('cy', innerH - h).attr('r', 3)
          .attr('fill', accent).attr('opacity', 0.9);
      });
    }

    // ── overlay: play/pause button ───────────────────────────────────────
    const overlay = svg.select<SVGGElement>('g.psp-overlay');
    overlay.selectAll('*').remove();

    const btnX = BTN_R + 8;
    const btnY = innerH - BTN_R - 8;
    const btn  = overlay.append('g')
      .attr('class', 'psp-play-btn')
      .attr('transform', `translate(${btnX},${btnY})`)
      .attr('cursor', 'pointer')
      .attr('role', 'button')
      .attr('aria-label', isPlayingRef.current ? 'Pause sampling' : 'Resume sampling');

    btn.append('circle')
      .attr('r', BTN_R)
      .attr('fill', 'none')
      .attr('stroke', border)
      .attr('stroke-width', 1.5);

    if (isPlayingRef.current) {
      btn.append('rect').attr('x', -5).attr('y', -6).attr('width', 4).attr('height', 12).attr('fill', textMuted).attr('rx', 1);
      btn.append('rect').attr('x',  1).attr('y', -6).attr('width', 4).attr('height', 12).attr('fill', textMuted).attr('rx', 1);
    } else {
      btn.append('polygon').attr('points', '-4,-7 10,0 -4,7').attr('fill', textMuted);
    }

    btn.on('click', () => {
      isPlayingRef.current = !isPlayingRef.current;
      if (isPlayingRef.current) {
        if (totalRef.current < sampleSize) startSamplingRef.current();
      } else {
        if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
      }
      drawRef.current();
    });

    updateStatsRef.current();
  };

  tickRef.current = function doTick() {
    if (!svgRef.current || cw === 0 || !isPlayingRef.current) return;
    if (totalRef.current >= sampleSize) {
      if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
      isPlayingRef.current = false;
      drawRef.current();
      return;
    }
    if (inFlightRef.current >= MAX_IN_FLIGHT) return;

    const cfg      = getDistConfig(applyDataFieldPreset(values));
    const raw      = cfg.sample();
    samplesRef.current.push(raw);
    const binIndex = valueToBin(raw, cfg.domain, cfg.bins);
    const binW     = innerW / cfg.bins;
    const xScale   = d3.scaleLinear().domain(cfg.domain).range([0, innerW]);
    const dotX     = cfg.isContinuous
      ? Math.max(0, Math.min(innerW, xScale(raw)))
      : binIndex * binW + binW / 2;

    totalRef.current++;
    inFlightRef.current++;

    const fallDuration = Math.max(250, 900 - animSpeed * 75);
    const accent       = cssVar('--color-accent', '#7c6fcd');
    const capturedBin  = binIndex;

    d3.select(svgRef.current)
      .select<SVGGElement>('g.psp-dots')
      .append('circle')
      .attr('cx', dotX)
      .attr('cy', 0)
      .attr('r', 3.5)
      .attr('fill', accent)
      .attr('opacity', 0.9)
      .transition()
      .duration(fallDuration)
      .ease(d3.easeQuadIn)
      .attr('cy', innerH)
      .attr('opacity', 0.2)
      .on('end', function () {
        d3.select(this).remove();
        binCountsRef.current[capturedBin] = (binCountsRef.current[capturedBin] ?? 0) + 1;
        inFlightRef.current--;
        updateBinsRef.current();
      });
  };

  startSamplingRef.current = function doStartSampling() {
    if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
    const delay = Math.max(40, Math.round(600 / animSpeed));
    intervalRef.current = setInterval(() => tickRef.current(), delay);
  };

  // ─── Effect 1: mount — create named groups, counter text, cleanup ─────────
  useEffect(() => {
    if (!svgRef.current) return;
    const svg = d3.select(svgRef.current);

    svg.append('text').attr('class', 'psp-counter').text('n = 0');

    const root = svg.append('g').attr('class', 'psp-root');
    (['psp-bg', 'psp-bins', 'psp-curve', 'psp-dots', 'psp-stats', 'psp-overlay'] as const).forEach((cls) => {
      root.append('g').attr('class', cls);
    });

    return () => {
      if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
    };
  }, []);

  // ─── Effect 2: full reset when distribution params change ─────────────────
  useEffect(() => {
    if (cw === 0) return;

    if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }

    if (svgRef.current) {
      d3.select(svgRef.current)
        .select('g.psp-dots')
        .selectAll<SVGCircleElement, unknown>('circle')
        .interrupt()
        .remove();
    }

    inFlightRef.current = 0;
    totalRef.current    = 0;
    isPlayingRef.current = true;

    const cfg = getDistConfig(applyDataFieldPreset(values));
    binCountsRef.current = new Array(cfg.bins).fill(0);
    samplesRef.current   = [];

    drawRef.current();
    updateBinsRef.current();
    startSamplingRef.current();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [distKey, cw]);

  // ─── Effect 3: animation speed change — restart interval ─────────────────
  useEffect(() => {
    if (!isPlayingRef.current || totalRef.current >= sampleSize) return;
    startSamplingRef.current();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [animSpeed]);

  // ─── Effect 4: sample size change — stop if already reached ──────────────
  useEffect(() => {
    if (totalRef.current >= sampleSize) {
      if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
      isPlayingRef.current = false;
      drawRef.current();
    } else if (isPlayingRef.current && !intervalRef.current) {
      startSamplingRef.current();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sampleSize]);

  // ─── Effect 5: redraw static layers when canvas width changes ─────────────
  useEffect(() => {
    if (cw === 0) return;
    drawRef.current();
    updateBinsRef.current();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cw]);

  // ─── Effect 6: theme change (class attr on <html>) ────────────────────────
  useEffect(() => {
    const observer = new MutationObserver(() => {
      drawRef.current();
      updateBinsRef.current();
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    return () => observer.disconnect();
  }, []);

  return (
    <div ref={containerRef} className="relative w-full">
      <div style={{ position: 'relative', paddingBottom: `${ASPECT * 100}%` }}>
        <svg
          ref={svgRef}
          role="img"
          aria-label={config.a11yDescription ?? 'Probability distribution sampler'}
          style={{ position: 'absolute', inset: 0, display: 'block', width: '100%', height: '100%' }}
        >
          <noscript>
            <foreignObject width="100%" height="100%">
              <p style={{ padding: '1rem', fontSize: '0.875rem' }}>{config.noscriptFallback}</p>
            </foreignObject>
          </noscript>
        </svg>
      </div>
    </div>
  );
}
