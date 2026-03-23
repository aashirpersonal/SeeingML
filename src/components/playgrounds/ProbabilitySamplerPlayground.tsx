// LAYOUT RULE: This component renders canvas only. No layout wrappers.
// PlaygroundSection.tsx owns the 3-column layout.

import { useEffect, useRef } from 'react';
import * as d3 from 'd3';
import { useContainerSize } from '@lib/hooks/useContainerSize';
import type { PlaygroundContent } from '@lib/types';

// ─── Layout ───────────────────────────────────────────────────────────────────

const M = { top: 24, right: 16, bottom: 44, left: 16 } as const;
const ASPECT        = 0.72;
const MAX_IN_FLIGHT = 3;
const MAX_BIN_RATIO = 0.80;
const BTN_R         = 16;
const NUM_BINS      = 30;

// ─── Sampling helpers ─────────────────────────────────────────────────────────

function boxMuller(): number {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sampleExp(rate: number): number {
  return -Math.log(1 - Math.random()) / Math.max(rate, 1e-9);
}

function sampleBinomial(n: number, p: number): number {
  let k = 0;
  for (let i = 0; i < n; i++) if (Math.random() < p) k++;
  return k;
}

function samplePoisson(lambda: number): number {
  const L = Math.exp(-lambda);
  let k = 0, prob = 1;
  do { k++; prob *= Math.random(); } while (prob > L);
  return k - 1;
}

function sampleCategorical(weights: number[]): number {
  const total = weights.reduce((a, b) => a + b, 0);
  let r = Math.random() * total;
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r <= 0) return i;
  }
  return weights.length - 1;
}

// ─── PDF / PMF helpers ────────────────────────────────────────────────────────

function normalPDF(x: number, mu: number, sigma: number): number {
  return Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
}

function expPDF(x: number, rate: number): number {
  return x >= 0 ? rate * Math.exp(-rate * x) : 0;
}

function uniformPDF(x: number, lo: number, hi: number): number {
  return x >= lo && x <= hi ? 1 / Math.max(hi - lo, 1e-9) : 0;
}

function bimodalPDF(x: number, m1: number, m2: number, s: number): number {
  return 0.5 * normalPDF(x, m1, s) + 0.5 * normalPDF(x, m2, s);
}

function binomialPMF(k: number, n: number, p: number): number {
  if (k < 0 || k > n) return 0;
  let logC = 0;
  for (let i = 0; i < k; i++) logC += Math.log(n - i) - Math.log(i + 1);
  return Math.exp(logC + k * Math.log(Math.max(p, 1e-9)) + (n - k) * Math.log(Math.max(1 - p, 1e-9)));
}

function poissonPMF(k: number, lambda: number): number {
  if (k < 0) return 0;
  let logP = -lambda + k * Math.log(Math.max(lambda, 1e-9));
  for (let i = 1; i <= k; i++) logP -= Math.log(i);
  return Math.exp(logP);
}

// ─── Distribution config ──────────────────────────────────────────────────────

interface DistConfig {
  domain: [number, number];
  bins: number;
  isContinuous: boolean;
  sample(): number;
  pdf(x: number): number;
}

function getDistConfig(values: Record<string, unknown>): DistConfig {
  const dist = Math.round(Number(values['distribution'] ?? 0));
  switch (dist) {
    case 0: {
      const mu    = Number(values['mean']    ?? 50);
      const sigma = Math.max(Number(values['std_dev'] ?? 10), 0.5);
      return {
        domain: [mu - 4 * sigma, mu + 4 * sigma],
        bins: NUM_BINS,
        isContinuous: true,
        sample: () => mu + sigma * boxMuller(),
        pdf:    (x) => normalPDF(x, mu, sigma),
      };
    }
    case 1: {
      const lo = Number(values['uniform_min'] ?? 0);
      const hi = Number(values['uniform_max'] ?? 100);
      const [mn, mx] = lo < hi ? [lo, hi] : [hi, lo];
      const pad = (mx - mn) * 0.05;
      return {
        domain: [mn - pad, mx + pad],
        bins: NUM_BINS,
        isContinuous: true,
        sample: () => mn + Math.random() * (mx - mn),
        pdf:    (x) => uniformPDF(x, mn, mx),
      };
    }
    case 2: {
      const rate = Math.max(Number(values['exp_rate'] ?? 0.1), 0.01);
      return {
        domain: [0, 5 / rate],
        bins: NUM_BINS,
        isContinuous: true,
        sample: () => sampleExp(rate),
        pdf:    (x) => expPDF(x, rate),
      };
    }
    case 3: {
      const m1 = Number(values['bimodal_mean1'] ?? 30);
      const m2 = Number(values['bimodal_mean2'] ?? 70);
      const s  = Math.max(Number(values['bimodal_std'] ?? 8), 0.5);
      return {
        domain: [Math.min(m1, m2) - 4 * s, Math.max(m1, m2) + 4 * s],
        bins: NUM_BINS,
        isContinuous: true,
        sample: () => (Math.random() < 0.5 ? m1 : m2) + s * boxMuller(),
        pdf:    (x) => bimodalPDF(x, m1, m2, s),
      };
    }
    case 4: {
      const n = Math.max(Math.round(Number(values['binom_n'] ?? 20)), 2);
      const p = Math.min(Math.max(Number(values['binom_p'] ?? 0.5), 0.01), 0.99);
      return {
        domain: [-0.5, n + 0.5],
        bins: n + 1,
        isContinuous: false,
        sample: () => sampleBinomial(n, p),
        pdf:    (k) => binomialPMF(Math.round(k), n, p),
      };
    }
    case 5: {
      const lambda = Math.max(Number(values['poisson_lambda'] ?? 5), 0.5);
      const maxK   = Math.ceil(lambda + 4 * Math.sqrt(lambda) + 4);
      return {
        domain: [-0.5, maxK + 0.5],
        bins: maxK + 1,
        isContinuous: false,
        sample: () => samplePoisson(lambda),
        pdf:    (k) => poissonPMF(Math.round(k), lambda),
      };
    }
    case 6: {
      const nc = Math.max(Math.round(Number(values['num_categories'] ?? 4)), 2);
      return {
        domain: [-0.5, nc - 0.5],
        bins: nc,
        isContinuous: false,
        sample: () => Math.floor(Math.random() * nc),
        pdf:    () => 1 / nc,
      };
    }
    case 7: {
      const w = [0.40, 0.25, 0.20, 0.15];
      return {
        domain: [-0.5, 3.5],
        bins: 4,
        isContinuous: false,
        sample: () => sampleCategorical(w),
        pdf:    (k) => w[Math.round(k)] ?? 0,
      };
    }
    case 8: {
      // Binary weighted — two categories with configurable weights (used for smoker scenario)
      const w0 = Math.min(Math.max(Number(values['binary_weight_0'] ?? 0.75), 0.01), 0.99);
      const w1 = 1 - w0;
      return {
        domain: [-0.5, 1.5],
        bins: 2,
        isContinuous: false,
        sample: () => sampleCategorical([w0, w1]),
        pdf:    (k) => { const r = Math.round(k); return r === 0 ? w0 : r === 1 ? w1 : 0; },
      };
    }
    case 9: {
      // Discrete normal — rounded to integers in [1, 10] (used for pain scale scenario)
      const mu = 5.5, sigma = 2.0;
      return {
        domain: [0.5, 10.5],
        bins: 10,
        isContinuous: false,
        sample: () => {
          let v: number;
          do { v = Math.round(mu + sigma * boxMuller()); } while (v < 1 || v > 10);
          return v;
        },
        pdf: (k) => normalPDF(Math.round(k), mu, sigma),
      };
    }
    case 10: {
      // Symmetric salary — normal centred on £32k, spread multiplier via salary_spread
      const spread = Math.max(Number(values['salary_spread'] ?? 1), 0.1);
      const mu = 32, sigma = 8 * spread;
      return {
        domain: [Math.max(0, mu - 4 * sigma), mu + 4 * sigma] as [number, number],
        bins: NUM_BINS,
        isContinuous: true,
        sample: () => mu + sigma * boxMuller(),
        pdf:    (x) => normalPDF(x, mu, sigma),
      };
    }
    case 11: {
      // Right-skewed salary — log-normal with median ≈ £28k
      const spread = Math.max(Number(values['salary_spread'] ?? 1), 0.1);
      const lnSigma = 0.30 * spread;
      const lnMu = Math.log(28);
      const domMax = Math.min(150, Math.exp(lnMu + 3.5 * lnSigma));
      return {
        domain: [0, domMax] as [number, number],
        bins: NUM_BINS,
        isContinuous: true,
        sample: () => {
          const s = Math.exp(lnMu + lnSigma * boxMuller());
          return Math.min(s, domMax * 0.99);
        },
        pdf: (x) => x > 0.5
          ? (1 / (x * lnSigma * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * ((Math.log(x) - lnMu) / lnSigma) ** 2)
          : 0,
      };
    }
    case 12: {
      // High earners — normal base (£32k) plus small outlier cluster scaled by intensity
      const spread = Math.max(Number(values['salary_spread'] ?? 1), 0.1);
      const intensity = Math.max(Number(values['salary_intensity'] ?? 3), 1);
      const baseMu = 32, baseSigma = 8 * spread;
      const outlierMu = baseMu * intensity;
      const outlierSigma = Math.max(baseSigma * 0.4, 6);
      const outlierWeight = 0.07;
      const domMax = Math.min(300, outlierMu + 3 * outlierSigma);
      return {
        domain: [Math.max(0, baseMu - 4 * baseSigma), domMax] as [number, number],
        bins: NUM_BINS,
        isContinuous: true,
        sample: () => {
          if (Math.random() < outlierWeight) {
            return Math.max(1, outlierMu + outlierSigma * boxMuller());
          }
          return Math.max(1, baseMu + baseSigma * boxMuller());
        },
        pdf: (x) => (1 - outlierWeight) * normalPDF(x, baseMu, baseSigma) + outlierWeight * normalPDF(x, outlierMu, outlierSigma),
      };
    }
    default:
      return getDistConfig({ ...values, distribution: 0 });
  }
}

// ─── dataField preset mapping ─────────────────────────────────────────────────
// When a playground config uses `dataField` instead of `distribution`, this map
// injects the correct distribution parameters before getDistConfig is called.

const DATA_FIELD_PRESETS: Record<string, Record<string, unknown>> = {
  age:         { distribution: '0', mean: 45,   std_dev: 12  },
  temperature: { distribution: '0', mean: 37.0, std_dev: 0.8 },
  blood_type:  { distribution: '6', num_categories: 4        },
  pain_level:  { distribution: '9'                           },
  smoker:      { distribution: '8', binary_weight_0: 0.75   },
  admissions:  { distribution: '5', poisson_lambda: 1.2      },
};

// ─── measurementType preset mapping ───────────────────────────────────────────
// When a playground config uses `measurementType` with user-adjustable parameters
// (lambda, mean, standardDeviation), this map injects the correct distribution
// type and maps parameter names before getDistConfig is called.

const MEASUREMENT_TYPE_PRESETS: Record<string, (v: Record<string, unknown>) => Record<string, unknown>> = {
  rainfall:         (v) => ({ distribution: '2', exp_rate: Number(v['lambda'] ?? 1.2) }),
  wind_speed:       (v) => ({ distribution: '0', mean: Number(v['mean'] ?? 14), std_dev: Number(v['standardDeviation'] ?? 4) }),
  temperature:      (v) => ({ distribution: '0', mean: Number(v['mean'] ?? 11), std_dev: Number(v['standardDeviation'] ?? 5) }),
  extreme_rainfall: (_v) => ({ distribution: '3', bimodal_mean1: 4, bimodal_mean2: 18, bimodal_std: 3 }),
  sunny_hours:      (_v) => ({ distribution: '1', uniform_min: 0, uniform_max: 16 }),
};

// ─── distributionShape preset mapping ─────────────────────────────────────────
// When a playground config uses `distributionShape`, this map injects the correct
// distribution type and salary-domain parameters before getDistConfig is called.

const DISTRIBUTION_SHAPE_PRESETS: Record<string, (v: Record<string, unknown>) => Record<string, unknown>> = {
  symmetric:    (v) => ({ distribution: '10', salary_spread: Number(v['spread'] ?? 1) }),
  right_skewed: (v) => ({ distribution: '11', salary_spread: Number(v['spread'] ?? 1) }),
  high_earners: (v) => ({ distribution: '12', salary_spread: Number(v['spread'] ?? 1), salary_intensity: Number(v['highEarnerIntensity'] ?? 3) }),
  bimodal:      (v) => ({ distribution: '3',  bimodal_mean1: 22, bimodal_mean2: 55, bimodal_std: 7 * Math.max(Number(v['spread'] ?? 1), 0.1) }),
  uniform:      (v) => ({ distribution: '1',  uniform_min: 10,   uniform_max: 10 + 60 * Math.max(Number(v['spread'] ?? 1), 0.1) }),
};

function applyDataFieldPreset(values: Record<string, unknown>): Record<string, unknown> {
  const df = String(values['dataField'] ?? '');
  const dfPreset = DATA_FIELD_PRESETS[df];
  if (dfPreset) return { ...values, ...dfPreset };

  const mt = String(values['measurementType'] ?? '');
  const mtFactory = MEASUREMENT_TYPE_PRESETS[mt];
  if (mtFactory) return { ...values, ...mtFactory(values) };

  const ds = String(values['distributionShape'] ?? '');
  const dsFactory = DISTRIBUTION_SHAPE_PRESETS[ds];
  if (dsFactory) return { ...values, ...dsFactory(values) };

  return values;
}

function valueToBin(value: number, domain: [number, number], bins: number): number {
  const t = (value - domain[0]) / (domain[1] - domain[0]);
  return Math.max(0, Math.min(bins - 1, Math.floor(t * bins)));
}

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
