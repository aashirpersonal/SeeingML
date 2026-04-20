// Pure math and preset helpers for probability distributions.
// Extracted from ProbabilitySamplerPlayground so the playground component can
// focus on React + D3 concerns. All functions are deterministic or use
// Math.random() directly — no React state, no DOM access.

// ── Sampling helpers ─────────────────────────────────────────────────────────

export function boxMuller(): number {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function sampleExp(rate: number): number {
  return -Math.log(1 - Math.random()) / Math.max(rate, 1e-9);
}

export function sampleBinomial(n: number, p: number): number {
  let k = 0;
  for (let i = 0; i < n; i++) if (Math.random() < p) k++;
  return k;
}

export function samplePoisson(lambda: number): number {
  const L = Math.exp(-lambda);
  let k = 0, prob = 1;
  do { k++; prob *= Math.random(); } while (prob > L);
  return k - 1;
}

export function sampleCategorical(weights: number[]): number {
  const total = weights.reduce((a, b) => a + b, 0);
  let r = Math.random() * total;
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r <= 0) return i;
  }
  return weights.length - 1;
}

// ── PDF / PMF helpers ────────────────────────────────────────────────────────

export function normalPDF(x: number, mu: number, sigma: number): number {
  return Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
}

export function expPDF(x: number, rate: number): number {
  return x >= 0 ? rate * Math.exp(-rate * x) : 0;
}

export function uniformPDF(x: number, lo: number, hi: number): number {
  return x >= lo && x <= hi ? 1 / Math.max(hi - lo, 1e-9) : 0;
}

export function bimodalPDF(x: number, m1: number, m2: number, s: number): number {
  return 0.5 * normalPDF(x, m1, s) + 0.5 * normalPDF(x, m2, s);
}

export function binomialPMF(k: number, n: number, p: number): number {
  if (k < 0 || k > n) return 0;
  let logC = 0;
  for (let i = 0; i < k; i++) logC += Math.log(n - i) - Math.log(i + 1);
  return Math.exp(logC + k * Math.log(Math.max(p, 1e-9)) + (n - k) * Math.log(Math.max(1 - p, 1e-9)));
}

export function poissonPMF(k: number, lambda: number): number {
  if (k < 0) return 0;
  let logP = -lambda + k * Math.log(Math.max(lambda, 1e-9));
  for (let i = 1; i <= k; i++) logP -= Math.log(i);
  return Math.exp(logP);
}

// ── Distribution config ──────────────────────────────────────────────────────

export interface DistConfig {
  domain: [number, number];
  bins: number;
  isContinuous: boolean;
  sample(): number;
  pdf(x: number): number;
}

// Number of bins used by every continuous distribution in the sampler.
// Discrete distributions override this based on their support size.
const NUM_BINS = 30;

export function getDistConfig(values: Record<string, unknown>): DistConfig {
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
      // Binary weighted — two categories with configurable weights (smoker scenario)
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
      // Discrete normal — rounded to integers in [1, 10] (pain scale scenario)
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

// ── Preset mappings ──────────────────────────────────────────────────────────
// Playground configs commonly expose one of `dataField`, `measurementType`, or
// `distributionShape` instead of raw distribution params. These maps translate
// the friendly key into the underlying distribution + parameters that
// getDistConfig understands.

const DATA_FIELD_PRESETS: Record<string, Record<string, unknown>> = {
  age:         { distribution: '0', mean: 45,   std_dev: 12  },
  temperature: { distribution: '0', mean: 37.0, std_dev: 0.8 },
  blood_type:  { distribution: '6', num_categories: 4        },
  pain_level:  { distribution: '9'                           },
  smoker:      { distribution: '8', binary_weight_0: 0.75   },
  admissions:  { distribution: '5', poisson_lambda: 1.2      },
};

const MEASUREMENT_TYPE_PRESETS: Record<string, (v: Record<string, unknown>) => Record<string, unknown>> = {
  rainfall:         (v) => ({ distribution: '2', exp_rate: Number(v['lambda'] ?? 1.2) }),
  wind_speed:       (v) => ({ distribution: '0', mean: Number(v['mean'] ?? 14), std_dev: Number(v['standardDeviation'] ?? 4) }),
  temperature:      (v) => ({ distribution: '0', mean: Number(v['mean'] ?? 11), std_dev: Number(v['standardDeviation'] ?? 5) }),
  extreme_rainfall: (_v) => ({ distribution: '3', bimodal_mean1: 4, bimodal_mean2: 18, bimodal_std: 3 }),
  sunny_hours:      (_v) => ({ distribution: '1', uniform_min: 0, uniform_max: 16 }),
};

const DISTRIBUTION_SHAPE_PRESETS: Record<string, (v: Record<string, unknown>) => Record<string, unknown>> = {
  symmetric:    (v) => ({ distribution: '10', salary_spread: Number(v['spread'] ?? 1) }),
  right_skewed: (v) => ({ distribution: '11', salary_spread: Number(v['spread'] ?? 1) }),
  high_earners: (v) => ({ distribution: '12', salary_spread: Number(v['spread'] ?? 1), salary_intensity: Number(v['highEarnerIntensity'] ?? 3) }),
  bimodal:      (v) => ({ distribution: '3',  bimodal_mean1: 22, bimodal_mean2: 55, bimodal_std: 7 * Math.max(Number(v['spread'] ?? 1), 0.1) }),
  uniform:      (v) => ({ distribution: '1',  uniform_min: 10,   uniform_max: 10 + 60 * Math.max(Number(v['spread'] ?? 1), 0.1) }),
};

export function applyDataFieldPreset(values: Record<string, unknown>): Record<string, unknown> {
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

// ── Misc helpers ─────────────────────────────────────────────────────────────

export function valueToBin(value: number, domain: [number, number], bins: number): number {
  const t = (value - domain[0]) / (domain[1] - domain[0]);
  return Math.max(0, Math.min(bins - 1, Math.floor(t * bins)));
}
