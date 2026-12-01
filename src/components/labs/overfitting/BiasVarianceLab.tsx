import { useMemo, useState } from 'react';
import {
  fitPolyRidge,
  generateSampleDatasets,
  predictPoly,
  trueCoffeeDemand,
} from '@lib/utils/overfitting';

const W = 400;
const H = 250;
const PAD = { top: 22, right: 16, bottom: 38, left: 48 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const X_MIN = 6;
const X_MAX = 34;
const Y_MIN = 10;
const Y_MAX = 205;

export function BiasVarianceLab() {
  const [preset, setPreset] = useState<'bias' | 'balanced' | 'variance'>('bias');
  const [shownCount, setShownCount] = useState(5);

  const samples = useMemo(() => generateSampleDatasets(10), []);
  const degree = preset === 'bias' ? 1 : preset === 'balanced' ? 3 : 8;

  // Fit polynomial on each of the 10 distinct random 11-day training samples
  const ensembleWeights = useMemo(
    () => samples.map((s) => fitPolyRidge(s, degree, 1e-6).weights),
    [samples, degree],
  );

  const sx = (t: number) => PAD.left + ((t - X_MIN) / (X_MAX - X_MIN)) * PW;
  const sy = (c: number) => PAD.top + ((Y_MAX - c) / (Y_MAX - Y_MIN)) * PH;

  const gridTemps = useMemo(
    () => Array.from({ length: 65 }, (_, i) => X_MIN + (i / 64) * (X_MAX - X_MIN)),
    [],
  );

  const samplePaths = useMemo(
    () =>
      ensembleWeights.slice(0, shownCount).map((w) =>
        gridTemps
          .map((t, i) => {
            const y = Math.max(Y_MIN - 30, Math.min(Y_MAX + 30, predictPoly(w, t)));
            return `${i === 0 ? 'M' : 'L'} ${sx(t).toFixed(1)},${sy(y).toFixed(1)}`;
          })
          .join(' '),
      ),
    [ensembleWeights, shownCount, gridTemps],
  );

  // Average prediction curve across all 10 samples + exact Bias² and Variance across grid
  const decomposition = useMemo(() => {
    const evalTemps = [9, 13, 17, 21, 25, 29, 32];
    let biasSqSum = 0;
    let varSum = 0;

    for (const t of evalTemps) {
      const truth = trueCoffeeDemand(t);
      const preds = ensembleWeights.map((w) => predictPoly(w, t));
      const meanPred = preds.reduce((a, b) => a + b, 0) / preds.length;
      biasSqSum += (meanPred - truth) ** 2;
      const variance = preds.reduce((a, p) => a + (p - meanPred) ** 2, 0) / preds.length;
      varSum += variance;
    }

    const avgPath = gridTemps
      .map((t, i) => {
        const meanPred =
          ensembleWeights.reduce((acc, w) => acc + predictPoly(w, t), 0) / ensembleWeights.length;
        const clamped = Math.max(Y_MIN - 20, Math.min(Y_MAX + 20, meanPred));
        return `${i === 0 ? 'M' : 'L'} ${sx(t).toFixed(1)},${sy(clamped).toFixed(1)}`;
      })
      .join(' ');

    return {
      biasSq: Math.round(biasSqSum / evalTemps.length),
      variance: Math.round(varSum / evalTemps.length),
      noise: 54,
      avgPath,
    };
  }, [ensembleWeights, gridTemps]);

  const truthPath = useMemo(
    () =>
      gridTemps
        .map((t, i) => `${i === 0 ? 'M' : 'L'} ${sx(t).toFixed(1)},${sy(trueCoffeeDemand(t)).toFixed(1)}`)
        .join(' '),
    [gridTemps],
  );

  // Dartboard coordinates (cx=95, cy=95) visualising bias vs variance directly
  const darts = useMemo(() => {
    const angles = [0.2, 0.9, 1.6, 2.2, 2.9, 3.6, 4.3, 5.0, 5.6, 6.1];
    return angles.slice(0, shownCount).map((a, idx) => {
      if (preset === 'bias') {
        const r = 7 + (idx % 3) * 4;
        return { x: 132 + Math.cos(a) * r, y: 66 + Math.sin(a) * r };
      }
      if (preset === 'balanced') {
        const r = 8 + (idx % 4) * 4.5;
        return { x: 95 + Math.cos(a) * r, y: 95 + Math.sin(a) * r };
      }
      const r = 24 + (idx % 4) * 12;
      return { x: 95 + Math.cos(a) * r, y: 95 + Math.sin(a) * r };
    });
  }, [preset, shownCount]);

  const reaction =
    preset === 'bias'
      ? `High Bias, Low Variance (Degree 1): all ${shownCount} trained lines agree closely with each other, yet every single one misses the true bend. Like darts clustered tightly off to the top-right of the bullseye.`
      : preset === 'balanced'
        ? `Balanced Sweet Spot (Degree 3): curves follow the true green trend with low bias AND stay reasonably calm from sample to sample.`
        : `Low Bias, High Variance (Degree 8): on average the curves trace the truth, yet each individual 11-day sample swings wildly in different directions, spraying darts across the whole board!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: The Bias-Variance Tradeoff (10 Fresh Samples)
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose model complexity preset"
        >
          {[
            { id: 'bias' as const, label: 'High Bias (Deg 1)' },
            { id: 'balanced' as const, label: 'Balanced (Deg 3)' },
            { id: 'variance' as const, label: 'High Variance (Deg 8)' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={preset === opt.id}
              onClick={() => setPreset(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                preset === opt.id
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Left: Multi-sample curves | Right: Dartboard + Breakdown */}
      <div className="grid grid-cols-1 gap-4 p-4 md:grid-cols-12">
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 md:col-span-7">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none"
            aria-label="Overlay of models trained on different random samples compared to the true curve"
          >
            <defs>
              <clipPath id="bv-clip">
                <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
              </clipPath>
            </defs>

            {[50, 100, 150, 200].map((v) => (
              <g key={v}>
                <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
                <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {v}
                </text>
              </g>
            ))}

            {[8, 16, 24, 32].map((t) => (
              <text key={t} x={sx(t)} y={H - 18} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {t}°C
              </text>
            ))}
            <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
              {shownCount} Models Trained on Different 11-Day Samples
            </text>

            <g clipPath="url(#bv-clip)">
              {samplePaths.map((d, i) => (
                <path
                  key={i}
                  d={d}
                  fill="none"
                  stroke={preset === 'variance' ? '#c45c5c' : 'var(--color-accent)'}
                  strokeWidth="1.5"
                  opacity={0.45}
                />
              ))}
              <path d={truthPath} fill="none" stroke="#4aaa80" strokeWidth="2.4" strokeDasharray="5 4" />
              <path d={decomposition.avgPath} fill="none" stroke="#d4904a" strokeWidth="2.5" />
            </g>

            <text x={PAD.left + 8} y={PAD.top + 13} fontSize="9.5" fontWeight="600" fill="#4aaa80">
              Dashed green: True relationship
            </text>
            <text x={PAD.left + 8} y={PAD.top + 26} fontSize="9.5" fontWeight="600" fill="#d4904a">
              Solid amber: Average of trained models
            </text>
          </svg>
        </div>

        {/* Right: Dartboard + numeric breakdown */}
        <div className="flex flex-col items-center justify-between rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 md:col-span-5">
          <svg
            viewBox="0 0 190 190"
            className="h-40 w-40 select-none"
            aria-label="Dartboard metaphor illustrating bias and variance"
          >
            {[74, 52, 30, 12].map((r, i) => (
              <circle
                key={r}
                cx={95}
                cy={95}
                r={r}
                fill={i === 3 ? '#4aaa80' : 'none'}
                fillOpacity={i === 3 ? 0.25 : 0}
                stroke={i === 3 ? '#4aaa80' : 'var(--color-border)'}
                strokeWidth={i === 3 ? 2 : 1.2}
              />
            ))}
            {darts.map((pt, idx) => (
              <circle
                key={idx}
                cx={pt.x}
                cy={pt.y}
                r={4.2}
                fill={preset === 'variance' ? '#c45c5c' : preset === 'bias' ? '#d4904a' : 'var(--color-accent)'}
                stroke="var(--color-bg)"
                strokeWidth="1.4"
              />
            ))}
          </svg>

          <div className="w-full space-y-2 text-xs">
            <div className="flex items-center justify-between font-mono">
              <span className="text-[var(--color-text-muted)]">Bias² (off-center)</span>
              <strong className="text-[#d4904a]">{decomposition.biasSq}</strong>
            </div>
            <div className="flex items-center justify-between font-mono">
              <span className="text-[var(--color-text-muted)]">Variance (spread)</span>
              <strong className="text-[var(--color-domain-6)]">{decomposition.variance}</strong>
            </div>
            <div className="flex items-center justify-between font-mono">
              <span className="text-[var(--color-text-muted)]">Irreducible Noise</span>
              <strong className="text-[var(--color-text-subtle)]">{decomposition.noise}</strong>
            </div>
          </div>
        </div>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={shownCount >= 10}
            onClick={() => setShownCount((c) => Math.min(10, c + 1))}
            className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)] disabled:opacity-45"
          >
            + Draw 1 More Sample ({shownCount}/10)
          </button>
          <button
            type="button"
            onClick={() => setShownCount(10)}
            className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
          >
            Show All 10 Samples
          </button>
          <button
            type="button"
            onClick={() => setShownCount(1)}
            className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1.5 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
          >
            Reset to 1
          </button>
        </div>

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
