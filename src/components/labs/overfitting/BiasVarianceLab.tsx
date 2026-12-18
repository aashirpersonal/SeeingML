import { useId, useMemo, useState } from 'react';
import {
  fitPolyRidge,
  generateSampleDatasets,
  predictPoly,
  trueCoffeeDemand,
} from '@lib/utils/overfitting';

const W = 408;
const H = 256;
const PAD = { top: 18, right: 16, bottom: 42, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const X_MIN = 6;
const X_MAX = 34;
const Y_MIN = 10;
const Y_MAX = 205;

export function BiasVarianceLab() {
  const [preset, setPreset] = useState<'bias' | 'balanced' | 'variance'>('bias');
  const [shownCount, setShownCount] = useState(5);
  const clipId = useId();

  const samples = useMemo(() => generateSampleDatasets(10), []);
  const degree = preset === 'bias' ? 1 : preset === 'balanced' ? 3 : 9;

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

  // Average prediction curve across all 10 samples + Bias^2 and Variance across interior evaluation grid
  const decomposition = useMemo(() => {
    const evalTemps = [9, 13, 17, 21, 25, 29, 31];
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

    const biasSq = Math.round(biasSqSum / evalTemps.length);
    const variance = Math.round(varSum / evalTemps.length);
    const noise = 54;

    return {
      biasSq,
      variance,
      noise,
      total: biasSq + variance + noise,
      avgPath,
    };
  }, [ensembleWeights, gridTemps]);

  const truthPath = useMemo(
    () =>
      gridTemps
        .map(
          (t, i) =>
            `${i === 0 ? 'M' : 'L'} ${sx(t).toFixed(1)},${sy(trueCoffeeDemand(t)).toFixed(1)}`,
        )
        .join(' '),
    [gridTemps],
  );

  // Dartboard coordinates (cx=95, cy=95) visualizing bias vs variance directly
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

  const maxTotalBar = 190;
  const biasPct = Math.min(100, (decomposition.biasSq / maxTotalBar) * 100);
  const varPct = Math.min(100 - biasPct, (decomposition.variance / maxTotalBar) * 100);
  const noisePct = Math.min(100 - biasPct - varPct, (decomposition.noise / maxTotalBar) * 100);

  const sampleColor = preset === 'variance' ? 'var(--color-domain-6)' : 'var(--color-accent)';
  const dartColor =
    preset === 'variance'
      ? 'var(--color-domain-6)'
      : preset === 'bias'
        ? 'var(--color-domain-5)'
        : 'var(--color-accent)';

  const reaction = (() => {
    if (shownCount === 1) {
      return `Showing just 1 sample makes it hard to see how much predictions wobble. Click "+ Draw 1 More Sample" or "Show All 10 Samples" to retrain this Degree-${degree} model on fresh 11-day sets and watch the darts appear.`;
    }
    if (preset === 'bias') {
      return `Too Stiff (Degree 1): High Bias (${decomposition.biasSq}) and Low Variance (${decomposition.variance}), giving Total Error = ${decomposition.total}. All ${shownCount} trained lines agree closely, yet every single one stubbornly misses the summer bend, clustering darts off-center from the bullseye.`;
    }
    if (preset === 'balanced') {
      return `Just Right (Degree 3): Low Bias (${decomposition.biasSq}) AND Low Variance (${decomposition.variance}) drop Total Error all the way down to ${decomposition.total}! All ${shownCount} curves hug the true green pattern and land darts tightly around the bullseye.`;
    }
    return `Too Jumpy (Degree 9): Low Bias (${decomposition.biasSq}) but huge Variance (${decomposition.variance}), pushing Total Error back up to ${decomposition.total}! Across ${shownCount} different 11-day samples, individual rollercoaster curves swing wildly and spray darts across the entire board.`;
  })();

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: The Bias-Variance Tradeoff (10 Fresh Samples)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose model complexity preset"
        >
          {[
            { id: 'bias' as const, label: 'Too Stiff (Deg 1)' },
            { id: 'balanced' as const, label: 'Just Right (Deg 3)' },
            { id: 'variance' as const, label: 'Too Jumpy (Deg 9)' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={preset === opt.id}
              onClick={() => setPreset(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                preset === opt.id
                  ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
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
          {/* Clean non-overlapping legend */}
          <div className="mb-2 flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[11px] text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
                aria-hidden="true"
              />
              <strong className="font-medium text-[var(--color-text)]">True Pattern</strong>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-domain-5)]"
                aria-hidden="true"
              />
              <strong className="font-medium text-[var(--color-text)]">Average of 10 Models</strong>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-0.5 w-4 rounded-full opacity-55"
                style={{ backgroundColor: sampleColor }}
                aria-hidden="true"
              />
              <span>Individual Samples ({shownCount})</span>
            </span>
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none"
            aria-label="Overlay of models trained on different random samples compared to the true curve"
          >
            <defs>
              <clipPath id={clipId}>
                <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
              </clipPath>
            </defs>

            {[50, 100, 150, 200].map((v) => (
              <g key={v}>
                <line
                  x1={PAD.left}
                  x2={PAD.left + PW}
                  y1={sy(v)}
                  y2={sy(v)}
                  stroke="var(--color-border-subtle)"
                />
                <text
                  x={PAD.left - 8}
                  y={sy(v) + 4}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {v}
                </text>
              </g>
            ))}

            {/* Y-axis label */}
            <text
              x={15}
              y={PAD.top + PH / 2}
              textAnchor="middle"
              fontSize="10"
              fill="var(--color-text-muted)"
              transform={`rotate(-90 15 ${PAD.top + PH / 2})`}
            >
              Cups Sold
            </text>

            {[8, 16, 24, 32].map((t) => (
              <text
                key={t}
                x={sx(t)}
                y={H - 20}
                textAnchor="middle"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {t}°C
              </text>
            ))}
            <text
              x={PAD.left + PW / 2}
              y={H - 4}
              textAnchor="middle"
              fontSize="10"
              fill="var(--color-text-muted)"
            >
              Outside Temperature (°C) · {shownCount} Retrained Models Shown
            </text>

            <g clipPath={`url(#${clipId})`}>
              {samplePaths.map((d, i) => (
                <path
                  key={i}
                  d={d}
                  fill="none"
                  stroke={sampleColor}
                  strokeWidth="1.5"
                  opacity={0.48}
                />
              ))}
              <path
                d={truthPath}
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth="2.4"
                strokeDasharray="5 4"
              />
              <path
                d={decomposition.avgPath}
                fill="none"
                stroke="var(--color-domain-5)"
                strokeWidth="2.5"
              />
            </g>
          </svg>
        </div>

        {/* Right: Dartboard + Additive Breakdown */}
        <div className="flex flex-col items-center justify-between gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 md:col-span-5">
          {/* Explicit Bullseye label */}
          <div className="flex flex-col items-center text-center">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[11px] font-semibold text-[var(--color-domain-4)]">
              <span
                className="inline-block h-2 w-2 rounded-full bg-[var(--color-domain-4)]"
                aria-hidden="true"
              />
              Bullseye = True Pattern
            </div>
            <div className="mt-1 text-[10.5px] text-[var(--color-text-subtle)]">
              Each dart = 1 retrained model ({shownCount}/10 shown)
            </div>
          </div>

          <svg
            viewBox="0 0 190 190"
            className="h-36 w-36 select-none"
            aria-label="Dartboard metaphor where the center bullseye is the true pattern and each dart is a retrained model"
          >
            {[74, 52, 30, 12].map((r, i) => (
              <circle
                key={r}
                cx={95}
                cy={95}
                r={r}
                fill={i === 3 ? 'var(--color-domain-4)' : 'none'}
                fillOpacity={i === 3 ? 0.25 : 0}
                stroke={i === 3 ? 'var(--color-domain-4)' : 'var(--color-border)'}
                strokeWidth={i === 3 ? 2 : 1.2}
              />
            ))}
            {darts.map((pt, idx) => (
              <circle
                key={idx}
                cx={pt.x}
                cy={pt.y}
                r={4.2}
                fill={dartColor}
                stroke="var(--color-bg)"
                strokeWidth="1.4"
              />
            ))}
          </svg>

          {/* Additive Breakdown: Total Error = Bias^2 + Variance + Noise */}
          <div className="w-full space-y-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-xs">
            <div className="text-center text-[11px] font-semibold text-[var(--color-text)]">
              Total Error = Bias<sup>2</sup> + Variance + Noise
            </div>

            <div className="flex flex-wrap items-center justify-center gap-1 font-mono text-xs font-bold">
              <span className="text-[var(--color-text)]">{decomposition.total}</span>
              <span className="text-[var(--color-text-subtle)]">=</span>
              <span className="text-[var(--color-domain-5)]">{decomposition.biasSq}</span>
              <span className="text-[var(--color-text-subtle)]">+</span>
              <span className="text-[var(--color-domain-6)]">{decomposition.variance}</span>
              <span className="text-[var(--color-text-subtle)]">+</span>
              <span className="text-[var(--color-text-subtle)]">{decomposition.noise}</span>
            </div>

            {/* Visual stacked bar showing exact relative size */}
            <div
              className="flex h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)]"
              role="img"
              aria-label={`Total error ${decomposition.total}: Bias squared ${decomposition.biasSq}, Variance ${decomposition.variance}, Noise ${decomposition.noise}`}
            >
              <div
                style={{
                  width: `${biasPct}%`,
                  backgroundColor: 'var(--color-domain-5)',
                }}
              />
              <div
                style={{
                  width: `${varPct}%`,
                  backgroundColor: 'var(--color-domain-6)',
                }}
              />
              <div
                style={{
                  width: `${noisePct}%`,
                  backgroundColor: 'var(--color-text-subtle)',
                  opacity: 0.65,
                }}
              />
            </div>

            <div className="space-y-1 pt-0.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--color-text-muted)]">
                  Bias<sup>2</sup> (Stubborn miss)
                </span>
                <strong className="font-mono text-[var(--color-domain-5)]">
                  {decomposition.biasSq}
                </strong>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--color-text-muted)]">Variance (Jitters)</span>
                <strong className="font-mono text-[var(--color-domain-6)]">
                  {decomposition.variance}
                </strong>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--color-text-muted)]">Noise (Random noise)</span>
                <strong className="font-mono text-[var(--color-text-subtle)]">
                  {decomposition.noise}
                </strong>
              </div>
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
            className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:text-[var(--color-text-subtle)]"
          >
            + Draw 1 More Sample ({shownCount}/10)
          </button>
          <button
            type="button"
            onClick={() => setShownCount(10)}
            className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-[var(--color-bg)] hover:bg-[var(--color-accent-hover)]"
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

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
