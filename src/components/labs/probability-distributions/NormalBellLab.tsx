import { useId, useMemo, useState } from 'react';
import { normalCdf, normalPdf } from '@lib/utils/probDistributions';

const W = 680;
const H = 240;
const PAD = { top: 24, right: 24, bottom: 44, left: 32 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const X_MIN = 0;
const X_MAX = 65;

export function NormalBellLab() {
  const [mean, setMean] = useState(32);
  const [sd, setSd] = useState(6);
  const [cutoff, setCutoff] = useState(40);
  const [band, setBand] = useState<0 | 1 | 2 | 3>(1);

  const meanId = useId();
  const sdId = useId();
  const cutId = useId();

  const sx = (x: number) => Number((PAD.left + ((x - X_MIN) / (X_MAX - X_MIN)) * PW).toFixed(1));
  const maxY = normalPdf(mean, mean, 3) * 1.08;
  const sy = (d: number) => Number((PAD.top + (1 - Math.min(1, d / maxY)) * PH).toFixed(1));

  const { fullPath, lateAreaPath, bandPath } = useMemo(() => {
    const pts: string[] = [];
    const latePts: string[] = [];
    const bandPts: string[] = [];
    const steps = 110;
    const baseY = (PAD.top + PH).toFixed(1);

    const bLo = mean - band * sd;
    const bHi = mean + band * sd;

    for (let i = 0; i <= steps; i++) {
      const x = X_MIN + (i / steps) * (X_MAX - X_MIN);
      const y = sy(normalPdf(x, mean, sd));
      const xp = sx(x);
      pts.push(`${i === 0 ? 'M' : 'L'} ${xp},${y}`);
      if (x >= cutoff) {
        latePts.push(`${latePts.length === 0 ? `M ${xp},${baseY} L` : 'L'} ${xp},${y}`);
      }
      if (band > 0 && x >= bLo && x <= bHi) {
        bandPts.push(`${bandPts.length === 0 ? `M ${xp},${baseY} L` : 'L'} ${xp},${y}`);
      }
    }

    const lateArea = latePts.length > 1 ? `${latePts.join(' ')} L ${sx(X_MAX)},${baseY} Z` : '';
    const bandArea =
      bandPts.length > 1
        ? `${bandPts.join(' ')} L ${sx(Math.min(X_MAX, bHi))},${baseY} Z`
        : '';

    return { fullPath: pts.join(' '), lateAreaPath: lateArea, bandPath: bandArea };
  }, [mean, sd, cutoff, band]);

  const lateProbPct = Number(((1 - normalCdf(cutoff, mean, sd)) * 100).toFixed(1));
  const bandLabel = band === 1 ? '68%' : band === 2 ? '95%' : band === 3 ? '99.7%' : 'Off';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Normal Bell Curve (London Commute Times)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Highlight empirical rule band">
          {[
            { v: 1 as const, label: '±1σ (68%)' },
            { v: 2 as const, label: '±2σ (95%)' },
            { v: 3 as const, label: '±3σ (99.7%)' },
            { v: 0 as const, label: 'Hide Band' },
          ].map((opt) => (
            <button
              key={opt.v}
              type="button"
              aria-pressed={band === opt.v}
              onClick={() => setBand(opt.v)}
              className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                band === opt.v
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Interactive Normal bell curve of commuter journey times with empirical rule bands and late-arrival probability"
        >
          {/* Baseline */}
          <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />

          {/* X ticks */}
          {[0, 10, 20, 30, 40, 50, 60].map((m) => (
            <g key={m}>
              <line x1={sx(m)} x2={sx(m)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={sx(m)} y={H - 20} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {m}m
              </text>
            </g>
          ))}
          <text x={W / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Morning Commute Duration (Minutes)
          </text>

          {/* Empirical rule band */}
          {bandPath && <path d={bandPath} fill="var(--color-accent)" fillOpacity={0.22} />}

          {/* Late arrival shaded tail */}
          {lateAreaPath && <path d={lateAreaPath} fill="#c45c5c" fillOpacity={0.35} />}

          {/* Main bell curve */}
          <path d={fullPath} fill="none" stroke="var(--color-accent)" strokeWidth="3" />

          {/* Mean vertical line */}
          <line x1={sx(mean)} x2={sx(mean)} y1={PAD.top + 8} y2={PAD.top + PH} stroke="var(--color-accent)" strokeDasharray="4 4" strokeWidth="1.6" />

          {/* Cutoff vertical bar */}
          <line x1={sx(cutoff)} x2={sx(cutoff)} y1={PAD.top} y2={PAD.top + PH} stroke="#c45c5c" strokeWidth="2.4" />
          <rect x={Math.min(W - 150, Math.max(12, sx(cutoff) - 68))} y={PAD.top + 2} width={136} height={24} rx={6} fill="#c45c5c" />
          <text
            x={Math.min(W - 82, Math.max(80, sx(cutoff)))}
            y={PAD.top + 18}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fill="#ffffff"
          >
            &gt; {cutoff}m: {lateProbPct}% chance
          </text>
        </svg>
      </div>

      {/* Sliders */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={meanId} className="font-medium text-[var(--color-text)]">
                Average Time (μ)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{mean} min</span>
            </div>
            <input
              id={meanId}
              type="range"
              min={15}
              max={50}
              step={1}
              value={mean}
              onChange={(e) => setMean(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={sdId} className="font-medium text-[var(--color-text)]">
                Spread (σ)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{sd} min</span>
            </div>
            <input
              id={sdId}
              type="range"
              min={3}
              max={12}
              step={1}
              value={sd}
              onChange={(e) => setSd(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={cutId} className="font-medium text-[var(--color-text)]">
                Late-for-Meeting Cutoff
              </label>
              <span className="font-mono text-[var(--color-domain-6)]">{cutoff} min</span>
            </div>
            <input
              id={cutId}
              type="range"
              min={10}
              max={60}
              step={1}
              value={cutoff}
              onChange={(e) => setCutoff(Number(e.target.value))}
              className="w-full accent-[#c45c5c]"
            />
          </div>
        </div>

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {band > 0
            ? `About ${bandLabel} of your commutes fall inside ${Math.max(0, mean - band * sd)} to ${mean + band * sd} minutes (μ ± ${band}σ). `
            : ''}
          There is a <strong>{lateProbPct}%</strong> chance a random morning takes longer than {cutoff} minutes.
        </p>
      </div>
    </div>
  );
}
