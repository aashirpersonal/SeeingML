import { useId, useMemo, useState } from 'react';
import { normalCdf, normalPdf } from '@lib/utils/probDistributions';

const W = 680;
const H = 252;
const PAD = { top: 28, right: 24, bottom: 48, left: 48 };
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

  const { fullPath, lateAreaPath, bandPath, bLoClamped, bHiClamped } = useMemo(() => {
    const pts: string[] = [];
    const latePts: string[] = [];
    const bandPts: string[] = [];
    const steps = 120;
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

    return {
      fullPath: pts.join(' '),
      lateAreaPath: lateArea,
      bandPath: bandArea,
      bLoClamped: Math.max(X_MIN, bLo),
      bHiClamped: Math.min(X_MAX, bHi),
    };
  }, [mean, sd, cutoff, band]);

  const lateProbPct = Number(((1 - normalCdf(cutoff, mean, sd)) * 100).toFixed(1));
  const bandLabel = band === 1 ? '68%' : band === 2 ? '95%' : band === 3 ? '99.7%' : 'Off';
  const bandLow = Math.max(0, mean - band * sd);
  const bandHigh = mean + band * sd;

  const riskNote =
    lateProbPct >= 50
      ? 'More than half of mornings miss the cutoff: you would need to leave earlier!'
      : lateProbPct >= 20
        ? 'High late-arrival risk: widening the spread pushes a large slice past your cutoff.'
        : lateProbPct >= 5
          ? 'Noticeable tail risk: most mornings are fine, but occasional slow days make you late.'
          : 'Comfortable buffer: almost all mornings finish well before your meeting cutoff.';

  const badgeX = Math.min(W - 156, Math.max(PAD.left + 4, sx(cutoff) - 72));
  const badgeCenterX = badgeX + 74;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Normal Bell Curve (London Commute Times)
          </span>
        </div>

        <div
          className="flex flex-wrap items-center gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Highlight 68-95-99.7 rule band"
        >
          {[
            { v: 1 as const, label: '±1 SD (68%)' },
            { v: 2 as const, label: '±2 SD (95%)' },
            { v: 3 as const, label: '±3 SD (99.7%)' },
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

      {/* Guided prompt + legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2 text-xs text-[var(--color-text-muted)] sm:px-5">
        <span>
          {band === 0 ? (
            <>
              Try clicking <strong className="text-[var(--color-text)]">±1 SD (68%)</strong> or sliding{' '}
              <strong className="text-[var(--color-text)]">Spread (1 SD)</strong> wider to watch your late-arrival risk
              grow!
            </>
          ) : (
            <>
              Try clicking <strong className="text-[var(--color-text)]">±2 SD (95%)</strong> or{' '}
              <strong className="text-[var(--color-text)]">±3 SD (99.7%)</strong>, or sliding{' '}
              <strong className="text-[var(--color-text)]">Spread (1 SD)</strong> wider to watch your late-arrival risk
              grow!
            </>
          )}
        </span>

        <div className="flex flex-wrap items-center gap-3 text-[11px]">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-xs"
              style={{ backgroundColor: 'var(--color-accent)', opacity: 0.55 }}
              aria-hidden="true"
            />
            <span>{band > 0 ? `±${band} SD (${bandLabel})` : 'Band hidden'}</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-xs"
              style={{ backgroundColor: 'var(--color-domain-6)', opacity: 0.7 }}
              aria-hidden="true"
            />
            <span>Late tail (&gt; {cutoff}m)</span>
          </span>
        </div>
      </div>

      {/* SVG */}
      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Interactive Normal bell curve of commuter journey times with 68-95-99.7 bands and late-arrival probability"
        >
          {/* Y axis & rotated label */}
          <line
            x1={PAD.left}
            x2={PAD.left}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-border-subtle)"
          />
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Likelihood
          </text>

          {/* Baseline */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={PAD.top + PH}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
          />

          {/* X ticks */}
          {[0, 10, 20, 30, 40, 50, 60].map((m) => (
            <g key={m}>
              <line
                x1={sx(m)}
                x2={sx(m)}
                y1={PAD.top}
                y2={PAD.top + PH}
                stroke="var(--color-border-subtle)"
              />
              <text
                x={sx(m)}
                y={H - 22}
                textAnchor="middle"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {m}m
              </text>
            </g>
          ))}
          <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Morning Commute Duration (Minutes)
          </text>

          {/* Empirical rule band */}
          {bandPath && <path d={bandPath} fill="var(--color-accent)" fillOpacity={0.22} />}

          {/* Subtle band boundary ticks */}
          {band > 0 && (
            <g>
              <line
                x1={sx(bLoClamped)}
                x2={sx(bLoClamped)}
                y1={PAD.top + PH - 6}
                y2={PAD.top + PH + 4}
                stroke="var(--color-accent)"
                strokeWidth="2"
              />
              <line
                x1={sx(bHiClamped)}
                x2={sx(bHiClamped)}
                y1={PAD.top + PH - 6}
                y2={PAD.top + PH + 4}
                stroke="var(--color-accent)"
                strokeWidth="2"
              />
            </g>
          )}

          {/* Late arrival shaded tail */}
          {lateAreaPath && <path d={lateAreaPath} fill="var(--color-domain-6)" fillOpacity={0.35} />}

          {/* Main bell curve */}
          <path d={fullPath} fill="none" stroke="var(--color-accent)" strokeWidth="3" />

          {/* Mean vertical line */}
          <line
            x1={sx(mean)}
            x2={sx(mean)}
            y1={PAD.top + 8}
            y2={PAD.top + PH}
            stroke="var(--color-accent)"
            strokeDasharray="4 4"
            strokeWidth="1.6"
          />
          <text
            x={sx(mean)}
            y={PAD.top + PH - 8}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            fill="var(--color-accent-text)"
          >
            Avg {mean}m
          </text>

          {/* Cutoff vertical bar & high-contrast badge */}
          <line
            x1={sx(cutoff)}
            x2={sx(cutoff)}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-domain-6)"
            strokeWidth="2.4"
          />
          <rect
            x={badgeX}
            y={PAD.top + 2}
            width={148}
            height={24}
            rx={6}
            fill="var(--color-bg-elevated)"
            stroke="var(--color-domain-6)"
            strokeWidth="1.6"
          />
          <circle cx={badgeX + 12} cy={PAD.top + 14} r={3.5} fill="var(--color-domain-6)" />
          <text
            x={badgeCenterX + 4}
            y={PAD.top + 18}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-text)"
          >
            &gt; {cutoff}m: {lateProbPct}% chance
          </text>
        </svg>
      </div>

      {/* Sliders */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={meanId} className="font-medium text-[var(--color-text)]">
                Average Time (Mean)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{mean} min (μ)</span>
            </div>
            <input
              id={meanId}
              type="range"
              min={15}
              max={50}
              step={1}
              value={mean}
              onChange={(e) => setMean(Number(e.target.value))}
              className="w-full cursor-pointer"
              style={{ accentColor: 'var(--color-accent)' }}
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={sdId} className="font-medium text-[var(--color-text)]">
                Spread (1 SD)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{sd} min (σ)</span>
            </div>
            <input
              id={sdId}
              type="range"
              min={3}
              max={12}
              step={1}
              value={sd}
              onChange={(e) => setSd(Number(e.target.value))}
              className="w-full cursor-pointer"
              style={{ accentColor: 'var(--color-accent)' }}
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
              className="w-full cursor-pointer"
              style={{ accentColor: 'var(--color-domain-6)' }}
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {band > 0 && (
            <span>
              About <strong className="text-[var(--color-text)]">{bandLabel}</strong> of your commutes fall between{' '}
              <strong className="text-[var(--color-text)]">
                {bandLow} and {bandHigh} minutes
              </strong>{' '}
              (±{band} SD, or μ ± {band}σ).{' '}
            </span>
          )}
          <span>
            There is a <strong className="text-[var(--color-text)]">{lateProbPct}%</strong> chance a random morning
            takes longer than {cutoff} minutes. {riskNote}
          </span>
        </div>
      </div>
    </div>
  );
}
