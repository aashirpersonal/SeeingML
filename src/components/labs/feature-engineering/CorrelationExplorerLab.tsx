import { useId, useMemo, useState } from 'react';
import { mulberry32 } from '@lib/utils/dataSplits';

const W = 680;
const H = 225;
const PAD = { top: 24, right: 28, bottom: 38, left: 48 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function CorrelationExplorerLab() {
  const [rPct, setRPct] = useState(85); // -95..95
  const [parabolaTrap, setParabolaTrap] = useState(false);
  const rId = useId();

  const points = useMemo(() => {
    if (parabolaTrap) {
      return Array.from({ length: 33 }, (_, i) => {
        const x = -2 + (i / 32) * 4;
        return { x: Number(x.toFixed(2)), y: Number((x * x - 1.4).toFixed(2)) };
      });
    }
    const r = rPct / 100;
    const rand = mulberry32(314);
    const out: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < 42; i++) {
      // Box-Muller deterministic standard normals
      const u1 = Math.max(1e-5, rand());
      const u2 = rand();
      const u3 = Math.max(1e-5, rand());
      const u4 = rand();
      const z1 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      const z2 = Math.sqrt(-2 * Math.log(u3)) * Math.cos(2 * Math.PI * u4);
      const x = Math.max(-2.6, Math.min(2.6, z1));
      const y = Math.max(-2.6, Math.min(2.6, r * z1 + Math.sqrt(Math.max(0, 1 - r * r)) * z2));
      out.push({ x: Number(x.toFixed(2)), y: Number(y.toFixed(2)) });
    }
    return out;
  }, [rPct, parabolaTrap]);

  const actualR = useMemo(() => {
    if (parabolaTrap) return 0;
    const n = points.length;
    const mx = points.reduce((a, p) => a + p.x, 0) / n;
    const my = points.reduce((a, p) => a + p.y, 0) / n;
    let num = 0;
    let dx2 = 0;
    let dy2 = 0;
    for (const p of points) {
      num += (p.x - mx) * (p.y - my);
      dx2 += (p.x - mx) ** 2;
      dy2 += (p.y - my) ** 2;
    }
    return Number((num / Math.max(1e-6, Math.sqrt(dx2 * dy2))).toFixed(2));
  }, [points, parabolaTrap]);

  const sx = (x: number) => Number((PAD.left + ((x + 2.8) / 5.6) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((2.8 - y) / 5.6) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Correlation Strength &amp; the r = 0.00 Non-Linear Trap
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Pearson r = <strong className="text-[var(--color-text)]">{actualR.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Scatter cloud showing adjustable Pearson correlation versus a curved parabola with zero linear correlation">
          <line x1={PAD.left} x2={PAD.left + PW} y1={sy(0)} y2={sy(0)} stroke="var(--color-border-subtle)" />
          <line x1={sx(0)} x2={sx(0)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />

          {points.map((p, i) => (
            <circle
              key={i}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={5}
              fill={parabolaTrap ? '#c45c5c' : actualR >= 0 ? '#4aaa80' : '#d4904a'}
              fillOpacity={0.85}
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {parabolaTrap
              ? 'Exact U-Shape (y = x²): 100% Predictable, Yet Linear Correlation r = 0.00!'
              : `Simulated Feature X vs. Target Y (Pearson r = ${actualR.toFixed(2)})`}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-[220px] flex-1">
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={rId} className="font-medium text-[var(--color-text)]">
                Target Linear Correlation (r)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{(rPct / 100).toFixed(2)}</span>
            </div>
            <input
              id={rId}
              type="range"
              min={-95}
              max={95}
              step={5}
              value={rPct}
              disabled={parabolaTrap}
              onChange={(e) => setRPct(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)] disabled:opacity-45"
            />
          </div>

          <button
            type="button"
            aria-pressed={parabolaTrap}
            onClick={() => setParabolaTrap((v) => !v)}
            className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              parabolaTrap
                ? 'border-[#c45c5c] bg-[#c45c5c] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
            }`}
          >
            {parabolaTrap ? 'Back to Linear Slider' : 'Show r = 0.00 Curved Trap!'}
          </button>
        </div>

        <p aria-live="polite" className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {parabolaTrap
            ? 'Never drop a column purely because Pearson r is near zero! Pearson only measures straight-line relationships, so a clean U-curve scores r = 0.00 even when X predicts Y with 100% precision.'
            : Math.abs(actualR) >= 0.8
              ? `Strong linear correlation (r = ${actualR.toFixed(2)}). Great when between a feature and target, yet dangerous when between TWO input features (redundant collinear twins)!`
              : `Moderate or weak straight-line correlation (r = ${actualR.toFixed(2)}). Check whether a curve or interaction hides inside before tossing the clue.`}
        </p>
      </div>
    </div>
  );
}
