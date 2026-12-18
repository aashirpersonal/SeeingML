import { useMemo, useState } from 'react';

const W = 680;
const H = 276;
const CX = W / 2;
const CY = 144;
const MAX_STEPS = 16;

export function GradientBowlScalingLab() {
  const [mode, setMode] = useState(0);
  const scaled = mode > 0;
  const correlated = mode === 2;
  const [stepCount, setStepCount] = useState(4);

  // Negative cross term in screen coordinates because the SVG vertical axis points down.
  // In weight coordinates the standardized Hessian has r = 0.99 and eigenvalues 0.01, 1.99.
  const trail = useMemo(() => {
    const a = scaled ? 1 : 0.095;
    const b = scaled ? 1 : 2;
    const cross = correlated ? -0.99 : 0;
    const lr = 0.9;
    let x = -90;
    let y = -22;
    const pts: Array<{ x: number; y: number }> = [{ x, y }];
    for (let i = 0; i < MAX_STEPS; i++) {
      const gx = a * x + cross * y;
      const gy = b * y + cross * x;
      x -= lr * gx;
      y -= lr * gy;
      pts.push({ x: Number(x.toFixed(1)), y: Number(y.toFixed(1)) });
    }
    return pts;
  }, [scaled, correlated]);

  const visible = trail.slice(0, Math.min(trail.length, stepCount + 1));
  const start = visible[0];
  const last = visible[visible.length - 1];
  const distToOpt = Math.round(Math.hypot(last.x, last.y));
  const reachedBottom = distToOpt <= 1;

  const pathD = visible
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${(CX + p.x).toFixed(1)},${(CY + p.y).toFixed(1)}`)
    .join(' ');

  const reaction = stepCount === 0
    ? 'All three runs start at the same offset from the minimum. Where will one update take the point?'
    : correlated
      ? 'Both columns have unit spread but almost duplicate each other. The shallow direction slows progress. The ratio of steepest to shallowest curvature is 199.'
      : scaled
        ? 'These columns have equal spread and zero correlation. The circular contours make each update point directly at the minimum.'
        : 'Unequal scales give this quadratic a narrow valley. The point oscillates along one axis while its other coordinate changes slowly.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: scaled ? 'var(--color-domain-4)' : 'var(--color-domain-5)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            One learning rate, three loss surfaces
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose the input scales and correlation"
        >
          {['Unscaled', 'Scaled', 'Scaled and correlated'].map((label,i)=>(
            <button type="button" key={label} aria-pressed={mode===i} onClick={()=>setMode(i)}
              className="min-h-10 cursor-pointer rounded-md px-3 py-1 text-xs font-medium aria-pressed:bg-[var(--color-accent)]/15 aria-pressed:text-[var(--color-accent-text)]">
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Guided prompt */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)]/60 px-5 py-2 text-xs text-[var(--color-text-muted)]">
        These illustrative quadratic losses share the same starting point and learning rate of 0.9. Compare their paths at the same step.
      </div>

      {/* SVG Contour Plot */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Quadratic loss at step ${stepCount}. Distance remaining in plot units is about ${distToOpt}.`}
        >
          {/* Mistake Bowl Contours (true circles rx === ry when scaled!) */}
          {[1, 2, 3, 4].map((ring) => (
            <ellipse
              key={ring}
              cx={CX}
              cy={CY}
              rx={ring * 28}
              transform={correlated ? `rotate(45 ${CX} ${CY})` : undefined}
              ry={ring * 28 * (correlated ? Math.sqrt(1/199) : scaled ? 1 : Math.sqrt(0.095/2))}
              fill="none"
              stroke="var(--color-border)"
              strokeWidth="1.25"
              opacity={0.8}
              className="motion-safe:transition-all motion-safe:duration-300"
            />
          ))}

          {/* Target Lowest Error */}
          <circle cx={CX} cy={CY} r={6} fill="var(--color-domain-4)" />
          <text
            x={CX + 10}
            y={CY + 4}
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            Lowest Error
          </text>

          {/* Gradient descent path */}
          <path
            d={pathD}
            fill="none"
            stroke={scaled ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
            strokeWidth="2.5"
            strokeLinejoin="round"
          />

          {/* Step markers */}
          {visible.map((p, idx) => (
            <circle
              key={idx}
              cx={Number((CX + p.x).toFixed(1))}
              cy={Number((CY + p.y).toFixed(1))}
              r={idx === visible.length - 1 ? 5.8 : idx === 0 ? 4.8 : 3.2}
              fill={
                idx === 0
                  ? 'var(--color-domain-5)'
                  : scaled
                    ? 'var(--color-domain-4)'
                    : 'var(--color-domain-6)'
              }
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
          ))}

          {/* Start label */}
          <text
            x={Number((CX + start.x).toFixed(1))}
            y={Number((CY + start.y - 12).toFixed(1))}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-5)"
          >
            Start
          </text>

          {/* Top status title & subtle axis labels */}
          <text x={16} y={22} fontSize="11" fontWeight="600" fill="var(--color-text-muted)">
            {correlated ? 'Unit spread, correlation 0.99' : scaled ? 'Unit spread, correlation 0' : 'Unequal spread, correlation 0'}
          </text>
          <text x={W - 14} y={H - 10} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            Weight 1 (horizontal) and weight 2 (vertical)
          </text>
        </svg>
      </div>

      {/* Controls + Reactive Takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setStepCount((s) => (s >= MAX_STEPS ? 1 : s + 1))}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)]"
            >
              Take 1 Step ({stepCount}/{MAX_STEPS})
            </button>
            <button
              type="button"
              onClick={() => setStepCount(MAX_STEPS)}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
            >
              Show All {MAX_STEPS} Steps
            </button>
            <button
              type="button"
              onClick={() => setStepCount(0)}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1.5 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
            >
              Reset
            </button>
          </div>

          <span className="font-mono text-xs text-[var(--color-text-muted)]">
            Distance to minimum ·{' '}
            <strong
              className={
                reachedBottom || distToOpt <= 6
                  ? 'text-[var(--color-domain-4)]'
                  : 'text-[var(--color-domain-6)]'
              }
            >
              {reachedBottom ? 'Within 1.5 units' : distToOpt}
            </strong>
          </span>
        </div>

        {/* Tactile step slider */}
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <label
            htmlFor="gradient-bowl-steps-slider"
            className="text-xs font-medium text-[var(--color-text-muted)]"
          >
            Roll forward step by step:
          </label>
          <input
            id="gradient-bowl-steps-slider"
            type="range"
            min={0}
            max={MAX_STEPS}
            step={1}
            value={stepCount}
            onChange={(e) => setStepCount(Number(e.target.value))}
            className="h-2 min-w-[160px] flex-1 cursor-pointer accent-[var(--color-accent)]"
          />
          <span className="font-mono text-xs text-[var(--color-text)]">
            {stepCount} / {MAX_STEPS}
          </span>
        </div>

        {/* Reactive plain-English takeaway */}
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
