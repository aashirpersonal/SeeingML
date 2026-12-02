import { useMemo, useState } from 'react';

const W = 680;
const H = 276;
const CX = W / 2;
const CY = 144;
const MAX_STEPS = 16;

export function GradientBowlScalingLab() {
  const [scaled, setScaled] = useState(false);
  const [stepCount, setStepCount] = useState(4);

  // Exact gradient descent on f(x, y) = 0.5 * (a * x^2 + b * y^2)
  // Unscaled canyon: (a = 0.095, b = 1.0), lr = 1.82 -> dramatic wall-to-wall bouncing!
  // Scaled circular bowl: (a = 1.0, b = 1.0), lr = 0.52 -> straight glide to the bottom!
  const trail = useMemo(() => {
    const a = scaled ? 1.0 : 0.095;
    const b = 1.0;
    const lr = scaled ? 0.52 : 1.82;
    let x = scaled ? -96 : -225;
    let y = scaled ? -56 : -47;
    const pts: Array<{ x: number; y: number }> = [{ x, y }];
    for (let i = 0; i < MAX_STEPS; i++) {
      const gx = a * x;
      const gy = b * y;
      x -= lr * gx;
      y -= lr * gy;
      pts.push({ x: Number(x.toFixed(1)), y: Number(y.toFixed(1)) });
    }
    return pts;
  }, [scaled]);

  const visible = trail.slice(0, Math.min(trail.length, stepCount + 1));
  const start = visible[0];
  const last = visible[visible.length - 1];
  const distToOpt = Math.round(Math.hypot(last.x, last.y));
  const reachedBottom = distToOpt <= 1;

  const pathD = visible
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${(CX + p.x).toFixed(1)},${(CY + p.y).toFixed(1)}`)
    .join(' ');

  const reaction =
    stepCount === 0
      ? 'The ball starts on the outer rim of the mistake bowl. Click "Take 1 Step" or slide forward to watch how the bowl shape guides every update.'
      : !scaled
        ? stepCount < 10
          ? `Step ${stepCount} of ${MAX_STEPS}: Because Salary is thousands of times bigger than Age, the mistake bowl stretches into a narrow canyon. Watch the ball bounce wildly from wall to wall (distance left: ${distToOpt})! Keep stepping or switch to "Scaled (Smooth Bowl)".`
          : `Even after ${stepCount} steps, the unscaled ball is still zigzagging through the steep canyon (distance left: ${distToOpt}). Switch to "Scaled (Smooth Bowl)" to turn this canyon into a smooth circle!`
        : reachedBottom
          ? `Reached Bottom! With fair scales, the mistake bowl is a true circle, so the ball glided straight into the Lowest Error in just a handful of steps with zero wild bouncing.`
          : `Step ${stepCount} of ${MAX_STEPS}: With fair scales, the mistake bowl is a smooth circle! Every single step glides straight toward the Lowest Error (only ${distToOpt} left to go). Take 1 or 2 more steps to reach the bottom!`;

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
            Interactive Lab 3: Why Gradient Descent Zigzags on Unscaled Bowls
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Toggle unscaled canyon versus scaled circular bowl"
        >
          <button
            type="button"
            aria-pressed={!scaled}
            onClick={() => setScaled(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !scaled
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Unscaled (Steep Canyon)
          </button>
          <button
            type="button"
            aria-pressed={scaled}
            onClick={() => setScaled(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scaled
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Scaled (Smooth Bowl)
          </button>
        </div>
      </div>

      {/* Guided prompt */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)]/60 px-5 py-2 text-xs text-[var(--color-text-muted)]">
        Step 1: Click &quot;Take 1 Step&quot; or drag the slider to trace the unscaled zigzag. Step 2: Switch to &quot;Scaled (Smooth Bowl)&quot; to see a circular bowl!
      </div>

      {/* SVG Contour Plot */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Top-down mistake bowl contours comparing gradient descent zigzagging in an unscaled canyon versus gliding straight in a scaled circular bowl"
        >
          {/* Mistake Bowl Contours (true circles rx === ry when scaled!) */}
          {[1, 2, 3, 4].map((ring) => (
            <ellipse
              key={ring}
              cx={CX}
              cy={CY}
              rx={scaled ? ring * 28 : ring * 68}
              ry={scaled ? ring * 28 : ring * 21}
              fill="none"
              stroke="var(--color-border)"
              strokeWidth="1.25"
              opacity={0.8}
              className="transition-all duration-300"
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
            {scaled
              ? 'Circular bowl (equal scales) → direct straight path to bottom'
              : 'Narrow canyon (mismatched scales) → steep walls cause wild bouncing'}
          </text>
          <text x={W - 14} y={H - 10} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            Weight on Age (horizontal) vs. Weight on Salary (vertical)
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
            Distance left to bottom:{' '}
            <strong
              className={
                reachedBottom || distToOpt <= 6
                  ? 'text-[var(--color-domain-4)]'
                  : 'text-[var(--color-domain-6)]'
              }
            >
              {reachedBottom ? 'Reached Bottom!' : distToOpt}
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
