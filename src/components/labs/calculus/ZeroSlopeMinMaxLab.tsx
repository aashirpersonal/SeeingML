import { useId, useState } from 'react';

const W = 680;
const H = 240;
const PAD_L = 48;
const PAD_R = 48;
const PAD_T = 26;
const PAD_B = 30;

const X_MIN = -2.8;
const X_MAX = 2.8;
const Y_MIN = -0.8;
const Y_MAX = 0.8;

// Exact smooth curve with ALL THREE zero-slope points:
// f(x) = 0.12 * (x^5 / 5 - 4 * x^3 / 3)
// f'(x) = 0.12 * x^2 * (x^2 - 4)  -> zero at x = -2 (Peak), x = 0 (Saddle), x = +2 (Valley)
const curveF = (x: number) => 0.12 * (Math.pow(x, 5) / 5 - (4 * Math.pow(x, 3)) / 3);
const curveDf = (x: number) => 0.12 * x * x * (x * x - 4);

export function ZeroSlopeMinMaxLab() {
  const [xInt, setXInt] = useState(12); // x = 1.2 (rolling downhill toward valley!)
  const xId = useId();

  const x = xInt / 10;
  const y = curveF(x);
  const slope = curveDf(x);

  const sx = (xv: number) =>
    Number((PAD_L + ((xv - X_MIN) / (X_MAX - X_MIN)) * (W - PAD_L - PAD_R)).toFixed(1));
  const sy = (yv: number) =>
    Number((H - PAD_B - ((yv - Y_MIN) / (Y_MAX - Y_MIN)) * (H - PAD_T - PAD_B)).toFixed(1));

  const pts = Array.from({ length: 85 }, (_, i) => {
    const xv = X_MIN + (i / 84) * (X_MAX - X_MIN);
    return `${sx(xv)},${sy(curveF(xv))}`;
  }).join(' ');

  const isValley = Math.abs(x - 2.0) < 0.05;
  const isPeak = Math.abs(x + 2.0) < 0.05;
  const isSaddle = Math.abs(x) < 0.05;

  const badge = isValley
    ? { text: 'VALLEY MINIMUM (Slope = 0.00!)', color: '#4aaa80' }
    : isPeak
      ? { text: 'HILLTOP MAXIMUM (Slope = 0.00!)', color: '#e06c60' }
      : isSaddle
        ? { text: 'FLAT SADDLE SHELF (Slope = 0.00!)', color: '#d99b38' }
        : {
            text: `Slope f'(x) = ${slope >= 0 ? '+' : ''}${slope.toFixed(2)}`,
            color: '#4aadbd',
          };

  const tanL = { x: x - 0.55, y: y + slope * -0.55 };
  const tanR = { x: x + 0.55, y: y + slope * 0.55 };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Where Slope = 0 (Peak, Flat Saddle &amp; Valley Floor)
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
          style={{ backgroundColor: `${badge.color}20`, color: badge.color }}
        >
          {badge.text}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2">
          {[
            { label: 'Hilltop Peak (x = -2.0)', val: -20 },
            { label: 'Saddle Shelf (x = 0.0)', val: 0 },
            { label: 'Valley Floor (x = +2.0)', val: 20 },
          ].map((btn) => (
            <button
              key={btn.label}
              type="button"
              onClick={() => setXInt(btn.val)}
              className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                xInt === btn.val
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {btn.label}
            </button>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Loss curve with hilltop at -2, saddle shelf at 0, and valley minimum at +2; marker at x = ${x.toFixed(1)} with slope ${slope.toFixed(2)}`}
        >
          {/* Baseline */}
          <line x1={PAD_L} x2={W - PAD_R} y1={sy(0)} y2={sy(0)} stroke="var(--color-border-subtle)" strokeWidth="1" />

          {/* Stationary point markers */}
          <circle cx={sx(-2)} cy={sy(curveF(-2))} r={4} fill="#e06c60" fillOpacity={0.5} />
          <text x={sx(-2)} y={Number((sy(curveF(-2)) - 12).toFixed(1))} textAnchor="middle" fontSize="10" fontWeight="600" fill="#e06c60">
            Peak (0.0)
          </text>

          <circle cx={sx(0)} cy={sy(0)} r={4} fill="#d99b38" fillOpacity={0.6} />
          <text x={sx(0)} y={Number((sy(0) - 12).toFixed(1))} textAnchor="middle" fontSize="10" fontWeight="600" fill="#d99b38">
            Saddle (0.0)
          </text>

          <circle cx={sx(2)} cy={sy(curveF(2))} r={4} fill="#4aaa80" fillOpacity={0.6} />
          <text x={sx(2)} y={Number((sy(curveF(2)) + 18).toFixed(1))} textAnchor="middle" fontSize="10" fontWeight="600" fill="#4aaa80">
            Valley Min (0.0)
          </text>

          {/* Curve */}
          <polyline points={pts} fill="none" stroke="var(--color-text)" strokeWidth="2.5" strokeOpacity={0.85} />

          {/* Live tangent balance beam */}
          <line
            x1={sx(tanL.x)}
            y1={sy(tanL.y)}
            x2={sx(tanR.x)}
            y2={sy(tanR.y)}
            stroke={badge.color}
            strokeWidth="3.2"
            strokeLinecap="round"
          />

          {/* Ball */}
          <circle cx={sx(x)} cy={sy(y)} r={7} fill={badge.color} stroke="var(--color-bg)" strokeWidth="2" />
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="text-xs">
          <div className="mb-1 flex justify-between">
            <label htmlFor={xId} className="font-medium text-[var(--color-text)]">Slide Weight w Across the Loss Curve</label>
            <span className="font-mono text-[var(--color-accent-text)]">w = {x.toFixed(1)}</span>
          </div>
          <input id={xId} type="range" min={-26} max={26} step={2} value={xInt} onChange={(e) => setXInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isValley ? (
            <>
              <strong>Valley Floor (w = +2.0):</strong> The tangent bar goes perfectly flat (slope = 0.00), and the bowl curves <strong>upward (f&apos;&apos; &gt; 0)</strong>, confirming a true minimum!
            </>
          ) : isPeak ? (
            <>
              <strong>Hilltop Peak (w = -2.0):</strong> Slope is ALSO 0.00 here, yet the curve bends <strong>downward (f&apos;&apos; &lt; 0)</strong>: that is a maximum, not a minimum!
            </>
          ) : isSaddle ? (
            <>
              <strong>Flat Saddle Shelf (w = 0.0):</strong> Slope hits 0.00 even though lower loss lies just to the right! In huge neural networks, flat saddle plateaus slow down plain SGD (which is why Momentum &amp; Adam help!).
            </>
          ) : (
            <>
              At <strong>w = {x.toFixed(1)}</strong>, slope is <strong>{slope >= 0 ? '+' : ''}{slope.toFixed(2)}</strong>. Walking in the <strong>opposite sign (-slope)</strong> pushes w {slope < 0 ? 'right (+)' : 'left (-)'} straight downhill!
            </>
          )}
        </p>
      </div>
    </div>
  );
}
