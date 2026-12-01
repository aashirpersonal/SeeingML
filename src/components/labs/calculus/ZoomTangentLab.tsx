import { useId, useState } from 'react';

const W = 680;
const H = 245;
const PAD_L = 56;
const PAD_R = 36;
const PAD_T = 22;
const PAD_B = 34;

const X_MIN = -2.5;
const X_MAX = 4.5;
const Y_MIN = -0.5;
const Y_MAX = 7.5;

const f = (x: number) => 0.5 * x * x;

export function ZoomTangentLab() {
  const [xInt, setXInt] = useState(10); // x = 1.0
  const [hInt, setHInt] = useState(150); // h = 1.50
  const xId = useId();
  const hId = useId();

  const x0 = xInt / 10;
  const h = hInt / 100;
  const x1 = x0 + h;
  const y0 = f(x0);
  const y1 = f(x1);

  const trueSlope = x0;
  const secantSlope = (y1 - y0) / h;
  const gap = Math.abs(secantSlope - trueSlope);
  const snapped = h <= 0.1;

  const sx = (x: number) =>
    Number((PAD_L + ((x - X_MIN) / (X_MAX - X_MIN)) * (W - PAD_L - PAD_R)).toFixed(1));
  const sy = (y: number) =>
    Number((H - PAD_B - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * (H - PAD_T - PAD_B)).toFixed(1));

  // Smooth curve polyline
  const curvePts = Array.from({ length: 71 }, (_, i) => {
    const xv = X_MIN + (i / 70) * (X_MAX - X_MIN);
    const yv = f(xv);
    return `${sx(xv)},${sy(yv)}`;
  }).join(' ');

  // Tangent line segment around x0
  const tanL = { x: x0 - 1.3, y: y0 + trueSlope * -1.3 };
  const tanR = { x: x0 + 1.8, y: y0 + trueSlope * 1.8 };

  // Extended secant chord
  const secL = { x: x0 - 0.8, y: y0 + secantSlope * -0.8 };
  const secR = { x: x1 + 0.6, y: y1 + secantSlope * 0.6 };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Shrink Δx to Turn a Secant Chord into the Exact Derivative
          </span>
        </div>

        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            snapped
              ? 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
              : 'bg-[var(--color-bg)] text-[var(--color-text-muted)]'
          }`}
        >
          Secant = {secantSlope.toFixed(2)} vs Exact f&apos;(x) = {trueSlope.toFixed(2)}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setHInt(150)}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              hInt === 150
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Wide Step (Δx = 1.50)
          </button>
          <button
            type="button"
            onClick={() => setHInt(50)}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              hInt === 50
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Closer (Δx = 0.50)
          </button>
          <button
            type="button"
            onClick={() => setHInt(5)}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              hInt === 5
                ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Near Limit (Δx = 0.05)
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Parabola f(x) = 0.5x^2 at x = ${x0.toFixed(1)} with secant step h = ${h.toFixed(2)} and exact slope ${trueSlope.toFixed(2)}`}
        >
          {/* Axes */}
          <line x1={PAD_L} x2={W - PAD_R} y1={sy(0)} y2={sy(0)} stroke="var(--color-border)" strokeWidth="1.2" />
          <line x1={sx(0)} x2={sx(0)} y1={PAD_T} y2={H - PAD_B} stroke="var(--color-border)" strokeWidth="1.2" />

          {/* Parabola f(x) = 0.5 x^2 */}
          <polyline points={curvePts} fill="none" stroke="var(--color-text)" strokeWidth="2.4" strokeOpacity={0.85} />

          {/* Exact tangent line (green dashed) */}
          <line
            x1={sx(tanL.x)}
            y1={sy(tanL.y)}
            x2={sx(tanR.x)}
            y2={sy(tanR.y)}
            stroke="#4aaa80"
            strokeWidth="2.4"
            strokeDasharray="6 4"
          />

          {/* Rise / Run triangle */}
          <line x1={sx(x0)} y1={sy(y0)} x2={sx(x1)} y2={sy(y0)} stroke="#4aadbd" strokeWidth="2" strokeDasharray="3 3" />
          <line x1={sx(x1)} y1={sy(y0)} x2={sx(x1)} y2={sy(y1)} stroke="#d97757" strokeWidth="2" strokeDasharray="3 3" />

          {/* Secant chord (coral solid) */}
          <line
            x1={sx(secL.x)}
            y1={sy(secL.y)}
            x2={sx(secR.x)}
            y2={sy(secR.y)}
            stroke="#d97757"
            strokeWidth="2.8"
          />

          {/* Two anchor dots */}
          <circle cx={sx(x0)} cy={sy(y0)} r={6} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={sx(x1)} cy={sy(y1)} r={5.5} fill="#d97757" stroke="var(--color-bg)" strokeWidth="2" />

          {/* Readouts */}
          <text x={24} y={32} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            Curve: f(x) = 0.5·x² at x = {x0.toFixed(1)}
          </text>
          <text x={24} y={49} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#d97757">
            Coral Secant (Δy / Δx): {secantSlope.toFixed(3)} (Δx = {h.toFixed(2)})
          </text>
          <text x={24} y={66} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80">
            Green Exact Tangent f&apos;(x): {trueSlope.toFixed(3)} (gap = {gap.toFixed(3)})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={hId} className="font-medium text-[var(--color-text)]">Step Width Δx (h → 0)</label>
              <span className="font-mono text-[#d97757]">{h.toFixed(2)}</span>
            </div>
            <input id={hId} type="range" min={5} max={200} step={5} value={hInt} onChange={(e) => setHInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={xId} className="font-medium text-[var(--color-text)]">Probe Position (x)</label>
              <span className="font-mono text-[var(--color-domain-4)]">{x0.toFixed(1)}</span>
            </div>
            <input id={xId} type="range" min={-20} max={20} step={5} value={xInt} onChange={(e) => setXInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          A derivative is simply <strong>instantaneous sensitivity</strong>: &ldquo;if I nudge weight x by a tiny Δx, how fast does loss f(x) move?&rdquo; As Δx shrinks toward zero, the coral chord snaps flush onto the green tangent line with exact slope <strong>f&apos;({x0.toFixed(1)}) = {trueSlope.toFixed(2)}</strong>!
        </p>
      </div>
    </div>
  );
}
