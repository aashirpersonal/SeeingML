import { useId, useState } from 'react';

const W = 680;
const H = 268;
const PAD_L = 56;
const PAD_R = 28;
const PAD_T = 22;
const PAD_B = 38;

const X_MIN = -2.6;
const X_MAX = 4.6;
const Y_MIN = -1.2;
const Y_MAX = 9.2;

const f = (x: number) => 0.5 * x * x;

export function ZoomTangentLab() {
  const [xInt, setXInt] = useState(10); // x = 1.0
  const [dxInt, setDxInt] = useState(150); // Δx = 1.50 (starts wide so student triggers the snap)
  const xId = useId();
  const dxId = useId();
  const clipId = useId();

  const x0 = xInt / 10;
  const dx = dxInt / 100;
  const x1 = x0 + dx;
  const y0 = f(x0);
  const y1 = f(x1);
  const dy = y1 - y0;

  const trueSlope = x0;
  const secantSlope = dy / dx;
  const gap = Math.abs(secantSlope - trueSlope);
  const snapped = dx <= 0.1;

  const sx = (x: number) =>
    Number((PAD_L + ((x - X_MIN) / (X_MAX - X_MIN)) * (W - PAD_L - PAD_R)).toFixed(1));
  const sy = (y: number) =>
    Number((H - PAD_B - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * (H - PAD_T - PAD_B)).toFixed(1));

  // Smooth curve polyline
  const curvePts = Array.from({ length: 81 }, (_, i) => {
    const xv = X_MIN + (i / 80) * (X_MAX - X_MIN);
    const yv = f(xv);
    return `${sx(xv)},${sy(yv)}`;
  }).join(' ');

  // Extended exact tangent line around x0 (clipped to plot frame)
  const tanL = { x: x0 - 2.2, y: y0 + trueSlope * -2.2 };
  const tanR = { x: x0 + 2.4, y: y0 + trueSlope * 2.4 };

  // Extended secant line through (x0, y0) and (x1, y1) (clipped to plot frame)
  const secL = { x: x0 - 1.2, y: y0 + secantSlope * -1.2 };
  const secR = { x: x1 + 1.0, y: y1 + secantSlope * 1.0 };

  const x0Px = sx(x0);
  const y0Px = sy(y0);
  const x1Px = sx(x1);
  const y1Px = sy(y1);
  const runMidX = Number(((x0Px + x1Px) / 2).toFixed(1));
  const riseMidY = Number(((y0Px + y1Px) / 2 + 4).toFixed(1));
  const risePx = Math.abs(y1Px - y0Px);
  const riseLabelLeft = x1Px > W - PAD_R - 86;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Shrink Δx to Turn a Secant Line into the Exact Tangent Slope
          </span>
        </div>

        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            snapped
              ? 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
              : 'bg-[var(--color-bg)] text-[var(--color-text-muted)]'
          }`}
        >
          Secant = {secantSlope.toFixed(2)} vs Exact = {trueSlope.toFixed(2)}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap items-center gap-2">
          <button
            type="button"
            aria-pressed={dxInt === 150}
            onClick={() => setDxInt(150)}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              dxInt === 150
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Wide Gap (Δx = 1.50)
          </button>
          <button
            type="button"
            aria-pressed={dxInt === 50}
            onClick={() => setDxInt(50)}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              dxInt === 50
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Closer (Δx = 0.50)
          </button>
          <button
            type="button"
            aria-pressed={dxInt === 5}
            onClick={() => setDxInt(5)}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              dxInt === 5
                ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Near Instant (Δx = 0.05)
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Error curve f(x) = 0.5 x squared at x = ${x0.toFixed(1)} with horizontal gap Δx = ${dx.toFixed(2)}, secant slope ${secantSlope.toFixed(2)}, and exact tangent slope ${trueSlope.toFixed(2)}`}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD_L} y={PAD_T} width={W - PAD_L - PAD_R} height={H - PAD_T - PAD_B} />
            </clipPath>
          </defs>

          {/* Subtle plot frame */}
          <rect
            x={PAD_L}
            y={PAD_T}
            width={W - PAD_L - PAD_R}
            height={H - PAD_T - PAD_B}
            fill="none"
            stroke="var(--color-border-subtle)"
            strokeWidth="1"
          />

          {/* Grid & axes */}
          {[0, 2, 4, 6, 8].map((yv) => (
            <g key={`yt-${yv}`}>
              <line
                x1={PAD_L}
                x2={W - PAD_R}
                y1={sy(yv)}
                y2={sy(yv)}
                stroke="var(--color-border-subtle)"
                strokeWidth={yv === 0 ? '1.3' : '0.8'}
                strokeDasharray={yv === 0 ? undefined : '3 3'}
              />
              <text
                x={PAD_L - 8}
                y={sy(yv) + 3.5}
                textAnchor="end"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {yv}
              </text>
            </g>
          ))}
          {[-2, -1, 0, 1, 2, 3, 4].map((xv) => (
            <g key={`xt-${xv}`}>
              <line
                x1={sx(xv)}
                x2={sx(xv)}
                y1={PAD_T}
                y2={H - PAD_B}
                stroke={xv === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
                strokeWidth={xv === 0 ? '1.2' : '0.6'}
                strokeOpacity={xv === 0 ? 1 : 0.6}
              />
              <text
                x={sx(xv)}
                y={H - PAD_B + 14}
                textAnchor="middle"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {xv}
              </text>
            </g>
          ))}

          {/* Axis labels */}
          <text
            x={Number(((PAD_L + W - PAD_R) / 2).toFixed(1))}
            y={H - 8}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Weight (x)
          </text>
          <text
            x={16}
            y={Number(((PAD_T + H - PAD_B) / 2).toFixed(1))}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${Number(((PAD_T + H - PAD_B) / 2).toFixed(1))})`}
          >
            Error f(x)
          </text>

          {/* Clipped geometry: curve, tangent, triangle, secant */}
          <g clipPath={`url(#${clipId})`}>
            {/* Parabola f(x) = 0.5 x^2 */}
            <polyline
              points={curvePts}
              fill="none"
              stroke="var(--color-text)"
              strokeWidth="2.4"
              strokeOpacity={0.85}
            />

            {/* Exact tangent line (green dashed) */}
            <line
              x1={sx(tanL.x)}
              y1={sy(tanL.y)}
              x2={sx(tanR.x)}
              y2={sy(tanR.y)}
              stroke="var(--color-domain-4)"
              strokeWidth="2.4"
              strokeDasharray="6 4"
            />

            {/* Run (Δx) and Rise (Δy) triangle */}
            <line
              x1={x0Px}
              y1={y0Px}
              x2={x1Px}
              y2={y0Px}
              stroke="var(--color-domain-3)"
              strokeWidth="2.2"
              strokeDasharray="4 3"
            />
            <line
              x1={x1Px}
              y1={y0Px}
              x2={x1Px}
              y2={y1Px}
              stroke="var(--color-domain-6)"
              strokeWidth="2.2"
              strokeDasharray="4 3"
            />

            {/* Secant line (coral solid) */}
            <line
              x1={sx(secL.x)}
              y1={sy(secL.y)}
              x2={sx(secR.x)}
              y2={sy(secR.y)}
              stroke="var(--color-domain-6)"
              strokeWidth="2.6"
            />
          </g>

          {/* Run (Δx) & Rise (Δy) labels */}
          {dx >= 0.3 && (
            <text
              x={runMidX}
              y={y1 >= y0 ? y0Px + 14 : y0Px - 7}
              textAnchor="middle"
              fontSize="10"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-domain-3)"
            >
              {dx >= 0.7 ? `Run (Δx = ${dx.toFixed(2)})` : 'Run (Δx)'}
            </text>
          )}
          {risePx >= 16 && (
            <text
              x={riseLabelLeft ? x1Px - 8 : x1Px + 8}
              y={riseMidY}
              textAnchor={riseLabelLeft ? 'end' : 'start'}
              fontSize="10"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-domain-6)"
            >
              Rise (Δy)
            </text>
          )}

          {/* Two anchor dots */}
          <circle cx={x0Px} cy={y0Px} r={6} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={x1Px} cy={y1Px} r={5.5} fill="var(--color-domain-6)" stroke="var(--color-bg)" strokeWidth="2" />

          {/* Clean top-left readout card (guaranteed clear of curve) */}
          <rect
            x={PAD_L + 10}
            y={PAD_T + 8}
            width={300}
            height={66}
            rx={6}
            fill="var(--color-bg-subtle)"
            fillOpacity={0.92}
            stroke="var(--color-border-subtle)"
            strokeWidth="1"
          />
          <text
            x={PAD_L + 20}
            y={PAD_T + 25}
            fontSize="10"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            x = {x0.toFixed(1)} · Run Δx = {dx.toFixed(2)} · Rise Δy = {dy.toFixed(2)}
          </text>
          <text
            x={PAD_L + 20}
            y={PAD_T + 43}
            fontSize="10"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-6)"
          >
            Coral Secant (Δy / Δx): {secantSlope.toFixed(3)} (average)
          </text>
          <text
            x={PAD_L + 20}
            y={PAD_T + 61}
            fontSize="10"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-4)"
          >
            Green Tangent f&apos;(x): {trueSlope.toFixed(3)} (gap = {gap.toFixed(3)})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={dxId} className="font-medium text-[var(--color-text)]">
                Step Gap Δx (Shrink Toward 0)
              </label>
              <span className="font-mono text-[var(--color-domain-6)]">Δx = {dx.toFixed(2)}</span>
            </div>
            <input
              id={dxId}
              type="range"
              min={5}
              max={200}
              step={5}
              value={dxInt}
              onChange={(e) => setDxInt(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={xId} className="font-medium text-[var(--color-text)]">
                Probe Position (x)
              </label>
              <span className="font-mono text-[var(--color-domain-4)]">x = {x0.toFixed(1)}</span>
            </div>
            <input
              id={xId}
              type="range"
              min={-20}
              max={20}
              step={5}
              value={xInt}
              onChange={(e) => setXInt(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {snapped ? (
            <>
              <strong>Snapped onto the exact derivative!</strong> With tiny gap <strong>Δx = {dx.toFixed(2)}</strong>, the coral secant slope (<strong>{secantSlope.toFixed(2)}</strong>) matches the green tangent speedometer (<strong>{trueSlope.toFixed(2)}</strong>).{' '}
              {Math.abs(trueSlope) < 0.05
                ? 'At x = 0.0, the tangent goes completely flat right at the bottom of the bowl.'
                : trueSlope > 0
                  ? 'Because the slope is positive, nudging x to the right pushes error uphill (so walk left to lower error).'
                  : 'Because the slope is negative, nudging x to the right pushes error downhill (so walk right to lower error).'}
            </>
          ) : gap >= 0.45 ? (
            <>
              Across a wide gap of <strong>Δx = {dx.toFixed(2)}</strong>, the coral secant line measures an average slope of <strong>{secantSlope.toFixed(2)}</strong>, missing the exact green speedometer slope (<strong>{trueSlope.toFixed(2)}</strong>) by <strong>{gap.toFixed(2)}</strong>. Shrink <strong>Δx</strong> toward <strong>0.05</strong> to watch the two lines snap together!
            </>
          ) : (
            <>
              Getting closer! With <strong>Δx = {dx.toFixed(2)}</strong>, the gap between the coral average slope (<strong>{secantSlope.toFixed(2)}</strong>) and the green instant slope (<strong>{trueSlope.toFixed(2)}</strong>) has narrowed to <strong>{gap.toFixed(2)}</strong>. Keep shrinking <strong>Δx</strong> toward <strong>0.05</strong>.
            </>
          )}
        </div>
      </div>
    </div>
  );
}
