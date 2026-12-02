import { useId, useState } from 'react';

const W = 680;
const H = 256;
const PAD_L = 52;
const PAD_R = 40;
const PAD_T = 26;
const PAD_B = 38;

const W_MIN = -2.8;
const W_MAX = 2.8;
const Y_MIN = -0.82;
const Y_MAX = 0.82;

// Smooth curve with all three zero-slope shapes:
// L(w) = 0.12 * (w^5 / 5 - 4 * w^3 / 3)
// dL/dw = 0.12 * w^2 * (w^2 - 4) -> zero at w = -2 (Maximum), w = 0 (Saddle), w = +2 (Minimum)
const curveL = (w: number) => 0.12 * (Math.pow(w, 5) / 5 - (4 * Math.pow(w, 3)) / 3);
const curveDl = (w: number) => 0.12 * w * w * (w * w - 4);

export function ZeroSlopeMinMaxLab() {
  const [wInt, setWInt] = useState(12); // w = +1.2 (tilted slope, ready to compare against flat spots)
  const wId = useId();

  const w = wInt / 10;
  const y = curveL(w);
  const slope = curveDl(w);

  const sx = (wv: number) =>
    Number((PAD_L + ((wv - W_MIN) / (W_MAX - W_MIN)) * (W - PAD_L - PAD_R)).toFixed(1));
  const sy = (yv: number) =>
    Number((H - PAD_B - ((yv - Y_MIN) / (Y_MAX - Y_MIN)) * (H - PAD_T - PAD_B)).toFixed(1));

  const pts = Array.from({ length: 85 }, (_, i) => {
    const wv = W_MIN + (i / 84) * (W_MAX - W_MIN);
    return `${sx(wv)},${sy(curveL(wv))}`;
  }).join(' ');

  const isValley = Math.abs(w - 2.0) < 0.05;
  const isPeak = Math.abs(w + 2.0) < 0.05;
  const isSaddle = Math.abs(w) < 0.05;

  const badge = isValley
    ? {
        text: 'U-shaped valley (Minimum) · Slope = 0.00',
        color: 'var(--color-domain-4)',
        pillClass: 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]',
      }
    : isPeak
      ? {
          text: 'Upside-down arch (Maximum) · Slope = 0.00',
          color: 'var(--color-domain-6)',
          pillClass: 'bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]',
        }
      : isSaddle
        ? {
            text: 'Flat shelf (Saddle) · Slope = 0.00',
            color: 'var(--color-domain-5)',
            pillClass: 'bg-[var(--color-domain-5)]/15 text-[var(--color-domain-5)]',
          }
        : {
            text: `Slope at w = ${w.toFixed(1)}: ${slope >= 0 ? '+' : ''}${slope.toFixed(2)}`,
            color: 'var(--color-domain-3)',
            pillClass: 'bg-[var(--color-domain-3)]/15 text-[var(--color-domain-3)]',
          };

  const tanL = { w: w - 0.52, y: y + slope * -0.52 };
  const tanR = { w: w + 0.52, y: y + slope * 0.52 };

  const downhillDir = slope < 0 ? 1 : -1;
  const isTilted = !isValley && !isPeak && !isSaddle;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Three Shapes That All Share Slope = 0
          </span>
        </div>

        <span className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${badge.pillClass}`}>
          {badge.text}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2">
          {[
            { label: 'Upside-down arch (w = -2.0)', val: -20 },
            { label: 'Flat shelf (w = 0.0)', val: 0 },
            { label: 'U-shaped valley (w = +2.0)', val: 20 },
          ].map((btn) => (
            <button
              key={btn.label}
              type="button"
              aria-pressed={wInt === btn.val}
              onClick={() => setWInt(btn.val)}
              className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                wInt === btn.val
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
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
          aria-label={`Error curve across weight w with upside-down arch maximum at w = -2, flat shelf saddle at w = 0, and U-shaped valley minimum at w = +2; current position w = ${w.toFixed(1)} with slope ${slope.toFixed(2)}`}
        >
          {/* Baseline */}
          <line x1={PAD_L} x2={W - PAD_R} y1={sy(0)} y2={sy(0)} stroke="var(--color-border-subtle)" strokeWidth="1" />

          {/* Vertical guides & ticks for w = -2, 0, +2 */}
          {[-2, 0, 2].map((wt) => (
            <g key={`wt-${wt}`}>
              <line
                x1={sx(wt)}
                x2={sx(wt)}
                y1={PAD_T}
                y2={H - PAD_B}
                stroke="var(--color-border-subtle)"
                strokeDasharray="3 3"
                strokeWidth="0.9"
              />
              <text
                x={sx(wt)}
                y={H - PAD_B + 14}
                textAnchor="middle"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                w = {wt > 0 ? `+${wt}` : wt}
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
            Weight (w)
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
            Error L(w)
          </text>

          {/* Stationary point markers with plain-English shape labels */}
          <circle cx={sx(-2)} cy={sy(curveL(-2))} r={4.5} fill="var(--color-domain-6)" fillOpacity={0.55} />
          <text
            x={sx(-2)}
            y={Number((sy(curveL(-2)) - 14).toFixed(1))}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-6)"
          >
            Upside-down arch (Max)
          </text>

          <circle cx={sx(0)} cy={sy(0)} r={4.5} fill="var(--color-domain-5)" fillOpacity={0.65} />
          <text
            x={sx(0)}
            y={Number((sy(0) - 14).toFixed(1))}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-5)"
          >
            Flat shelf (Saddle)
          </text>

          <circle cx={sx(2)} cy={sy(curveL(2))} r={4.5} fill="var(--color-domain-4)" fillOpacity={0.65} />
          <text
            x={sx(2)}
            y={Number((sy(curveL(2)) + 20).toFixed(1))}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            U-shaped valley (Min)
          </text>

          {/* Curve */}
          <polyline points={pts} fill="none" stroke="var(--color-text)" strokeWidth="2.5" strokeOpacity={0.85} />

          {/* Live tangent balance beam */}
          <line
            x1={sx(tanL.w)}
            y1={sy(tanL.y)}
            x2={sx(tanR.w)}
            y2={sy(tanR.y)}
            stroke={badge.color}
            strokeWidth="3.2"
            strokeLinecap="round"
          />

          {/* Ball */}
          <circle cx={sx(w)} cy={sy(y)} r={7} fill={badge.color} stroke="var(--color-bg)" strokeWidth="2" />

          {/* Downhill hint badge when on a slope */}
          {isTilted && (
            <text
              x={sx(w)}
              y={Number((y > -0.15 ? sy(y) + 22 : sy(y) - 15).toFixed(1))}
              textAnchor="middle"
              fontSize="10"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-domain-3)"
            >
              {downhillDir > 0 ? 'Downhill →' : '← Downhill'}
            </text>
          )}
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="text-xs">
          <div className="mb-1 flex justify-between">
            <label htmlFor={wId} className="font-medium text-[var(--color-text)]">
              Slide Weight w Across the Error Landscape
            </label>
            <span className="font-mono text-[var(--color-accent-text)]">w = {w.toFixed(1)}</span>
          </div>
          <input
            id={wId}
            type="range"
            min={-26}
            max={26}
            step={2}
            value={wInt}
            onChange={(e) => setWInt(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isValley ? (
            <>
              <strong>U-shaped valley (Minimum) at w = +2.0:</strong> The tangent bar goes completely level (<strong>slope = 0.00</strong>), and the curve walls rise upward on both sides like a bowl, confirming a true low-error valley!
            </>
          ) : isPeak ? (
            <>
              <strong>Upside-down arch (Maximum) at w = -2.0:</strong> The tangent bar is ALSO completely flat (<strong>slope = 0.00</strong>), yet the curve bends downward on both sides like a hilltop! Zero slope here marks the worst nearby error, not the lowest.
            </>
          ) : isSaddle ? (
            <>
              <strong>Flat shelf (Saddle) at w = 0.0:</strong> The tangent bar hits <strong>slope = 0.00</strong> even though a much deeper valley sits right to the right! Plain gradient steps slow to a crawl on flat shelves, which is why momentum helps roll right past them.
            </>
          ) : (
            <>
              At <strong>w = {w.toFixed(1)}</strong>, the ground tilts with slope <strong>{slope >= 0 ? '+' : ''}{slope.toFixed(2)}</strong>. Walking opposite to the slope nudges <strong>w {slope < 0 ? 'right (+)' : 'left (-)'}</strong> straight downhill. Click the three buttons above to compare all three flat spots where slope equals 0.00!
            </>
          )}
        </div>
      </div>
    </div>
  );
}
