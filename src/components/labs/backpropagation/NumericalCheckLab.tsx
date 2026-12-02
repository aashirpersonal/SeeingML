import { useMemo, useState } from 'react';
import { lossAtW1, numericalGradW1, traceTinyNet } from '@lib/utils/backprop';

const X = 2.0;
const W1_BASE = 1.0;
const B1 = 0.5;
const W2 = 1.5;
const TARGET = 8.0;

const W = 680;
const H = 228;
const PAD = { top: 28, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const W_MIN = 0.55;
const W_MAX = 2.05;
const L_MIN = 0;
const L_MAX = 16;

const WIGGLE_OPTIONS = [
  { id: 'large', label: 'Large Wiggle (0.50)', eps: 0.5 },
  { id: 'medium', label: 'Medium Wiggle (0.10)', eps: 0.1 },
  { id: 'tiny', label: 'Tiny Wiggle (0.001)', eps: 0.001 },
] as const;

function sx(w: number): number {
  return Number((PAD.left + ((w - W_MIN) / (W_MAX - W_MIN)) * PW).toFixed(1));
}

function sy(l: number): number {
  return Number((PAD.top + (1 - (l - L_MIN) / (L_MAX - L_MIN)) * PH).toFixed(1));
}

export function NumericalCheckLab() {
  const [wiggleIdx, setWiggleIdx] = useState(0); // Start in rough/broken Large Wiggle state
  const active = WIGGLE_OPTIONS[wiggleIdx];

  const exact = useMemo(() => traceTinyNet(X, W1_BASE, B1, W2, TARGET).dW1, []);
  const baseLoss = useMemo(() => lossAtW1(X, W1_BASE, B1, W2, TARGET), []);
  const nudgedLoss = lossAtW1(X, W1_BASE + active.eps, B1, W2, TARGET);
  const approx = numericalGradW1(X, W1_BASE, B1, W2, TARGET, active.eps);
  const diff = Number(Math.abs(exact - approx).toFixed(4));
  const isMatched = diff < 0.01;

  // Smooth Error curve L(w1) across [0.58, 2.02]
  const curvePath = useMemo(() => {
    const pts: string[] = [];
    const steps = 48;
    for (let i = 0; i <= steps; i++) {
      const w = 0.58 + (i / steps) * (2.02 - 0.58);
      const l = lossAtW1(X, w, B1, W2, TARGET);
      pts.push(`${i === 0 ? 'M' : 'L'} ${sx(w)} ${sy(l)}`);
    }
    return pts.join(' ');
  }, []);

  // Line endpoints for true Backprop tangent and 2-point Wiggle secant
  const lineStartW = 0.66;
  const lineEndW = 1.66;
  const tanY1 = baseLoss + exact * (lineStartW - W1_BASE);
  const tanY2 = baseLoss + exact * (lineEndW - W1_BASE);
  const secY1 = baseLoss + approx * (lineStartW - W1_BASE);
  const secY2 = baseLoss + approx * (lineEndW - W1_BASE);

  const deltaLoss = nudgedLoss - baseLoss;

  const takeaway =
    active.id === 'large'
      ? `Notice the gap (${diff.toFixed(4)})! A Large Wiggle (+0.50) draws a green line cutting straight across the curved Error bowl, giving a rough slope of ${approx.toFixed(4)} instead of Backprop's exact ${exact.toFixed(4)}. Click "Medium Wiggle (0.10)" or "Tiny Wiggle (0.001)" above to watch the green line snap onto the purple slope!`
      : active.id === 'medium'
        ? `Getting much closer! Shrinking the Wiggle Size to +0.10 cuts the curve shortcut, moving the estimate from -10.5000 to ${approx.toFixed(4)} (gap shrinks from 2.2500 down to ${diff.toFixed(4)}). Click "Tiny Wiggle (0.001)" to watch the two lines merge!`
        : `Locked right onto Backpropagation! A Tiny Wiggle (+0.001) gives ${approx.toFixed(4)}, matching Backprop's ${exact.toFixed(4)} within ${diff.toFixed(4)}. So why do modern AI models use Backpropagation instead of wiggling weights? Because wiggling 1 billion weights one by one would need over 1 billion extra forward runs per step, whereas Backpropagation scores ALL 1 billion weights together in one single backward sweep!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: isMatched ? 'var(--color-domain-4)' : 'var(--color-domain-5)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Sanity-Checking Backprop by Wiggling Weight w1
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose Wiggle Size"
        >
          {WIGGLE_OPTIONS.map((opt, idx) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={wiggleIdx === idx}
              onClick={() => setWiggleIdx(idx)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                wiggleIdx === idx
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="p-5">
        {/* Mini SVG showing Error Curve + True Backprop Tangent + 2-Point Wiggle Secant */}
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="mb-4 h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Error curve at weight w1 comparing the true Backprop tangent line against the two-point manual wiggle line"
        >
          {/* Y-axis label */}
          <text
            x={PAD.left}
            y={16}
            textAnchor="start"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Error (Loss)
          </text>

          {/* Horizontal grid lines */}
          {[0, 4, 8, 12, 16].map((lv) => (
            <g key={lv}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(lv)} y2={sy(lv)} stroke="var(--color-border-subtle)" />
              <text
                x={PAD.left - 8}
                y={sy(lv) + 3.5}
                textAnchor="end"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {lv}
              </text>
            </g>
          ))}

          {/* X-axis ticks and title */}
          {[0.6, 1.0, 1.5, 2.0].map((wv) => (
            <g key={wv}>
              <line
                x1={sx(wv)}
                x2={sx(wv)}
                y1={PAD.top + PH}
                y2={PAD.top + PH + 4}
                stroke="var(--color-border)"
              />
              <text
                x={sx(wv)}
                y={PAD.top + PH + 16}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {wv.toFixed(1)}
              </text>
            </g>
          ))}
          <text
            x={PAD.left + PW / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Layer 1 Weight (w1)
          </text>

          {/* Error bowl curve */}
          <path d={curvePath} fill="none" stroke="var(--color-text-subtle)" strokeWidth="2" opacity={0.7} />

          {/* True Backprop tangent line */}
          <line
            x1={sx(lineStartW)}
            y1={sy(tanY1)}
            x2={sx(lineEndW)}
            y2={sy(tanY2)}
            stroke="var(--color-accent)"
            strokeWidth="2.5"
            strokeDasharray="6 4"
          />

          {/* 2-point Wiggle secant line */}
          <line
            x1={sx(lineStartW)}
            y1={sy(secY1)}
            x2={sx(lineEndW)}
            y2={sy(secY2)}
            stroke="var(--color-domain-4)"
            strokeWidth="2.6"
          />

          {/* Rise / run wiggle bracket when wiggle is visually wide enough */}
          {active.eps >= 0.1 && (
            <g>
              <line
                x1={sx(W1_BASE)}
                y1={sy(baseLoss)}
                x2={sx(W1_BASE + active.eps)}
                y2={sy(baseLoss)}
                stroke="var(--color-domain-4)"
                strokeWidth="1.5"
                strokeDasharray="3 3"
              />
              <line
                x1={sx(W1_BASE + active.eps)}
                y1={sy(baseLoss)}
                x2={sx(W1_BASE + active.eps)}
                y2={sy(nudgedLoss)}
                stroke="var(--color-domain-4)"
                strokeWidth="1.5"
                strokeDasharray="3 3"
              />
              <text
                x={(sx(W1_BASE) + sx(W1_BASE + active.eps)) / 2}
                y={sy(baseLoss) - 7}
                textAnchor="middle"
                fontSize="10"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                +{active.eps.toFixed(2)} wiggle
              </text>
              <text
                x={sx(W1_BASE + active.eps) + 8}
                y={(sy(baseLoss) + sy(nudgedLoss)) / 2 + 3}
                textAnchor="start"
                fontSize="10"
                fontWeight="600"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                {deltaLoss.toFixed(2)} Error
              </text>
            </g>
          )}

          {/* Start point (w1 = 1.00) */}
          <circle
            cx={sx(W1_BASE)}
            cy={sy(baseLoss)}
            r={5.5}
            fill="var(--color-accent)"
            stroke="var(--color-bg)"
            strokeWidth="2"
          />
          <text
            x={sx(W1_BASE) - 10}
            y={sy(baseLoss) + 16}
            textAnchor="end"
            fontSize="10"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            Start (w1 = 1.00)
          </text>

          {/* Nudged second point */}
          {active.eps >= 0.1 ? (
            <circle
              cx={sx(W1_BASE + active.eps)}
              cy={sy(nudgedLoss)}
              r={5.5}
              fill="var(--color-domain-4)"
              stroke="var(--color-bg)"
              strokeWidth="2"
            />
          ) : (
            <g>
              <circle
                cx={sx(W1_BASE)}
                cy={sy(baseLoss)}
                r={10}
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth="2"
              />
              <text
                x={sx(W1_BASE) + 15}
                y={sy(baseLoss) + 4}
                textAnchor="start"
                fontSize="10"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                Points merged (+0.001): exact match!
              </text>
            </g>
          )}

          {/* Crisp top-right legend */}
          <g transform="translate(454, 18)">
            <rect
              x={0}
              y={0}
              width={202}
              height={66}
              rx={8}
              fill="var(--color-bg-subtle)"
              stroke="var(--color-border-subtle)"
            />
            <line x1={12} y1={18} x2={34} y2={18} stroke="var(--color-text-subtle)" strokeWidth="2" />
            <text x={42} y={21.5} fontSize="10" fill="var(--color-text-muted)">
              Error curve as w1 changes
            </text>

            <line
              x1={12}
              y1={36}
              x2={34}
              y2={36}
              stroke="var(--color-accent)"
              strokeWidth="2.5"
              strokeDasharray="5 3"
            />
            <text x={42} y={39.5} fontSize="10" fontWeight="600" fill="var(--color-accent-text)">
              Exact Backprop ({exact.toFixed(2)})
            </text>

            <line x1={12} y1={54} x2={34} y2={54} stroke="var(--color-domain-4)" strokeWidth="2.6" />
            <text x={42} y={57.5} fontSize="10" fontWeight="600" fill="var(--color-domain-4)">
              Wiggle Line ({approx.toFixed(2)})
            </text>
          </g>
        </svg>

        {/* Live Wiggle Formula Strip */}
        <div className="mb-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2 text-center font-mono text-[11px] text-[var(--color-text-muted)]">
          Wiggle Estimate = (New Error - Old Error) / Wiggle Size = ({nudgedLoss.toFixed(4)} - {baseLoss.toFixed(4)}) /{' '}
          {active.eps} = <strong className="text-[var(--color-domain-4)]">{approx.toFixed(4)}</strong>
        </div>

        {/* 3 Comparison Readout Cards */}
        <div className="grid grid-cols-1 gap-3 font-mono text-xs sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-center">
            <span className="block text-[10px] font-sans font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Exact Backprop Slope
            </span>
            <div className="mt-1 text-lg font-bold text-[var(--color-accent-text)]">{exact.toFixed(4)}</div>
            <span className="mt-0.5 block font-sans text-[11px] text-[var(--color-text-muted)]">
              1 backward sweep for ALL weights
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-center">
            <span className="block text-[10px] font-sans font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Manual Wiggle (+{active.eps})
            </span>
            <div className="mt-1 text-lg font-bold text-[var(--color-domain-4)]">{approx.toFixed(4)}</div>
            <span className="mt-0.5 block font-sans text-[11px] text-[var(--color-text-muted)]">
              Needs extra forward pass PER weight
            </span>
          </div>

          <div
            className="rounded-[var(--radius-md)] border p-3.5 text-center"
            style={{
              borderColor: isMatched ? 'var(--color-domain-4)' : 'var(--color-domain-5)',
              background: 'var(--color-bg)',
            }}
          >
            <span
              className="block text-[10px] font-sans font-semibold uppercase tracking-wider"
              style={{ color: isMatched ? 'var(--color-domain-4)' : 'var(--color-domain-5)' }}
            >
              Gap Between Estimates
            </span>
            <div className="mt-1 text-lg font-bold text-[var(--color-text)]">{diff.toFixed(4)}</div>
            <span className="mt-0.5 block font-sans text-[11px] text-[var(--color-text-muted)]">
              {active.id === 'large'
                ? 'Rough! Shrink Wiggle Size'
                : active.id === 'medium'
                  ? 'Closer! Try Tiny Wiggle'
                  : 'Matches Backprop (~0.00 gap)!'}
            </span>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
