import { useMemo, useState } from 'react';
import {
  CARD_TEST_RING,
  fitLogistic2D,
  predictLogistic2D,
  type CardTx2D,
} from '@lib/utils/logisticRegression';

const W = 680;
const H = 310;
const PAD = { top: 26, right: 28, bottom: 48, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const USUAL_SPEND = 240;

export function WhenLogisticBreaksLab() {
  const [mode, setMode] = useState<'raw' | 'engineered'>('raw');

  // Map ring transactions into 2D coordinates either as raw (amount, lateNight)
  // or engineered (|amount - £240|, lateNight)
  const xMax = mode === 'raw' ? 1000 : 760;
  const yMax = 8;

  const mapped: CardTx2D[] = useMemo(
    () =>
      CARD_TEST_RING.map((tx) => ({
        id: tx.id,
        amount: mode === 'raw' ? tx.amount : Math.abs(tx.amount - USUAL_SPEND),
        distanceKm: (tx.lateNight / yMax) * 500, // reuse 2D fitter scale cleanly
        fraud: tx.fraud,
        label: tx.label,
      })),
    [mode],
  );

  const fit = useMemo(() => fitLogistic2D(mapped, 0.5), [mapped]);

  const sx = (val: number) => Number((PAD.left + (val / xMax) * PW).toFixed(1));
  const sy = (hrs: number) => Number((PAD.top + (1 - hrs / yMax) * PH).toFixed(1));

  // Boundary line where w1*(x/1000) + w2*(hrs/yMax) + b = 0
  const boundary = useMemo(() => {
    // Prefer solving for x at y = 0 and y = yMax (vertical-ish boundary)
    if (Math.abs(fit.w1) >= Math.abs(fit.w2) && Math.abs(fit.w1) > 1e-4) {
      const xAt = (hrs: number) => ((-fit.b - fit.w2 * (hrs / yMax)) / fit.w1) * 1000;
      return {
        x1: Number(sx(xAt(0)).toFixed(1)),
        y1: Number(sy(0).toFixed(1)),
        x2: Number(sx(xAt(yMax)).toFixed(1)),
        y2: Number(sy(yMax).toFixed(1)),
      };
    }
    if (Math.abs(fit.w2) > 1e-4) {
      const yAt = (x: number) => ((-fit.b - fit.w1 * (x / 1000)) / fit.w2) * yMax;
      return {
        x1: Number(sx(0).toFixed(1)),
        y1: Number(sy(yAt(0)).toFixed(1)),
        x2: Number(sx(xMax).toFixed(1)),
        y2: Number(sy(yAt(xMax)).toFixed(1)),
      };
    }
    return null;
  }, [fit, xMax]);

  // Grid cells for probability tint
  const cells = useMemo(() => {
    const cols = 20;
    const rows = 10;
    const cw = PW / cols;
    const ch = PH / rows;
    const out: Array<{ x: number; y: number; w: number; h: number; p: number; opacity: number }> = [];
    for (let r = 0; r < rows; r++) {
      const hrs = yMax - ((r + 0.5) / rows) * yMax;
      for (let c = 0; c < cols; c++) {
        const xv = ((c + 0.5) / cols) * xMax;
        const p = predictLogistic2D(xv, (hrs / yMax) * 500, fit);
        out.push({
          x: Number((PAD.left + c * cw).toFixed(1)),
          y: Number((PAD.top + r * ch).toFixed(1)),
          w: Number((cw + 0.6).toFixed(1)),
          h: Number((ch + 0.6).toFixed(1)),
          p,
          opacity: Number((0.05 + Math.min(1, Math.abs(p - 0.5) * 1.8) * 0.2).toFixed(3)),
        });
      }
    }
    return out;
  }, [fit, xMax]);

  const accPct = Math.round(fit.accuracy * 100);
  const reaction =
    mode === 'raw'
      ? `Stuck at ${accPct}% accuracy! Real card fraud hides on BOTH ends (tiny £4 card-testing probes on the left AND huge £800 cash-outs on the right), with safe everyday spending sandwiched in the middle. No single straight line can slice out the middle.`
      : `Jumped to ${accPct}% accuracy using the exact same logistic regression model! By feeding it one smarter clue (how far a purchase is from your £${USUAL_SPEND} normal spend), both tiny probes and huge spikes land on the right so a single straight cut separates them cleanly.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 5: When a Straight Boundary Fails (and How One Clue Saves It)
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose feature view"
        >
          <button
            type="button"
            aria-pressed={mode === 'raw'}
            onClick={() => setMode('raw')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              mode === 'raw'
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Raw Amount (Breaks)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'engineered'}
            onClick={() => setMode('engineered')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              mode === 'engineered'
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Distance From Usual Spend (Fixed!)
          </button>
        </div>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Comparison of non-linearly separable raw amounts versus linearly separable distance from usual spend"
        >
          <defs>
            <clipPath id="lr-ring-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          <g clipPath="url(#lr-ring-clip)">
            {cells.map((c, idx) => (
              <rect
                key={idx}
                x={c.x}
                y={c.y}
                width={c.w}
                height={c.h}
                fill={c.p >= 0.5 ? '#c45c5c' : '#4aaa80'}
                fillOpacity={c.opacity}
              />
            ))}
          </g>

          {/* Y axis */}
          {[0, 2, 4, 6, 8].map((h) => (
            <g key={h}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(h)}
                y2={sy(h)}
                stroke="var(--color-border-subtle)"
              />
              <text
                x={PAD.left - 10}
                y={sy(h) + 4}
                textAnchor="end"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {h === 0 ? '6 PM' : h === 4 ? '10 PM' : h === 8 ? '2 AM' : `${6 + h > 12 ? h - 6 : 6 + h} ${6 + h >= 12 ? 'AM' : 'PM'}`}
              </text>
            </g>
          ))}

          {/* X axis */}
          {(mode === 'raw' ? [0, 200, 400, 600, 800, 1000] : [0, 150, 300, 450, 600, 750]).map(
            (t) => (
              <g key={t}>
                <line
                  x1={sx(t)}
                  x2={sx(t)}
                  y1={PAD.top}
                  y2={PAD.top + PH}
                  stroke="var(--color-border-subtle)"
                />
                <text
                  x={sx(t)}
                  y={H - 22}
                  textAnchor="middle"
                  fontSize="11"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  £{t}
                </text>
              </g>
            ),
          )}

          <text
            x={PAD.left + PW / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="11"
            fill="var(--color-text-muted)"
          >
            {mode === 'raw'
              ? 'Raw Transaction Amount (£)'
              : `Distance From Your Usual Spend: |Amount − £${USUAL_SPEND}|`}
          </text>

          {/* Annotations for raw mode */}
          {mode === 'raw' && (
            <>
              <text x={PAD.left + 8} y={PAD.top + 16} fontSize="10" fontWeight="700" fill="#c45c5c">
                Tiny card-test probes
              </text>
              <text x={sx(250)} y={PAD.top + 16} textAnchor="middle" fontSize="10" fontWeight="700" fill="#4aaa80">
                Normal spending
              </text>
              <text x={PAD.left + PW - 8} y={PAD.top + 16} textAnchor="end" fontSize="10" fontWeight="700" fill="#c45c5c">
                Huge cash-out spikes
              </text>
            </>
          )}

          {/* Decision boundary */}
          {boundary && (
            <g clipPath="url(#lr-ring-clip)">
              <line
                x1={boundary.x1}
                y1={boundary.y1}
                x2={boundary.x2}
                y2={boundary.y2}
                stroke="var(--color-accent)"
                strokeWidth="2.8"
                strokeDasharray="7 4"
              />
            </g>
          )}

          {/* Points */}
          {CARD_TEST_RING.map((tx, idx) => {
            const m = mapped[idx];
            const cx = sx(m.amount);
            const cy = sy(tx.lateNight);
            const pred = predictLogistic2D(m.amount, m.distanceKm, fit) >= 0.5 ? 1 : 0;
            const wrong = pred !== tx.fraud;
            return (
              <g key={tx.id}>
                {wrong && (
                  <circle cx={cx} cy={cy} r={10} fill="none" stroke="#d4904a" strokeWidth="2" />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={5.8}
                  fill={tx.fraud === 1 ? '#c45c5c' : '#4aaa80'}
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
              </g>
            );
          })}
        </svg>
      </div>

      {/* Footer metric & explanation */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">
            Straight-boundary accuracy:{' '}
            <strong className={accPct >= 90 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
              {accPct}%
            </strong>
          </span>
          <span className="text-[var(--color-text-subtle)]">
            Amber rings mark misclassified transactions
          </span>
        </div>

        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
