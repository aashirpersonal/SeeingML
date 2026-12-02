import { useMemo, useState } from 'react';
import {
  CARD_TEST_RING,
  fitLogistic2D,
  predictLogistic2D,
  type CardTx2D,
} from '@lib/utils/logisticRegression';

const W = 680;
const H = 316;
const PAD = { top: 28, right: 28, bottom: 48, left: 82 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const USUAL_SPEND = 240;

export function WhenLogisticBreaksLab() {
  const [mode, setMode] = useState<'raw' | 'engineered'>('raw');
  const [selectedId, setSelectedId] = useState<string | null>(null);

  // Map ring transactions into 2D coordinates either as raw (amount, lateNight)
  // or engineered (distance from usual £240 spend, lateNight)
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

  const mistakes = useMemo(() => {
    let wrongCount = 0;
    for (let i = 0; i < CARD_TEST_RING.length; i++) {
      const m = mapped[i];
      const pred = predictLogistic2D(m.amount, m.distanceKm, fit) >= 0.5 ? 1 : 0;
      if (pred !== CARD_TEST_RING[i].fraud) wrongCount++;
    }
    return wrongCount;
  }, [mapped, fit]);

  const sx = (val: number) => Number((PAD.left + (val / xMax) * PW).toFixed(1));
  const sy = (hrs: number) => Number((PAD.top + (1 - hrs / yMax) * PH).toFixed(1));

  // Boundary line where w1*(x/1000) + w2*(hrs/yMax) + b = 0
  const boundary = useMemo(() => {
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
    const out: Array<{ x: number; y: number; w: number; h: number; p: number; opacity: number }> =
      [];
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

  const activeTx = selectedId ? CARD_TEST_RING.find((tx) => tx.id === selectedId) ?? null : null;
  const activeDist = activeTx ? Math.abs(activeTx.amount - USUAL_SPEND) : null;
  const badgeText =
    activeTx && activeDist !== null
      ? mode === 'raw'
        ? `${activeTx.label} | ${activeTx.fraud === 1 ? 'Fraud' : 'Safe'}`
        : `${activeTx.label} | £${activeDist} away from £${USUAL_SPEND}`
      : '';
  const badgeWidth = Math.min(PW - 16, Math.max(240, Math.round(badgeText.length * 6.6 + 22)));

  const accPct = Math.round(fit.accuracy * 100);
  const reaction =
    mode === 'raw'
      ? `Stuck at ${accPct}% accuracy (${mistakes} amber-ringed mistakes)! Fraud hides on BOTH ends (tiny £4 card-testing probes on the left AND huge £800 cash-outs on the right), with safe everyday spending sandwiched in the middle. No single straight fence can slice out the middle. Click "2. Distance From Usual Spend (Fixed!)" to see the feature transform.`
      : `Jumped to ${accPct}% accuracy (${mistakes} mistake${mistakes !== 1 ? 's' : ''}) using the exact same straight-line logistic regression! Measuring how far each purchase strays from your usual £${USUAL_SPEND} spend moves both tiny probes and huge spikes to the right, making the classes linearly separable with one straight fence.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 5: When a Straight Boundary Fails (and How One Clue Saves It)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose feature view"
        >
          <button
            type="button"
            aria-pressed={mode === 'raw'}
            onClick={() => setMode('raw')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              mode === 'raw'
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Raw Amount (Breaks)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'engineered'}
            onClick={() => setMode('engineered')}
            className={`inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              mode === 'engineered'
                ? 'border border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-text)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            <span
              className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]"
              aria-hidden="true"
            />
            2. Distance From Usual Spend (Fixed!)
          </button>
        </div>
      </div>

      {/* Legend strip */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2 text-[11px] text-[var(--color-text-muted)]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]"
              aria-hidden="true"
            />
            Safe (0)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]"
              aria-hidden="true"
            />
            Fraud (1)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="h-3 w-3 rounded-full border-2 border-[var(--color-domain-5)]"
              aria-hidden="true"
            />
            Amber ring = mistake
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-accent)]"
              aria-hidden="true"
            />
            Straight boundary
          </span>
        </div>
        <span className="text-[var(--color-text-subtle)]">
          Hover or click any dot to trace how it moves
        </span>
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
                fill={c.p >= 0.5 ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                fillOpacity={c.opacity}
              />
            ))}
          </g>

          {/* Explicit Y-axis title */}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fill="var(--color-text-muted)"
            transform={`rotate(-90, 16, ${PAD.top + PH / 2})`}
          >
            Time of Purchase
          </text>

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
                {h === 0
                  ? '6 PM'
                  : h === 4
                    ? '10 PM'
                    : h === 8
                      ? '2 AM'
                      : `${6 + h > 12 ? h - 6 : 6 + h} ${6 + h >= 12 ? 'AM' : 'PM'}`}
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
              : `Distance From Usual £${USUAL_SPEND} Spend (how far above or below £${USUAL_SPEND})`}
          </text>

          {/* Annotations */}
          {mode === 'raw' ? (
            <>
              <text
                x={PAD.left + 4}
                y={PAD.top - 9}
                fontSize="10"
                fontWeight="700"
                fill="var(--color-domain-6)"
              >
                Tiny probes
              </text>
              <text
                x={sx(300)}
                y={PAD.top - 9}
                textAnchor="middle"
                fontSize="10"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                Normal spending
              </text>
              <text
                x={PAD.left + PW - 4}
                y={PAD.top - 9}
                textAnchor="end"
                fontSize="10"
                fontWeight="700"
                fill="var(--color-domain-6)"
              >
                Huge cash-out spikes
              </text>
            </>
          ) : (
            <>
              <text
                x={PAD.left + 4}
                y={PAD.top - 9}
                fontSize="10"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                Close to usual £{USUAL_SPEND} (Safe)
              </text>
              <text
                x={PAD.left + PW - 4}
                y={PAD.top - 9}
                textAnchor="end"
                fontSize="10"
                fontWeight="700"
                fill="var(--color-domain-6)"
              >
                Far from usual £{USUAL_SPEND} (Probes + Spikes)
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
                stroke="var(--color-bg)"
                strokeWidth="5"
                opacity="0.65"
              />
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
            const isSelected = tx.id === selectedId;
            return (
              <g
                key={tx.id}
                role="button"
                tabIndex={0}
                aria-label={`${tx.label}. ${tx.fraud === 1 ? 'Fraud' : 'Safe'}.`}
                onMouseEnter={() => setSelectedId(tx.id)}
                onMouseLeave={() => setSelectedId((cur) => (cur === tx.id ? null : cur))}
                onFocus={() => setSelectedId(tx.id)}
                onBlur={() => setSelectedId((cur) => (cur === tx.id ? null : cur))}
                onClick={() => setSelectedId((cur) => (cur === tx.id ? null : tx.id))}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setSelectedId((cur) => (cur === tx.id ? null : tx.id));
                  }
                }}
                className="cursor-pointer outline-none"
              >
                <circle cx={cx} cy={cy} r={13} fill="transparent" />
                {wrong && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={10}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2"
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={isSelected ? 7.5 : 5.8}
                  fill={tx.fraud === 1 ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
              </g>
            );
          })}

          {/* Inspect badge */}
          {activeTx && (
            <g>
              <rect
                x={PAD.left + 8}
                y={PAD.top + PH - 38}
                width={badgeWidth}
                height={30}
                rx={7}
                fill="var(--color-bg-elevated)"
                stroke="var(--color-border)"
              />
              <text
                x={PAD.left + 18}
                y={PAD.top + PH - 19}
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill="var(--color-text)"
              >
                {badgeText}
              </text>
            </g>
          )}
        </svg>
      </div>

      {/* Footer metric & explanation */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">
            Straight-boundary accuracy:{' '}
            <strong
              className={
                accPct >= 90 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
              }
            >
              {accPct}%
            </strong>
          </span>
          <span className="text-[var(--color-text-muted)]">
            Mistakes:{' '}
            <strong
              className={
                mistakes === 0 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-5)]'
              }
            >
              {mistakes} of {CARD_TEST_RING.length}
            </strong>
          </span>
        </div>

        <div
          role="status"
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
