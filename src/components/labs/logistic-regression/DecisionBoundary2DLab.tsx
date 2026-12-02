import { useId, useMemo, useRef, useState } from 'react';
import {
  CARD_TX_2D,
  fitLogistic2D,
  predictLogistic2D,
  type CardTx2D,
} from '@lib/utils/logisticRegression';

const W = 680;
const H = 334;
const PAD = { top: 24, right: 28, bottom: 48, left: 84 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const X_MAX = 1150;
const Y_MAX = 500;
const GRID_COLS = 22;
const GRID_ROWS = 12;

export function DecisionBoundary2DLab() {
  const [points, setPoints] = useState<CardTx2D[]>(() => [...CARD_TX_2D]);
  const [dropMode, setDropMode] = useState<0 | 1>(1);
  const [threshold, setThreshold] = useState(0.5);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const threshId = useId();

  const sx = (amt: number) => Number((PAD.left + (amt / X_MAX) * PW).toFixed(1));
  const sy = (km: number) => Number((PAD.top + (1 - km / Y_MAX) * PH).toFixed(1));

  const fit = useMemo(() => fitLogistic2D(points, threshold), [points, threshold]);

  // Live confusion breakdown for dynamic feedback
  const counts = useMemo(() => {
    let tp = 0;
    let fn = 0;
    let fp = 0;
    let tn = 0;
    for (const pt of points) {
      const flagged = predictLogistic2D(pt.amount, pt.distanceKm, fit) >= threshold ? 1 : 0;
      if (flagged === 1 && pt.fraud === 1) tp++;
      else if (flagged === 0 && pt.fraud === 1) fn++;
      else if (flagged === 1 && pt.fraud === 0) fp++;
      else tn++;
    }
    return { tp, fn, fp, tn, mistakes: fn + fp };
  }, [points, fit, threshold]);

  // Compute decision boundary segment: w1*(amt/1000) + w2*(km/500) + b = logit(threshold)
  const boundaryLine = useMemo(() => {
    const targetLogit = Math.log(threshold / (1 - threshold));
    if (Math.abs(fit.w2) < 1e-4) return null;
    const kmAt = (amt: number) => ((targetLogit - fit.b - fit.w1 * (amt / 1000)) / fit.w2) * 500;
    return {
      x1: Number(sx(0).toFixed(1)),
      y1: Number(sy(kmAt(0)).toFixed(1)),
      x2: Number(sx(X_MAX).toFixed(1)),
      y2: Number(sy(kmAt(X_MAX)).toFixed(1)),
    };
  }, [fit, threshold]);

  // Background probability heatmap cells
  const heatCells = useMemo(() => {
    const cells: Array<{
      x: number;
      y: number;
      w: number;
      h: number;
      prob: number;
      opacity: number;
    }> = [];
    const cw = PW / GRID_COLS;
    const ch = PH / GRID_ROWS;
    for (let r = 0; r < GRID_ROWS; r++) {
      const km = Y_MAX - ((r + 0.5) / GRID_ROWS) * Y_MAX;
      for (let c = 0; c < GRID_COLS; c++) {
        const amt = ((c + 0.5) / GRID_COLS) * X_MAX;
        const prob = predictLogistic2D(amt, km, fit);
        const strength = Math.min(1, Math.abs(prob - threshold) * 1.9);
        cells.push({
          x: Number((PAD.left + c * cw).toFixed(1)),
          y: Number((PAD.top + r * ch).toFixed(1)),
          w: Number((cw + 0.6).toFixed(1)),
          h: Number((ch + 0.6).toFixed(1)),
          prob,
          opacity: Number((0.04 + strength * 0.22).toFixed(3)),
        });
      }
    }
    return cells;
  }, [fit, threshold]);

  function handleCanvasClick(e: React.MouseEvent<SVGSVGElement>) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const py = ((e.clientY - rect.top) / rect.height) * H;
    if (px < PAD.left || px > PAD.left + PW || py < PAD.top || py > PAD.top + PH) return;

    const amount = Math.round(((px - PAD.left) / PW) * X_MAX);
    const distanceKm = Math.round((1 - (py - PAD.top) / PH) * Y_MAX);
    const id = `custom-${Date.now()}-${points.length}`;
    setPoints((prev) => [
      ...prev,
      {
        id,
        amount,
        distanceKm,
        fraud: dropMode,
        label: `£${amount} (${distanceKm} km, added ${dropMode === 1 ? 'Fraud' : 'Safe'})`,
      },
    ]);
  }

  const activePoint = hoveredId ? points.find((p) => p.id === hoveredId) ?? null : null;
  const activeProb = activePoint
    ? predictLogistic2D(activePoint.amount, activePoint.distanceKm, fit)
    : null;
  const badgeText =
    activePoint && activeProb !== null
      ? `${activePoint.label} | ${Math.round(activeProb * 100)}% fraud`
      : '';
  const badgeWidth = Math.min(PW - 16, Math.max(240, Math.round(badgeText.length * 6.7 + 22)));

  const addedCount = points.length - CARD_TX_2D.length;
  const lastAdded = addedCount > 0 ? points[points.length - 1] : null;
  const accPct = Math.round(fit.accuracy * 100);
  const threshPct = Math.round(threshold * 100);

  const reaction = (() => {
    const mistakeSummary =
      counts.mistakes === 0
        ? 'zero amber mistake rings (every point sits on the right side of the fence)'
        : `${counts.mistakes} mistake${counts.mistakes > 1 ? 's' : ''} (${counts.fn} missed fraud${counts.fn !== 1 ? 's' : ''}, ${counts.fp} false alarm${counts.fp !== 1 ? 's' : ''})`;

    if (lastAdded) {
      return `Added ${lastAdded.label} (${addedCount} custom point${addedCount > 1 ? 's' : ''} total). The straight boundary refit automatically: ${accPct}% accuracy at a ${threshPct}% threshold with ${mistakeSummary}. Notice how it can tilt and shift, yet always stays perfectly straight.`;
    }
    if (threshold < 0.45) {
      return `Lowered alarm threshold to ${threshPct}%: the dividing line slid downward-left, expanding the red Fraud Alert Zone (${accPct}% accuracy, ${mistakeSummary}). Lower cutoffs catch more fraud at the cost of extra false alarms.`;
    }
    if (threshold > 0.55) {
      return `Raised alarm threshold to ${threshPct}%: the dividing line slid upward-right, shrinking the red Fraud Alert Zone (${accPct}% accuracy, ${mistakeSummary}). Stricter cutoffs reduce false alarms but let more borderline frauds slip through.`;
    }
    return `Combining Price and Distance lets one straight dividing line reach ${accPct}% accuracy at a ${threshPct}% threshold with ${mistakeSummary}. Click anywhere on the map to drop new Fraud or Safe examples, or slide the threshold below to push the line.`;
  })();

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Two Clues at Once (2D Decision Boundary)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose point type to drop on click"
        >
          <button
            type="button"
            aria-pressed={dropMode === 1}
            onClick={() => setDropMode(1)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              dropMode === 1
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Click to Add Fraud
          </button>
          <button
            type="button"
            aria-pressed={dropMode === 0}
            onClick={() => setDropMode(0)}
            className={`inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              dropMode === 0
                ? 'border border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-text)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            <span
              className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]"
              aria-hidden="true"
            />
            Click to Add Safe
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
            Decision boundary
          </span>
        </div>
        <span className="text-[var(--color-text-subtle)]">
          Click anywhere on the map to add a point
        </span>
      </div>

      {/* SVG Plot */}
      <div className="px-4 pb-2 pt-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          onClick={handleCanvasClick}
          className="h-auto w-full cursor-crosshair select-none"
          aria-label="2D scatter plot of card amount versus distance from home with logistic regression decision boundary"
        >
          <defs>
            <clipPath id="db2d-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {/* Probability shading cells */}
          <g clipPath="url(#db2d-clip)">
            {heatCells.map((c, idx) => {
              const isFraudSide = c.prob >= threshold;
              return (
                <rect
                  key={idx}
                  x={c.x}
                  y={c.y}
                  width={c.w}
                  height={c.h}
                  fill={isFraudSide ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                  fillOpacity={c.opacity}
                />
              );
            })}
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
            Distance from home (km)
          </text>

          {/* Grid & axes */}
          {[0, 100, 200, 300, 400, 500].map((km) => (
            <g key={km}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(km)}
                y2={sy(km)}
                stroke="var(--color-border-subtle)"
                strokeWidth="1"
              />
              <text
                x={PAD.left - 10}
                y={sy(km) + 4}
                textAnchor="end"
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {km} km
              </text>
            </g>
          ))}

          {[0, 200, 400, 600, 800, 1000].map((amt) => (
            <g key={amt}>
              <line
                x1={sx(amt)}
                x2={sx(amt)}
                y1={PAD.top}
                y2={PAD.top + PH}
                stroke="var(--color-border-subtle)"
                strokeWidth="1"
              />
              <text
                x={sx(amt)}
                y={H - 22}
                textAnchor="middle"
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                £{amt}
              </text>
            </g>
          ))}

          <text
            x={PAD.left + PW / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="11"
            fill="var(--color-text-muted)"
          >
            Transaction Amount (£)
          </text>

          {/* Straight 2D Decision Boundary */}
          {boundaryLine && (
            <g clipPath="url(#db2d-clip)">
              <line
                x1={boundaryLine.x1}
                y1={boundaryLine.y1}
                x2={boundaryLine.x2}
                y2={boundaryLine.y2}
                stroke="var(--color-bg)"
                strokeWidth="5"
                opacity="0.7"
              />
              <line
                x1={boundaryLine.x1}
                y1={boundaryLine.y1}
                x2={boundaryLine.x2}
                y2={boundaryLine.y2}
                stroke="var(--color-accent)"
                strokeWidth="2.8"
                strokeDasharray="7 4"
              />
            </g>
          )}

          {/* Corner region labels */}
          <text
            x={PAD.left + 10}
            y={PAD.top + PH - 10}
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            SAFE ZONE
          </text>
          <text
            x={PAD.left + PW - 10}
            y={PAD.top + 18}
            textAnchor="end"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-6)"
          >
            FRAUD ALERT ZONE
          </text>

          {/* Data points */}
          {points.map((pt) => {
            const cx = sx(pt.amount);
            const cy = sy(pt.distanceKm);
            const pred = predictLogistic2D(pt.amount, pt.distanceKm, fit) >= threshold ? 1 : 0;
            const wrong = pred !== pt.fraud;
            return (
              <g
                key={pt.id}
                onMouseEnter={() => setHoveredId(pt.id)}
                onMouseLeave={() => setHoveredId((c) => (c === pt.id ? null : c))}
              >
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
                  r={5.8}
                  fill={pt.fraud === 1 ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
              </g>
            );
          })}

          {activePoint && activeProb !== null && (
            <g>
              <rect
                x={PAD.left + 8}
                y={PAD.top + 6}
                width={badgeWidth}
                height={32}
                rx={7}
                fill="var(--color-bg-elevated)"
                stroke="var(--color-border)"
              />
              <text
                x={PAD.left + 16}
                y={PAD.top + 26}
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

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-[200px] flex-1">
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={threshId} className="font-medium text-[var(--color-text)]">
                Shift Alarm Threshold (moves the dividing line)
              </label>
              <span className="font-mono font-semibold text-[var(--color-accent-text)]">
                {threshPct}%
              </span>
            </div>
            <input
              id={threshId}
              type="range"
              min={15}
              max={85}
              step={5}
              value={threshPct}
              onChange={(e) => setThreshold(Number(e.target.value) / 100)}
              className="w-full cursor-pointer accent-[var(--color-accent)]"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
            <span className="text-[var(--color-text-muted)]">
              Accuracy:{' '}
              <strong
                className={
                  accPct >= 90 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-5)]'
                }
              >
                {accPct}%
              </strong>
            </span>
            <span className="text-[var(--color-text-muted)]">
              Mistakes:{' '}
              <strong
                className={
                  counts.mistakes === 0
                    ? 'text-[var(--color-domain-4)]'
                    : 'text-[var(--color-domain-5)]'
                }
              >
                {counts.mistakes}
              </strong>
            </span>
            {(addedCount > 0 || threshold !== 0.5) && (
              <button
                type="button"
                onClick={() => {
                  setPoints([...CARD_TX_2D]);
                  setThreshold(0.5);
                }}
                className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1 font-sans text-xs text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
              >
                Reset{addedCount > 0 ? ` (${addedCount} added)` : ''}
              </button>
            )}
          </div>
        </div>

        <div
          role="status"
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
