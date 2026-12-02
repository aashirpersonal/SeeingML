import { useId, useMemo, useState } from 'react';
import { BEACH_DAYS, sigmoid } from '@lib/utils/neuralNetworks';

const W = 680;
const H = 264;
const PAD = { top: 20, right: 24, bottom: 44, left: 58 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const INITIAL_STATE = { w1Int: 8, w2Int: 6, bInt: -42 } as const;
const SOLUTION_STATE = { w1Int: 12, w2Int: 10, bInt: -120 } as const;

interface Pt {
  x: number;
  y: number;
}

const CORNERS = [
  { x: 9.7, y: 9.3, anchor: 'end' as const },
  { x: 0.3, y: 9.3, anchor: 'start' as const },
  { x: 9.7, y: 0.7, anchor: 'end' as const },
  { x: 0.3, y: 0.7, anchor: 'start' as const },
];

function clipHalfPlane(w1: number, w2: number, b: number, keepPositive: boolean): Pt[] {
  const box: Pt[] = [
    { x: 0, y: 0 },
    { x: 10, y: 0 },
    { x: 10, y: 10 },
    { x: 0, y: 10 },
  ];
  const score = (p: Pt) => {
    const z = w1 * p.x + w2 * p.y + b;
    return keepPositive ? z : -z;
  };
  const out: Pt[] = [];
  for (let i = 0; i < box.length; i++) {
    const a = box[i];
    const c = box[(i + 1) % box.length];
    const va = score(a);
    const vc = score(c);
    const aIn = va >= 0;
    const cIn = vc >= 0;
    if (aIn) out.push(a);
    if (aIn !== cIn && Math.abs(va - vc) > 1e-9) {
      const t = va / (va - vc);
      out.push({
        x: a.x + t * (c.x - a.x),
        y: a.y + t * (c.y - a.y),
      });
    }
  }
  return out;
}

export function SingleNeuronLab() {
  // Integer slider values (divided by 10 -> exact SSR/client parity). Starts UNSOLVED at 8/12!
  const [w1Int, setW1Int] = useState<number>(INITIAL_STATE.w1Int);
  const [w2Int, setW2Int] = useState<number>(INITIAL_STATE.w2Int);
  const [bInt, setBInt] = useState<number>(INITIAL_STATE.bInt);

  const w1Id = useId();
  const w2Id = useId();
  const bId = useId();
  const clipId = useId();

  const w1 = w1Int / 10;
  const w2 = w2Int / 10;
  const b = bInt / 10;

  const sx = (v: number) => Number((PAD.left + (v / 10) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((10 - v) / 10) * PH).toFixed(1));

  const evalRes = useMemo(() => {
    let correct = 0;
    for (const d of BEACH_DAYS) {
      const prob = sigmoid(w1 * d.x1 + w2 * d.x2 + b);
      if ((prob >= 0.5) === d.go) correct++;
    }

    let line: { x1: number; y1: number; x2: number; y2: number } | null = null;
    if (Math.abs(w2) > 0.05) {
      const yAt0 = -(b + w1 * 0) / w2;
      const yAt10 = -(b + w1 * 10) / w2;
      line = { x1: 0, y1: yAt0, x2: 10, y2: yAt10 };
    } else if (Math.abs(w1) > 0.05) {
      const xCut = -b / w1;
      line = { x1: xCut, y1: 0, x2: xCut, y2: 10 };
    }

    const toSvgPts = (pts: Pt[]) => pts.map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ');
    const goPoly = clipHalfPlane(w1, w2, b, true);
    const stayPoly = clipHalfPlane(w1, w2, b, false);

    let bestGoCorner: (typeof CORNERS)[number] | null = null;
    let bestGoVal = 0.05;
    let bestStayCorner: (typeof CORNERS)[number] | null = null;
    let bestStayVal = -0.05;
    for (const c of CORNERS) {
      const z = w1 * c.x + w2 * c.y + b;
      if (z > bestGoVal) {
        bestGoVal = z;
        bestGoCorner = c;
      }
      if (z < bestStayVal) {
        bestStayVal = z;
        bestStayCorner = c;
      }
    }

    return {
      correct,
      misses: BEACH_DAYS.length - correct,
      acc: Math.round((correct / BEACH_DAYS.length) * 100),
      line,
      goPoints: goPoly.length >= 3 ? toSvgPts(goPoly) : '',
      stayPoints: stayPoly.length >= 3 ? toSvgPts(stayPoly) : '',
      bestGoCorner,
      bestStayCorner,
    };
  }, [w1, w2, b]);

  const w2Sign = w2 >= 0 ? '+' : '-';
  const bSign = b >= 0 ? '+' : '-';
  const isSolved = evalRes.correct === BEACH_DAYS.length;

  const snapToSolution = () => {
    setW1Int(SOLUTION_STATE.w1Int);
    setW2Int(SOLUTION_STATE.w2Int);
    setBInt(SOLUTION_STATE.bInt);
  };

  const resetUnsolved = () => {
    setW1Int(INITIAL_STATE.w1Int);
    setW2Int(INITIAL_STATE.w2Int);
    setBInt(INITIAL_STATE.bInt);
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Inside a Single Artificial Neuron (Weights + Bias)
          </span>
        </div>

        <span
          className={`rounded-full px-3 py-0.5 font-mono text-xs font-semibold ${
            isSolved
              ? 'bg-[var(--color-domain-4)]/20 text-[var(--color-domain-4)]'
              : 'bg-[var(--color-domain-5)]/20 text-[var(--color-domain-5)]'
          }`}
        >
          {isSolved ? 'Solved! ' : ''}
          {evalRes.correct}/{BEACH_DAYS.length} correct ({evalRes.acc}%)
        </span>
      </div>

      {/* Clean plain-English formula strip above the plot */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-xs">
        <div className="font-mono font-semibold text-[var(--color-accent-text)]">
          Beach Score = {w1.toFixed(1)} × Temp {w2Sign} {Math.abs(w2).toFixed(1)} × Sun {bSign}{' '}
          {Math.abs(b).toFixed(1)}{' '}
          <span className="font-sans font-normal text-[var(--color-text-muted)]">(&gt; 0 means Go!)</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={snapToSolution}
            aria-pressed={isSolved}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isSolved
                ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)]'
            }`}
          >
            Snap to 12/12 Solution
          </button>
          <button
            type="button"
            onClick={resetUnsolved}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)]"
          >
            Reset
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 text-[11px] text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
            Great Beach Day
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
            Stay Home
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-3 w-3 rounded-full border-2 border-dashed border-[var(--color-domain-5)]"
              aria-hidden="true"
            />
            Wrong Guess (Miss)
          </span>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Single neuron straight decision boundary separating Go to Beach days from Stay Home days"
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {/* Subtle shaded half-plane decision regions */}
          <g clipPath={`url(#${clipId})`}>
            {evalRes.goPoints && (
              <polygon points={evalRes.goPoints} fill="var(--color-domain-4)" fillOpacity={0.14} />
            )}
            {evalRes.stayPoints && (
              <polygon points={evalRes.stayPoints} fill="var(--color-domain-6)" fillOpacity={0.14} />
            )}
          </g>

          {[0, 2.5, 5, 7.5, 10].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text
                x={PAD.left - 8}
                y={sy(v) + 4}
                textAnchor="end"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {v}
              </text>
              <text
                x={sx(v)}
                y={H - 22}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {v}
              </text>
            </g>
          ))}

          {/* Shaded region corner labels */}
          {evalRes.bestGoCorner && (
            <text
              x={sx(evalRes.bestGoCorner.x)}
              y={sy(evalRes.bestGoCorner.y)}
              textAnchor={evalRes.bestGoCorner.anchor}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--color-domain-4)"
            >
              GO TO BEACH
            </text>
          )}
          {evalRes.bestStayCorner && (
            <text
              x={sx(evalRes.bestStayCorner.x)}
              y={sy(evalRes.bestStayCorner.y)}
              textAnchor={evalRes.bestStayCorner.anchor}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--color-domain-6)"
            >
              STAY HOME
            </text>
          )}

          {/* Decision line clipped cleanly to plot */}
          {evalRes.line && (
            <g clipPath={`url(#${clipId})`}>
              <line
                x1={sx(evalRes.line.x1)}
                y1={sy(evalRes.line.y1)}
                x2={sx(evalRes.line.x2)}
                y2={sy(evalRes.line.y2)}
                stroke="var(--color-accent)"
                strokeWidth="3"
              />
            </g>
          )}

          {/* Data points with crisp amber miss rings */}
          {BEACH_DAYS.map((d) => {
            const pred = sigmoid(w1 * d.x1 + w2 * d.x2 + b) >= 0.5;
            const ok = pred === d.go;
            return (
              <g key={d.id}>
                {!ok && (
                  <circle
                    cx={sx(d.x1)}
                    cy={sy(d.x2)}
                    r={10.5}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2.2"
                    strokeDasharray="3.5 2.5"
                  />
                )}
                <circle
                  cx={sx(d.x1)}
                  cy={sy(d.x2)}
                  r={5.8}
                  fill={d.go ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
              </g>
            );
          })}

          {/* Axis labels */}
          <text
            x={PAD.left + PW / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Temperature (0 to 10)
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Sunshine (0 to 10)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w1Id} className="font-medium text-[var(--color-text)]">
                Temp Weight (w₁)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{w1.toFixed(1)}</span>
            </div>
            <input
              id={w1Id}
              type="range"
              min={-20}
              max={25}
              step={1}
              value={w1Int}
              onChange={(e) => setW1Int(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w2Id} className="font-medium text-[var(--color-text)]">
                Sun Weight (w₂)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{w2.toFixed(1)}</span>
            </div>
            <input
              id={w2Id}
              type="range"
              min={-20}
              max={25}
              step={1}
              value={w2Int}
              onChange={(e) => setW2Int(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={bId} className="font-medium text-[var(--color-text)]">
                Bias / Strictness (b)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{b.toFixed(1)}</span>
            </div>
            <input
              id={bId}
              type="range"
              min={-220}
              max={40}
              step={2}
              value={bInt}
              onChange={(e) => setBInt(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className={`mt-3 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-xs leading-relaxed ${
            isSolved
              ? 'border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/10 text-[var(--color-text)]'
              : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
          }`}
        >
          {isSolved ? (
            <span>
              <strong className="text-[var(--color-domain-4)]">Perfect 12/12!</strong> Every Beach Day sits cleanly
              inside the green zone and every Stay Home day sits in the coral zone. Notice how the two weights (w₁,
              w₂) tilt the angle of the line, while Bias (b) slides it across the chart to make the neuron more or
              less picky.
            </span>
          ) : (
            <span>
              <strong className="text-[var(--color-domain-5)]">
                {evalRes.misses} {evalRes.misses === 1 ? 'day still missed' : 'days still missed'} (dashed amber{' '}
                {evalRes.misses === 1 ? 'ring' : 'rings'}).
              </strong>{' '}
              Slide <strong>Bias (b)</strong> lower to push the boundary up toward the sunny days, and adjust{' '}
              <strong>Temp Weight (w₁)</strong> or <strong>Sun Weight (w₂)</strong> to rotate its tilt until all 12
              dots are cleanly separated.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
