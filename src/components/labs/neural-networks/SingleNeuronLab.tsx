import { useId, useMemo, useState } from 'react';
import { BEACH_DAYS, sigmoid } from '@lib/utils/neuralNetworks';

const W = 680;
const H = 250;
const PAD = { top: 20, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function SingleNeuronLab() {
  // Integer slider values (divided by 10 -> exact SSR/client parity)
  const [w1Int, setW1Int] = useState(12);
  const [w2Int, setW2Int] = useState(10);
  const [bInt, setBInt] = useState(-120);

  const w1Id = useId();
  const w2Id = useId();
  const bId = useId();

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
    // Decision boundary line: w1*x1 + w2*x2 + b = 0
    let line: { x1: number; y1: number; x2: number; y2: number } | null = null;
    if (Math.abs(w2) > 0.05) {
      const yAt0 = -(b + w1 * 0) / w2;
      const yAt10 = -(b + w1 * 10) / w2;
      line = { x1: 0, y1: yAt0, x2: 10, y2: yAt10 };
    } else if (Math.abs(w1) > 0.05) {
      const xCut = -b / w1;
      line = { x1: xCut, y1: 0, x2: xCut, y2: 10 };
    }
    return { correct, acc: Math.round((correct / BEACH_DAYS.length) * 100), line };
  }, [w1, w2, b]);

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
            evalRes.correct === BEACH_DAYS.length
              ? 'bg-[#4aaa80]/20 text-[var(--color-domain-4)]'
              : 'bg-[#d4904a]/20 text-[#d4904a]'
          }`}
        >
          Accuracy: {evalRes.correct}/{BEACH_DAYS.length} ({evalRes.acc}%)
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Single neuron linear decision boundary on temperature vs sunshine beach days">
          <defs>
            <clipPath id="nn-neuron-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {[0, 2.5, 5, 7.5, 10].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
              <text x={sx(v)} y={H - 18} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}

          {/* Decision line clipped cleanly to plot */}
          {evalRes.line && (
            <g clipPath="url(#nn-neuron-clip)">
              <line
                x1={sx(evalRes.line.x1)}
                y1={sy(evalRes.line.y1)}
                x2={sx(evalRes.line.x2)}
                y2={sy(evalRes.line.y2)}
                stroke="var(--color-accent)"
                strokeWidth="2.8"
              />
            </g>
          )}

          {BEACH_DAYS.map((d) => {
            const pred = sigmoid(w1 * d.x1 + w2 * d.x2 + b) >= 0.5;
            const ok = pred === d.go;
            return (
              <g key={d.id}>
                {!ok && (
                  <circle cx={sx(d.x1)} cy={sy(d.x2)} r={10} fill="none" stroke="#c45c5c" strokeWidth="1.8" strokeDasharray="3 2" />
                )}
                <circle
                  cx={sx(d.x1)}
                  cy={sy(d.x2)}
                  r={5.5}
                  fill={d.go ? '#4aaa80' : '#c45c5c'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
              </g>
            );
          })}

          <text x={PAD.left + 8} y={PAD.top + 15} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
            z = {w1.toFixed(1)}·Temp + {w2.toFixed(1)}·Sun + ({b.toFixed(1)})
          </text>
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Temperature (X) vs. Sunshine (Y) · Green = Great Beach Day · Coral = Stay Indoors
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w1Id} className="font-medium text-[var(--color-text)]">Temp Weight (w₁)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{w1.toFixed(1)}</span>
            </div>
            <input id={w1Id} type="range" min={-20} max={25} step={1} value={w1Int} onChange={(e) => setW1Int(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w2Id} className="font-medium text-[var(--color-text)]">Sun Weight (w₂)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{w2.toFixed(1)}</span>
            </div>
            <input id={w2Id} type="range" min={-20} max={25} step={1} value={w2Int} onChange={(e) => setW2Int(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={bId} className="font-medium text-[var(--color-text)]">Bias / Strictness (b)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{b.toFixed(1)}</span>
            </div>
            <input id={bId} type="range" min={-220} max={40} step={2} value={bInt} onChange={(e) => setBInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {evalRes.correct === BEACH_DAYS.length
            ? 'Perfect 12/12! Weights (w₁, w₂) rotate the tilt of the line by deciding which clue matters more, while Bias (b) slides the entire line up or down to set how picky the neuron is before firing.'
            : 'Keep tweaking w₁, w₂, and Bias b to remove the dashed miss rings. Notice how a single artificial neuron is mathematically identical to Logistic Regression: it can ONLY draw one straight line!'}
        </p>
      </div>
    </div>
  );
}
