import { useMemo, useState } from 'react';

interface BoroughStat {
  readonly name: string;
  readonly truePriceK: number;
}

// Alphabetical order deliberately mixes expensive and affordable boroughs
const BOROUGHS: readonly BoroughStat[] = [
  { name: 'Camden', truePriceK: 680 },
  { name: 'Croydon', truePriceK: 340 },
  { name: 'Hackney', truePriceK: 520 },
  { name: 'Mayfair', truePriceK: 920 },
];

const W = 680;
const H = 250;
const PAD = { top: 28, right: 32, bottom: 48, left: 64 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LabelEncodingTrapLab() {
  const [encoding, setEncoding] = useState<'label' | 'onehot'>('label');

  // Fit OLS straight line to arbitrary alphabetical codes x = 1, 2, 3, 4
  const labelFit = useMemo(() => {
    const xs = [1, 2, 3, 4];
    const ys = BOROUGHS.map((b) => b.truePriceK);
    const mx = 2.5;
    const my = ys.reduce((a, b) => a + b, 0) / 4;
    let num = 0;
    let den = 0;
    for (let i = 0; i < 4; i++) {
      num += (xs[i] - mx) * (ys[i] - my);
      den += (xs[i] - mx) ** 2;
    }
    const slope = num / den;
    const intercept = my - slope * mx;
    const preds = xs.map((x) => Math.round(intercept + slope * x));
    const mae = Math.round(
      preds.reduce((acc, p, i) => acc + Math.abs(p - ys[i]), 0) / 4,
    );
    return { slope, intercept, preds, mae };
  }, []);

  const sx = (idx: number) => Number((PAD.left + ((idx + 0.5) / 4) * PW).toFixed(1));
  const sy = (k: number) => Number((PAD.top + ((1050 - k) / (1050 - 200)) * PH).toFixed(1));

  const reaction =
    encoding === 'label'
      ? `Broken fake math! Turning borough names into Camden=1, Croydon=2, Hackney=3, Mayfair=4 forces a linear model to assume prices rise by a constant step alphabetically, creating a massive £${labelFit.mae}k average miss (predicting £${labelFit.preds[1]}k for £340k Croydon!).`
      : `Fixed! One-Hot Encoding gives every borough its own independent 0/1 switch so the model learns each neighbourhood's exact price (£680k, £340k, £520k, £920k) with £0 encoding error!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Why Assigning 1, 2, 3, 4 Tricks Linear Models
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose categorical encoding method">
          <button
            type="button"
            aria-pressed={encoding === 'label'}
            onClick={() => setEncoding('label')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              encoding === 'label'
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Broken: Label Encoding (1,2,3,4)
          </button>
          <button
            type="button"
            aria-pressed={encoding === 'onehot'}
            onClick={() => setEncoding('onehot')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              encoding === 'onehot'
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Clean: One-Hot Switches
          </button>
        </div>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Average flat prices by London borough showing straight line failure under label encoding versus exact fit under one-hot encoding"
        >
          {[300, 500, 700, 900].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 10} y={sy(v) + 4} textAnchor="end" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                £{v}k
              </text>
            </g>
          ))}

          {/* Forced linear line in label mode */}
          {encoding === 'label' && (
            <line
              x1={sx(0)}
              y1={sy(labelFit.preds[0])}
              x2={sx(3)}
              y2={sy(labelFit.preds[3])}
              stroke="#c45c5c"
              strokeWidth="2.8"
            />
          )}

          {BOROUGHS.map((b, i) => {
            const x = sx(i);
            const trueY = sy(b.truePriceK);
            const predVal = encoding === 'label' ? labelFit.preds[i] : b.truePriceK;
            const predY = sy(predVal);
            return (
              <g key={b.name}>
                {/* Miss line */}
                {encoding === 'label' && (
                  <line x1={x} x2={x} y1={trueY} y2={predY} stroke="#d4904a" strokeWidth="2.2" strokeDasharray="4 3" />
                )}

                {/* One-hot independent prediction bar */}
                {encoding === 'onehot' && (
                  <rect
                    x={Number((x - 24).toFixed(1))}
                    y={trueY}
                    width={48}
                    height={Number((PAD.top + PH - trueY).toFixed(1))}
                    rx={5}
                    fill="#4aaa80"
                    fillOpacity={0.22}
                    stroke="#4aaa80"
                    strokeWidth="2"
                  />
                )}

                {/* Predicted dot */}
                {encoding === 'label' && (
                  <circle cx={x} cy={predY} r={5} fill="#c45c5c" stroke="var(--color-bg)" strokeWidth="1.5" />
                )}

                {/* True price dot */}
                <circle cx={x} cy={trueY} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
                <text x={x} y={trueY - 12} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fontWeight="700" fill="var(--color-text)">
                  £{b.truePriceK}k
                </text>

                <text x={x} y={H - 22} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--color-text)">
                  {b.name}
                </text>
                <text x={x} y={H - 6} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {encoding === 'label' ? `code = ${i + 1}` : `[${BOROUGHS.map((_, j) => (j === i ? 1 : 0)).join(',')}]`}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Footer */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div className="mb-2 flex items-center justify-between font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">
            Average Encoding Error:{' '}
            <strong className={encoding === 'label' ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
              £{encoding === 'label' ? labelFit.mae : 0}k
            </strong>
          </span>
          <span className="text-[var(--color-text-subtle)]">
            {encoding === 'label' ? '1 numeric column (fake order)' : '4 binary switch columns (independent)'}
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
