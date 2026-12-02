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
const H = 276;
const PAD = { top: 44, right: 32, bottom: 52, left: 68 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LabelEncodingTrapLab() {
  const [encoding, setEncoding] = useState<'label' | 'onehot'>('label');

  // Fit a straight line to arbitrary alphabetical codes x = 1, 2, 3, 4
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
      ? `Fake spacing trap! Turning borough names into Camden = 1, Croydon = 2, Hackney = 3, Mayfair = 4 forces a straight-line model to assume home prices rise by a fixed alphabetical step, creating a £${labelFit.mae}k average miss (predicting £${labelFit.preds[1]}k for £340k Croydon!). Click "Clean: One-Hot Switches" above to fix it.`
      : `Fixed! One-Hot Encoding gives every borough its own independent 0/1 switch so the model learns each neighborhood's exact average price (£680k, £340k, £520k, £920k) with £0 encoding error.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{
              backgroundColor:
                encoding === 'label' ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
            }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Why Assigning 1, 2, 3, 4 Tricks Linear Models
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose categorical encoding method"
        >
          <button
            type="button"
            aria-pressed={encoding === 'label'}
            onClick={() => setEncoding('label')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
              encoding === 'label'
                ? 'border-[var(--color-domain-6)] bg-[color-mix(in_srgb,var(--color-domain-6)_20%,var(--color-bg))] text-[var(--color-text)]'
                : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Broken: Label Encoding (1, 2, 3, 4)
          </button>
          <button
            type="button"
            aria-pressed={encoding === 'onehot'}
            onClick={() => setEncoding('onehot')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
              encoding === 'onehot'
                ? 'border-[var(--color-domain-4)] bg-[color-mix(in_srgb,var(--color-domain-4)_20%,var(--color-bg))] text-[var(--color-text)]'
                : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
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
          role="img"
          aria-label="Average home prices by London borough showing straight-line failure under label encoding compared with exact independent fit under one-hot encoding"
        >
          {/* Y-axis caption */}
          <text
            x={PAD.left}
            y={18}
            textAnchor="start"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-subtle)"
          >
            Avg Home Price
          </text>

          {/* Compact inline legend */}
          <g transform={`translate(${W - PAD.right}, 14)`}>
            {encoding === 'label' ? (
              <>
                <circle cx={-304} cy={0} r={4.5} fill="var(--color-accent)" />
                <text x={-295} y={3.5} fontSize="10" fill="var(--color-text-muted)">
                  True Avg
                </text>
                <line
                  x1={-232}
                  y1={0}
                  x2={-212}
                  y2={0}
                  stroke="var(--color-domain-6)"
                  strokeWidth="2.5"
                />
                <text x={-206} y={3.5} fontSize="10" fill="var(--color-text-muted)">
                  Forced Straight Line
                </text>
                <line
                  x1={-88}
                  y1={0}
                  x2={-68}
                  y2={0}
                  stroke="var(--color-domain-5)"
                  strokeWidth="2.2"
                  strokeDasharray="4 3"
                />
                <text x={-62} y={3.5} fontSize="10" fill="var(--color-text-muted)">
                  Miss Error
                </text>
              </>
            ) : (
              <>
                <circle cx={-232} cy={0} r={4.5} fill="var(--color-accent)" />
                <text x={-223} y={3.5} fontSize="10" fill="var(--color-text-muted)">
                  True Avg
                </text>
                <rect
                  x={-162}
                  y={-5}
                  width={14}
                  height={10}
                  rx={2.5}
                  fill="var(--color-domain-4)"
                  fillOpacity={0.25}
                  stroke="var(--color-domain-4)"
                  strokeWidth="1.5"
                />
                <text x={-142} y={3.5} fontSize="10" fill="var(--color-text-muted)">
                  Independent Borough Fit
                </text>
              </>
            )}
          </g>

          {/* Horizontal gridlines */}
          {[300, 500, 700, 900].map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke="var(--color-border-subtle)"
              />
              <text
                x={PAD.left - 10}
                y={sy(v) + 4}
                textAnchor="end"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                £{v}k
              </text>
            </g>
          ))}

          {/* Baseline axis */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={PAD.top + PH}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
          />

          {/* Forced linear line in label mode */}
          {encoding === 'label' && (
            <line
              x1={sx(0)}
              y1={sy(labelFit.preds[0])}
              x2={sx(3)}
              y2={sy(labelFit.preds[3])}
              stroke="var(--color-domain-6)"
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
                  <line
                    x1={x}
                    x2={x}
                    y1={trueY}
                    y2={predY}
                    stroke="var(--color-domain-5)"
                    strokeWidth="2.2"
                    strokeDasharray="4 3"
                  />
                )}

                {/* One-hot independent prediction bar */}
                {encoding === 'onehot' && (
                  <rect
                    x={Number((x - 26).toFixed(1))}
                    y={trueY}
                    width={52}
                    height={Number((PAD.top + PH - trueY).toFixed(1))}
                    rx={5}
                    fill="var(--color-domain-4)"
                    fillOpacity={0.22}
                    stroke="var(--color-domain-4)"
                    strokeWidth="2"
                  />
                )}

                {/* Predicted dot */}
                {encoding === 'label' && (
                  <circle
                    cx={x}
                    cy={predY}
                    r={5}
                    fill="var(--color-domain-6)"
                    stroke="var(--color-bg)"
                    strokeWidth="1.5"
                  />
                )}

                {/* True price dot */}
                <circle
                  cx={x}
                  cy={trueY}
                  r={6.5}
                  fill="var(--color-accent)"
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
                <text
                  x={x}
                  y={trueY - 12}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontFamily="var(--font-mono)"
                  fontWeight="700"
                  fill="var(--color-text)"
                >
                  £{b.truePriceK}k
                </text>

                {/* X-axis borough name and plain-English sub-label */}
                <text
                  x={x}
                  y={H - 26}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontWeight="600"
                  fill="var(--color-text)"
                >
                  {b.name}
                </text>
                <text
                  x={x}
                  y={H - 9}
                  textAnchor="middle"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill={encoding === 'label' ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                >
                  {encoding === 'label' ? `code = ${i + 1}` : 'own switch'}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Footer */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">
            Average Encoding Error:{' '}
            <strong
              className={
                encoding === 'label'
                  ? 'text-[var(--color-domain-6)]'
                  : 'text-[var(--color-domain-4)]'
              }
            >
              £{encoding === 'label' ? labelFit.mae : 0}k
            </strong>
          </span>
          <span className="text-[var(--color-text-subtle)]">
            {encoding === 'label'
              ? '1 numeric column (fake order)'
              : '4 independent switches (no fake order)'}
          </span>
        </div>

        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
