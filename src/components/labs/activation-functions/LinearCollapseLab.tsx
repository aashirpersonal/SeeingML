import { useId, useMemo, useState } from 'react';

const W = 680;
const H = 252;
const PAD = { top: 20, right: 24, bottom: 48, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const Y_MIN = -1.5;
const Y_MAX = 5.2;
const X_TICKS = [
  { val: -4, label: '66°F (-4)' },
  { val: -2, label: '68°F (-2)' },
  { val: 0, label: '70°F (Ideal)' },
  { val: 2, label: '72°F (+2)' },
  { val: 4, label: '74°F (+4)' },
] as const;
const Y_TICKS = [0, 1, 2, 3, 4, 5] as const;

export function LinearCollapseLab() {
  const [useRelu, setUseRelu] = useState(false);
  const [w1Int, setW1Int] = useState(15); // / 10 -> 1.5
  const [w2Int, setW2Int] = useState(12); // / 10 -> 1.2
  const [biasInt, setBiasInt] = useState(0); // / 10 -> 0.0
  const w1Id = useId();
  const w2Id = useId();
  const biasId = useId();
  const clipId = useId();

  const w1 = w1Int / 10;
  const w2 = w2Int / 10;
  const bias = biasInt / 10;

  const sx = (x: number) => Number((PAD.left + ((x + 4) / 8) * PW).toFixed(1));
  const sy = (y: number) =>
    Number((PAD.top + ((Y_MAX - y) / (Y_MAX - Y_MIN)) * PH).toFixed(1));

  const paths = useMemo(() => {
    const target: string[] = [];
    const net: string[] = [];
    let errAbs = 0;
    const N = 80;
    for (let i = 0; i <= N; i++) {
      const x = -4 + (i / N) * 8;
      // Everyday V-shape: Room Discomfort = distance from ideal 70°F (|x|)
      const yt = Math.abs(x);
      // Same exact 2-layer architecture in BOTH modes:
      // Layer 1 has a Warm sensor (w1 * x) and a Cool sensor (-x).
      // Layer 2 combines them as: w2 * h1 + h2 + bias.
      const h1Raw = w1 * x;
      const h2Raw = -x;
      const h1 = useRelu ? Math.max(0, h1Raw) : h1Raw;
      const h2 = useRelu ? Math.max(0, h2Raw) : h2Raw;
      const yn = w2 * h1 + h2 + bias;

      target.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(yt)}`);
      net.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(yn)}`);
      errAbs += Math.abs(yt - yn);
    }
    return {
      target: target.join(' '),
      net: net.join(' '),
      avgError: Number((errAbs / (N + 1)).toFixed(2)),
    };
  }, [useRelu, w1, w2, bias]);

  const effectiveSlope = Number((w2 * w1 - 1).toFixed(2));
  // With positive w1 the cold slope is -1. The warm slope is w1*w2.
  const isPerfectMatch = useRelu && biasInt === 0 && w1Int > 0 && w1Int * w2Int === 100;
  const biasTerm = `${bias >= 0 ? '+' : '-'} ${Math.abs(bias).toFixed(1)}`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: useRelu ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Room Discomfort vs. Thermostat (Linear Collapse)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Toggle activation function"
        >
          <button
            type="button"
            aria-pressed={!useRelu}
            onClick={() => setUseRelu(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              !useRelu ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            No Activation (Pure Linear)
          </button>
          <button
            type="button"
            aria-pressed={useRelu}
            onClick={() => setUseRelu(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              useRelu ? 'bg-[var(--color-domain-4)] text-[var(--color-bg)]' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Turn On ReLU Hinge
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-domain-4)]">
              <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]" aria-hidden="true" />
              Real Room Discomfort (V-Curve)
            </span>
            <span
              className="inline-flex items-center gap-1.5 font-medium"
              style={{ color: useRelu ? 'var(--color-accent-text)' : 'var(--color-domain-6)' }}
            >
              <span
                className="inline-block h-0.5 w-4 rounded-full"
                style={{ background: useRelu ? 'var(--color-accent)' : 'var(--color-domain-6)' }}
                aria-hidden="true"
              />
              {useRelu
                ? '2-Layer Network with ReLU'
                : `Collapsed to 1 Line (y = ${effectiveSlope.toFixed(2)}x ${biasTerm})`}
            </span>
          </div>
          <span
            className="rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 font-mono text-[11px] font-semibold"
            style={{ color: isPerfectMatch ? 'var(--color-domain-4)' : 'var(--color-text)' }}
          >
            Avg Error: {paths.avgError.toFixed(2)}
          </span>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Room discomfort V-curve compared with a 2-layer neural network with and without ReLU activation"
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {Y_TICKS.map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke={v === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
              />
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
            </g>
          ))}

          <line
            x1={sx(0)}
            x2={sx(0)}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
            strokeDasharray="3 3"
          />

          {X_TICKS.map((t) => (
            <text
              key={t.val}
              x={sx(t.val)}
              y={PAD.top + PH + 16}
              textAnchor="middle"
              fontSize="10"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {t.label}
            </text>
          ))}

          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Room Discomfort
          </text>

          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="500"
            fill="var(--color-text-muted)"
          >
            Thermostat Setting (Distance from Ideal 70°F)
          </text>

          <g clipPath={`url(#${clipId})`}>
            <path
              d={paths.target}
              fill="none"
              stroke="var(--color-domain-4)"
              strokeWidth="2.4"
              strokeDasharray="6 4"
            />
            <path
              d={paths.net}
              fill="none"
              stroke={useRelu ? 'var(--color-accent)' : 'var(--color-domain-6)'}
              strokeWidth="2.8"
            />
          </g>

          <circle
            cx={sx(0)}
            cy={sy(0)}
            r={4}
            fill="var(--color-domain-4)"
            stroke="var(--color-bg)"
            strokeWidth="1.5"
          />
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w1Id} className="font-medium text-[var(--color-text)]">
                Layer 1 Weight (w1)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{w1.toFixed(1)}</span>
            </div>
            <input
              id={w1Id}
              type="range"
              min={-20}
              max={20}
              step={1}
              value={w1Int}
              onChange={(e) => setW1Int(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w2Id} className="font-medium text-[var(--color-text)]">
                Layer 2 Weight (w2)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{w2.toFixed(1)}</span>
            </div>
            <input
              id={w2Id}
              type="range"
              min={-20}
              max={20}
              step={1}
              value={w2Int}
              onChange={(e) => setW2Int(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={biasId} className="font-medium text-[var(--color-text)]">
                Vertical Shift (Bias)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{bias.toFixed(1)}</span>
            </div>
            <input
              id={biasId}
              type="range"
              min={-20}
              max={30}
              step={1}
              value={biasInt}
              onChange={(e) => setBiasInt(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {!useRelu ? (
            <>
              <strong className="text-[var(--color-text)]">Stuck as a straight line (Avg Error = {paths.avgError.toFixed(2)}):</strong>{' '}
              Both layers combine into one line with slope {effectiveSlope.toFixed(2)}. Can you make that line rise
              on both sides of 70°F? Compare it with <strong>Turn On ReLU Hinge</strong>.
            </>
          ) : isPerfectMatch ? (
            <>
              <strong className="text-[var(--color-domain-4)]">Exact match (Avg Error = 0.00).</strong>{' '}
              The centre is at zero and the two slopes are −1 and +1. Can a different pair of weights give the same curve?
            </>
          ) : (
            <>
              <strong className="text-[var(--color-text)]">Avg Error = {paths.avgError.toFixed(2)}</strong>{' '}
              {w1Int < 0
                ? 'Both hidden units now respond to cold. Which sign for w1 lets the first unit respond to heat?'
                : w1Int === 0 || w2Int === 0
                  ? 'A zero weight blocks the first unit’s contribution. What will happen above 70°F?'
                  : biasInt !== 0
                    ? 'Check the prediction at 70°F. Both hidden units output zero there, so only the bias remains.'
                    : `The cold side matches. The slope on the warm side is w1 × w2 = ${(w1 * w2).toFixed(2)}. What slope does the target need?`}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
