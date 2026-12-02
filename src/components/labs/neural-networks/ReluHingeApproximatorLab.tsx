import { useMemo, useState } from 'react';
import { reluApprox, targetWave } from '@lib/utils/neuralNetworks';

const W = 680;
const H = 264;
const PAD = { top: 20, right: 24, bottom: 48, left: 58 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const X_TICKS = [
  { x: 0, label: '6 AM' },
  { x: 2.5, label: '9 AM' },
  { x: 5, label: '12 PM' },
  { x: 7.5, label: '3 PM' },
  { x: 10, label: '6 PM' },
] as const;

const Y_TICKS = [0, 25, 50, 75, 100] as const;

// Exact interior ReLU bend locations matching reluApprox()
const HINGE_KNOTS: Record<1 | 2 | 4 | 8, readonly number[]> = {
  1: [],
  2: [4.6],
  4: [2.5, 5.2, 7.8],
  8: [1.25, 2.5, 3.75, 5.0, 6.25, 7.5, 8.75],
};

export function ReluHingeApproximatorLab() {
  const [nUnits, setNUnits] = useState<1 | 2 | 4 | 8>(1);

  const sx = (x: number) => Number((PAD.left + (x / 10) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((100 - y) / 100) * PH).toFixed(1));

  const data = useMemo(() => {
    const trueCoords: Array<{ x: number; y: number }> = [];
    const approxCoords: Array<{ x: number; y: number }> = [];
    let absErr = 0;
    const N = 80;

    for (let i = 0; i <= N; i++) {
      const x = (i / N) * 10;
      const yt = targetWave(x);
      const ya = reluApprox(x, nUnits);
      trueCoords.push({ x: sx(x), y: sy(yt) });
      approxCoords.push({ x: sx(x), y: sy(ya) });
      absErr += Math.abs(yt - ya);
    }

    const truePath = trueCoords.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x} ${pt.y}`).join(' ');
    const approxPath = approxCoords.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x} ${pt.y}`).join(' ');

    const gapReverse = [...approxCoords]
      .reverse()
      .map((pt) => `L ${pt.x} ${pt.y}`)
      .join(' ');
    const errorGapPath = `${truePath} ${gapReverse} Z`;

    const hinges = HINGE_KNOTS[nUnits].map((kx) => ({
      kx,
      cx: sx(kx),
      cy: sy(reluApprox(kx, nUnits)),
    }));

    const avgError = Number((absErr / (N + 1)).toFixed(1));
    return { truePath, approxPath, errorGapPath, hinges, avgError };
  }, [nUnits]);

  const badgeClass =
    data.avgError <= 2.5
      ? 'bg-[var(--color-domain-4)]/20 text-[var(--color-domain-4)]'
      : data.avgError <= 8
        ? 'bg-[var(--color-accent)]/20 text-[var(--color-accent-text)]'
        : 'bg-[var(--color-domain-5)]/20 text-[var(--color-domain-5)]';

  const stepPrompt =
    nUnits === 1
      ? 'Step 1: One rigid stick cannot follow a sunny-to-cloudy day. Add hidden neurons to insert bendable hinges:'
      : nUnits === 2
        ? 'One hinge joint folds the stick into a roof shape. Click 4 or 8 Hidden Neurons to hug the afternoon dip:'
        : nUnits === 4
          ? 'Three hinge joints now fold smoothly over both the morning peak and cloudy dip. Try 8 Hidden Neurons:'
          : 'Seven hinge joints bend 8 connected straight sticks right along the true solar curve!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Solar Panel Power vs. Hour of Day (Bending ReLU Hinges)
          </span>
        </div>

        <span className={`rounded-full px-3 py-0.5 font-mono text-xs font-semibold ${badgeClass}`}>
          {data.avgError <= 2.5 ? 'Close Fit! ' : ''}Avg Error: {data.avgError.toFixed(1)}
        </span>
      </div>

      {/* Guided control strip */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5">
        <span className="text-xs text-[var(--color-text-muted)]">{stepPrompt}</span>

        <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose number of hidden neurons">
          {([1, 2, 4, 8] as const).map((n) => (
            <button
              key={n}
              type="button"
              aria-pressed={nUnits === n}
              onClick={() => setNUnits(n)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                nUnits === n
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {n === 1 ? '1 Neuron (Straight)' : `${n} Hidden Neurons`}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        {/* Clean legend strip above the chart */}
        <div className="mb-2 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 text-[11px] text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
              aria-hidden="true"
            />
            True Solar Power
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            Network ({nUnits} {nUnits === 1 ? 'Straight Stick' : 'Hinged Sticks'})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-full border-2 border-[var(--color-accent)] bg-[var(--color-bg)]"
              aria-hidden="true"
            />
            Hinge Joint ({data.hinges.length})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-3.5 rounded-[2px] bg-[var(--color-domain-5)]/30"
              aria-hidden="true"
            />
            Error Gap
          </span>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Solar panel power curve from 6 AM to 6 PM approximated by ${nUnits} ReLU hidden neurons with average error ${data.avgError}`}
        >
          {/* Horizontal gridlines & Y ticks */}
          {Y_TICKS.map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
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

          {/* Vertical gridlines & X hour ticks */}
          {X_TICKS.map((t) => (
            <g key={t.label}>
              <line x1={sx(t.x)} x2={sx(t.x)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text
                x={sx(t.x)}
                y={H - 24}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {t.label}
              </text>
            </g>
          ))}

          {/* Shaded error area between true solar power and network prediction */}
          <path d={data.errorGapPath} fill="var(--color-domain-5)" fillOpacity={0.14} />

          {/* Target smooth solar power curve */}
          <path
            d={data.truePath}
            fill="none"
            stroke="var(--color-domain-4)"
            strokeWidth="2.6"
            strokeDasharray="6 4"
          />

          {/* Piecewise-linear folded ReLU curve */}
          <path
            d={data.approxPath}
            fill="none"
            stroke="var(--color-accent)"
            strokeWidth="3"
            strokeLinejoin="round"
          />

          {/* Visible hinge-joint dots on the folded purple line */}
          {data.hinges.map((h) => (
            <g key={h.kx}>
              <circle cx={h.cx} cy={h.cy} r={8.5} fill="var(--color-accent)" fillOpacity={0.22} />
              <circle
                cx={h.cx}
                cy={h.cy}
                r={4.6}
                fill="var(--color-bg)"
                stroke="var(--color-accent)"
                strokeWidth="2.4"
              />
            </g>
          ))}

          {/* Helpful callout pill pointing to the first hinge joint when nUnits === 2 */}
          {nUnits === 2 && data.hinges[0] && (
            <g>
              <line
                x1={data.hinges[0].cx + 8}
                y1={data.hinges[0].cy - 6}
                x2={data.hinges[0].cx + 26}
                y2={data.hinges[0].cy - 20}
                stroke="var(--color-accent)"
                strokeWidth="1.4"
              />
              <rect
                x={data.hinges[0].cx + 26}
                y={data.hinges[0].cy - 33}
                width={88}
                height={22}
                rx={6}
                fill="var(--color-bg)"
                stroke="var(--color-accent)"
                strokeWidth="1.3"
              />
              <text
                x={data.hinges[0].cx + 70}
                y={data.hinges[0].cy - 18}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="var(--color-accent-text)"
              >
                Hinge Joint
              </text>
            </g>
          )}

          {/* Axis labels */}
          <text
            x={PAD.left + PW / 2}
            y={H - 6}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Hour of Day (6 AM to 6 PM)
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
            Power Output
          </text>
        </svg>
      </div>

      {/* Reactive plain-English takeaway banner */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div
          aria-live="polite"
          className={`rounded-[var(--radius-md)] border px-3.5 py-2.5 text-xs leading-relaxed ${
            nUnits === 8
              ? 'border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/10 text-[var(--color-text)]'
              : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
          }`}
        >
          {nUnits === 1 && (
            <span>
              <strong className="text-[var(--color-domain-5)]">
                1 Neuron, 0 hinges (Avg Error: {data.avgError.toFixed(1)}):
              </strong>{' '}
              One neuron can only draw a single rigid straight stick across the day. It completely misses both the
              sunny morning surge around 9 AM and the cloudy dip around 3 PM, leaving a huge shaded error gap.
            </span>
          )}
          {nUnits === 2 && (
            <span>
              <strong className="text-[var(--color-accent-text)]">
                2 Hidden Neurons, 1 hinge joint (Avg Error: {data.avgError.toFixed(1)}):
              </strong>{' '}
              Adding a second ReLU neuron drops a purple hinge dot near noon, folding the straight stick into a
              two-piece tent shape that begins climbing toward the morning sun.
            </span>
          )}
          {nUnits === 4 && (
            <span>
              <strong className="text-[var(--color-accent-text)]">
                4 Hidden Neurons, 3 hinge joints (Avg Error: {data.avgError.toFixed(1)}):
              </strong>{' '}
              Four connected straight sticks now bend cleanly over both the 9 AM solar peak and the cloudy 3 PM
              valley, slashing the average error all the way down to {data.avgError.toFixed(1)}!
            </span>
          )}
          {nUnits === 8 && (
            <span>
              <strong className="text-[var(--color-domain-4)]">
                8 Hidden Neurons, 7 hinge joints (Avg Error: {data.avgError.toFixed(1)}):
              </strong>{' '}
              Eight short straight sticks linked by 7 hinge joints trace the smooth solar power curve almost
              perfectly! This is the visual heart of the <strong>Universal Approximation Theorem</strong>: connecting
              enough hinged ReLU sticks can match practically any smooth curve.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
