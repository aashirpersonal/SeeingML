import { useState } from 'react';
import { SVM_NOISY } from '@lib/utils/svm';

const W = 680;
const H = 282;
const PAD = { top: 20, right: 24, bottom: 44, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const PRESETS = {
  low: {
    buttonLabel: 'C = 0.1 (Forgiving)',
    x1: 0, y1: 99, x2: 99, y2: 0,
    upX1: 14, upY1: 100, upX2: 100, upY2: 14,
    dnX1: 0, dnY1: 84, dnX2: 84, dnY2: 0,
    margin: '21.2 units (Wide)',
    insideStreet: '2 tolerated',
    testAcc: '93% (Calm & Reliable)',
    note: 'Forgiving C = 0.1 prioritizes keeping the safety street wide (21.2 units). It happily tolerates 2 dots stepping inside the buffer rather than bending the entire highway around one noisy Defect outlier.',
  },
  mid: {
    buttonLabel: 'C = 1.0 (Balanced)',
    x1: 0, y1: 100, x2: 89.3, y2: 0,
    upX1: 9.8, upY1: 100, upX2: 99.1, upY2: 0,
    dnX1: 0, dnY1: 89, dnX2: 79.5, dnY2: 0,
    margin: '14.7 units (Moderate)',
    insideStreet: '1 inside, 1 outlier',
    testAcc: '91% (Balanced)',
    note: 'Balanced C = 1.0 tightens the street slightly (14.7 units) to fit the main clusters closely while still refusing to warp the boundary for the single noisy outlier in Pass territory.',
  },
  high: {
    buttonLabel: 'C = 50 (Strict)',
    x1: 30.2, y1: 100, x2: 94.5, y2: 0,
    upX1: 34.0, upY1: 100, upX2: 98.3, upY2: 0,
    dnX1: 26.4, dnY1: 100, dnX2: 90.7, dnY2: 0,
    margin: '6.4 units (Razor Thin!)',
    insideStreet: '0 inside (Warped!)',
    testAcc: '76% (Overfit to 1 Outlier!)',
    note: 'Strict C = 50 acts like a perfectionist: it shoves the highway sharply up-right just to get that ONE noisy coral outlier onto the Defect side, squeezing the street down to 6.4 units and potentially hurting predictions on new chips.',
  },
} as const;

type CKey = keyof typeof PRESETS;

export function SoftMarginCLab() {
  const [cKey, setCKey] = useState<CKey>('low');
  const active = PRESETS[cKey];

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const streetColor = cKey === 'high' ? 'var(--color-domain-6)' : 'var(--color-domain-4)';
  const polyPts = `${sx(active.upX1)},${sy(active.upY1)} ${sx(active.upX2)},${sy(active.upY2)} ${sx(active.dnX2)},${sy(active.dnY2)} ${sx(active.dnX1)},${sy(active.dnY1)}`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Soft-Margin Strictness (The C Dial)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Mode:{' '}
          <strong className={cKey === 'high' ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
            {active.buttonLabel}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Soft margin SVM street for ${active.buttonLabel} plotting Chip Voltage versus Chip Temperature`}
        >
          <defs>
            <clipPath id="svm-c-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={sx(v)} y={PAD.top + PH + 14} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
                {v}
              </text>
              <text x={PAD.left - 8} y={sy(v) + 3.5} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="var(--color-border)" strokeWidth="1" />

          <g clipPath="url(#svm-c-clip)">
            <polygon points={polyPts} fill={streetColor} fillOpacity={0.14} />
            <line
              x1={sx(active.upX1)}
              y1={sy(active.upY1)}
              x2={sx(active.upX2)}
              y2={sy(active.upY2)}
              stroke={streetColor}
              strokeDasharray="5 4"
              strokeWidth="1.6"
            />
            <line
              x1={sx(active.dnX1)}
              y1={sy(active.dnY1)}
              x2={sx(active.dnX2)}
              y2={sy(active.dnY2)}
              stroke={streetColor}
              strokeDasharray="5 4"
              strokeWidth="1.6"
            />
            <line
              x1={sx(active.x1)}
              y1={sy(active.y1)}
              x2={sx(active.x2)}
              y2={sy(active.y2)}
              stroke={streetColor}
              strokeWidth="2.8"
            />
          </g>

          {SVM_NOISY.map((p) => (
            <g key={p.id}>
              {p.id === 'n7' && (
                <>
                  <circle
                    cx={sx(p.x)}
                    cy={sy(p.y)}
                    r={11}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2.1"
                    strokeDasharray="3 2"
                  />
                  <text
                    x={sx(p.x) + 14}
                    y={sy(p.y) - 9}
                    fontSize="9.5"
                    fontWeight="600"
                    fill="var(--color-domain-5)"
                  >
                    Noisy outlier
                  </text>
                </>
              )}
              <circle
                cx={sx(p.x)}
                cy={sy(p.y)}
                r={5.2}
                fill={p.label === 1 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                stroke="var(--color-bg)"
                strokeWidth="1.8"
              />
            </g>
          ))}

          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Chip Voltage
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
            Chip Temperature
          </text>
        </svg>

        <div className="mt-2.5 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
            Pass Chip
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
            Defect Chip
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-2 border-dashed border-[var(--color-domain-5)]" aria-hidden="true" />
            Noisy Outlier
          </span>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2 text-[11px] font-medium text-[var(--color-text-subtle)]">
          Turn strictness C up from Forgiving to Strict and watch how the highway reacts to the ringed outlier:
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose C strictness level">
          {(['low', 'mid', 'high'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={cKey === k}
              onClick={() => setCKey(k)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors ${
                cKey === k
                  ? k === 'high'
                    ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                    : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {PRESETS[k].buttonLabel}
            </button>
          ))}
        </div>

        <div className="mt-3 grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--color-text-subtle)]">
              Margin Width
            </div>
            <div className="mt-0.5 font-mono font-bold text-[var(--color-text)]">{active.margin}</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--color-text-subtle)]">
              Dots Inside Street
            </div>
            <div className="mt-0.5 font-mono font-bold text-[var(--color-text)]">{active.insideStreet}</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--color-text-subtle)]">
              Unseen Test
            </div>
            <div
              className={`mt-0.5 font-mono font-bold ${
                cKey === 'high' ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {active.testAcc}
            </div>
          </div>
        </div>

        <div
          role="status"
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {active.note}
        </div>
      </div>
    </div>
  );
}
