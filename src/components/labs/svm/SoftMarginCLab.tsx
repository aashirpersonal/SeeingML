import { useState } from 'react';
import { SVM_NOISY } from '@lib/utils/svm';

const W = 680;
const H = 250;
const PAD = { top: 20, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const PRESETS = {
  low: {
    label: 'C = 0.1 (Forgiving Wide Road)',
    x1: 0, y1: 100, x2: 100, y2: 0,
    upX1: 22, upY1: 100, upX2: 100, upY2: 22,
    dnX1: 0, dnY1: 78, dnX2: 78, dnY2: 0,
    margin: '31.1 units (Wide)',
    violations: '2 tolerated',
    testAcc: '93% (Calm & Generalizable)',
    note: 'Small C prioritises keeping the safety street wide, happily paying a small penalty to ignore 1 noisy outlier rather than bending the entire boundary out of shape.',
  },
  mid: {
    label: 'C = 1.0 (Balanced)',
    x1: 2, y1: 100, x2: 96, y2: 0,
    upX1: 15, upY1: 100, upX2: 100, upY2: 9,
    dnX1: 0, dnY1: 88, dnX2: 83, dnY2: 0,
    margin: '18.4 units (Moderate)',
    violations: '1 tolerated',
    testAcc: '91% (Balanced)',
    note: 'Default C = 1.0 strikes a sensible middle ground between a generous safety margin and penalizing misclassified training points.',
  },
  high: {
    label: 'C = 50 (Strict Hard Margin)',
    x1: 30, y1: 100, x2: 68, y2: 0,
    upX1: 34, upY1: 100, upX2: 72, upY2: 0,
    dnX1: 26, dnY1: 100, dnX2: 64, dnY2: 0,
    margin: '5.2 units (Razor Thin!)',
    violations: '0 tolerated',
    testAcc: '76% (Overfit to 1 Outlier!)',
    note: 'Huge C acts like a strict perfectionist: it contorts the entire highway into a razor-thin steep line just to put that ONE noisy coral dot on the right side, destroying unseen Test accuracy!',
  },
} as const;

type CKey = keyof typeof PRESETS;

export function SoftMarginCLab() {
  const [cKey, setCKey] = useState<CKey>('low');
  const active = PRESETS[cKey];

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const polyPts = `${sx(active.upX1)},${sy(active.upY1)} ${sx(active.upX2)},${sy(active.upY2)} ${sx(active.dnX2)},${sy(active.dnY2)} ${sx(active.dnX1)},${sy(active.dnY1)}`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Soft Margin Strictness (The C Parameter)
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose C regularization">
          {(['low', 'mid', 'high'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={cKey === k}
              onClick={() => setCKey(k)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                cKey === k
                  ? k === 'high'
                    ? 'bg-[#c45c5c] text-white'
                    : 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)]'
              }`}
            >
              {k === 'low' ? 'C = 0.1' : k === 'mid' ? 'C = 1.0' : 'C = 50'}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Soft margin SVM street for ${active.label}`}>
          <defs>
            <clipPath id="svm-c-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          <g clipPath="url(#svm-c-clip)">
            <polygon points={polyPts} fill={cKey === 'high' ? '#c45c5c' : '#4aaa80'} fillOpacity={0.14} />
            <line x1={sx(active.upX1)} y1={sy(active.upY1)} x2={sx(active.upX2)} y2={sy(active.upY2)} stroke={cKey === 'high' ? '#c45c5c' : '#4aaa80'} strokeDasharray="5 4" strokeWidth="1.6" />
            <line x1={sx(active.dnX1)} y1={sy(active.dnY1)} x2={sx(active.dnX2)} y2={sy(active.dnY2)} stroke={cKey === 'high' ? '#c45c5c' : '#4aaa80'} strokeDasharray="5 4" strokeWidth="1.6" />
            <line x1={sx(active.x1)} y1={sy(active.y1)} x2={sx(active.x2)} y2={sy(active.y2)} stroke={cKey === 'high' ? '#c45c5c' : '#4aaa80'} strokeWidth="2.8" />
          </g>

          {SVM_NOISY.map((p) => (
            <g key={p.id}>
              {p.id === 'n7' && (
                <circle cx={sx(p.x)} cy={sy(p.y)} r={11} fill="none" stroke="#d4904a" strokeWidth="2" strokeDasharray="3 2" />
              )}
              <circle cx={sx(p.x)} cy={sy(p.y)} r={5.2} fill={p.label === 1 ? '#4aaa80' : '#c45c5c'} stroke="var(--color-bg)" strokeWidth="1.8" />
            </g>
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Dashed amber ring marks 1 noisy outlier sitting inside Pass territory
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-3 gap-2.5 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Margin Width</span>
            <p className="mt-0.5 font-mono font-bold text-[var(--color-text)]">{active.margin}</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Violations</span>
            <p className="mt-0.5 font-mono font-bold text-[var(--color-text)]">{active.violations}</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Unseen Test</span>
            <p className={`mt-0.5 font-mono font-bold ${cKey === 'high' ? 'text-[#c45c5c]' : 'text-[var(--color-domain-4)]'}`}>
              {active.testAcc}
            </p>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </p>
      </div>
    </div>
  );
}
