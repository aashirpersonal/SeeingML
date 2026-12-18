import { useMemo, useState } from 'react';

const W = 680;
const H = 252;
const PAD = { top: 40, right: 24, bottom: 44, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const POINTS = [
  { x: 1, y: 24 },
  { x: 2, y: 39 },
  { x: 3, y: 66 },
  { x: 4, y: 58 },
  { x: 5, y: 74 },
  { x: 6, y: 80 },
  { x: 7, y: 64 },
  { x: 8, y: 44 },
  { x: 9, y: 28 },
] as const;

const arch = (x: number) => 18 + 56 * Math.sin(((x - 0.5) / 9) * Math.PI);

const WD_PRESETS = {
  zero: {
    buttonLabel: 'Off (λ = 0)',
    brakeStatus: 'Off (No Brake)',
    weights: [8.4, -7.2, 6.9, -5.8],
    biggestWeight: '8.4 (Giant!)',
    testError: '14.8 (Overfitted Wiggles)',
    testErrorShort: '14.8 (High)',
    color: 'var(--color-domain-6)',
    note: 'Weight Brake OFF (λ = 0): without any gentle tax on weight size, opposing weights grow huge (+8.4 and -7.2) to chase every noisy training dot, swinging wildly between dots and hurting unseen Validation error. Try clicking Gentle Brake (λ = 0.01) to calm the curve!',
  },
  sweet: {
    buttonLabel: 'Gentle Brake (λ = 0.01)',
    brakeStatus: 'Gentle (AdamW Sweet Spot)',
    weights: [1.4, -1.1, 0.9, -0.8],
    biggestWeight: '1.4 (Compact)',
    testError: '4.1 (Smooth & Accurate!)',
    testErrorShort: '4.1 (Best!)',
    color: 'var(--color-domain-4)',
    note: 'Gentle Weight Brake (λ = 0.01): nudging every weight slightly toward zero on each training step shrinks the noisy spikes down to compact numbers (+1.4, -1.1). The model curve glides cleanly across the real arch and drops Validation error to 4.1! Try Too Heavy (λ = 0.50) to see what happens when the brake is slammed too hard.',
  },
  heavy: {
    buttonLabel: 'Too Heavy (λ = 0.50)',
    brakeStatus: 'Crushing (Over-Braked)',
    weights: [0.2, -0.1, 0.1, -0.1],
    biggestWeight: '0.2 (Crushed)',
    testError: '19.6 (Underfitted Flat Line)',
    testErrorShort: '19.6 (Worst)',
    color: 'var(--color-domain-5)',
    note: 'Weight Brake Too Heavy (λ = 0.50): slamming the brake crushes nearly every weight toward zero (+0.2, -0.1), starving the network of enough flexibility to bend around the real arch. That flat line causes Underfitting and pushes Validation error even higher (19.6).',
  },
} as const;

type WdKey = keyof typeof WD_PRESETS;

const MAX_WEIGHT_SCALE = 9;

export function WeightDecayLab() {
  const [wd, setWd] = useState<WdKey>('zero');
  const active = WD_PRESETS[wd];

  const sx = (x: number) => Number((PAD.left + (x / 10) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((100 - y) / 100) * PH).toFixed(1));

  const curve = useMemo(() => {
    const pts: string[] = [];
    const steps = 120;
    for (let i = 0; i <= steps; i++) {
      const x = 0.5 + (i / steps) * 9;
      let y = 50;
      if (wd === 'zero') {
        // Chases every noisy training dot and swings wildly in the unseen gaps between them
        y = arch(x);
        for (const p of POINTS) {
          const residual = p.y - arch(p.x);
          y += residual * Math.exp(-3.2 * (x - p.x) * (x - p.x));
        }
        y += 11 * Math.sin((x - 1) * Math.PI);
      } else if (wd === 'sweet') {
        y = arch(x);
      } else {
        y = 49 + 8 * Math.sin(((x - 0.5) / 9) * Math.PI);
      }
      pts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(Math.max(6, Math.min(94, y)))}`);
    }
    return pts.join(' ');
  }, [wd]);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: active.color }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Weight decay with illustrative curves and validation errors
          </span>
        </div>

        <div
          className="inline-flex flex-wrap gap-0.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose weight brake strength"
        >
          {(['zero', 'sweet', 'heavy'] as const).map((k) => {
            const preset = WD_PRESETS[k];
            const isSelected = wd === k;
            return (
              <button
                key={k}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setWd(k)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  isSelected
                    ? 'text-white'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
                style={isSelected ? { background: preset.color } : undefined}
              >
                {preset.buttonLabel}
              </button>
            );
          })}
        </div>
      </div>

      <div className="px-4 pb-3 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Prediction curve and training dots under weight brake setting ${active.buttonLabel}. Validation error is ${active.testError}.`}
        >
          {/* Crisp top-left chart legend */}
          <circle
            cx={PAD.left + 8}
            cy={20}
            r={4.5}
            fill="var(--color-text)"
            stroke="var(--color-bg)"
            strokeWidth="1.5"
          />
          <text
            x={PAD.left + 19}
            y={23.5}
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Training Dots
          </text>

          <line
            x1={PAD.left + 108}
            x2={PAD.left + 130}
            y1={20}
            y2={20}
            stroke={active.color}
            strokeWidth="3"
            strokeLinecap="round"
          />
          <text
            x={PAD.left + 137}
            y={23.5}
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Model Curve
          </text>

          {/* Top-right Validation error badge */}
          <rect
            x={W - PAD.right - 258}
            y={8}
            width={258}
            height={24}
            rx={6}
            fill="var(--color-bg-elevated)"
            stroke="var(--color-border-subtle)"
          />
          <text
            x={W - PAD.right - 10}
            y={23.5}
            textAnchor="end"
            fontSize="10.5"
            fontWeight="700"
            fill={active.color}
          >
            Validation error: {active.testError}
          </text>

          {/* Horizontal grid lines + Y tick labels */}
          {[20, 50, 80].map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke="var(--color-border-subtle)"
                strokeDasharray="3 3"
              />
              <text
                x={PAD.left - 8}
                y={sy(v) + 3.5}
                textAnchor="end"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {v}
              </text>
            </g>
          ))}

          {/* Plot axes */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={PAD.top + PH}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
          />
          <line
            x1={PAD.left}
            x2={PAD.left}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
          />

          {/* X tick labels */}
          {[2, 4, 6, 8].map((tick) => (
            <text
              key={tick}
              x={sx(tick)}
              y={PAD.top + PH + 15}
              textAnchor="middle"
              fontSize="9.5"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {tick}
            </text>
          ))}

          {/* Axis titles */}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Prediction
          </text>
          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-subtle)"
          >
            Input
          </text>

          {/* Model prediction curve */}
          <path d={curve} fill="none" stroke={active.color} strokeWidth="3" strokeLinecap="round" />

          {/* Training dots */}
          {POINTS.map((p) => (
            <circle
              key={p.x}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={5}
              fill="var(--color-text)"
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />
          ))}
        </svg>

        {/* Quick live summary row */}
        <div className="mt-3 grid grid-cols-1 gap-2 text-xs sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[11px] text-[var(--color-text-subtle)]">Weight Brake</span>
            <span className="font-mono font-semibold text-[var(--color-text)]">{active.brakeStatus}</span>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[11px] text-[var(--color-text-subtle)]">Biggest Weight Size</span>
            <span className="font-mono font-semibold" style={{ color: active.color }}>
              {active.biggestWeight}
            </span>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[11px] text-[var(--color-text-subtle)]">Validation error</span>
            <span className="font-mono font-semibold" style={{ color: active.color }}>
              {active.testErrorShort}
            </span>
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="mb-1.5 flex items-center justify-between text-[11px] text-[var(--color-text-subtle)]">
          <span className="font-semibold text-[var(--color-text)]">Sample Network Weights (Watch Them Shrink)</span>
          <span>Center line = 0</span>
        </div>

        <div className="mb-3 grid grid-cols-2 gap-2 text-center font-mono text-xs sm:grid-cols-4">
          {active.weights.map((w, i) => {
            const pct = Math.min(50, (Math.abs(w) / MAX_WEIGHT_SCALE) * 50);
            const leftPct = w >= 0 ? 50 : 50 - pct;
            return (
              <div
                key={i}
                className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2"
              >
                <div className="flex items-center justify-between text-[10px]">
                  <span className="text-[var(--color-text-subtle)]">Weight w{i + 1}</span>
                  <strong style={{ color: active.color }}>
                    {w > 0 ? `+${w.toFixed(1)}` : w.toFixed(1)}
                  </strong>
                </div>
                <div
                  className="relative mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg)]"
                  aria-hidden="true"
                >
                  <span className="absolute inset-y-0 left-1/2 w-px bg-[var(--color-border)]" />
                  <span
                    className="absolute inset-y-0 rounded-full transition-all duration-300"
                    style={{
                      left: `${leftPct}%`,
                      width: `${Math.max(3, pct)}%`,
                      background: active.color,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </div>
      </div>
    </div>
  );
}
