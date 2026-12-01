import { useState } from 'react';

const W = 680;
const H = 225;
const CX = 340;
const CY = 116;
const SCALE = 42;

type RegimeId = 'stretch' | 'shrink' | 'flip' | 'zero' | 'rotation';

const REGIMES: {
  id: RegimeId;
  label: string;
  lambdaLabel: string;
  v: { x: number; y: number };
  av: { x: number; y: number };
  rx: number;
  ry: number;
  color: string;
  story: string;
}[] = [
  {
    id: 'stretch',
    label: 'Stretch (λ = +2.4)',
    lambdaLabel: 'λ₁ = +2.4 (Growth / Exploding)',
    v: { x: 1, y: 0 },
    av: { x: 2.4, y: 0 },
    rx: 2.4,
    ry: 1.0,
    color: '#4aaa80',
    story: 'λ > 1 stretches the eigenvector forward. In recurrent networks or deep linear stacks, eigenvalues strictly above 1 compound exponentially (λ^t → ∞), causing exploding gradients!',
  },
  {
    id: 'shrink',
    label: 'Shrink (λ = +0.4)',
    lambdaLabel: 'λ₁ = +0.4 (Decay / Vanishing)',
    v: { x: 1, y: 0 },
    av: { x: 0.4, y: 0 },
    rx: 0.4,
    ry: 0.85,
    color: '#4aadbd',
    story: '0 < λ < 1 shrinks the arrow toward the origin on every step. Repeated multiplication drives 0.4^20 ≈ 0.00000001 (the mathematical root of vanishing gradients!).',
  },
  {
    id: 'flip',
    label: 'Flip (λ = -1.6)',
    lambdaLabel: 'λ₁ = -1.6 (180° Reverse + Stretch)',
    v: { x: 1, y: 0 },
    av: { x: -1.6, y: 0 },
    rx: 1.6,
    ry: 1.0,
    color: '#d97757',
    story: 'A negative eigenvalue keeps the arrow on the exact same line while flipping it 180 degrees backwards! Repeatedly multiplying oscillates sign (+, -, +, -) every single step.',
  },
  {
    id: 'zero',
    label: 'Collapse (λ = 0.0)',
    lambdaLabel: 'λ₂ = 0.0 (Singular Dimension Loss)',
    v: { x: 0, y: 1 },
    av: { x: 0, y: 0 },
    rx: 1.8,
    ry: 0.04,
    color: '#e06c60',
    story: 'An eigenvalue of 0 crushes an entire direction cleanly into the origin! Because det(A) equals the product of all eigenvalues (λ₁·λ₂ = 0), any zero eigenvalue guarantees A has no inverse.',
  },
  {
    id: 'rotation',
    label: 'Pure 90° Rotation (No Real λ)',
    lambdaLabel: 'λ = ±i (Complex Only!)',
    v: { x: 1, y: 0 },
    av: { x: 0, y: 1 },
    rx: 1.0,
    ry: 1.0,
    color: '#9b72cf',
    story: 'A pure 90-degree rotation turns EVERY non-zero arrow off its original line. No real direction stays invariant, which is why its eigenvalues are pure imaginary numbers (+i and -i).',
  },
];

export function EigenvalueSignLab() {
  const [selected, setSelected] = useState<RegimeId>('stretch');
  const active = REGIMES.find((r) => r.id === selected) ?? REGIMES[0];

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: What Each Eigenvalue λ Does to Space
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
          style={{ backgroundColor: `${active.color}20`, color: active.color }}
        >
          {active.lambdaLabel}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-1.5">
          {REGIMES.map((r) => (
            <button
              key={r.id}
              type="button"
              onClick={() => setSelected(r.id)}
              className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                r.id === active.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {r.label}
            </button>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Geometric effect of ${active.label} transforming a unit circle and eigenvector v`}
        >
          <line x1={40} x2={W - 40} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border-subtle)" strokeWidth="1.2" />

          {/* Dashed unit circle (before) */}
          <circle cx={CX} cy={CY} r={SCALE} fill="none" stroke="var(--color-text-muted)" strokeDasharray="4 3" strokeOpacity={0.55} />

          {/* Warped ellipse (after) */}
          <ellipse
            cx={CX}
            cy={CY}
            rx={Number((active.rx * SCALE).toFixed(1))}
            ry={Number((active.ry * SCALE).toFixed(1))}
            fill={active.color}
            fillOpacity={0.14}
            stroke={active.color}
            strokeWidth="2"
          />

          {/* Original arrow v */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(active.v.x)}
            y2={sy(active.v.y)}
            stroke="var(--color-text-muted)"
            strokeWidth="2.5"
            strokeDasharray="4 3"
          />
          <circle cx={sx(active.v.x)} cy={sy(active.v.y)} r={4.5} fill="var(--color-text-muted)" />

          {/* Transformed arrow A*v */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(active.av.x)}
            y2={sy(active.av.y)}
            stroke={active.color}
            strokeWidth="3.8"
            strokeLinecap="round"
          />
          <circle cx={sx(active.av.x)} cy={sy(active.av.y)} r={6.5} fill={active.color} stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          <text x={22} y={28} fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            Dashed Grey: Before (unit circle &amp; v)
          </text>
          <text x={22} y={45} fontSize="10.5" fontWeight="700" fill={active.color}>
            Solid Colored: After applying A ({active.lambdaLabel})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.story}
        </p>
      </div>
    </div>
  );
}
