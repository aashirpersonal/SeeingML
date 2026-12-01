import { useId, useMemo, useState } from 'react';
import { traceTinyNet } from '@lib/utils/backprop';

const W = 680;
const H = 220;

export function ForwardBackwardGraphLab() {
  const [w1Int, setW1Int] = useState(10); // /10 => 1.0
  const [w2Int, setW2Int] = useState(15); // /10 => 1.5
  const w1Id = useId();
  const w2Id = useId();

  const w1 = w1Int / 10;
  const w2 = w2Int / 10;

  const tr = useMemo(() => traceTinyNet(2.0, w1, 0.5, w2, 8.0), [w1, w2]);

  const nodes = [
    { x: 58, label: 'Input x', val: '2.00', grad: 'fixed' },
    { x: 192, label: 'z₁ = w₁x+b', val: tr.z1.toFixed(2), grad: `∂L/∂z₁ = ${tr.dZ1.toFixed(2)}` },
    { x: 332, label: 'h = ReLU', val: tr.h.toFixed(2), grad: `∂L/∂h = ${tr.dH.toFixed(2)}` },
    { x: 472, label: 'ŷ = w₂·h', val: tr.yHat.toFixed(2), grad: `∂L/∂ŷ = ${tr.dYHat.toFixed(2)}` },
    { x: 612, label: 'Loss (y=8)', val: tr.loss.toFixed(2), grad: 'Start: 1.00' },
  ] as const;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Forward Pass (Green →) &amp; Backward Blame Pass (← Coral)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          ∂L/∂w₁ = <strong className="text-[#c45c5c]">{tr.dW1.toFixed(2)}</strong> · ∂L/∂w₂ ={' '}
          <strong className="text-[#c45c5c]">{tr.dW2.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Neural computation graph showing forward activations and backward gradients">
          {/* Forward green arrows (top track) */}
          {[0, 1, 2, 3].map((i) => {
            const x1 = nodes[i].x + 48;
            const x2 = nodes[i + 1].x - 48;
            return (
              <g key={`arr-${i}`}>
                <line x1={x1} y1={84} x2={x2} y2={84} stroke="#4aaa80" strokeWidth="2.2" />
                <polygon points={`${x2},84 ${x2 - 7},79 ${x2 - 7},89`} fill="#4aaa80" />
                <line x1={x2} y1={134} x2={x1} y2={134} stroke="#c45c5c" strokeWidth="2.2" strokeDasharray="4 3" />
                <polygon points={`${x1},134 ${x1 + 7},129 ${x1 + 7},139`} fill="#c45c5c" />
              </g>
            );
          })}

          {/* Weight edge callouts */}
          <text x={125} y={74} textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
            w₁={w1.toFixed(1)}
          </text>
          <text x={125} y={152} textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#c45c5c">
            ∂w₁={tr.dW1.toFixed(1)}
          </text>

          <text x={402} y={74} textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
            w₂={w2.toFixed(1)}
          </text>
          <text x={402} y={152} textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#c45c5c">
            ∂w₂={tr.dW2.toFixed(1)}
          </text>

          {/* Nodes */}
          {nodes.map((n, i) => (
            <g key={n.label}>
              <rect
                x={n.x - 48}
                y={64}
                width={96}
                height={90}
                rx={10}
                fill="var(--color-bg-subtle)"
                stroke={i === 4 ? '#c45c5c' : 'var(--color-border)'}
                strokeWidth={i === 4 ? '2' : '1.4'}
              />
              <text x={n.x} y={82} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-text-subtle)">
                {n.label}
              </text>
              <text x={n.x} y={108} textAnchor="middle" fontSize="13.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80">
                {n.val}
              </text>
              <line x1={n.x - 36} y1={120} x2={n.x + 36} y2={120} stroke="var(--color-border-subtle)" />
              <text x={n.x} y={140} textAnchor="middle" fontSize="9.5" fontWeight="600" fontFamily="var(--font-mono)" fill="#c45c5c">
                {n.grad}
              </text>
            </g>
          ))}

          <text x={W / 2} y={28} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#4aaa80">
            1. Forward Pass (left → right): compute prediction ŷ and Loss
          </text>
          <text x={W / 2} y={196} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#c45c5c">
            2. Backward Pass (right → left): multiply local slopes to score every weight's blame!
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w1Id} className="font-medium text-[var(--color-text)]">Layer 1 Weight (w₁)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{w1.toFixed(1)}</span>
            </div>
            <input id={w1Id} type="range" min={-15} max={30} step={1} value={w1Int} onChange={(e) => setW1Int(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w2Id} className="font-medium text-[var(--color-text)]">Layer 2 Weight (w₂)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{w2.toFixed(1)}</span>
            </div>
            <input id={w2Id} type="range" min={-10} max={40} step={1} value={w2Int} onChange={(e) => setW2Int(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {tr.z1 <= 0
            ? 'ReLU Gate Closed (z₁ ≤ 0)! Notice how the backward coral signal immediately hits 0.00 at ReLU and blocks blame from reaching w₁!'
            : tr.err < -0.1
              ? `Prediction (${tr.yHat.toFixed(2)}) is TOO LOW vs. target 8.00, so both gradients are NEGATIVE (${tr.dW1.toFixed(2)} and ${tr.dW2.toFixed(2)}). Subtracting a negative gradient nudges BOTH weights UPWARD!`
              : tr.err > 0.1
                ? `Prediction (${tr.yHat.toFixed(2)}) overshot target 8.00, so gradients flipped POSITIVE. Subtracting a positive gradient pulls weights gently back DOWN!`
                : 'Bullseye! Prediction matches Target 8.00, Loss drops to 0.00, and every gradient settles peacefully at 0.00.'}
        </p>
      </div>
    </div>
  );
}
