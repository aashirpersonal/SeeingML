import { useState } from 'react';

type GraphMode = 'general' | 'resnet';

export function BranchingPathsLab() {
  const [mode, setMode] = useState<GraphMode>('resnet');
  const [topOn, setTopOn] = useState(true);
  const [botOn, setBotOn] = useState(true);

  const cfg =
    mode === 'general'
      ? {
          topEdge1: '× 3',
          topEdge2: '× 2',
          topVal: 6,
          topLabel: 'Path A: 3 × 2 = +6.00',
          botEdge1: '× 4',
          botEdge2: '× (-1)',
          botVal: -4,
          botLabel: 'Path B: 4 × (-1) = -4.00',
          lesson:
            'Whenever x influences y along TWO parallel paths, multiply slopes along each path, then ADD all paths together: (+6) + (-4) = +2.00!',
        }
      : {
          topEdge1: 'Layer × 0.05',
          topEdge2: '× 1.0',
          topVal: 0.05,
          topLabel: 'Deep Block F(x): +0.05 (Vanishing!)',
          botEdge1: 'Skip Highway',
          botEdge2: '× 1.0',
          botVal: 1.0,
          botLabel: 'Residual Skip (+x): +1.00 (Clean!)',
          lesson:
            'THIS is why Transformers and ResNets can train 100+ layers deep! Even if the top neural block F(x) shrinks gradients to 0.05, the multivariable Chain Rule ADDS the bottom skip highway (+1.00), keeping total gradient healthy at +1.05!',
        };

  const total = Number(((topOn ? cfg.topVal : 0) + (botOn ? cfg.botVal : 0)).toFixed(2));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Multivariable Chain Rule (Parallel Paths ADD Together!)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Total dy/dx ={' '}
          <strong className="text-[var(--color-domain-4)]">
            {total >= 0 ? '+' : ''}
            {total.toFixed(2)}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setMode('resnet');
              setTopOn(true);
              setBotOn(true);
            }}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              mode === 'resnet'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Transformer Residual Skip (y = F(x) + x)
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('general');
              setTopOn(true);
              setBotOn(true);
            }}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              mode === 'general'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            General Two-Path Split (6 + (-4) = 2)
          </button>

          <button
            type="button"
            onClick={() => setTopOn((v) => !v)}
            className={`ml-auto rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-mono ${
              topOn
                ? 'border-[#d97757] bg-[#d97757]/15 text-[#d97757]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] line-through'
            }`}
          >
            Top Branch: {topOn ? 'ON' : 'OFF'}
          </button>
          <button
            type="button"
            onClick={() => setBotOn((v) => !v)}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-mono ${
              botOn
                ? 'border-[#4aaa80] bg-[#4aaa80]/15 text-[#4aaa80]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] line-through'
            }`}
          >
            Bottom Branch: {botOn ? 'ON' : 'OFF'}
          </button>
        </div>

        <svg
          viewBox="0 0 680 210"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Multivariable chain rule branching diagram with total derivative ${total.toFixed(2)}`}
        >
          {/* Top branch wires */}
          <path
            d="M 104 105 C 155 105, 175 48, 286 48"
            fill="none"
            stroke="#d97757"
            strokeWidth={topOn ? 3 : 1.5}
            strokeOpacity={topOn ? 1 : 0.22}
            strokeDasharray={topOn ? undefined : '4 4'}
          />
          <path
            d="M 394 48 C 485 48, 505 105, 558 105"
            fill="none"
            stroke="#d97757"
            strokeWidth={topOn ? 3 : 1.5}
            strokeOpacity={topOn ? 1 : 0.22}
            strokeDasharray={topOn ? undefined : '4 4'}
          />

          {/* Bottom branch wires */}
          <path
            d="M 104 105 C 155 105, 175 162, 286 162"
            fill="none"
            stroke="#4aaa80"
            strokeWidth={botOn ? 3.2 : 1.5}
            strokeOpacity={botOn ? 1 : 0.22}
            strokeDasharray={botOn ? undefined : '4 4'}
          />
          <path
            d="M 394 162 C 485 162, 505 105, 558 105"
            fill="none"
            stroke="#4aaa80"
            strokeWidth={botOn ? 3.2 : 1.5}
            strokeOpacity={botOn ? 1 : 0.22}
            strokeDasharray={botOn ? undefined : '4 4'}
          />

          {/* Input x node */}
          <circle cx={78} cy={105} r={26} fill="var(--color-bg-elevated)" stroke="var(--color-accent)" strokeWidth="2.4" />
          <text x={78} y={109} textAnchor="middle" fontSize="13" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            x
          </text>

          {/* Top node */}
          <rect
            x={286}
            y={28}
            width={108}
            height={40}
            rx={10}
            fill="#d97757"
            fillOpacity={topOn ? 0.14 : 0.05}
            stroke="#d97757"
            strokeOpacity={topOn ? 0.85 : 0.25}
            strokeWidth="2"
          />
          <text x={340} y={52} textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#d97757" fillOpacity={topOn ? 1 : 0.4}>
            {cfg.topEdge1}
          </text>
          <text x={340} y={18} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#d97757" fillOpacity={topOn ? 1 : 0.4}>
            {cfg.topLabel}
          </text>

          {/* Bottom node */}
          <rect
            x={286}
            y={142}
            width={108}
            height={40}
            rx={10}
            fill="#4aaa80"
            fillOpacity={botOn ? 0.14 : 0.05}
            stroke="#4aaa80"
            strokeOpacity={botOn ? 0.85 : 0.25}
            strokeWidth="2"
          />
          <text x={340} y={166} textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80" fillOpacity={botOn ? 1 : 0.4}>
            {cfg.botEdge1}
          </text>
          <text x={340} y={198} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#4aaa80" fillOpacity={botOn ? 1 : 0.4}>
            {cfg.botLabel}
          </text>

          {/* Edge2 labels (positioned cleanly outside the Bezier wires) */}
          <text x={492} y={50} textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#d97757" fillOpacity={topOn ? 1 : 0.35}>
            {cfg.topEdge2}
          </text>
          <text x={492} y={172} textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80" fillOpacity={botOn ? 1 : 0.35}>
            {cfg.botEdge2}
          </text>

          {/* Output sum node y */}
          <circle cx={592} cy={105} r={34} fill="var(--color-bg-elevated)" stroke="var(--color-domain-4)" strokeWidth="2.6" />
          <text x={592} y={100} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text-muted)">
            y = +
          </text>
          <text x={592} y={118} textAnchor="middle" fontSize="12.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
            {total >= 0 ? '+' : ''}
            {total.toFixed(2)}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {cfg.lesson} Try toggling <strong>Bottom Branch OFF</strong> in Transformer mode to see the gradient collapse from <strong>+1.05</strong> down to <strong>+0.05</strong>!
        </p>
      </div>
    </div>
  );
}
