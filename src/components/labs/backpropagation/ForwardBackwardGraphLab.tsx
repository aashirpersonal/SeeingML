import { useId, useMemo, useState } from 'react';
import { traceTinyNet } from '@lib/utils/backprop';

const W = 776;
const H = 276;
const BIAS = 0.5;
const INPUT_X = 2.0;
const TARGET = 8.0;

type PassFocus = 'both' | 'forward' | 'backward';

export function ForwardBackwardGraphLab() {
  const [w1Int, setW1Int] = useState(10); // /10 => 1.0
  const [w2Int, setW2Int] = useState(15); // /10 => 1.5
  const [focus, setFocus] = useState<PassFocus>('both');
  const w1Id = useId();
  const w2Id = useId();

  const w1 = w1Int / 10;
  const w2 = w2Int / 10;

  const tr = useMemo(() => traceTinyNet(INPUT_X, w1, BIAS, w2, TARGET), [w1, w2]);
  const reluOpen = tr.z1 > 0;
  const isModified = w1Int !== 10 || w2Int !== 15;

  const fwdOpacity = focus === 'backward' ? 0.34 : 1;
  const bwdOpacity = focus === 'forward' ? 0.22 : 1;

  const nodes = [
    {
      cx: 68,
      title: 'Input',
      badge: 'x',
      val: tr.x.toFixed(2),
      bwdLabel: 'Fixed input',
      bwdVal: 'no knob',
    },
    {
      cx: 236,
      title: 'Score',
      badge: 'z1 = w1*x + b',
      val: tr.z1.toFixed(2),
      bwdLabel: 'Blame (∂L/∂z1)',
      bwdVal: tr.dZ1.toFixed(2),
    },
    {
      cx: 390,
      title: 'Active Output',
      badge: 'h = ReLU(z1)',
      val: tr.h.toFixed(2),
      bwdLabel: 'Blame (∂L/∂h)',
      bwdVal: tr.dH.toFixed(2),
    },
    {
      cx: 558,
      title: 'Prediction',
      badge: 'ŷ = w2*h',
      val: tr.yHat.toFixed(2),
      bwdLabel: 'Error slope (∂L/∂ŷ)',
      bwdVal: tr.dYHat.toFixed(2),
    },
    {
      cx: 708,
      title: 'Error (Loss)',
      badge: 'target = 8.0',
      val: tr.loss.toFixed(2),
      bwdLabel: 'Start blame',
      bwdVal: '1.00',
    },
  ] as const;

  const takeaway = !reluOpen
    ? `ReLU gate closed (Score z1 = ${tr.z1.toFixed(2)} <= 0)! Active Output drops to 0.00, so the backward gate flips to x0 and blocks blame from reaching w1 (Blame on w1 = 0.00, Blame on w2 = 0.00). Drag w1 above -0.2 to reopen the gate.`
    : Math.abs(tr.err) <= 0.1
      ? `Bullseye! Prediction (${tr.yHat.toFixed(2)}) matches Target 8.00, Error drops to ${tr.loss.toFixed(2)}, and both blame scores settle peacefully near 0.00.`
      : w2 === 0
        ? `Layer 2 Weight (w2) is 0.0, so changing w1 cannot move Prediction right now (Blame on w1 = 0.00). Meanwhile, Blame on w2 is negative (${tr.dW2.toFixed(2)}) to lift w2 above zero.`
        : w2 < 0
          ? `Because w2 is negative (${w2.toFixed(1)}), Prediction (${tr.yHat.toFixed(2)}) is pushed below zero. Blame on w2 is negative (${tr.dW2.toFixed(2)}) to lift w2 upward, while Blame on w1 flipped positive (+${tr.dW1.toFixed(2)}) because multiplying by a negative w2 reverses its effect.`
          : tr.err < -0.1
            ? `Prediction (${tr.yHat.toFixed(2)}) is too low compared to Target 8.00, so Error slope is negative (${tr.dYHat.toFixed(2)}) and both blame scores are negative (${tr.dW1.toFixed(2)} and ${tr.dW2.toFixed(2)}). Subtracting a negative blame nudges BOTH weights upward!`
            : `Prediction (${tr.yHat.toFixed(2)}) overshot Target 8.00, so Error slope flipped positive (+${tr.dYHat.toFixed(2)}) and both blame scores are positive (+${tr.dW1.toFixed(2)} and +${tr.dW2.toFixed(2)}). Subtracting a positive blame pulls both weights gently back down!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Forward Pass &amp; Backward Blame Graph
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Highlight forward or backward pass"
        >
          {(
            [
              { id: 'both', label: 'Both Passes' },
              { id: 'forward', label: '1. Forward' },
              { id: 'backward', label: '2. Backward' },
            ] as const
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={focus === opt.id}
              onClick={() => setFocus(opt.id)}
              className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                focus === opt.id
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Neural computation graph showing forward values left to right, bias +0.5 into Score, and backward blame right to left"
        >
          {/* Top forward banner */}
          <text
            x={W / 2}
            y={22}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-domain-4)"
            opacity={fwdOpacity}
          >
            1. Forward Pass (Left -&gt; Right): turn Input into Score, Active Output, Prediction, and Error
          </text>

          {/* Visible Bias (+ b = 0.5) pill feeding directly into Score node */}
          <g opacity={fwdOpacity}>
            <rect
              x={192}
              y={36}
              width={88}
              height={22}
              rx={11}
              fill="var(--color-bg-elevated)"
              stroke="var(--color-domain-5)"
              strokeWidth="1.4"
            />
            <text
              x={236}
              y={50}
              textAnchor="middle"
              fontSize="10"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-domain-5)"
            >
              + b (0.5)
            </text>
            <line
              x1={236}
              y1={58}
              x2={236}
              y2={74}
              stroke="var(--color-domain-5)"
              strokeWidth="1.8"
            />
            <polygon points="236,79 231.5,72 240.5,72" fill="var(--color-domain-5)" />
          </g>

          {/* Arrows between nodes */}
          {[0, 1, 2, 3].map((i) => {
            const x1 = nodes[i].cx + 56;
            const x2 = nodes[i + 1].cx - 56;
            const bwdBlocked = i === 1 && !reluOpen;
            return (
              <g key={`arr-${i}`}>
                {/* Forward green arrow */}
                <g opacity={fwdOpacity}>
                  <line
                    x1={x1}
                    y1={114}
                    x2={x2 - 6}
                    y2={114}
                    stroke="var(--color-domain-4)"
                    strokeWidth="2.2"
                  />
                  <polygon
                    points={`${x2},114 ${x2 - 7},109.5 ${x2 - 7},118.5`}
                    fill="var(--color-domain-4)"
                  />
                </g>

                {/* Backward coral arrow */}
                <g opacity={bwdBlocked ? bwdOpacity * 0.4 : bwdOpacity}>
                  <line
                    x1={x2}
                    y1={166}
                    x2={x1 + 6}
                    y2={166}
                    stroke="var(--color-domain-6)"
                    strokeWidth="2.2"
                    strokeDasharray="4 3"
                  />
                  <polygon
                    points={`${x1},166 ${x1 + 7},161.5 ${x1 + 7},170.5`}
                    fill="var(--color-domain-6)"
                  />
                </g>
              </g>
            );
          })}

          {/* Weight labels on forward edges */}
          <g opacity={fwdOpacity}>
            <text
              x={152}
              y={104}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-accent-text)"
            >
              w1={w1.toFixed(1)}
            </text>
            <text
              x={474}
              y={104}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-accent-text)"
            >
              w2={w2.toFixed(1)}
            </text>
          </g>

          {/* ReLU Gate status pill between Score and Active Output */}
          <g opacity={Math.max(fwdOpacity, bwdOpacity)}>
            <rect
              x={294}
              y={131}
              width={38}
              height={18}
              rx={9}
              fill={reluOpen ? 'var(--color-bg-elevated)' : 'var(--color-bg-elevated)'}
              stroke={reluOpen ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
              strokeWidth="1.2"
            />
            <text
              x={313}
              y={143}
              textAnchor="middle"
              fontSize="8.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill={reluOpen ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
            >
              {reluOpen ? 'x1 ON' : 'x0 OFF'}
            </text>
          </g>

          {/* Weight blame callout badges below w1 and w2 edges */}
          <g opacity={bwdOpacity}>
            {/* w1 blame badge */}
            <line
              x1={152}
              y1={168}
              x2={152}
              y2={200}
              stroke="var(--color-domain-6)"
              strokeWidth="1.4"
              strokeDasharray="3 2"
            />
            <rect
              x={84}
              y={200}
              width={136}
              height={38}
              rx={8}
              fill="var(--color-bg-subtle)"
              stroke="var(--color-domain-6)"
              strokeWidth="1.4"
            />
            <text
              x={152}
              y={214}
              textAnchor="middle"
              fontSize="8.5"
              fontWeight="600"
              fill="var(--color-text-muted)"
            >
              Blame on w1 (∂L/∂w1)
            </text>
            <text
              x={152}
              y={230}
              textAnchor="middle"
              fontSize="12"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-domain-6)"
            >
              {tr.dW1.toFixed(2)}
            </text>

            {/* w2 blame badge */}
            <line
              x1={474}
              y1={168}
              x2={474}
              y2={200}
              stroke="var(--color-domain-6)"
              strokeWidth="1.4"
              strokeDasharray="3 2"
            />
            <rect
              x={406}
              y={200}
              width={136}
              height={38}
              rx={8}
              fill="var(--color-bg-subtle)"
              stroke="var(--color-domain-6)"
              strokeWidth="1.4"
            />
            <text
              x={474}
              y={214}
              textAnchor="middle"
              fontSize="8.5"
              fontWeight="600"
              fill="var(--color-text-muted)"
            >
              Blame on w2 (∂L/∂w2)
            </text>
            <text
              x={474}
              y={230}
              textAnchor="middle"
              fontSize="12"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-domain-6)"
            >
              {tr.dW2.toFixed(2)}
            </text>
          </g>

          {/* 5 Computation Nodes */}
          {nodes.map((n, i) => (
            <g key={n.title}>
              <rect
                x={n.cx - 56}
                y={80}
                width={112}
                height={112}
                rx={10}
                fill="var(--color-bg-subtle)"
                stroke={i === 4 ? 'var(--color-domain-6)' : 'var(--color-border)'}
                strokeWidth={i === 4 ? '1.8' : '1.4'}
              />
              <text
                x={n.cx}
                y={96}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="var(--color-text)"
              >
                {n.title}
              </text>
              <text
                x={n.cx}
                y={110}
                textAnchor="middle"
                fontSize="8.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {n.badge}
              </text>
              <text
                x={n.cx}
                y={135}
                textAnchor="middle"
                fontSize="15"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
                opacity={fwdOpacity}
              >
                {n.val}
              </text>
              <line
                x1={n.cx - 42}
                y1={146}
                x2={n.cx + 42}
                y2={146}
                stroke="var(--color-border-subtle)"
              />
              <text
                x={n.cx}
                y={161}
                textAnchor="middle"
                fontSize="8.5"
                fontWeight="600"
                fill="var(--color-text-muted)"
                opacity={bwdOpacity}
              >
                {n.bwdLabel}
              </text>
              <text
                x={n.cx}
                y={179}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill={i === 0 ? 'var(--color-text-subtle)' : 'var(--color-domain-6)'}
                opacity={bwdOpacity}
              >
                {n.bwdVal}
              </text>
            </g>
          ))}

          {/* Bottom backward banner */}
          <text
            x={W / 2}
            y={261}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-domain-6)"
            opacity={bwdOpacity}
          >
            2. Backward Blame (Right -&gt; Left): multiply Error slope by each local slope
          </text>
        </svg>

        {/* Transparent Forward Arithmetic & Chain Rule Readout */}
        <div className="mt-3 grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2">
          <div
            className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 transition-opacity"
            style={{ opacity: fwdOpacity }}
          >
            <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              Forward Pass Arithmetic (Left -&gt; Right)
            </div>
            <div className="space-y-1 font-mono text-[11px] leading-relaxed text-[var(--color-text-muted)]">
              <div>
                Score = {w1.toFixed(1)} x {INPUT_X.toFixed(1)} + {BIAS.toFixed(1)} ={' '}
                <strong className="text-[var(--color-text)]">{tr.z1.toFixed(2)}</strong>
              </div>
              <div>
                Active Output = ReLU({tr.z1.toFixed(2)}) ={' '}
                <strong className="text-[var(--color-text)]">{tr.h.toFixed(2)}</strong>
              </div>
              <div>
                Prediction = {w2.toFixed(1)} x {tr.h.toFixed(2)} ={' '}
                <strong className="text-[var(--color-domain-4)]">{tr.yHat.toFixed(2)}</strong>{' '}
                <span>(Target: 8.00)</span>
              </div>
            </div>
          </div>

          <div
            className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 transition-opacity"
            style={{ opacity: bwdOpacity }}
          >
            <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-6)]">
              Chain Rule Multiplication (Right -&gt; Left)
            </div>
            <div className="space-y-1 font-mono text-[11px] leading-relaxed text-[var(--color-text-muted)]">
              <div>
                Error slope = {tr.yHat.toFixed(2)} - 8.00 ={' '}
                <strong className="text-[var(--color-text)]">{tr.dYHat.toFixed(2)}</strong>
              </div>
              <div>
                Blame on w2 = ({tr.dYHat.toFixed(2)}) x {tr.h.toFixed(2)} ={' '}
                <strong className="text-[var(--color-domain-6)]">{tr.dW2.toFixed(2)}</strong>
              </div>
              <div>
                Blame on w1 = ({tr.dYHat.toFixed(2)}) x {w2.toFixed(1)} x {reluOpen ? '1' : '0'} x{' '}
                {INPUT_X.toFixed(1)} ={' '}
                <strong className="text-[var(--color-domain-6)]">{tr.dW1.toFixed(2)}</strong>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] text-[var(--color-text-subtle)]">
            Try dragging Weight 1 below -0.2 to watch ReLU slam the backward blame gate shut.
          </span>
          {isModified && (
            <button
              type="button"
              onClick={() => {
                setW1Int(10);
                setW2Int(15);
              }}
              className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
            >
              Reset Weights
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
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
              min={-15}
              max={30}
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
              min={-10}
              max={40}
              step={1}
              value={w2Int}
              onChange={(e) => setW2Int(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
