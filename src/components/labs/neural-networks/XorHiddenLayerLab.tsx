import { useMemo, useState } from 'react';
import { xorNetProb } from '@lib/utils/neuralNetworks';

const W = 680;
const H = 248;
const PAD = { top: 20, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const XOR_POINTS = [
  { label: '(0, 0) Both Down → OFF', x: 0.15, y: 0.15, on: false },
  { label: '(1, 1) Both Up → OFF', x: 0.85, y: 0.85, on: false },
  { label: '(0, 1) One Up → ON', x: 0.15, y: 0.85, on: true },
  { label: '(1, 0) One Up → ON', x: 0.85, y: 0.15, on: true },
] as const;

const COLS = 22;
const ROWS = 11;

export function XorHiddenLayerLab() {
  const [mode, setMode] = useState<'single' | 'hidden'>('single');

  const sx = (v: number) => Number((PAD.left + v * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + (1 - v) * PH).toFixed(1));

  const cells = useMemo(() => {
    const cw = PW / COLS;
    const ch = PH / ROWS;
    const out: Array<{ x: number; y: number; w: number; h: number; on: boolean; op: number }> = [];
    for (let r = 0; r < ROWS; r++) {
      const y = 1 - (r + 0.5) / ROWS;
      for (let c = 0; c < COLS; c++) {
        const x = (c + 0.5) / COLS;
        if (mode === 'single') {
          // Best possible single straight line still gets at most 3/4 (75%)!
          const on = x + y > 0.55;
          out.push({
            x: Number((PAD.left + c * cw).toFixed(1)),
            y: Number((PAD.top + r * ch).toFixed(1)),
            w: Number((cw + 0.6).toFixed(1)),
            h: Number((ch + 0.6).toFixed(1)),
            on,
            op: 0.17,
          });
        } else {
          const p = xorNetProb(x, y);
          out.push({
            x: Number((PAD.left + c * cw).toFixed(1)),
            y: Number((PAD.top + r * ch).toFixed(1)),
            w: Number((cw + 0.6).toFixed(1)),
            h: Number((ch + 0.6).toFixed(1)),
            on: p >= 0.5,
            op: Number((0.08 + Math.abs(p - 0.5) * 0.45).toFixed(2)),
          });
        }
      }
    }
    return out;
  }, [mode]);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: The Staircase Switch Puzzle (XOR) &amp; Hidden Layers
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose network architecture">
          <button
            type="button"
            aria-pressed={mode === 'single'}
            onClick={() => setMode('single')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'single' ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            1 Neuron (Max 75%)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'hidden'}
            onClick={() => setMode('hidden')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'hidden' ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            +2 Hidden Neurons (100%)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`XOR staircase switch classification using ${mode === 'single' ? 'a single neuron' : 'a hidden layer'}`}>
          {cells.map((c, idx) => (
            <rect key={idx} x={c.x} y={c.y} width={c.w} height={c.h} fill={c.on ? '#4aaa80' : '#c45c5c'} fillOpacity={c.op} />
          ))}

          {/* Hidden layer dual boundary guides */}
          {mode === 'hidden' ? (
            <>
              <line x1={sx(0)} y1={sy(0.5)} x2={sx(0.5)} y2={sy(0)} stroke="var(--color-accent)" strokeWidth="2.2" strokeDasharray="5 4" />
              <line x1={sx(0.5)} y1={sy(1)} x2={sx(1)} y2={sy(0.5)} stroke="var(--color-accent)" strokeWidth="2.2" strokeDasharray="5 4" />
            </>
          ) : (
            <line x1={sx(0)} y1={sy(0.55)} x2={sx(0.55)} y2={sy(0)} stroke="#c45c5c" strokeWidth="2.6" />
          )}

          {XOR_POINTS.map((p) => (
            <g key={p.label}>
              <circle cx={sx(p.x)} cy={sy(p.y)} r={9} fill={p.on ? '#4aaa80' : '#c45c5c'} stroke="var(--color-bg)" strokeWidth="2.4" />
              <text
                x={p.x < 0.5 ? sx(p.x) + 15 : sx(p.x) - 15}
                y={sy(p.y) + 4}
                textAnchor={p.x < 0.5 ? 'start' : 'end'}
                fontSize="10.5"
                fontWeight="700"
                fill="var(--color-text)"
              >
                {p.label}
              </text>
            </g>
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Upstairs Switch (X) vs. Downstairs Switch (Y) · Light turns ON only when switches disagree!
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {mode === 'single'
            ? 'In 1969, Minsky and Papert famously proved a single Perceptron can NEVER solve XOR: no straight ruler can put the two green corners on one side and both coral corners on the other! One corner is always trapped wrong (75% ceiling).'
            : 'Add just 2 neurons in a Hidden Layer: Hidden Neuron 1 draws the bottom-left fence ("at least one switch up"), Hidden Neuron 2 draws the top-right fence ("not both up"), and the Output Neuron combines them into a clean green diagonal ribbon (100% solved)!'}
        </p>
      </div>
    </div>
  );
}
