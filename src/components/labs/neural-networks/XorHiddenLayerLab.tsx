import { useMemo, useState } from 'react';
import { xorNetProb } from '@lib/utils/neuralNetworks';

const W = 680;
const H = 276;
const PAD = { top: 24, right: 24, bottom: 46, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const XOR_POINTS = [
  { id: '00', name: 'Both OFF (0, 0)', status: 'Light: OFF', x: 0.15, y: 0.15, on: false },
  { id: '11', name: 'Both ON (1, 1)', status: 'Light: OFF', x: 0.85, y: 0.85, on: false },
  { id: '01', name: 'Only Top ON (0, 1)', status: 'Light: ON', x: 0.15, y: 0.85, on: true },
  { id: '10', name: 'Only Bottom ON (1, 0)', status: 'Light: ON', x: 0.85, y: 0.15, on: true },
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
            op: 0.16,
          });
        } else {
          const p = xorNetProb(x, y);
          out.push({
            x: Number((PAD.left + c * cw).toFixed(1)),
            y: Number((PAD.top + r * ch).toFixed(1)),
            w: Number((cw + 0.6).toFixed(1)),
            h: Number((ch + 0.6).toFixed(1)),
            on: p >= 0.5,
            op: Number((0.08 + Math.abs(p - 0.5) * 0.42).toFixed(2)),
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
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: The Staircase Switch Puzzle (XOR) &amp; Hidden Layers
          </span>
        </div>

        <span
          className={`rounded-full px-3 py-0.5 font-mono text-xs font-semibold ${
            mode === 'hidden'
              ? 'bg-[var(--color-domain-4)]/20 text-[var(--color-domain-4)]'
              : 'bg-[var(--color-domain-6)]/20 text-[var(--color-domain-6)]'
          }`}
        >
          {mode === 'hidden' ? 'Solved! 4/4 (100%)' : 'Stuck at 3/4 (75%)'}
        </span>
      </div>

      {/* Step toggle bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5">
        <span className="text-xs text-[var(--color-text-muted)]">
          {mode === 'single'
            ? 'Step 1: Notice how one straight cut always traps a corner. Now add a hidden layer:'
            : 'Step 2: Two hidden neurons draw two straight cuts that fold into a green diagonal ribbon!'}
        </span>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-xs"
          role="group"
          aria-label="Choose network architecture"
        >
          <button
            type="button"
            aria-pressed={mode === 'single'}
            onClick={() => setMode('single')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'single'
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1 Straight Line (3/4)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'hidden'}
            onClick={() => setMode('hidden')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'hidden'
                ? 'bg-[var(--color-domain-4)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Add Hidden Layer (2 Neurons)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`XOR staircase switch classification using ${
            mode === 'single' ? 'one straight line stuck at 3 out of 4' : 'a hidden layer of 2 neurons solving 4 out of 4'
          }`}
        >
          {cells.map((c, idx) => (
            <rect
              key={idx}
              x={c.x}
              y={c.y}
              width={c.w}
              height={c.h}
              fill={c.on ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
              fillOpacity={c.op}
            />
          ))}

          {/* Plot frame */}
          <rect
            x={PAD.left}
            y={PAD.top}
            width={PW}
            height={PH}
            fill="none"
            stroke="var(--color-border-subtle)"
          />

          {/* Decision boundary guides */}
          {mode === 'hidden' ? (
            <>
              <line
                x1={sx(0)}
                y1={sy(0.5)}
                x2={sx(0.5)}
                y2={sy(0)}
                stroke="var(--color-accent)"
                strokeWidth="2.4"
                strokeDasharray="6 4"
              />
              <line
                x1={sx(0.5)}
                y1={sy(1)}
                x2={sx(1)}
                y2={sy(0.5)}
                stroke="var(--color-accent)"
                strokeWidth="2.4"
                strokeDasharray="6 4"
              />

              {/* Neuron 1 pill badge */}
              <g>
                <rect
                  x={126}
                  y={134}
                  width={80}
                  height={22}
                  rx={6}
                  fill="var(--color-bg)"
                  stroke="var(--color-accent)"
                  strokeWidth="1.5"
                />
                <text
                  x={166}
                  y={149}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="700"
                  fill="var(--color-accent-text)"
                >
                  Neuron 1
                </text>
              </g>

              {/* Neuron 2 pill badge */}
              <g>
                <rect
                  x={508}
                  y={97}
                  width={80}
                  height={22}
                  rx={6}
                  fill="var(--color-bg)"
                  stroke="var(--color-accent)"
                  strokeWidth="1.5"
                />
                <text
                  x={548}
                  y={112}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="700"
                  fill="var(--color-accent-text)"
                >
                  Neuron 2
                </text>
              </g>

              {/* Center ribbon label */}
              <g>
                <rect
                  x={276}
                  y={114}
                  width={164}
                  height={24}
                  rx={12}
                  fill="var(--color-bg)"
                  fillOpacity={0.92}
                  stroke="var(--color-domain-4)"
                  strokeWidth="1.2"
                />
                <text
                  x={358}
                  y={130}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="700"
                  fill="var(--color-domain-4)"
                >
                  Green Ribbon: Light ON!
                </text>
              </g>
            </>
          ) : (
            <>
              <line
                x1={sx(0)}
                y1={sy(0.55)}
                x2={sx(0.55)}
                y2={sy(0)}
                stroke="var(--color-domain-6)"
                strokeWidth="2.8"
              />
              <g>
                <rect
                  x={124}
                  y={134}
                  width={116}
                  height={22}
                  rx={6}
                  fill="var(--color-bg)"
                  stroke="var(--color-domain-6)"
                  strokeWidth="1.4"
                />
                <text
                  x={182}
                  y={149}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="700"
                  fill="var(--color-domain-6)"
                >
                  1 Straight Cut
                </text>
              </g>
            </>
          )}

          {/* 4 Staircase switch corners */}
          {XOR_POINTS.map((p) => {
            const isTrapped = mode === 'single' && p.id === '11';
            const alignStart = p.x < 0.5;
            const textX = alignStart ? sx(p.x) + 16 : sx(p.x) - 16;
            const anchor = alignStart ? 'start' : 'end';
            return (
              <g key={p.id}>
                {isTrapped && (
                  <>
                    <circle
                      cx={sx(p.x)}
                      cy={sy(p.y)}
                      r={14.5}
                      fill="none"
                      stroke="var(--color-domain-5)"
                      strokeWidth="2.4"
                      strokeDasharray="4 3"
                    />
                    <text
                      x={textX}
                      y={sy(p.y) + 27}
                      textAnchor={anchor}
                      fontSize="10"
                      fontWeight="700"
                      fill="var(--color-domain-5)"
                    >
                      Trapped in green zone! (Wrong)
                    </text>
                  </>
                )}
                <circle
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={9}
                  fill={p.on ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                  stroke="var(--color-bg)"
                  strokeWidth="2.4"
                />
                <text
                  x={textX}
                  y={sy(p.y) - 2}
                  textAnchor={anchor}
                  fontSize="11"
                  fontWeight="700"
                  fill="var(--color-text)"
                >
                  {p.name}
                </text>
                <text
                  x={textX}
                  y={sy(p.y) + 12}
                  textAnchor={anchor}
                  fontSize="10"
                  fontWeight="600"
                  fill={p.on ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                >
                  {p.status}
                </text>
              </g>
            );
          })}

          {/* Axis labels */}
          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Bottom Switch (X): OFF (0) to ON (1)
          </text>
          <text
            x={18}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 18 ${PAD.top + PH / 2})`}
          >
            Top Switch (Y): OFF (0) to ON (1)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {mode === 'single' ? (
            <span>
              <strong className="text-[var(--color-domain-6)]">Why 1 line gets stuck at 3/4:</strong> No matter how
              you rotate or slide a single straight ruler, putting both green ON corners on one side traps{' '}
              <strong>Both ON (1, 1)</strong> on the wrong side (dashed amber ring). Click{' '}
              <strong className="text-[var(--color-domain-4)]">Add Hidden Layer (2 Neurons)</strong> above to see the
              breakthrough!
            </span>
          ) : (
            <span>
              <strong className="text-[var(--color-domain-4)]">100% Solved with 2 Hidden Neurons!</strong>{' '}
              <strong>Neuron 1</strong> draws the bottom-left fence (is at least one switch ON?),{' '}
              <strong>Neuron 2</strong> draws the top-right fence (are both switches ON?), and the output neuron keeps
              only the green diagonal ribbon in between.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
