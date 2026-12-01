import { useId, useMemo, useState } from 'react';
import { simulate1DBowl } from '@lib/utils/optimisers';

const W = 680;
const H = 240;
const PAD = { top: 22, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LearningRateBowlLab() {
  const [lrInt, setLrInt] = useState(25); // 2..112 -> /100 => 0.02..1.12
  const sliderId = useId();
  const lr = lrInt / 100;

  const sx = (w: number) => Number((PAD.left + ((Math.max(-5, Math.min(11, w)) + 5) / 16) * PW).toFixed(1));
  const sy = (loss: number) => Number((PAD.top + (1 - Math.min(60, loss) / 60) * PH).toFixed(1));

  const bowlPath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 80; i++) {
      const w = -4.5 + (i / 80) * 15;
      const l = (w - 3) * (w - 3);
      pts.push(`${i === 0 ? 'M' : 'L'} ${sx(w)} ${sy(l)}`);
    }
    return pts.join(' ');
  }, []);

  const trace = useMemo(() => simulate1DBowl(lr, 14), [lr]);
  const last = trace[trace.length - 1];

  const regime =
    lr < 0.09
      ? {
          tag: 'Too Small (Crawling)',
          color: '#d4904a',
          text: `At lr = ${lr.toFixed(2)}, every step is tiny. After 14 updates, the model is still far up the left wall (Loss = ${last.loss.toFixed(1)}): safe, yet painfully slow on real GPUs.`,
        }
      : lr <= 0.65
        ? {
            tag: 'Sweet Spot (Fast & Smooth)',
            color: '#4aaa80',
            text: `At lr = ${lr.toFixed(2)}, gradient descent strides smoothly straight to the valley floor (w = ${last.w.toFixed(2)}, Loss = ${last.loss.toFixed(2)}) in just a few clean hops!`,
          }
        : lr < 1.0
          ? {
              tag: 'Overshooting (Ping-Pong)',
              color: '#d4904a',
              text: `At lr = ${lr.toFixed(2)}, each step leaps completely across the bottom onto the opposite wall! It ping-pongs back and forth, wasting compute before slowly settling.`,
            }
          : {
              tag: 'Diverging (Exploding!)',
              color: '#c45c5c',
              text: `At lr = ${lr.toFixed(2)} (past the 1.0 curvature threshold for L = (w-3)²), EVERY jump lands higher up the opposite cliff than where it started! Loss skyrockets straight to infinity (NaN).`,
            };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ background: regime.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Learning Rate Dial (Crawl, Glide, Ping-Pong, or Explode!)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold" style={{ color: regime.color }}>
          {regime.tag}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`1D gradient descent path on a parabolic loss bowl at learning rate ${lr}`}>
          <defs>
            <clipPath id="gd-bowl-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {[0, 20, 40, 60].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}
          {[-4, 0, 3, 6, 10].map((w) => (
            <text key={w} x={sx(w)} y={H - 16} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">w={w}</text>
          ))}

          {/* Target valley star */}
          <line x1={sx(3)} x2={sx(3)} y1={PAD.top} y2={PAD.top + PH} stroke="#4aaa80" strokeDasharray="3 3" opacity={0.6} />

          <g clipPath="url(#gd-bowl-clip)">
            <path d={bowlPath} fill="none" stroke="var(--color-border)" strokeWidth="2.4" />
            {/* Jumping trajectory lines */}
            {trace.slice(0, -1).map((pt, i) => {
              const nxt = trace[i + 1];
              return (
                <line
                  key={`seg-${i}`}
                  x1={sx(pt.w)}
                  y1={sy(pt.loss)}
                  x2={sx(nxt.w)}
                  y2={sy(nxt.loss)}
                  stroke={regime.color}
                  strokeWidth="2"
                  strokeDasharray="4 2"
                />
              );
            })}
            {/* Footstep dots */}
            {trace.map((pt, i) => (
              <circle
                key={`dot-${i}`}
                cx={sx(pt.w)}
                cy={sy(pt.loss)}
                r={i === 0 ? 5.5 : i === trace.length - 1 ? 6.5 : 3.5}
                fill={i === 0 ? 'var(--color-text-muted)' : regime.color}
                stroke="var(--color-bg)"
                strokeWidth="1.5"
              />
            ))}
          </g>

          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Start at w = -2.2 · True Minimum at w = 3.0 · Final Loss after {trace.length - 1} steps = {last.loss.toFixed(2)}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Learning rate presets">
          {[
            { label: 'Too Slow (0.04)', v: 4 },
            { label: 'Sweet Spot (0.25)', v: 25 },
            { label: 'Ping-Pong (0.94)', v: 94 },
            { label: 'Explode (1.06)', v: 106 },
          ].map((p) => (
            <button
              key={p.v}
              type="button"
              aria-pressed={lrInt === p.v}
              onClick={() => setLrInt(p.v)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                lrInt === p.v
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="mb-1 flex justify-between text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">Learning Rate (η)</label>
          <span className="font-mono text-[var(--color-accent-text)]">η = {lr.toFixed(2)}</span>
        </div>
        <input id={sliderId} type="range" min={2} max={112} step={1} value={lrInt} onChange={(e) => setLrInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {regime.text}
        </p>
      </div>
    </div>
  );
}
