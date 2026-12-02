import { useId, useMemo, useState } from 'react';
import { simulate1DBowl } from '@lib/utils/optimisers';

const W = 680;
const H = 260;
const PAD = { top: 26, right: 26, bottom: 44, left: 64 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LearningRateBowlLab() {
  const [lrInt, setLrInt] = useState(94); // Start in Ping-Pong so numbered hops show the problem immediately
  const sliderId = useId();
  const clipId = useId();
  const arrowId = useId();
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
          text: `At Step Size (η) = ${lr.toFixed(2)}, every stride is tiny. After 14 updates, the model is still far up the left wall (Error = ${last.loss.toFixed(1)}): safe, yet painfully slow on real GPUs.`,
        }
      : lr <= 0.65
        ? {
            tag: 'Sweet Spot (Fast & Smooth)',
            color: '#4aaa80',
            text: `At Step Size (η) = ${lr.toFixed(2)}, gradient descent glides smoothly straight to the valley floor (w = ${last.w.toFixed(2)}, Error = ${last.loss.toFixed(2)}) in just a few clean hops!`,
          }
        : lr < 1.0
          ? {
              tag: 'Overshooting (Ping-Pong)',
              color: '#d4904a',
              text: `At Step Size (η) = ${lr.toFixed(2)}, each step leaps completely across the bottom onto the opposite wall (follow Start -> 1 -> 2 -> 3)! It wastes time bouncing back and forth before slowly settling.`,
            }
          : {
              tag: 'Diverging (Exploding!)',
              color: '#c45c5c',
              text: `At Step Size (η) = ${lr.toFixed(2)} (past the 1.00 safe speed limit for this bowl), EVERY jump lands higher up the opposite cliff than where it started! Error skyrockets toward infinity until training hits an overflow crash (NaN).`,
            };

  const stepBadges = useMemo(() => {
    const badges: Array<{ idx: number; label: string; lx: number; ly: number }> = [];
    const maxIdx = Math.min(3, trace.length - 1);
    for (let i = 0; i <= maxIdx; i++) {
      const pt = trace[i];
      if (pt.loss > 59 || pt.w < -4.8 || pt.w > 10.8) continue;
      const cx = sx(pt.w);
      const cy = sy(pt.loss);

      let lx = cx;
      let ly = cy - 14;
      if (i === 0) {
        lx = cx - 26;
        ly = cy - 6;
      } else if (pt.w < 3) {
        lx = lr >= 0.5 ? cx - 13 : cx + 10;
        ly = cy - 12;
      } else {
        lx = cx > PAD.left + PW - 34 ? cx - 14 : cx + 13;
        ly = cy - 11;
      }

      lx = Math.max(PAD.left + 16, Math.min(PAD.left + PW - 16, lx));
      ly = Math.max(PAD.top + 13, Math.min(PAD.top + PH - 10, ly));

      const overlaps = badges.some((b) => Math.hypot(b.lx - lx, b.ly - ly) < 18);
      if (i === 0 || !overlaps) {
        badges.push({ idx: i, label: i === 0 ? 'Start' : String(i), lx, ly });
      }
    }
    return badges;
  }, [trace, lr]);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: regime.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Step Size (Learning Rate) Dial
          </span>
        </div>

        <span className="font-mono text-xs font-semibold" style={{ color: regime.color }}>
          {regime.tag}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`1D gradient descent path on a U-shaped error bowl at Step Size ${lr.toFixed(2)}`}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
            <marker
              id={arrowId}
              viewBox="0 0 8 8"
              refX="6.5"
              refY="4"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 7 4 L 0 7 z" fill={regime.color} />
            </marker>
          </defs>

          {[0, 20, 40, 60].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Error (Loss)
          </text>

          {[-4, 0, 3, 6, 10].map((w) => (
            <text key={w} x={sx(w)} y={H - 24} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              w={w}
            </text>
          ))}

          {/* Target valley floor line */}
          <line x1={sx(3)} x2={sx(3)} y1={PAD.top + 14} y2={PAD.top + PH} stroke="#4aaa80" strokeDasharray="3 3" opacity={0.65} />
          <text x={sx(3)} y={PAD.top + 10} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#4aaa80">
            Lowest Error (w = 3)
          </text>

          <g clipPath={`url(#${clipId})`}>
            <path d={bowlPath} fill="none" stroke="var(--color-border)" strokeWidth="2.4" />
            {/* Jumping trajectory lines with direction arrows on the first hops */}
            {trace.slice(0, -1).map((pt, i) => {
              const nxt = trace[i + 1];
              const x1 = sx(pt.w);
              const y1 = sy(pt.loss);
              const x2Raw = sx(nxt.w);
              const y2Raw = sy(nxt.loss);
              const dx = x2Raw - x1;
              const dy = y2Raw - y1;
              const dist = Math.hypot(dx, dy);
              const showArrow = i < 4 && dist >= 28;
              const x2 = showArrow ? Number((x2Raw - (dx / dist) * 7).toFixed(1)) : x2Raw;
              const y2 = showArrow ? Number((y2Raw - (dy / dist) * 7).toFixed(1)) : y2Raw;

              return (
                <line
                  key={`seg-${i}`}
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke={regime.color}
                  strokeWidth="2"
                  strokeDasharray="4 2"
                  markerEnd={showArrow ? `url(#${arrowId})` : undefined}
                />
              );
            })}
            {/* Footstep dots */}
            {trace.map((pt, i) => (
              <circle
                key={`dot-${i}`}
                cx={sx(pt.w)}
                cy={sy(pt.loss)}
                r={i === 0 ? 5.5 : i === trace.length - 1 ? 6 : 3.5}
                fill={i === 0 ? 'var(--color-text-muted)' : regime.color}
                stroke="var(--color-bg)"
                strokeWidth="1.5"
              />
            ))}
          </g>

          {/* Hop order badges: Start, 1, 2, 3 */}
          {stepBadges.map((b) =>
            b.idx === 0 ? (
              <g key="badge-start">
                <rect
                  x={b.lx - 18}
                  y={b.ly - 8}
                  width={36}
                  height={16}
                  rx={4}
                  fill="var(--color-bg)"
                  stroke="var(--color-border)"
                  strokeWidth="1"
                />
                <text x={b.lx} y={b.ly + 3.5} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-text)">
                  {b.label}
                </text>
              </g>
            ) : (
              <g key={`badge-${b.idx}`}>
                <circle cx={b.lx} cy={b.ly} r={8.5} fill="var(--color-bg)" stroke={regime.color} strokeWidth="1.4" />
                <text x={b.lx} y={b.ly + 3.5} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fontWeight="700" fill={regime.color}>
                  {b.label}
                </text>
              </g>
            )
          )}

          <text x={PAD.left + PW / 2} y={H - 7} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {lr >= 1.0
              ? `Start at w = -2.2 · True Minimum at w = 3.0 · Error after ${trace.length - 1} steps = ${last.loss.toFixed(1)} (exploding!)`
              : `Start at w = -2.2 · True Minimum at w = 3.0 · Final Error after ${trace.length - 1} steps = ${last.loss.toFixed(2)}`}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2 text-xs text-[var(--color-text-muted)]">
          Tap a preset (or drag the slider) and follow the numbered hops (<span className="font-mono font-semibold text-[var(--color-text)]">Start -&gt; 1 -&gt; 2 -&gt; 3</span>):
        </div>

        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Step size presets">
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

        <div className="mb-1 flex flex-wrap justify-between gap-2 text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Step Size / Learning Rate (η)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">Step Size (η) = {lr.toFixed(2)}</span>
        </div>
        <input
          id={sliderId}
          type="range"
          min={2}
          max={112}
          step={1}
          value={lrInt}
          onChange={(e) => setLrInt(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {regime.text}
        </div>
      </div>
    </div>
  );
}
