import { useId, useMemo, useState } from 'react';
import { scheduleLr } from '@lib/utils/optimisers';

const W = 680;
const H = 236;
const PAD = { top: 28, right: 34, bottom: 48, left: 72 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LrScheduleLab() {
  const [mode, setMode] = useState<'constant' | 'step' | 'cosine'>('cosine');
  const [epoch, setEpoch] = useState(6);
  const sliderId = useId();

  const sx = (e: number) => Number((PAD.left + (e / 100) * PW).toFixed(1));
  const sy = (lr: number) => Number((PAD.top + (1 - lr / 0.0036) * PH).toFixed(1));

  const path = useMemo(() => {
    const pts: string[] = [];
    for (let e = 0; e <= 100; e++) {
      pts.push(`${e === 0 ? 'M' : 'L'} ${sx(e)} ${sy(scheduleLr(mode, e))}`);
    }
    return pts.join(' ');
  }, [mode]);

  const curLr = scheduleLr(mode, epoch);
  const warmupWidth = Number((sx(12) - PAD.left).toFixed(1));
  const warmupMidX = Number((PAD.left + warmupWidth / 2).toFixed(1));

  const modeTitle =
    mode === 'constant' ? 'Constant' : mode === 'step' ? 'Step Decay' : 'Warmup + Cosine Decay';

  const note =
    mode === 'constant'
      ? epoch < 40
        ? `Pass (Epoch) ${epoch} at Step Size ${curLr.toFixed(5)}: Constant speed stays locked at full throttle. Brisk steps help cover ground early, yet drag the slider toward Pass 85 to see why staying this fast hurts late in training.`
        : `Pass (Epoch) ${epoch} at Step Size ${curLr.toFixed(5)}: Still locked at full throttle late in training! A step size fast enough for early progress keeps rattling noisily off the valley walls here instead of settling softly at the lowest floor.`
      : mode === 'step'
        ? epoch < 40
          ? `Pass (Epoch) ${epoch} at Step Size ${curLr.toFixed(5)}: Step Decay holds full speed early, then drops sharply at Passes 40 and 75. Drag past Pass 40 to watch the sudden cliff drop (popular on older image networks, though you must hand-pick the drop dates).`
          : epoch < 75
            ? `Pass (Epoch) ${epoch} at Step Size ${curLr.toFixed(5)}: First sudden drop! At Pass 40, Step Decay cut the step size down to 30% for calmer strides. Older image networks often used this plan, though choosing the exact drop milestones takes guesswork.`
            : `Pass (Epoch) ${epoch} at Step Size ${curLr.toFixed(5)}: Second sudden drop! After Pass 75, Step Decay slashes the step size down to 8% for fine-tuning. It worked well on older image networks, yet modern models prefer a smooth wave over abrupt cliffs.`
        : epoch <= 12
          ? `Warmup Stage (Pass ${epoch} of 12, Step Size ${curLr.toFixed(5)}): ramps up gently while freshly randomized weights and Adam's first few speed estimates settle down, preventing wild early jumps! Drag the slider past Pass 12 to watch Cosine Decay kick in.`
          : epoch < 75
            ? `Cosine Decay Stage (Pass ${epoch}, Step Size ${curLr.toFixed(5)}): gliding smoothly down along a gentle wave, easing off the throttle as the model gets closer to the valley floor.`
            : `Cosine Decay Landing (Pass ${epoch}, Step Size ${curLr.toFixed(5)}): easing smoothly down toward zero like a landing aircraft so weights touch down softly at the lowest floor without rattling off the walls (the standard schedule for modern language and vision models!).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Learning Rate Schedules (Warmup + Cosine Decay)
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose learning rate schedule">
          {([
            { id: 'constant' as const, label: 'Constant' },
            { id: 'step' as const, label: 'Step Decay' },
            { id: 'cosine' as const, label: 'Warmup + Cosine' },
          ]).map((o) => (
            <button
              key={o.id}
              type="button"
              aria-pressed={mode === o.id}
              onClick={() => setMode(o.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                mode === o.id ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {o.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Step size schedule curve for ${modeTitle} across Pass (Epoch) 0 to 100`}
        >
          {[0, 0.001, 0.002, 0.003].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v.toFixed(3)}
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
            Step Size
          </text>

          {[0, 25, 50, 75, 100].map((e) => (
            <text key={e} x={sx(e)} y={H - 26} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              Pass {e}
            </text>
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Pass (Epoch) 0 to 100
          </text>

          {mode === 'cosine' && (
            <g>
              <rect x={PAD.left} y={PAD.top} width={warmupWidth} height={PH} fill="#4aaa80" fillOpacity={0.14} />
              <line
                x1={sx(12)}
                x2={sx(12)}
                y1={PAD.top}
                y2={PAD.top + PH}
                stroke="#4aaa80"
                strokeDasharray="3 3"
                strokeOpacity={0.5}
              />
              <text x={warmupMidX} y={PAD.top + 15} textAnchor="middle" fontSize="10" fontWeight="700" fill="#4aaa80">
                Warmup
              </text>
              <text x={Number((sx(12) + 10).toFixed(1))} y={PAD.top + 15} textAnchor="start" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
                Cosine Decay
              </text>
            </g>
          )}

          <path d={path} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" strokeLinejoin="round" />

          <line
            x1={sx(epoch)}
            x2={sx(epoch)}
            y1={sy(curLr)}
            y2={PAD.top + PH}
            stroke="var(--color-text-subtle)"
            strokeDasharray="3 2"
          />
          <circle cx={sx(epoch)} cy={sy(curLr)} r={6} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />

          <text x={PAD.left + PW - 8} y={PAD.top + 15} textAnchor="end" fontSize="10.5" fontFamily="var(--font-mono)" fontWeight="700" fill="var(--color-accent-text)">
            Pass (Epoch) {epoch} · Step Size = {curLr.toFixed(5)}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex flex-wrap justify-between gap-2 text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Inspect Training Progress: Pass (Epoch) 0 to 100
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">Pass (Epoch) {epoch}</span>
        </div>
        <input
          id={sliderId}
          type="range"
          min={0}
          max={100}
          step={1}
          value={epoch}
          onChange={(e) => setEpoch(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {note}
        </div>
      </div>
    </div>
  );
}
