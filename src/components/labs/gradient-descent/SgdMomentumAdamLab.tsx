import { useEffect, useId, useMemo, useState } from 'react';
import { simulateRavine } from '@lib/utils/optimisers';

const W = 680;
const H = 264;
const PAD = { top: 22, right: 24, bottom: 40, left: 32 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;
const MAX_STEPS = 26;

type OptView = 'sgd' | 'momentum' | 'adam' | 'all';

export function SgdMomentumAdamLab() {
  const [view, setView] = useState<OptView>('all');
  const [step, setStep] = useState<number>(MAX_STEPS);
  const [isPlaying, setIsPlaying] = useState(false);
  const sliderId = useId();
  const clipId = useId();

  const sx = (x: number) => Number((PAD.left + ((x + 4.4) / 8.8) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((1.8 - y) / 3.6) * PH).toFixed(1));

  const paths = useMemo(() => {
    const sgd = simulateRavine('sgd', MAX_STEPS);
    const mom = simulateRavine('momentum', MAX_STEPS);
    const adam = simulateRavine('adam', MAX_STEPS);
    return { sgd, mom, adam };
  }, []);

  useEffect(() => {
    if (!isPlaying) return;
    if (step >= MAX_STEPS) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => {
      setStep((prev) => Math.min(MAX_STEPS, prev + 1));
    }, 170);
    return () => window.clearTimeout(timer);
  }, [isPlaying, step]);

  const toSvg = (pts: typeof paths.sgd, endStep: number) =>
    pts
      .slice(0, endStep + 1)
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x)} ${sy(p.y)}`)
      .join(' ');

  const sgdSvg = useMemo(() => toSvg(paths.sgd, step), [paths.sgd, step]);
  const momSvg = useMemo(() => toSvg(paths.mom, step), [paths.mom, step]);
  const adamSvg = useMemo(() => toSvg(paths.adam, step), [paths.adam, step]);

  const curSgd = paths.sgd[step];
  const curMom = paths.mom[step];
  const curAdam = paths.adam[step];

  const handleTogglePlay = () => {
    if (isPlaying) {
      setIsPlaying(false);
      return;
    }
    if (step >= MAX_STEPS) {
      setStep(1);
    }
    setIsPlaying(true);
  };

  const handleStepChange = (nextStep: number) => {
    setIsPlaying(false);
    setStep(Math.max(1, Math.min(MAX_STEPS, nextStep)));
  };

  const explain =
    view === 'sgd'
      ? `Vanilla SGD at Step ${step} of ${MAX_STEPS} (Error ${curSgd.loss.toFixed(2)}): because the canyon walls are 60x steeper vertically than horizontally, plain SGD bounces wildly up and down and barely advances toward the center!`
      : view === 'momentum'
        ? `SGD + Momentum at Step ${step} of ${MAX_STEPS} (Error ${curMom.loss.toFixed(2)}): acting like a heavy bowling ball rolling downhill, opposite vertical zig-zags cancel out while steady forward pushes build speed cleanly!`
        : view === 'adam'
          ? `Adam Optimizer at Step ${step} of ${MAX_STEPS} (Error ${curAdam.loss.toFixed(2)}): combines Momentum with automatic per-direction braking (slowing down steep walls while speeding up the flat valley floor), steering straight to the valley bottom!`
          : step <= 6
            ? `Step ${step} of ${MAX_STEPS}: watch the opening moves from the ridge (-3.6, +1.15). Coral Vanilla SGD immediately slams across the steep walls (Error ${curSgd.loss.toFixed(2)}), while Amber Momentum (${curMom.loss.toFixed(2)}) dampens the bounce and Green Adam (${curAdam.loss.toFixed(2)}) uses per-direction braking to stay tightly aimed!`
            : `Step ${step} of ${MAX_STEPS} from the exact same ridge: Coral Vanilla SGD is still bouncing wildly up and down (Error ${curSgd.loss.toFixed(2)}), Amber Momentum glides smoothly through (${curMom.loss.toFixed(2)}), and Green Adam steers right into the valley bottom (${curAdam.loss.toFixed(2)})!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Racing Vanilla SGD vs. Momentum vs. Adam Down a Narrow Canyon
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose optimizer to display">
          {([
            { id: 'sgd' as const, label: 'Vanilla SGD' },
            { id: 'momentum' as const, label: 'Momentum' },
            { id: 'adam' as const, label: 'Adam' },
            { id: 'all' as const, label: 'Race All 3' },
          ]).map((o) => (
            <button
              key={o.id}
              type="button"
              aria-pressed={view === o.id}
              onClick={() => setView(o.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                view === o.id ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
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
          aria-label={`2D narrow canyon map at step ${step} of ${MAX_STEPS} comparing Vanilla SGD, Momentum, and Adam`}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {/* Elongated canyon contour ellipses */}
          <g clipPath={`url(#${clipId})`}>
            {[0.25, 0.8, 2.0, 4.5, 8.0].map((level) => {
              const rx = Number(((Math.sqrt(level / 0.08) / 8.8) * PW).toFixed(1));
              const ry = Number(((Math.sqrt(level / 4.8) / 3.6) * PH).toFixed(1));
              return (
                <ellipse
                  key={level}
                  cx={sx(0)}
                  cy={sy(0)}
                  rx={rx}
                  ry={ry}
                  fill="var(--color-accent)"
                  fillOpacity={0.04}
                  stroke="var(--color-border)"
                  strokeWidth="1"
                />
              );
            })}

            {(view === 'sgd' || view === 'all') && (
              <>
                <path d={sgdSvg} fill="none" stroke="#c45c5c" strokeWidth="2.3" strokeLinejoin="round" />
                {paths.sgd.slice(1, step + 1).map((p, i) => (
                  <circle key={`sgd-pt-${i}`} cx={sx(p.x)} cy={sy(p.y)} r={2.2} fill="#c45c5c" opacity={0.7} />
                ))}
                <circle cx={sx(curSgd.x)} cy={sy(curSgd.y)} r={5.5} fill="#c45c5c" stroke="var(--color-bg)" strokeWidth="2" />
              </>
            )}

            {(view === 'momentum' || view === 'all') && (
              <>
                <path d={momSvg} fill="none" stroke="#d4904a" strokeWidth="2.5" strokeLinejoin="round" />
                {paths.mom.slice(1, step + 1).map((p, i) => (
                  <circle key={`mom-pt-${i}`} cx={sx(p.x)} cy={sy(p.y)} r={2.2} fill="#d4904a" opacity={0.75} />
                ))}
                <circle cx={sx(curMom.x)} cy={sy(curMom.y)} r={5.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="2" />
              </>
            )}

            {(view === 'adam' || view === 'all') && (
              <>
                <path d={adamSvg} fill="none" stroke="#4aaa80" strokeWidth="2.8" strokeLinejoin="round" />
                {paths.adam.slice(1, step + 1).map((p, i) => (
                  <circle key={`adam-pt-${i}`} cx={sx(p.x)} cy={sy(p.y)} r={2.2} fill="#4aaa80" opacity={0.8} />
                ))}
                <circle cx={sx(curAdam.x)} cy={sy(curAdam.y)} r={5.5} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="2" />
              </>
            )}
          </g>

          {/* Contour elevation labels */}
          <text x={sx(0)} y={PAD.top + 16} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-text-subtle)">
            High Error (Steep Wall)
          </text>
          <text x={sx(0)} y={PAD.top + PH - 6} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-text-subtle)">
            High Error (Steep Wall)
          </text>

          {/* Start & Target pins */}
          <circle cx={sx(-3.6)} cy={sy(1.15)} r={5} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth="1.8" />
          <text x={sx(-3.6) + 9} y={sy(1.15) - 4} fontSize="10" fontWeight="700" fill="var(--color-text)">
            Start
          </text>

          <circle cx={sx(0)} cy={sy(0)} r={6} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="2" />
          <rect
            x={sx(0) + 10}
            y={sy(0) - 9}
            width={154}
            height={18}
            rx={4}
            fill="var(--color-bg)"
            fillOpacity={0.88}
          />
          <text x={sx(0) + 14} y={sy(0) + 3.5} fontSize="10" fontWeight="700" fill="#4aaa80">
            Valley Bottom (Lowest Error)
          </text>

          {/* Legend */}
          <text x={PAD.left + PW - 8} y={PAD.top + 14} textAnchor="end" fontSize="10" fontWeight="600" fill="#c45c5c">
            ● Vanilla SGD
          </text>
          <text x={PAD.left + PW - 8} y={PAD.top + 28} textAnchor="end" fontSize="10" fontWeight="600" fill="#d4904a">
            ● SGD + Momentum
          </text>
          <text x={PAD.left + PW - 8} y={PAD.top + 42} textAnchor="end" fontSize="10" fontWeight="600" fill="#4aaa80">
            ● Adam
          </text>

          <text x={PAD.left + PW / 2} y={H - 9} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Top-Down Map of a Steep Narrow Canyon (Step {step} of {MAX_STEPS})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        {/* Playback controls + Step Scrubber */}
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleTogglePlay}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
          >
            {isPlaying ? 'Pause Race' : step >= MAX_STEPS ? 'Replay Race' : 'Play Race'}
          </button>

          <button
            type="button"
            onClick={() => handleStepChange(step - 1)}
            disabled={step <= 1}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            Prev Step
          </button>

          <button
            type="button"
            onClick={() => handleStepChange(step + 1)}
            disabled={step >= MAX_STEPS}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            Next Step
          </button>

          <div className="ml-auto flex items-center gap-2 text-xs">
            <label htmlFor={sliderId} className="font-medium text-[var(--color-text-muted)]">
              Race Step:
            </label>
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">
              Step {step} / {MAX_STEPS}
            </span>
          </div>
        </div>

        <input
          id={sliderId}
          type="range"
          min={1}
          max={MAX_STEPS}
          step={1}
          value={step}
          onChange={(e) => handleStepChange(Number(e.target.value))}
          className="mb-3 w-full accent-[var(--color-accent)]"
        />

        {/* Live Step Error Scoreboard */}
        <div className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-3 text-xs">
          <div
            className={`rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 transition-opacity ${
              view === 'all' || view === 'sgd' ? 'opacity-100' : 'opacity-45'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold" style={{ color: '#c45c5c' }}>Vanilla SGD</span>
              <span className="font-mono font-bold text-[var(--color-text)]">Error {curSgd.loss.toFixed(2)}</span>
            </div>
          </div>
          <div
            className={`rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 transition-opacity ${
              view === 'all' || view === 'momentum' ? 'opacity-100' : 'opacity-45'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold" style={{ color: '#d4904a' }}>Momentum</span>
              <span className="font-mono font-bold text-[var(--color-text)]">Error {curMom.loss.toFixed(2)}</span>
            </div>
          </div>
          <div
            className={`rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 transition-opacity ${
              view === 'all' || view === 'adam' ? 'opacity-100' : 'opacity-45'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold" style={{ color: '#4aaa80' }}>Adam</span>
              <span className="font-mono font-bold text-[var(--color-text)]">Error {curAdam.loss.toFixed(2)}</span>
            </div>
          </div>
        </div>

        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {explain}
        </div>
      </div>
    </div>
  );
}
