import { useMemo, useState } from 'react';
import { simulateRavine } from '@lib/utils/optimisers';

const W = 680;
const H = 250;
const PAD = { top: 20, right: 24, bottom: 38, left: 50 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

type OptView = 'sgd' | 'momentum' | 'adam' | 'all';

export function SgdMomentumAdamLab() {
  const [view, setView] = useState<OptView>('all');

  const sx = (x: number) => Number((PAD.left + ((x + 4.4) / 8.8) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((1.8 - y) / 3.6) * PH).toFixed(1));

  const paths = useMemo(() => {
    const sgd = simulateRavine('sgd', 26);
    const mom = simulateRavine('momentum', 26);
    const adam = simulateRavine('adam', 26);
    const toSvg = (pts: typeof sgd) =>
      pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x)} ${sy(p.y)}`).join(' ');
    return {
      sgd,
      mom,
      adam,
      sgdSvg: toSvg(sgd),
      momSvg: toSvg(mom),
      adamSvg: toSvg(adam),
    };
  }, []);

  const explain =
    view === 'sgd'
      ? `Vanilla SGD (Final Loss ${paths.sgd[paths.sgd.length - 1].loss.toFixed(2)}): because the canyon walls are 60x steeper vertically than horizontally, plain SGD bounces wildly north-south and barely advances toward the centre!`
      : view === 'momentum'
        ? `SGD + Momentum (Final Loss ${paths.mom[paths.mom.length - 1].loss.toFixed(2)}): acting like a heavy bowling ball rolling downhill, opposite vertical zig-zags cancel out while consistent horizontal pushes build speed cleanly!`
        : view === 'adam'
          ? `Adam Optimizer (Final Loss ${paths.adam[paths.adam.length - 1].loss.toFixed(2)}): combines Momentum with per-weight adaptive scaling (dividing steep axes by their gradient RMS and boosting gentle axes), cutting straight to the bullseye!`
          : 'All 3 optimizers launched from the exact same ridge (-3.6, +1.15) for 26 steps: notice Coral SGD trapped bouncing up and down, Amber Momentum rolling smoothly through, and Green Adam steering right into the minimum!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Racing SGD vs. Momentum vs. Adam Down a Narrow Canyon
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
                view === o.id ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
              }`}
            >
              {o.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="2D narrow loss valley contours comparing SGD, Momentum, and Adam trajectories">
          <defs>
            <clipPath id="gd-ravine-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {/* Elongated canyon contour ellipses */}
          <g clipPath="url(#gd-ravine-clip)">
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
              <path d={paths.sgdSvg} fill="none" stroke="#c45c5c" strokeWidth="2.3" />
            )}
            {(view === 'momentum' || view === 'all') && (
              <path d={paths.momSvg} fill="none" stroke="#d4904a" strokeWidth="2.5" />
            )}
            {(view === 'adam' || view === 'all') && (
              <path d={paths.adamSvg} fill="none" stroke="#4aaa80" strokeWidth="2.8" />
            )}
          </g>

          {/* Start & Target pins */}
          <circle cx={sx(-3.6)} cy={sy(1.15)} r={5.5} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth="1.8" />
          <text x={sx(-3.6) + 9} y={sy(1.15) - 4} fontSize="10" fontWeight="700" fill="var(--color-text)">Start</text>
          <circle cx={sx(0)} cy={sy(0)} r={6} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="2" />
          <text x={sx(0) + 10} y={sy(0) + 4} fontSize="10" fontWeight="700" fill="#4aaa80">Minimum (0, 0)</text>

          <text x={PAD.left + PW - 8} y={PAD.top + 14} textAnchor="end" fontSize="10" fontWeight="600" fill="#c45c5c">● Vanilla SGD</text>
          <text x={PAD.left + PW - 8} y={PAD.top + 28} textAnchor="end" fontSize="10" fontWeight="600" fill="#d4904a">● SGD + Momentum</text>
          <text x={PAD.left + PW - 8} y={PAD.top + 42} textAnchor="end" fontSize="10" fontWeight="600" fill="#4aaa80">● Adam</text>
          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Top-Down Map of a Steep Narrow Ravine (26 Optimizer Steps Each)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {explain}
        </p>
      </div>
    </div>
  );
}
