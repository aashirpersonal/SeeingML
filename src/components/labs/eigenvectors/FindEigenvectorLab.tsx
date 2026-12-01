import { useId, useState } from 'react';

const W = 680;
const H = 250;
const CX = 340;
const CY = 132;
const SCALE = 34;

// Symmetric matrix A = [[2, 1], [1, 2]] -> eigenvectors at 45 deg (lambda=3) and 135 deg (lambda=1)
const A = [
  [2, 1],
  [1, 2],
] as const;

export function FindEigenvectorLab() {
  const [deg, setDeg] = useState(15);
  const degId = useId();

  const rad = (deg * Math.PI) / 180;
  const vx = Math.cos(rad);
  const vy = Math.sin(rad);

  const avx = A[0][0] * vx + A[0][1] * vy;
  const avy = A[1][0] * vx + A[1][1] * vy;

  const avMag = Math.hypot(avx, avy);
  const dot = vx * avx + vy * avy;
  const cosGap = Math.max(-1, Math.min(1, dot / avMag));
  const angleGapDeg = Number(((Math.acos(cosGap) * 180) / Math.PI).toFixed(1));

  const isEigen = angleGapDeg <= 0.5;
  const eigenVal = Number((dot).toFixed(2));

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Faint span line of v
  const lineStart = { x: -3.6 * vx, y: -3.6 * vy };
  const lineEnd = { x: 3.6 * vx, y: 3.6 * vy };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Hunt the Eigenvectors (Spin v Until A·v Locks On!)
          </span>
        </div>

        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            isEigen
              ? 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
              : 'bg-[var(--color-bg)] text-[var(--color-text-muted)]'
          }`}
        >
          {isEigen
            ? `EIGENVECTOR FOUND! λ = ${eigenVal.toFixed(1)}`
            : `Angle Gap: ${angleGapDeg.toFixed(1)}°`}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setDeg(15)}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              deg === 15
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Off-Line Probe (15°)
          </button>
          <button
            type="button"
            onClick={() => setDeg(45)}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              deg === 45
                ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Eigenvector 1 (45°, λ₁ = 3)
          </button>
          <button
            type="button"
            onClick={() => setDeg(135)}
            className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              deg === 135
                ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Eigenvector 2 (135°, λ₂ = 1)
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Probe arrow v at ${deg} degrees compared with transformed arrow A times v, angle gap ${angleGapDeg} degrees`}
        >
          {/* Axes */}
          <line x1={32} x2={W - 32} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border-subtle)" strokeWidth="1.2" />

          {/* Unit circle reference */}
          <circle cx={CX} cy={CY} r={SCALE} fill="none" stroke="var(--color-border)" strokeDasharray="3 3" />

          {/* Span line through v */}
          <line
            x1={sx(lineStart.x)}
            y1={sy(lineStart.y)}
            x2={sx(lineEnd.x)}
            y2={sy(lineEnd.y)}
            stroke={isEigen ? '#4aaa80' : 'var(--color-border)'}
            strokeWidth={isEigen ? 2 : 1.3}
            strokeDasharray="5 4"
            strokeOpacity={isEigen ? 0.75 : 0.7}
          />

          {/* Transformed vector A*v (Green when aligned, Coral when knocked off-line) */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(avx)}
            y2={sy(avy)}
            stroke={isEigen ? '#4aaa80' : '#d97757'}
            strokeWidth="3.5"
            strokeLinecap="round"
          />
          <circle
            cx={sx(avx)}
            cy={sy(avy)}
            r={6.5}
            fill={isEigen ? '#4aaa80' : '#d97757'}
            stroke="var(--color-bg)"
            strokeWidth="2"
          />

          {/* Input unit vector v */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(vx)}
            y2={sy(vy)}
            stroke="var(--color-accent)"
            strokeWidth="3"
            strokeLinecap="round"
          />
          <circle cx={sx(vx)} cy={sy(vy)} r={5.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="1.8" />
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Labels */}
          <text x={22} y={26} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            Matrix A = [[2, 1], [1, 2]]
          </text>
          <text x={22} y={43} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
            Input unit v ({deg}°): [{vx.toFixed(2)}, {vy.toFixed(2)}]
          </text>
          <text x={22} y={60} fontSize="10.5" fontWeight="600" fill={isEigen ? '#4aaa80' : '#d97757'}>
            Output A·v: [{avx.toFixed(2)}, {avy.toFixed(2)}] (length {avMag.toFixed(2)})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="text-xs">
          <div className="mb-1 flex justify-between">
            <label htmlFor={degId} className="font-medium text-[var(--color-text)]">
              Spin Probe Arrow v (0° → 180°)
            </label>
            <span className="font-mono text-[var(--color-accent-text)]">{deg}°</span>
          </div>
          <input
            id={degId}
            type="range"
            min={0}
            max={180}
            step={5}
            value={deg}
            onChange={(e) => setDeg(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isEigen ? (
            <>
              <strong>Locked straight on!</strong> At <strong>{deg}°</strong>, matrix A does NOT knock v sideways at all: it simply scales v by exact eigenvalue <strong>λ = {eigenVal.toFixed(1)}</strong> (A·v = {eigenVal.toFixed(1)}·v)!
            </>
          ) : (
            <>
              At <strong>{deg}°</strong>, matrix A bends v sideways by <strong>{angleGapDeg.toFixed(1)}°</strong>, so this arrow is NOT an eigenvector. Slowly sweep the slider until the dashed span line lights up green (hint: try <strong>45°</strong> and <strong>135°</strong>)!
            </>
          )}
        </p>
      </div>
    </div>
  );
}
