import { useId, useState } from 'react';

const W = 680;
const H = 245;
const CX = 340;
const CY = 124;
const SCALE = 58;

// Deterministic unit-circle-like normalized base coordinates (u along 45 deg, v along 135 deg)
const BASE_PTS: [number, number][] = [
  [-1.25, 0.2],
  [-1.05, -0.45],
  [-0.85, 0.55],
  [-0.65, -0.15],
  [-0.5, 0.72],
  [-0.35, -0.68],
  [-0.2, 0.25],
  [-0.08, -0.4],
  [0.12, 0.52],
  [0.25, -0.22],
  [0.42, 0.65],
  [0.58, -0.58],
  [0.72, 0.18],
  [0.9, -0.35],
  [1.08, 0.42],
  [1.22, -0.18],
];

export function CovariancePcaBridgeLab() {
  // rhoInt: 0..90 -> correlation rho = 0.0..0.9
  const [rhoInt, setRhoInt] = useState(80);
  const rhoId = useId();

  const rho = rhoInt / 100;
  // Symmetric covariance matrix Sigma = [[1, rho], [rho, 1]]
  // Exact eigenvalues: lambda1 = 1 + rho (along 45 deg), lambda2 = 1 - rho (along 135 deg)
  const lam1 = 1 + rho;
  const lam2 = 1 - rho;
  const s1 = Math.sqrt(lam1);
  const s2 = Math.sqrt(lam2);

  const pc1Pct = Math.round((lam1 / (lam1 + lam2)) * 100);
  const pc2Pct = 100 - pc1Pct;

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Project (u along 45 deg, v along 135 deg) to world (x, y)
  const toWorld = (u: number, v: number) => ({
    x: u * Math.SQRT1_2 - v * Math.SQRT1_2,
    y: u * Math.SQRT1_2 + v * Math.SQRT1_2,
  });

  const pc1Tip = toWorld(s1 * 1.15, 0);
  const pc2Tip = toWorld(0, s2 * 1.15);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Covariance Eigenvectors = PCA&apos;s Principal Axes
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          PC1 Variance = <strong className="text-[var(--color-domain-4)]">{pc1Pct}%</strong> · PC2 ={' '}
          <strong className="text-[var(--color-text)]">{pc2Pct}%</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Data cloud with correlation ${rho.toFixed(1)} showing orthogonal PCA eigenvectors capturing ${pc1Pct}% and ${pc2Pct}% variance`}
        >
          {/* Axes */}
          <line x1={40} x2={W - 40} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border-subtle)" strokeWidth="1.2" />

          {/* 1-sigma covariance ellipse rotated -45 deg in SVG coords (+45 deg in math coords) */}
          <ellipse
            cx={CX}
            cy={CY}
            rx={Number((s1 * SCALE * 1.15).toFixed(1))}
            ry={Number((s2 * SCALE * 1.15).toFixed(1))}
            transform={`rotate(-45 ${CX} ${CY})`}
            fill="#4aaa80"
            fillOpacity={0.1}
            stroke="#4aaa80"
            strokeOpacity={0.55}
            strokeWidth="1.6"
            strokeDasharray="5 3"
          />

          {/* Data cloud dots */}
          {BASE_PTS.map(([u, v], idx) => {
            const pt = toWorld(u * s1 * 0.95, v * s2 * 0.95);
            return (
              <circle
                key={`cloud-${idx}`}
                cx={sx(pt.x)}
                cy={sy(pt.y)}
                r={4.2}
                fill="var(--color-text-muted)"
                fillOpacity={0.65}
              />
            );
          })}

          {/* PC1 Eigenvector (largest eigenvalue lambda1) */}
          <line x1={CX} y1={CY} x2={sx(pc1Tip.x)} y2={sy(pc1Tip.y)} stroke="#4aaa80" strokeWidth="3.6" strokeLinecap="round" />
          <circle cx={sx(pc1Tip.x)} cy={sy(pc1Tip.y)} r={5.5} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="1.8" />

          {/* PC2 Eigenvector (orthogonal, smaller eigenvalue lambda2) */}
          <line x1={CX} y1={CY} x2={sx(pc2Tip.x)} y2={sy(pc2Tip.y)} stroke="#d97757" strokeWidth="3" strokeLinecap="round" />
          <circle cx={sx(pc2Tip.x)} cy={sy(pc2Tip.y)} r={5} fill="#d97757" stroke="var(--color-bg)" strokeWidth="1.8" />
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Readouts */}
          <text x={22} y={28} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            Covariance Σ = [[1.0, {rho.toFixed(1)}], [{rho.toFixed(1)}, 1.0]]
          </text>
          <text x={22} y={45} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80">
            Green PC1: λ₁ = {lam1.toFixed(2)} ({pc1Pct}% variance)
          </text>
          <text x={22} y={62} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#d97757">
            Coral PC2: λ₂ = {lam2.toFixed(2)} ({pc2Pct}% variance) · Always 90°!
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="text-xs">
          <div className="mb-1 flex justify-between">
            <label htmlFor={rhoId} className="font-medium text-[var(--color-text)]">
              Feature Correlation (ρ)
            </label>
            <span className="font-mono text-[var(--color-accent-text)]">{rho.toFixed(2)}</span>
          </div>
          <input
            id={rhoId}
            type="range"
            min={0}
            max={90}
            step={10}
            value={rhoInt}
            onChange={(e) => setRhoInt(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Because every covariance matrix is <strong>real and symmetric</strong> (Σ = Σᵀ), the Spectral Theorem guarantees its eigenvectors are <strong>always 90° perpendicular</strong>! As correlation climbs toward <strong>0.90</strong>, PC1&apos;s eigenvalue swells to <strong>{lam1.toFixed(2)}</strong> ({pc1Pct}% of total variance), letting PCA safely drop PC2!
        </p>
      </div>
    </div>
  );
}
