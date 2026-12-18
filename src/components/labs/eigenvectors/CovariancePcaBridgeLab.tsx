import { useId, useState } from 'react';

const W = 680;
const H = 252;
const CX = 340;
const CY = 128;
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

function trimArrowLine(x1: number, y1: number, x2: number, y2: number, trim = 7) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const dist = Math.hypot(dx, dy);
  if (dist <= trim + 1) {
    return { x: x2, y: y2, hasShaft: false };
  }
  const ratio = (dist - trim) / dist;
  return {
    x: Number((x1 + dx * ratio).toFixed(1)),
    y: Number((y1 + dy * ratio).toFixed(1)),
    hasShaft: true,
  };
}

export function CovariancePcaBridgeLab() {
  // Start at 0 (round cloud) so the learner sees equal spread first and slides right to trigger the PCA compression aha!
  const [rhoInt, setRhoInt] = useState(0);
  const rhoId = useId();
  const pc1MarkerId = useId();
  const pc2MarkerId = useId();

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

  const pc1TipX = sx(pc1Tip.x);
  const pc1TipY = sy(pc1Tip.y);
  const pc2TipX = sx(pc2Tip.x);
  const pc2TipY = sy(pc2Tip.y);

  const pc1End = trimArrowLine(CX, CY, pc1TipX, pc1TipY, 8);
  const pc2End = trimArrowLine(CX, CY, pc2TipX, pc2TipY, 7);

  // Geometric 90-degree corner bracket between 45 deg (PC1) and 135 deg (PC2)
  const cornerDist = 13;
  const c1x = Number((CX + cornerDist * Math.SQRT1_2).toFixed(1));
  const c1y = Number((CY - cornerDist * Math.SQRT1_2).toFixed(1));
  const c2x = CX;
  const c2y = Number((CY - cornerDist * Math.SQRT2).toFixed(1));
  const c3x = Number((CX - cornerDist * Math.SQRT1_2).toFixed(1));
  const c3y = Number((CY - cornerDist * Math.SQRT1_2).toFixed(1));

  const presets = [
    { label: 'Round cloud (0.00)', value: 0 },
    { label: 'Mild tilt (0.40)', value: 40 },
    { label: 'Strong link (0.80)', value: 80 },
    { label: 'Tight cigar (0.90)', value: 90 },
  ];

  const isRound = pc1Pct <= 55;
  const canDropPc2 = pc1Pct >= 80;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Covariance Eigenvectors = PCA&apos;s Spread Axes
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Main axis (PC1) = <strong className="text-[var(--color-domain-4)]">{pc1Pct}%</strong> · Secondary (PC2) ={' '}
          <strong className="text-[var(--color-domain-5)]">{pc2Pct}%</strong>
        </span>
      </div>

      <div className="px-4 pb-3 pt-3">
        {/* Preset buttons + plain-English legend */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
              <strong className="font-medium text-[var(--color-text)]">Main spread axis (PC1)</strong>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
              <strong className="font-medium text-[var(--color-text)]">Secondary spread axis (PC2)</strong>
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {presets.map((p) => (
              <button
                key={p.value}
                type="button"
                aria-pressed={rhoInt === p.value}
                onClick={() => setRhoInt(p.value)}
                className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                  rhoInt === p.value
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Data cloud with correlation ${rho.toFixed(2)} showing 90-degree perpendicular PCA axes capturing ${pc1Pct}% along PC1 and ${pc2Pct}% along PC2`}
        >
          <defs>
            <marker
              id={pc1MarkerId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="10"
              markerHeight="10"
              orient="auto"
              markerUnits="userSpaceOnUse"
            >
              <path d="M 0 1 L 10 5 L 0 9 Z" fill="var(--color-domain-4)" />
            </marker>
            <marker
              id={pc2MarkerId}
              viewBox="0 0 9 9"
              refX="2"
              refY="4.5"
              markerWidth="9"
              markerHeight="9"
              orient="auto"
              markerUnits="userSpaceOnUse"
            >
              <path d="M 0 1 L 9 4.5 L 0 8 Z" fill="var(--color-domain-5)" />
            </marker>
          </defs>

          {/* Axes */}
          <line x1={36} x2={W - 36} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={18} y2={H - 18} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <text x={W - 40} y={CY - 7} textAnchor="end" fontSize="10" fill="var(--color-text-subtle)">
            Feature 1
          </text>
          <text x={CX + 8} y={24} fontSize="10" fill="var(--color-text-subtle)">
            Feature 2
          </text>

          {/* Covariance ellipse rotated -45 deg in SVG coords (+45 deg in math coords) */}
          <ellipse
            cx={CX}
            cy={CY}
            rx={Number((s1 * SCALE * 1.15).toFixed(1))}
            ry={Number((s2 * SCALE * 1.15).toFixed(1))}
            transform={`rotate(-45 ${CX} ${CY})`}
            fill="var(--color-domain-4)"
            fillOpacity={0.1}
            stroke="var(--color-domain-4)"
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
                fillOpacity={0.62}
              />
            );
          })}

          {/* 90-degree perpendicular square corner marker */}
          <polyline
            points={`${c1x},${c1y} ${c2x},${c2y} ${c3x},${c3y}`}
            fill="none"
            stroke="var(--color-text-subtle)"
            strokeWidth="1.3"
          />
          <text
            x={CX}
            y={Number((c2y - 5).toFixed(1))}
            textAnchor="middle"
            fontSize="9.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            fill="var(--color-text-subtle)"
          >
            90°
          </text>

          {/* Main spread axis (PC1) */}
          {pc1End.hasShaft && (
            <line
              x1={CX}
              y1={CY}
              x2={pc1End.x}
              y2={pc1End.y}
              stroke="var(--color-domain-4)"
              strokeWidth="3.8"
              strokeLinecap="round"
              markerEnd={`url(#${pc1MarkerId})`}
            />
          )}
          <text
            x={Number((pc1TipX + 10).toFixed(1))}
            y={Number((pc1TipY - 4).toFixed(1))}
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            Main spread axis (PC1)
          </text>

          {/* Secondary spread axis (PC2) */}
          {pc2End.hasShaft && (
            <line
              x1={CX}
              y1={CY}
              x2={pc2End.x}
              y2={pc2End.y}
              stroke="var(--color-domain-5)"
              strokeWidth="3.2"
              strokeLinecap="round"
              markerEnd={`url(#${pc2MarkerId})`}
            />
          )}
          <text
            x={Number((pc2TipX - 10).toFixed(1))}
            y={Number((pc2TipY - 4).toFixed(1))}
            textAnchor="end"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-5)"
          >
            Secondary axis (PC2)
          </text>

          {/* Origin */}
          <circle cx={CX} cy={CY} r={3.6} fill="var(--color-text)" />
        </svg>

        {/* Live Symmetric Covariance Table + Spread Split Bar */}
        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <div className="mb-2 flex items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold text-[var(--color-text)]">Symmetric Covariance Table (Σ)</span>
              <span className="text-[var(--color-text-subtle)]">Mirror entries match</span>
            </div>
            <div className="grid grid-cols-3 gap-1.5 text-center font-mono text-xs">
              <div />
              <div className="text-[10px] text-[var(--color-text-subtle)]">Feat 1</div>
              <div className="text-[10px] text-[var(--color-text-subtle)]">Feat 2</div>

              <div className="self-center text-right text-[10px] text-[var(--color-text-subtle)]">Feat 1</div>
              <div className="rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] py-1 text-[var(--color-text)]">
                1.00
              </div>
              <div className="rounded-[var(--radius-sm)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] py-1 font-semibold text-[var(--color-accent-text)]">
                {rho.toFixed(2)}
              </div>

              <div className="self-center text-right text-[10px] text-[var(--color-text-subtle)]">Feat 2</div>
              <div className="rounded-[var(--radius-sm)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] py-1 font-semibold text-[var(--color-accent-text)]">
                {rho.toFixed(2)}
              </div>
              <div className="rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] py-1 text-[var(--color-text)]">
                1.00
              </div>
            </div>
          </div>

          <div className="flex flex-col justify-between rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <div>
              <div className="mb-2 flex items-center justify-between gap-2 text-[11px]">
                <span className="font-semibold text-[var(--color-text)]">Spread Captured (Eigenvalues)</span>
                <span className="font-mono text-[var(--color-text-subtle)]">Always 90° apart</span>
              </div>
              <div className="flex h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]" role="presentation">
                <div
                  className="h-full transition-all duration-200"
                  style={{ width: `${pc1Pct}%`, backgroundColor: 'var(--color-domain-4)' }}
                />
                <div
                  className="h-full transition-all duration-200"
                  style={{ width: `${pc2Pct}%`, backgroundColor: 'var(--color-domain-5)' }}
                />
              </div>
            </div>

            <div className="mt-3 space-y-1 font-mono text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[var(--color-domain-4)]">Main spread axis (PC1)</span>
                <span className="font-semibold text-[var(--color-text)]">
                  λ₁ = {lam1.toFixed(2)} ({pc1Pct}%)
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--color-domain-5)]">Secondary spread axis (PC2)</span>
                <span className="font-semibold text-[var(--color-text)]">
                  λ₂ = {lam2.toFixed(2)} ({pc2Pct}%)
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="text-xs">
          <div className="mb-1.5 flex flex-wrap justify-between gap-2">
            <label htmlFor={rhoId} className="font-medium text-[var(--color-text)]">
              Feature correlation (ρ): slide from a round cloud (0.00) to a tight diagonal cloud (0.90)
            </label>
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">{rho.toFixed(2)}</span>
          </div>
          <input
            id={rhoId}
            type="range"
            min={0}
            max={90}
            step={5}
            value={rhoInt}
            onChange={(e) => setRhoInt(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isRound && (
            <span>
              <strong className="text-[var(--color-domain-5)]">Round cloud (ρ = {rho.toFixed(2)}):</strong> Feature 1
              and Feature 2 move almost independently, so the points spread nearly equally in both perpendicular
              directions (PC1 holds <strong className="text-[var(--color-text)]">{pc1Pct}%</strong>, PC2 holds{' '}
              <strong className="text-[var(--color-text)]">{pc2Pct}%</strong>). You{' '}
              <strong className="text-[var(--color-text)]">cannot</strong> safely drop the secondary axis here without
              throwing away almost half of your data! Slide correlation higher to see when PCA compression starts to
              pay off.
            </span>
          )}
          {!isRound && !canDropPc2 && (
            <span>
              <strong className="text-[var(--color-text)]">Moderately stretched oval (ρ = {rho.toFixed(2)}):</strong>{' '}
              notice that the mirror entries in the symmetric covariance table still lock PC1 and PC2 at an exact 90°.
              The main spread axis (PC1) now carries{' '}
              <strong className="text-[var(--color-domain-4)]">{pc1Pct}%</strong> of total spread (λ₁ ={' '}
              {lam1.toFixed(2)}), while the secondary axis (PC2) still holds a meaningful{' '}
              <strong className="text-[var(--color-domain-5)]">{pc2Pct}%</strong> (λ₂ = {lam2.toFixed(2)}). Keep
              sliding toward 0.80 or 0.90 to compare how much variance PC2 retains.
            </span>
          )}
          {canDropPc2 && (
            <span>
              <strong className="text-[var(--color-domain-4)]">
                Most variance lies on PC1 (ρ = {rho.toFixed(2)})!
              </strong>{' '}
              Because the covariance table is symmetric, its eigenvectors stay guaranteed 90° perpendicular, and the
              main spread axis (PC1) now captures{' '}
              <strong className="text-[var(--color-domain-4)]">{pc1Pct}%</strong> of all data spread (λ₁ ={' '}
              {lam1.toFixed(2)}). With only{' '}
              <strong className="text-[var(--color-domain-5)]">{pc2Pct}%</strong> left along the secondary axis (λ₂ ={' '}
              {lam2.toFixed(2)}), dropping PC2 would lose that variance. Check whether your task needs it.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
