import { useState } from 'react';
import { SVM_SEPARABLE } from '@lib/utils/svm';

const W = 680;
const H = 264;
const PAD = { top: 20, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

type Mode = 'skinny' | 'max-margin' | 'nudge-interior' | 'nudge-sv';

export function MaxMarginRoadLab() {
  const [mode, setMode] = useState<Mode>('max-margin');

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  // Points with optional perturbation
  const points = SVM_SEPARABLE.map((p) => {
    if (mode === 'nudge-interior' && p.id === 'p1') {
      return { ...p, x: 93, y: 88 };
    }
    if (mode === 'nudge-sv' && p.id === 'p6') {
      return { ...p, x: 40, y: 60 }; // moves closer to the street: x+y drops from 116 to 100!
    }
    return p;
  });

  // Compute highway geometry for each mode
  // Line equation: a*x + b*y = c -> y = (c - a*x) / b
  const geom = (() => {
    if (mode === 'skinny') {
      // Legal separator, but dangerously tilted & grazing d7 (52,32) and p6 (46,70)
      return {
        x1: 22, y1: 100, x2: 74, y2: 0,
        upX1: 25, upY1: 100, upX2: 77, upY2: 0,
        dnX1: 19, dnY1: 100, dnX2: 71, dnY2: 0,
        marginWidth: '4.1 units (Risky!)',
      };
    }
    if (mode === 'nudge-sv') {
      // p6 moved to (40, 60) -> x+y = 100, narrowing the street & shifting centre to x+y = 92!
      return {
        x1: 0, y1: 92, x2: 92, y2: 0,
        upX1: 0, upY1: 100, upX2: 100, upY2: 0,
        dnX1: 0, dnY1: 84, dnX2: 84, dnY2: 0,
        marginWidth: '11.3 units (Shifted & Narrowed!)',
      };
    }
    // max-margin AND nudge-interior produce the EXACT SAME road (x+y = 100, gutters at 84 & 116)
    return {
      x1: 0, y1: 100, x2: 100, y2: 0,
      upX1: 16, upY1: 100, upX2: 100, upY2: 16,
      dnX1: 0, dnY1: 84, dnX2: 84, dnY2: 0,
      marginWidth: '22.6 units (Widest Safe Street!)',
    };
  })();

  const polyPts = `${sx(geom.upX1)},${sy(geom.upY1)} ${sx(geom.upX2)},${sy(geom.upY2)} ${sx(geom.dnX2)},${sy(geom.dnY2)} ${sx(geom.dnX1)},${sy(geom.dnY1)}`;

  const message =
    mode === 'skinny'
      ? 'This line gets 100% Training accuracy, yet it scrapes dangerously close to both classes! One tiny drop of sensor noise on a brand-new microchip will cross the line and trigger a wrong prediction.'
      : mode === 'max-margin'
        ? 'SVM picks the single widest possible buffer street ("Maximum Margin") between Pass and Defect chips. Only the 4 ringed points sitting directly on the kerbs hold the highway in place: those are the Support Vectors!'
        : mode === 'nudge-interior'
          ? 'Look closely at the top-right interior dot we just moved: the highway did NOT budge by a single pixel! Far-away interior points have zero weight in an SVM.'
          : 'Now look what happened when we nudged just ONE ringed Support Vector toward the middle: the entire decision boundary immediately shifted and narrowed to stay centered between the kerbs!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Maximum-Margin Street &amp; Why Only Support Vectors Matter
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Street Width: <strong className="text-[var(--color-accent-text)]">{geom.marginWidth}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="SVM maximum margin highway separating two microchip classes">
          <defs>
            <clipPath id="svm-road-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
            </g>
          ))}

          <g clipPath="url(#svm-road-clip)">
            {/* Margin street band */}
            <polygon points={polyPts} fill="var(--color-accent)" fillOpacity={0.14} />
            {/* Gutter kerbs */}
            <line x1={sx(geom.upX1)} y1={sy(geom.upY1)} x2={sx(geom.upX2)} y2={sy(geom.upY2)} stroke="var(--color-accent)" strokeWidth="1.6" strokeDasharray="5 4" />
            <line x1={sx(geom.dnX1)} y1={sy(geom.dnY1)} x2={sx(geom.dnX2)} y2={sy(geom.dnY2)} stroke="var(--color-accent)" strokeWidth="1.6" strokeDasharray="5 4" />
            {/* Centre hyperplane */}
            <line x1={sx(geom.x1)} y1={sy(geom.y1)} x2={sx(geom.x2)} y2={sy(geom.y2)} stroke="var(--color-accent)" strokeWidth="2.8" />
          </g>

          {points.map((p) => {
            const col = p.label === 1 ? '#4aaa80' : '#c45c5c';
            const movedHighlight =
              (mode === 'nudge-interior' && p.id === 'p1') ||
              (mode === 'nudge-sv' && p.id === 'p6');
            return (
              <g key={p.id}>
                {p.isSV && mode !== 'skinny' && (
                  <circle cx={sx(p.x)} cy={sy(p.y)} r={10} fill="none" stroke="var(--color-accent)" strokeWidth="2" />
                )}
                {movedHighlight && (
                  <circle cx={sx(p.x)} cy={sy(p.y)} r={14} fill="none" stroke="#d4904a" strokeWidth="2" strokeDasharray="3 2" />
                )}
                <circle cx={sx(p.x)} cy={sy(p.y)} r={5.5} fill={col} stroke="var(--color-bg)" strokeWidth="1.8" />
              </g>
            );
          })}

          <text x={PAD.left + 8} y={PAD.top + 16} fontSize="10.5" fontWeight="700" fill="#c45c5c">● Defect Chip</text>
          <text x={PAD.left + PW - 8} y={PAD.top + 16} textAnchor="end" fontSize="10.5" fontWeight="700" fill="#4aaa80">● Pass Chip</text>
          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Ringed dots = Support Vectors holding up the two margin kerbs
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Choose SVM margin view">
          {([
            { id: 'skinny' as const, label: '1. Risky Thin Line' },
            { id: 'max-margin' as const, label: '2. Max-Margin SVM' },
            { id: 'nudge-interior' as const, label: '3. Nudge Far Dot' },
            { id: 'nudge-sv' as const, label: '4. Nudge Support Vector' },
          ]).map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={mode === opt.id}
              onClick={() => setMode(opt.id)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                mode === opt.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {message}
        </p>
      </div>
    </div>
  );
}
