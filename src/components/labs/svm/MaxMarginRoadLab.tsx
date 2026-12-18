import { useState } from 'react';
import { SVM_SEPARABLE } from '@lib/utils/svm';

const W = 680;
const H = 292;
const PAD = { top: 20, right: 24, bottom: 44, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

type Mode = 'skinny' | 'max-margin' | 'nudge-interior' | 'nudge-sv';

export function MaxMarginRoadLab() {
  const [mode, setMode] = useState<Mode>('skinny');

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  // Points with optional perturbation on Steps 3 & 4
  const points = SVM_SEPARABLE.map((p) => {
    if (mode === 'nudge-interior' && p.id === 'p1') {
      return { ...p, x: 93, y: 88 };
    }
    if (mode === 'nudge-sv' && p.id === 'p6') {
      return { ...p, x: 40, y: 60 }; // x+y drops from 116 to 100
    }
    return p;
  });

  // Ghost marker + arrow coordinates when a dot moves
  const movedTrace = (() => {
    if (mode === 'nudge-interior') {
      const x1 = sx(84);
      const y1 = sy(78);
      const x2 = sx(93);
      const y2 = sy(88);
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      return {
        fromX: x1,
        fromY: y1,
        arrowX1: Number((x1 + (dx / len) * 7.5).toFixed(1)),
        arrowY1: Number((y1 + (dy / len) * 7.5).toFixed(1)),
        arrowX2: Number((x2 - (dx / len) * 12).toFixed(1)),
        arrowY2: Number((y2 - (dy / len) * 12).toFixed(1)),
        labelX: x1,
        labelY: y1 + 17,
        labelAnchor: 'middle' as const,
      };
    }
    if (mode === 'nudge-sv') {
      const x1 = sx(46);
      const y1 = sy(70);
      const x2 = sx(40);
      const y2 = sy(60);
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      return {
        fromX: x1,
        fromY: y1,
        arrowX1: Number((x1 + (dx / len) * 7.5).toFixed(1)),
        arrowY1: Number((y1 + (dy / len) * 7.5).toFixed(1)),
        arrowX2: Number((x2 - (dx / len) * 12).toFixed(1)),
        arrowY2: Number((y2 - (dy / len) * 12).toFixed(1)),
        labelX: x1 + 10,
        labelY: y1 - 8,
        labelAnchor: 'start' as const,
      };
    }
    return null;
  })();

  // For x + a*y = b, perpendicular distance is |x + a*y - b| / hypot(1, a).
  // Keep the demo's chosen lines and centre the band on each one.
  const isRisky = mode === 'skinny';
  const a = isRisky ? 0.52 : 1;
  const b = isRisky ? 74 : mode === 'nudge-sv' ? 92 : 100;
  const offset = Math.min(...points.map((p) => Math.abs(p.x + a * p.y - b)));
  const width = (2 * offset / Math.hypot(1, a)).toFixed(1);
  const roadColor = isRisky ? 'var(--color-domain-6)' : 'var(--color-accent)';
  // Extend across the full height. The plot clip trims off-chart endpoints.
  const topX = (intercept: number) => sx(intercept - 100 * a);
  const upper = b + offset;
  const lower = b - offset;
  const polyPts = `${topX(upper)},${sy(100)} ${sx(upper)},${sy(0)} ${sx(lower)},${sy(0)} ${topX(lower)},${sy(100)}`;

  const message =
    mode === 'skinny'
      ? `All 14 chips are on the correct side. The nearest chip is only ${(offset / Math.hypot(1, a)).toFixed(1)} units from the line. Can you increase that distance without losing a single correct prediction?`
      : mode === 'max-margin'
        ? 'Four ringed chips touch the dashed edges. These support vectors determine the widest separating band. Its full width is twice the distance from the centre line to the nearest chip.'
        : mode === 'nudge-interior'
          ? 'Follow the arrow in the top right. The chip moved, but the same four points still determine the boundary. The chip stayed outside the margin on the correct side.'
          : 'The moved chip pushes the upper edge inward. The new boundary shifts and the band is half as wide as it was in step 2.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Maximum-Margin Highway
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Highway Width:{' '}
          <strong className={isRisky ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-accent-text)]'}>
            {width} units
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="SVM maximum margin highway separating Pass and Defect microchips by Chip Voltage and Chip Temperature"
        >
          <defs>
            <clipPath id="svm-road-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
            <marker
              id="svm-move-arrow"
              viewBox="0 0 10 10"
              refX="7"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--color-domain-5)" />
            </marker>
          </defs>

          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={sx(v)} y={PAD.top + PH + 14} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
                {v}
              </text>
              <text x={PAD.left - 8} y={sy(v) + 3.5} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="var(--color-border)" strokeWidth="1" />

          <g clipPath="url(#svm-road-clip)">
            <polygon points={polyPts} fill={roadColor} fillOpacity={0.14} />
            <line
              x1={topX(upper)}
              y1={sy(100)}
              x2={sx(upper)}
              y2={sy(0)}
              stroke={roadColor}
              strokeWidth="1.6"
              strokeDasharray="5 4"
            />
            <line
              x1={topX(lower)}
              y1={sy(100)}
              x2={sx(lower)}
              y2={sy(0)}
              stroke={roadColor}
              strokeWidth="1.6"
              strokeDasharray="5 4"
            />
            <line
              x1={topX(b)}
              y1={sy(100)}
              x2={sx(b)}
              y2={sy(0)}
              stroke={roadColor}
              strokeWidth="2.8"
            />
          </g>

          {movedTrace && (
            <g>
              <circle
                cx={movedTrace.fromX}
                cy={movedTrace.fromY}
                r={5.5}
                fill="var(--color-domain-4)"
                fillOpacity={0.28}
                stroke="var(--color-domain-5)"
                strokeWidth="1.5"
                strokeDasharray="2.5 2"
              />
              <line
                x1={movedTrace.arrowX1}
                y1={movedTrace.arrowY1}
                x2={movedTrace.arrowX2}
                y2={movedTrace.arrowY2}
                stroke="var(--color-domain-5)"
                strokeWidth="2"
                markerEnd="url(#svm-move-arrow)"
              />
              <text
                x={movedTrace.labelX}
                y={movedTrace.labelY}
                textAnchor={movedTrace.labelAnchor}
                fontSize="9.5"
                fontWeight="600"
                fill="var(--color-domain-5)"
              >
                Old spot
              </text>
            </g>
          )}

          {points.map((p) => {
            const col = p.label === 1 ? 'var(--color-domain-4)' : 'var(--color-domain-6)';
            const isActiveSV =
              mode === 'max-margin' || mode === 'nudge-interior'
                ? Boolean(p.isSV)
                : mode === 'nudge-sv'
                  ? p.id === 'd6' || p.id === 'd7' || p.id === 'p6'
                  : false;
            const movedHighlight =
              (mode === 'nudge-interior' && p.id === 'p1') ||
              (mode === 'nudge-sv' && p.id === 'p6');
            return (
              <g key={p.id}>
                {isActiveSV && (
                  <circle cx={sx(p.x)} cy={sy(p.y)} r={10} fill="none" stroke="var(--color-accent)" strokeWidth="2" />
                )}
                {movedHighlight && (
                  <circle
                    cx={sx(p.x)}
                    cy={sy(p.y)}
                    r={14}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2"
                    strokeDasharray="3 2"
                  />
                )}
                <circle cx={sx(p.x)} cy={sy(p.y)} r={5.5} fill={col} stroke="var(--color-bg)" strokeWidth="1.8" />
              </g>
            );
          })}

          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Chip Voltage
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Chip Temperature
          </text>
        </svg>

        <div className="mt-2.5 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
            Pass Chip
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
            Defect Chip
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-2 border-[var(--color-accent)]" aria-hidden="true" />
            Support Vector (Curb Dot)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-2 border-dashed border-[var(--color-domain-5)]" aria-hidden="true" />
            Moved Dot (Steps 3 to 4)
          </span>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2 text-[11px] font-medium text-[var(--color-text-subtle)]">
          Step through 1 to 4 to discover which dots actually hold up the highway:
        </div>
        <div className="grid grid-cols-1 gap-2 min-[420px]:grid-cols-2 sm:grid-cols-4" role="group" aria-label="Choose SVM margin experiment">
          {([
            { id: 'skinny' as const, label: '1. Risky Thin Line' },
            { id: 'max-margin' as const, label: '2. Max-Margin Highway' },
            { id: 'nudge-interior' as const, label: '3. Nudge Far Dot' },
            { id: 'nudge-sv' as const, label: '4. Nudge Support Vector' },
          ]).map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={mode === opt.id}
              onClick={() => setMode(opt.id)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                mode === opt.id
                  ? opt.id === 'skinny'
                    ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                    : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div
          role="status"
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {message}
        </div>
      </div>
    </div>
  );
}
