import { useId, useMemo, useRef, useState } from 'react';
import {
  NEG_MEAN,
  NEG_SD,
  POS_MEAN,
  POS_SD,
  evaluateImbalanced,
  normalPdf,
} from '@lib/utils/imbalancedData';

const W = 680;
const H = 264;
const PAD = { top: 44, right: 24, bottom: 44, left: 52 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const CLINIC_PRESETS = [
  { t: 0.3, label: 'Early Screening (High Recall)' },
  { t: 0.55, label: 'Balanced Clinic Cutoff (Best F1)' },
  { t: 0.75, label: 'Costly Surgery Check (High Precision)' },
] as const;

export function ConfusionThresholdLab() {
  const [threshold, setThreshold] = useState(0.5);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const threshId = useId();

  // 10% positive rate on 1,000 patients (100 sick, 900 healthy) so every quadrant reads clearly
  const stats = useMemo(() => evaluateImbalanced(10, threshold, 1000, false), [threshold]);

  const sx = (s: number) => PAD.left + s * PW;
  const maxPdf = normalPdf(NEG_MEAN, NEG_MEAN, NEG_SD) * 1.38;
  const sy = (d: number) => PAD.top + (1 - d / maxPdf) * PH;

  const { negPath, posPath, negArea, posArea } = useMemo(() => {
    const negPts: string[] = [];
    const posPts: string[] = [];
    const steps = 80;
    for (let i = 0; i <= steps; i++) {
      const x = i / steps;
      negPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x).toFixed(1)},${sy(normalPdf(x, NEG_MEAN, NEG_SD)).toFixed(1)}`);
      posPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x).toFixed(1)},${sy(normalPdf(x, POS_MEAN, POS_SD)).toFixed(1)}`);
    }
    const baseY = (PAD.top + PH).toFixed(1);
    return {
      negPath: negPts.join(' '),
      posPath: posPts.join(' '),
      negArea: `${negPts.join(' ')} L ${sx(1).toFixed(1)},${baseY} L ${sx(0).toFixed(1)},${baseY} Z`,
      posArea: `${posPts.join(' ')} L ${sx(1).toFixed(1)},${baseY} L ${sx(0).toFixed(1)},${baseY} Z`,
    };
  }, []);

  function updateFromPointer(clientX: number) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    const raw = (px - PAD.left) / PW;
    const clamped = Math.max(0.1, Math.min(0.9, raw));
    setThreshold(Math.round(clamped * 20) / 20);
  }

  const precPct = Math.round(stats.precision * 100);
  const recPct = Math.round(stats.recall * 100);
  const f1Pct = Math.round(stats.f1 * 100);

  const cutX = sx(threshold);
  const leftZoneWidth = Math.max(0, cutX - PAD.left);
  const rightZoneWidth = Math.max(0, PAD.left + PW - cutX);

  const reaction =
    threshold <= 0.35
      ? `Safety-first clinic cutoff (${Math.round(threshold * 100)}%): catches ${recPct}% of sick patients (Recall), ideal for early screening, though ${stats.fp} healthy patients get asked for a follow-up check (Precision ${precPct}%).`
      : threshold >= 0.7
        ? `Strict clinic cutoff (${Math.round(threshold * 100)}%): almost every flag is truly sick (${precPct}% Precision, helpful before a risky or costly surgery), but ${stats.fn} sick patients get sent home unflagged (Recall drops to ${recPct}%).`
        : `Balanced clinic cutoff (${Math.round(threshold * 100)}%): Precision is ${precPct}%, Recall is ${recPct}%, and their strict combined grade (F1 Score) reaches ${f1Pct}%. Drag the amber Cut handle left or right to watch them trade places.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Drag the Cutoff &amp; Watch the Confusion Matrix
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Clinic cutoff presets">
          {CLINIC_PRESETS.map((p) => {
            const active = Math.abs(threshold - p.t) < 0.001;
            return (
              <button
                key={p.label}
                type="button"
                aria-pressed={active}
                onClick={() => setThreshold(p.t)}
                className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Distribution SVG with draggable vertical threshold */}
      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Overlapping risk-score curves for 900 healthy and 100 sick patients with a draggable decision cutoff"
          onPointerMove={(e) => {
            if (dragging) updateFromPointer(e.clientX);
          }}
          onPointerUp={() => setDragging(false)}
          onPointerCancel={() => setDragging(false)}
          onPointerLeave={() => setDragging(false)}
        >
          {/* Prominent 9:1 scale note right on the SVG */}
          <rect
            x={PAD.left}
            y={6}
            width={PW}
            height={24}
            rx={6}
            fill="var(--color-bg-elevated)"
            stroke="var(--color-border-subtle)"
          />
          <text
            x={PAD.left + PW / 2}
            y={21.5}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Curves drawn same height to show overlap · Healthy group is 9× larger (900 vs. 100)
          </text>

          {/* Left cleared zone / Right flagged zone */}
          <rect x={PAD.left} y={PAD.top} width={leftZoneWidth} height={PH} fill="#4aaa80" fillOpacity={0.07} />
          <rect x={cutX} y={PAD.top} width={rightZoneWidth} height={PH} fill="#c45c5c" fillOpacity={0.08} />

          {/* Left / Right Shaded Zone Headers */}
          {leftZoneWidth >= 52 && (
            <text
              x={PAD.left + 8}
              y={PAD.top + 15}
              textAnchor="start"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--color-domain-4)"
            >
              {leftZoneWidth >= 145 ? '← Cleared as Healthy' : 'Cleared'}
            </text>
          )}
          {rightZoneWidth >= 52 && (
            <text
              x={PAD.left + PW - 8}
              y={PAD.top + 15}
              textAnchor="end"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--color-domain-6)"
            >
              {rightZoneWidth >= 140 ? 'Flagged as Sick →' : 'Flagged'}
            </text>
          )}

          {/* Plot Axes */}
          <line x1={PAD.left} x2={PAD.left} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border)" />
          <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />

          {/* Y-axis label */}
          <text
            x={18}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 18 ${PAD.top + PH / 2})`}
          >
            Patients
          </text>

          {/* Score axis ticks */}
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text
                x={sx(v)}
                y={H - 22}
                textAnchor="middle"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {Math.round(v * 100)}%
              </text>
            </g>
          ))}
          <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Model Predicted Risk Score (100 Sick vs. 900 Healthy Patients)
          </text>

          {/* Overlapping score curves */}
          <path d={negArea} fill="#4aaa80" fillOpacity={0.18} />
          <path d={negPath} fill="none" stroke="var(--color-domain-4)" strokeWidth="2.4" />
          <path d={posArea} fill="#c45c5c" fillOpacity={0.18} />
          <path d={posPath} fill="none" stroke="var(--color-domain-6)" strokeWidth="2.4" />

          {/* Curve labels */}
          <text x={sx(0.28)} y={PAD.top + 38} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-4)">
            Healthy Scores (900)
          </text>
          <text x={sx(0.67)} y={PAD.top + 38} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-6)">
            Sick Scores (100)
          </text>

          {/* Draggable vertical cutoff bar */}
          <g
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
            }}
            style={{ touchAction: 'none' }}
            className="cursor-ew-resize"
          >
            <line x1={cutX} x2={cutX} y1={PAD.top} y2={PAD.top + PH} stroke="transparent" strokeWidth="26" />
            <line x1={cutX} x2={cutX} y1={PAD.top} y2={PAD.top + PH} stroke="#d4904a" strokeWidth="2.5" strokeDasharray="6 4" />
            <rect x={cutX - 44} y={PAD.top + PH * 0.62 - 13} width={88} height={26} rx={13} fill="#d4904a" />
            <text x={cutX} y={PAD.top + PH * 0.62 + 4} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#1c1714">
              ↔ Cut {Math.round(threshold * 100)}%
            </text>
          </g>
        </svg>
      </div>

      {/* 2x2 Confusion Matrix + Precision/Recall/F1 Meters */}
      <div className="grid grid-cols-1 gap-4 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5 md:grid-cols-12">
        {/* 2x2 Matrix */}
        <div className="grid grid-cols-2 gap-2 md:col-span-6">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/45 bg-[var(--color-domain-4)]/10 p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              True Positive (Caught)
            </div>
            <div className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{stats.tp}</div>
            <div className="text-[10.5px] text-[var(--color-text-subtle)]">Sick &amp; flagged</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-6)]/45 bg-[var(--color-domain-6)]/10 p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-6)]">
              False Negative (Missed!)
            </div>
            <div className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{stats.fn}</div>
            <div className="text-[10.5px] text-[var(--color-text-subtle)]">Sick but sent home</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/45 bg-[var(--color-domain-5)]/10 p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-5)]">
              False Positive (Alarm)
            </div>
            <div className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{stats.fp}</div>
            <div className="text-[10.5px] text-[var(--color-text-subtle)]">Healthy but flagged</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              True Negative (Cleared)
            </div>
            <div className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{stats.tn}</div>
            <div className="text-[10.5px] text-[var(--color-text-subtle)]">Healthy &amp; cleared</div>
          </div>
        </div>

        {/* Precision / Recall / F1 Bars */}
        <div className="flex flex-col justify-between gap-3 md:col-span-6">
          <div className="space-y-3">
            {[
              { label: 'Precision (Of those flagged, how many were truly sick?)', val: precPct, color: 'var(--color-domain-5)' },
              { label: 'Recall (Of all truly sick patients, how many did we catch?)', val: recPct, color: 'var(--color-domain-4)' },
              { label: 'F1 Score (Strict combined grade of both)', val: f1Pct, color: 'var(--color-accent)' },
            ].map((m) => (
              <div key={m.label}>
                <div className="mb-1 flex items-center justify-between gap-2 text-xs">
                  <span className="text-[var(--color-text-muted)]">{m.label}</span>
                  <span className="shrink-0 font-mono font-bold text-[var(--color-text)]">{m.val}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full transition-all duration-150"
                    style={{ width: `${m.val}%`, backgroundColor: m.color }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={threshId} className="font-medium text-[var(--color-text)]">
                Alarm Cutoff (Decision Threshold)
              </label>
              <span className="font-mono font-bold text-[var(--color-domain-5)]">{Math.round(threshold * 100)}%</span>
            </div>
            <input
              id={threshId}
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full accent-[#d4904a]"
            />
          </div>
        </div>
      </div>

      {/* Live reaction */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 pb-4 pt-3 sm:px-5">
        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
