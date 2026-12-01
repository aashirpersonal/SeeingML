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
const H = 225;
const PAD = { top: 24, right: 24, bottom: 42, left: 42 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function ConfusionThresholdLab() {
  const [threshold, setThreshold] = useState(0.5);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const threshId = useId();

  // 10% positive rate on 1,000 patients (100 sick, 900 healthy) so every quadrant reads clearly
  const stats = useMemo(() => evaluateImbalanced(10, threshold, 1000, false), [threshold]);

  const sx = (s: number) => PAD.left + s * PW;
  const maxPdf = normalPdf(NEG_MEAN, NEG_MEAN, NEG_SD) * 1.12;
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

  const reaction =
    threshold <= 0.35
      ? `Safety-first cutoff (${Math.round(threshold * 100)}%): catches ${recPct}% of sick patients (Recall), ideal for medical screening, though ${stats.fp} healthy people get asked for a follow-up test (Precision ${precPct}%).`
      : threshold >= 0.7
        ? `Strict cutoff (${Math.round(threshold * 100)}%): almost every flag is genuinely positive (${precPct}% Precision, great for spam filters), but ${stats.fn} real positive cases slip past unflagged (Recall drops to ${recPct}%).`
        : `Balanced cutoff (${Math.round(threshold * 100)}%): Precision is ${precPct}%, Recall is ${recPct}%, and their harmonic balance (F1) reaches ${f1Pct}%. Drag the amber handle left or right to feel the tradeoff.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Drag the Threshold &amp; Watch the Confusion Matrix
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {[
            { t: 0.3, label: 'Clinic Screening (High Recall)' },
            { t: 0.55, label: 'Best F1 Balance' },
            { t: 0.75, label: 'Spam Filter (High Precision)' },
          ].map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => setThreshold(p.t)}
              className="min-h-[28px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {/* Distribution SVG with draggable vertical threshold */}
      <div className="px-4 pb-2 pt-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Overlapping risk-score distributions for healthy and sick patients with draggable decision threshold"
          onPointerMove={(e) => {
            if (dragging) updateFromPointer(e.clientX);
          }}
          onPointerUp={() => setDragging(false)}
          onPointerCancel={() => setDragging(false)}
          onPointerLeave={() => setDragging(false)}
        >
          {/* Left cleared zone / Right flagged zone */}
          <rect x={PAD.left} y={PAD.top} width={Math.max(0, sx(threshold) - PAD.left)} height={PH} fill="#4aaa80" fillOpacity={0.05} />
          <rect x={sx(threshold)} y={PAD.top} width={Math.max(0, PAD.left + PW - sx(threshold))} height={PH} fill="#c45c5c" fillOpacity={0.06} />

          {/* Score axis ticks */}
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={sx(v)} y={H - 20} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {Math.round(v * 100)}%
              </text>
            </g>
          ))}
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Model Predicted Risk Score (100 Positive vs. 900 Healthy Patients)
          </text>

          {/* Overlapping densities */}
          <path d={negArea} fill="#4aaa80" fillOpacity={0.18} />
          <path d={negPath} fill="none" stroke="#4aaa80" strokeWidth="2.4" />
          <path d={posArea} fill="#c45c5c" fillOpacity={0.18} />
          <path d={posPath} fill="none" stroke="#c45c5c" strokeWidth="2.4" />

          {/* Curve labels */}
          <text x={sx(0.22)} y={PAD.top + 16} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#4aaa80">
            Healthy Scores
          </text>
          <text x={sx(0.75)} y={PAD.top + 16} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#c45c5c">
            Positive Scores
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
            <line x1={sx(threshold)} x2={sx(threshold)} y1={PAD.top} y2={PAD.top + PH} stroke="transparent" strokeWidth="26" />
            <line x1={sx(threshold)} x2={sx(threshold)} y1={PAD.top} y2={PAD.top + PH} stroke="#d4904a" strokeWidth="2.5" strokeDasharray="6 4" />
            <rect x={sx(threshold) - 44} y={PAD.top + PH / 2 - 13} width={88} height={26} rx={13} fill="#d4904a" />
            <text x={sx(threshold)} y={PAD.top + PH / 2 + 4} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#1c1714">
              ↔ Cut {Math.round(threshold * 100)}%
            </text>
          </g>
        </svg>
      </div>

      {/* 2x2 Confusion Matrix + Precision/Recall/F1 Meters */}
      <div className="grid grid-cols-1 gap-4 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4 md:grid-cols-12">
        {/* 2x2 Matrix */}
        <div className="grid grid-cols-2 gap-2 md:col-span-6">
          <div className="rounded-[var(--radius-md)] border border-[#4aaa80]/45 bg-[#4aaa80]/10 p-3">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              True Positive (Caught)
            </p>
            <p className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{stats.tp}</p>
            <p className="text-[10.5px] text-[var(--color-text-subtle)]">Sick &amp; flagged</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[#c45c5c]/45 bg-[#c45c5c]/10 p-3">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-6)]">
              False Negative (Missed!)
            </p>
            <p className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{stats.fn}</p>
            <p className="text-[10.5px] text-[var(--color-text-subtle)]">Sick but sent home</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[#d4904a]/45 bg-[#d4904a]/10 p-3">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[#d4904a]">
              False Positive (Alarm)
            </p>
            <p className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{stats.fp}</p>
            <p className="text-[10.5px] text-[var(--color-text-subtle)]">Healthy but flagged</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              True Negative (Cleared)
            </p>
            <p className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{stats.tn}</p>
            <p className="text-[10.5px] text-[var(--color-text-subtle)]">Healthy &amp; cleared</p>
          </div>
        </div>

        {/* Precision / Recall / F1 Bars */}
        <div className="flex flex-col justify-between gap-3 md:col-span-6">
          <div className="space-y-3">
            {[
              { label: 'Precision (Of those flagged, how many were truly sick?)', val: precPct, color: '#d4904a' },
              { label: 'Recall (Of all truly sick patients, how many did we catch?)', val: recPct, color: '#4aaa80' },
              { label: 'F1-Score (Balanced harmonic mean of both)', val: f1Pct, color: 'var(--color-accent)' },
            ].map((m) => (
              <div key={m.label}>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="text-[var(--color-text-muted)]">{m.label}</span>
                  <span className="font-mono font-bold text-[var(--color-text)]">{m.val}%</span>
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
                Decision Threshold
              </label>
              <span className="font-mono text-[#d4904a]">{Math.round(threshold * 100)}%</span>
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
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 pb-4 pt-3">
        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
