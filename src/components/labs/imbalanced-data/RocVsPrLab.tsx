import { useMemo, useState } from 'react';
import { buildRocAndPr, evaluateImbalanced } from '@lib/utils/imbalancedData';

const W = 330;
const H = 248;
const PAD = { top: 22, right: 18, bottom: 44, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;
const DIAG_ANGLE = (Math.atan2(-PH, PW) * 180) / Math.PI;

export function RocVsPrLab() {
  const [rarityPct, setRarityPct] = useState<50 | 10 | 2 | 1>(50);

  const { points, rocAuc, prAuc, baselinePr } = useMemo(
    () => buildRocAndPr(rarityPct),
    [rarityPct],
  );

  // Sample operating point at 50% alarm cutoff on 1,000 patients
  const op = useMemo(() => evaluateImbalanced(rarityPct, 0.5, 1000, false), [rarityPct]);

  const sx = (v: number) => PAD.left + v * PW;
  const sy = (v: number) => PAD.top + (1 - v) * PH;

  const rocPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.fpr).toFixed(1)},${sy(p.tpr).toFixed(1)}`)
    .join(' ');
  const prPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.tpr).toFixed(1)},${sy(p.precision).toFixed(1)}`)
    .join(' ');

  const rocDotX = sx(op.fpr);
  const rocDotY = sy(op.recall);

  const prDotX = sx(op.recall);
  const prDotY = sy(op.precision);
  const prLabelX = prDotX - 74;
  const prLabelY = op.precision >= 0.35 ? prDotY + 7 : prDotY - 25;

  const diagMidX = sx(0.55);
  const diagMidY = sy(0.55);
  const opPrecPct = Math.round(op.precision * 100);

  const reaction =
    rarityPct === 50
      ? `On a balanced 50/50 clinic, BOTH curves look rosy (ROC-AUC ${rocAuc.toFixed(2)}, PR-AUC ${prAuc.toFixed(2)}). Now click "1% Rare" above to watch what happens to the exact same model when sick patients become rare!`
      : rarityPct <= 2
        ? `Watch closely! The ROC curve stayed frozen at ${rocAuc.toFixed(2)} AUC because False Positive Rate divides by ${op.negatives} healthy people. Meanwhile, the Precision-Recall curve plunged to ${prAuc.toFixed(2)} PR-AUC, honestly revealing that at the 50% cutoff, ${op.fp} false alarms overwhelm ${op.tp} real catches (${opPrecPct}% Precision)!`
        : `When ${rarityPct}% of patients are sick, ROC-AUC stays frozen at ${rocAuc.toFixed(2)}, while PR-AUC drops to ${prAuc.toFixed(2)} to reflect the rising false-alarm load (${op.fp} healthy patients falsely alarmed for ${op.tp} real catches).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why ROC Looks Rosy While PR Tells the Truth
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-[var(--color-text-muted)]">
            How rare sick patients are:
          </span>
          <div
            className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
            role="group"
            aria-label="Choose how rare sick patients are"
          >
            {([50, 10, 2, 1] as const).map((pct) => (
              <button
                key={pct}
                type="button"
                aria-pressed={rarityPct === pct}
                onClick={() => setRarityPct(pct)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  rarityPct === pct
                    ? 'bg-[var(--color-accent)] text-white'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {pct}% {pct === 50 ? 'Balanced' : 'Rare'}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Side-by-side ROC & PR SVGs */}
      <div className="grid grid-cols-1 gap-4 p-4 sm:grid-cols-2">
        {/* ROC Curve */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div className="mb-1 flex items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[var(--color-text)]">ROC Curve (Unchanged!)</span>
            <span className="font-mono font-bold text-[var(--color-accent-text)]">
              ROC-AUC: {rocAuc.toFixed(2)}
            </span>
          </div>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none"
            aria-label="ROC curve showing Sick Caught (Recall) versus False Positive Rate"
          >
            {/* Grid + Axis Ticks */}
            {[0, 0.5, 1].map((v) => (
              <g key={v}>
                <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
                <text
                  x={PAD.left - 8}
                  y={sy(v) + 3.5}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {v.toFixed(1)}
                </text>
                <text
                  x={sx(v)}
                  y={H - 22}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {v.toFixed(1)}
                </text>
              </g>
            ))}

            {/* Axes */}
            <line x1={PAD.left} x2={PAD.left} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border)" />
            <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />

            {/* Y-axis title */}
            <text
              x={14}
              y={PAD.top + PH / 2}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--color-text-muted)"
              transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
            >
              Sick Caught (Recall)
            </text>

            {/* X-axis title */}
            <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
              False Alarms / All Healthy (FPR)
            </text>

            {/* Random chance diagonal + label */}
            <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="var(--color-border)" strokeDasharray="4 4" />
            <g transform={`translate(${diagMidX.toFixed(1)}, ${diagMidY.toFixed(1)}) rotate(${DIAG_ANGLE.toFixed(1)})`}>
              <text x={0} y={13} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-text-subtle)">
                Coin flip = 0.50
              </text>
            </g>

            {/* ROC curve */}
            <path d={rocPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" />

            {/* 50% cutoff operating point + direct label */}
            <circle cx={rocDotX} cy={rocDotY} r={5.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="2" />
            <rect
              x={rocDotX + 9}
              y={rocDotY - 9}
              width={66}
              height={18}
              rx={4}
              fill="var(--color-bg)"
              fillOpacity={0.94}
              stroke="#d4904a"
              strokeWidth="1"
            />
            <text
              x={rocDotX + 42}
              y={rocDotY + 3.5}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="700"
              fill="var(--color-domain-5)"
            >
              50% cutoff
            </text>
          </svg>
        </div>

        {/* Precision-Recall Curve */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div className="mb-1 flex items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[var(--color-text)]">Precision-Recall Curve (Honest)</span>
            <span
              className={`font-mono font-bold ${
                prAuc <= 0.45 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              PR-AUC: {prAuc.toFixed(2)}
            </span>
          </div>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none"
            aria-label="Precision-Recall curve showing Alarm Accuracy (Precision) versus Sick Caught (Recall)"
          >
            {/* Grid + Axis Ticks */}
            {[0, 0.5, 1].map((v) => (
              <g key={v}>
                <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
                <text
                  x={PAD.left - 8}
                  y={sy(v) + 3.5}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {v.toFixed(1)}
                </text>
                <text
                  x={sx(v)}
                  y={H - 22}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {v.toFixed(1)}
                </text>
              </g>
            ))}

            {/* Axes */}
            <line x1={PAD.left} x2={PAD.left} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border)" />
            <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />

            {/* Y-axis title */}
            <text
              x={14}
              y={PAD.top + PH / 2}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--color-text-muted)"
              transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
            >
              Alarm Accuracy (Precision)
            </text>

            {/* X-axis title */}
            <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
              Sick Caught (Recall)
            </text>

            {/* Random baseline = how rare sick patients are */}
            <line
              x1={PAD.left}
              x2={PAD.left + PW}
              y1={sy(baselinePr)}
              y2={sy(baselinePr)}
              stroke="var(--color-border)"
              strokeDasharray="4 4"
            />
            <text
              x={PAD.left + 6}
              y={Math.max(PAD.top + 12, sy(baselinePr) - 6)}
              textAnchor="start"
              fontSize="9.5"
              fill="var(--color-text-subtle)"
            >
              No-skill baseline ({rarityPct}%)
            </text>

            {/* PR curve */}
            <path
              d={prPath}
              fill="none"
              stroke={prAuc <= 0.45 ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
              strokeWidth="2.8"
            />

            {/* 50% cutoff operating point + direct label */}
            <line
              x1={prLabelX + 66}
              y1={prLabelY + 9}
              x2={prDotX}
              y2={prDotY}
              stroke="#d4904a"
              strokeWidth="1"
              strokeDasharray="2 2"
            />
            <circle cx={prDotX} cy={prDotY} r={5.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="2" />
            <rect
              x={prLabelX}
              y={prLabelY}
              width={66}
              height={18}
              rx={4}
              fill="var(--color-bg)"
              fillOpacity={0.94}
              stroke="#d4904a"
              strokeWidth="1"
            />
            <text
              x={prLabelX + 33}
              y={prLabelY + 12.5}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="700"
              fill="var(--color-domain-5)"
            >
              50% cutoff
            </text>
          </svg>
        </div>
      </div>

      {/* Concrete-patient counter strip directly beneath the two charts */}
      <div className="px-4 pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/40 bg-[var(--color-domain-5)]/10 px-3.5 py-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5 text-[var(--color-text)]">
            <span className="inline-block h-2.5 w-2.5 shrink-0 rounded-full bg-[#d4904a]" aria-hidden="true" />
            <span className="font-mono font-medium">
              At 50% alarm cutoff: <strong>{op.tp} / {op.positives}</strong> sick caught ·{' '}
              <strong>{op.fp} / {op.negatives}</strong> healthy falsely alarmed
            </span>
          </div>
          <span className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
            Alarm Accuracy (Precision):{' '}
            <strong className={opPrecPct <= 25 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
              {opPrecPct}%
            </strong>
          </span>
        </div>
      </div>

      {/* Live reaction */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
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
