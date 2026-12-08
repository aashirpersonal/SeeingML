// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import {
  DEFAULT_LABELS_BY_SIZE,
  DEFAULT_MATRICES_BY_SIZE,
  DEFAULT_PLAYGROUND_STATE,
  MATRIX_PRESETS,
  PREDICTION_SAMPLE_DATASETS,
  SCORE_SAMPLE_DATASETS,
  THRESHOLD_SCENARIOS,
  computeBinaryMetrics,
  computeEmpiricalCurves,
  computeMultiClassMetrics,
  computeThresholdScenario,
  formatCI,
  formatPct,
  formatRatio,
  formatScore,
  generateEmpiricalRocSklearnSnippet,
  generateMetricsCsv,
  generateMetricsMarkdownTable,
  generateSklearnSnippet,
  getScenarioPreset,
  normalizeMatrixToActualRows,
  parseMatrixInput,
  parsePlaygroundFromSearch,
  parsePredictionsInput,
  parseScoresInput,
  round2,
  serializePlaygroundToQuery,
  type ActualAxis,
  type BinaryMetricKey,
  type BinaryMetrics,
  type CalculatorInputTab,
  type CutoffMarkerPoint,
  type MatrixSize,
  type MultiClassMetrics,
  type PlaygroundMode,
  type PlaygroundState,
  type PrPoint,
  type RocPoint,
  type ScenarioId,
  type ScoreSample,
  type ThresholdScenarioResult,
} from '@lib/utils/confusionMatrixEngine';
import { EmbedButton } from '@components/ui/EmbedButton';

interface ConfusionMatrixPlaygroundProps {
  embedMode?: boolean;
}

type BinaryCellKey = 'tp' | 'fp' | 'fn' | 'tn';
type CellHighlightRole = 'num' | 'den' | 'dim' | 'normal';

interface MatrixSpotlight {
  readonly id: string;
  readonly label: string;
  readonly plainEnglish: string;
  readonly formulaSummary: string;
  /** Stored in canonical [actualIdx, predIdx] coordinates */
  readonly numeratorCoords: ReadonlySet<string>;
  readonly denominatorCoords: ReadonlySet<string>;
}

interface InfoTipProps {
  readonly title: string;
  readonly body: string;
  readonly example?: string;
  readonly formula?: string;
  readonly label?: string;
}

/**
 * Accessible "i" toggletip using native top-layer [popover="auto"] and
 * progressive CSS Anchor Positioning. Supports desktop hover preview,
 * click/tap pinning, keyboard Enter/Space/Escape, and light-dismiss.
 */
function InfoTip({ title, body, example, formula, label }: InfoTipProps) {
  const rawId = useId();
  const safeId = rawId.replace(/[^a-zA-Z0-9_-]/g, '');
  const popId = `tip-${safeId}`;
  const anchorIdent = `--tip-anchor-${safeId}`;

  const popRef = useRef<HTMLDivElement | null>(null);
  const pinnedRef = useRef(false);
  const closeTimerRef = useRef<number | null>(null);
  const [isOpen, setIsOpen] = useState(false);

  useEffect(() => {
    const el = popRef.current;
    if (!el) return;
    const onToggle = (ev: Event) => {
      const nextOpen = (ev as ToggleEvent).newState === 'open';
      setIsOpen(nextOpen);
      if (!nextOpen) {
        pinnedRef.current = false;
      }
    };
    el.addEventListener('toggle', onToggle);
    return () => {
      el.removeEventListener('toggle', onToggle);
      if (closeTimerRef.current !== null) window.clearTimeout(closeTimerRef.current);
    };
  }, []);

  const showNative = useCallback(() => {
    const el = popRef.current as (HTMLDivElement & { showPopover?: () => void }) | null;
    if (!el) return;
    try {
      if (!el.matches(':popover-open')) {
        el.showPopover?.();
      }
    } catch {
      setIsOpen(true);
    }
  }, []);

  const hideNative = useCallback(() => {
    const el = popRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    if (!el) return;
    try {
      if (el.matches(':popover-open')) {
        el.hidePopover?.();
      }
    } catch {
      setIsOpen(false);
    }
  }, []);

  const handleMouseEnter = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    showNative();
  }, [showNative]);

  const handleMouseLeave = useCallback(() => {
    if (pinnedRef.current) return;
    closeTimerRef.current = window.setTimeout(() => {
      if (!pinnedRef.current) {
        hideNative();
      }
    }, 120);
  }, [hideNative]);

  const handleClick = useCallback(
    (e: React.MouseEvent<HTMLButtonElement>) => {
      e.stopPropagation();
      const el = popRef.current;
      let currentlyOpen = isOpen;
      try {
        if (el) currentlyOpen = el.matches(':popover-open');
      } catch {
        // Fallback to React state
      }
      if (currentlyOpen && pinnedRef.current) {
        pinnedRef.current = false;
        hideNative();
      } else {
        pinnedRef.current = true;
        showNative();
      }
    },
    [hideNative, isOpen, showNative],
  );

  const btnStyle = { anchorName: anchorIdent } as CSSProperties;
  const popStyle = { positionAnchor: anchorIdent } as CSSProperties;

  return (
    <span
      className="relative inline-flex shrink-0 items-center"
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
    >
      <button
        type="button"
        onClick={handleClick}
        aria-label={label ?? `Explain ${title}`}
        aria-expanded={isOpen}
        aria-controls={popId}
        style={btnStyle}
        className="inline-flex h-6 w-6 min-h-[24px] min-w-[24px] cursor-pointer items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-[11px] font-bold text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      >
        <span aria-hidden="true">i</span>
      </button>

      <div
        ref={popRef}
        id={popId}
        role="tooltip"
        {...({ popover: 'auto' } as Record<string, string>)}
        style={popStyle}
        className="info-tip-popover"
      >
        <div className="flex items-start justify-between gap-2">
          <p className="text-xs font-bold leading-snug text-[var(--color-text)]">{title}</p>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              pinnedRef.current = false;
              hideNative();
            }}
            aria-label={`Close ${title} explanation`}
            className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded text-[var(--color-text-subtle)] hover:text-[var(--color-text)]"
          >
            ×
          </button>
        </div>
        <p className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)]">{body}</p>
        {example && (
          <p className="mt-1.5 rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2 py-1.5 text-[11px] leading-snug text-[var(--color-text)]">
            {example}
          </p>
        )}
        {formula && (
          <p className="mt-1.5 font-mono text-[10.5px] text-[var(--color-accent-text)]">
            Formula: {formula}
          </p>
        )}
      </div>
    </span>
  );
}

interface DualRocPrCurvesProps {
  readonly heading: string;
  readonly subtitle: string;
  readonly rocCurve: readonly RocPoint[];
  readonly prCurve: readonly PrPoint[];
  readonly rocAuc: number;
  readonly prAuc: number;
  readonly prevalence: number;
  readonly activeRocPoint: RocPoint;
  readonly activePrPoint: PrPoint;
  readonly bestF1Marker: CutoffMarkerPoint;
  readonly bestYoudenMarker: CutoffMarkerPoint;
  readonly formatThreshold: (t: number) => string;
  readonly onSelectThreshold: (t: number) => void;
  readonly showImbalancedCallout?: boolean;
  readonly actualNegatives?: number;
}

/**
 * Shared declarative SVG dual ROC + Precision-Recall curve widget with:
 * - Active threshold dot matching the exact 2x2 matrix counts
 * - Best F1 (emerald diamond) & Max Youden's J (amber triangle) markers on both curves
 * - Bottom-left PR baseline badge (zero overlap with the PR curve even at 1% prevalence)
 */
function DualRocPrCurves({
  heading,
  subtitle,
  rocCurve,
  prCurve,
  rocAuc,
  prAuc,
  prevalence,
  activeRocPoint,
  activePrPoint,
  bestF1Marker,
  bestYoudenMarker,
  formatThreshold,
  onSelectThreshold,
  showImbalancedCallout = false,
  actualNegatives = 0,
}: DualRocPrCurvesProps) {
  const rocClipId = useId();
  const prClipId = useId();

  const W = 340;
  const H = 236;
  const PAD = { top: 22, right: 20, bottom: 40, left: 46 };
  const PW = W - PAD.left - PAD.right;
  const PH = H - PAD.top - PAD.bottom;

  const cx = (v: number) => round2(PAD.left + Math.max(0, Math.min(1, v)) * PW);
  const cy = (v: number) => round2(PAD.top + (1 - Math.max(0, Math.min(1, v))) * PH);

  const rocStroke = useMemo(
    () =>
      rocCurve
        .map((p, i) => `${i === 0 ? 'M' : 'L'} ${cx(p.fpr)} ${cy(p.tpr)}`)
        .join(' '),
    [rocCurve],
  );
  const rocArea = `${rocStroke} L ${cx(1)} ${cy(0)} L ${cx(0)} ${cy(0)} Z`;

  const prStroke = useMemo(
    () =>
      prCurve
        .map((p, i) => `${i === 0 ? 'M' : 'L'} ${cx(p.recall)} ${cy(p.precision)}`)
        .join(' '),
    [prCurve],
  );
  const prArea = `${prStroke} L ${cx(1)} ${cy(0)} L ${cx(0)} ${cy(0)} Z`;

  const baselineY = cy(prevalence);
  // Place baseline pill at bottom-left where the PR curve (starting top-left) never overlaps
  const baselineLabelY = prevalence > 0.82 ? Math.min(cy(0) - 8, baselineY + 14) : Math.max(PAD.top + 14, baselineY - 7);

  const diamondPath = (x: number, y: number, r = 5.2) =>
    `M ${x} ${round2(y - r)} L ${round2(x + r)} ${y} L ${x} ${round2(y + r)} L ${round2(x - r)} ${y} Z`;
  const trianglePath = (x: number, y: number, r = 5.4) =>
    `M ${x} ${round2(y - r)} L ${round2(x + r)} ${round2(y + r * 0.85)} L ${round2(x - r)} ${round2(y + r * 0.85)} Z`;

  const f1RocX = cx(bestF1Marker.fpr);
  const f1RocY = cy(bestF1Marker.tpr);
  const yjRocX = cx(bestYoudenMarker.fpr);
  const yjRocY = cy(bestYoudenMarker.tpr);

  const f1PrX = cx(bestF1Marker.recall);
  const f1PrY = cy(bestF1Marker.precision);
  const yjPrX = cx(bestYoudenMarker.recall);
  const yjPrY = cy(bestYoudenMarker.precision);

  const activeRocX = cx(activeRocPoint.fpr);
  const activeRocY = cy(activeRocPoint.tpr);
  const activePrX = cx(activePrPoint.recall);
  const activePrY = cy(activePrPoint.precision);

  return (
    <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-bold text-[var(--color-text)]">{heading}</h2>
            <InfoTip
              title="Why inspect ROC & Precision-Recall curves?"
              body="A confusion matrix captures ONE cutoff. These two curves sweep every possible cutoff, showing overall ranking quality plus where Max F1 (emerald diamond) and Max Youden's J (amber triangle) sit."
              example="Click either optimal cutoff chip below to snap the live matrix directly to that threshold."
            />
          </div>
          <p className="mt-0.5 text-xs text-[var(--color-text-subtle)]">{subtitle}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span className="rounded-full border border-[var(--color-accent)]/50 bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-bold text-[var(--color-accent-text)]">
            ROC-AUC {formatScore(rocAuc)}
          </span>
          <span className="rounded-full border border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/15 px-2.5 py-0.5 font-bold text-[var(--color-domain-4)]">
            PR-AUC {formatScore(prAuc)}
          </span>
        </div>
      </div>

      {/* Clickable Optimal Cutoff Chips */}
      <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
        <button
          type="button"
          onClick={() => onSelectThreshold(bestF1Marker.threshold)}
          className="inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 rounded-full border border-[var(--color-domain-4)]/55 bg-[var(--color-domain-4)]/12 px-3 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-domain-4)] transition-colors hover:bg-[var(--color-domain-4)]/22 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
        >
          <span aria-hidden="true">◆</span>
          <span>
            Max F1 ({formatScore(bestF1Marker.scoreValue)}) @ {formatThreshold(bestF1Marker.threshold)}
          </span>
        </button>

        <button
          type="button"
          onClick={() => onSelectThreshold(bestYoudenMarker.threshold)}
          className="inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 rounded-full border border-[var(--color-domain-5)]/55 bg-[var(--color-domain-5)]/12 px-3 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-domain-5)] transition-colors hover:bg-[var(--color-domain-5)]/22 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
        >
          <span aria-hidden="true">▲</span>
          <span>
            Max Youden&apos;s J ({formatScore(bestYoudenMarker.scoreValue)}) @ {formatThreshold(bestYoudenMarker.threshold)}
          </span>
        </button>

        <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-[var(--color-text-muted)]">
          <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          Active cutoff ({formatThreshold(activeRocPoint.threshold)})
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {/* ROC Curve */}
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5 font-bold text-[var(--color-text)]">
              <span>ROC Curve (FPR vs TPR)</span>
              <InfoTip
                title="ROC Curve & ROC-AUC"
                body="Plots Recall (Sensitivity / TPR) vs False Positive Rate (FPR) across every cutoff. Curves hugging the top-left corner are stronger (0.50 = random coin flip, 1.00 = perfect)."
                example={`ROC-AUC = ${formatScore(rocAuc)} means a random positive outranks a random negative ${formatPct(rocAuc)} of the time.`}
              />
            </span>
            <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
              FPR {formatScore(activeRocPoint.fpr, 3)} · TPR {formatScore(activeRocPoint.tpr, 3)}
            </span>
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none"
            role="img"
            aria-label={`ROC curve with area under curve ${formatScore(rocAuc)}. Active cutoff at FPR ${formatScore(activeRocPoint.fpr, 3)} and TPR ${formatScore(activeRocPoint.tpr, 3)}.`}
          >
            <defs>
              <clipPath id={rocClipId}>
                <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
              </clipPath>
            </defs>

            <rect
              x={PAD.left}
              y={PAD.top}
              width={PW}
              height={PH}
              fill="var(--color-bg)"
              stroke="var(--color-border)"
              strokeWidth="1"
            />

            {[0.25, 0.5, 0.75].map((t) => (
              <g key={t}>
                <line
                  x1={cx(t)}
                  y1={PAD.top}
                  x2={cx(t)}
                  y2={PAD.top + PH}
                  stroke="var(--color-border-subtle)"
                  strokeWidth="0.9"
                  strokeDasharray="2 3"
                />
                <line
                  x1={PAD.left}
                  y1={cy(t)}
                  x2={PAD.left + PW}
                  y2={cy(t)}
                  stroke="var(--color-border-subtle)"
                  strokeWidth="0.9"
                  strokeDasharray="2 3"
                />
              </g>
            ))}

            <line
              x1={cx(0)}
              y1={cy(0)}
              x2={cx(1)}
              y2={cy(1)}
              stroke="var(--color-text-subtle)"
              strokeWidth="1.2"
              strokeDasharray="4 4"
              opacity="0.7"
            />
            <text
              x={cx(0.56)}
              y={cy(0.42)}
              fill="var(--color-text-subtle)"
              fontFamily="var(--font-mono)"
              fontSize="9"
            >
              Random (0.50)
            </text>

            <g clipPath={`url(#${rocClipId})`}>
              <path d={rocArea} fill="var(--color-accent)" opacity="0.16" />
              <path
                d={rocStroke}
                fill="none"
                stroke="var(--color-accent)"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </g>

            {/* Optimal cutoff markers directly on ROC curve */}
            <path
              d={trianglePath(yjRocX, yjRocY)}
              fill="var(--color-domain-5)"
              stroke="var(--color-bg)"
              strokeWidth="1.4"
            />
            <path
              d={diamondPath(f1RocX, f1RocY)}
              fill="var(--color-domain-4)"
              stroke="var(--color-bg)"
              strokeWidth="1.4"
            />

            {/* Active cutoff crosshairs + dot */}
            <line
              x1={activeRocX}
              y1={activeRocY}
              x2={activeRocX}
              y2={cy(0)}
              stroke="var(--color-accent)"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity="0.75"
            />
            <line
              x1={PAD.left}
              y1={activeRocY}
              x2={activeRocX}
              y2={activeRocY}
              stroke="var(--color-accent)"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity="0.75"
            />
            <circle cx={activeRocX} cy={activeRocY} r="8.5" fill="var(--color-accent)" opacity="0.25" />
            <circle
              cx={activeRocX}
              cy={activeRocY}
              r="4.5"
              fill="var(--color-accent)"
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />

            {[0, 0.5, 1].map((tick) => (
              <g key={tick} fontFamily="var(--font-mono)" fontSize="9.5" fill="var(--color-text-subtle)">
                <text x={cx(tick)} y={H - 22} textAnchor="middle">
                  {tick.toFixed(1)}
                </text>
                <text x={PAD.left - 8} y={cy(tick) + 3} textAnchor="end">
                  {tick.toFixed(1)}
                </text>
              </g>
            ))}
            <text
              x={PAD.left + PW / 2}
              y={H - 6}
              textAnchor="middle"
              fill="var(--color-text-muted)"
              fontSize="10"
              fontWeight="600"
            >
              False Positive Rate (FPR)
            </text>
            <text
              x={14}
              y={PAD.top + PH / 2}
              textAnchor="middle"
              fill="var(--color-text-muted)"
              fontSize="10"
              fontWeight="600"
              transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
            >
              Recall · Sensitivity (TPR)
            </text>
          </svg>
        </div>

        {/* Precision-Recall Curve */}
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5 font-bold text-[var(--color-text)]">
              <span>Precision-Recall Curve</span>
              <InfoTip
                title="Precision-Recall Curve & PR-AUC"
                body="Plots Precision (PPV) vs Recall (Sensitivity). Curves hugging the top-right corner are stronger. Always inspect this curve when positives are rare."
                example={`Dashed orange line = ${formatPct(prevalence, 1)} prevalence baseline. Current PR-AUC = ${formatScore(prAuc)}.`}
              />
            </span>
            <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
              Rec {formatScore(activePrPoint.recall, 3)} · Prec {formatScore(activePrPoint.precision, 3)}
            </span>
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none"
            role="img"
            aria-label={`Precision-Recall curve with area under curve ${formatScore(prAuc)} against prevalence baseline ${formatPct(prevalence)}.`}
          >
            <defs>
              <clipPath id={prClipId}>
                <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
              </clipPath>
            </defs>

            <rect
              x={PAD.left}
              y={PAD.top}
              width={PW}
              height={PH}
              fill="var(--color-bg)"
              stroke="var(--color-border)"
              strokeWidth="1"
            />

            {[0.25, 0.5, 0.75].map((t) => (
              <g key={t}>
                <line
                  x1={cx(t)}
                  y1={PAD.top}
                  x2={cx(t)}
                  y2={PAD.top + PH}
                  stroke="var(--color-border-subtle)"
                  strokeWidth="0.9"
                  strokeDasharray="2 3"
                />
                <line
                  x1={PAD.left}
                  y1={cy(t)}
                  x2={PAD.left + PW}
                  y2={cy(t)}
                  stroke="var(--color-border-subtle)"
                  strokeWidth="0.9"
                  strokeDasharray="2 3"
                />
              </g>
            ))}

            {/* Prevalence horizontal baseline */}
            <line
              x1={PAD.left}
              y1={baselineY}
              x2={PAD.left + PW}
              y2={baselineY}
              stroke="var(--color-domain-5)"
              strokeWidth="1.3"
              strokeDasharray="4 3"
              opacity="0.9"
            />

            <g clipPath={`url(#${prClipId})`}>
              <path d={prArea} fill="var(--color-domain-4)" opacity="0.16" />
              <path
                d={prStroke}
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </g>

            {/* Bottom-left backed Baseline pill (never overlaps curve tail on right!) */}
            <g pointerEvents="none">
              <rect
                x={PAD.left + 6}
                y={round2(baselineLabelY - 10.5)}
                width="86"
                height="14"
                rx="4"
                fill="var(--color-bg)"
                opacity="0.92"
              />
              <text
                x={PAD.left + 10}
                y={round2(baselineLabelY - 0.5)}
                fill="var(--color-domain-5)"
                fontFamily="var(--font-mono)"
                fontSize="8.8"
                fontWeight="700"
              >
                Baseline ({formatPct(prevalence, 0)})
              </text>
            </g>

            {/* Optimal cutoff markers directly on PR curve */}
            <path
              d={trianglePath(yjPrX, yjPrY)}
              fill="var(--color-domain-5)"
              stroke="var(--color-bg)"
              strokeWidth="1.4"
            />
            <path
              d={diamondPath(f1PrX, f1PrY)}
              fill="var(--color-domain-4)"
              stroke="var(--color-bg)"
              strokeWidth="1.4"
            />

            {/* Active cutoff crosshairs + dot */}
            <line
              x1={activePrX}
              y1={activePrY}
              x2={activePrX}
              y2={cy(0)}
              stroke="var(--color-domain-4)"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity="0.75"
            />
            <line
              x1={PAD.left}
              y1={activePrY}
              x2={activePrX}
              y2={activePrY}
              stroke="var(--color-domain-4)"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity="0.75"
            />
            <circle cx={activePrX} cy={activePrY} r="8.5" fill="var(--color-accent)" opacity="0.25" />
            <circle
              cx={activePrX}
              cy={activePrY}
              r="4.5"
              fill="var(--color-accent)"
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />

            {[0, 0.5, 1].map((tick) => (
              <g key={tick} fontFamily="var(--font-mono)" fontSize="9.5" fill="var(--color-text-subtle)">
                <text x={cx(tick)} y={H - 22} textAnchor="middle">
                  {tick.toFixed(1)}
                </text>
                <text x={PAD.left - 8} y={cy(tick) + 3} textAnchor="end">
                  {tick.toFixed(1)}
                </text>
              </g>
            ))}
            <text
              x={PAD.left + PW / 2}
              y={H - 6}
              textAnchor="middle"
              fill="var(--color-text-muted)"
              fontSize="10"
              fontWeight="600"
            >
              Recall · Sensitivity (TPR)
            </text>
            <text
              x={14}
              y={PAD.top + PH / 2}
              textAnchor="middle"
              fill="var(--color-text-muted)"
              fontSize="10"
              fontWeight="600"
              transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
            >
              Precision (PPV)
            </text>
          </svg>
        </div>
      </div>

      {showImbalancedCallout && prevalence <= 0.1 && (
        <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/40 bg-[var(--color-warning-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-domain-5)]">
            Why ROC-AUC ({formatScore(rocAuc, 2)}) looks high while PR-AUC ({formatScore(prAuc, 2)}) looks strict:
          </strong>{' '}
          With {actualNegatives} negative cases, even dozens of false alarms look tiny as a fraction of {actualNegatives}. The Precision-Recall curve ignores True Negatives completely and exposes true alert quality against the {formatPct(prevalence, 0)} baseline.
        </div>
      )}
    </div>
  );
}

let lastStatusAnnouncement = '';

function announceUnique(msg: string): string {
  const out = msg === lastStatusAnnouncement ? `${msg}\u00A0` : msg;
  lastStatusAnnouncement = out;
  return out;
}

function legacyCopyText(text: string): boolean {
  const prev = document.activeElement as HTMLElement | null;
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.cssText = 'position:fixed;inset-block-start:0;opacity:0;pointer-events:none';
  document.body.append(ta);
  ta.focus({ preventScroll: true });
  ta.select();
  try {
    if (text.length > 0) {
      ta.setSelectionRange(0, text.length);
    }
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    ta.remove();
    prev?.focus?.({ preventScroll: true });
  }
}

async function copyToClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return legacyCopyText(text);
  }
}

function skillQualityLabel(skill: number): string {
  if (skill < 1.0) return 'Weak (Heavy overlap)';
  if (skill < 1.8) return 'Fair';
  if (skill < 2.6) return 'Strong';
  return 'Very Strong';
}

function getBinaryMetricSpotlight(
  metric: BinaryMetricKey,
  metrics: BinaryMetrics,
  posLabel = 'Positive',
  negLabel = 'Negative',
): MatrixSpotlight {
  const posLow = posLabel.toLowerCase();
  const negLow = negLabel.toLowerCase();
  const formula = metrics.formulas[metric];

  // Canonical [actualIdx, predIdx]: (0,0)=TP, (0,1)=FN, (1,0)=FP, (1,1)=TN
  const defs: Record<
    BinaryMetricKey,
    { label: string; plain: string; num: string[]; den: string[] }
  > = {
    precision: {
      label: 'Precision (PPV)',
      plain: `Out of ${metrics.predictedPositives} predicted ${posLow} (${metrics.tp} TP + ${metrics.fp} FP), ${metrics.tp} were really ${posLow} = ${formatPct(metrics.precision)}.`,
      num: ['0,0'],
      den: ['1,0'],
    },
    recall: {
      label: 'Recall · Sensitivity (TPR)',
      plain: `Out of ${metrics.actualPositives} actual ${posLow} (${metrics.tp} TP + ${metrics.fn} FN), ${metrics.tp} were caught = ${formatPct(metrics.recall)}.`,
      num: ['0,0'],
      den: ['0,1'],
    },
    specificity: {
      label: 'Specificity (TNR)',
      plain: `Out of ${metrics.actualNegatives} actual ${negLow} (${metrics.tn} TN + ${metrics.fp} FP), ${metrics.tn} were correctly cleared = ${formatPct(metrics.specificity)}.`,
      num: ['1,1'],
      den: ['1,0'],
    },
    f1: {
      label: 'F1-Score',
      plain: `Harmonic balance of Precision (${formatPct(metrics.precision)}) and Recall (${formatPct(metrics.recall)}), weighing ${metrics.tp} TP against ${metrics.fp} FP and ${metrics.fn} FN = ${formatScore(metrics.f1)}.`,
      num: ['0,0'],
      den: ['1,0', '0,1'],
    },
    accuracy: {
      label: 'Accuracy',
      plain: `Out of all ${metrics.total} samples, ${metrics.tp + metrics.tn} (${metrics.tp} TP + ${metrics.tn} TN) were classified right = ${formatPct(metrics.accuracy)}.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
    fpr: {
      label: 'False Positive Rate (FPR)',
      plain: `Out of ${metrics.actualNegatives} actual ${negLow}, ${metrics.fp} were false alarms = ${formatPct(metrics.fpr)}.`,
      num: ['1,0'],
      den: ['1,1'],
    },
    fnr: {
      label: 'False Negative Rate (FNR)',
      plain: `Out of ${metrics.actualPositives} actual ${posLow}, ${metrics.fn} were missed = ${formatPct(metrics.fnr)}.`,
      num: ['0,1'],
      den: ['0,0'],
    },
    npv: {
      label: 'Negative Predictive Value (NPV)',
      plain: `Out of ${metrics.predictedNegatives} predicted ${negLow} (${metrics.tn} TN + ${metrics.fn} FN), ${metrics.tn} were truly ${negLow} = ${formatPct(metrics.npv)}.`,
      num: ['1,1'],
      den: ['0,1'],
    },
    prevalence: {
      label: 'Prevalence',
      plain: `Out of all ${metrics.total} samples, ${metrics.actualPositives} (${metrics.tp} TP + ${metrics.fn} FN) are actual ${posLow} = ${formatPct(metrics.prevalence)}.`,
      num: ['0,0', '0,1'],
      den: ['1,0', '1,1'],
    },
    lrPlus: {
      label: 'Positive Likelihood Ratio (LR+)',
      plain: `Ratio of Sensitivity (${formatPct(metrics.recall)}) to False Positive Rate (${formatPct(metrics.fpr)}) = ${formatRatio(metrics.lrPlus, metrics.lrPlusInfinite)}. Higher (>10) strongly rules in disease/positive.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
    lrMinus: {
      label: 'Negative Likelihood Ratio (LR-)',
      plain: `Ratio of False Negative Rate (${formatPct(metrics.fnr)}) to Specificity (${formatPct(metrics.specificity)}) = ${formatRatio(metrics.lrMinus, metrics.lrMinusInfinite)}. Lower (<0.1) strongly rules out disease/positive.`,
      num: ['0,1', '1,0'],
      den: ['0,0', '1,1'],
    },
    youdenJ: {
      label: "Youden's J Statistic",
      plain: `Sensitivity (${formatScore(metrics.recall)}) + Specificity (${formatScore(metrics.specificity)}) - 1 = ${formatScore(metrics.youdenJ)}. Measures vertical height above the ROC random diagonal.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
    balancedAccuracy: {
      label: 'Balanced Accuracy',
      plain: `Mean of Sensitivity (${formatPct(metrics.recall)}) and Specificity (${formatPct(metrics.specificity)}) = ${formatPct(metrics.balancedAccuracy)}.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
    f05: {
      label: 'F0.5-Score',
      plain: `Precision-weighted F-score (weights Precision twice as much as Recall) = ${formatScore(metrics.f05)}.`,
      num: ['0,0'],
      den: ['1,0', '0,1'],
    },
    f2: {
      label: 'F2-Score',
      plain: `Recall-weighted F-score (weights Recall twice as much as Precision) = ${formatScore(metrics.f2)}.`,
      num: ['0,0'],
      den: ['1,0', '0,1'],
    },
    mcc: {
      label: 'Matthews Correlation (MCC)',
      plain: `Correlation across all 4 boxes (-1 to +1): TP=${metrics.tp}, TN=${metrics.tn}, FP=${metrics.fp}, FN=${metrics.fn} gives MCC = ${formatScore(metrics.mcc)}.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
    kappa: {
      label: "Cohen's Kappa",
      plain: `Chance-adjusted agreement between predictions and truth = ${formatScore(metrics.kappa)}.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
  };

  const entry = defs[metric];
  return {
    id: `bin:${metric}`,
    label: entry.label,
    plainEnglish: entry.plain,
    formulaSummary: `${formula.symbolic} = ${formula.substituted}`,
    numeratorCoords: new Set(entry.num),
    denominatorCoords: new Set(entry.den),
  };
}

function getMultiClassSpotlight(
  kind: 'precision' | 'recall' | 'f1' | 'accuracy',
  size: MatrixSize,
  classIdx: number,
  multi: MultiClassMetrics,
): MatrixSpotlight {
  if (kind === 'accuracy') {
    const num = new Set<string>();
    const den = new Set<string>();
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        if (r === c) num.add(`${r},${c}`);
        else den.add(`${r},${c}`);
      }
    }
    return {
      id: 'mc:accuracy',
      label: 'Overall Accuracy',
      plainEnglish: `Out of ${multi.total} samples, ${multi.correct} landed on the green diagonal = ${formatPct(multi.accuracy)}.`,
      formulaSummary: `${multi.correct} / ${multi.total}`,
      numeratorCoords: num,
      denominatorCoords: den,
    };
  }

  const cls = multi.perClass[classIdx];
  const num = new Set<string>([`${classIdx},${classIdx}`]);
  const den = new Set<string>();

  if (kind === 'precision') {
    for (let actual = 0; actual < size; actual++) {
      if (actual !== classIdx) den.add(`${actual},${classIdx}`);
    }
    return {
      id: `mc:p:${classIdx}`,
      label: `${cls.label} Precision`,
      plainEnglish: `Out of ${cls.predicted} times the model predicted "${cls.label}", ${cls.tp} were really "${cls.label}" = ${formatPct(cls.precision)}.`,
      formulaSummary: cls.precisionFormula,
      numeratorCoords: num,
      denominatorCoords: den,
    };
  }

  if (kind === 'recall') {
    for (let pred = 0; pred < size; pred++) {
      if (pred !== classIdx) den.add(`${classIdx},${pred}`);
    }
    return {
      id: `mc:r:${classIdx}`,
      label: `${cls.label} Recall`,
      plainEnglish: `Out of ${cls.support} actual "${cls.label}" items, the model caught ${cls.tp} = ${formatPct(cls.recall)}.`,
      formulaSummary: cls.recallFormula,
      numeratorCoords: num,
      denominatorCoords: den,
    };
  }

  for (let i = 0; i < size; i++) {
    if (i !== classIdx) {
      den.add(`${i},${classIdx}`);
      den.add(`${classIdx},${i}`);
    }
  }
  return {
    id: `mc:f1:${classIdx}`,
    label: `${cls.label} F1-Score`,
    plainEnglish: `Harmonic balance for "${cls.label}": ${cls.tp} correct hits vs ${cls.fp} false alarms and ${cls.fn} misses = ${formatScore(cls.f1)}.`,
    formulaSummary: cls.f1Formula,
    numeratorCoords: num,
    denominatorCoords: den,
  };
}

/**
 * Maps display cell (displayRow, displayCol) into canonical [actual, pred]
 * coordinates so Hover-to-Spotlight stays accurate whether Actual is in Rows or Columns.
 */
function getDisplayCellRole(
  spotlight: MatrixSpotlight | null,
  displayRow: number,
  displayCol: number,
  actualAxis: ActualAxis,
): CellHighlightRole {
  if (!spotlight) return 'normal';
  const canonicalKey =
    actualAxis === 'rows' ? `${displayRow},${displayCol}` : `${displayCol},${displayRow}`;
  if (spotlight.numeratorCoords.has(canonicalKey)) return 'num';
  if (spotlight.denominatorCoords.has(canonicalKey)) return 'den';
  return 'dim';
}

function buildMatrixCoachVerdict(
  size: MatrixSize,
  canonicalMatrix: readonly (readonly number[])[],
  labels: readonly string[],
  multi: MultiClassMetrics,
  binary: BinaryMetrics | null,
): { tone: 'warning' | 'good' | 'info'; headline: string; detail: string } {
  if (multi.total === 0) {
    return {
      tone: 'info',
      headline: 'Empty Matrix',
      detail: 'Type counts into any box above or load a preset to compute Precision, Recall, Specificity, F1, MCC, and 95% Wilson CIs.',
    };
  }

  if (size === 2 && binary) {
    if (binary.prevalence <= 0.12 && binary.accuracy >= 0.9 && binary.f1 <= 0.4) {
      return {
        tone: 'warning',
        headline: 'Accuracy Paradox Detected',
        detail: `Overall Accuracy looks high at ${formatPct(binary.accuracy)}, yet the rare ${labels[0]} class reaches only ${formatPct(binary.recall)} Recall/Sensitivity and ${formatScore(binary.f1, 2)} F1 (MCC = ${formatScore(binary.mcc, 2)}).`,
      };
    }
    if (binary.f1 >= 0.85 && binary.mcc >= 0.7) {
      return {
        tone: 'good',
        headline: 'Strong Binary Performance',
        detail: `Precision (${formatPct(binary.precision)}), Sensitivity (${formatPct(binary.recall)}), and Specificity (${formatPct(binary.specificity)}) are all strong (F1 = ${formatScore(binary.f1, 2)}, MCC = ${formatScore(binary.mcc, 2)}).`,
      };
    }
    const bias =
      binary.precision > binary.recall + 0.12
        ? `Cautious predictions: ${formatPct(binary.precision)} Precision and ${formatPct(binary.specificity)} Specificity, but ${binary.fn} missed ${labels[0]} cases (Recall = ${formatPct(binary.recall)}).`
        : binary.recall > binary.precision + 0.12
          ? `High catch rate (${formatPct(binary.recall)} Sensitivity), with ${binary.fp} false alarms pulling Precision to ${formatPct(binary.precision)}.`
          : `Precision (${formatPct(binary.precision)}) and Recall (${formatPct(binary.recall)}) are well balanced (Specificity = ${formatPct(binary.specificity)}, F1 = ${formatScore(binary.f1, 2)}, MCC = ${formatScore(binary.mcc, 2)}).`;
    return {
      tone: 'info',
      headline: 'Diagnostic Summary',
      detail: bias,
    };
  }

  let worstCount = 0;
  let worstActual = 0;
  let worstPred = 1;
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (r !== c && (canonicalMatrix[r]?.[c] ?? 0) > worstCount) {
        worstCount = canonicalMatrix[r][c];
        worstActual = r;
        worstPred = c;
      }
    }
  }

  const weakest = [...multi.perClass].sort((a, b) => a.f1 - b.f1)[0];
  const macroGap = Math.abs(multi.macroF1 - multi.weightedF1);

  if (macroGap >= 0.05) {
    return {
      tone: 'warning',
      headline: 'Class Imbalance Gap (Macro vs Weighted F1)',
      detail: `Weighted F1 (${formatScore(multi.weightedF1)}) is pulled up by larger classes compared to Macro F1 (${formatScore(multi.macroF1)}). Weakest class is "${weakest.label}" (F1 = ${formatScore(weakest.f1, 2)}).`,
    };
  }

  if (worstCount > 0) {
    return {
      tone: multi.macroF1 >= 0.85 ? 'good' : 'info',
      headline: `Biggest Mix-Up: ${labels[worstActual]} predicted as ${labels[worstPred]}`,
      detail: `Accuracy is ${formatPct(multi.accuracy)} (Macro F1 = ${formatScore(multi.macroF1)}, Micro F1 = ${formatScore(multi.microF1)}, MCC = ${formatScore(multi.mcc)}). Top error: ${worstCount} actual "${labels[worstActual]}" items predicted as "${labels[worstPred]}".`,
    };
  }

  return {
    tone: 'good',
    headline: 'Perfect Multi-Class Predictions',
    detail: `All ${multi.correct} of ${multi.total} samples landed on the main diagonal (Accuracy = 100.0%, Macro F1 = 1.000, MCC = 1.000).`,
  };
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function exportConfusionSlidePng(options: {
  title: string;
  badge: string;
  canonicalMatrix: readonly (readonly number[])[];
  labels: readonly string[];
  binary: BinaryMetrics | null;
  multi: MultiClassMetrics;
  rocAuc?: number | null;
  prAuc?: number | null;
  filename: string;
}): boolean {
  if (typeof document === 'undefined') return false;
  const isLight = document.documentElement.classList.contains('light-theme');
  const palette = isLight
    ? {
        bg: '#f7f3ee',
        surface: '#f0ebe4',
        elevated: '#e8e2da',
        border: '#cec5ba',
        text: '#1c1714',
        muted: '#4a3f38',
        subtle: '#6a5d55',
        accent: '#4f43a8',
        teal: '#0e8fa0',
        good: '#1a8a5e',
        amber: '#b86e1a',
        danger: '#a83030',
        goodSoft: 'rgba(26, 138, 94, 0.16)',
        dangerSoft: 'rgba(168, 48, 48, 0.14)',
      }
    : {
        bg: '#1a1614',
        surface: '#211d1a',
        elevated: '#2a2420',
        border: '#3d3530',
        text: '#f5f0e8',
        muted: '#c4b8aa',
        subtle: '#a39688',
        accent: '#7c6fcd',
        teal: '#4aadbd',
        good: '#4aaa80',
        amber: '#d4904a',
        danger: '#c45c5c',
        goodSoft: 'rgba(74, 170, 128, 0.20)',
        dangerSoft: 'rgba(196, 92, 92, 0.18)',
      };

  const width = 1200;
  const height = 630;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return false;

  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, width, height);

  const grad = ctx.createLinearGradient(0, 0, width, 0);
  grad.addColorStop(0, palette.accent);
  grad.addColorStop(0.5, palette.teal);
  grad.addColorStop(1, palette.good);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, 8);

  ctx.font = '300 28px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.text;
  ctx.fillText('Seeing', 56, 68);
  const seeingW = ctx.measureText('Seeing').width;
  ctx.font = '700 28px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.accent;
  ctx.fillText('ML', 56 + seeingW, 68);

  ctx.font = '600 13px "JetBrains Mono", monospace';
  const badgeW = ctx.measureText(options.badge).width + 32;
  drawRoundedRect(ctx, width - 56 - badgeW, 42, badgeW, 34, 17);
  ctx.fillStyle = palette.surface;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = palette.muted;
  ctx.fillText(options.badge, width - 56 - badgeW + 16, 64);

  ctx.font = '700 32px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.text;
  ctx.fillText(options.title.slice(0, 56), 56, 128);

  const dim = options.canonicalMatrix.length;
  const matCardX = 56;
  const matCardY = 160;
  const matCardW = 540;
  const matCardH = 368;
  drawRoundedRect(ctx, matCardX, matCardY, matCardW, matCardH, 16);
  ctx.fillStyle = palette.surface;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.font = '600 12px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.subtle;
  ctx.fillText('ROWS = ACTUAL TRUTH · COLUMNS = PREDICTED', matCardX + 24, matCardY + 32);

  const labelLeftW = 104;
  const headerTopH = 32;
  const gridX = matCardX + 24 + labelLeftW;
  const gridY = matCardY + 46 + headerTopH;
  const gridW = matCardW - 48 - labelLeftW;
  const gridH = matCardH - 70 - headerTopH;
  const cellGap = 8;
  const cellW = (gridW - cellGap * (dim - 1)) / dim;
  const cellH = (gridH - cellGap * (dim - 1)) / dim;

  ctx.font = '600 13px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.muted;
  for (let c = 0; c < dim; c++) {
    const lbl = (options.labels[c] ?? `C${c + 1}`).slice(0, 11);
    const tw = ctx.measureText(lbl).width;
    ctx.fillText(lbl, gridX + c * (cellW + cellGap) + (cellW - tw) / 2, gridY - 10);
  }

  const binCodes = [
    ['TP', 'FN'],
    ['FP', 'TN'],
  ];
  for (let r = 0; r < dim; r++) {
    const rLbl = (options.labels[r] ?? `C${r + 1}`).slice(0, 11);
    ctx.font = '600 13px Inter, system-ui, sans-serif';
    ctx.fillStyle = palette.muted;
    ctx.fillText(rLbl, matCardX + 24, gridY + r * (cellH + cellGap) + cellH / 2 + 5);

    for (let c = 0; c < dim; c++) {
      const val = options.canonicalMatrix[r]?.[c] ?? 0;
      const cx = gridX + c * (cellW + cellGap);
      const cy = gridY + r * (cellH + cellGap);
      const isDiag = r === c;

      drawRoundedRect(ctx, cx, cy, cellW, cellH, 10);
      ctx.fillStyle = isDiag ? palette.goodSoft : val > 0 ? palette.dangerSoft : palette.elevated;
      ctx.fill();
      ctx.strokeStyle = isDiag ? palette.good : palette.border;
      ctx.lineWidth = isDiag ? 1.6 : 1;
      ctx.stroke();

      if (dim === 2) {
        ctx.font = '700 12px "JetBrains Mono", monospace';
        ctx.fillStyle = isDiag ? palette.good : palette.danger;
        ctx.fillText(binCodes[r][c], cx + 12, cy + 24);
      }

      ctx.font =
        dim <= 2
          ? '700 34px "JetBrains Mono", monospace'
          : dim === 3
            ? '700 24px "JetBrains Mono", monospace'
            : '700 19px "JetBrains Mono", monospace';
      ctx.fillStyle = palette.text;
      const vStr = String(val);
      const vw = ctx.measureText(vStr).width;
      ctx.fillText(vStr, cx + (cellW - vw) / 2, cy + cellH / 2 + (dim === 2 ? 12 : 7));
    }
  }

  const kpiStartX = matCardX + matCardW + 28;
  const kpiTotalW = width - 56 - kpiStartX;
  const kpiGap = 16;
  const kpiW = (kpiTotalW - kpiGap) / 2;
  const kpiH = 112;

  const b = options.binary;
  const mc = options.multi;
  const kpis: { label: string; value: string; sub: string; color: string }[] = b
    ? [
        {
          label: 'PRECISION (PPV)',
          value: b.zeroDenominators.precision ? '0.0% (0/0)' : formatPct(b.precision),
          sub: b.formulas.precision.substituted,
          color: palette.teal,
        },
        {
          label: 'RECALL · SENSITIVITY',
          value: formatPct(b.recall),
          sub: b.formulas.recall.substituted,
          color: palette.amber,
        },
        {
          label: 'SPECIFICITY (TNR)',
          value: formatPct(b.specificity),
          sub: b.formulas.specificity.substituted,
          color: palette.teal,
        },
        {
          label: 'F1-SCORE',
          value: formatScore(b.f1),
          sub: `Accuracy ${formatPct(b.accuracy)}`,
          color: palette.good,
        },
        typeof options.rocAuc === 'number'
          ? {
              label: 'ROC-AUC',
              value: formatScore(options.rocAuc),
              sub: `Youden J = ${formatScore(b.youdenJ)}`,
              color: palette.accent,
            }
          : {
              label: 'MCC',
              value: formatScore(b.mcc),
              sub: `Kappa = ${formatScore(b.kappa)}`,
              color: palette.accent,
            },
        typeof options.prAuc === 'number'
          ? {
              label: 'PR-AUC',
              value: formatScore(options.prAuc),
              sub: `Prevalence ${formatPct(b.prevalence)}`,
              color: palette.good,
            }
          : {
              label: 'LR+ / LR-',
              value: `${formatRatio(b.lrPlus, b.lrPlusInfinite)} / ${formatRatio(b.lrMinus, b.lrMinusInfinite)}`,
              sub: `Youden J = ${formatScore(b.youdenJ)}`,
              color: palette.amber,
            },
      ]
    : [
        {
          label: 'ACCURACY',
          value: formatPct(mc.accuracy),
          sub: `${mc.correct} / ${mc.total} correct`,
          color: palette.accent,
        },
        {
          label: 'MACRO F1',
          value: formatScore(mc.macroF1),
          sub: `P ${formatPct(mc.macroPrecision)} · R ${formatPct(mc.macroRecall)}`,
          color: palette.good,
        },
        {
          label: 'WEIGHTED F1',
          value: formatScore(mc.weightedF1),
          sub: 'Weighted by class support',
          color: palette.teal,
        },
        {
          label: 'MICRO F1',
          value: formatScore(mc.microF1),
          sub: 'Global TP / (TP + FP)',
          color: palette.amber,
        },
        {
          label: 'BALANCED ACC',
          value: formatPct(mc.balancedAccuracy),
          sub: 'Mean per-class Recall',
          color: palette.good,
        },
        {
          label: 'MCC',
          value: formatScore(mc.mcc),
          sub: `Kappa = ${formatScore(mc.kappa)}`,
          color: palette.accent,
        },
      ];

  kpis.forEach((kpi, idx) => {
    const col = idx % 2;
    const row = Math.floor(idx / 2);
    const kx = kpiStartX + col * (kpiW + kpiGap);
    const ky = matCardY + row * (kpiH + 16);

    drawRoundedRect(ctx, kx, ky, kpiW, kpiH, 14);
    ctx.fillStyle = palette.surface;
    ctx.fill();
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.fillStyle = kpi.color;
    ctx.beginPath();
    ctx.arc(kx + 20, ky + 24, 4.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.fillStyle = palette.subtle;
    ctx.fillText(kpi.label, kx + 32, ky + 28);

    ctx.font = '700 26px "JetBrains Mono", monospace';
    ctx.fillStyle = palette.text;
    ctx.fillText(kpi.value, kx + 18, ky + 68);

    ctx.font = '500 12px Inter, system-ui, sans-serif';
    ctx.fillStyle = palette.muted;
    ctx.fillText(kpi.sub.slice(0, 32), kx + 18, ky + 94);
  });

  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(56, 558);
  ctx.lineTo(width - 56, 558);
  ctx.stroke();

  ctx.font = '500 15px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.subtle;
  ctx.fillText('Confusion Matrix Calculator: Precision, Recall, F1 & ROC-AUC', 56, 594);

  const urlStr = 'seeingml.com/tools/confusion-matrix-calculator';
  ctx.font = '600 15px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.accent;
  const urlW = ctx.measureText(urlStr).width;
  ctx.fillText(urlStr, width - 56 - urlW, 594);

  const dataUrl = canvas.toDataURL('image/png');
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = options.filename;
  document.body.append(link);
  link.click();
  link.remove();
  return true;
}

export function ConfusionMatrixPlayground({
  embedMode = false,
}: ConfusionMatrixPlaygroundProps) {
  const [state, setState] = useState<PlaygroundState>(DEFAULT_PLAYGROUND_STATE);
  const [hasHydratedParams, setHasHydratedParams] = useState(false);
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false);

  // Progressive disclosure for 12 extra diagnostic & statistical metrics
  const [showAdvancedMetrics, setShowAdvancedMetrics] = useState(false);
  const [showWilsonCI, setShowWilsonCI] = useState(true);

  // Hover-to-Spotlight state
  const [hoveredSpotlight, setHoveredSpotlight] = useState<MatrixSpotlight | null>(null);
  const [pinnedSpotlight, setPinnedSpotlight] = useState<MatrixSpotlight | null>(null);
  const activeSpotlight = hoveredSpotlight ?? pinnedSpotlight;

  // Draggable cutoff gate state (Visual Sandbox)
  const [isDraggingGate, setIsDraggingGate] = useState(false);
  const [isGateFocused, setIsGateFocused] = useState(false);
  const distSvgRef = useRef<SVGSVGElement | null>(null);

  // Paste Python / CSV panel state (Counts tab)
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteRaw, setPasteRaw] = useState('');
  const [pasteError, setPasteError] = useState('');
  const [countsBanner, setCountsBanner] = useState('');

  // y_true + y_pred builder state
  const [predTrueRaw, setPredTrueRaw] = useState<string>(PREDICTION_SAMPLE_DATASETS[0].yTrue);
  const [predPredRaw, setPredPredRaw] = useState<string>(PREDICTION_SAMPLE_DATASETS[0].yPred);
  const [predError, setPredError] = useState('');

  // y_true + y_score real ROC/PR engine state (preloaded with 40-patient clinical sample)
  const [scoreTrueRaw, setScoreTrueRaw] = useState<string>(SCORE_SAMPLE_DATASETS[0].yTrue);
  const [scoreValRaw, setScoreValRaw] = useState<string>(SCORE_SAMPLE_DATASETS[0].yScore);
  const [scoreError, setScoreError] = useState('');
  const [activeScoreDataset, setActiveScoreDataset] = useState<{
    samples: readonly ScoreSample[];
    positiveLabel: string;
    negativeLabel: string;
    minScore: number;
    maxScore: number;
  }>(() => {
    const parsed = parseScoresInput(
      SCORE_SAMPLE_DATASETS[0].yTrue,
      SCORE_SAMPLE_DATASETS[0].yScore,
    );
    return {
      samples: parsed.samples ?? [],
      positiveLabel: parsed.positiveLabel ?? 'Positive',
      negativeLabel: parsed.negativeLabel ?? 'Negative',
      minScore: parsed.minScore ?? 0,
      maxScore: parsed.maxScore ?? 1,
    };
  });
  const [scoreThreshold, setScoreThreshold] = useState<number>(0.5);

  // Toolbar feedback states
  const [pythonStatus, setPythonStatus] = useState('');
  const [pythonState, setPythonState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [tableStatus, setTableStatus] = useState('');
  const [tableState, setTableState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [shareStatus, setShareStatus] = useState('');
  const [shareState, setShareState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [exportStatus, setExportStatus] = useState('');

  const pythonTimerRef = useRef<number | null>(null);
  const tableTimerRef = useRef<number | null>(null);
  const shareTimerRef = useRef<number | null>(null);
  const exportTimerRef = useRef<number | null>(null);

  const thresholdSliderId = useId();
  const skillSliderId = useId();
  const scoreSliderId = useId();
  const distClipId = useId();
  const pasteTextareaId = useId();
  const pasteErrorId = useId();
  const predTrueId = useId();
  const predPredId = useId();
  const predErrorId = useId();
  const scoreTrueId = useId();
  const scoreValId = useId();
  const scoreErrorId = useId();
  const coachRegionId = useId();

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setPrefersReducedMotion(mq.matches);
    const onMotionChange = (e: MediaQueryListEvent) => setPrefersReducedMotion(e.matches);
    mq.addEventListener?.('change', onMotionChange);

    if (window.location.search.length > 1) {
      setState(parsePlaygroundFromSearch(window.location.search));
    }
    setHasHydratedParams(true);

    return () => {
      mq.removeEventListener?.('change', onMotionChange);
      if (pythonTimerRef.current !== null) window.clearTimeout(pythonTimerRef.current);
      if (tableTimerRef.current !== null) window.clearTimeout(tableTimerRef.current);
      if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
      if (exportTimerRef.current !== null) window.clearTimeout(exportTimerRef.current);
    };
  }, []);

  const syncUrl = useCallback(
    (next: PlaygroundState) => {
      if (typeof window !== 'undefined' && !embedMode && hasHydratedParams) {
        const query = serializePlaygroundToQuery(next);
        window.history.replaceState(
          null,
          '',
          `${window.location.pathname}?${query}${window.location.hash}`,
        );
      }
    },
    [embedMode, hasHydratedParams],
  );

  const updateState = useCallback(
    (updater: (prev: PlaygroundState) => PlaygroundState) => {
      setState((prev) => {
        const next = updater(prev);
        syncUrl(next);
        return next;
      });
    },
    [syncUrl],
  );

  // Derived canonical [actual][predicted] matrix for Counts mode
  const canonicalCountsMatrix = useMemo(
    () => normalizeMatrixToActualRows(state.matrix, state.actualAxis),
    [state.matrix, state.actualAxis],
  );

  const thresholdResult = useMemo(
    () => computeThresholdScenario(state.presetId, state.threshold, state.skill),
    [state.presetId, state.threshold, state.skill],
  );

  const multiMetrics = useMemo(
    () => computeMultiClassMetrics(canonicalCountsMatrix, state.labels),
    [canonicalCountsMatrix, state.labels],
  );

  const directBinaryMetrics = useMemo(() => {
    if (state.matrixSize !== 2) return null;
    const tp = canonicalCountsMatrix[0]?.[0] ?? 0;
    const fn = canonicalCountsMatrix[0]?.[1] ?? 0;
    const fp = canonicalCountsMatrix[1]?.[0] ?? 0;
    const tn = canonicalCountsMatrix[1]?.[1] ?? 0;
    return computeBinaryMetrics(tp, fp, fn, tn);
  }, [state.matrixSize, canonicalCountsMatrix]);

  const empiricalResult = useMemo(
    () => computeEmpiricalCurves(activeScoreDataset.samples, scoreThreshold),
    [activeScoreDataset.samples, scoreThreshold],
  );

  const countsCoachVerdict = useMemo(
    () =>
      buildMatrixCoachVerdict(
        state.matrixSize,
        canonicalCountsMatrix,
        state.labels,
        multiMetrics,
        directBinaryMetrics,
      ),
    [state.matrixSize, canonicalCountsMatrix, state.labels, multiMetrics, directBinaryMetrics],
  );

  // Mode & Sub-tab switching
  const handleModeSwitch = useCallback(
    (mode: PlaygroundMode) => {
      setHoveredSpotlight(null);
      setPinnedSpotlight(null);
      updateState((prev) => ({ ...prev, mode }));
    },
    [updateState],
  );

  const handleCalcTabSwitch = useCallback(
    (calcInputTab: CalculatorInputTab) => {
      setHoveredSpotlight(null);
      setPinnedSpotlight(null);
      updateState((prev) => ({ ...prev, mode: 'matrix', calcInputTab }));
    },
    [updateState],
  );

  const handleToggleAxis = useCallback(() => {
    setHoveredSpotlight(null);
    setPinnedSpotlight(null);
    updateState((prev) => {
      const nextAxis: ActualAxis = prev.actualAxis === 'rows' ? 'cols' : 'rows';
      // Transpose displayed numbers so the user's underlying TP/FP/FN/TN stay intact while axes visually flip
      const n = prev.matrixSize;
      const transposed = Array.from({ length: n }, (_, r) =>
        Array.from({ length: n }, (_, c) => prev.matrix[c]?.[r] ?? 0),
      );
      return { ...prev, actualAxis: nextAxis, matrix: transposed };
    });
  }, [updateState]);

  // Sandbox Scenario handlers
  const handleScenarioSelect = useCallback(
    (presetId: ScenarioId) => {
      const preset = getScenarioPreset(presetId);
      setHoveredSpotlight(null);
      updateState((prev) => ({
        ...prev,
        mode: 'threshold',
        presetId,
        threshold: preset.defaultThreshold,
        skill: preset.defaultSkill,
      }));
    },
    [updateState],
  );

  const handleSnapBestF1 = useCallback(() => {
    updateState((prev) => ({
      ...prev,
      threshold: thresholdResult.optimalF1Threshold,
    }));
  }, [thresholdResult.optimalF1Threshold, updateState]);

  const handleExposeAccuracyParadox = useCallback(() => {
    const fraud = getScenarioPreset('bank-fraud');
    setHoveredSpotlight(null);
    updateState((prev) => ({
      ...prev,
      mode: 'threshold',
      presetId: 'bank-fraud',
      threshold: fraud.paradoxThreshold,
      skill: fraud.defaultSkill,
    }));
  }, [updateState]);

  const handleCatchAlmostAll = useCallback(() => {
    updateState((prev) => ({
      ...prev,
      mode: 'threshold',
      threshold: 0.38,
    }));
  }, [updateState]);

  // Distribution SVG geometry
  const DIST_W = 600;
  const DIST_H = 228;
  const DIST_PAD = { top: 48, right: 20, bottom: 40, left: 20 };
  const DIST_PLOT_W = DIST_W - DIST_PAD.left - DIST_PAD.right;
  const DIST_PLOT_H = DIST_H - DIST_PAD.top - DIST_PAD.bottom;
  const DIST_BASE_Y = DIST_PAD.top + DIST_PLOT_H;

  const scoreToX = useCallback(
    (score: number) => round2(DIST_PAD.left + Math.max(0, Math.min(1, score)) * DIST_PLOT_W),
    [DIST_PAD.left, DIST_PLOT_W],
  );

  const densityToY = useCallback(
    (density: number, maxD: number) =>
      round2(DIST_BASE_Y - (density / Math.max(maxD, 0.001)) * (DIST_PLOT_H - 6)),
    [DIST_BASE_Y, DIST_PLOT_H],
  );

  const clientXToThreshold = useCallback(
    (clientX: number): number => {
      const svg = distSvgRef.current;
      if (!svg) return state.threshold;
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return state.threshold;
      const svgX = ((clientX - rect.left) / rect.width) * DIST_W;
      const rawScore = (svgX - DIST_PAD.left) / DIST_PLOT_W;
      return round2(Math.max(0.01, Math.min(0.99, rawScore)));
    },
    [DIST_PAD.left, DIST_PLOT_W, DIST_W, state.threshold],
  );

  const clearSelectionSafely = useCallback(() => {
    try {
      window.getSelection?.()?.removeAllRanges();
    } catch {
      // Ignore selection errors
    }
  }, []);

  const handleGatePointerDown = useCallback(
    (e: ReactPointerEvent<SVGGElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      clearSelectionSafely();
      e.currentTarget.setPointerCapture(e.pointerId);
      setIsDraggingGate(true);
      const nextT = clientXToThreshold(e.clientX);
      updateState((prev) => ({ ...prev, threshold: nextT }));
    },
    [clearSelectionSafely, clientXToThreshold, updateState],
  );

  const handleGatePointerMove = useCallback(
    (e: ReactPointerEvent<SVGGElement>) => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
      e.preventDefault();
      const nextT = clientXToThreshold(e.clientX);
      updateState((prev) => ({ ...prev, threshold: nextT }));
    },
    [clientXToThreshold, updateState],
  );

  const handleGateLostCapture = useCallback(() => {
    setIsDraggingGate(false);
  }, []);

  const handleGateKeyDown = useCallback(
    (e: KeyboardEvent<SVGGElement>) => {
      const step = e.shiftKey ? 0.05 : 0.01;
      let nextT: number | null = null;
      if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
        nextT = round2(Math.max(0.01, state.threshold - step));
      } else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
        nextT = round2(Math.min(0.99, state.threshold + step));
      } else if (e.key === 'Home') {
        nextT = 0.01;
      } else if (e.key === 'End') {
        nextT = 0.99;
      }
      if (nextT !== null) {
        e.preventDefault();
        updateState((prev) => ({ ...prev, threshold: nextT }));
      }
    },
    [state.threshold, updateState],
  );

  const handlePlotClick = useCallback(
    (e: ReactPointerEvent<SVGRectElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      clearSelectionSafely();
      const nextT = clientXToThreshold(e.clientX);
      updateState((prev) => ({ ...prev, threshold: nextT }));
    },
    [clearSelectionSafely, clientXToThreshold, updateState],
  );

  const distPaths = useMemo(() => {
    const pts = thresholdResult.densityCurve;
    const maxD = thresholdResult.maxDensity;
    const t = thresholdResult.threshold;
    const tX = scoreToX(t);

    const idxFloat = t * 100;
    const i0 = Math.max(0, Math.min(99, Math.floor(idxFloat)));
    const frac = idxFloat - i0;
    const negAtT =
      pts[i0].negDensity + (pts[i0 + 1].negDensity - pts[i0].negDensity) * frac;
    const posAtT =
      pts[i0].posDensity + (pts[i0 + 1].posDensity - pts[i0].posDensity) * frac;
    const negYt = densityToY(negAtT, maxD);
    const posYt = densityToY(posAtT, maxD);

    const buildLine = (key: 'negDensity' | 'posDensity') =>
      pts
        .map(
          (p, idx) =>
            `${idx === 0 ? 'M' : 'L'} ${scoreToX(p.score)} ${densityToY(p[key], maxD)}`,
        )
        .join(' ');

    const buildLeftArea = (key: 'negDensity' | 'posDensity', yAtT: number) => {
      const leftPts = pts.filter((p) => p.score < t);
      const segs = leftPts.map(
        (p) => `L ${scoreToX(p.score)} ${densityToY(p[key], maxD)}`,
      );
      return `M ${scoreToX(0)} ${DIST_BASE_Y} ${segs.join(' ')} L ${tX} ${yAtT} L ${tX} ${DIST_BASE_Y} Z`;
    };

    const buildRightArea = (key: 'negDensity' | 'posDensity', yAtT: number) => {
      const rightPts = pts.filter((p) => p.score > t);
      const segs = rightPts.map(
        (p) => `L ${scoreToX(p.score)} ${densityToY(p[key], maxD)}`,
      );
      return `M ${tX} ${DIST_BASE_Y} L ${tX} ${yAtT} ${segs.join(' ')} L ${scoreToX(1)} ${DIST_BASE_Y} Z`;
    };

    return {
      negStroke: buildLine('negDensity'),
      posStroke: buildLine('posDensity'),
      tnArea: buildLeftArea('negDensity', negYt),
      fpArea: buildRightArea('negDensity', negYt),
      fnArea: buildLeftArea('posDensity', posYt),
      tpArea: buildRightArea('posDensity', posYt),
      gateX: tX,
    };
  }, [thresholdResult, scoreToX, densityToY, DIST_BASE_Y]);

  // Matrix Mode handlers
  const handleMatrixSizeChange = useCallback(
    (newSize: MatrixSize) => {
      setHoveredSpotlight(null);
      setPinnedSpotlight(null);
      setPasteError('');
      setCountsBanner('');
      updateState((prev) => ({
        ...prev,
        mode: 'matrix',
        calcInputTab: 'counts',
        matrixSize: newSize,
        matrix: DEFAULT_MATRICES_BY_SIZE[newSize],
        labels: DEFAULT_LABELS_BY_SIZE[newSize],
      }));
    },
    [updateState],
  );

  const handleMatrixPresetLoad = useCallback(
    (presetId: string) => {
      const preset = MATRIX_PRESETS.find((p) => p.id === presetId);
      if (!preset) return;
      setHoveredSpotlight(null);
      setPinnedSpotlight(null);
      setPasteOpen(false);
      setPasteError('');
      setCountsBanner('');
      updateState((prev) => {
        const canonical = preset.matrix.map((row) => [...row]);
        const displayed =
          prev.actualAxis === 'rows'
            ? canonical
            : Array.from({ length: preset.size }, (_, r) =>
                Array.from({ length: preset.size }, (_, c) => canonical[c][r]),
              );
        return {
          ...prev,
          mode: 'matrix',
          calcInputTab: 'counts',
          matrixSize: preset.size,
          matrix: displayed,
          labels: [...preset.labels],
        };
      });
    },
    [updateState],
  );

  const handleClearMatrix = useCallback(() => {
    setHoveredSpotlight(null);
    setPinnedSpotlight(null);
    setCountsBanner('');
    updateState((prev) => ({
      ...prev,
      matrix: Array.from({ length: prev.matrixSize }, () =>
        new Array<number>(prev.matrixSize).fill(0),
      ),
    }));
  }, [updateState]);

  const handleResetMatrix = useCallback(() => {
    setHoveredSpotlight(null);
    setPinnedSpotlight(null);
    setCountsBanner('');
    updateState((prev) => ({
      ...prev,
      actualAxis: 'rows',
      matrix: DEFAULT_MATRICES_BY_SIZE[prev.matrixSize],
      labels: DEFAULT_LABELS_BY_SIZE[prev.matrixSize],
    }));
  }, [updateState]);

  const handleCellChange = useCallback(
    (r: number, c: number, rawVal: string) => {
      const parsed =
        rawVal === '' ? 0 : Math.max(0, Math.min(9999999, Math.round(Number(rawVal) || 0)));
      updateState((prev) => {
        const nextMatrix = prev.matrix.map((row, ri) =>
          ri === r ? row.map((v, ci) => (ci === c ? parsed : v)) : [...row],
        );
        return { ...prev, matrix: nextMatrix };
      });
    },
    [updateState],
  );

  const handleLabelChange = useCallback(
    (index: number, rawVal: string) => {
      const nextText = rawVal.slice(0, 18);
      updateState((prev) => {
        const nextLabels = prev.labels.map((l, i) => (i === index ? nextText : l));
        return { ...prev, labels: nextLabels };
      });
    },
    [updateState],
  );

  const handleApplyPaste = useCallback(() => {
    const res = parseMatrixInput(pasteRaw);
    if (!res.ok || !res.matrix || !res.size) {
      setPasteError(res.error ?? 'Could not parse matrix.');
      return;
    }
    const nextSize = res.size;
    setHoveredSpotlight(null);
    setPinnedSpotlight(null);
    setPasteError('');
    setPasteOpen(false);
    setPasteRaw('');
    setCountsBanner(`Loaded pasted ${nextSize}x${nextSize} matrix.`);
    updateState((prev) => ({
      ...prev,
      mode: 'matrix',
      calcInputTab: 'counts',
      matrixSize: nextSize,
      matrix: res.matrix!,
      labels:
        prev.matrixSize === nextSize ? prev.labels : DEFAULT_LABELS_BY_SIZE[nextSize],
    }));
  }, [pasteRaw, updateState]);

  // Build matrix from y_true + y_pred
  const handleBuildFromPredictions = useCallback(() => {
    const res = parsePredictionsInput(predTrueRaw, predPredRaw);
    if (!res.ok || !res.matrix || !res.size || !res.labels) {
      setPredError(res.error ?? 'Could not parse y_true and y_pred.');
      return;
    }
    setPredError('');
    setHoveredSpotlight(null);
    setPinnedSpotlight(null);
    setCountsBanner(
      `Built ${res.size}x${res.size} confusion matrix from ${res.sampleCount} (y_true, y_pred) samples.`,
    );
    updateState((prev) => {
      const canonical = res.matrix!;
      const displayed =
        prev.actualAxis === 'rows'
          ? canonical
          : Array.from({ length: res.size! }, (_, r) =>
              Array.from({ length: res.size! }, (_, c) => canonical[c][r]),
            );
      return {
        ...prev,
        mode: 'matrix',
        calcInputTab: 'counts',
        matrixSize: res.size!,
        matrix: displayed,
        labels: res.labels!,
      };
    });
  }, [predTrueRaw, predPredRaw, updateState]);

  // Compute real empirical ROC/PR from y_true + y_score
  const handleApplyScores = useCallback(
    (rawT = scoreTrueRaw, rawS = scoreValRaw) => {
      const res = parseScoresInput(rawT, rawS);
      if (!res.ok || !res.samples || res.samples.length === 0) {
        setScoreError(res.error ?? 'Could not parse y_true and y_score.');
        return;
      }
      setScoreError('');
      setHoveredSpotlight(null);
      setPinnedSpotlight(null);
      const minS = res.minScore ?? 0;
      const maxS = res.maxScore ?? 1;
      const mid = minS >= 0 && maxS <= 1 ? 0.5 : (minS + maxS) / 2;
      setActiveScoreDataset({
        samples: res.samples,
        positiveLabel: res.positiveLabel ?? 'Positive',
        negativeLabel: res.negativeLabel ?? 'Negative',
        minScore: minS,
        maxScore: maxS,
      });
      setScoreThreshold(Number(mid.toFixed(4)));
    },
    [scoreTrueRaw, scoreValRaw],
  );

  // Determine current active export context
  const isScoresTabActive = state.mode === 'matrix' && state.calcInputTab === 'scores';

  const getActiveExportContext = useCallback(() => {
    if (state.mode === 'threshold') {
      return {
        title: `${thresholdResult.scenario.name} (Cutoff ${Math.round(state.threshold * 100)}%)`,
        badge: `${thresholdResult.scenario.shortLabel.toUpperCase()} · CUTOFF ${Math.round(state.threshold * 100)}%`,
        canonicalMatrix: [
          [thresholdResult.tp, thresholdResult.fn],
          [thresholdResult.fp, thresholdResult.tn],
        ],
        labels: [thresholdResult.scenario.positiveLabel, thresholdResult.scenario.negativeLabel],
        binary: thresholdResult.metrics,
        multi: computeMultiClassMetrics(
          [
            [thresholdResult.tp, thresholdResult.fn],
            [thresholdResult.fp, thresholdResult.tn],
          ],
          [thresholdResult.scenario.positiveLabel, thresholdResult.scenario.negativeLabel],
        ),
        rocAuc: thresholdResult.rocAuc,
        prAuc: thresholdResult.prAuc,
        filename: `seeingml-confusion-matrix-${thresholdResult.scenario.id}-t${Math.round(state.threshold * 100)}.png`,
      };
    }

    if (isScoresTabActive) {
      const mat = [
        [empiricalResult.tp, empiricalResult.fn],
        [empiricalResult.fp, empiricalResult.tn],
      ];
      const lbls = [activeScoreDataset.positiveLabel, activeScoreDataset.negativeLabel];
      return {
        title: `Empirical ROC & PR Results (N = ${empiricalResult.sampleCount}, Cutoff ${empiricalResult.threshold.toFixed(2)})`,
        badge: `EMPIRICAL ROC/PR · N=${empiricalResult.sampleCount}`,
        canonicalMatrix: mat,
        labels: lbls,
        binary: empiricalResult.metrics,
        multi: computeMultiClassMetrics(mat, lbls),
        rocAuc: empiricalResult.rocAuc,
        prAuc: empiricalResult.prAuc,
        filename: `seeingml-empirical-roc-n${empiricalResult.sampleCount}.png`,
      };
    }

    return {
      title: `${state.matrixSize}x${state.matrixSize} Confusion Matrix Summary`,
      badge: `CONFUSION MATRIX · ${state.matrixSize}x${state.matrixSize}`,
      canonicalMatrix: canonicalCountsMatrix,
      labels: state.labels,
      binary: directBinaryMetrics,
      multi: multiMetrics,
      rocAuc: null,
      prAuc: null,
      filename: `seeingml-confusion-matrix-${state.matrixSize}x${state.matrixSize}.png`,
    };
  }, [
    state.mode,
    state.threshold,
    state.matrixSize,
    state.labels,
    isScoresTabActive,
    thresholdResult,
    empiricalResult,
    activeScoreDataset,
    canonicalCountsMatrix,
    directBinaryMetrics,
    multiMetrics,
  ]);

  // Toolbar Actions
  const handleCopyPython = useCallback(async () => {
    const ctx = getActiveExportContext();
    const snippet = isScoresTabActive
      ? generateEmpiricalRocSklearnSnippet(activeScoreDataset.samples, empiricalResult.threshold)
      : generateSklearnSnippet(ctx.canonicalMatrix, ctx.labels);
    const ok = await copyToClipboard(snippet);

    if (pythonTimerRef.current !== null) window.clearTimeout(pythonTimerRef.current);
    setPythonState(ok ? 'copied' : 'failed');
    setPythonStatus(announceUnique(ok ? 'Copied Python' : 'Copy failed'));
    pythonTimerRef.current = window.setTimeout(() => {
      setPythonState('idle');
      setPythonStatus('');
    }, 2200);
  }, [getActiveExportContext, isScoresTabActive, activeScoreDataset.samples, empiricalResult.threshold]);

  const handleCopyMarkdownTable = useCallback(async () => {
    const ctx = getActiveExportContext();
    const md = generateMetricsMarkdownTable({
      title: ctx.title,
      binary: ctx.binary,
      multi: ctx.multi,
      rocAuc: ctx.rocAuc,
      prAuc: ctx.prAuc,
    });
    const ok = await copyToClipboard(md);

    if (tableTimerRef.current !== null) window.clearTimeout(tableTimerRef.current);
    setTableState(ok ? 'copied' : 'failed');
    setTableStatus(announceUnique(ok ? 'Copied Markdown table' : 'Copy failed'));
    tableTimerRef.current = window.setTimeout(() => {
      setTableState('idle');
      setTableStatus('');
    }, 2200);
  }, [getActiveExportContext]);

  const handleDownloadCsv = useCallback(() => {
    if (typeof document === 'undefined') return;
    const ctx = getActiveExportContext();
    const csv = generateMetricsCsv({
      binary: ctx.binary,
      multi: ctx.multi,
      rocAuc: ctx.rocAuc,
      prAuc: ctx.prAuc,
    });
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = ctx.filename.replace(/\.png$/, '.csv');
    document.body.append(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);

    if (exportTimerRef.current !== null) window.clearTimeout(exportTimerRef.current);
    setExportStatus(announceUnique('Downloaded CSV report'));
    exportTimerRef.current = window.setTimeout(() => setExportStatus(''), 2200);
  }, [getActiveExportContext]);

  const handleCopyShareLink = useCallback(async () => {
    if (typeof window === 'undefined') return;
    const query = serializePlaygroundToQuery(state);
    const url = `${window.location.origin}/tools/confusion-matrix-calculator/?${query}`;
    const ok = await copyToClipboard(url);

    if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
    setShareState(ok ? 'copied' : 'failed');
    setShareStatus(announceUnique(ok ? 'Copied link' : 'Copy failed'));
    shareTimerRef.current = window.setTimeout(() => {
      setShareState('idle');
      setShareStatus('');
    }, 2200);
  }, [state]);

  const handleExportPng = useCallback(() => {
    const ctx = getActiveExportContext();
    const ok = exportConfusionSlidePng(ctx);
    if (exportTimerRef.current !== null) window.clearTimeout(exportTimerRef.current);
    setExportStatus(announceUnique(ok ? 'Saved PNG slide card' : 'Export unavailable'));
    exportTimerRef.current = window.setTimeout(() => {
      setExportStatus('');
    }, 2400);
  }, [getActiveExportContext]);

  const togglePinSpotlight = useCallback((spot: MatrixSpotlight) => {
    setPinnedSpotlight((prev) => (prev?.id === spot.id ? null : spot));
  }, []);

  const getRegionOpacity = useCallback(
    (cell: BinaryCellKey, base: number): number => {
      if (!activeSpotlight || state.mode !== 'threshold') return base;
      const coordMap: Record<BinaryCellKey, string> = {
        tp: '0,0',
        fn: '0,1',
        fp: '1,0',
        tn: '1,1',
      };
      const coord = coordMap[cell];
      if (activeSpotlight.numeratorCoords.has(coord)) return Math.min(0.62, base + 0.22);
      if (activeSpotlight.denominatorCoords.has(coord)) return Math.min(0.52, base + 0.14);
      return 0.08;
    },
    [activeSpotlight, state.mode],
  );

  /**
   * Renders the 5 Essential Binary Score Cards (Precision, Recall/Sensitivity,
   * Specificity, F1-Score, Accuracy) + Collapsible 12 Diagnostic & Statistical
   * Metrics (FNR, FPR, NPV, Prevalence, LR+, LR-, Youden's J, MCC, BalAcc,
   * F0.5, F2, Kappa) with standard terms first, friendly subtitles, 95% Wilson CIs,
   * InfoTips, and Hover-to-Spotlight.
   */
  const renderBinaryMetricSection = (
    metrics: BinaryMetrics,
    posLabel: string,
    negLabel: string,
  ) => {
    const posLow = posLabel.toLowerCase();
    const negLow = negLabel.toLowerCase();

    const coreCards: {
      key: BinaryMetricKey;
      name: string;
      subtitle: string;
      display: string;
      ciText?: string;
      accentClass: string;
      tipTitle: string;
      tipBody: string;
      tipExample: string;
    }[] = [
      {
        key: 'precision',
        name: 'Precision',
        subtitle: 'PPV · When flagged, how often right?',
        display: formatPct(metrics.precision),
        ciText: formatCI(metrics.ci.precision),
        accentClass: 'text-[var(--color-domain-3)]',
        tipTitle: 'Precision (Positive Predictive Value · PPV)',
        tipBody: `When the model predicts ${posLow}, what percentage is truly ${posLow}? High Precision avoids false alarms.`,
        tipExample: `${metrics.tp} TP out of ${metrics.predictedPositives} predicted positive = ${formatPct(metrics.precision)} (95% CI: ${formatCI(metrics.ci.precision)}).`,
      },
      {
        key: 'recall',
        name: 'Recall · Sensitivity',
        subtitle: 'TPR · Of real positives, how many caught?',
        display: formatPct(metrics.recall),
        ciText: formatCI(metrics.ci.recall),
        accentClass: 'text-[var(--color-domain-5)]',
        tipTitle: 'Recall · Sensitivity (True Positive Rate · TPR)',
        tipBody: `Of all genuinely ${posLow} cases, what percentage did the model detect? Critical in medical screening and fraud triage.`,
        tipExample: `${metrics.tp} TP out of ${metrics.actualPositives} actual positive = ${formatPct(metrics.recall)} (95% CI: ${formatCI(metrics.ci.recall)}).`,
      },
      {
        key: 'specificity',
        name: 'Specificity',
        subtitle: 'TNR · Of real negatives, how many cleared?',
        display: formatPct(metrics.specificity),
        ciText: formatCI(metrics.ci.specificity),
        accentClass: 'text-[var(--color-domain-8)]',
        tipTitle: 'Specificity (True Negative Rate · TNR)',
        tipBody: `Of all genuinely ${negLow} cases, what percentage was rightly cleared without a false alarm? Paired with Sensitivity in diagnostic tests.`,
        tipExample: `${metrics.tn} TN out of ${metrics.actualNegatives} actual negative = ${formatPct(metrics.specificity)} (95% CI: ${formatCI(metrics.ci.specificity)}).`,
      },
      {
        key: 'f1',
        name: 'F1-Score',
        subtitle: 'Harmonic mean of Precision & Recall',
        display: formatScore(metrics.f1),
        accentClass: 'text-[var(--color-domain-4)]',
        tipTitle: 'F1-Score (Harmonic Mean)',
        tipBody: `Single score from 0 to 1 balancing Precision and Recall. Unlike an arithmetic average, F1 collapses toward 0 if either Precision or Recall fails.`,
        tipExample: `Precision (${formatPct(metrics.precision)}) and Recall (${formatPct(metrics.recall)}) give F1 = ${formatScore(metrics.f1)}.`,
      },
      {
        key: 'accuracy',
        name: 'Accuracy',
        subtitle: `Overall correct out of ${metrics.total.toLocaleString()}`,
        display: formatPct(metrics.accuracy),
        ciText: formatCI(metrics.ci.accuracy),
        accentClass: 'text-[var(--color-accent-text)]',
        tipTitle: 'Accuracy',
        tipBody: `Overall share of right predictions. Reliable on balanced 50/50 classes, but misleading on rare events (the 99% Accuracy Trap).`,
        tipExample: `${metrics.tp + metrics.tn} right out of ${metrics.total} = ${formatPct(metrics.accuracy)} (95% CI: ${formatCI(metrics.ci.accuracy)}).`,
      },
    ];

    const diagnosticCards: {
      key: BinaryMetricKey;
      name: string;
      friendly: string;
      display: string;
      ciText?: string;
      tipTitle: string;
      tipBody: string;
      tipExample: string;
    }[] = [
      {
        key: 'fnr',
        name: 'FNR',
        friendly: 'False Negative Rate · Miss rate',
        display: formatPct(metrics.fnr),
        ciText: formatCI(metrics.ci.fnr),
        tipTitle: 'False Negative Rate (FNR · Miss Rate)',
        tipBody: `Percentage of real ${posLow} cases that slipped past undetected (1 - Sensitivity).`,
        tipExample: `${metrics.fn} missed out of ${metrics.actualPositives} actual ${posLow} = ${formatPct(metrics.fnr)}.`,
      },
      {
        key: 'fpr',
        name: 'FPR',
        friendly: 'False Positive Rate · False alarm rate',
        display: formatPct(metrics.fpr),
        ciText: formatCI(metrics.ci.fpr),
        tipTitle: 'False Positive Rate (FPR · 1 - Specificity)',
        tipBody: `Percentage of genuinely ${negLow} cases wrongly flagged as positive. Forms the X-axis of the ROC curve.`,
        tipExample: `${metrics.fp} false alarms out of ${metrics.actualNegatives} actual ${negLow} = ${formatPct(metrics.fpr)}.`,
      },
      {
        key: 'npv',
        name: 'NPV',
        friendly: 'Negative Predictive Value · Cleared trust',
        display: formatPct(metrics.npv),
        ciText: formatCI(metrics.ci.npv),
        tipTitle: 'Negative Predictive Value (NPV)',
        tipBody: `When the model predicts ${negLow}, what percentage is truly ${negLow}? Essential to trust a negative medical test result.`,
        tipExample: `${metrics.tn} truly ${negLow} out of ${metrics.predictedNegatives} cleared = ${formatPct(metrics.npv)}.`,
      },
      {
        key: 'prevalence',
        name: 'Prevalence',
        friendly: 'Actual positive base rate',
        display: formatPct(metrics.prevalence),
        ciText: formatCI(metrics.ci.prevalence),
        tipTitle: 'Prevalence (Base Rate)',
        tipBody: `Share of the entire dataset that actually belongs to the ${posLow} class. Strongly affects Precision (PPV) and NPV.`,
        tipExample: `${metrics.actualPositives} actual ${posLow} out of ${metrics.total} total = ${formatPct(metrics.prevalence)}.`,
      },
      {
        key: 'lrPlus',
        name: 'LR+',
        friendly: 'Positive Likelihood Ratio',
        display: formatRatio(metrics.lrPlus, metrics.lrPlusInfinite),
        tipTitle: 'Positive Likelihood Ratio (LR+)',
        tipBody: `How much more likely a positive test result is in a truly ${posLow} case than a ${negLow} case. LR+ > 10 gives strong rule-in evidence.`,
        tipExample: `Sensitivity (${formatPct(metrics.recall)}) / FPR (${formatPct(metrics.fpr)}) = ${formatRatio(metrics.lrPlus, metrics.lrPlusInfinite)}.`,
      },
      {
        key: 'lrMinus',
        name: 'LR-',
        friendly: 'Negative Likelihood Ratio',
        display: formatRatio(metrics.lrMinus, metrics.lrMinusInfinite),
        tipTitle: 'Negative Likelihood Ratio (LR-)',
        tipBody: `How much less likely a negative result is in a truly ${posLow} case than a ${negLow} case. LR- < 0.1 gives strong rule-out evidence.`,
        tipExample: `FNR (${formatPct(metrics.fnr)}) / Specificity (${formatPct(metrics.specificity)}) = ${formatRatio(metrics.lrMinus, metrics.lrMinusInfinite)}.`,
      },
      {
        key: 'youdenJ',
        name: "Youden's J",
        friendly: 'Sensitivity + Specificity - 1',
        display: formatScore(metrics.youdenJ),
        tipTitle: "Youden's J Statistic (Informedness)",
        tipBody: `Ranges from -1 to +1 (0 = useless, 1 = perfect). Maximizing Youden's J chooses the cutoff furthest above the ROC coin-flip diagonal.`,
        tipExample: `${formatScore(metrics.recall)} + ${formatScore(metrics.specificity)} - 1 = ${formatScore(metrics.youdenJ)}.`,
      },
      {
        key: 'mcc',
        name: 'MCC',
        friendly: 'Matthews Correlation Coefficient',
        display: formatScore(metrics.mcc),
        tipTitle: 'Matthews Correlation Coefficient (MCC)',
        tipBody: `Correlation between true and predicted labels from -1 to +1 using all 4 quadrants. Immune to majority-class imbalance tricks.`,
        tipExample: `MCC = ${formatScore(metrics.mcc)}.`,
      },
      {
        key: 'balancedAccuracy',
        name: 'Balanced Accuracy',
        friendly: 'Mean of Sensitivity & Specificity',
        display: formatPct(metrics.balancedAccuracy),
        tipTitle: 'Balanced Accuracy',
        tipBody: `Average of Sensitivity (TPR) and Specificity (TNR), giving both classes equal weight regardless of prevalence.`,
        tipExample: `(${formatPct(metrics.recall)} + ${formatPct(metrics.specificity)}) / 2 = ${formatPct(metrics.balancedAccuracy)}.`,
      },
      {
        key: 'f05',
        name: 'F0.5-Score',
        friendly: 'Precision-weighted F (2x Precision)',
        display: formatScore(metrics.f05),
        tipTitle: 'F0.5-Score',
        tipBody: `Weights Precision twice as heavily as Recall. Useful when false alarms hurt more than misses (e.g. spam filtering).`,
        tipExample: `F0.5 = ${formatScore(metrics.f05)} (vs F1 = ${formatScore(metrics.f1)}).`,
      },
      {
        key: 'f2',
        name: 'F2-Score',
        friendly: 'Recall-weighted F (2x Recall)',
        display: formatScore(metrics.f2),
        tipTitle: 'F2-Score',
        tipBody: `Weights Recall twice as heavily as Precision. Useful when misses are costly (e.g. cancer screening).`,
        tipExample: `F2 = ${formatScore(metrics.f2)} (vs F1 = ${formatScore(metrics.f1)}).`,
      },
      {
        key: 'kappa',
        name: "Cohen's Kappa",
        friendly: 'Chance-adjusted agreement (κ)',
        display: formatScore(metrics.kappa),
        tipTitle: "Cohen's Kappa",
        tipBody: `Agreement beyond what random guessing with the same class proportions would achieve (0 = pure chance, 1 = perfect).`,
        tipExample: `Kappa = ${formatScore(metrics.kappa)}.`,
      },
    ];

    return (
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <h2 className="text-base font-bold text-[var(--color-text)]">
              5 Core Classification Metrics
            </h2>
            <span className="text-xs text-[var(--color-text-subtle)]">
              Hover or click any card to light up its matrix cells
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-pressed={showWilsonCI}
              onClick={() => setShowWilsonCI((v) => !v)}
              className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-0.5 font-mono text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                showWilsonCI
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              95% Wilson CI: {showWilsonCI ? 'On' : 'Off'}
            </button>

            {pinnedSpotlight && (
              <button
                type="button"
                onClick={() => {
                  setPinnedSpotlight(null);
                  setHoveredSpotlight(null);
                }}
                className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
              >
                Clear highlight
              </button>
            )}
          </div>
        </div>

        {/* 5 Core Cards: Precision, Recall/Sensitivity, Specificity, F1, Accuracy */}
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          {coreCards.map((card) => {
            const spot = getBinaryMetricSpotlight(card.key, metrics, posLabel, negLabel);
            const isHighlighted = activeSpotlight?.id === spot.id;
            const isPinned = pinnedSpotlight?.id === spot.id;
            const isZeroDen = metrics.zeroDenominators[card.key];
            const formula = metrics.formulas[card.key];

            return (
              <div
                key={card.key}
                className={`relative flex flex-col rounded-[var(--radius-lg)] border transition-all ${
                  isHighlighted
                    ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)] shadow-sm'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70'
                }`}
              >
                <div className="absolute right-2 top-2 z-10">
                  <InfoTip
                    title={card.tipTitle}
                    body={card.tipBody}
                    example={card.tipExample}
                    formula={`${formula.symbolic} = ${formula.substituted}`}
                  />
                </div>

                <button
                  type="button"
                  aria-pressed={isPinned}
                  onMouseEnter={() => setHoveredSpotlight(spot)}
                  onMouseLeave={() => setHoveredSpotlight(null)}
                  onFocus={() => setHoveredSpotlight(spot)}
                  onBlur={() => setHoveredSpotlight(null)}
                  onClick={() => togglePinSpotlight(spot)}
                  className="flex h-full w-full cursor-pointer flex-col justify-between rounded-[var(--radius-lg)] p-3 pr-9 text-left focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  <div>
                    <span className="text-xs font-bold leading-snug text-[var(--color-text)]">
                      {card.name}
                    </span>
                    <div className="mt-1 flex items-baseline gap-1.5">
                      <span className={`font-mono text-2xl font-bold tabular-nums ${card.accentClass}`}>
                        {card.display}
                      </span>
                      {isZeroDen && (
                        <span className="font-mono text-[10px] font-semibold text-[var(--color-domain-5)]">
                          (0/0)
                        </span>
                      )}
                    </div>
                    {showWilsonCI && card.ciText && card.ciText !== 'n/a' && (
                      <span className="mt-0.5 block font-mono text-[10.5px] text-[var(--color-text-subtle)]">
                        95% CI: {card.ciText}
                      </span>
                    )}
                    <span className="mt-1 block text-[11px] leading-snug text-[var(--color-text-muted)]">
                      {card.subtitle}
                    </span>
                  </div>

                  <div className="mt-2.5 border-t border-[var(--color-border-subtle)] pt-1.5 font-mono text-[11px] text-[var(--color-text-subtle)]">
                    = <span className="font-semibold text-[var(--color-text)]">{formula.substituted}</span>
                  </div>
                </button>
              </div>
            );
          })}
        </div>

        {/* Collapsible Drawer: 12 Diagnostic & Statistical Metrics */}
        <div>
          <button
            type="button"
            aria-expanded={showAdvancedMetrics}
            onClick={() => setShowAdvancedMetrics((v) => !v)}
            className="inline-flex min-h-[34px] cursor-pointer items-center gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-1.5 text-xs font-semibold text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            <span aria-hidden="true" className="font-mono text-[11px]">
              {showAdvancedMetrics ? '▾' : '▸'}
            </span>
            <span>
              {showAdvancedMetrics
                ? 'Hide 12 diagnostic & statistical metrics'
                : 'Show 12 diagnostic & statistical metrics (FNR, FPR, NPV, Prevalence, LR+, LR-, Youden J, MCC, Kappa)'}
            </span>
          </button>

          {showAdvancedMetrics && (
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {diagnosticCards.map((card) => {
                const spot = getBinaryMetricSpotlight(card.key, metrics, posLabel, negLabel);
                const isHighlighted = activeSpotlight?.id === spot.id;
                const isPinned = pinnedSpotlight?.id === spot.id;
                const isZeroDen = metrics.zeroDenominators[card.key];
                const formula = metrics.formulas[card.key];

                return (
                  <div
                    key={card.key}
                    className={`relative flex flex-col rounded-[var(--radius-md)] border transition-colors ${
                      isHighlighted
                        ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70'
                    }`}
                  >
                    <div className="absolute right-2 top-2 z-10">
                      <InfoTip
                        title={card.tipTitle}
                        body={card.tipBody}
                        example={card.tipExample}
                        formula={`${formula.symbolic} = ${formula.substituted}`}
                      />
                    </div>

                    <button
                      type="button"
                      aria-pressed={isPinned}
                      onMouseEnter={() => setHoveredSpotlight(spot)}
                      onMouseLeave={() => setHoveredSpotlight(null)}
                      onFocus={() => setHoveredSpotlight(spot)}
                      onBlur={() => setHoveredSpotlight(null)}
                      onClick={() => togglePinSpotlight(spot)}
                      className="flex min-h-[76px] w-full cursor-pointer flex-col justify-between rounded-[var(--radius-md)] px-3 py-2.5 pr-9 text-left focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      <div>
                        <span className="text-xs font-bold text-[var(--color-text)]">
                          {card.name}
                        </span>
                        <span className="mt-0.5 block text-[11px] leading-snug text-[var(--color-text-muted)]">
                          {card.friendly}
                        </span>
                      </div>
                      <div className="mt-1.5 flex flex-wrap items-baseline justify-between gap-1">
                        <span className="font-mono text-base font-bold tabular-nums text-[var(--color-text)]">
                          {card.display}
                        </span>
                        {showWilsonCI && card.ciText && card.ciText !== 'n/a' && (
                          <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                            CI {card.ciText}
                          </span>
                        )}
                        {isZeroDen && (
                          <span className="font-mono text-[9.5px] text-[var(--color-domain-5)]">
                            0/0
                          </span>
                        )}
                      </div>
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    );
  };

  const spotlightRingClass = (role: CellHighlightRole): string => {
    if (role === 'num') {
      return 'ring-2 ring-[var(--color-domain-4)] border-[var(--color-domain-4)] shadow-[0_0_0_3px_color-mix(in_srgb,var(--color-domain-4)_22%,transparent)] opacity-100';
    }
    if (role === 'den') {
      return 'border-2 border-dashed border-[var(--color-accent)] bg-[var(--color-accent-subtle)]/35 opacity-100';
    }
    if (role === 'dim') {
      return 'opacity-35';
    }
    return 'opacity-100';
  };

  const verdictStyleFor = (tone: 'warning' | 'good' | 'info') =>
    tone === 'warning'
      ? 'border-l-[var(--color-domain-5)] bg-[var(--color-warning-subtle)]'
      : tone === 'good'
        ? 'border-l-[var(--color-domain-4)] bg-[var(--color-tip-subtle)]'
        : 'border-l-[var(--color-accent)] bg-[var(--color-bg-elevated)]';

  const verdictBadgeFor = (tone: 'warning' | 'good' | 'info') =>
    tone === 'warning'
      ? 'text-[var(--color-domain-5)]'
      : tone === 'good'
        ? 'text-[var(--color-domain-4)]'
        : 'text-[var(--color-accent-text)]';

  const transitionMotionClass = prefersReducedMotion ? '' : 'transition-all duration-150';
  const cutoffPct = Math.round(state.threshold * 100);
  const bestF1Pct = Math.round(thresholdResult.optimalF1Threshold * 100);

  // Scale empirical score slider cleanly across 0..1000 integer steps
  const scoreSpan = Math.max(1e-6, activeScoreDataset.maxScore - activeScoreDataset.minScore);
  const scoreSliderInt = Math.max(
    0,
    Math.min(1000, Math.round(((scoreThreshold - activeScoreDataset.minScore) / scoreSpan) * 1000)),
  );

  return (
    <section
      aria-label="Confusion Matrix Calculator and ROC-AUC Playground"
      className="rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-6"
    >
      {/* HERO 2-CARD INTENT SELECTOR: "I have my numbers" vs "Show me how it works" */}
      <div
        className="grid grid-cols-1 gap-3 sm:grid-cols-2"
        role="group"
        aria-label="Choose calculator or interactive sandbox"
      >
        <button
          type="button"
          aria-pressed={state.mode === 'matrix'}
          onClick={() => handleModeSwitch('matrix')}
          className={`flex cursor-pointer flex-col justify-between rounded-[var(--radius-lg)] border-2 p-4 text-left transition-all focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
            state.mode === 'matrix'
              ? 'border-[var(--color-accent)] bg-[var(--color-bg)] shadow-sm'
              : 'border-[var(--color-border)] bg-[var(--color-bg)]/60 hover:border-[var(--color-accent)]/70'
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-bold text-[var(--color-text)]">
              I Have My Numbers (Calculator)
            </span>
            <span
              className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider ${
                state.mode === 'matrix'
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
              }`}
            >
              {state.mode === 'matrix' ? 'Active' : 'Calculator'}
            </span>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
            Enter 2x2, 3x3, or 4x4 counts, paste <code className="text-[var(--color-text)]">y_true + y_pred</code>, or paste <code className="text-[var(--color-text)]">y_true + y_score</code> for real ROC-AUC &amp; PR-AUC curves.
          </p>
        </button>

        <button
          type="button"
          aria-pressed={state.mode === 'threshold'}
          onClick={() => handleModeSwitch('threshold')}
          className={`flex cursor-pointer flex-col justify-between rounded-[var(--radius-lg)] border-2 p-4 text-left transition-all focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
            state.mode === 'threshold'
              ? 'border-[var(--color-accent)] bg-[var(--color-bg)] shadow-sm'
              : 'border-[var(--color-border)] bg-[var(--color-bg)]/60 hover:border-[var(--color-accent)]/70'
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-bold text-[var(--color-text)]">
              Show Me How It Works (Visual Sandbox)
            </span>
            <span
              className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider ${
                state.mode === 'threshold'
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'bg-[var(--color-domain-4)]/18 text-[var(--color-domain-4)]'
              }`}
            >
              {state.mode === 'threshold' ? 'Active' : 'Interactive'}
            </span>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
            Drag a live alarm cutoff across Bank Fraud (1%), Cancer Screening (5%), and Spam stories to feel Precision, Recall, F1, and the 99% Accuracy Trap.
          </p>
        </button>
      </div>

      {/* EXPORT & SHARE UTILITY BAR (Markdown Table, CSV, Python, PNG, Share, Embed) */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] pb-3.5">
        <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
          100% browser-side · Exact scikit-learn math · Wilson 95% CIs
        </span>

        <div className="flex flex-wrap items-center gap-1.5">
          {/* Copy Markdown Table */}
          <span className="copy-control">
            <button
              type="button"
              onClick={handleCopyMarkdownTable}
              data-copied={tableState === 'copied' ? '' : undefined}
              data-failed={tableState === 'failed' ? '' : undefined}
              className="copy-button inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span>{tableState === 'copied' ? 'Copied Table' : 'Copy Table'}</span>
            </button>
            <span className="sr-only" role="status">
              {tableStatus}
            </span>
          </span>

          {/* Export CSV */}
          <button
            type="button"
            onClick={handleDownloadCsv}
            className="inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            <span>CSV</span>
          </button>

          {/* Copy Python */}
          <span className="copy-control">
            <button
              type="button"
              onClick={handleCopyPython}
              data-copied={pythonState === 'copied' ? '' : undefined}
              data-failed={pythonState === 'failed' ? '' : undefined}
              className="copy-button inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span>{pythonState === 'copied' ? 'Copied Python' : 'Copy Python'}</span>
            </button>
            <span className="sr-only" role="status">
              {pythonStatus}
            </span>
          </span>

          {/* Save PNG */}
          <span className="copy-control">
            <button
              type="button"
              onClick={handleExportPng}
              className="inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span>PNG</span>
            </button>
            <span className="sr-only" role="status">
              {exportStatus}
            </span>
          </span>

          {/* Share Link */}
          <span className="copy-control">
            <button
              type="button"
              onClick={handleCopyShareLink}
              data-copied={shareState === 'copied' ? '' : undefined}
              data-failed={shareState === 'failed' ? '' : undefined}
              className="copy-button inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span>{shareState === 'copied' ? 'Copied Link' : 'Share'}</span>
            </button>
            <span className="sr-only" role="status">
              {shareStatus}
            </span>
          </span>

          {!embedMode && (
            <EmbedButton
              embedId="confusion-matrix-calculator"
              title="Confusion Matrix Calculator: Precision, Recall, F1 & ROC-AUC"
              canonicalUrl="https://seeingml.com/tools/confusion-matrix-calculator/"
              compactHeight={760}
              standardHeight={940}
              tallHeight={1120}
            />
          )}
        </div>
      </div>

      {/* ================================================================ */}
      {/* MODE 1: I HAVE MY NUMBERS (CALCULATOR)                           */}
      {/* ================================================================ */}
      {state.mode === 'matrix' && (
        <div className="mt-4 flex flex-col gap-4">
          {/* 3-Way Calculator Input Switcher: Counts | y_true + y_pred | y_true + y_score */}
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div
              className="inline-flex w-full flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-1 sm:w-auto"
              role="group"
              aria-label="Choose input format"
            >
              {(
                [
                  { id: 'counts', label: '1. Matrix Counts (2x2 / 3x3 / 4x4)' },
                  { id: 'preds', label: '2. Paste y_true + y_pred' },
                  { id: 'scores', label: '3. Paste y_true + y_score (Real ROC / PR)' },
                ] as const
              ).map((tab) => {
                const active = state.calcInputTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => handleCalcTabSwitch(tab.id)}
                    className={`min-h-[34px] flex-1 cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] sm:flex-initial ${
                      active
                        ? 'bg-[var(--color-accent)] text-white'
                        : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* ------------------------------------------------------------ */}
          {/* SUB-TAB 1: DIRECT MATRIX COUNTS                              */}
          {/* ------------------------------------------------------------ */}
          {state.calcInputTab === 'counts' && (
            <div className="flex flex-col gap-4">
              {/* Controls: Size + Swap Rows/Cols + Paste + Clear + Reset + Presets */}
              <div className="flex flex-col gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 sm:p-4">
                <div className="flex flex-wrap items-center justify-between gap-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    {/* Matrix Size */}
                    <div
                      className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5"
                      role="group"
                      aria-label="Confusion matrix dimensions"
                    >
                      {(
                        [
                          { size: 2, label: '2x2' },
                          { size: 3, label: '3x3' },
                          { size: 4, label: '4x4' },
                        ] as const
                      ).map((opt) => {
                        const active = state.matrixSize === opt.size;
                        return (
                          <button
                            key={opt.size}
                            type="button"
                            aria-pressed={active}
                            onClick={() => handleMatrixSizeChange(opt.size)}
                            className={`min-h-[34px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                              active
                                ? 'bg-[var(--color-accent)] text-white'
                                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                            }`}
                          >
                            {opt.label}
                          </button>
                        );
                      })}
                    </div>

                    {/* Swap Rows / Columns Orientation Toggle (Homework & Medical Textbooks!) */}
                    <button
                      type="button"
                      aria-pressed={state.actualAxis === 'cols'}
                      onClick={handleToggleAxis}
                      className={`inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                        state.actualAxis === 'cols'
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                          : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      <span aria-hidden="true">⇄</span>
                      <span>
                        Swap Rows/Cols ({state.actualAxis === 'rows' ? 'Actual = Rows' : 'Actual = Cols'})
                      </span>
                    </button>
                    <InfoTip
                      title="Row vs Column Orientation"
                      body="Machine learning libraries like scikit-learn put Actual Truth in Rows and Predictions in Columns. Medical and epidemiology textbooks often put Actual Disease in Columns and Test Results in Rows. Click Swap Rows/Cols to match your textbook or exam!"
                    />
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      aria-expanded={pasteOpen}
                      onClick={() => {
                        setPasteOpen((o) => !o);
                        setPasteError('');
                      }}
                      className="inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      <span>Paste Matrix</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleClearMatrix}
                      className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-domain-6)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Clear (0s)
                    </button>

                    <button
                      type="button"
                      onClick={handleResetMatrix}
                      className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Reset
                    </button>
                  </div>
                </div>

                {/* Sample Presets Strip */}
                <div className="flex flex-wrap items-center gap-1.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                  <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    Samples:
                  </span>
                  {MATRIX_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleMatrixPresetLoad(preset.id)}
                      title={preset.description}
                      className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      {preset.name}
                    </button>
                  ))}
                </div>

                {pasteOpen && (
                  <div className="rounded-[var(--radius-md)] border border-[var(--color-accent)]/60 bg-[var(--color-bg-subtle)] p-3.5">
                    <label htmlFor={pasteTextareaId} className="block text-xs font-bold text-[var(--color-text)]">
                      Paste Python / NumPy 2D array, CSV, or space-separated counts (2x2, 3x3, or 4x4)
                    </label>
                    <p className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
                      Examples: <code className="text-[var(--color-text)]">[[50, 10], [5, 100]]</code> or multiline CSV rows.
                    </p>
                    <textarea
                      id={pasteTextareaId}
                      rows={4}
                      value={pasteRaw}
                      onChange={(e) => {
                        setPasteRaw(e.target.value);
                        if (pasteError) setPasteError('');
                      }}
                      aria-invalid={pasteError ? 'true' : undefined}
                      aria-describedby={pasteError ? pasteErrorId : undefined}
                      placeholder={'[[42, 6, 2],\n [5, 38, 7],\n [3, 9, 38]]'}
                      className="mt-2 w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-2.5 font-mono text-xs text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    />
                    {pasteError && (
                      <p id={pasteErrorId} role="alert" className="mt-1.5 text-xs font-medium text-[var(--color-domain-6)]">
                        {pasteError}
                      </p>
                    )}
                    <div className="mt-2.5 flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={handleApplyPaste}
                        className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:opacity-90 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                      >
                        Apply Matrix
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setPasteOpen(false);
                          setPasteError('');
                        }}
                        className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {countsBanner && (
                <div
                  role="status"
                  className="rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/45 bg-[var(--color-tip-subtle)] px-3.5 py-2 text-xs font-medium text-[var(--color-text)]"
                >
                  {countsBanner}
                </div>
              )}

              {/* Editable Heatmap Matrix (Sticky first column + high-contrast cell badges + no truncated headers!) */}
              <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <h2 className="text-base font-bold text-[var(--color-text)]">
                        {state.matrixSize}x{state.matrixSize} Confusion Matrix
                      </h2>
                      <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 font-mono text-[10.5px] font-semibold text-[var(--color-text-muted)]">
                        {state.actualAxis === 'rows'
                          ? 'Rows = Actual · Cols = Predicted'
                          : 'Rows = Predicted · Cols = Actual'}
                      </span>
                    </div>
                    <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                      Type counts directly into the cells or rename class labels on the left.
                    </p>
                  </div>
                </div>

                {/* Top Axis Super-Header so column headers stay wide and never truncate on mobile */}
                <div className="overflow-x-auto pb-1">
                  <div
                    className="grid gap-2"
                    style={{
                      minWidth:
                        state.matrixSize === 4
                          ? '620px'
                          : state.matrixSize === 3
                            ? '460px'
                            : '330px',
                      gridTemplateColumns: `minmax(100px, 128px) repeat(${state.matrixSize}, minmax(94px, 1fr)) 70px`,
                    }}
                  >
                    {/* Axis legend corner (sticky left) */}
                    <div className="sticky left-0 z-10 flex items-end justify-end bg-[var(--color-bg)] pr-2 text-[11px] font-semibold text-[var(--color-text-muted)]">
                      {state.actualAxis === 'rows' ? 'Actual ↓' : 'Predicted ↓'}
                    </div>
                    <div
                      style={{ gridColumn: `span ${state.matrixSize} / span ${state.matrixSize}` }}
                      className="rounded-[var(--radius-sm)] bg-[var(--color-bg-elevated)] px-2 py-1 text-center font-mono text-[11px] font-bold uppercase tracking-wider text-[var(--color-accent-text)]"
                    >
                      {state.actualAxis === 'rows' ? 'Predicted Class →' : 'Actual Ground Truth →'}
                    </div>
                    <div className="flex items-end justify-center text-[11px] font-semibold text-[var(--color-text-muted)]">
                      Row Sum
                    </div>

                    {/* Column Class Names Row */}
                    <div className="sticky left-0 z-10 bg-[var(--color-bg)]" />
                    {Array.from({ length: state.matrixSize }, (_, c) => (
                      <div
                        key={`col-${c}`}
                        className="rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2 py-1.5 text-center text-xs font-bold text-[var(--color-text)]"
                      >
                        {state.labels[c]?.trim() || `Class ${c + 1}`}
                      </div>
                    ))}
                    <div className="flex items-center justify-center font-mono text-[10.5px] font-semibold text-[var(--color-text-subtle)]">
                      {state.actualAxis === 'rows' ? 'Support' : 'Pred'}
                    </div>

                    {/* Data Rows */}
                    {(() => {
                      let maxCell = 1;
                      for (let r = 0; r < state.matrixSize; r++) {
                        for (let c = 0; c < state.matrixSize; c++) {
                          const v = state.matrix[r]?.[c] ?? 0;
                          if (v > maxCell) maxCell = v;
                        }
                      }

                      // Cell semantic label adapts automatically when Rows & Cols are swapped!
                      const getBinMeta = (r: number, c: number) => {
                        const actualIdx = state.actualAxis === 'rows' ? r : c;
                        const predIdx = state.actualAxis === 'rows' ? c : r;
                        if (actualIdx === 0 && predIdx === 0) {
                          return {
                            code: 'TP',
                            friendly: 'Caught',
                            full: 'True Positive (TP)',
                            desc: `Actually ${state.labels[0] || 'Positive'} and predicted ${state.labels[0] || 'Positive'}.`,
                          };
                        }
                        if (actualIdx === 0 && predIdx === 1) {
                          return {
                            code: 'FN',
                            friendly: 'Missed',
                            full: 'False Negative (FN)',
                            desc: `Actually ${state.labels[0] || 'Positive'}, but missed (predicted ${state.labels[1] || 'Negative'}).`,
                          };
                        }
                        if (actualIdx === 1 && predIdx === 0) {
                          return {
                            code: 'FP',
                            friendly: 'False Alarm',
                            full: 'False Positive (FP)',
                            desc: `Actually ${state.labels[1] || 'Negative'}, but wrongly flagged as ${state.labels[0] || 'Positive'}.`,
                          };
                        }
                        return {
                          code: 'TN',
                          friendly: 'Cleared',
                          full: 'True Negative (TN)',
                          desc: `Actually ${state.labels[1] || 'Negative'} and correctly cleared.`,
                        };
                      };

                      return Array.from({ length: state.matrixSize }, (_, r) => {
                        const rowSum = state.matrix[r]
                          ?.slice(0, state.matrixSize)
                          .reduce((a, b) => a + b, 0) ?? 0;
                        const rowLabel = state.labels[r] ?? `Class ${r + 1}`;
                        return (
                          <div key={`row-${r}`} className="contents">
                            {/* Sticky editable row label */}
                            <div className="sticky left-0 z-10 flex items-center bg-[var(--color-bg)] pr-1">
                              <input
                                type="text"
                                value={rowLabel}
                                onChange={(e) => handleLabelChange(r, e.target.value)}
                                aria-label={`Class ${r + 1} label`}
                                className="min-h-[44px] w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-bold text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)]"
                              />
                            </div>

                            {/* Heatmap Numeric Cells (bigger, higher-contrast labels!) */}
                            {Array.from({ length: state.matrixSize }, (_, c) => {
                              const val = state.matrix[r]?.[c] ?? 0;
                              const isDiag = r === c;
                              const intensity = Math.min(1, val / maxCell);
                              const role = getDisplayCellRole(
                                activeSpotlight,
                                r,
                                c,
                                state.actualAxis,
                              );
                              const binMeta = state.matrixSize === 2 ? getBinMeta(r, c) : null;
                              const baseStyle = isDiag
                                ? {
                                    backgroundColor: `color-mix(in srgb, var(--color-domain-4) ${Math.round(10 + intensity * 20)}%, var(--color-bg-subtle))`,
                                  }
                                : {
                                    backgroundColor:
                                      val > 0
                                        ? `color-mix(in srgb, var(--color-domain-6) ${Math.round(8 + intensity * 18)}%, var(--color-bg-subtle))`
                                        : 'var(--color-bg-subtle)',
                                  };

                              return (
                                <div
                                  key={`cell-${r}-${c}`}
                                  style={baseStyle}
                                  className={`relative flex flex-col items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-border)] p-2 ${spotlightRingClass(role)} ${transitionMotionClass}`}
                                >
                                  <div className="flex w-full items-center justify-between gap-1">
                                    <span className="rounded bg-[var(--color-bg)]/85 px-1.5 py-0.5 font-mono text-[11px] font-bold text-[var(--color-text)]">
                                      {binMeta
                                        ? `${binMeta.code} · ${binMeta.friendly}`
                                        : isDiag
                                          ? 'Correct'
                                          : 'Error'}
                                    </span>
                                    <div className="flex shrink-0 items-center gap-1">
                                      {role === 'num' && (
                                        <span className="rounded-full bg-[var(--color-domain-4)] px-1.5 py-0.5 font-mono text-[9px] font-bold leading-none text-white">
                                          TOP
                                        </span>
                                      )}
                                      {role === 'den' && (
                                        <span className="rounded-full bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[9px] font-bold leading-none text-white">
                                          +BOT
                                        </span>
                                      )}
                                      {binMeta && (
                                        <InfoTip title={binMeta.full} body={binMeta.desc} />
                                      )}
                                    </div>
                                  </div>

                                  <input
                                    type="number"
                                    min={0}
                                    step={1}
                                    inputMode="numeric"
                                    value={val}
                                    onChange={(e) => handleCellChange(r, c, e.target.value)}
                                    aria-label={
                                      state.actualAxis === 'rows'
                                        ? `Actual ${rowLabel}, Predicted ${state.labels[c] || `Class ${c + 1}`}`
                                        : `Predicted ${rowLabel}, Actual ${state.labels[c] || `Class ${c + 1}`}`
                                    }
                                    className="mt-1 min-h-[36px] w-full rounded-[var(--radius-sm)] bg-transparent text-center font-mono text-xl font-bold tabular-nums text-[var(--color-text)] focus:bg-[var(--color-bg)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-[var(--color-accent)]"
                                  />
                                </div>
                              );
                            })}

                            {/* Row Sum */}
                            <div className="flex items-center justify-center rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                              {rowSum}
                            </div>
                          </div>
                        );
                      });
                    })()}

                    {/* Column Totals Row */}
                    <div className="sticky left-0 z-10 flex items-center justify-end bg-[var(--color-bg)] pr-2 text-[11px] font-semibold text-[var(--color-text-muted)]">
                      Col Sum
                    </div>
                    {Array.from({ length: state.matrixSize }, (_, c) => {
                      const colSum = Array.from({ length: state.matrixSize }, (_, r) => state.matrix[r]?.[c] ?? 0).reduce(
                        (a, b) => a + b,
                        0,
                      );
                      return (
                        <div
                          key={`col-tot-${c}`}
                          className="flex items-center justify-center rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] py-1.5 font-mono text-xs font-bold tabular-nums text-[var(--color-text)]"
                        >
                          {colSum}
                        </div>
                      );
                    })}
                    <div className="flex items-center justify-center rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] py-1.5 font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                      {multiMetrics.total}
                    </div>
                  </div>
                </div>

                {/* Active Spotlight Explanation */}
                <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
                  {activeSpotlight ? (
                    <span className="text-[var(--color-text)]">{activeSpotlight.plainEnglish}</span>
                  ) : (
                    <span>
                      <strong className="text-[var(--color-text)]">Tip:</strong> Hover or click any metric card or table cell below to spotlight its numerator (<strong className="text-[var(--color-domain-4)]">TOP</strong>) and denominator (<strong className="text-[var(--color-accent-text)]">+BOT</strong>) boxes.
                    </span>
                  )}
                </div>
              </div>

              {/* RESULT DIAGNOSTIC BANNER (Placed BELOW the matrix, right beside the results!) */}
              <div
                id={coachRegionId}
                aria-live="polite"
                className={`rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] border-l-4 px-4 py-3 ${verdictStyleFor(countsCoachVerdict.tone)}`}
              >
                <div className="text-xs leading-relaxed">
                  <span className={`font-bold uppercase tracking-wider ${verdictBadgeFor(countsCoachVerdict.tone)}`}>
                    {countsCoachVerdict.headline}:
                  </span>{' '}
                  <span className="text-[var(--color-text)]">{countsCoachVerdict.detail}</span>
                </div>
              </div>

              {/* 2x2 Detailed 5 Core Cards + 12 Diagnostic/Statistical Metrics */}
              {state.matrixSize === 2 && directBinaryMetrics && (
                <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]/50 p-4">
                  {renderBinaryMetricSection(
                    directBinaryMetrics,
                    state.labels[0] || 'Positive',
                    state.labels[1] || 'Negative',
                  )}
                </div>
              )}

              {/* Multi-Class Summary Strip (Shown prominently on 3x3 & 4x4, and below 2x2 too) */}
              {state.matrixSize > 2 && (
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-7">
                  {(
                    [
                      {
                        id: 'accuracy',
                        label: 'Accuracy',
                        value: formatPct(multiMetrics.accuracy),
                        sub: showWilsonCI
                          ? `CI ${formatCI(multiMetrics.accuracyCi)}`
                          : `${multiMetrics.correct}/${multiMetrics.total}`,
                        clickable: true,
                        tipTitle: 'Overall Accuracy',
                        tipBody: 'Share of all items on the main diagonal (predicted right).',
                      },
                      {
                        id: 'bal-acc',
                        label: 'Balanced Acc',
                        value: formatPct(multiMetrics.balancedAccuracy),
                        sub: 'Mean Recall',
                        clickable: false,
                        tipTitle: 'Balanced Accuracy',
                        tipBody: 'Unweighted mean of each class Recall, treating all classes equally.',
                      },
                      {
                        id: 'macro-f1',
                        label: 'Macro F1',
                        value: formatScore(multiMetrics.macroF1),
                        sub: 'Equal classes',
                        clickable: false,
                        tipTitle: 'Macro-Averaged F1',
                        tipBody: 'Unweighted average of every class F1. Best when minority classes matter equally.',
                      },
                      {
                        id: 'micro-f1',
                        label: 'Micro F1',
                        value: formatScore(multiMetrics.microF1),
                        sub: 'Global pool',
                        clickable: false,
                        tipTitle: 'Micro-Averaged F1',
                        tipBody: 'Pools TP, FP, and FN globally before dividing. Mathematically equals Accuracy for single-label tasks.',
                      },
                      {
                        id: 'weighted-f1',
                        label: 'Weighted F1',
                        value: formatScore(multiMetrics.weightedF1),
                        sub: 'By support',
                        clickable: false,
                        tipTitle: 'Support-Weighted F1',
                        tipBody: 'Averages per-class F1 weighted by each class support count.',
                      },
                      {
                        id: 'mcc',
                        label: 'MCC',
                        value: formatScore(multiMetrics.mcc),
                        sub: '-1 to +1',
                        clickable: false,
                        tipTitle: 'Matthews Correlation Coefficient (MCC)',
                        tipBody: 'Multi-class Gorodkin MCC (-1 to +1, exact scikit-learn formula).',
                      },
                      {
                        id: 'kappa',
                        label: "Cohen's Kappa",
                        value: formatScore(multiMetrics.kappa),
                        sub: 'Chance-adj.',
                        clickable: false,
                        tipTitle: "Cohen's Kappa",
                        tipBody: 'Chance-adjusted agreement across all classes.',
                      },
                    ] as const
                  ).map((card) => {
                    if (card.clickable) {
                      const spot = getMultiClassSpotlight('accuracy', state.matrixSize, 0, multiMetrics);
                      const isPinned = pinnedSpotlight?.id === spot.id;
                      const isActive = activeSpotlight?.id === spot.id;
                      return (
                        <div
                          key={card.id}
                          className={`relative rounded-[var(--radius-md)] border transition-colors ${
                            isActive
                              ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                              : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]'
                          }`}
                        >
                          <div className="absolute right-1.5 top-1.5 z-10">
                            <InfoTip title={card.tipTitle} body={card.tipBody} />
                          </div>
                          <button
                            type="button"
                            aria-pressed={isPinned}
                            onMouseEnter={() => setHoveredSpotlight(spot)}
                            onMouseLeave={() => setHoveredSpotlight(null)}
                            onFocus={() => setHoveredSpotlight(spot)}
                            onBlur={() => setHoveredSpotlight(null)}
                            onClick={() => togglePinSpotlight(spot)}
                            className="flex h-full w-full cursor-pointer flex-col justify-between rounded-[var(--radius-md)] p-3 pr-8 text-left focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                          >
                            <span className="text-[10.5px] font-bold uppercase tracking-wider text-[var(--color-accent-text)]">
                              {card.label}
                            </span>
                            <span className="mt-1 font-mono text-lg font-bold tabular-nums text-[var(--color-text)]">
                              {card.value}
                            </span>
                            <span className="font-mono text-[10px] text-[var(--color-text-muted)]">
                              {card.sub}
                            </span>
                          </button>
                        </div>
                      );
                    }
                    return (
                      <div
                        key={card.id}
                        className="relative flex flex-col justify-between rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 pr-8"
                      >
                        <div className="absolute right-1.5 top-1.5 z-10">
                          <InfoTip title={card.tipTitle} body={card.tipBody} />
                        </div>
                        <span className="text-[10.5px] font-bold uppercase tracking-wider text-[var(--color-text-muted)]">
                          {card.label}
                        </span>
                        <span className="mt-1 font-mono text-lg font-bold tabular-nums text-[var(--color-text)]">
                          {card.value}
                        </span>
                        <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                          {card.sub}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Per-Class Report Table */}
              <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4">
                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-bold text-[var(--color-text)]">
                    Per-Class Classification Report
                  </h3>
                  <span className="text-xs text-[var(--color-text-muted)]">
                    Hover or click Precision, Recall, or F1 to spotlight matrix cells
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full min-w-[540px] border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-[var(--color-border)] font-mono text-[10.5px] uppercase tracking-wider text-[var(--color-text-muted)]">
                        <th className="py-2 pr-3">Class</th>
                        <th className="px-2 py-2">
                          <span className="inline-flex items-center gap-1">
                            <span>Precision (PPV)</span>
                            <InfoTip
                              title="Per-Class Precision"
                              body="Out of all items predicted as this class, what percentage truly belonged to this class?"
                            />
                          </span>
                        </th>
                        <th className="px-2 py-2">
                          <span className="inline-flex items-center gap-1">
                            <span>Recall · Sens</span>
                            <InfoTip
                              title="Per-Class Recall / Sensitivity"
                              body="Out of all actual examples of this class, what percentage did the model catch?"
                            />
                          </span>
                        </th>
                        <th className="px-2 py-2">
                          <span className="inline-flex items-center gap-1">
                            <span>F1-Score</span>
                            <InfoTip
                              title="Per-Class F1-Score"
                              body="Harmonic mean of Precision and Recall for this class."
                            />
                          </span>
                        </th>
                        <th className="px-2 py-2 text-right">TP / FP / FN</th>
                        <th className="py-2 pl-2 text-right">
                          <span className="inline-flex items-center justify-end gap-1">
                            <span>Support</span>
                            <InfoTip
                              title="Class Support"
                              body="Total actual ground-truth count for this class."
                            />
                          </span>
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--color-border-subtle)]">
                      {multiMetrics.perClass.map((cls) => {
                        const pSpot = getMultiClassSpotlight('precision', state.matrixSize, cls.index, multiMetrics);
                        const rSpot = getMultiClassSpotlight('recall', state.matrixSize, cls.index, multiMetrics);
                        const fSpot = getMultiClassSpotlight('f1', state.matrixSize, cls.index, multiMetrics);

                        return (
                          <tr key={cls.index}>
                            <td className="py-2.5 pr-3 font-semibold text-[var(--color-text)]">
                              {cls.label}
                            </td>
                            <td className="px-2 py-2">
                              <button
                                type="button"
                                aria-pressed={pinnedSpotlight?.id === pSpot.id}
                                onMouseEnter={() => setHoveredSpotlight(pSpot)}
                                onMouseLeave={() => setHoveredSpotlight(null)}
                                onFocus={() => setHoveredSpotlight(pSpot)}
                                onBlur={() => setHoveredSpotlight(null)}
                                onClick={() => togglePinSpotlight(pSpot)}
                                className={`inline-flex min-h-[32px] cursor-pointer flex-col rounded-[var(--radius-sm)] border px-2.5 py-1 text-left transition-colors focus-visible:outline-[2px] focus-visible:outline-[var(--color-accent)] ${
                                  activeSpotlight?.id === pSpot.id
                                    ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                                    : 'border-transparent hover:border-[var(--color-border)] hover:bg-[var(--color-bg-subtle)]'
                                }`}
                              >
                                <span className="font-mono font-bold text-[var(--color-domain-3)]">
                                  {formatPct(cls.precision)}
                                </span>
                                <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                                  {cls.precisionFormula}
                                </span>
                              </button>
                            </td>
                            <td className="px-2 py-2">
                              <button
                                type="button"
                                aria-pressed={pinnedSpotlight?.id === rSpot.id}
                                onMouseEnter={() => setHoveredSpotlight(rSpot)}
                                onMouseLeave={() => setHoveredSpotlight(null)}
                                onFocus={() => setHoveredSpotlight(rSpot)}
                                onBlur={() => setHoveredSpotlight(null)}
                                onClick={() => togglePinSpotlight(rSpot)}
                                className={`inline-flex min-h-[32px] cursor-pointer flex-col rounded-[var(--radius-sm)] border px-2.5 py-1 text-left transition-colors focus-visible:outline-[2px] focus-visible:outline-[var(--color-accent)] ${
                                  activeSpotlight?.id === rSpot.id
                                    ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                                    : 'border-transparent hover:border-[var(--color-border)] hover:bg-[var(--color-bg-subtle)]'
                                }`}
                              >
                                <span className="font-mono font-bold text-[var(--color-domain-5)]">
                                  {formatPct(cls.recall)}
                                </span>
                                <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                                  {cls.recallFormula}
                                </span>
                              </button>
                            </td>
                            <td className="px-2 py-2">
                              <button
                                type="button"
                                aria-pressed={pinnedSpotlight?.id === fSpot.id}
                                onMouseEnter={() => setHoveredSpotlight(fSpot)}
                                onMouseLeave={() => setHoveredSpotlight(null)}
                                onFocus={() => setHoveredSpotlight(fSpot)}
                                onBlur={() => setHoveredSpotlight(null)}
                                onClick={() => togglePinSpotlight(fSpot)}
                                className={`inline-flex min-h-[32px] cursor-pointer flex-col rounded-[var(--radius-sm)] border px-2.5 py-1 text-left transition-colors focus-visible:outline-[2px] focus-visible:outline-[var(--color-accent)] ${
                                  activeSpotlight?.id === fSpot.id
                                    ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                                    : 'border-transparent hover:border-[var(--color-border)] hover:bg-[var(--color-bg-subtle)]'
                                }`}
                              >
                                <span className="font-mono font-bold text-[var(--color-domain-4)]">
                                  {formatScore(cls.f1)}
                                </span>
                                <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                                  harmonic mean
                                </span>
                              </button>
                            </td>
                            <td className="px-2 py-2 text-right font-mono text-[11px] tabular-nums text-[var(--color-text-muted)]">
                              {cls.tp} / {cls.fp} / {cls.fn}
                            </td>
                            <td className="py-2 pl-2 text-right font-mono font-semibold tabular-nums text-[var(--color-text)]">
                              {cls.support}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* SUB-TAB 2: PASTE y_true + y_pred (BUILD MATRIX)              */}
          {/* ------------------------------------------------------------ */}
          {state.calcInputTab === 'preds' && (
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4 sm:p-5">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h2 className="text-base font-bold text-[var(--color-text)]">
                    Build Confusion Matrix from Raw Predictions (<code className="text-[var(--color-accent-text)]">y_true + y_pred</code>)
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                    Paste Python lists, comma/space values, or a 2-column CSV (into <code>y_true</code>) with 2 to 4 unique classes.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {PREDICTION_SAMPLE_DATASETS.map((ds) => (
                    <button
                      key={ds.id}
                      type="button"
                      onClick={() => {
                        setPredTrueRaw(ds.yTrue);
                        setPredPredRaw(ds.yPred);
                        setPredError('');
                      }}
                      className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
                    >
                      Load {ds.name}
                    </button>
                  ))}
                </div>
              </div>

              <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
                <div>
                  <label htmlFor={predTrueId} className="block text-xs font-bold text-[var(--color-text)]">
                    y_true (Actual ground truth labels, or 2-column CSV)
                  </label>
                  <textarea
                    id={predTrueId}
                    rows={4}
                    value={predTrueRaw}
                    onChange={(e) => {
                      setPredTrueRaw(e.target.value);
                      if (predError) setPredError('');
                    }}
                    aria-invalid={predError ? 'true' : undefined}
                    aria-describedby={predError ? predErrorId : undefined}
                    placeholder="[1, 1, 0, 1, 0, 0]  or  Cat, Dog, Fox, Cat..."
                    className="mt-1.5 w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-2.5 font-mono text-xs text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  />
                </div>
                <div>
                  <label htmlFor={predPredId} className="block text-xs font-bold text-[var(--color-text)]">
                    y_pred (Model predicted labels)
                  </label>
                  <textarea
                    id={predPredId}
                    rows={4}
                    value={predPredRaw}
                    onChange={(e) => {
                      setPredPredRaw(e.target.value);
                      if (predError) setPredError('');
                    }}
                    aria-invalid={predError ? 'true' : undefined}
                    aria-describedby={predError ? predErrorId : undefined}
                    placeholder="[1, 0, 0, 1, 1, 0]  (leave blank if pasting 2-col CSV above)"
                    className="mt-1.5 w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-2.5 font-mono text-xs text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  />
                </div>
              </div>

              {predError && (
                <p id={predErrorId} role="alert" className="mt-2 text-xs font-semibold text-[var(--color-domain-6)]">
                  {predError}
                </p>
              )}

              <div className="mt-4 flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  onClick={handleBuildFromPredictions}
                  className="min-h-[38px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-2 text-xs font-semibold text-white transition-opacity hover:opacity-90 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  Build Confusion Matrix &amp; Calculate Metrics
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPredTrueRaw('');
                    setPredPredRaw('');
                    setPredError('');
                  }}
                  className="min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3.5 py-2 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                >
                  Clear Fields
                </button>
              </div>
            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* SUB-TAB 3: PASTE y_true + y_score (REAL EMPIRICAL ROC & PR)  */}
          {/* ------------------------------------------------------------ */}
          {state.calcInputTab === 'scores' && (
            <div className="flex flex-col gap-4">
              {/* Data Input Card */}
              <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <h2 className="text-base font-bold text-[var(--color-text)]">
                      Compute Real ROC-AUC &amp; PR-AUC from Model Scores (<code className="text-[var(--color-accent-text)]">y_true + y_score</code>)
                    </h2>
                    <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                      Paste binary labels and predicted probabilities (or logits), or a 2-column CSV into <code>y_true</code>. Computes exact tie-aware empirical curves matching <code>scikit-learn</code>.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {SCORE_SAMPLE_DATASETS.map((ds) => (
                      <button
                        key={ds.id}
                        type="button"
                        onClick={() => {
                          setScoreTrueRaw(ds.yTrue);
                          setScoreValRaw(ds.yScore);
                          handleApplyScores(ds.yTrue, ds.yScore);
                        }}
                        title={ds.description}
                        className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
                      >
                        Load {ds.name}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
                  <div>
                    <label htmlFor={scoreTrueId} className="block text-xs font-bold text-[var(--color-text)]">
                      y_true (Binary 0/1 labels, or 2-column CSV)
                    </label>
                    <textarea
                      id={scoreTrueId}
                      rows={3}
                      value={scoreTrueRaw}
                      onChange={(e) => {
                        setScoreTrueRaw(e.target.value);
                        if (scoreError) setScoreError('');
                      }}
                      aria-invalid={scoreError ? 'true' : undefined}
                      aria-describedby={scoreError ? scoreErrorId : undefined}
                      className="mt-1 w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-2 font-mono text-xs text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label htmlFor={scoreValId} className="block text-xs font-bold text-[var(--color-text)]">
                      y_score (Predicted probabilities or decision scores)
                    </label>
                    <textarea
                      id={scoreValId}
                      rows={3}
                      value={scoreValRaw}
                      onChange={(e) => {
                        setScoreValRaw(e.target.value);
                        if (scoreError) setScoreError('');
                      }}
                      aria-invalid={scoreError ? 'true' : undefined}
                      aria-describedby={scoreError ? scoreErrorId : undefined}
                      className="mt-1 w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-2 font-mono text-xs text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                    />
                  </div>
                </div>

                {scoreError && (
                  <p id={scoreErrorId} role="alert" className="mt-2 text-xs font-semibold text-[var(--color-domain-6)]">
                    {scoreError}
                  </p>
                )}

                <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => handleApplyScores()}
                      className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white hover:opacity-90 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Compute Empirical ROC &amp; PR Curves
                    </button>
                    <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                      Active dataset: N = {empiricalResult.sampleCount} ({empiricalResult.positiveCount} pos, {empiricalResult.negativeCount} neg · {formatPct(empiricalResult.prevalence)} prevalence)
                    </span>
                  </div>
                </div>
              </div>

              {/* Side-by-Side Empirical Stage: Active Cutoff + Sample Strip Plot (Left) & Full Live 2x2 Spotlight Matrix (Right) */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                {/* LEFT: Cutoff Slider + Empirical Sample Strip Plot */}
                <div className="flex flex-col justify-between gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4 lg:col-span-6">
                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <h3 className="text-sm font-bold text-[var(--color-text)]">
                          Live Cutoff &amp; Sample Scores (N = {empiricalResult.sampleCount})
                        </h3>
                        <InfoTip
                          title="Empirical Score Strip Plot"
                          body="Each dot is one real sample from your pasted y_true + y_score data. Amber dots on top are actual positives; teal dots below are actual negatives. Samples to the right of the purple cutoff line are predicted positive."
                          example={`Score range: ${empiricalResult.minScore.toFixed(2)} to ${empiricalResult.maxScore.toFixed(2)}. Cutoff = ${empiricalResult.threshold.toFixed(3)}.`}
                        />
                      </div>
                      <span className="font-mono text-xs font-bold text-[var(--color-accent-text)]">
                        Cutoff = {empiricalResult.threshold.toFixed(3)}
                      </span>
                    </div>

                    {/* Empirical Sample Strip SVG (actual points split by cutoff) */}
                    {(() => {
                      const SW = 460;
                      const SH = 128;
                      const SP = { left: 16, right: 16, top: 24, bottom: 26 };
                      const SPW = SW - SP.left - SP.right;
                      const mapScoreX = (val: number) =>
                        round2(
                          SP.left +
                            Math.max(0, Math.min(1, (val - activeScoreDataset.minScore) / scoreSpan)) *
                              SPW,
                        );
                      const cutX = mapScoreX(empiricalResult.threshold);
                      // Cap rendered SVG dots cleanly at 300 deterministic samples so huge pastes stay snappy
                      const step = Math.max(1, Math.ceil(activeScoreDataset.samples.length / 300));
                      const visibleSamples = activeScoreDataset.samples.filter((_, idx) => idx % step === 0);

                      return (
                        <div className="mt-2 w-full overflow-hidden select-none">
                          <svg
                            viewBox={`0 0 ${SW} ${SH}`}
                            className="h-auto w-full"
                            role="img"
                            aria-label={`Empirical score strip showing ${empiricalResult.positiveCount} positive and ${empiricalResult.negativeCount} negative samples split at cutoff ${empiricalResult.threshold.toFixed(3)}`}
                          >
                            <rect
                              x={SP.left}
                              y={SP.top}
                              width={SPW}
                              height={SH - SP.top - SP.bottom}
                              rx="6"
                              fill="var(--color-bg-subtle)"
                              stroke="var(--color-border-subtle)"
                              strokeWidth="1"
                            />
                            {/* Left (Predicted Negative) vs Right (Predicted Positive) soft zones */}
                            <rect
                              x={SP.left}
                              y={SP.top}
                              width={Math.max(0, cutX - SP.left)}
                              height={SH - SP.top - SP.bottom}
                              fill="var(--color-domain-3)"
                              opacity="0.08"
                            />
                            <rect
                              x={cutX}
                              y={SP.top}
                              width={Math.max(0, SP.left + SPW - cutX)}
                              height={SH - SP.top - SP.bottom}
                              fill="var(--color-domain-5)"
                              opacity="0.09"
                            />

                            {/* Track dividers & labels */}
                            <line
                              x1={SP.left}
                              y1={63}
                              x2={SP.left + SPW}
                              y2={63}
                              stroke="var(--color-border-subtle)"
                              strokeWidth="1"
                              strokeDasharray="3 3"
                            />
                            <text
                              x={SP.left + 6}
                              y={15}
                              fill="var(--color-domain-3)"
                              fontFamily="var(--font-mono)"
                              fontSize="9"
                              fontWeight="600"
                            >
                              ← Pred {activeScoreDataset.negativeLabel} (&lt; {empiricalResult.threshold.toFixed(2)})
                            </text>
                            <text
                              x={SP.left + SPW - 6}
                              y={15}
                              textAnchor="end"
                              fill="var(--color-domain-5)"
                              fontFamily="var(--font-mono)"
                              fontSize="9"
                              fontWeight="600"
                            >
                              Pred {activeScoreDataset.positiveLabel} (&gt;= {empiricalResult.threshold.toFixed(2)}) →
                            </text>

                            <text x={SP.left + 6} y={37} fill="var(--color-text-subtle)" fontFamily="var(--font-mono)" fontSize="8.5">
                              Actual +
                            </text>
                            <text x={SP.left + 6} y={96} fill="var(--color-text-subtle)" fontFamily="var(--font-mono)" fontSize="8.5">
                              Actual -
                            </text>

                            {/* Real sample dots */}
                            {visibleSamples.map((s, idx) => {
                              const dx = mapScoreX(s.yScore);
                              // Deterministic slight vertical jitter so tied scores remain visible
                              const jitter = ((idx * 17) % 11) - 5;
                              const dy = s.yTrue === 1 ? 45 + jitter * 1.1 : 80 + jitter * 1.1;
                              const isPredPos = s.yScore >= empiricalResult.threshold;
                              const fill =
                                s.yTrue === 1
                                  ? isPredPos
                                    ? 'var(--color-domain-4)'
                                    : 'var(--color-domain-5)'
                                  : isPredPos
                                    ? 'var(--color-domain-6)'
                                    : 'var(--color-domain-3)';
                              return (
                                <circle
                                  key={idx}
                                  cx={dx}
                                  cy={round2(dy)}
                                  r="3.4"
                                  fill={fill}
                                  opacity="0.88"
                                  stroke="var(--color-bg)"
                                  strokeWidth="0.7"
                                />
                              );
                            })}

                            {/* Active cutoff line */}
                            <line
                              x1={cutX}
                              y1={SP.top - 2}
                              x2={cutX}
                              y2={SH - SP.bottom + 2}
                              stroke="var(--color-accent)"
                              strokeWidth="2.4"
                            />
                            <circle cx={cutX} cy={SH - SP.bottom} r="4" fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="1.4" />

                            {/* Min / Mid / Max score axis ticks */}
                            <text x={SP.left} y={SH - 8} fill="var(--color-text-subtle)" fontFamily="var(--font-mono)" fontSize="9">
                              {empiricalResult.minScore.toFixed(2)}
                            </text>
                            <text x={SW / 2} y={SH - 8} textAnchor="middle" fill="var(--color-text-subtle)" fontFamily="var(--font-mono)" fontSize="9">
                              {((empiricalResult.minScore + empiricalResult.maxScore) / 2).toFixed(2)}
                            </text>
                            <text x={SP.left + SPW} y={SH - 8} textAnchor="end" fill="var(--color-text-subtle)" fontFamily="var(--font-mono)" fontSize="9">
                              {empiricalResult.maxScore.toFixed(2)}
                            </text>
                          </svg>
                        </div>
                      );
                    })()}

                    {/* Cutoff slider */}
                    <div className="mt-2">
                      <label htmlFor={scoreSliderId} className="sr-only">
                        Active cutoff threshold
                      </label>
                      <input
                        id={scoreSliderId}
                        type="range"
                        min={0}
                        max={1000}
                        step={1}
                        value={scoreSliderInt}
                        aria-valuetext={`Cutoff threshold ${empiricalResult.threshold.toFixed(3)}`}
                        onChange={(e) => {
                          const frac = Number(e.target.value) / 1000;
                          const nextVal = activeScoreDataset.minScore + frac * scoreSpan;
                          setScoreThreshold(Number(nextVal.toFixed(4)));
                        }}
                        className="vdb-range h-6 w-full"
                      />
                    </div>
                  </div>

                  {/* Quick Optimal Snap Buttons */}
                  <div className="flex flex-wrap items-center gap-2 border-t border-[var(--color-border-subtle)] pt-2.5">
                    <button
                      type="button"
                      onClick={() => setScoreThreshold(Number(empiricalResult.bestF1Marker.threshold.toFixed(4)))}
                      className="inline-flex min-h-[30px] cursor-pointer items-center gap-1 rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/55 bg-[var(--color-domain-4)]/12 px-2.5 py-1 font-mono text-[11px] font-semibold text-[var(--color-domain-4)] hover:bg-[var(--color-domain-4)]/20"
                    >
                      ◆ Snap Max F1 ({empiricalResult.bestF1Marker.threshold.toFixed(2)})
                    </button>
                    <button
                      type="button"
                      onClick={() => setScoreThreshold(Number(empiricalResult.bestYoudenMarker.threshold.toFixed(4)))}
                      className="inline-flex min-h-[30px] cursor-pointer items-center gap-1 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/55 bg-[var(--color-domain-5)]/12 px-2.5 py-1 font-mono text-[11px] font-semibold text-[var(--color-domain-5)] hover:bg-[var(--color-domain-5)]/20"
                    >
                      ▲ Snap Max Youden J ({empiricalResult.bestYoudenMarker.threshold.toFixed(2)})
                    </button>
                  </div>
                </div>

                {/* RIGHT: Full Live 2x2 Confusion Matrix at Active Cutoff (with Hover-to-Spotlight!) */}
                <div className="flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4 lg:col-span-6">
                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <h3 className="text-sm font-bold text-[var(--color-text)]">
                          2x2 Confusion Matrix @ Cutoff {empiricalResult.threshold.toFixed(3)}
                        </h3>
                        <InfoTip
                          title="Empirical Confusion Matrix"
                          body="Exact TP, FN, FP, and TN counts from your pasted y_true + y_score samples at the current cutoff threshold. Drag the slider on the left or click Max F1 / Youden J to watch all 4 cells update."
                        />
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          const mat = [
                            [empiricalResult.tp, empiricalResult.fn],
                            [empiricalResult.fp, empiricalResult.tn],
                          ];
                          setCountsBanner(
                            `Loaded 2x2 counts from y_true + y_score at cutoff ${empiricalResult.threshold.toFixed(3)} (N = ${empiricalResult.sampleCount}).`,
                          );
                          updateState((prev) => ({
                            ...prev,
                            mode: 'matrix',
                            calcInputTab: 'counts',
                            actualAxis: 'rows',
                            matrixSize: 2,
                            matrix: mat,
                            labels: [activeScoreDataset.positiveLabel, activeScoreDataset.negativeLabel],
                          }));
                        }}
                        className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-0.5 text-[11px] font-semibold text-[var(--color-accent-text)] transition-colors hover:border-[var(--color-accent)]"
                      >
                        Edit counts in 2x2 →
                      </button>
                    </div>

                    {/* Column Headers */}
                    <div className="mt-3 grid grid-cols-[72px_1fr_1fr] gap-2 text-center">
                      <div className="flex items-end justify-end pr-1 text-[10.5px] font-semibold text-[var(--color-text-muted)]">
                        Actual ↓
                      </div>
                      <div className="rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] px-1.5 py-1 text-[11px] font-bold text-[var(--color-text)]">
                        Pred {activeScoreDataset.positiveLabel}
                      </div>
                      <div className="rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] px-1.5 py-1 text-[11px] font-bold text-[var(--color-text)]">
                        Pred {activeScoreDataset.negativeLabel}
                      </div>
                    </div>

                    {/* 2x2 Matrix Rows */}
                    {(
                      [
                        {
                          rowIdx: 0,
                          rowLabel: activeScoreDataset.positiveLabel,
                          rowTotal: empiricalResult.positiveCount,
                          cells: [
                            {
                              colIdx: 0,
                              code: 'TP',
                              fullTerm: 'True Positive',
                              plain: 'Caught',
                              count: empiricalResult.tp,
                              barColor: 'bg-[var(--color-domain-4)]',
                              baseBg: 'bg-[var(--color-domain-4)]/12 border-[var(--color-domain-4)]/40',
                              tipBody: `Actual ${activeScoreDataset.positiveLabel} with score >= ${empiricalResult.threshold.toFixed(3)}.`,
                            },
                            {
                              colIdx: 1,
                              code: 'FN',
                              fullTerm: 'False Negative',
                              plain: 'Missed',
                              count: empiricalResult.fn,
                              barColor: 'bg-[var(--color-domain-5)]',
                              baseBg: 'bg-[var(--color-domain-5)]/12 border-[var(--color-domain-5)]/40',
                              tipBody: `Actual ${activeScoreDataset.positiveLabel} with score < ${empiricalResult.threshold.toFixed(3)}.`,
                            },
                          ],
                        },
                        {
                          rowIdx: 1,
                          rowLabel: activeScoreDataset.negativeLabel,
                          rowTotal: empiricalResult.negativeCount,
                          cells: [
                            {
                              colIdx: 0,
                              code: 'FP',
                              fullTerm: 'False Positive',
                              plain: 'False Alarm',
                              count: empiricalResult.fp,
                              barColor: 'bg-[var(--color-domain-6)]',
                              baseBg: 'bg-[var(--color-domain-6)]/12 border-[var(--color-domain-6)]/40',
                              tipBody: `Actual ${activeScoreDataset.negativeLabel} with score >= ${empiricalResult.threshold.toFixed(3)}.`,
                            },
                            {
                              colIdx: 1,
                              code: 'TN',
                              fullTerm: 'True Negative',
                              plain: 'Cleared',
                              count: empiricalResult.tn,
                              barColor: 'bg-[var(--color-domain-3)]',
                              baseBg: 'bg-[var(--color-domain-3)]/12 border-[var(--color-domain-3)]/40',
                              tipBody: `Actual ${activeScoreDataset.negativeLabel} with score < ${empiricalResult.threshold.toFixed(3)}.`,
                            },
                          ],
                        },
                      ] as const
                    ).map((row) => (
                      <div key={row.rowIdx} className="mt-2 grid grid-cols-[72px_1fr_1fr] items-stretch gap-2">
                        <div className="flex flex-col items-end justify-center pr-1 text-right">
                          <span className="text-[11px] font-bold leading-tight text-[var(--color-text)]">
                            {row.rowLabel}
                          </span>
                          <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                            n={row.rowTotal}
                          </span>
                        </div>

                        {row.cells.map((cell) => {
                          const role = getDisplayCellRole(activeSpotlight, row.rowIdx, cell.colIdx, 'rows');
                          const rowShare = row.rowTotal > 0 ? Math.min(100, (cell.count / row.rowTotal) * 100) : 0;

                          return (
                            <div
                              key={cell.code}
                              className={`relative flex min-h-[96px] flex-col justify-between rounded-[var(--radius-md)] border p-2.5 ${cell.baseBg} ${spotlightRingClass(role)} ${transitionMotionClass}`}
                            >
                              <div className="flex items-start justify-between gap-1">
                                <span className="rounded bg-[var(--color-bg)]/85 px-1.5 py-0.5 font-mono text-[11px] font-bold text-[var(--color-text)]">
                                  {cell.code} · {cell.plain}
                                </span>
                                <div className="flex shrink-0 items-center gap-1">
                                  {role === 'num' && (
                                    <span className="rounded-full bg-[var(--color-domain-4)] px-1.5 py-0.5 font-mono text-[9px] font-bold leading-none text-white">
                                      TOP
                                    </span>
                                  )}
                                  {role === 'den' && (
                                    <span className="rounded-full bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[9px] font-bold leading-none text-white">
                                      +BOT
                                    </span>
                                  )}
                                  <InfoTip title={`${cell.fullTerm} (${cell.code})`} body={cell.tipBody} />
                                </div>
                              </div>

                              <div className="my-1 font-mono text-2xl font-bold leading-none tabular-nums text-[var(--color-text)]">
                                {cell.count}
                              </div>

                              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                                <div
                                  className={`h-full rounded-full ${cell.barColor}`}
                                  style={{ width: `${round2(rowShare)}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    ))}
                  </div>

                  {/* Active Spotlight explanation for empirical matrix */}
                  <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
                    {activeSpotlight ? (
                      <span className="text-[var(--color-text)]">{activeSpotlight.plainEnglish}</span>
                    ) : (
                      <span>
                        <strong className="text-[var(--color-text)]">Tip:</strong> Hover or click any metric card below to spotlight its boxes (<strong className="text-[var(--color-domain-4)]">TOP</strong> / <strong className="text-[var(--color-accent-text)]">+BOT</strong>).
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* 5 Core Metrics + 12 Diagnostic Metrics right below the 2x2 matrix so Spotlight stays in view */}
              <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]/50 p-4">
                {renderBinaryMetricSection(
                  empiricalResult.metrics,
                  activeScoreDataset.positiveLabel,
                  activeScoreDataset.negativeLabel,
                )}
              </div>

              {/* Exact Empirical Dual ROC & PR Curves */}
              <DualRocPrCurves
                heading="Exact Empirical ROC & Precision-Recall Curves (Your Data)"
                subtitle={`Computed directly from ${empiricalResult.sampleCount} samples. Click either optimal cutoff chip to snap the threshold.`}
                rocCurve={empiricalResult.rocCurve}
                prCurve={empiricalResult.prCurve}
                rocAuc={empiricalResult.rocAuc}
                prAuc={empiricalResult.prAuc}
                prevalence={empiricalResult.prevalence}
                activeRocPoint={empiricalResult.activeRocPoint}
                activePrPoint={empiricalResult.activePrPoint}
                bestF1Marker={empiricalResult.bestF1Marker}
                bestYoudenMarker={empiricalResult.bestYoudenMarker}
                formatThreshold={(t) => t.toFixed(3)}
                onSelectThreshold={(t) => setScoreThreshold(Number(t.toFixed(4)))}
                showImbalancedCallout={empiricalResult.prevalence <= 0.15}
                actualNegatives={empiricalResult.negativeCount}
              />
            </div>
          )}
        </div>
      )}

      {/* ================================================================ */}
      {/* MODE 2: SHOW ME HOW IT WORKS (INTERACTIVE VISUAL SANDBOX)        */}
      {/* ================================================================ */}
      {state.mode === 'threshold' && (
        <div className="mt-4 flex flex-col gap-5">
          {/* Guided Story Strip + 3 Guided Experiments */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 sm:p-4">
            <div className="flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Choose a real-world story">
                  <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    Story:
                  </span>
                  {THRESHOLD_SCENARIOS.map((sc) => {
                    const active = sc.id === state.presetId;
                    return (
                      <button
                        key={sc.id}
                        type="button"
                        aria-pressed={active}
                        onClick={() => handleScenarioSelect(sc.id)}
                        className={`min-h-[32px] cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                          active
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                        }`}
                      >
                        {sc.shortLabel}
                      </button>
                    );
                  })}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="mr-0.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    Try:
                  </span>
                  <button
                    type="button"
                    onClick={handleExposeAccuracyParadox}
                    className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/60 bg-[var(--color-domain-5)]/12 px-2.5 py-1 text-xs font-semibold text-[var(--color-domain-5)] transition-colors hover:bg-[var(--color-domain-5)]/20 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  >
                    1. 99% Accuracy Trap
                  </button>
                  <button
                    type="button"
                    onClick={handleCatchAlmostAll}
                    className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-domain-3)]/60 bg-[var(--color-domain-3)]/12 px-2.5 py-1 text-xs font-semibold text-[var(--color-domain-3)] transition-colors hover:bg-[var(--color-domain-3)]/20 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  >
                    2. Catch Almost All
                  </button>
                  <button
                    type="button"
                    onClick={handleSnapBestF1}
                    className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/60 bg-[var(--color-domain-4)]/12 px-2.5 py-1 text-xs font-semibold text-[var(--color-domain-4)] transition-colors hover:bg-[var(--color-domain-4)]/20 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  >
                    3. Best Balance ({bestF1Pct}%)
                  </button>
                </div>
              </div>

              <p className="border-t border-[var(--color-border-subtle)] pt-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-text)]">What to do:</strong>{' '}
                {thresholdResult.scenario.summary}{' '}
                <span className="text-[var(--color-text)]">
                  Drag the purple <strong>Cutoff</strong> line below (or tap one of the 3 experiments above)
                </span>{' '}
                and watch the 4 confusion matrix boxes on the right update live.
              </p>
            </div>
          </div>

          {/* SIDE-BY-SIDE LIVE STAGE: Bell Curves (Left) + Live 2x2 Matrix (Right) */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* LEFT STAGE */}
            <div className="flex flex-col justify-between gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5 sm:p-4 lg:col-span-7">
              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-bold text-[var(--color-text)]">
                      Slide the Alarm Cutoff
                    </h2>
                    <InfoTip
                      title="How to read these two curves"
                      body="The AI scores every item from 0% (looks safe) to 100% (looks suspicious). The teal hill shows truly safe items; the amber hill shows genuine positive cases. Because they overlap, every cutoff trades false alarms against missed catches."
                      example={`Right now: anything scoring ${cutoffPct}% or higher gets flagged as ${thresholdResult.scenario.positiveLabel}.`}
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-[11px]">
                    <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                      <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
                      Actual {thresholdResult.scenario.negativeLabel} ({thresholdResult.metrics.actualNegatives})
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                      <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
                      Actual {thresholdResult.scenario.positiveLabel} ({thresholdResult.metrics.actualPositives})
                    </span>
                  </div>
                </div>

                {/* Score Distribution SVG (select-none prevents accidental range selection) */}
                <div className="w-full overflow-hidden select-none">
                  <svg
                    ref={distSvgRef}
                    viewBox={`0 0 ${DIST_W} ${DIST_H}`}
                    className="h-auto w-full select-none"
                    aria-label="Interactive suspicion score distribution with draggable alarm cutoff line"
                  >
                    <defs>
                      <clipPath id={distClipId}>
                        <rect
                          x={DIST_PAD.left}
                          y={DIST_PAD.top - 4}
                          width={DIST_PLOT_W}
                          height={DIST_PLOT_H + 8}
                        />
                      </clipPath>
                    </defs>

                    <rect
                      x={DIST_PAD.left}
                      y={DIST_PAD.top}
                      width={DIST_PLOT_W}
                      height={DIST_PLOT_H}
                      rx="8"
                      fill="var(--color-bg-subtle)"
                      stroke="var(--color-border-subtle)"
                      strokeWidth="1"
                      onPointerDown={handlePlotClick}
                      className="cursor-pointer"
                    />

                    {[0.25, 0.5, 0.75].map((tick) => {
                      const tx = scoreToX(tick);
                      return (
                        <line
                          key={tick}
                          x1={tx}
                          y1={DIST_PAD.top}
                          x2={tx}
                          y2={DIST_BASE_Y}
                          stroke="var(--color-border-subtle)"
                          strokeWidth="1"
                          strokeDasharray="3 4"
                          pointerEvents="none"
                        />
                      );
                    })}

                    <text
                      x={DIST_PAD.left + 4}
                      y={14}
                      fill="var(--color-domain-3)"
                      fontFamily="var(--font-mono)"
                      fontSize="9.5"
                      fontWeight="600"
                    >
                      ← AI Clears ({thresholdResult.scenario.negativeLabel})
                    </text>
                    <text
                      x={DIST_PAD.left + DIST_PLOT_W - 4}
                      y={14}
                      textAnchor="end"
                      fill="var(--color-domain-5)"
                      fontFamily="var(--font-mono)"
                      fontSize="9.5"
                      fontWeight="600"
                    >
                      AI Flags ({thresholdResult.scenario.positiveLabel}) →
                    </text>

                    <g clipPath={`url(#${distClipId})`} pointerEvents="none">
                      <path
                        d={distPaths.tnArea}
                        fill="var(--color-domain-3)"
                        opacity={getRegionOpacity('tn', 0.22)}
                      />
                      <path
                        d={distPaths.fnArea}
                        fill="var(--color-domain-5)"
                        opacity={getRegionOpacity('fn', 0.34)}
                      />
                      <path
                        d={distPaths.fpArea}
                        fill="var(--color-domain-6)"
                        opacity={getRegionOpacity('fp', 0.38)}
                      />
                      <path
                        d={distPaths.tpArea}
                        fill="var(--color-domain-4)"
                        opacity={getRegionOpacity('tp', 0.32)}
                      />

                      <path
                        d={distPaths.negStroke}
                        fill="none"
                        stroke="var(--color-domain-3)"
                        strokeWidth="2.3"
                        strokeLinecap="round"
                      />
                      <path
                        d={distPaths.posStroke}
                        fill="none"
                        stroke="var(--color-domain-5)"
                        strokeWidth="2.3"
                        strokeLinecap="round"
                      />
                    </g>

                    <g pointerEvents="none" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">
                      {state.threshold >= 0.16 && (
                        <g>
                          <rect
                            x={DIST_PAD.left + 8}
                            y={DIST_BASE_Y - 23}
                            width="92"
                            height="18"
                            rx="5"
                            fill="var(--color-bg)"
                            opacity="0.9"
                          />
                          <text x={DIST_PAD.left + 14} y={DIST_BASE_Y - 11} fill="var(--color-domain-3)">
                            TN: {thresholdResult.tn}
                          </text>
                        </g>
                      )}
                      {state.threshold <= 0.84 && (
                        <g>
                          <rect
                            x={DIST_PAD.left + DIST_PLOT_W - 84}
                            y={DIST_BASE_Y - 23}
                            width="76"
                            height="18"
                            rx="5"
                            fill="var(--color-bg)"
                            opacity="0.9"
                          />
                          <text
                            x={DIST_PAD.left + DIST_PLOT_W - 14}
                            y={DIST_BASE_Y - 11}
                            textAnchor="end"
                            fill="var(--color-domain-4)"
                          >
                            TP: {thresholdResult.tp}
                          </text>
                        </g>
                      )}
                      {state.threshold >= 0.25 && (
                        <text
                          x={Math.max(DIST_PAD.left + 104, distPaths.gateX - 10)}
                          y={DIST_PAD.top + 17}
                          textAnchor="end"
                          fill="var(--color-domain-5)"
                        >
                          FN: {thresholdResult.fn}
                        </text>
                      )}
                      {state.threshold <= 0.75 && (
                        <text
                          x={Math.min(DIST_PAD.left + DIST_PLOT_W - 104, distPaths.gateX + 10)}
                          y={DIST_PAD.top + 17}
                          textAnchor="start"
                          fill="var(--color-domain-6)"
                        >
                          FP: {thresholdResult.fp}
                        </text>
                      )}
                    </g>

                    <line
                      x1={DIST_PAD.left}
                      y1={DIST_BASE_Y}
                      x2={DIST_PAD.left + DIST_PLOT_W}
                      y2={DIST_BASE_Y}
                      stroke="var(--color-border)"
                      strokeWidth="1.2"
                    />
                    {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
                      const tx = scoreToX(tick);
                      return (
                        <g key={tick} pointerEvents="none">
                          <line
                            x1={tx}
                            y1={DIST_BASE_Y}
                            x2={tx}
                            y2={DIST_BASE_Y + 5}
                            stroke="var(--color-border)"
                            strokeWidth="1.2"
                          />
                          <text
                            x={tx}
                            y={DIST_BASE_Y + 17}
                            textAnchor={tick === 0 ? 'start' : tick === 1 ? 'end' : 'middle'}
                            fill="var(--color-text-subtle)"
                            fontFamily="var(--font-mono)"
                            fontSize="9.5"
                          >
                            {Math.round(tick * 100)}%
                          </text>
                        </g>
                      );
                    })}
                    <text
                      x={DIST_W / 2}
                      y={DIST_H - 5}
                      textAnchor="middle"
                      fill="var(--color-text-muted)"
                      fontFamily="var(--font-display)"
                      fontSize="10"
                      fontWeight="500"
                    >
                      Model Predicted Probability Score (0% = Safe, 100% = Positive)
                    </text>

                    {/* Draggable Vertical Cutoff Gate (touch-action: none on handle ONLY) */}
                    <g
                      role="slider"
                      tabIndex={0}
                      aria-label="Alarm cutoff line. Drag horizontally or use Left and Right arrow keys to move."
                      aria-valuemin={1}
                      aria-valuemax={99}
                      aria-valuenow={cutoffPct}
                      aria-valuetext={`Alarm cutoff ${cutoffPct} percent`}
                      onPointerDown={handleGatePointerDown}
                      onPointerMove={handleGatePointerMove}
                      onLostPointerCapture={handleGateLostCapture}
                      onKeyDown={handleGateKeyDown}
                      onFocus={() => setIsGateFocused(true)}
                      onBlur={() => setIsGateFocused(false)}
                      className={`drag-handle focus-visible:outline-none ${isDraggingGate ? 'dragging' : ''}`}
                    >
                      <rect
                        x={round2(distPaths.gateX - 20)}
                        y={20}
                        width="40"
                        height={DIST_BASE_Y - 12}
                        fill="transparent"
                      />
                      {isGateFocused && (
                        <rect
                          x={round2(
                            Math.max(
                              DIST_PAD.left - 3,
                              Math.min(DIST_PAD.left + DIST_PLOT_W - 89, distPaths.gateX - 46),
                            ),
                          )}
                          y={19}
                          width="92"
                          height="27"
                          rx="13.5"
                          fill="none"
                          stroke="var(--color-text)"
                          strokeWidth="2"
                          strokeDasharray="3 2"
                        />
                      )}
                      <line
                        x1={distPaths.gateX}
                        y1={42}
                        x2={distPaths.gateX}
                        y2={DIST_BASE_Y + 2}
                        stroke="var(--color-accent)"
                        strokeWidth="2.8"
                      />
                      <rect
                        x={round2(
                          Math.max(
                            DIST_PAD.left,
                            Math.min(DIST_PAD.left + DIST_PLOT_W - 86, distPaths.gateX - 43),
                          ),
                        )}
                        y={21}
                        width="86"
                        height="22"
                        rx="11"
                        fill="var(--color-accent)"
                        stroke="var(--color-bg)"
                        strokeWidth="2"
                      />
                      <text
                        x={round2(
                          Math.max(
                            DIST_PAD.left + 43,
                            Math.min(DIST_PAD.left + DIST_PLOT_W - 43, distPaths.gateX),
                          ),
                        )}
                        y={35.5}
                        textAnchor="middle"
                        fill="#ffffff"
                        fontFamily="var(--font-mono)"
                        fontSize="10"
                        fontWeight="700"
                        pointerEvents="none"
                      >
                        Cutoff {cutoffPct}%
                      </text>
                      <circle
                        cx={distPaths.gateX}
                        cy={DIST_BASE_Y}
                        r="5.5"
                        fill="var(--color-accent)"
                        stroke="var(--color-bg)"
                        strokeWidth="2"
                      />
                    </g>
                  </svg>
                </div>

                {/* Dual Sliders */}
                <div className="mt-2 grid grid-cols-1 gap-3 border-t border-[var(--color-border-subtle)] pt-3 sm:grid-cols-2">
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="inline-flex items-center gap-1.5">
                        <label htmlFor={thresholdSliderId} className="font-semibold text-[var(--color-text)]">
                          Decision Cutoff (τ)
                        </label>
                        <InfoTip
                          title="Decision Threshold (Cutoff τ)"
                          body="Minimum suspicion score needed to flag an item positive. Lowering it boosts Recall/Sensitivity; raising it boosts Precision and Specificity."
                          example={`Current cutoff: ${cutoffPct}% (τ = ${state.threshold.toFixed(2)}).`}
                        />
                      </span>
                      <span className="font-mono font-bold text-[var(--color-accent-text)]">
                        {cutoffPct}%
                      </span>
                    </div>
                    <input
                      id={thresholdSliderId}
                      type="range"
                      min={1}
                      max={99}
                      step={1}
                      value={cutoffPct}
                      aria-valuetext={`Decision cutoff ${cutoffPct} percent`}
                      onChange={(e) => {
                        const nextT = round2(Number(e.target.value) / 100);
                        updateState((prev) => ({ ...prev, threshold: nextT }));
                      }}
                      className="vdb-range h-6 w-full"
                    />
                  </div>

                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="inline-flex items-center gap-1.5">
                        <label htmlFor={skillSliderId} className="font-semibold text-[var(--color-text)]">
                          Model Quality
                        </label>
                        <InfoTip
                          title="Model Quality (Separation d')"
                          body="Controls how cleanly the classifier separates actual positives from negatives. Higher separation pulls the two hills apart and raises ROC-AUC."
                          example={`Separation d' = ${state.skill.toFixed(2)}σ · ROC-AUC = ${formatScore(thresholdResult.rocAuc)}.`}
                        />
                      </span>
                      <span className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                        {skillQualityLabel(state.skill)}
                      </span>
                    </div>
                    <input
                      id={skillSliderId}
                      type="range"
                      min={40}
                      max={360}
                      step={5}
                      value={Math.round(state.skill * 100)}
                      aria-valuetext={`Model quality ${skillQualityLabel(state.skill)}`}
                      onChange={(e) => {
                        const nextSkill = round2(Number(e.target.value) / 100);
                        updateState((prev) => ({ ...prev, skill: nextSkill }));
                      }}
                      className="vdb-range h-6 w-full"
                    />
                  </div>
                </div>
              </div>

              {/* Live Plain-English Coach Verdict */}
              <div
                id={coachRegionId}
                aria-live="polite"
                className={`rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] border-l-4 px-3.5 py-2.5 ${verdictStyleFor(thresholdResult.coachVerdict.tone)}`}
              >
                <div className="text-xs leading-relaxed">
                  <span className={`font-bold uppercase tracking-wider ${verdictBadgeFor(thresholdResult.coachVerdict.tone)}`}>
                    {thresholdResult.coachVerdict.headline}:
                  </span>{' '}
                  <span className="text-[var(--color-text)]">{thresholdResult.coachVerdict.detail}</span>
                </div>
              </div>
            </div>

            {/* RIGHT STAGE: Live 2x2 Confusion Matrix RIGHT BESIDE THE CURVE */}
            <div className="flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5 sm:p-4 lg:col-span-5">
              <div>
                <div className="flex items-center gap-2">
                  <h2 className="text-base font-bold text-[var(--color-text)]">
                    Live 2x2 Confusion Matrix
                  </h2>
                  <InfoTip
                    title="What is a Confusion Matrix?"
                    body="A 2x2 scoreboard sorting all 1,000 items by actual truth (rows) vs model prediction (columns). Correct calls sit on the diagonal; errors sit off the diagonal."
                  />
                </div>

                <div className="mt-3 grid grid-cols-[68px_1fr_1fr] gap-2 text-center">
                  <div className="flex items-end justify-end pr-1 text-[10.5px] font-semibold text-[var(--color-text-muted)]">
                    Actual ↓
                  </div>
                  <div className="rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] px-1.5 py-1 text-[11px] font-bold text-[var(--color-text)]">
                    Pred {thresholdResult.scenario.positiveLabel}
                  </div>
                  <div className="rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] px-1.5 py-1 text-[11px] font-bold text-[var(--color-text)]">
                    Pred {thresholdResult.scenario.negativeLabel}
                  </div>
                </div>

                {(
                  [
                    {
                      rowIdx: 0,
                      rowLabel: thresholdResult.scenario.positiveLabel,
                      rowTotal: thresholdResult.metrics.actualPositives,
                      cells: [
                        {
                          colIdx: 0,
                          code: 'TP',
                          fullTerm: 'True Positive',
                          plain: `Caught`,
                          count: thresholdResult.tp,
                          barColor: 'bg-[var(--color-domain-4)]',
                          baseBg: 'bg-[var(--color-domain-4)]/12 border-[var(--color-domain-4)]/40',
                          tipBody: `Really ${thresholdResult.scenario.positiveLabel.toLowerCase()}, and the model correctly caught it.`,
                        },
                        {
                          colIdx: 1,
                          code: 'FN',
                          fullTerm: 'False Negative',
                          plain: `Missed`,
                          count: thresholdResult.fn,
                          barColor: 'bg-[var(--color-domain-5)]',
                          baseBg: 'bg-[var(--color-domain-5)]/12 border-[var(--color-domain-5)]/40',
                          tipBody: `Really ${thresholdResult.scenario.positiveLabel.toLowerCase()}, but missed (Type II error).`,
                        },
                      ],
                    },
                    {
                      rowIdx: 1,
                      rowLabel: thresholdResult.scenario.negativeLabel,
                      rowTotal: thresholdResult.metrics.actualNegatives,
                      cells: [
                        {
                          colIdx: 0,
                          code: 'FP',
                          fullTerm: 'False Positive',
                          plain: 'False Alarm',
                          count: thresholdResult.fp,
                          barColor: 'bg-[var(--color-domain-6)]',
                          baseBg: 'bg-[var(--color-domain-6)]/12 border-[var(--color-domain-6)]/40',
                          tipBody: `Really ${thresholdResult.scenario.negativeLabel.toLowerCase()}, but wrongly flagged (Type I error).`,
                        },
                        {
                          colIdx: 1,
                          code: 'TN',
                          fullTerm: 'True Negative',
                          plain: 'Cleared',
                          count: thresholdResult.tn,
                          barColor: 'bg-[var(--color-domain-3)]',
                          baseBg: 'bg-[var(--color-domain-3)]/12 border-[var(--color-domain-3)]/40',
                          tipBody: `Really ${thresholdResult.scenario.negativeLabel.toLowerCase()}, and rightly cleared.`,
                        },
                      ],
                    },
                  ] as const
                ).map((row) => (
                  <div
                    key={row.rowIdx}
                    className="mt-2 grid grid-cols-[68px_1fr_1fr] items-stretch gap-2"
                  >
                    <div className="flex flex-col items-end justify-center pr-1 text-right">
                      <span className="text-[11px] font-bold leading-tight text-[var(--color-text)]">
                        {row.rowLabel}
                      </span>
                      <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                        n={row.rowTotal}
                      </span>
                    </div>

                    {row.cells.map((cell) => {
                      const role = getDisplayCellRole(activeSpotlight, row.rowIdx, cell.colIdx, 'rows');
                      const rowShare =
                        row.rowTotal > 0 ? Math.min(100, (cell.count / row.rowTotal) * 100) : 0;

                      return (
                        <div
                          key={cell.code}
                          className={`relative flex min-h-[112px] flex-col justify-between rounded-[var(--radius-lg)] border p-2.5 sm:p-3 ${cell.baseBg} ${spotlightRingClass(role)} ${transitionMotionClass}`}
                        >
                          <div className="flex items-start justify-between gap-1">
                            <span className="rounded bg-[var(--color-bg)]/85 px-1.5 py-0.5 font-mono text-[11px] font-bold text-[var(--color-text)]">
                              {cell.code} · {cell.plain}
                            </span>
                            <div className="flex shrink-0 items-center gap-1">
                              {role === 'num' && (
                                <span className="rounded-full bg-[var(--color-domain-4)] px-1.5 py-0.5 font-mono text-[9px] font-bold leading-none text-white">
                                  TOP
                                </span>
                              )}
                              {role === 'den' && (
                                <span className="rounded-full bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[9px] font-bold leading-none text-white">
                                  +BOT
                                </span>
                              )}
                              <InfoTip
                                title={`${cell.fullTerm} (${cell.code})`}
                                body={cell.tipBody}
                                example={`Count: ${cell.count} of ${row.rowTotal} (${Math.round(rowShare)}% of row).`}
                              />
                            </div>
                          </div>

                          <div className="my-1">
                            <div className="font-mono text-2xl font-bold leading-none tabular-nums text-[var(--color-text)]">
                              {cell.count}
                            </div>
                            <div className="mt-1 text-[11px] font-medium text-[var(--color-text-muted)]">
                              {cell.fullTerm}
                            </div>
                          </div>

                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                            <div
                              className={`h-full rounded-full ${cell.barColor}`}
                              style={{ width: `${round2(rowShare)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ))}
              </div>

              <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
                {activeSpotlight ? (
                  <div>
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                      <span className="inline-flex items-center gap-1 font-mono text-[10px] font-bold text-[var(--color-domain-4)]">
                        <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" />
                        TOP (Numerator)
                      </span>
                      <span className="inline-flex items-center gap-1 font-mono text-[10px] font-bold text-[var(--color-accent-text)]">
                        <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" />
                        +BOT (Denominator)
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-[var(--color-text)]">
                      {activeSpotlight.plainEnglish}
                    </p>
                  </div>
                ) : (
                  <span>
                    <strong className="text-[var(--color-text)]">See the formula live:</strong> hover or click any score card below to light up its boxes (<strong className="text-[var(--color-domain-4)]">green = TOP</strong>, <strong className="text-[var(--color-accent-text)]">purple = +BOT</strong>).
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* 5 Core Scores + Collapsible 12 Diagnostic & Statistical Metrics */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]/50 p-4">
            {renderBinaryMetricSection(
              thresholdResult.metrics,
              thresholdResult.scenario.positiveLabel,
              thresholdResult.scenario.negativeLabel,
            )}
          </div>

          {/* Synced Dual ROC & PR Curves with Best F1 & Best Youden's J Markers */}
          <DualRocPrCurves
            heading="ROC Curve vs Precision-Recall Curve Across Every Cutoff"
            subtitle={`The purple dot uses your exact 2x2 matrix rates at ${cutoffPct}% cutoff. Click either optimal cutoff chip to snap there.`}
            rocCurve={thresholdResult.rocCurve}
            prCurve={thresholdResult.prCurve}
            rocAuc={thresholdResult.rocAuc}
            prAuc={thresholdResult.prAuc}
            prevalence={thresholdResult.scenario.prevalence}
            activeRocPoint={thresholdResult.activeRocPoint}
            activePrPoint={thresholdResult.activePrPoint}
            bestF1Marker={thresholdResult.bestF1Marker}
            bestYoudenMarker={thresholdResult.bestYoudenMarker}
            formatThreshold={(t) => `${Math.round(t * 100)}%`}
            onSelectThreshold={(t) => updateState((prev) => ({ ...prev, threshold: round2(t) }))}
            showImbalancedCallout={thresholdResult.scenario.prevalence <= 0.1}
            actualNegatives={thresholdResult.metrics.actualNegatives}
          />
        </div>
      )}
    </section>
  );
}
