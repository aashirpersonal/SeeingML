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
  THRESHOLD_SCENARIOS,
  computeBinaryMetrics,
  computeMultiClassMetrics,
  computeThresholdScenario,
  formatPct,
  formatScore,
  generateSklearnSnippet,
  getScenarioPreset,
  parseMatrixInput,
  parsePlaygroundFromSearch,
  round2,
  serializePlaygroundToQuery,
  type BinaryMetricKey,
  type BinaryMetrics,
  type MatrixSize,
  type MultiClassMetrics,
  type PlaygroundMode,
  type PlaygroundState,
  type ScenarioId,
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
      // Fallback for environments without native Popover API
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
        // Use React state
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
  ta.setSelectionRange(0, text.length);
  try {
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

  const defs: Record<
    BinaryMetricKey,
    { label: string; plain: string; num: string[]; den: string[] }
  > = {
    precision: {
      label: 'Precision',
      plain: `Out of ${metrics.predictedPositives} flagged cases (${metrics.tp} caught + ${metrics.fp} false alarms), ${metrics.tp} were real ${posLow} = ${formatPct(metrics.precision)}.`,
      num: ['0,0'],
      den: ['1,0'],
    },
    recall: {
      label: 'Recall',
      plain: `Out of ${metrics.actualPositives} real ${posLow} cases (${metrics.tp} caught + ${metrics.fn} missed), your model caught ${metrics.tp} = ${formatPct(metrics.recall)}.`,
      num: ['0,0'],
      den: ['0,1'],
    },
    f1: {
      label: 'F1-Score',
      plain: `Harmonic balance of Precision (${formatPct(metrics.precision)}) and Recall (${formatPct(metrics.recall)}): compares ${metrics.tp} caught against ${metrics.fp} false alarms and ${metrics.fn} missed = ${formatScore(metrics.f1)}.`,
      num: ['0,0'],
      den: ['1,0', '0,1'],
    },
    f05: {
      label: 'F0.5-Score',
      plain: `Precision-heavy F-score (penalizes the ${metrics.fp} false alarms more than the ${metrics.fn} misses) = ${formatScore(metrics.f05)}.`,
      num: ['0,0'],
      den: ['1,0', '0,1'],
    },
    f2: {
      label: 'F2-Score',
      plain: `Recall-heavy F-score (penalizes the ${metrics.fn} missed ${posLow} cases more than the ${metrics.fp} false alarms) = ${formatScore(metrics.f2)}.`,
      num: ['0,0'],
      den: ['1,0', '0,1'],
    },
    accuracy: {
      label: 'Accuracy',
      plain: `Out of all ${metrics.total} items, ${metrics.tp + metrics.tn} (${metrics.tp} caught + ${metrics.tn} cleared) were classified rightly = ${formatPct(metrics.accuracy)}.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
    balancedAccuracy: {
      label: 'Balanced Accuracy',
      plain: `Average of Recall (${formatPct(metrics.recall)}) and Specificity (${formatPct(metrics.specificity)}), giving ${posLow} and ${negLow} equal weight = ${formatPct(metrics.balancedAccuracy)}.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
    specificity: {
      label: 'Specificity (TNR)',
      plain: `Out of ${metrics.actualNegatives} truly ${negLow} items (${metrics.tn} cleared + ${metrics.fp} false alarms), ${metrics.tn} were safely cleared = ${formatPct(metrics.specificity)}.`,
      num: ['1,1'],
      den: ['1,0'],
    },
    fpr: {
      label: 'False Positive Rate (FPR)',
      plain: `Out of ${metrics.actualNegatives} truly ${negLow} items, ${metrics.fp} triggered false alarms = ${formatPct(metrics.fpr)}.`,
      num: ['1,0'],
      den: ['1,1'],
    },
    fnr: {
      label: 'False Negative Rate (FNR)',
      plain: `Out of ${metrics.actualPositives} real ${posLow} cases, ${metrics.fn} slipped past undetected = ${formatPct(metrics.fnr)}.`,
      num: ['0,1'],
      den: ['0,0'],
    },
    npv: {
      label: 'Negative Predictive Value (NPV)',
      plain: `Out of ${metrics.predictedNegatives} items cleared as ${negLow} (${metrics.tn} truly safe + ${metrics.fn} missed), ${metrics.tn} were truly safe = ${formatPct(metrics.npv)}.`,
      num: ['1,1'],
      den: ['0,1'],
    },
    mcc: {
      label: 'Matthews Correlation (MCC)',
      plain: `Single correlation score (-1 to +1) using all 4 boxes simultaneously (TP=${metrics.tp}, TN=${metrics.tn}, FP=${metrics.fp}, FN=${metrics.fn}) = ${formatScore(metrics.mcc)}.`,
      num: ['0,0', '1,1'],
      den: ['1,0', '0,1'],
    },
    kappa: {
      label: "Cohen's Kappa",
      plain: `Measures how much better your model agrees with reality than random chance alone = ${formatScore(metrics.kappa)}.`,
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
      plainEnglish: `Out of ${multi.total} total examples, ${multi.correct} landed on the green diagonal (correct predictions) = ${formatPct(multi.accuracy)}.`,
      formulaSummary: `${multi.correct} / ${multi.total}`,
      numeratorCoords: num,
      denominatorCoords: den,
    };
  }

  const cls = multi.perClass[classIdx];
  const num = new Set<string>([`${classIdx},${classIdx}`]);
  const den = new Set<string>();

  if (kind === 'precision') {
    for (let r = 0; r < size; r++) {
      if (r !== classIdx) den.add(`${r},${classIdx}`);
    }
    return {
      id: `mc:p:${classIdx}`,
      label: `${cls.label} Precision`,
      plainEnglish: `Out of ${cls.predicted} times the model predicted "${cls.label}" (its entire column), ${cls.tp} were really "${cls.label}" = ${formatPct(cls.precision)}.`,
      formulaSummary: cls.precisionFormula,
      numeratorCoords: num,
      denominatorCoords: den,
    };
  }

  if (kind === 'recall') {
    for (let c = 0; c < size; c++) {
      if (c !== classIdx) den.add(`${classIdx},${c}`);
    }
    return {
      id: `mc:r:${classIdx}`,
      label: `${cls.label} Recall`,
      plainEnglish: `Out of ${cls.support} actual "${cls.label}" examples (its entire row), the model caught ${cls.tp} = ${formatPct(cls.recall)}.`,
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
    plainEnglish: `Harmonic balance for "${cls.label}": compares ${cls.tp} correct hits against ${cls.fp} column false alarms and ${cls.fn} row misses = ${formatScore(cls.f1)}.`,
    formulaSummary: cls.f1Formula,
    numeratorCoords: num,
    denominatorCoords: den,
  };
}

function getCellRole(
  spotlight: MatrixSpotlight | null,
  row: number,
  col: number,
): CellHighlightRole {
  if (!spotlight) return 'normal';
  const key = `${row},${col}`;
  if (spotlight.numeratorCoords.has(key)) return 'num';
  if (spotlight.denominatorCoords.has(key)) return 'den';
  return 'dim';
}

function buildMatrixCoachVerdict(
  size: MatrixSize,
  matrix: readonly (readonly number[])[],
  labels: readonly string[],
  multi: MultiClassMetrics,
  binary: BinaryMetrics | null,
): { tone: 'warning' | 'good' | 'info'; headline: string; detail: string } {
  if (multi.total === 0) {
    return {
      tone: 'info',
      headline: 'Empty Matrix',
      detail: 'Type counts into any box below or click a sample preset to see instant Precision, Recall, F1, and MCC.',
    };
  }

  if (size === 2 && binary) {
    if (binary.prevalence <= 0.12 && binary.accuracy >= 0.9 && binary.f1 <= 0.4) {
      return {
        tone: 'warning',
        headline: 'Accuracy Paradox Detected',
        detail: `Overall Accuracy looks great at ${formatPct(binary.accuracy)}, yet the rare ${labels[0]} class only catches ${formatPct(binary.recall)} of real cases (F1 = ${binary.f1.toFixed(2)}, MCC = ${binary.mcc.toFixed(2)}).`,
      };
    }
    if (binary.f1 >= 0.85 && binary.mcc >= 0.7) {
      return {
        tone: 'good',
        headline: 'Strong Binary Balance',
        detail: `Both Precision (${formatPct(binary.precision)}) and Recall (${formatPct(binary.recall)}) are strong for ${labels[0]} (F1 = ${binary.f1.toFixed(2)}, MCC = ${binary.mcc.toFixed(2)}).`,
      };
    }
    const bias =
      binary.precision > binary.recall + 0.12
        ? `Your model is cautious: ${formatPct(binary.precision)} of its ${labels[0]} alerts are right, but it misses ${binary.fn} real ${labels[0]} cases (Recall = ${formatPct(binary.recall)}).`
        : binary.recall > binary.precision + 0.12
          ? `Your model catches ${formatPct(binary.recall)} of ${labels[0]} cases, but triggers ${binary.fp} false alarms (Precision = ${formatPct(binary.precision)}).`
          : `Precision (${formatPct(binary.precision)}) and Recall (${formatPct(binary.recall)}) are nicely balanced (F1 = ${binary.f1.toFixed(2)}, MCC = ${binary.mcc.toFixed(2)}).`;
    return {
      tone: 'info',
      headline: 'Plain-English Summary',
      detail: bias,
    };
  }

  let worstCount = 0;
  let worstActual = 0;
  let worstPred = 1;
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (r !== c && (matrix[r]?.[c] ?? 0) > worstCount) {
        worstCount = matrix[r][c];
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
      detail: `Weighted F1 (${multi.weightedF1.toFixed(3)}) looks higher than Macro F1 (${multi.macroF1.toFixed(3)}) because larger classes mask weaker performance on "${weakest.label}" (F1 = ${weakest.f1.toFixed(2)}).`,
    };
  }

  if (worstCount > 0) {
    return {
      tone: multi.macroF1 >= 0.85 ? 'good' : 'info',
      headline: `Biggest Mix-Up: ${labels[worstActual]} mistaken for ${labels[worstPred]}`,
      detail: `Overall Accuracy is ${formatPct(multi.accuracy)} (Macro F1 = ${multi.macroF1.toFixed(3)}, MCC = ${multi.mcc.toFixed(3)}). Most common mistake: ${worstCount} actual "${labels[worstActual]}" items predicted as "${labels[worstPred]}".`,
    };
  }

  return {
    tone: 'good',
    headline: 'Perfect Predictions Across All Classes',
    detail: `Every single item (${multi.correct} of ${multi.total}) landed on the main diagonal (Accuracy = 100.0%, Macro F1 = 1.000, MCC = 1.000).`,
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

function exportConfusionSlidePng(
  mode: PlaygroundMode,
  thresholdResult: ThresholdScenarioResult,
  matrixSize: MatrixSize,
  matrix: readonly (readonly number[])[],
  labels: readonly string[],
  multiMetrics: MultiClassMetrics,
  binaryMetrics: BinaryMetrics | null,
): boolean {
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

  const badgeText =
    mode === 'threshold'
      ? `${thresholdResult.scenario.shortLabel.toUpperCase()} · CUTOFF ${Math.round(thresholdResult.threshold * 100)}%`
      : `CONFUSION MATRIX · ${matrixSize}x${matrixSize} CLASSIFIER`;
  ctx.font = '600 13px "JetBrains Mono", monospace';
  const badgeW = ctx.measureText(badgeText).width + 32;
  drawRoundedRect(ctx, width - 56 - badgeW, 42, badgeW, 34, 17);
  ctx.fillStyle = palette.surface;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = palette.muted;
  ctx.fillText(badgeText, width - 56 - badgeW + 16, 64);

  const titleText =
    mode === 'threshold'
      ? `${thresholdResult.scenario.name}: Confusion Matrix & ROC-AUC`
      : `${matrixSize}x${matrixSize} Classification Performance Summary`;
  ctx.font = '700 34px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.text;
  ctx.fillText(titleText, 56, 128);

  const activeMatrix: readonly (readonly number[])[] =
    mode === 'threshold'
      ? [
          [thresholdResult.tp, thresholdResult.fn],
          [thresholdResult.fp, thresholdResult.tn],
        ]
      : matrix;
  const activeLabels: readonly string[] =
    mode === 'threshold'
      ? [thresholdResult.scenario.positiveLabel, thresholdResult.scenario.negativeLabel]
      : labels;
  const dim = activeMatrix.length;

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
  ctx.fillText('ROWS = ACTUAL TRUTH · COLUMNS = MODEL PREDICTION', matCardX + 24, matCardY + 32);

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
    const lbl = (activeLabels[c] ?? `C${c + 1}`).slice(0, 11);
    const tw = ctx.measureText(lbl).width;
    ctx.fillText(lbl, gridX + c * (cellW + cellGap) + (cellW - tw) / 2, gridY - 10);
  }

  const binCodes = [
    ['TP', 'FN'],
    ['FP', 'TN'],
  ];
  for (let r = 0; r < dim; r++) {
    const rLbl = (activeLabels[r] ?? `C${r + 1}`).slice(0, 11);
    ctx.font = '600 13px Inter, system-ui, sans-serif';
    ctx.fillStyle = palette.muted;
    ctx.fillText(rLbl, matCardX + 24, gridY + r * (cellH + cellGap) + cellH / 2 + 5);

    for (let c = 0; c < dim; c++) {
      const val = activeMatrix[r]?.[c] ?? 0;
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

  const kpis: { label: string; value: string; sub: string; color: string }[] =
    mode === 'threshold'
      ? [
          {
            label: 'ACCURACY',
            value: formatPct(thresholdResult.metrics.accuracy),
            sub: thresholdResult.metrics.formulas.accuracy.substituted,
            color: palette.accent,
          },
          {
            label: 'F1-SCORE',
            value: formatScore(thresholdResult.metrics.f1),
            sub: `Peak F1 at ${Math.round(thresholdResult.optimalF1Threshold * 100)}% cutoff`,
            color: palette.good,
          },
          {
            label: 'PRECISION',
            value: thresholdResult.metrics.zeroDenominators.precision
              ? '0.0% (0/0)'
              : formatPct(thresholdResult.metrics.precision),
            sub: thresholdResult.metrics.formulas.precision.substituted,
            color: palette.teal,
          },
          {
            label: 'RECALL',
            value: formatPct(thresholdResult.metrics.recall),
            sub: thresholdResult.metrics.formulas.recall.substituted,
            color: palette.amber,
          },
          {
            label: 'ROC-AUC',
            value: formatScore(thresholdResult.rocAuc),
            sub: `Quality d' = ${thresholdResult.skill.toFixed(2)}`,
            color: palette.accent,
          },
          {
            label: 'PR-AUC',
            value: formatScore(thresholdResult.prAuc),
            sub: `Baseline = ${formatPct(thresholdResult.scenario.prevalence)}`,
            color: palette.good,
          },
        ]
      : matrixSize === 2 && binaryMetrics
        ? [
            {
              label: 'ACCURACY',
              value: formatPct(binaryMetrics.accuracy),
              sub: binaryMetrics.formulas.accuracy.substituted,
              color: palette.accent,
            },
            {
              label: 'F1-SCORE',
              value: formatScore(binaryMetrics.f1),
              sub: binaryMetrics.formulas.f1.substituted,
              color: palette.good,
            },
            {
              label: 'PRECISION',
              value: formatPct(binaryMetrics.precision),
              sub: binaryMetrics.formulas.precision.substituted,
              color: palette.teal,
            },
            {
              label: 'RECALL',
              value: formatPct(binaryMetrics.recall),
              sub: binaryMetrics.formulas.recall.substituted,
              color: palette.amber,
            },
            {
              label: 'SPECIFICITY',
              value: formatPct(binaryMetrics.specificity),
              sub: binaryMetrics.formulas.specificity.substituted,
              color: palette.teal,
            },
            {
              label: 'MCC',
              value: formatScore(binaryMetrics.mcc),
              sub: `Kappa = ${formatScore(binaryMetrics.kappa)}`,
              color: palette.accent,
            },
          ]
        : [
            {
              label: 'ACCURACY',
              value: formatPct(multiMetrics.accuracy),
              sub: `${multiMetrics.correct} / ${multiMetrics.total} correct`,
              color: palette.accent,
            },
            {
              label: 'MACRO F1',
              value: formatScore(multiMetrics.macroF1),
              sub: `P ${formatPct(multiMetrics.macroPrecision)} · R ${formatPct(multiMetrics.macroRecall)}`,
              color: palette.good,
            },
            {
              label: 'WEIGHTED F1',
              value: formatScore(multiMetrics.weightedF1),
              sub: 'Weighted by class support',
              color: palette.teal,
            },
            {
              label: 'MICRO F1',
              value: formatScore(multiMetrics.microF1),
              sub: 'Global TP / (TP + FP)',
              color: palette.amber,
            },
            {
              label: 'BALANCED ACC',
              value: formatPct(multiMetrics.balancedAccuracy),
              sub: 'Mean per-class Recall',
              color: palette.good,
            },
            {
              label: 'MCC',
              value: formatScore(multiMetrics.mcc),
              sub: `Kappa = ${formatScore(multiMetrics.kappa)}`,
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

    ctx.font = '700 28px "JetBrains Mono", monospace';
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
  ctx.fillText('Interactive Confusion Matrix, F1 & ROC-AUC Playground', 56, 594);

  const urlStr = 'seeingml.com/tools/confusion-matrix-calculator';
  ctx.font = '600 15px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.accent;
  const urlW = ctx.measureText(urlStr).width;
  ctx.fillText(urlStr, width - 56 - urlW, 594);

  const dataUrl = canvas.toDataURL('image/png');
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download =
    mode === 'threshold'
      ? `seeingml-confusion-matrix-${thresholdResult.scenario.id}-t${Math.round(thresholdResult.threshold * 100)}.png`
      : `seeingml-confusion-matrix-${matrixSize}x${matrixSize}.png`;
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

  // Progressive disclosure: hide 8 advanced statistical metrics until requested
  const [showAdvancedMetrics, setShowAdvancedMetrics] = useState(false);

  // Hover-to-Spotlight state (hover previews, click pins for touch/keyboard inspection)
  const [hoveredSpotlight, setHoveredSpotlight] = useState<MatrixSpotlight | null>(null);
  const [pinnedSpotlight, setPinnedSpotlight] = useState<MatrixSpotlight | null>(null);
  const activeSpotlight = hoveredSpotlight ?? pinnedSpotlight;

  // Draggable gate interaction state
  const [isDraggingGate, setIsDraggingGate] = useState(false);
  const [isGateFocused, setIsGateFocused] = useState(false);
  const distSvgRef = useRef<SVGSVGElement | null>(null);

  // Paste Python / CSV panel state (Mode B)
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteRaw, setPasteRaw] = useState('');
  const [pasteError, setPasteError] = useState('');

  // Toolbar action feedback states
  const [pythonStatus, setPythonStatus] = useState('');
  const [pythonState, setPythonState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [shareStatus, setShareStatus] = useState('');
  const [shareState, setShareState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [exportStatus, setExportStatus] = useState('');

  const pythonTimerRef = useRef<number | null>(null);
  const shareTimerRef = useRef<number | null>(null);
  const exportTimerRef = useRef<number | null>(null);

  const thresholdSliderId = useId();
  const skillSliderId = useId();
  const distClipId = useId();
  const rocClipId = useId();
  const prClipId = useId();
  const pasteTextareaId = useId();
  const pasteErrorId = useId();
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

  const thresholdResult = useMemo(
    () => computeThresholdScenario(state.presetId, state.threshold, state.skill),
    [state.presetId, state.threshold, state.skill],
  );

  const multiMetrics = useMemo(
    () => computeMultiClassMetrics(state.matrix, state.labels),
    [state.matrix, state.labels],
  );

  const directBinaryMetrics = useMemo(() => {
    if (state.matrixSize !== 2) return null;
    const tp = state.matrix[0]?.[0] ?? 0;
    const fn = state.matrix[0]?.[1] ?? 0;
    const fp = state.matrix[1]?.[0] ?? 0;
    const tn = state.matrix[1]?.[1] ?? 0;
    return computeBinaryMetrics(tp, fp, fn, tn);
  }, [state.matrixSize, state.matrix]);

  const activeCoachVerdict = useMemo(() => {
    if (state.mode === 'threshold') return thresholdResult.coachVerdict;
    return buildMatrixCoachVerdict(
      state.matrixSize,
      state.matrix,
      state.labels,
      multiMetrics,
      directBinaryMetrics,
    );
  }, [
    state.mode,
    thresholdResult.coachVerdict,
    state.matrixSize,
    state.matrix,
    state.labels,
    multiMetrics,
    directBinaryMetrics,
  ]);

  const handleModeSwitch = useCallback(
    (mode: PlaygroundMode) => {
      setHoveredSpotlight(null);
      setPinnedSpotlight(null);
      updateState((prev) => ({ ...prev, mode }));
    },
    [updateState],
  );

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

  // Distribution SVG geometry (sized cleanly to sit beside the 2x2 matrix above the fold)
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

  const handleGatePointerDown = useCallback(
    (e: ReactPointerEvent<SVGGElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      setIsDraggingGate(true);
      const nextT = clientXToThreshold(e.clientX);
      updateState((prev) => ({ ...prev, threshold: nextT }));
    },
    [clientXToThreshold, updateState],
  );

  const handleGatePointerMove = useCallback(
    (e: ReactPointerEvent<SVGGElement>) => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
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
      const nextT = clientXToThreshold(e.clientX);
      updateState((prev) => ({ ...prev, threshold: nextT }));
    },
    [clientXToThreshold, updateState],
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

  // Dual ROC & PR curve geometry
  const CURVE_W = 340;
  const CURVE_H = 228;
  const CURVE_PAD = { top: 22, right: 20, bottom: 40, left: 46 };
  const CURVE_PW = CURVE_W - CURVE_PAD.left - CURVE_PAD.right;
  const CURVE_PH = CURVE_H - CURVE_PAD.top - CURVE_PAD.bottom;

  const curveX = useCallback(
    (v: number) => round2(CURVE_PAD.left + Math.max(0, Math.min(1, v)) * CURVE_PW),
    [CURVE_PAD.left, CURVE_PW],
  );
  const curveY = useCallback(
    (v: number) => round2(CURVE_PAD.top + (1 - Math.max(0, Math.min(1, v))) * CURVE_PH),
    [CURVE_PAD.top, CURVE_PH],
  );

  const rocGeometry = useMemo(() => {
    const pts = thresholdResult.rocCurve;
    const stroke = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${curveX(p.fpr)} ${curveY(p.tpr)}`)
      .join(' ');
    const area = `${stroke} L ${curveX(1)} ${curveY(0)} L ${curveX(0)} ${curveY(0)} Z`;
    return {
      stroke,
      area,
      dotX: curveX(thresholdResult.activeRocPoint.fpr),
      dotY: curveY(thresholdResult.activeRocPoint.tpr),
    };
  }, [thresholdResult.rocCurve, thresholdResult.activeRocPoint, curveX, curveY]);

  const prGeometry = useMemo(() => {
    const pts = thresholdResult.prCurve;
    const stroke = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${curveX(p.recall)} ${curveY(p.precision)}`)
      .join(' ');
    const area = `${stroke} L ${curveX(1)} ${curveY(0)} L ${curveX(0)} ${curveY(0)} Z`;
    return {
      stroke,
      area,
      dotX: curveX(thresholdResult.activePrPoint.recall),
      dotY: curveY(thresholdResult.activePrPoint.precision),
      baselineY: curveY(thresholdResult.scenario.prevalence),
    };
  }, [
    thresholdResult.prCurve,
    thresholdResult.activePrPoint,
    thresholdResult.scenario.prevalence,
    curveX,
    curveY,
  ]);

  // Matrix Mode handlers
  const handleMatrixSizeChange = useCallback(
    (newSize: MatrixSize) => {
      setHoveredSpotlight(null);
      setPinnedSpotlight(null);
      setPasteError('');
      updateState((prev) => ({
        ...prev,
        mode: 'matrix',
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
      updateState((prev) => ({
        ...prev,
        mode: 'matrix',
        matrixSize: preset.size,
        matrix: preset.matrix.map((row) => [...row]),
        labels: [...preset.labels],
      }));
    },
    [updateState],
  );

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
    updateState((prev) => ({
      ...prev,
      mode: 'matrix',
      matrixSize: nextSize,
      matrix: res.matrix!,
      labels:
        prev.matrixSize === nextSize
          ? prev.labels
          : DEFAULT_LABELS_BY_SIZE[nextSize],
    }));
  }, [pasteRaw, updateState]);

  // Toolbar Actions
  const handleCopyPython = useCallback(async () => {
    const activeMatrix =
      state.mode === 'threshold'
        ? [
            [thresholdResult.tp, thresholdResult.fn],
            [thresholdResult.fp, thresholdResult.tn],
          ]
        : state.matrix;
    const activeLabels =
      state.mode === 'threshold'
        ? [thresholdResult.scenario.positiveLabel, thresholdResult.scenario.negativeLabel]
        : state.labels;

    const snippet = generateSklearnSnippet(activeMatrix, activeLabels);
    const ok = await copyToClipboard(snippet);

    if (pythonTimerRef.current !== null) window.clearTimeout(pythonTimerRef.current);
    setPythonState(ok ? 'copied' : 'failed');
    setPythonStatus(announceUnique(ok ? 'Copied Python' : 'Copy failed'));
    pythonTimerRef.current = window.setTimeout(() => {
      setPythonState('idle');
      setPythonStatus('');
    }, 2200);
  }, [state.mode, state.matrix, state.labels, thresholdResult]);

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
    const ok = exportConfusionSlidePng(
      state.mode,
      thresholdResult,
      state.matrixSize,
      state.matrix,
      state.labels,
      multiMetrics,
      directBinaryMetrics,
    );
    if (exportTimerRef.current !== null) window.clearTimeout(exportTimerRef.current);
    setExportStatus(announceUnique(ok ? 'Saved PNG slide card' : 'Export unavailable'));
    exportTimerRef.current = window.setTimeout(() => {
      setExportStatus('');
    }, 2400);
  }, [
    state.mode,
    thresholdResult,
    state.matrixSize,
    state.matrix,
    state.labels,
    multiMetrics,
    directBinaryMetrics,
  ]);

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

  // Reusable Binary Metric Section (4 Core Cards + Collapsible 8 Advanced Cards, ALL with InfoTips!)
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
      shortQuestion: string;
      display: string;
      accentClass: string;
      tipTitle: string;
      tipBody: string;
      tipExample: string;
    }[] = [
      {
        key: 'precision',
        name: 'Precision',
        shortQuestion: `When flagged as ${posLow}, how often right?`,
        display: formatPct(metrics.precision),
        accentClass: 'text-[var(--color-domain-3)]',
        tipTitle: 'Precision (Positive Predictive Value)',
        tipBody: `Answers: "When the AI rings the alarm, can I trust it?" High Precision means very few false alarms. Crucial for spam filters and customer blocks.`,
        tipExample: `Right now: ${metrics.tp} real ${posLow} out of ${metrics.predictedPositives} flagged = ${formatPct(metrics.precision)}.`,
      },
      {
        key: 'recall',
        name: 'Recall',
        shortQuestion: `Of all real ${posLow}, how many caught?`,
        display: formatPct(metrics.recall),
        accentClass: 'text-[var(--color-domain-5)]',
        tipTitle: 'Recall (Sensitivity / True Positive Rate)',
        tipBody: `Answers: "Out of every real ${posLow} case that existed, how many did we catch?" Crucial when missing a case is dangerous (cancer screening, fraud).`,
        tipExample: `Right now: caught ${metrics.tp} of ${metrics.actualPositives} real ${posLow} cases = ${formatPct(metrics.recall)}.`,
      },
      {
        key: 'f1',
        name: 'F1-Score',
        shortQuestion: 'Balance between Precision & Recall',
        display: formatScore(metrics.f1),
        accentClass: 'text-[var(--color-domain-4)]',
        tipTitle: 'F1-Score (Harmonic Mean)',
        tipBody: `Combines Precision and Recall into one score from 0 to 1. Unlike a normal average, if EITHER Precision or Recall crashes near zero, F1 drops sharply too.`,
        tipExample: `Right now: Precision (${formatPct(metrics.precision)}) and Recall (${formatPct(metrics.recall)}) combine to F1 = ${formatScore(metrics.f1)}.`,
      },
      {
        key: 'accuracy',
        name: 'Accuracy',
        shortQuestion: `Total right out of ${metrics.total.toLocaleString()} items`,
        display: formatPct(metrics.accuracy),
        accentClass: 'text-[var(--color-accent-text)]',
        tipTitle: 'Overall Accuracy',
        tipBody: `Percentage of all predictions that were right. Helpful when classes are balanced (50/50), but misleading when one class is rare (the 99% Accuracy Trap).`,
        tipExample: `Right now: ${metrics.tp + metrics.tn} right out of ${metrics.total} total = ${formatPct(metrics.accuracy)}.`,
      },
    ];

    const advancedCards: {
      key: BinaryMetricKey;
      name: string;
      acronym: string;
      display: string;
      tipTitle: string;
      tipBody: string;
      tipExample: string;
    }[] = [
      {
        key: 'specificity',
        name: 'Specificity',
        acronym: 'TNR',
        display: formatPct(metrics.specificity),
        tipTitle: 'Specificity (True Negative Rate · TNR)',
        tipBody: `Of all truly ${negLow} items, what share did the model safely clear without triggering a false alarm? The negative-class mirror of Recall.`,
        tipExample: `Right now: ${metrics.tn} cleared out of ${metrics.actualNegatives} truly ${negLow} = ${formatPct(metrics.specificity)}.`,
      },
      {
        key: 'fpr',
        name: 'False Alarm Rate',
        acronym: 'FPR',
        display: formatPct(metrics.fpr),
        tipTitle: 'False Positive Rate (FPR)',
        tipBody: `Of all truly ${negLow} items, what percentage triggered a false alarm? Also forms the horizontal X-axis of the ROC curve.`,
        tipExample: `Right now: ${metrics.fp} false alarms out of ${metrics.actualNegatives} truly ${negLow} = ${formatPct(metrics.fpr)}.`,
      },
      {
        key: 'mcc',
        name: 'Matthews Corr.',
        acronym: 'MCC',
        display: formatScore(metrics.mcc),
        tipTitle: 'Matthews Correlation Coefficient (MCC)',
        tipBody: `Ranges from -1 (always wrong) through 0 (random guessing) to +1 (perfect). Uses all 4 boxes simultaneously, so it cannot be tricked by rare classes.`,
        tipExample: `Right now: MCC = ${formatScore(metrics.mcc)} across TP=${metrics.tp}, FP=${metrics.fp}, FN=${metrics.fn}, TN=${metrics.tn}.`,
      },
      {
        key: 'balancedAccuracy',
        name: 'Balanced Acc.',
        acronym: 'BalAcc',
        display: formatPct(metrics.balancedAccuracy),
        tipTitle: 'Balanced Accuracy',
        tipBody: `Simple average of Recall (positive hit rate) and Specificity (negative clearance rate). Fixes the 99% accuracy illusion on rare-event datasets.`,
        tipExample: `Right now: (${formatPct(metrics.recall)} + ${formatPct(metrics.specificity)}) / 2 = ${formatPct(metrics.balancedAccuracy)}.`,
      },
      {
        key: 'f05',
        name: 'Precision-Heavy F',
        acronym: 'F0.5',
        display: formatScore(metrics.f05),
        tipTitle: 'F0.5-Score (Precision-Weighted)',
        tipBody: `A variant of F1 that cares twice as much about avoiding false alarms (Precision) as catching every case (Recall). Popular for spam filters.`,
        tipExample: `Right now: F0.5 = ${formatScore(metrics.f05)} (vs F1 = ${formatScore(metrics.f1)}).`,
      },
      {
        key: 'f2',
        name: 'Recall-Heavy F',
        acronym: 'F2',
        display: formatScore(metrics.f2),
        tipTitle: 'F2-Score (Recall-Weighted)',
        tipBody: `A variant of F1 that cares twice as much about catching real cases (Recall) as avoiding false alarms. Popular for medical screening.`,
        tipExample: `Right now: F2 = ${formatScore(metrics.f2)} (vs F1 = ${formatScore(metrics.f1)}).`,
      },
      {
        key: 'npv',
        name: 'Cleared Trust',
        acronym: 'NPV',
        display: formatPct(metrics.npv),
        tipTitle: 'Negative Predictive Value (NPV)',
        tipBody: `When the model clears an item as "${negLabel}", how often is it genuinely ${negLow}? The mirror image of Precision for the negative side.`,
        tipExample: `Right now: ${metrics.tn} truly ${negLow} out of ${metrics.predictedNegatives} cleared = ${formatPct(metrics.npv)}.`,
      },
      {
        key: 'kappa',
        name: "Cohen's Kappa",
        acronym: 'κ',
        display: formatScore(metrics.kappa),
        tipTitle: "Cohen's Kappa (Chance-Adjusted Agreement)",
        tipBody: `Measures how much better your model matches reality compared to random guessing with the same class proportions (0 = pure chance, 1 = perfect).`,
        tipExample: `Right now: Kappa = ${formatScore(metrics.kappa)}.`,
      },
    ];

    return (
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <h2 className="text-base font-bold text-[var(--color-text)]">
              The 4 Essential Scores
            </h2>
            <span className="hidden text-xs text-[var(--color-text-subtle)] sm:inline">
              · Hover or click any card to light up the matrix boxes it uses, or tap <strong>i</strong> for plain English
            </span>
          </div>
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

        {/* 4 Core Hero Metric Cards (sibling button + InfoTip so buttons are NEVER nested) */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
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
                {/* Sibling InfoTip positioned cleanly in top-right */}
                <div className="absolute right-2.5 top-2.5 z-10">
                  <InfoTip
                    title={card.tipTitle}
                    body={card.tipBody}
                    example={card.tipExample}
                    formula={`${formula.symbolic} = ${formula.substituted}`}
                  />
                </div>

                {/* Main spotlight trigger button */}
                <button
                  type="button"
                  aria-pressed={isPinned}
                  onMouseEnter={() => setHoveredSpotlight(spot)}
                  onMouseLeave={() => setHoveredSpotlight(null)}
                  onFocus={() => setHoveredSpotlight(spot)}
                  onBlur={() => setHoveredSpotlight(null)}
                  onClick={() => togglePinSpotlight(spot)}
                  className="flex h-full w-full cursor-pointer flex-col justify-between rounded-[var(--radius-lg)] p-3.5 pr-10 text-left focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  <div>
                    <span className="text-xs font-bold text-[var(--color-text)]">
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
                    <span className="mt-1 block text-[11px] leading-snug text-[var(--color-text-muted)]">
                      {card.shortQuestion}
                    </span>
                  </div>

                  <div className="mt-2.5 border-t border-[var(--color-border-subtle)] pt-2 font-mono text-[11px] text-[var(--color-text-subtle)]">
                    = <span className="font-semibold text-[var(--color-text)]">{formula.substituted}</span>
                  </div>
                </button>
              </div>
            );
          })}
        </div>

        {/* Progressive Disclosure Toggle for 8 Advanced Statistical Metrics */}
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
                ? 'Hide 8 advanced statistical metrics'
                : 'Show 8 advanced metrics (Specificity, FPR, MCC, NPV, F0.5, F2, Kappa)'}
            </span>
          </button>

          {showAdvancedMetrics && (
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {advancedCards.map((card) => {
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
                      className="flex min-h-[66px] w-full cursor-pointer flex-col justify-between rounded-[var(--radius-md)] px-3 py-2.5 pr-9 text-left focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      <div className="flex items-center gap-1.5">
                        <span className="text-xs font-semibold text-[var(--color-text)]">
                          {card.name}
                        </span>
                        <span className="rounded bg-[var(--color-bg-elevated)] px-1 py-0.5 font-mono text-[9.5px] font-semibold text-[var(--color-text-subtle)]">
                          {card.acronym}
                        </span>
                      </div>
                      <div className="mt-1 flex items-baseline gap-1.5">
                        <span className="font-mono text-base font-bold tabular-nums text-[var(--color-text)]">
                          {card.display}
                        </span>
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

  const verdictStyle =
    activeCoachVerdict.tone === 'warning'
      ? 'border-l-[var(--color-domain-5)] bg-[var(--color-warning-subtle)]'
      : activeCoachVerdict.tone === 'good'
        ? 'border-l-[var(--color-domain-4)] bg-[var(--color-tip-subtle)]'
        : 'border-l-[var(--color-accent)] bg-[var(--color-bg-elevated)]';

  const verdictBadgeColor =
    activeCoachVerdict.tone === 'warning'
      ? 'text-[var(--color-domain-5)]'
      : activeCoachVerdict.tone === 'good'
        ? 'text-[var(--color-domain-4)]'
        : 'text-[var(--color-accent-text)]';

  const transitionMotionClass = prefersReducedMotion ? '' : 'transition-all duration-150';
  const cutoffPct = Math.round(state.threshold * 100);
  const bestF1Pct = Math.round(thresholdResult.optimalF1Threshold * 100);

  return (
    <section
      aria-label="Interactive Confusion Matrix, F1 and ROC-AUC Playground"
      className="rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-6"
    >
      {/* TOP BAR: Intent-First Mode Switcher + Secondary Utility Actions */}
      <div className="flex flex-col gap-3 border-b border-[var(--color-border-subtle)] pb-4 lg:flex-row lg:items-center lg:justify-between">
        <div
          className="inline-flex w-full rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-1 sm:w-auto"
          role="group"
          aria-label="Choose how to use this tool"
        >
          {(
            [
              { id: 'threshold', label: 'Explore Visually (Cutoffs & Curves)' },
              { id: 'matrix', label: 'Enter Your Own Matrix (2x2 / 3x3 / 4x4)' },
            ] as const
          ).map((tab) => {
            const active = state.mode === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                aria-pressed={active}
                onClick={() => handleModeSwitch(tab.id)}
                className={`min-h-[38px] flex-1 cursor-pointer rounded-[var(--radius-md)] px-3.5 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] sm:flex-initial ${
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

        {/* Utility Toolbar */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="copy-control">
            <button
              type="button"
              onClick={handleCopyPython}
              data-copied={pythonState === 'copied' ? '' : undefined}
              data-failed={pythonState === 'failed' ? '' : undefined}
              className="copy-button inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {pythonState === 'copied' ? (
                <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <path d="M3 8.5l3 3 7-7" stroke="var(--color-domain-4)" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              ) : (
                <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <rect x="5" y="5" width="8" height="8" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
                  <path d="M3 10.5V3.5A1.5 1.5 0 0 1 4.5 2h7" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
                </svg>
              )}
              <span>{pythonState === 'copied' ? 'Copied Python' : 'Copy Python'}</span>
            </button>
            <span className="sr-only" role="status">
              {pythonStatus}
            </span>
          </span>

          <span className="copy-control">
            <button
              type="button"
              onClick={handleExportPng}
              className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M8 2.5v7.5m0 0L5.25 7.25M8 10l2.75-2.75M2.5 12.5h11" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span>Save PNG</span>
            </button>
            <span className="sr-only" role="status">
              {exportStatus}
            </span>
          </span>

          <span className="copy-control">
            <button
              type="button"
              onClick={handleCopyShareLink}
              data-copied={shareState === 'copied' ? '' : undefined}
              data-failed={shareState === 'failed' ? '' : undefined}
              className="copy-button inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M6.5 9.5l3-3M5.5 11.5l-1 1a2.12 2.12 0 0 1-3-3l1-1m8-3l1-1a2.12 2.12 0 1 1 3 3l-1 1" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
              </svg>
              <span>{shareState === 'copied' ? 'Copied Link' : 'Share'}</span>
            </button>
            <span className="sr-only" role="status">
              {shareStatus}
            </span>
          </span>

          {!embedMode && (
            <EmbedButton
              embedId="confusion-matrix-calculator"
              title="Confusion Matrix, F1 & ROC-AUC Playground"
              canonicalUrl="https://seeingml.com/tools/confusion-matrix-calculator/"
              compactHeight={760}
              standardHeight={940}
              tallHeight={1120}
            />
          )}
        </div>
      </div>

      {/* ================================================================ */}
      {/* MODE A: EXPLORE VISUALLY (SIDE-BY-SIDE ABOVE THE FOLD)           */}
      {/* ================================================================ */}
      {state.mode === 'threshold' && (
        <div className="mt-4 flex flex-col gap-5">
          {/* Guided Story Strip: Pick a Real-World Example + 3 Guided "Try This" Experiments */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 sm:p-4">
            <div className="flex flex-col gap-3">
              {/* Row 1: Real-world story selector */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Choose a real-world example">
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

                {/* 3 Guided 1-Click Experiments */}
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

              {/* Row 2: Friendly 1-sentence start prompt */}
              <p className="border-t border-[var(--color-border-subtle)] pt-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-text)]">What to do:</strong>{' '}
                {thresholdResult.scenario.summary}{' '}
                <span className="text-[var(--color-text)]">
                  Drag the purple <strong>Cutoff</strong> line left or right below (or tap one of the 3 experiments above)
                </span>{' '}
                and watch the 4 confusion matrix boxes on the right update in real time.
              </p>
            </div>
          </div>

          {/* SIDE-BY-SIDE LIVE STAGE: Bell Curves (Left) + Live 2x2 Matrix (Right) visible together! */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* LEFT STAGE: Draggable Cutoff Curve + Sliders + Live Plain-English Coach */}
            <div className="flex flex-col justify-between gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5 sm:p-4 lg:col-span-7">
              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-bold text-[var(--color-text)]">
                      Slide the Alarm Cutoff
                    </h2>
                    <InfoTip
                      title="How to read these two curves"
                      body="The AI scores every item from 0% (looks totally safe) to 100% (looks very suspicious). The blue-teal hill shows genuinely safe items; the amber hill shows genuine positive cases. Because the two hills overlap, every cutoff trades false alarms against missed cases."
                      example={`Right now: anything scoring ${cutoffPct}% or higher gets flagged as ${thresholdResult.scenario.positiveLabel}.`}
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-[11px]">
                    <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                      <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
                      Really {thresholdResult.scenario.negativeLabel} ({thresholdResult.metrics.actualNegatives})
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                      <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
                      Really {thresholdResult.scenario.positiveLabel} ({thresholdResult.metrics.actualPositives})
                    </span>
                  </div>
                </div>

                {/* Score Distribution SVG */}
                <div className="w-full overflow-hidden">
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

                    {/* Plain-English Side Prediction Labels */}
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

                    {/* 4 Exact Shaded Outcome Zones */}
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

                    {/* Plain-English Region Callouts */}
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
                            Cleared: {thresholdResult.tn}
                          </text>
                        </g>
                      )}
                      {state.threshold <= 0.84 && (
                        <g>
                          <rect
                            x={DIST_PAD.left + DIST_PLOT_W - 92}
                            y={DIST_BASE_Y - 23}
                            width="84"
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
                            Caught: {thresholdResult.tp}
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
                          Missed: {thresholdResult.fn}
                        </text>
                      )}
                      {state.threshold <= 0.75 && (
                        <text
                          x={Math.min(DIST_PAD.left + DIST_PLOT_W - 104, distPaths.gateX + 10)}
                          y={DIST_PAD.top + 17}
                          textAnchor="start"
                          fill="var(--color-domain-6)"
                        >
                          False Alarms: {thresholdResult.fp}
                        </text>
                      )}
                    </g>

                    {/* X-Axis */}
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
                      AI Suspicion Score (0% = Looks Safe, 100% = Looks Positive)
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

                {/* Dual Compact Sliders directly below curve */}
                <div className="mt-2 grid grid-cols-1 gap-3 border-t border-[var(--color-border-subtle)] pt-3 sm:grid-cols-2">
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="inline-flex items-center gap-1.5">
                        <label htmlFor={thresholdSliderId} className="font-semibold text-[var(--color-text)]">
                          Alarm Cutoff
                        </label>
                        <InfoTip
                          title="Decision Threshold (Cutoff τ)"
                          body="The minimum suspicion score needed for the AI to flag an item. Lowering it catches more real cases (higher Recall) but triggers more false alarms (lower Precision)."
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
                      aria-valuetext={`Alarm cutoff ${cutoffPct} percent`}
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
                          title="Model Quality (Class Separation d')"
                          body="Controls how cleanly the underlying AI separates real positives from negatives. Moving this right pulls the two hills apart, making every threshold easier and lifting ROC-AUC."
                          example={`Current separation: d' = ${state.skill.toFixed(2)}σ (ROC-AUC = ${thresholdResult.rocAuc.toFixed(3)}).`}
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
                      aria-valuetext={`Model quality ${skillQualityLabel(state.skill)}, separation ${state.skill.toFixed(2)}`}
                      onChange={(e) => {
                        const nextSkill = round2(Number(e.target.value) / 100);
                        updateState((prev) => ({ ...prev, skill: nextSkill }));
                      }}
                      className="vdb-range h-6 w-full"
                    />
                  </div>
                </div>
              </div>

              {/* Live Plain-English Coach Verdict directly beneath sliders */}
              <div
                id={coachRegionId}
                aria-live="polite"
                className={`rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] border-l-4 px-3.5 py-2.5 ${verdictStyle}`}
              >
                <div className="text-xs leading-relaxed">
                  <span className={`font-bold uppercase tracking-wider ${verdictBadgeColor}`}>
                    {activeCoachVerdict.headline}:
                  </span>{' '}
                  <span className="text-[var(--color-text)]">{activeCoachVerdict.detail}</span>
                </div>
              </div>
            </div>

            {/* RIGHT STAGE: Live 2x2 Confusion Matrix RIGHT BESIDE THE CURVE */}
            <div className="flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5 sm:p-4 lg:col-span-5">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-bold text-[var(--color-text)]">
                      Live 2x2 Confusion Matrix
                    </h2>
                    <InfoTip
                      title="What is a Confusion Matrix?"
                      body="A 2x2 scoreboard sorting all 1,000 items by what really happened (rows) vs what the AI predicted (columns). Good calls sit on the diagonal; mistakes sit off the diagonal."
                      example="Click any score card below to see exactly which boxes go in the top (numerator) and bottom (denominator)."
                    />
                  </div>
                </div>

                {/* Human Column Headers */}
                <div className="mt-3 grid grid-cols-[66px_1fr_1fr] gap-2 text-center">
                  <div className="flex items-end justify-end pr-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    Reality ↓
                  </div>
                  <div className="rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] px-1.5 py-1 text-[11px] font-semibold text-[var(--color-text-muted)]">
                    AI Flagged
                  </div>
                  <div className="rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] px-1.5 py-1 text-[11px] font-semibold text-[var(--color-text-muted)]">
                    AI Cleared
                  </div>
                </div>

                {/* 4 Tactile Quadrant Boxes (Plain English FIRST + InfoTip on every term!) */}
                {(
                  [
                    {
                      rowIdx: 0,
                      rowLabel: `Really ${thresholdResult.scenario.positiveLabel}`,
                      rowTotal: thresholdResult.metrics.actualPositives,
                      cells: [
                        {
                          colIdx: 0,
                          code: 'TP',
                          fullTerm: 'True Positive',
                          plain: `Caught ${thresholdResult.scenario.positiveLabel}`,
                          count: thresholdResult.tp,
                          barColor: 'bg-[var(--color-domain-4)]',
                          codeColor: 'text-[var(--color-domain-4)]',
                          baseBg: 'bg-[var(--color-domain-4)]/10 border-[var(--color-domain-4)]/35',
                          tipBody: `It really was ${thresholdResult.scenario.positiveLabel.toLowerCase()}, and the AI correctly flagged it. Good catch!`,
                        },
                        {
                          colIdx: 1,
                          code: 'FN',
                          fullTerm: 'False Negative',
                          plain: `Missed ${thresholdResult.scenario.positiveLabel}`,
                          count: thresholdResult.fn,
                          barColor: 'bg-[var(--color-domain-5)]',
                          codeColor: 'text-[var(--color-domain-5)]',
                          baseBg: 'bg-[var(--color-domain-5)]/10 border-[var(--color-domain-5)]/35',
                          tipBody: `It really was ${thresholdResult.scenario.positiveLabel.toLowerCase()}, but the AI missed it and cleared it. Also called a Type II error.`,
                        },
                      ],
                    },
                    {
                      rowIdx: 1,
                      rowLabel: `Really ${thresholdResult.scenario.negativeLabel}`,
                      rowTotal: thresholdResult.metrics.actualNegatives,
                      cells: [
                        {
                          colIdx: 0,
                          code: 'FP',
                          fullTerm: 'False Positive',
                          plain: 'False Alarm',
                          count: thresholdResult.fp,
                          barColor: 'bg-[var(--color-domain-6)]',
                          codeColor: 'text-[var(--color-domain-6)]',
                          baseBg: 'bg-[var(--color-domain-6)]/10 border-[var(--color-domain-6)]/35',
                          tipBody: `It was actually ${thresholdResult.scenario.negativeLabel.toLowerCase()}, but the AI wrongly flagged it. Also called a Type I error.`,
                        },
                        {
                          colIdx: 1,
                          code: 'TN',
                          fullTerm: 'True Negative',
                          plain: 'Safely Cleared',
                          count: thresholdResult.tn,
                          barColor: 'bg-[var(--color-domain-3)]',
                          codeColor: 'text-[var(--color-domain-3)]',
                          baseBg: 'bg-[var(--color-domain-3)]/10 border-[var(--color-domain-3)]/35',
                          tipBody: `It really was ${thresholdResult.scenario.negativeLabel.toLowerCase()}, and the AI correctly let it pass.`,
                        },
                      ],
                    },
                  ] as const
                ).map((row) => (
                  <div
                    key={row.rowIdx}
                    className="mt-2 grid grid-cols-[66px_1fr_1fr] items-stretch gap-2"
                  >
                    <div className="flex flex-col items-end justify-center pr-1 text-right">
                      <span className="text-[11px] font-semibold leading-tight text-[var(--color-text)]">
                        {row.rowLabel}
                      </span>
                      <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                        {row.rowTotal}
                      </span>
                    </div>

                    {row.cells.map((cell) => {
                      const role = getCellRole(activeSpotlight, row.rowIdx, cell.colIdx);
                      const rowShare =
                        row.rowTotal > 0 ? Math.min(100, (cell.count / row.rowTotal) * 100) : 0;

                      return (
                        <div
                          key={cell.code}
                          className={`relative flex min-h-[112px] flex-col justify-between rounded-[var(--radius-lg)] border p-2.5 sm:p-3 ${cell.baseBg} ${spotlightRingClass(role)} ${transitionMotionClass}`}
                        >
                          {/* Top row: Plain-English Outcome + InfoTip or Spotlight badge */}
                          <div className="flex items-start justify-between gap-1">
                            <span className={`text-[11px] font-bold leading-tight ${cell.codeColor}`}>
                              {cell.plain}
                            </span>
                            <div className="flex shrink-0 items-center gap-1">
                              {role === 'num' && (
                                <span className="rounded-full bg-[var(--color-domain-4)] px-1.5 py-0.5 font-mono text-[8.5px] font-bold uppercase leading-none text-white">
                                  TOP
                                </span>
                              )}
                              {role === 'den' && (
                                <span className="rounded-full bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[8.5px] font-bold uppercase leading-none text-white">
                                  +BOT
                                </span>
                              )}
                              <InfoTip
                                title={`${cell.plain} (${cell.fullTerm} · ${cell.code})`}
                                body={cell.tipBody}
                                example={`Current count: ${cell.count} out of ${row.rowTotal} (${Math.round(rowShare)}% of this row).`}
                              />
                            </div>
                          </div>

                          {/* Center: Big Tabular Count + Technical Name */}
                          <div className="my-1">
                            <div className="font-mono text-2xl font-bold leading-none tabular-nums text-[var(--color-text)]">
                              {cell.count}
                            </div>
                            <div className="mt-1 font-mono text-[10px] text-[var(--color-text-subtle)]">
                              {cell.fullTerm} ({cell.code})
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

              {/* Plain-English Live Spotlight Sentence directly below the 2x2 matrix */}
              <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2.5 text-[11.5px] leading-relaxed text-[var(--color-text-muted)]">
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
                    <p className="mt-1 text-[11.5px] text-[var(--color-text)]">
                      {activeSpotlight.plainEnglish}
                    </p>
                  </div>
                ) : (
                  <span>
                    <strong className="text-[var(--color-text)]">See how the math works:</strong> hover or click any score card below to light up which boxes it divides (<strong className="text-[var(--color-domain-4)]">green = top</strong>, <strong className="text-[var(--color-accent-text)]">purple = bottom</strong>).
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* STRIP 3: The 4 Essential Scores + Expandable 8 Advanced Metrics */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]/50 p-4">
            {renderBinaryMetricSection(
              thresholdResult.metrics,
              thresholdResult.scenario.positiveLabel,
              thresholdResult.scenario.negativeLabel,
            )}
          </div>

          {/* STRIP 4: Synced ROC & Precision-Recall Curves (Plain-English Guided) */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <h2 className="text-base font-bold text-[var(--color-text)]">
                    How Good Is This Model Across Every Cutoff?
                  </h2>
                  <InfoTip
                    title="Why look at ROC and Precision-Recall curves?"
                    body="A confusion matrix only tests ONE cutoff (like 56%). These two curves trace every possible cutoff from 100% down to 0%, so you can judge overall model quality independently of one setting."
                    example={`The glowing dot shows where your current ${cutoffPct}% cutoff sits on both curves.`}
                  />
                </div>
                <p className="mt-0.5 text-xs text-[var(--color-text-subtle)]">
                  The glowing dot tracks your current <strong>{cutoffPct}% cutoff</strong> as you drag the line above.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                <span className="rounded-full border border-[var(--color-accent)]/50 bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-bold text-[var(--color-accent-text)]">
                  ROC-AUC {thresholdResult.rocAuc.toFixed(3)}
                </span>
                <span className="rounded-full border border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/15 px-2.5 py-0.5 font-bold text-[var(--color-domain-4)]">
                  PR-AUC {thresholdResult.prAuc.toFixed(3)}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {/* ROC Curve */}
              <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
                <div className="mb-1 flex items-center justify-between gap-2 text-xs">
                  <span className="inline-flex items-center gap-1.5 font-bold text-[var(--color-text)]">
                    <span>ROC Curve (Overall Ranking)</span>
                    <InfoTip
                      title="ROC Curve & ROC-AUC"
                      body="Plots Caught Rate (Recall) vs False Alarm Rate (FPR) across every cutoff. Curves hugging the top-left corner are stronger. 0.50 = random coin flip; 1.00 = perfect."
                      example={`ROC-AUC = ${thresholdResult.rocAuc.toFixed(3)} means: if you pick one random positive and one random negative, the model ranks the positive higher ${formatPct(thresholdResult.rocAuc)} of the time.`}
                    />
                  </span>
                  <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                    FPR {thresholdResult.activeRocPoint.fpr.toFixed(2)} · TPR {thresholdResult.activeRocPoint.tpr.toFixed(2)}
                  </span>
                </div>

                <svg
                  viewBox={`0 0 ${CURVE_W} ${CURVE_H}`}
                  className="h-auto w-full"
                  role="img"
                  aria-label={`ROC curve with area under curve ${thresholdResult.rocAuc.toFixed(3)}. Active cutoff at false positive rate ${thresholdResult.activeRocPoint.fpr.toFixed(2)} and true positive rate ${thresholdResult.activeRocPoint.tpr.toFixed(2)}.`}
                >
                  <defs>
                    <clipPath id={rocClipId}>
                      <rect x={CURVE_PAD.left} y={CURVE_PAD.top} width={CURVE_PW} height={CURVE_PH} />
                    </clipPath>
                  </defs>

                  <rect
                    x={CURVE_PAD.left}
                    y={CURVE_PAD.top}
                    width={CURVE_PW}
                    height={CURVE_PH}
                    fill="var(--color-bg)"
                    stroke="var(--color-border)"
                    strokeWidth="1"
                  />

                  {[0.25, 0.5, 0.75].map((t) => (
                    <g key={t}>
                      <line
                        x1={curveX(t)}
                        y1={CURVE_PAD.top}
                        x2={curveX(t)}
                        y2={CURVE_PAD.top + CURVE_PH}
                        stroke="var(--color-border-subtle)"
                        strokeWidth="0.9"
                        strokeDasharray="2 3"
                      />
                      <line
                        x1={CURVE_PAD.left}
                        y1={curveY(t)}
                        x2={CURVE_PAD.left + CURVE_PW}
                        y2={curveY(t)}
                        stroke="var(--color-border-subtle)"
                        strokeWidth="0.9"
                        strokeDasharray="2 3"
                      />
                    </g>
                  ))}

                  <line
                    x1={curveX(0)}
                    y1={curveY(0)}
                    x2={curveX(1)}
                    y2={curveY(1)}
                    stroke="var(--color-text-subtle)"
                    strokeWidth="1.2"
                    strokeDasharray="4 4"
                    opacity="0.7"
                  />
                  <text
                    x={curveX(0.56)}
                    y={curveY(0.42)}
                    fill="var(--color-text-subtle)"
                    fontFamily="var(--font-mono)"
                    fontSize="9"
                  >
                    Coin Flip (0.50)
                  </text>

                  <g clipPath={`url(#${rocClipId})`}>
                    <path d={rocGeometry.area} fill="var(--color-accent)" opacity="0.16" />
                    <path
                      d={rocGeometry.stroke}
                      fill="none"
                      stroke="var(--color-accent)"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                    />
                  </g>

                  <line
                    x1={rocGeometry.dotX}
                    y1={rocGeometry.dotY}
                    x2={rocGeometry.dotX}
                    y2={curveY(0)}
                    stroke="var(--color-accent)"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                    opacity="0.75"
                  />
                  <line
                    x1={CURVE_PAD.left}
                    y1={rocGeometry.dotY}
                    x2={rocGeometry.dotX}
                    y2={rocGeometry.dotY}
                    stroke="var(--color-accent)"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                    opacity="0.75"
                  />
                  <circle cx={rocGeometry.dotX} cy={rocGeometry.dotY} r="9" fill="var(--color-accent)" opacity="0.25" />
                  <circle
                    cx={rocGeometry.dotX}
                    cy={rocGeometry.dotY}
                    r="4.5"
                    fill="var(--color-accent)"
                    stroke="var(--color-bg)"
                    strokeWidth="1.8"
                  />

                  {[0, 0.5, 1].map((tick) => (
                    <g key={tick} fontFamily="var(--font-mono)" fontSize="9.5" fill="var(--color-text-subtle)">
                      <text x={curveX(tick)} y={CURVE_H - 22} textAnchor="middle">
                        {tick.toFixed(1)}
                      </text>
                      <text x={CURVE_PAD.left - 8} y={curveY(tick) + 3} textAnchor="end">
                        {tick.toFixed(1)}
                      </text>
                    </g>
                  ))}
                  <text
                    x={CURVE_PAD.left + CURVE_PW / 2}
                    y={CURVE_H - 6}
                    textAnchor="middle"
                    fill="var(--color-text-muted)"
                    fontSize="10"
                    fontWeight="600"
                  >
                    False Alarm Rate (FPR)
                  </text>
                  <text
                    x={14}
                    y={CURVE_PAD.top + CURVE_PH / 2}
                    textAnchor="middle"
                    fill="var(--color-text-muted)"
                    fontSize="10"
                    fontWeight="600"
                    transform={`rotate(-90 14 ${CURVE_PAD.top + CURVE_PH / 2})`}
                  >
                    Caught Rate (Recall)
                  </text>
                </svg>
              </div>

              {/* Precision-Recall Curve */}
              <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
                <div className="mb-1 flex items-center justify-between gap-2 text-xs">
                  <span className="inline-flex items-center gap-1.5 font-bold text-[var(--color-text)]">
                    <span>Precision-Recall Curve (Rare-Event Truth)</span>
                    <InfoTip
                      title="Precision-Recall Curve & PR-AUC"
                      body="Plots Alert Quality (Precision) vs Caught Rate (Recall). Curves hugging the top-right corner are stronger. Always check this curve when positives are rare (like 1% fraud)."
                      example={`Orange dashed line = ${formatPct(thresholdResult.scenario.prevalence, 0)} random baseline. Current PR-AUC = ${thresholdResult.prAuc.toFixed(3)}.`}
                    />
                  </span>
                  <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                    Rec {thresholdResult.activePrPoint.recall.toFixed(2)} · Prec {thresholdResult.activePrPoint.precision.toFixed(2)}
                  </span>
                </div>

                <svg
                  viewBox={`0 0 ${CURVE_W} ${CURVE_H}`}
                  className="h-auto w-full"
                  role="img"
                  aria-label={`Precision-Recall curve with area under curve ${thresholdResult.prAuc.toFixed(3)} against baseline ${formatPct(thresholdResult.scenario.prevalence)}.`}
                >
                  <defs>
                    <clipPath id={prClipId}>
                      <rect x={CURVE_PAD.left} y={CURVE_PAD.top} width={CURVE_PW} height={CURVE_PH} />
                    </clipPath>
                  </defs>

                  <rect
                    x={CURVE_PAD.left}
                    y={CURVE_PAD.top}
                    width={CURVE_PW}
                    height={CURVE_PH}
                    fill="var(--color-bg)"
                    stroke="var(--color-border)"
                    strokeWidth="1"
                  />

                  {[0.25, 0.5, 0.75].map((t) => (
                    <g key={t}>
                      <line
                        x1={curveX(t)}
                        y1={CURVE_PAD.top}
                        x2={curveX(t)}
                        y2={CURVE_PAD.top + CURVE_PH}
                        stroke="var(--color-border-subtle)"
                        strokeWidth="0.9"
                        strokeDasharray="2 3"
                      />
                      <line
                        x1={CURVE_PAD.left}
                        y1={curveY(t)}
                        x2={CURVE_PAD.left + CURVE_PW}
                        y2={curveY(t)}
                        stroke="var(--color-border-subtle)"
                        strokeWidth="0.9"
                        strokeDasharray="2 3"
                      />
                    </g>
                  ))}

                  <line
                    x1={CURVE_PAD.left}
                    y1={prGeometry.baselineY}
                    x2={CURVE_PAD.left + CURVE_PW}
                    y2={prGeometry.baselineY}
                    stroke="var(--color-domain-5)"
                    strokeWidth="1.3"
                    strokeDasharray="4 3"
                    opacity="0.9"
                  />
                  <text
                    x={CURVE_PAD.left + CURVE_PW - 6}
                    y={Math.max(CURVE_PAD.top + 14, prGeometry.baselineY - 6)}
                    textAnchor="end"
                    fill="var(--color-domain-5)"
                    fontFamily="var(--font-mono)"
                    fontSize="9"
                    fontWeight="600"
                  >
                    Baseline ({formatPct(thresholdResult.scenario.prevalence, 0)})
                  </text>

                  <g clipPath={`url(#${prClipId})`}>
                    <path d={prGeometry.area} fill="var(--color-domain-4)" opacity="0.16" />
                    <path
                      d={prGeometry.stroke}
                      fill="none"
                      stroke="var(--color-domain-4)"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                    />
                  </g>

                  <line
                    x1={prGeometry.dotX}
                    y1={prGeometry.dotY}
                    x2={prGeometry.dotX}
                    y2={curveY(0)}
                    stroke="var(--color-domain-4)"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                    opacity="0.75"
                  />
                  <line
                    x1={CURVE_PAD.left}
                    y1={prGeometry.dotY}
                    x2={prGeometry.dotX}
                    y2={prGeometry.dotY}
                    stroke="var(--color-domain-4)"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                    opacity="0.75"
                  />
                  <circle cx={prGeometry.dotX} cy={prGeometry.dotY} r="9" fill="var(--color-domain-4)" opacity="0.25" />
                  <circle
                    cx={prGeometry.dotX}
                    cy={prGeometry.dotY}
                    r="4.5"
                    fill="var(--color-domain-4)"
                    stroke="var(--color-bg)"
                    strokeWidth="1.8"
                  />

                  {[0, 0.5, 1].map((tick) => (
                    <g key={tick} fontFamily="var(--font-mono)" fontSize="9.5" fill="var(--color-text-subtle)">
                      <text x={curveX(tick)} y={CURVE_H - 22} textAnchor="middle">
                        {tick.toFixed(1)}
                      </text>
                      <text x={CURVE_PAD.left - 8} y={curveY(tick) + 3} textAnchor="end">
                        {tick.toFixed(1)}
                      </text>
                    </g>
                  ))}
                  <text
                    x={CURVE_PAD.left + CURVE_PW / 2}
                    y={CURVE_H - 6}
                    textAnchor="middle"
                    fill="var(--color-text-muted)"
                    fontSize="10"
                    fontWeight="600"
                  >
                    Caught Rate (Recall)
                  </text>
                  <text
                    x={14}
                    y={CURVE_PAD.top + CURVE_PH / 2}
                    textAnchor="middle"
                    fill="var(--color-text-muted)"
                    fontSize="10"
                    fontWeight="600"
                    transform={`rotate(-90 14 ${CURVE_PAD.top + CURVE_PH / 2})`}
                  >
                    Alert Trust (Precision)
                  </text>
                </svg>
              </div>
            </div>

            {thresholdResult.scenario.prevalence <= 0.1 && (
              <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/40 bg-[var(--color-warning-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-domain-5)]">
                  Why ROC-AUC ({thresholdResult.rocAuc.toFixed(2)}) looks rosy while PR-AUC ({thresholdResult.prAuc.toFixed(2)}) looks strict:
                </strong>{' '}
                Because {thresholdResult.metrics.actualNegatives} out of 1,000 items are safe, even dozens of false alarms look tiny as a percentage of {thresholdResult.metrics.actualNegatives}. The Precision-Recall curve ignores safe items completely and reveals how noisy your alerts actually feel!
              </div>
            )}
          </div>
        </div>
      )}

      {/* ================================================================ */}
      {/* MODE B: ENTER YOUR OWN MATRIX (2x2, 3x3 & 4x4 MULTI-CLASS)       */}
      {/* ================================================================ */}
      {state.mode === 'matrix' && (
        <div className="mt-4 flex flex-col gap-5">
          {/* Plain-English Live Coach Verdict */}
          <div
            id={coachRegionId}
            aria-live="polite"
            className={`rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] border-l-4 px-4 py-3 ${verdictStyle}`}
          >
            <div className="text-xs leading-relaxed">
              <span className={`font-bold uppercase tracking-wider ${verdictBadgeColor}`}>
                {activeCoachVerdict.headline}:
              </span>{' '}
              <span className="text-[var(--color-text)]">{activeCoachVerdict.detail}</span>
            </div>
          </div>

          {/* Matrix Controls: Size + Presets + Paste Python/CSV */}
          <div className="flex flex-col gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 sm:p-4">
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div
                className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5"
                role="group"
                aria-label="Confusion matrix dimensions"
              >
                {(
                  [
                    { size: 2, label: '2x2 Binary' },
                    { size: 3, label: '3x3 Multi-Class' },
                    { size: 4, label: '4x4 Multi-Class' },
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

              <button
                type="button"
                aria-expanded={pasteOpen}
                onClick={() => {
                  setPasteOpen((o) => !o);
                  setPasteError('');
                }}
                className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <path d="M5.5 3.5H4A1.5 1.5 0 0 0 2.5 5v8A1.5 1.5 0 0 0 4 14.5h8a1.5 1.5 0 0 0 1.5-1.5V5A1.5 1.5 0 0 0 12 3.5h-1.5M5.5 2h5v2.5h-5V2z" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" />
                </svg>
                <span>Paste Python / CSV</span>
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-1.5 border-t border-[var(--color-border-subtle)] pt-3">
              <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Try a sample:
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
                  Paste Python / NumPy array, CSV, or space-separated rows (2x2, 3x3, or 4x4)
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

          {/* Editable Heatmap Matrix */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <h2 className="text-base font-bold text-[var(--color-text)]">
                    Type Your {state.matrixSize}x{state.matrixSize} Counts
                  </h2>
                  <InfoTip
                    title="How to enter your numbers"
                    body="Each row is the real ground-truth label; each column is what your model predicted. Green boxes along the diagonal are correct predictions; red boxes off the diagonal are mix-ups."
                    example="You can also rename any class label on the left and the matching column header updates automatically."
                  />
                </div>
                <p className="text-xs text-[var(--color-text-subtle)]">
                  Click any box to edit its count, or rename class labels along the left.
                </p>
              </div>
              {pinnedSpotlight && (
                <button
                  type="button"
                  onClick={() => {
                    setPinnedSpotlight(null);
                    setHoveredSpotlight(null);
                  }}
                  className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
                >
                  Clear highlight
                </button>
              )}
            </div>

            <div className="overflow-x-auto pb-1">
              <div
                className="grid gap-2"
                style={{
                  minWidth: state.matrixSize === 4 ? '540px' : state.matrixSize === 3 ? '430px' : '320px',
                  gridTemplateColumns: `minmax(94px, 126px) repeat(${state.matrixSize}, minmax(78px, 1fr)) 66px`,
                }}
              >
                <div className="flex items-end justify-end pr-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Reality ↓ / AI →
                </div>
                {Array.from({ length: state.matrixSize }, (_, c) => (
                  <div
                    key={`col-${c}`}
                    className="truncate rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] px-2 py-1.5 text-center text-xs font-semibold text-[var(--color-text-muted)]"
                    title={`Predicted ${state.labels[c] || `Class ${c + 1}`}`}
                  >
                    Pred: {state.labels[c]?.trim() || `Class ${c + 1}`}
                  </div>
                ))}
                <div className="flex items-center justify-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  <span>Total</span>
                </div>

                {(() => {
                  let maxCell = 1;
                  for (let r = 0; r < state.matrixSize; r++) {
                    for (let c = 0; c < state.matrixSize; c++) {
                      const v = state.matrix[r]?.[c] ?? 0;
                      if (v > maxCell) maxCell = v;
                    }
                  }
                  const binCellMeta = [
                    [
                      { tag: 'Caught · TP', full: 'True Positive (TP)', desc: 'Actually class 1 and predicted class 1.' },
                      { tag: 'Missed · FN', full: 'False Negative (FN)', desc: 'Actually class 1, but model predicted class 2.' },
                    ],
                    [
                      { tag: 'False Alarm · FP', full: 'False Positive (FP)', desc: 'Actually class 2, but model wrongly predicted class 1.' },
                      { tag: 'Cleared · TN', full: 'True Negative (TN)', desc: 'Actually class 2 and correctly predicted class 2.' },
                    ],
                  ];

                  return Array.from({ length: state.matrixSize }, (_, r) => {
                    const rowInfo = multiMetrics.perClass[r];
                    const rowLabel = state.labels[r] ?? `Class ${r + 1}`;
                    return (
                      <div key={`row-${r}`} className="contents">
                        <div className="flex items-center">
                          <input
                            type="text"
                            value={rowLabel}
                            onChange={(e) => handleLabelChange(r, e.target.value)}
                            aria-label={`Class ${r + 1} label`}
                            className="min-h-[42px] w-full rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-semibold text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)]"
                          />
                        </div>

                        {Array.from({ length: state.matrixSize }, (_, c) => {
                          const val = state.matrix[r]?.[c] ?? 0;
                          const isDiag = r === c;
                          const intensity = Math.min(1, val / maxCell);
                          const role = getCellRole(activeSpotlight, r, c);
                          const baseStyle = isDiag
                            ? {
                                backgroundColor: `color-mix(in srgb, var(--color-domain-4) ${Math.round(10 + intensity * 24)}%, var(--color-bg-subtle))`,
                              }
                            : {
                                backgroundColor:
                                  val > 0
                                    ? `color-mix(in srgb, var(--color-domain-6) ${Math.round(8 + intensity * 22)}%, var(--color-bg-subtle))`
                                    : 'var(--color-bg-subtle)',
                              };

                          return (
                            <div
                              key={`cell-${r}-${c}`}
                              style={baseStyle}
                              className={`relative flex flex-col items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-border)] p-1.5 ${spotlightRingClass(role)} ${transitionMotionClass}`}
                            >
                              <div className="flex w-full items-center justify-between gap-1 px-1">
                                <span
                                  className={`truncate font-mono text-[9px] font-bold ${
                                    isDiag
                                      ? 'text-[var(--color-domain-4)]'
                                      : 'text-[var(--color-text-subtle)]'
                                  }`}
                                >
                                  {state.matrixSize === 2
                                    ? binCellMeta[r][c].tag
                                    : isDiag
                                      ? 'Correct'
                                      : 'Mix-up'}
                                </span>
                                <div className="flex shrink-0 items-center gap-1">
                                  {role === 'num' && (
                                    <span className="rounded-full bg-[var(--color-domain-4)] px-1.5 py-0.5 font-mono text-[8px] font-bold leading-none text-white">
                                      TOP
                                    </span>
                                  )}
                                  {role === 'den' && (
                                    <span className="rounded-full bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[8px] font-bold leading-none text-white">
                                      +BOT
                                    </span>
                                  )}
                                  {state.matrixSize === 2 && (
                                    <InfoTip
                                      title={binCellMeta[r][c].full}
                                      body={binCellMeta[r][c].desc}
                                    />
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
                                aria-label={`Actual ${rowLabel}, Predicted ${state.labels[c] || `Class ${c + 1}`}`}
                                className="mt-0.5 min-h-[34px] w-full rounded-[var(--radius-sm)] bg-transparent text-center font-mono text-lg font-bold tabular-nums text-[var(--color-text)] focus:bg-[var(--color-bg)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-[var(--color-accent)]"
                              />
                            </div>
                          );
                        })}

                        <div className="flex items-center justify-center rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] font-mono text-xs font-semibold tabular-nums text-[var(--color-text-muted)]">
                          {rowInfo?.support ?? 0}
                        </div>
                      </div>
                    );
                  });
                })()}

                <div className="flex items-center justify-end pr-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Predicted
                </div>
                {multiMetrics.perClass.map((cls) => (
                  <div
                    key={`pred-tot-${cls.index}`}
                    className="flex items-center justify-center rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] py-1 font-mono text-xs font-semibold tabular-nums text-[var(--color-text-muted)]"
                  >
                    {cls.predicted}
                  </div>
                ))}
                <div className="flex items-center justify-center rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] py-1 font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                  {multiMetrics.total}
                </div>
              </div>
            </div>

            <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
              {activeSpotlight ? (
                <span className="text-[var(--color-text)]">{activeSpotlight.plainEnglish}</span>
              ) : (
                <span>
                  <strong className="text-[var(--color-text)]">Tip:</strong> Hover or click any Precision, Recall, or F1 button below (or Accuracy) to spotlight its exact column or row in the matrix.
                </span>
              )}
            </div>
          </div>

          {/* Summary Strip (Every metric has a plain-English InfoTip!) */}
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-7">
            {(
              [
                {
                  id: 'accuracy',
                  label: 'Accuracy',
                  value: formatPct(multiMetrics.accuracy),
                  sub: `${multiMetrics.correct}/${multiMetrics.total}`,
                  clickable: true,
                  tipTitle: 'Overall Accuracy',
                  tipBody: 'Percentage of all items that landed on the green diagonal (predicted right).',
                },
                {
                  id: 'bal-acc',
                  label: 'Balanced Acc',
                  value: formatPct(multiMetrics.balancedAccuracy),
                  sub: 'Mean Recall',
                  clickable: false,
                  tipTitle: 'Balanced Accuracy',
                  tipBody: 'Unweighted average of each class Recall, so tiny rare classes count just as much as big ones.',
                },
                {
                  id: 'macro-f1',
                  label: 'Macro F1',
                  value: formatScore(multiMetrics.macroF1),
                  sub: 'Equal classes',
                  clickable: false,
                  tipTitle: 'Macro-Averaged F1',
                  tipBody: 'Averages every class F1 equally regardless of how many examples each class has. Best when every class matters equally.',
                },
                {
                  id: 'micro-f1',
                  label: 'Micro F1',
                  value: formatScore(multiMetrics.microF1),
                  sub: 'Global pool',
                  clickable: false,
                  tipTitle: 'Micro-Averaged F1',
                  tipBody: 'Pools every True Positive, False Positive, and False Negative across all classes before dividing. Equals Accuracy for single-label tasks.',
                },
                {
                  id: 'weighted-f1',
                  label: 'Weighted F1',
                  value: formatScore(multiMetrics.weightedF1),
                  sub: 'By support',
                  clickable: false,
                  tipTitle: 'Support-Weighted F1',
                  tipBody: 'Averages per-class F1 weighted by how many real examples each class has. Larger classes influence this score more.',
                },
                {
                  id: 'mcc',
                  label: 'MCC',
                  value: formatScore(multiMetrics.mcc),
                  sub: '-1 to +1',
                  clickable: false,
                  tipTitle: 'Matthews Correlation Coefficient (MCC)',
                  tipBody: 'Multi-class Gorodkin MCC (-1 to +1, exact scikit-learn formula). Only scores high when predictions correlate well across every class.',
                },
                {
                  id: 'kappa',
                  label: "Cohen's Kappa",
                  value: formatScore(multiMetrics.kappa),
                  sub: 'Chance-adj.',
                  clickable: false,
                  tipTitle: "Cohen's Kappa",
                  tipBody: 'Measures agreement between predictions and truth after subtracting agreement you would get by random guessing.',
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
                      <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                        {card.label}
                      </span>
                      <span className="mt-1 font-mono text-lg font-bold tabular-nums text-[var(--color-text)]">
                        {card.value}
                      </span>
                      <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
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
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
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

          {/* 2x2 Detailed Binary Cards when in 2x2 mode */}
          {state.matrixSize === 2 && directBinaryMetrics && (
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]/50 p-4">
              {renderBinaryMetricSection(
                directBinaryMetrics,
                state.labels[0] || 'Positive',
                state.labels[1] || 'Negative',
              )}
            </div>
          )}

          {/* Per-Class Report Table (with InfoTips on headers + Spotlight buttons!) */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-bold text-[var(--color-text)]">
                Score Breakdown by Class
              </h3>
              <span className="text-xs text-[var(--color-text-subtle)]">
                Hover or click Precision (column), Recall (row), or F1 to spotlight matrix boxes
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[540px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--color-border)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                    <th className="py-2 pr-3">Class</th>
                    <th className="px-2 py-2">
                      <span className="inline-flex items-center gap-1">
                        <span>Precision (Col)</span>
                        <InfoTip
                          title="Per-Class Precision"
                          body="When the model predicted this class (its vertical column), what percentage was actually this class?"
                        />
                      </span>
                    </th>
                    <th className="px-2 py-2">
                      <span className="inline-flex items-center gap-1">
                        <span>Recall (Row)</span>
                        <InfoTip
                          title="Per-Class Recall"
                          body="Out of all real examples of this class (its horizontal row), what percentage did the model catch?"
                        />
                      </span>
                    </th>
                    <th className="px-2 py-2">
                      <span className="inline-flex items-center gap-1">
                        <span>F1-Score</span>
                        <InfoTip
                          title="Per-Class F1-Score"
                          body="Harmonic mean balancing Precision and Recall for this individual class."
                        />
                      </span>
                    </th>
                    <th className="px-2 py-2 text-right">Hit / False / Miss</th>
                    <th className="py-2 pl-2 text-right">
                      <span className="inline-flex items-center justify-end gap-1">
                        <span>Support</span>
                        <InfoTip
                          title="Class Support"
                          body="Total number of actual real-world examples belonging to this class in your dataset (the row total)."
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
                            <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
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
                            <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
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
                            <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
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
    </section>
  );
}
