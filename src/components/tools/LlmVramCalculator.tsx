// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { compatibleCalculatorChoices, resolveCalculatorChoice } from '@lib/utils/calculatorChoices';
import { editableArchitecture } from '@lib/utils/modelIdentity';
import { GIB } from '@lib/inference/residentMemory';
import { ToolIcon, TokenControl } from './ToolControls';
import { CalculatorComparison, CalculatorRecovery } from './CalculatorAlternatives';
import { calculatorSpeed, needsRamCheck } from '@lib/utils/calculatorAlternatives';
import './tool-workspace.css';
import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  BATCH_OPTIONS,
  CLUSTER_INTERCONNECTS,
  DEFAULT_CALCULATOR_STATE,
  GPU_PRESETS,
  KV_PRECISIONS,
  QUICK_SCENARIOS,
  RUNTIME_ENGINES,
  STRATA_KV_RESIDENT_TOKENS,
  buildContextCliffSeries,
  buildSpecCardViewModel,
  calculateVramBreakdown,
  canShareServingPrefix,
  calculatorShareRestriction,
  evaluateHardwareMatrix,
  formatContextLabel,
  getQuantFormat,
  getValidGpuCounts,
  isGpuOnlyQuant,
  isSingleNodeCpuOnly,
  readCalculatorSetup,
  round1,
  round2,
  serializeStateToQuery,
  type AttentionType,
  type CalculatorMode,
  type CalculatorState,
  type ClusterInterconnectId,
  type CustomGpuSpec,
  type CustomModelSpec,
  type GpuCategory,
  type KvPrecisionId,
  type LoraTargets,
  type OptimizerType,
  type QuantId,
  type RuntimeEngine,
  type ShardingStrategy,
  type VramBreakdown,
} from '@lib/utils/llmVramEngine';
import { calculatorPlacement } from '@lib/utils/calculatorPlacement';
import { CalculatorReceipt } from './CalculatorReceipt';
import {
  CalculatorMemorySettings,
  CalculatorHostMemory,
  focusCalculatorSection,
} from './CalculatorMemory';
import { EmbedButton } from '@components/ui/EmbedButton';
import { InfoTip } from './InfoTip';
import { sourceFormatNote } from './HfImportDialog';
import { GpuPicker, ModelPicker } from './SearchablePickers';

interface LlmVramCalculatorProps {
  embedMode?: boolean;
}

type MatrixSort = 'vram' | 'speed' | 'value';

const LORA_RANKS: readonly (8 | 16 | 32 | 64)[] = [8, 16, 32, 64];
const FEATURED_GPU_IDS: ReadonlySet<string> = new Set([
  'rtx-4060-8',
  'rtx-4090-24',
  'rtx-5090-32',
  'cpu-ram-32',
  'mac-mini-m4-pro-64',
  'm4-max-128',
  'dgx-spark-128',
  'rtx-pro-6000-96',
  'h100-80',
]);
const GPU_FILTER_CATS: readonly ('All' | GpuCategory)[] = [
  'All',
  'Consumer GPU',
  'Unified Memory',
  'CPU / System RAM',
  'Workstation',
  'Data Center',
];

let lastCopyAnnouncement = '';

function legacyCopy(text: string): boolean {
  const prev = document.activeElement as HTMLElement | null;
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.cssText = 'position:fixed;inset-block-start:0;opacity:0';
  document.body.append(ta);
  ta.select();
  try {
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    ta.remove();
    prev?.focus?.({ preventScroll: true });
  }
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

function truncateCanvasText(ctx: CanvasRenderingContext2D, text: string, maxWidth: number): string {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let out = text;
  while (out.length > 4 && ctx.measureText(`${out}…`).width > maxWidth) {
    out = out.slice(0, -1);
  }
  return `${out}…`;
}

function exportSpecCardPng(state: CalculatorState, breakdown: VramBreakdown): boolean {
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
        kv: '#0e8fa0',
        runtime: '#b86e1a',
        lora: '#a8306e',
        optim: '#7c3faa',
        good: '#1a8a5e',
        danger: '#a83030',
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
        kv: '#4aadbd',
        runtime: '#d4904a',
        lora: '#c45c99',
        optim: '#9b7fcc',
        good: '#4aaa80',
        danger: '#c45c5c',
      };

  const width = 1200;
  const height = 630;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return false;

  const vm = buildSpecCardViewModel(state, breakdown);
  const colorById: Record<string, string> = {
    weights: palette.accent,
    hot_cache: palette.lora,
    kv: palette.kv,
    gradients: palette.lora,
    optimizer: palette.optim,
    activations: palette.runtime,
    runtime: state.mode === 'inference' ? palette.runtime : palette.kv,
  };

  // Background + Top Accent Strip
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, width, height);

  const grad = ctx.createLinearGradient(0, 0, width, 0);
  grad.addColorStop(0, palette.accent);
  grad.addColorStop(0.55, palette.kv);
  grad.addColorStop(1, palette.lora);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, 8);

  // Header Row 1: Brand + Mode Badge
  ctx.font = '300 28px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.text;
  ctx.fillText('Seeing', 56, 66);
  const seeingW = ctx.measureText('Seeing').width;
  ctx.font = '700 28px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.accent;
  ctx.fillText('ML', 56 + seeingW, 66);

  ctx.font = '600 13.5px "JetBrains Mono", monospace';
  const badgeW = ctx.measureText(vm.modeBadge).width + 30;
  drawRoundedRect(ctx, width - 56 - badgeW, 38, badgeW, 34, 17);
  ctx.fillStyle = palette.surface;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = palette.muted;
  ctx.fillText(vm.modeBadge, width - 56 - badgeW + 15, 60);

  // Header Row 2: Status Badge (right) + Model Name (left, auto-fit to avoid overlap)
  const statusColor =
    breakdown.status === 'oom'
      ? palette.danger
      : breakdown.status === 'tight'
        ? palette.runtime
        : palette.good;
  ctx.font = '700 15.5px "JetBrains Mono", monospace';
  const stW = ctx.measureText(vm.statusText).width + 34;
  drawRoundedRect(ctx, width - 56 - stW, 102, stW, 38, 19);
  ctx.fillStyle = statusColor;
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.fillText(vm.statusText, width - 56 - stW + 17, 126);

  const maxModelW = width - 112 - stW - 24;
  ctx.font = '700 36px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.text;
  ctx.fillText(truncateCanvasText(ctx, vm.modelName, maxModelW), 56, 132);

  // Header Row 3: Clean Hardware + Context + Batch Line
  ctx.font = '500 18px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.muted;
  ctx.fillText(truncateCanvasText(ctx, vm.hwLine, width - 112), 56, 166);

  // Header Row 4: Self-Contained Architecture, Engine & KV/Training Metadata
  ctx.font = '500 13.5px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.subtle;
  ctx.fillText(truncateCanvasText(ctx, vm.specMetaLine, width - 112), 56, 194);

  // Main Breakdown Card
  drawRoundedRect(ctx, 56, 218, width - 112, 176, 18);
  ctx.fillStyle = palette.surface;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Breakdown Header Left
  ctx.font = '600 13.5px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.subtle;
  ctx.fillText(vm.breakdownHeader, 84, 252);

  // Breakdown Bar Geometry
  const barX = 84;
  const barY = 272;
  const barW = width - 168;
  const barH = 46;
  const tankMaxGB = Math.max(breakdown.usableGpuCapacityGB, breakdown.totalVramGB);

  // Compute bar fill pixel extent up front so we know whether free/OOM fits inside the bar or beside the total
  let fillWidthPx = 0;
  for (const seg of vm.segments) {
    if (seg.rawGB <= 0.01) continue;
    fillWidthPx += Math.max(4, (seg.rawGB / tankMaxGB) * barW);
  }
  const remainingBarPx = Math.max(0, barW - fillWidthPx);
  const freeLabel = `${vm.displayFreeGB} GB free`;
  const oomBarLabel =
    breakdown.hostMemory?.status === 'oom'
      ? 'Host RAM OOM'
      : `+${vm.displayOverflowGB || '<0.01'} GiB OOM`;
  ctx.font = '600 13.5px "JetBrains Mono", monospace';
  const freeLabelW = ctx.measureText(freeLabel).width;
  const oomLabelW = ctx.measureText(oomBarLabel).width;
  const placeFreeInsideBar =
    breakdown.status !== 'oom' &&
    vm.displayFreeGB >= 0.1 &&
    breakdown.utilizationPct <= 85 &&
    remainingBarPx >= freeLabelW + 28;
  const oomLimitX = barX + (breakdown.usableGpuCapacityGB / tankMaxGB) * barW;
  const placeOomInsideBar = breakdown.status === 'oom' && barX + barW - oomLimitX >= oomLabelW + 24;

  // Breakdown Header Right: Total / Usable + optional Per-GPU sublabel + tight-fit free / narrow OOM badge
  const totalStr = `${vm.displayTotalGB} GB / ${vm.displayUsableGB} GB`;
  let rightCursorX = width - 84;

  // If tight fit (>85% full) and free > 0, place "X.X GB free" cleanly beside Total so it NEVER clips
  if (breakdown.status !== 'oom' && vm.displayFreeGB >= 0.1 && !placeFreeInsideBar) {
    const tightFreeText = `(${freeLabel})`;
    ctx.font = '600 13.5px "JetBrains Mono", monospace';
    const tfW = ctx.measureText(tightFreeText).width;
    ctx.fillStyle = palette.good;
    ctx.fillText(tightFreeText, rightCursorX - tfW, 252);
    rightCursorX -= tfW + 14;
  } else if (breakdown.status === 'oom' && !placeOomInsideBar) {
    const narrowOomText = `(${oomBarLabel})`;
    ctx.font = '600 13.5px "JetBrains Mono", monospace';
    const noW = ctx.measureText(narrowOomText).width;
    ctx.fillStyle = palette.danger;
    ctx.fillText(narrowOomText, rightCursorX - noW, 252);
    rightCursorX -= noW + 14;
  }

  // Per-GPU pill when Qty > 1 in Training mode
  if (vm.perGpuLabel) {
    ctx.font = '600 13px "JetBrains Mono", monospace';
    const pgW = ctx.measureText(vm.perGpuLabel).width + 20;
    drawRoundedRect(ctx, rightCursorX - pgW, 233, pgW, 26, 13);
    ctx.fillStyle = palette.elevated;
    ctx.fill();
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = palette.muted;
    ctx.fillText(vm.perGpuLabel, rightCursorX - pgW + 10, 250);
    rightCursorX -= pgW + 12;
  }

  ctx.font = '700 18px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.text;
  const totalStrW = ctx.measureText(totalStr).width;
  ctx.fillText(totalStr, rightCursorX - totalStrW, 252);

  // Bar Track
  drawRoundedRect(ctx, barX, barY, barW, barH, 10);
  ctx.fillStyle = palette.elevated;
  ctx.fill();

  // Bar Segments + inline labels on wide segments
  let curX = barX;
  for (const seg of vm.segments) {
    if (seg.rawGB <= 0.01) continue;
    const rawSegW = Math.max(4, (seg.rawGB / tankMaxGB) * barW);
    const drawW = Math.min(rawSegW, Math.max(0, barX + barW - curX));
    if (drawW <= 0) break;
    ctx.fillStyle = colorById[seg.id] ?? palette.accent;
    drawRoundedRect(ctx, curX, barY, drawW, barH, 6);
    ctx.fill();

    const segInline = `${seg.label} ${seg.displayText}`;
    ctx.font = '700 13px "JetBrains Mono", monospace';
    const segInlineW = ctx.measureText(segInline).width;
    const oomPillLeft =
      breakdown.status === 'oom' && placeOomInsideBar
        ? barX + barW - (oomLabelW + 18) - 16
        : barX + barW;
    const usableSegRight = Math.min(curX + drawW, oomPillLeft);
    const usableSegW = usableSegRight - curX;

    if (usableSegW >= segInlineW + 24) {
      let labelX = curX + (usableSegW - segInlineW) / 2;
      let canDrawLabel = true;
      // Avoid drawing inline text directly across the dashed red OOM capacity marker
      if (
        breakdown.status === 'oom' &&
        oomLimitX >= labelX - 10 &&
        oomLimitX <= labelX + segInlineW + 10
      ) {
        const leftSpan = oomLimitX - 12 - curX;
        const rightSpan = usableSegRight - (oomLimitX + 12);
        if (leftSpan >= rightSpan && leftSpan >= segInlineW + 20) {
          labelX = curX + (leftSpan - segInlineW) / 2;
        } else if (rightSpan >= segInlineW + 20) {
          labelX = oomLimitX + 12 + (rightSpan - segInlineW) / 2;
        } else {
          canDrawLabel = false;
        }
      }
      if (canDrawLabel) {
        ctx.fillStyle = '#ffffff';
        ctx.fillText(segInline, labelX, barY + 28);
      }
    }
    curX += drawW;
  }

  // Right-aligned "X.X GB free" inside unused bar space when <= 85% full
  if (placeFreeInsideBar) {
    ctx.font = '600 13.5px "JetBrains Mono", monospace';
    ctx.fillStyle = palette.subtle;
    ctx.fillText(freeLabel, barX + barW - freeLabelW - 14, barY + 28);
  }

  // OOM Limit Dashed Marker + "+X.X GB OOM" badge
  if (breakdown.status === 'oom') {
    ctx.save();
    ctx.strokeStyle = palette.danger;
    ctx.lineWidth = 3;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(oomLimitX, barY - 7);
    ctx.lineTo(oomLimitX, barY + barH + 7);
    ctx.stroke();
    ctx.restore();

    if (placeOomInsideBar) {
      const pillW = oomLabelW + 18;
      const pillX = barX + barW - pillW - 8;
      drawRoundedRect(ctx, pillX, barY + 10, pillW, 26, 6);
      ctx.fillStyle = palette.danger;
      ctx.fill();
      ctx.font = '700 12.5px "JetBrains Mono", monospace';
      ctx.fillStyle = '#ffffff';
      ctx.fillText(oomBarLabel, pillX + 9, barY + 27);
    }
  }

  // Reconciled Legend Row (auto-fits 3 inference items OR 5 training items cleanly inside barW!)
  const calcLegendWidth = (fontPx: number, itemGap: number) => {
    ctx.font = `600 ${fontPx}px Inter, system-ui, sans-serif`;
    return vm.segments.reduce(
      (sum, seg, i) =>
        sum +
        18 +
        ctx.measureText(`${seg.label}: ${seg.displayText}`).width +
        (i < vm.segments.length - 1 ? itemGap : 0),
      0,
    );
  };
  let legendFontPx = 14.5;
  let legendGap = 32;
  if (calcLegendWidth(legendFontPx, legendGap) > barW) {
    legendFontPx = 13.5;
    legendGap = 22;
  }
  if (calcLegendWidth(legendFontPx, legendGap) > barW) {
    legendFontPx = 12.5;
    legendGap = 16;
  }

  let legX = 84;
  const legY = 358;
  ctx.font = `600 ${legendFontPx}px Inter, system-ui, sans-serif`;
  for (const seg of vm.segments) {
    ctx.fillStyle = colorById[seg.id] ?? palette.accent;
    ctx.beginPath();
    ctx.arc(legX + 5.5, legY - 4.5, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = palette.text;
    const lbl = `${seg.label}: ${seg.displayText}`;
    ctx.fillText(lbl, legX + 18, legY);
    legX += 18 + ctx.measureText(lbl).width + legendGap;
  }

  // 3 High-Signal KPI Cards
  const cardGap = 20;
  const cardW = (width - 112 - cardGap * 2) / 3;
  vm.kpis.forEach((kpi, idx) => {
    const cx = 56 + idx * (cardW + cardGap);
    drawRoundedRect(ctx, cx, 414, cardW, 114, 14);
    ctx.fillStyle = palette.surface;
    ctx.fill();
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.fillStyle = palette.subtle;
    ctx.fillText(kpi.label, cx + 22, 444);

    ctx.font = '700 22px Inter, system-ui, sans-serif';
    ctx.fillStyle = palette.text;
    ctx.fillText(truncateCanvasText(ctx, kpi.value, cardW - 44), cx + 22, kpi.sublabel ? 480 : 488);

    if (kpi.sublabel) {
      ctx.font = '500 12.5px "JetBrains Mono", monospace';
      ctx.fillStyle = palette.muted;
      ctx.fillText(truncateCanvasText(ctx, kpi.sublabel, cardW - 44), cx + 22, 507);
    }
  });

  // Footer
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(56, 556);
  ctx.lineTo(width - 56, 556);
  ctx.stroke();

  ctx.font = '500 15.5px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.subtle;
  ctx.fillText('Interactive LLM VRAM, KV Cache & GPU Planner', 56, 592);

  const urlText = 'seeingml.com/tools/llm-vram-calculator';
  ctx.font = '600 15.5px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.accent;
  const urlW = ctx.measureText(urlText).width;
  ctx.fillText(urlText, width - 56 - urlW, 592);

  const dataUrl = canvas.toDataURL('image/png');
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = `seeingml-vram-${state.modelId}-${state.gpuId}.png`;
  document.body.append(link);
  link.click();
  link.remove();
  return true;
}

function isDefaultState(state: CalculatorState): boolean {
  return (
    state.modelId === DEFAULT_CALCULATOR_STATE.modelId &&
    state.quantId === DEFAULT_CALCULATOR_STATE.quantId &&
    state.kvPrecisionId === DEFAULT_CALCULATOR_STATE.kvPrecisionId &&
    state.contextLength === DEFAULT_CALCULATOR_STATE.contextLength &&
    state.batchSize === DEFAULT_CALCULATOR_STATE.batchSize &&
    state.mode === DEFAULT_CALCULATOR_STATE.mode &&
    state.runtime === DEFAULT_CALCULATOR_STATE.runtime &&
    !state.gpuReserveGiB &&
    !state.gpuReservesGiB &&
    !state.hostReserveGiB &&
    state.gpuMemUtil === DEFAULT_CALCULATOR_STATE.gpuMemUtil &&
    state.prefixCacheShare === DEFAULT_CALCULATOR_STATE.prefixCacheShare &&
    state.gpuId === DEFAULT_CALCULATOR_STATE.gpuId &&
    state.gpuCount === DEFAULT_CALCULATOR_STATE.gpuCount &&
    state.clusterInterconnect === DEFAULT_CALCULATOR_STATE.clusterInterconnect &&
    state.offloadLayers === 0 &&
    state.moeOffloadLayers === 0 &&
    !state.llamaMoeCache &&
    !state.offloadTables &&
    state.hostRamGB === 0 &&
    state.ramType === DEFAULT_CALCULATOR_STATE.ramType &&
    state.storageType === DEFAULT_CALCULATOR_STATE.storageType &&
    !state.kvStreaming &&
    !state.unifiedOverride
  );
}

export function LlmVramCalculator({ embedMode = false }: LlmVramCalculatorProps) {
  const [state, setState] = useState<CalculatorState>(DEFAULT_CALCULATOR_STATE);
  const [activeScenarioId, setActiveScenarioId] = useState<string | null>(null);
  const [adjustment, setAdjustment] = useState<{
    previous: CalculatorState;
    message: string;
  } | null>(null);
  const [resetSignal, setResetSignal] = useState(0);
  const [unavailable, setUnavailable] = useState<string[]>([]);
  const [hasHydratedParams, setHasHydratedParams] = useState(false);

  // Progressive disclosure states: clean by default, expand on demand
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showRunCommand, setShowRunCommand] = useState(false);
  const [showAllHardware, setShowAllHardware] = useState(false);
  const [showAttentionComparison, setShowAttentionComparison] = useState(true);
  const [kvDeltaOnly, setKvDeltaOnly] = useState(false);
  const [matrixFilter, setMatrixFilter] = useState<'All' | GpuCategory>('All');
  const [matrixSort, setMatrixSort] = useState<MatrixSort>('vram');

  const [shareStatus, setShareStatus] = useState('');
  const [shareState, setShareState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [cmdStatus, setCmdStatus] = useState('');
  const [cmdState, setCmdState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [exportStatus, setExportStatus] = useState('');
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false);

  const shareTimerRef = useRef<number | null>(null);
  const cmdTimerRef = useRef<number | null>(null);
  const exportTimerRef = useRef<number | null>(null);

  const gpuCountSelectId = useId();
  const offloadSliderId = useId();
  const moeOffloadSliderId = useId();
  const hostRamSelectId = useId();
  const memUtilSliderId = useId();
  const prefixSliderId = useId();
  const customParamsId = useId();
  const customActiveId = useId();
  const customLayersId = useId();
  const customHiddenId = useId();
  const customHeadsId = useId();
  const customKvHeadsId = useId();
  const customHeadDimId = useId();
  const customGpuVramId = useId();
  const customGpuBwId = useId();
  const interconnectSelectId = useId();
  const clipPathId = useId();
  const cliffHeadingId = useId();
  const matrixHeadingId = useId();

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setPrefersReducedMotion(mq.matches);
    const onMotionChange = (e: MediaQueryListEvent) => setPrefersReducedMotion(e.matches);
    mq.addEventListener?.('change', onMotionChange);

    const restore = () => {
      const { state: parsed, unavailable } = readCalculatorSetup(window.location.search);
      setUnavailable(unavailable);
      setAdjustment(null);
      setState(parsed);
      setActiveScenarioId(null);
      setShowAdvanced(
        parsed.runtime !== 'llamacpp' ||
          parsed.batchSize > 1 ||
          parsed.kvPrecisionId !== 'fp16' ||
          parsed.offloadLayers > 0 ||
          parsed.moeOffloadLayers > 0 ||
          parsed.llamaMoeCache ||
          parsed.kvStreaming,
      );
    };
    restore();
    window.addEventListener('popstate', restore);
    setHasHydratedParams(true);

    return () => {
      window.removeEventListener('popstate', restore);
      mq.removeEventListener?.('change', onMotionChange);
      if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
      if (cmdTimerRef.current !== null) window.clearTimeout(cmdTimerRef.current);
      if (exportTimerRef.current !== null) window.clearTimeout(exportTimerRef.current);
    };
  }, []);

  const syncUrl = useCallback(
    (next: CalculatorState) => {
      if (typeof window !== 'undefined' && !embedMode && hasHydratedParams) {
        const query = calculatorShareRestriction(next) ? '' : '?' + serializeStateToQuery(next);
        window.history.replaceState(
          window.history.state,
          '',
          `${window.location.pathname}${query}${window.location.hash}`,
        );
      }
    },
    [embedMode, hasHydratedParams],
  );

  function updateState(
    patch: Partial<CalculatorState>,
    scenarioId: string | null = null,
    fix?: string,
  ) {
    const next = resolveCalculatorChoice(state, patch);
    const changes: string[] = [];
    if (next.runtime !== state.runtime && patch.runtime !== next.runtime)
      changes.push(
        RUNTIME_ENGINES.find((rt) => rt.id === next.runtime)?.shortLabel ?? next.runtime,
      );
    if (
      next.quantId !== state.quantId &&
      (!patch.quantId || patch.modelId || patch.quantId !== next.quantId)
    )
      changes.push(getQuantFormat(next.quantId).shortLabel + ' weights');
    if (next.kvPrecisionId !== state.kvPrecisionId && patch.kvPrecisionId !== next.kvPrecisionId)
      changes.push(next.kvPrecisionId.toUpperCase() + ' cache');
    if (next.batchSize !== state.batchSize && patch.batchSize !== next.batchSize)
      changes.push(next.batchSize + (next.batchSize === 1 ? ' user' : ' users'));
    if (
      next.contextLength !== state.contextLength &&
      (patch.modelId || patch.mode || patch.contextLength !== next.contextLength)
    )
      changes.push(formatContextLabel(next.contextLength) + ' context');
    if (next.gpuCount !== state.gpuCount && (patch.gpuId || patch.gpuCount !== next.gpuCount))
      changes.push(next.gpuCount + (next.gpuCount === 1 ? ' device' : ' devices'));
    if (state.offloadLayers && !next.offloadLayers && patch.offloadLayers !== 0)
      changes.push('layer offload disabled');
    const message = fix
      ? 'Applied “' + fix + '”'
      : scenarioId
        ? 'Loaded example'
        : changes.length
          ? 'Adjusted for this setup · ' + changes.join(' · ')
          : '';
    setAdjustment(message ? { previous: state, message } : null);
    setActiveScenarioId(scenarioId);
    setState(next);
    syncUrl(next);
  }

  function undoAdjustment() {
    if (!adjustment) return;
    setState(adjustment.previous);
    syncUrl(adjustment.previous);
    requestAnimationFrame(() =>
      focusCalculatorSection(document.getElementById(recoveryId) ? recoveryId : resultId),
    );
    setActiveScenarioId(null);
    setAdjustment(null);
    setResetSignal((n) => n + 1);
  }

  useEffect(() => {
    setCmdState('idle');
    setCmdStatus('');
    setShareState('idle');
    setShareStatus('');
  }, [state]);

  const updateCustomModel = useCallback(
    (patch: Partial<CustomModelSpec>) => {
      setAdjustment(null);
      setActiveScenarioId(null);
      setState((prev) => {
        const raw: CustomModelSpec = { ...editableArchitecture(prev.customModel), ...patch };
        const merged: CustomModelSpec = {
          ...raw,
          activeParamsB: Math.min(raw.activeParamsB, raw.totalParamsB),
          numKvHeads: Math.min(raw.numKvHeads, raw.numHeads),
        };
        const next = resolveCalculatorChoice(prev, {
          modelId: 'custom',
          customModel: merged,
          offloadLayers: Math.min(prev.offloadLayers, merged.layers),
          moeOffloadLayers: Math.min(prev.moeOffloadLayers, merged.layers),
        });
        syncUrl(next);
        return next;
      });
    },
    [syncUrl],
  );

  const updateCustomGpu = useCallback(
    (patch: Partial<CustomGpuSpec>) => {
      setAdjustment(null);
      setActiveScenarioId(null);
      setState((prev) => {
        const nextCustom = { ...prev.customGpu, ...patch };
        const resetLayers =
          patch.vramGB !== undefined ||
          patch.isCpuOnly !== undefined ||
          patch.isUnified !== undefined;
        const prevIsCpuOrUnified = Boolean(prev.customGpu.isCpuOnly || prev.customGpu.isUnified);
        const nextIsCpuOrUnified = Boolean(nextCustom.isCpuOnly || nextCustom.isUnified);
        const next = resolveCalculatorChoice(prev, {
          gpuId: 'custom',
          customGpu: nextCustom,
          gpuReserveGiB: undefined,
          gpuReservesGiB: undefined,
          hostReserveGiB: undefined,
          ...(resetLayers ? { offloadLayers: 0, moeOffloadLayers: 0 } : {}),
          ...(nextIsCpuOrUnified ? { kvStreaming: false, llamaMoeCache: false } : {}),
          ...(prevIsCpuOrUnified !== nextIsCpuOrUnified ? { offloadTables: false } : {}),
        });
        syncUrl(next);
        return next;
      });
    },
    [syncUrl],
  );

  const handleReset = useCallback(() => {
    setAdjustment(null);
    setActiveScenarioId(null);
    setShowRunCommand(false);
    setShowAdvanced(false);
    setMatrixFilter('All');
    setMatrixSort('vram');
    setShowAllHardware(false);
    setShowAttentionComparison(true);
    setKvDeltaOnly(false);
    setResetSignal((n) => n + 1);
    setUnavailable([]);
    setState(DEFAULT_CALCULATOR_STATE);
    if (typeof window !== 'undefined' && !embedMode) {
      window.history.replaceState(
        window.history.state,
        '',
        `${window.location.pathname}${window.location.hash}`,
      );
    }
  }, [embedMode]);

  const breakdown = useMemo(() => calculateVramBreakdown(state), [state]);
  const cliffSeries = useMemo(() => buildContextCliffSeries(state, breakdown), [state, breakdown]);
  const availableHardware = useMemo(() => {
    if (state.mode !== 'inference') return undefined;
    const ids = new Set<string>();
    for (const gpu of GPU_PRESETS) {
      const config = {
        ...DEFAULT_CALCULATOR_STATE,
        modelId: state.modelId,
        customModel: state.customModel,
        gpuId: gpu.id,
      };
      if (compatibleCalculatorChoices(config).runtimeIds.length) ids.add(gpu.id);
    }
    return ids;
  }, [state.mode, state.modelId, state.customModel]);
  const hardwareRows = useMemo(
    () =>
      embedMode
        ? []
        : evaluateHardwareMatrix(state).filter(
            (row) => !availableHardware || availableHardware.has(row.gpu.id),
          ),
    [embedMode, state, availableHardware],
  );
  const activeGpu = breakdown.resolvedGpu;
  const modified = useMemo(() => !isDefaultState(state), [state]);

  // Only show the 4 non-default showcase presets so the strip stays ultra-clean
  const showcaseScenarios = useMemo(() => QUICK_SCENARIOS.slice(1), []);

  // Build concise summary of active advanced settings so collapsed drawer stays transparent
  const advancedSummary = useMemo(() => {
    const parts: string[] = [];
    if (state.mode === 'inference') {
      if (state.offloadLayers > 0) parts.push(`Offload ${state.offloadLayers}L`);
      if (state.moeOffloadLayers > 0) parts.push(`MoE ${state.moeOffloadLayers}L`);
      if (state.llamaMoeCache && state.runtime === 'llamacpp') parts.push('MoE LRU');
      if (state.kvStreaming && (state.runtime === 'strata' || state.runtime === 'llamacpp')) {
        parts.push(state.runtime === 'llamacpp' ? 'KV Offload' : 'KV Stream');
      }
      if (state.prefixCacheShare > 0)
        parts.push(`Prefix ${Math.round(state.prefixCacheShare * 100)}%`);
    } else {
      if (state.optimizer !== 'adamw_fp32') {
        parts.push(
          state.optimizer === 'adamw_8bit'
            ? activeGpu.isAppleSilicon
              ? 'Adafactor'
              : '8-bit AdamW'
            : 'SGD',
        );
      }
      if (state.gpuCount > 1 && state.sharding !== 'none') {
        parts.push(
          activeGpu.isAppleSilicon
            ? state.sharding === 'zero3'
              ? 'MLX Full Shard'
              : 'MLX Ring'
            : state.sharding === 'zero3'
              ? 'ZeRO-3'
              : 'ZeRO-2',
        );
      }
      if (state.mode !== 'full_ft' && state.loraTargets === 'attention_only') {
        parts.push('Attn-only');
      }
      if (!state.flashAttnChunkedCe) parts.push('Eager SDPA');
      if (state.batchSize > 1) parts.push(`Batch ${state.batchSize}`);
    }
    return parts;
  }, [state, activeGpu.isAppleSilicon]);

  const handleCopyText = useCallback(
    async (
      text: string,
      okMsg: string,
      setStatus: (s: string) => void,
      setCopyState: (s: 'idle' | 'copied' | 'failed') => void,
      timerRef: React.MutableRefObject<number | null>,
    ) => {
      let ok = false;
      try {
        await navigator.clipboard.writeText(text);
        ok = true;
      } catch {
        ok = legacyCopy(text);
      }

      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      let msg = ok ? okMsg : 'Copy failed';
      if (msg === lastCopyAnnouncement) msg += '\u00A0';
      lastCopyAnnouncement = msg;
      setStatus(msg);
      setCopyState(ok ? 'copied' : 'failed');

      timerRef.current = window.setTimeout(() => {
        setStatus('');
        setCopyState('idle');
      }, 2200);
    },
    [],
  );

  const handleCopyShareLink = useCallback(() => {
    if (calculatorShareRestriction(state)) return;
    const query = serializeStateToQuery(state);
    const origin = typeof window !== 'undefined' ? window.location.origin : 'https://seeingml.com';
    const shareUrl = `${origin}/tools/llm-vram-calculator/?${query}${window.location.hash}`;
    handleCopyText(shareUrl, 'Share link copied', setShareStatus, setShareState, shareTimerRef);
  }, [state, handleCopyText]);

  const handleCopyRunCommand = useCallback(() => {
    handleCopyText(
      breakdown.runCommand,
      'Run command copied',
      setCmdStatus,
      setCmdState,
      cmdTimerRef,
    );
  }, [breakdown.runCommand, handleCopyText]);

  const handleExportPng = useCallback(() => {
    const ok = exportSpecCardPng(state, breakdown);
    if (exportTimerRef.current !== null) window.clearTimeout(exportTimerRef.current);
    setExportStatus(ok ? 'Saved PNG card' : 'Export unavailable');
    exportTimerRef.current = window.setTimeout(() => setExportStatus(''), 2200);
  }, [state, breakdown]);

  // ─── Cutaway Tank Geometry ─────────────────────────────────────────────────
  const tankMaxGB = Math.max(0.01, breakdown.usableGpuCapacityGB, breakdown.totalVramGB);
  const limitMarkerPct = Math.min(100, (breakdown.usableGpuCapacityGB / tankMaxGB) * 100);

  const memoryLayers = useMemo(() => {
    const denom = Math.max(0.01, breakdown.totalVramGB);
    if (state.mode === 'inference') {
      if (breakdown.isMoeStreamingActive) {
        const core = Math.max(0, breakdown.gpuWeightsGB - breakdown.hotExpertCacheGB);
        return [
          {
            id: 'weights',
            label: 'Core weights',
            gb: core,
            pctOfTank: (core / tankMaxGB) * 100,
            pctOfTotal: (core / denom) * 100,
            color: 'var(--color-accent)',
          },
          {
            id: 'hot_cache',
            label: 'Expert cache',
            gb: breakdown.hotExpertCacheGB,
            pctOfTank: (breakdown.hotExpertCacheGB / tankMaxGB) * 100,
            pctOfTotal: (breakdown.hotExpertCacheGB / denom) * 100,
            color: 'var(--color-domain-7)',
          },
          {
            id: 'kv',
            label: 'KV Cache',
            gb: breakdown.vramKvGB,
            pctOfTank: (breakdown.vramKvGB / tankMaxGB) * 100,
            pctOfTotal: (breakdown.vramKvGB / denom) * 100,
            color: 'var(--color-domain-3)',
          },
          {
            id: 'runtime',
            label: 'Runtime',
            gb: breakdown.activationsAndRuntimeGB,
            pctOfTank: (breakdown.activationsAndRuntimeGB / tankMaxGB) * 100,
            pctOfTotal: (breakdown.activationsAndRuntimeGB / denom) * 100,
            color: 'var(--color-domain-5)',
          },
        ];
      }
      return [
        {
          id: 'weights',
          label: 'Weights',
          gb: breakdown.gpuWeightsGB,
          pctOfTank: (breakdown.gpuWeightsGB / tankMaxGB) * 100,
          pctOfTotal: (breakdown.gpuWeightsGB / denom) * 100,
          color: 'var(--color-accent)',
        },
        {
          id: 'kv',
          label: 'KV Cache',
          gb: breakdown.vramKvGB,
          pctOfTank: (breakdown.vramKvGB / tankMaxGB) * 100,
          pctOfTotal: (breakdown.vramKvGB / denom) * 100,
          color: 'var(--color-domain-3)',
        },
        {
          id: 'runtime',
          label: 'Runtime',
          gb: breakdown.activationsAndRuntimeGB,
          pctOfTank: (breakdown.activationsAndRuntimeGB / tankMaxGB) * 100,
          pctOfTotal: (breakdown.activationsAndRuntimeGB / denom) * 100,
          color: 'var(--color-domain-5)',
        },
      ];
    }

    return [
      {
        id: 'weights',
        label: state.mode === 'full_ft' ? 'Weights' : 'Base Weights',
        gb: breakdown.gpuWeightsGB,
        pctOfTank: (breakdown.gpuWeightsGB / tankMaxGB) * 100,
        pctOfTotal: (breakdown.gpuWeightsGB / denom) * 100,
        color: 'var(--color-accent)',
      },
      {
        id: 'gradients',
        label: state.mode === 'full_ft' ? 'Gradients' : 'LoRA + Grads',
        gb: breakdown.gradientsGB,
        pctOfTank: (breakdown.gradientsGB / tankMaxGB) * 100,
        pctOfTotal: (breakdown.gradientsGB / denom) * 100,
        color: 'var(--color-domain-7)',
      },
      {
        id: 'optimizer',
        label: 'Optimizer',
        gb: breakdown.optimizerGB,
        pctOfTank: (breakdown.optimizerGB / tankMaxGB) * 100,
        pctOfTotal: (breakdown.optimizerGB / denom) * 100,
        color: 'var(--color-domain-2)',
      },
      {
        id: 'activations',
        label: 'Activations',
        gb: breakdown.activationsGB,
        pctOfTank: (breakdown.activationsGB / tankMaxGB) * 100,
        pctOfTotal: (breakdown.activationsGB / denom) * 100,
        color: 'var(--color-domain-5)',
      },
      {
        id: 'runtime',
        label: activeGpu.isAppleSilicon
          ? 'Metal / Overhead'
          : breakdown.isCpuOnlySystem || breakdown.isUnifiedSystem
            ? 'Runtime / Overhead'
            : 'CUDA / Overhead',
        gb: breakdown.runtimeOverheadGB,
        pctOfTank: (breakdown.runtimeOverheadGB / tankMaxGB) * 100,
        pctOfTotal: (breakdown.runtimeOverheadGB / denom) * 100,
        color: 'var(--color-domain-3)',
      },
    ];
  }, [breakdown, state, tankMaxGB]);

  // ─── Context Cliff SVG Geometry ────────────────────────────────────────────
  const svgW = 720;
  const svgH = 276;
  const padL = 62;
  const padR = 26;
  const padT = 24;
  const padB = 42;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const minCtx = 2048;
  const maxCtx = cliffSeries.maxChartContext;
  const isDeltaChart = kvDeltaOnly && state.mode === 'inference';

  const deltaMaxYGB = useMemo(() => {
    if (!isDeltaChart) return cliffSeries.maxYGB;
    let peak = 0.05;
    for (const p of cliffSeries.points) {
      const vals = showAttentionComparison
        ? [
            p.activeTotalGB - p.weightsFloorGB,
            p.gqaTotalGB - p.weightsFloorGB,
            p.mlaTotalGB - p.weightsFloorGB,
          ]
        : [p.activeTotalGB - p.weightsFloorGB];
      for (const v of vals) {
        if (v > peak) peak = v;
      }
    }
    const raw = peak * 1.15;
    if (raw <= 1) return Math.max(0.1, Number((Math.ceil(raw * 10) / 10).toFixed(2)));
    if (raw <= 10) return Math.ceil(raw);
    return Math.ceil(raw / 5) * 5;
  }, [isDeltaChart, cliffSeries, showAttentionComparison]);

  const effectiveMaxYGB = isDeltaChart ? deltaMaxYGB : cliffSeries.maxYGB;

  const xScale = (ctx: number) =>
    Number(
      (
        padL +
        ((Math.max(minCtx, Math.min(maxCtx, ctx)) - minCtx) / (maxCtx - minCtx)) * plotW
      ).toFixed(2),
    );
  const yScale = (gb: number) =>
    Number(
      (
        padT +
        plotH -
        (Math.max(0, Math.min(effectiveMaxYGB, gb)) / effectiveMaxYGB) * plotH
      ).toFixed(2),
    );

  const buildPath = (getter: (p: (typeof cliffSeries.points)[number]) => number) =>
    cliffSeries.points
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xScale(p.contextTokens)} ${yScale(getter(p))}`)
      .join(' ');

  const activeLinePath = buildPath((p) =>
    isDeltaChart ? Math.max(0, p.activeTotalGB - p.weightsFloorGB) : p.activeTotalGB,
  );
  const mhaLinePath = buildPath((p) =>
    isDeltaChart ? Math.max(0, p.mhaTotalGB - p.weightsFloorGB) : p.mhaTotalGB,
  );
  const gqaLinePath = buildPath((p) =>
    isDeltaChart ? Math.max(0, p.gqaTotalGB - p.weightsFloorGB) : p.gqaTotalGB,
  );
  const mlaLinePath = buildPath((p) =>
    isDeltaChart ? Math.max(0, p.mlaTotalGB - p.weightsFloorGB) : p.mlaTotalGB,
  );

  const weightsFloorY = isDeltaChart
    ? yScale(0)
    : yScale(cliffSeries.points[0]?.weightsFloorGB ?? 0);
  const activeAreaPath = `${activeLinePath} L ${xScale(maxCtx)} ${weightsFloorY} L ${xScale(minCtx)} ${weightsFloorY} Z`;
  const gpuLimitY = yScale(cliffSeries.gpuLimitGB);
  const currentCtxX = xScale(state.contextLength);
  const currentTotalY = yScale(
    isDeltaChart
      ? breakdown.vramKvGB + breakdown.runtimeOverheadGB
      : breakdown.isMoeStreamingMode
        ? breakdown.nonExpertWeightsGB + breakdown.vramKvGB + breakdown.runtimeOverheadGB
        : breakdown.totalVramGB,
  );

  const activeCliffInChart =
    !isDeltaChart &&
    cliffSeries.activeCliffTokens >= minCtx &&
    cliffSeries.activeCliffTokens <= maxCtx;
  const activeCliffX = activeCliffInChart ? xScale(cliffSeries.activeCliffTokens) : null;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => {
    const val = effectiveMaxYGB * frac;
    return {
      gb: effectiveMaxYGB <= 2 ? round2(val) : round1(val),
      y: yScale(val),
    };
  });
  const xTicks =
    maxCtx === 1048576
      ? [2048, 262144, 524288, 786432, 1048576]
      : maxCtx === 524288
        ? [2048, 131072, 262144, 393216, 524288]
        : maxCtx === 262144
          ? [2048, 65536, 131072, 196608, 262144]
          : [2048, 16384, 32768, 65536, 98304, 131072];

  // Hardware Matrix: curated 9 key tiers by default; fitting configs ALWAYS rank above OOM configs!
  const filteredHardware = useMemo(() => {
    const isFilteringOrSorting = matrixFilter !== 'All' || matrixSort !== 'vram';
    const base =
      matrixFilter === 'All'
        ? showAllHardware || isFilteringOrSorting
          ? [...hardwareRows]
          : hardwareRows.filter((r) => FEATURED_GPU_IDS.has(r.gpu.id) || r.gpu.id === state.gpuId)
        : hardwareRows.filter((row) => row.gpu.category === matrixFilter);

    const fitRank = (r: (typeof hardwareRows)[number]) =>
      r.status !== 'oom' ? 2 : r.isClusterFeasible ? 1 : 0;

    if (matrixSort === 'speed') {
      base.sort((a, b) => {
        const rankDiff = fitRank(b) - fitRank(a);
        if (rankDiff !== 0) return rankDiff;
        return (b.estimatedTokPerSec ?? -1) - (a.estimatedTokPerSec ?? -1);
      });
    } else if (matrixSort === 'value') {
      base.sort((a, b) => {
        const rankDiff = fitRank(b) - fitRank(a);
        if (rankDiff !== 0) return rankDiff;
        return (b.tokPerSecPer1kUsd ?? -1) - (a.tokPerSecPer1kUsd ?? -1);
      });
    }
    return base;
  }, [hardwareRows, matrixFilter, matrixSort, showAllHardware, state.gpuId]);

  const transitionClass = prefersReducedMotion ? '' : 'transition-all duration-300';
  const isServingRuntime =
    state.runtime === 'vllm' || state.runtime === 'sglang' || state.runtime === 'trtllm';

  const resolveQuantDisplay = (qId: QuantId) => {
    const isNative = qId === breakdown.nativeQuantId;
    if (qId === 'native') {
      return {
        ...getQuantFormat('native'),
        shortLabel: breakdown.resolvedModel.nativeQuantLabel ?? 'Native',
        bpw: breakdown.resolvedModel.nativeWeightsBpw ?? 5.35,
      };
    }
    const base = getQuantFormat(qId);
    if (isNative && breakdown.resolvedModel.nativeWeightsBpw) {
      return { ...base, bpw: round2(breakdown.resolvedModel.nativeWeightsBpw) };
    }
    return base;
  };

  // Only deliberate input changes may resolve dependent settings. Shared URLs
  // are evaluated as supplied, including an unsupported combination.
  const choices = useMemo(() => compatibleCalculatorChoices(state), [state]);
  const fieldId = useId();
  const resultId = useId();
  const commandId = useId();
  const host = breakdown.hostMemory;
  const recoveryId = useId();
  const placement = useMemo(() => calculatorPlacement(state, breakdown), [state, breakdown]);
  const missingHost = needsRamCheck(breakdown) || placement.unknownRam;
  const spilling = placement.spillGiB > 0;
  const unsupported = Boolean(breakdown.unsupportedReason);
  const failed = breakdown.status === 'oom';
  const compatibleSetup = useMemo(() => {
    if (!unsupported || !choices.runtimeIds.length || !choices.quantIds.length) return null;
    const next = resolveCalculatorChoice(state, {});
    const estimate = calculateVramBreakdown(next);
    if (estimate.unsupportedReason) return null;
    const runtime = RUNTIME_ENGINES.find((entry) => entry.id === next.runtime)?.shortLabel;
    return {
      label: [
        runtime,
        estimate.effectiveQuantLabel,
        next.kvPrecisionId.toUpperCase() + ' cache',
        next.gpuCount !== state.gpuCount && next.gpuCount + ' device',
        next.offloadLayers !== state.offloadLayers && next.offloadLayers + ' CPU layers',
      ]
        .filter(Boolean)
        .join(' · '),
      fits: estimate.status !== 'oom',
    };
  }, [unsupported, choices, state]);
  const unverifiedDevice = state.gpuId === 'custom' && !activeGpu.isCpuOnly;
  const needsArtifact = state.modelId === 'custom' && !state.customModel.gguf;
  const canCopy =
    !failed &&
    !unsupported &&
    !needsArtifact &&
    !unverifiedDevice &&
    breakdown.runCommand
      .split('\n')
      .some((line) => line.trim() && !line.trimStart().startsWith('#'));
  const result = unsupported ? 'unsupported' : breakdown.status;
  const tone = unsupported || failed ? 'oom' : missingHost || spilling ? 'tight' : result;
  const fit = unsupported
    ? 'Unsupported setup'
    : host?.status === 'oom'
      ? 'Host RAM too small'
      : failed
        ? 'Doesn’t fit'
        : spilling
          ? 'Fits with SSD'
          : missingHost
            ? 'GPU fits · Check RAM'
            : breakdown.status === 'tight'
              ? 'Tight fit'
              : breakdown.isMoeStreamingActive
                ? 'Fits with streaming'
                : 'Fits';
  const limit = breakdown.devicePlan;
  const pool = breakdown.isCpuOnlySystem
    ? 'System RAM'
    : breakdown.isUnifiedSystem
      ? 'Unified memory'
      : 'VRAM';
  const precision = resolveQuantDisplay(state.quantId);
  const speed = calculatorSpeed(state, breakdown);
  const multiUser = state.mode === 'inference' && state.batchSize > 1;
  const margin =
    host?.status === 'oom'
      ? Math.abs(host.marginBytes ?? 0) / GIB
      : failed
        ? breakdown.overflowGB
        : breakdown.headroomGB;
  const batchOptions = Array.from(new Set([...BATCH_OPTIONS, state.batchSize])).sort(
    (a, b) => a - b,
  );
  const tokenLabel =
    state.mode !== 'inference'
      ? 'Sequence length'
      : multiUser
        ? 'Context per user'
        : 'Context length';
  const validGpuCounts = getValidGpuCounts(activeGpu).filter(
    (count) =>
      state.mode !== 'inference' ||
      compatibleCalculatorChoices({ ...state, gpuCount: count, offloadLayers: 0 }).runtimeIds
        .length > 0,
  );
  const shareRestriction = calculatorShareRestriction(state);
  const ggufPlacement = breakdown.resolvedModel.gguf && breakdown.singleLlama;
  const offloadUnit = 'GiB';
  const ramOffload =
    breakdown.displayRamOffloadGB || (ggufPlacement?.host.requiredBytes ? '<0.01' : 0);
  const layerWeightLabel = breakdown.resolvedModel.gguf
    ? `avg ${breakdown.weightPerLayerGB || '<0.001'} GiB per layer`
    : `${round2(breakdown.weightPerLayerGB)} GiB/L`;

  const recovery = failed && !unsupported;
  const showPlacement = !failed && (breakdown.isMoeStreamingActive || placement.ssdGiB > 0);
  const memoryProps = {
    state,
    current: breakdown,
    placement,
    ramId: hostRamSelectId,
    update: updateState,
  };
  const shortage = (round2(margin) || '<0.01') + ' GiB short';
  if (unavailable.length) {
    return (
      <div role="alert" className="space-y-3 rounded-lg border border-[var(--color-border)] p-4">
        <p>Unable to restore this setup. Check the following settings in the link.</p>
        <p className="font-medium">{unavailable.join(', ')}</p>
        <button type="button" className="underline" onClick={handleReset}>
          Start a new calculation
        </button>
      </div>
    );
  }

  return (
    <div className="tw-workspace calc-workspace">
      <div className="tw-toolbar">
        <div className="tw-segments" role="group" aria-label="Workload mode">
          {(
            [
              { id: 'inference', label: 'Inference' },
              { id: 'lora', label: 'LoRA' },
              { id: 'qlora', label: 'QLoRA' },
              { id: 'full_ft', label: 'Full tuning' },
            ] as const
          ).map((m) => {
            const active = state.mode === m.id;
            return (
              <button
                key={m.id}
                disabled={!choices.modeIds.includes(m.id)}
                title={
                  !choices.modeIds.includes(m.id) ? 'Unavailable for this model or file' : undefined
                }
                type="button"
                aria-pressed={active}
                onClick={() => {
                  const patch: Partial<CalculatorState> = {
                    mode: m.id as CalculatorMode,
                    ...(m.id === 'qlora' ? { optimizer: 'adamw_8bit' as OptimizerType } : {}),
                    ...(m.id === 'full_ft'
                      ? { sharding: (state.gpuCount > 1 ? 'zero3' : 'none') as ShardingStrategy }
                      : {}),
                    ...(m.id !== 'inference' && state.contextLength > 8192
                      ? { contextLength: 2048 }
                      : {}),
                  };
                  updateState(patch);
                }}
              >
                {m.label}
              </button>
            );
          })}
        </div>

        <div className="tw-actions">
          {modified && (
            <button type="button" className="tw-action" onClick={handleReset}>
              <ToolIcon name="reset" />
              Reset
            </button>
          )}
          {!embedMode && (
            <>
              <button
                type="button"
                className="tw-action"
                disabled={unsupported || unverifiedDevice || needsArtifact}
                onClick={handleExportPng}
                title="Save a PNG of the estimate"
              >
                <ToolIcon name="download" />
                {exportStatus || 'PNG'}
              </button>
              <EmbedButton
                embedId="llm-vram-calculator"
                title="LLM VRAM, KV Cache & GPU Planner"
                canonicalUrl="https://seeingml.com/tools/llm-vram-calculator/"
                compactHeight={640}
                standardHeight={780}
                tallHeight={940}
              />

              <button
                type="button"
                className="tw-action tw-bordered"
                onClick={handleCopyShareLink}
                data-tool-action="share"
                disabled={Boolean(shareRestriction)}
                title={shareRestriction || 'Copy a link to this setup'}
              >
                <ToolIcon name={shareState === 'copied' ? 'check' : 'share'} />
                {shareState === 'copied' ? 'Copied' : 'Share setup'}
              </button>
            </>
          )}
        </div>
      </div>
      {!embedMode && (
        <span
          role="status"
          className={shareRestriction || shareState === 'failed' ? 'tw-note' : 'sr-only'}
        >
          {shareRestriction || shareStatus}
        </span>
      )}
      <button
        className="tw-glance"
        type="button"
        data-tone={tone}
        onClick={() => focusCalculatorSection(recovery ? recoveryId : resultId)}
      >
        <span>{recovery ? shortage : fit}</span>
        {!unsupported && (
          <span>
            {recovery
              ? 'Make it fit'
              : breakdown.totalVramGB + ' / ' + breakdown.usableGpuCapacityGB + ' GiB'}
          </span>
        )}
        <ToolIcon name={recovery ? 'settings' : 'down'} />
      </button>
      <div className="tw-surface tw-calc">
        <section className="tw-inputs" aria-label="Model and hardware settings">
          {/* 1. Model Picker + HF config.json Import */}
          <ModelPicker
            showFileSource
            selectedModelId={state.modelId}
            resolvedModel={breakdown.resolvedModel}
            resetSignal={resetSignal}
            onSelectPreset={(preset) =>
              updateState({
                modelId: preset.id,
                offloadLayers: 0,
                moeOffloadLayers: 0,
                llamaMoeCache: false,
                offloadTables: false,
                kvStreaming: false,
                ...(preset.defaultQuantId
                  ? { quantId: preset.defaultQuantId }
                  : isGpuOnlyQuant(state.quantId) && state.quantId !== 'fp8'
                    ? { quantId: 'fp16' }
                    : {}),
                contextLength: Math.min(state.contextLength, preset.maxContext),
              })
            }
            onSelectCustom={() =>
              updateState({
                modelId: 'custom',
                customModel: editableArchitecture(state.customModel),
                offloadLayers: 0,
                moeOffloadLayers: 0,
                llamaMoeCache: false,
                offloadTables: false,
                kvStreaming: false,
              })
            }
            onImportHfModel={(spec, maxContext, detectedQuantId) =>
              updateState({
                modelId: 'custom',
                customModel: spec,
                offloadLayers: 0,
                moeOffloadLayers: 0,
                llamaMoeCache: false,
                offloadTables: false,
                kvStreaming: false,
                quantId: spec.gguf?.quantId ?? detectedQuantId ?? spec.nativeQuantId ?? 'fp16',
                ...(spec.gguf
                  ? {
                      mode: 'inference' as const,
                      runtime: 'llamacpp' as const,
                      kvPrecisionId:
                        state.kvPrecisionId === 'fp8' ? ('fp16' as const) : state.kvPrecisionId,
                      batchSize: 1,
                      prefixCacheShare: 0,
                    }
                  : {}),
                ...(maxContext ? { contextLength: Math.min(state.contextLength, maxContext) } : {}),
              })
            }
          />

          {needsArtifact &&
            state.mode === 'inference' &&
            breakdown.resolvedModel.nativeQuantId !== state.quantId && (
              <p className="tw-note">
                {sourceFormatNote(
                  breakdown.resolvedModel,
                  state.quantId,
                  breakdown.effectiveQuantLabel,
                )}
              </p>
            )}

          {/* Custom Model Architecture (ONLY shown when Custom or HF Imported) */}
          {state.modelId === 'custom' && (
            <details
              className="tw-custom"
              open={!state.customModel.sourceKind || state.customModel.sourceKind === 'edited'}
            >
              <summary>
                Model architecture{' '}
                {state.customModel.hfRevision && (
                  <span>· revision {state.customModel.hfRevision.slice(0, 8)}</span>
                )}
              </summary>
              <div className="flex flex-col gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5">
                {state.customModel.sourceKind === 'edited' && (
                  <p className="tw-note">
                    You’re editing a local architecture. The original file and repository no longer
                    apply.
                  </p>
                )}
                {state.customModel.gguf && (
                  <p className="break-words text-xs text-[var(--color-text-muted)]">
                    GGUF weights from <bdi>{state.customModel.gguf.filename}</bdi> · revision{' '}
                    {state.customModel.gguf.revision.slice(0, 8)}. Runtime memory is estimated.
                    Editing the architecture switches to estimated weights.
                  </p>
                )}
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <div className="flex items-center justify-between gap-1 text-xs">
                      <label htmlFor={customParamsId} className="text-[var(--color-text-muted)]">
                        Params (B)
                      </label>
                      <input
                        id={customParamsId}
                        type="number"
                        min={0.1}
                        max={3000}
                        step={state.customModel.gguf ? 'any' : 0.1}
                        value={state.customModel.totalParamsB}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (Number.isFinite(v) && v >= 0.1 && v <= 3000) {
                            updateCustomModel({
                              totalParamsB: v,
                              activeParamsB: Math.min(state.customModel.activeParamsB, v),
                            });
                          }
                        }}
                        className="w-20 rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-right font-mono text-xs font-semibold text-[var(--color-text)]"
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center justify-between gap-1 text-xs">
                      <label htmlFor={customActiveId} className="text-[var(--color-text-muted)]">
                        Active (B)
                      </label>
                      <input
                        id={customActiveId}
                        type="number"
                        min={0.1}
                        max={state.customModel.totalParamsB}
                        step={state.customModel.gguf ? 'any' : 0.1}
                        value={state.customModel.activeParamsB}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (Number.isFinite(v) && v >= 0.1) {
                            updateCustomModel({
                              activeParamsB: Math.min(v, state.customModel.totalParamsB),
                            });
                          }
                        }}
                        className="w-20 rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-right font-mono text-xs font-semibold text-[var(--color-text)]"
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center justify-between gap-1 text-xs">
                      <label htmlFor={customLayersId} className="text-[var(--color-text-muted)]">
                        Layers
                      </label>
                      <input
                        id={customLayersId}
                        type="number"
                        min={4}
                        max={256}
                        step={1}
                        value={state.customModel.layers}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (Number.isFinite(v) && v >= 4 && v <= 256)
                            updateCustomModel({ layers: Math.round(v) });
                        }}
                        className="w-20 rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-right font-mono text-xs font-semibold text-[var(--color-text)]"
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center justify-between gap-1 text-xs">
                      <label htmlFor={customHiddenId} className="text-[var(--color-text-muted)]">
                        Hidden Dim
                      </label>
                      <input
                        id={customHiddenId}
                        type="number"
                        min={512}
                        max={32768}
                        step={256}
                        value={state.customModel.hiddenDim}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (Number.isFinite(v) && v >= 512 && v <= 32768)
                            updateCustomModel({ hiddenDim: Math.round(v) });
                        }}
                        className="w-20 rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-right font-mono text-xs font-semibold text-[var(--color-text)]"
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center justify-between gap-1 text-xs">
                      <label htmlFor={customHeadsId} className="text-[var(--color-text-muted)]">
                        Q Heads
                      </label>
                      <input
                        id={customHeadsId}
                        type="number"
                        min={1}
                        max={256}
                        step={1}
                        value={state.customModel.numHeads}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (Number.isFinite(v) && v >= 1 && v <= 256)
                            updateCustomModel({ numHeads: Math.round(v) });
                        }}
                        className="w-20 rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-right font-mono text-xs font-semibold text-[var(--color-text)]"
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center justify-between gap-1 text-xs">
                      <label htmlFor={customKvHeadsId} className="text-[var(--color-text-muted)]">
                        KV Heads
                      </label>
                      <input
                        id={customKvHeadsId}
                        type="number"
                        min={1}
                        max={state.customModel.numHeads}
                        step={1}
                        value={state.customModel.numKvHeads}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (Number.isFinite(v) && v >= 1) {
                            updateCustomModel({
                              numKvHeads: Math.min(state.customModel.numHeads, Math.round(v)),
                            });
                          }
                        }}
                        className="w-20 rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-right font-mono text-xs font-semibold text-[var(--color-text)]"
                      />
                    </div>
                  </div>

                  <div className="col-span-2 flex items-center justify-between gap-2 text-xs">
                    <label htmlFor={customHeadDimId} className="text-[var(--color-text-muted)]">
                      Head Dim (d_head)
                    </label>
                    <input
                      id={customHeadDimId}
                      type="number"
                      min={32}
                      max={512}
                      step={16}
                      value={state.customModel.headDim}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (Number.isFinite(v) && v >= 32 && v <= 512)
                          updateCustomModel({ headDim: Math.round(v) });
                      }}
                      className="w-20 rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-right font-mono text-xs font-semibold text-[var(--color-text)]"
                    />
                  </div>
                </div>

                <div className="flex gap-1.5" role="group" aria-label="Custom attention type">
                  {(['mha', 'gqa', 'mqa', 'mla'] as const).map((attn) => {
                    const active = state.customModel.attentionType === attn;
                    return (
                      <button
                        key={attn}
                        type="button"
                        aria-pressed={active}
                        onClick={() => updateCustomModel({ attentionType: attn as AttentionType })}
                        className={`min-h-[32px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-semibold uppercase ${
                          active
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                            : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                        }`}
                      >
                        {attn}
                      </button>
                    );
                  })}
                </div>
              </div>
            </details>
          )}
          <div>
            <div className="tw-between tw-device-label">
              <span>
                Hardware{' '}
                {state.gpuId === DEFAULT_CALCULATOR_STATE.gpuId && !modified && !embedMode && (
                  <small className="tw-example-tag">Example</small>
                )}
              </span>
              {(validGpuCounts.length > 1 || state.gpuCount > 1) && (
                <div className="tw-actions">
                  <label
                    htmlFor={gpuCountSelectId}
                    className="text-xs text-[var(--color-text-muted)]"
                  >
                    {activeGpu.isClusterableCpu ? 'Nodes' : 'GPUs'}
                  </label>
                  <select
                    id={gpuCountSelectId}
                    value={state.gpuCount}
                    onChange={(e) =>
                      updateState({
                        gpuCount: Number(e.target.value),
                        offloadLayers: 0,
                        moeOffloadLayers: 0,
                      })
                    }
                    className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 font-mono text-xs font-bold text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                  >
                    {(validGpuCounts.includes(state.gpuCount)
                      ? validGpuCounts
                      : [...validGpuCounts, state.gpuCount].sort((a, b) => a - b)
                    ).map((cnt) => {
                      const suffix =
                        activeGpu.id === 'dgx-spark-128'
                          ? cnt === 2
                            ? ' (ConnectX-7)'
                            : cnt === 3
                              ? ' (Direct ring)'
                              : cnt === 4
                                ? ' (200G QSFP)'
                                : ''
                          : activeGpu.isAppleSilicon && cnt > 1
                            ? cnt >= 8
                              ? ' (Exo / MLX)'
                              : ' (TB / RDMA)'
                            : activeGpu.isClusterableCpu && cnt > 1
                              ? ' (Cluster)'
                              : '';
                      return (
                        <option key={cnt} disabled={!validGpuCounts.includes(cnt)} value={cnt}>
                          {cnt}x{suffix}
                        </option>
                      );
                    })}
                  </select>
                  {activeGpu.id === 'dgx-spark-128' && (
                    <InfoTip
                      align="right"
                      label="DGX Spark Clustering"
                      body="2x direct ConnectX-7 cable · 3x direct ring · 4x via 200G QSFP switch"
                    />
                  )}
                  {activeGpu.isAppleSilicon &&
                    activeGpu.maxClusterNodes &&
                    activeGpu.maxClusterNodes >= 16 && (
                      <InfoTip
                        align="right"
                        label="Mac mini Clustering"
                        body="Stack 2x to 64x Mac minis over Thunderbolt 4/5 or 10GbE using Exo, MLX distributed, or llama.cpp RPC to run frontier 400B–700B+ models."
                      />
                    )}
                  {activeGpu.isClusterableCpu && (
                    <InfoTip
                      align="right"
                      label="x86 Mini-PC CPU Clustering"
                      body="Cluster 2x to 64x x86 mini PCs (e.g. 40x Intel N150 = 480 GB RAM / 1,320 GB/s aggregate DDR5) over 10 Gbps USB 3.2 DbC or Ethernet. Collective AllReduce latency depends directly on link speed."
                    />
                  )}
                </div>
              )}
            </div>
            <GpuPicker
              availableIds={availableHardware}
              selectedGpuId={state.gpuId}
              resolvedGpu={activeGpu}
              customGpu={state.customGpu}
              onSelectPreset={(gpu) => {
                const allowedCounts = getValidGpuCounts(gpu);
                const prevIsCpuOrUnified = Boolean(activeGpu.isCpuOnly || activeGpu.isUnified);
                const nextIsCpuOrUnified = Boolean(gpu.isCpuOnly || gpu.isUnified);
                updateState({
                  gpuId: gpu.id,
                  gpuCount: allowedCounts.includes(state.gpuCount) ? state.gpuCount : 1,
                  clusterInterconnect: 'auto',
                  offloadLayers: 0,
                  moeOffloadLayers: 0,
                  ...(nextIsCpuOrUnified ? { kvStreaming: false, llamaMoeCache: false } : {}),
                  ...(prevIsCpuOrUnified !== nextIsCpuOrUnified ? { offloadTables: false } : {}),
                });
              }}
              onSelectCustom={() => {
                const prevIsCpuOrUnified = Boolean(activeGpu.isCpuOnly || activeGpu.isUnified);
                const nextIsCpuOrUnified = Boolean(
                  state.customGpu.isCpuOnly || state.customGpu.isUnified,
                );
                updateState({
                  gpuId: 'custom',
                  gpuCount: 1,
                  clusterInterconnect: 'auto',
                  offloadLayers: 0,
                  moeOffloadLayers: 0,
                  ...(nextIsCpuOrUnified ? { kvStreaming: false, llamaMoeCache: false } : {}),
                  ...(prevIsCpuOrUnified !== nextIsCpuOrUnified ? { offloadTables: false } : {}),
                });
              }}
            />

            {/* Contextual Cluster Interconnect Selector (ONLY when multi-node mini-PC / Unified AI Box / Mac / Custom cluster is active) */}
            {!isSingleNodeCpuOnly(activeGpu) &&
              state.gpuCount > 1 &&
              (activeGpu.isClusterableCpu || activeGpu.isUnified || state.gpuId === 'custom') && (
                <div className="mt-2 flex items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-1.5 text-xs">
                  <div className="flex items-center gap-1.5 text-[var(--color-text-muted)]">
                    <label
                      htmlFor={interconnectSelectId}
                      className="font-medium text-[var(--color-text)]"
                    >
                      Interconnect
                    </label>
                    <InfoTip
                      label="Cluster Interconnect Latency"
                      body="Distributed decode runs 2 AllReduces per layer. Switching from 1 Gbps LAN (~210 µs/hop) to 10 Gbps USB 3.2 DbC / 10GbE (~75 µs/hop) or Thunderbolt 5 (~18 µs/hop) dramatically cuts per-token sync latency."
                    />
                  </div>
                  <select
                    id={interconnectSelectId}
                    value={state.clusterInterconnect}
                    onChange={(e) =>
                      updateState({ clusterInterconnect: e.target.value as ClusterInterconnectId })
                    }
                    className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 font-mono text-xs font-semibold text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                  >
                    <option value="auto">
                      Auto (
                      {activeGpu.defaultInterconnect
                        ? CLUSTER_INTERCONNECTS.find((l) => l.id === activeGpu.defaultInterconnect)
                            ?.shortLabel
                        : activeGpu.isUnified
                          ? 'TB / RDMA'
                          : 'Default'}
                      )
                    </option>
                    {CLUSTER_INTERCONNECTS.map((link) => (
                      <option key={link.id} value={link.id}>
                        {link.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}

            {/* Custom / Mixed-GPU Inputs (ONLY shown when Custom Rig selected) */}
            {state.gpuId === 'custom' && (
              <div className="mt-2.5 grid grid-cols-2 gap-2.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
                <div>
                  <label
                    htmlFor={customGpuVramId}
                    className="block text-xs text-[var(--color-text-muted)]"
                  >
                    Memory / Node (GB)
                  </label>
                  <input
                    id={customGpuVramId}
                    type="number"
                    min={2}
                    max={4096}
                    step={1}
                    value={state.customGpu.vramGB}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v) && v >= 2 && v <= 4096) updateCustomGpu({ vramGB: v });
                    }}
                    className="mt-1 w-full rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1.5 font-mono text-xs font-semibold text-[var(--color-text)]"
                  />
                </div>
                <div>
                  <label
                    htmlFor={customGpuBwId}
                    className="block text-xs text-[var(--color-text-muted)]"
                  >
                    Bandwidth / Node (GB/s)
                  </label>
                  <input
                    id={customGpuBwId}
                    type="number"
                    min={15}
                    max={20000}
                    step={5}
                    value={state.customGpu.bandwidthGBs}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v) && v >= 15 && v <= 20000)
                        updateCustomGpu({ bandwidthGBs: v });
                    }}
                    className="mt-1 w-full rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1.5 font-mono text-xs font-semibold text-[var(--color-text)]"
                  />
                </div>
                <div className="col-span-2 flex items-center justify-between gap-2 text-xs">
                  <span className="text-[var(--color-text-muted)]">Node memory type</span>
                  <div className="flex gap-1" role="group" aria-label="Custom node memory type">
                    {(
                      [
                        { id: 'gpu', label: 'Dedicated' },
                        { id: 'unified', label: 'Unified' },
                        { id: 'cpu', label: 'CPU RAM' },
                      ] as const
                    ).map((opt) => {
                      const active =
                        opt.id === 'cpu'
                          ? Boolean(state.customGpu.isCpuOnly)
                          : opt.id === 'unified'
                            ? !state.customGpu.isCpuOnly && state.customGpu.isUnified
                            : !state.customGpu.isCpuOnly && !state.customGpu.isUnified;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() =>
                            updateCustomGpu({
                              isCpuOnly: opt.id === 'cpu',
                              isUnified: opt.id === 'unified',
                            })
                          }
                          className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 font-mono text-[11px] font-semibold ${
                            active
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                              : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                          }`}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
          </div>
          {recovery && (
            <CalculatorRecovery
              id={recoveryId}
              state={state}
              current={breakdown}
              pool={pool}
              apply={(patch, label) => {
                updateState(patch, null, label);
                requestAnimationFrame(() => focusCalculatorSection(resultId));
              }}
            />
          )}
          {!unsupported && <CalculatorMemorySettings {...memoryProps} />}
          {state.mode === 'inference' ? (
            <div>
              <div className="tw-fields">
                <div className="tw-field">
                  <div>
                    <label htmlFor={fieldId + 'runtime'}>Runtime</label>
                    <InfoTip
                      label="Runtime"
                      body="The software that runs your model. Switching it updates the available weight and cache formats."
                      align="left"
                    />
                  </div>
                  <select
                    id={fieldId + 'runtime'}
                    value={state.runtime}
                    disabled={Boolean(breakdown.resolvedModel.gguf) || !choices.runtimeIds.length}
                    onChange={(e) => updateState({ runtime: e.target.value as RuntimeEngine })}
                  >
                    {!choices.runtimeIds.includes(state.runtime) && (
                      <option value={state.runtime} disabled>
                        {state.runtime} · unavailable
                      </option>
                    )}
                    {RUNTIME_ENGINES.filter((rt) => choices.runtimeIds.includes(rt.id)).map(
                      (rt) => (
                        <option key={rt.id} value={rt.id}>
                          {rt.shortLabel}
                        </option>
                      ),
                    )}
                  </select>
                </div>
                <div className="tw-field">
                  <div>
                    <label htmlFor={fieldId + 'quantId'}>Weight format</label>
                    <InfoTip
                      label="Weight format"
                      body="Smaller formats save memory and can reduce quality. Native is the format the model was released in."
                      align="right"
                    />
                  </div>
                  <select
                    id={fieldId + 'quantId'}
                    value={state.quantId}
                    disabled={Boolean(breakdown.resolvedModel.gguf) || !choices.quantIds.length}
                    onChange={(e) => updateState({ quantId: e.target.value as QuantId })}
                  >
                    {!choices.quantIds.includes(state.quantId) && (
                      <option value={state.quantId} disabled>
                        {precision.shortLabel} · unavailable
                      </option>
                    )}
                    {choices.quantIds.map((id) => (
                      <option key={id} value={id}>
                        {breakdown.resolvedModel.gguf?.quantLabel ?? resolveQuantDisplay(id).shortLabel}
                        {!breakdown.resolvedModel.gguf && id === breakdown.nativeQuantId && id !== 'native' ? ' · native' : ''}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="tw-field">
                  <div>
                    <label htmlFor={fieldId + 'kvPrecisionId'}>KV cache</label>
                    <InfoTip
                      label="KV cache"
                      body="The cache stores information about earlier tokens. Lower precision can make room for longer conversations."
                      align="left"
                    />
                  </div>
                  <select
                    id={fieldId + 'kvPrecisionId'}
                    value={state.kvPrecisionId}
                    disabled={!choices.kvIds.length}
                    onChange={(e) =>
                      updateState({ kvPrecisionId: e.target.value as KvPrecisionId })
                    }
                  >
                    {!choices.kvIds.includes(state.kvPrecisionId) && (
                      <option value={state.kvPrecisionId} disabled>
                        {state.kvPrecisionId} · unavailable
                      </option>
                    )}
                    {KV_PRECISIONS.filter((kv) => choices.kvIds.includes(kv.id)).map((kv) => (
                      <option key={kv.id} value={kv.id}>
                        {kv.shortLabel}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="tw-field">
                  <div>
                    <label htmlFor={fieldId + 'batchSize'}>Concurrent users</label>
                    <InfoTip
                      label="Concurrent users"
                      body="The number of requests served at the same time. Context is the allowance for each user."
                      align="right"
                    />
                  </div>
                  <select
                    id={fieldId + 'batchSize'}
                    value={state.batchSize}
                    disabled={choices.maxBatch === 1 && state.batchSize === 1}
                    onChange={(e) => updateState({ batchSize: Number(e.target.value) })}
                  >
                    {batchOptions
                      .filter((n) => n <= choices.maxBatch || n === state.batchSize)
                      .map((n) => (
                        <option key={n} value={n} disabled={n > choices.maxBatch}>
                          {n}
                          {n > choices.maxBatch ? ' · unavailable' : ''}
                        </option>
                      ))}
                  </select>
                </div>
              </div>
              {breakdown.resolvedModel.gguf && (
                <p className="tw-note">
                  This GGUF contains{' '}
                  {breakdown.resolvedModel.gguf.quantLabel ??
                    getQuantFormat(breakdown.resolvedModel.gguf.quantId).shortLabel} weights. Use
                  llama.cpp with one user or choose another file above.
                </p>
              )}
              {!unsupported && (
                <CalculatorComparison
                  state={state}
                  current={breakdown}
                  pool={pool}
                  apply={(patch, label) => updateState(patch, null, label)}
                />
              )}
              {breakdown.upcastWarning && (
                <p
                  role="status"
                  className="mt-2 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/50 bg-[var(--color-warning-subtle)] px-2.5 py-1.5 text-[11px] leading-snug text-[var(--color-text)]"
                >
                  <strong className="font-semibold text-[var(--color-domain-5)]">Note:</strong>{' '}
                  {breakdown.upcastWarning}
                </p>
              )}
              {breakdown.hardwarePrecisionWarning && (
                <p
                  role="status"
                  className="mt-1.5 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/50 bg-[var(--color-warning-subtle)] px-2.5 py-1.5 text-[11px] leading-snug text-[var(--color-text)]"
                >
                  <strong className="font-semibold text-[var(--color-domain-5)]">Hardware:</strong>{' '}
                  {breakdown.hardwarePrecisionWarning}
                </p>
              )}
            </div>
          ) : (
            <div className="flex flex-col gap-2.5">
              {state.mode !== 'full_ft' && (
                <div>
                  <span className="block text-xs font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                    LoRA rank
                  </span>
                  <div className="mt-1.5 flex gap-1.5" role="group" aria-label="LoRA rank">
                    {LORA_RANKS.map((rank) => {
                      const active = state.loraRank === rank;
                      return (
                        <button
                          key={rank}
                          type="button"
                          aria-pressed={active}
                          onClick={() => updateState({ loraRank: rank })}
                          className={`min-h-[36px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-bold ${
                            active
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                              : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                          }`}
                        >
                          r={rank}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="flex items-center justify-between gap-3 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2">
                <span className="text-xs font-semibold text-[var(--color-text)]">
                  Gradient Checkpointing{' '}
                  <span className="font-normal text-[var(--color-text-muted)]">
                    (recomputes layers)
                  </span>
                </span>
                <button
                  type="button"
                  aria-pressed={state.gradCheckpointing}
                  onClick={() => updateState({ gradCheckpointing: !state.gradCheckpointing })}
                  className={`min-h-[30px] min-w-[52px] shrink-0 cursor-pointer rounded-full border px-2.5 font-mono text-xs font-bold ${
                    state.gradCheckpointing
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {state.gradCheckpointing ? 'ON' : 'OFF'}
                </button>
              </div>

              <div className="flex items-center justify-between gap-3 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="text-xs font-semibold text-[var(--color-text)]">
                    Chunked CE{' '}
                    <span className="font-normal text-[var(--color-text-muted)]">
                      {activeGpu.isAppleSilicon
                        ? '(MLX fused CE + Metal SDPA)'
                        : '(Liger / Unsloth + FlashAttn)'}
                    </span>
                  </span>
                  <InfoTip
                    label="Chunked Cross-Entropy & FlashAttention-2"
                    body="ON chunks the FP32 [B, S, Vocab] logits tensor (Liger / Unsloth) and uses O(S) FlashAttention-2. Turn OFF to model standard PyTorch unchunked FP32 logits (e.g. 2.0 GB at 2K and 63 GB at 64K for 262K vocabs)."
                  />
                </div>
                <button
                  type="button"
                  aria-pressed={state.flashAttnChunkedCe}
                  onClick={() => updateState({ flashAttnChunkedCe: !state.flashAttnChunkedCe })}
                  className={`min-h-[30px] min-w-[52px] shrink-0 cursor-pointer rounded-full border px-2.5 font-mono text-xs font-bold ${
                    state.flashAttnChunkedCe
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {state.flashAttnChunkedCe ? 'ON' : 'OFF'}
                </button>
              </div>
            </div>
          )}

          <TokenControl
            key={state.modelId}
            value={state.contextLength}
            max={choices.maxContext}
            label={tokenLabel}
            onChange={(contextLength) => updateState({ contextLength })}
          />
          <div className="tw-advanced">
            <div className="tw-between">
              <button
                type="button"
                className="tw-action"
                aria-expanded={showAdvanced}
                onClick={() => setShowAdvanced((v) => !v)}
              >
                <ToolIcon name="settings" />
                Advanced <ToolIcon name="down" />
              </button>
              <select
                className="tw-examples"
                aria-label="Load example setup"
                value={activeScenarioId ?? ''}
                onChange={(e) => {
                  const selected = showcaseScenarios.find((s) => s.id === e.target.value);
                  if (selected) updateState(selected.state, selected.id);
                }}
              >
                <option value="" disabled>
                  Examples
                </option>
                {showcaseScenarios.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
            </div>
            {!showAdvanced && advancedSummary.length > 0 && (
              <p className="tw-note">{advancedSummary.join(' · ')}</p>
            )}
            {showAdvanced && (
              <div className="mt-3 flex flex-col gap-3.5 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
                {state.mode === 'inference' ? (
                  <>
                    {!!state.hostReserveGiB && state.mode === 'inference' && (
                      <p className="text-xs text-[var(--color-text-muted)]">
                        This setup reserves {round2(state.hostReserveGiB)} GiB of host RAM for the
                        OS.{' '}
                        <button
                          type="button"
                          className="underline"
                          onClick={() => updateState({ hostReserveGiB: undefined })}
                        >
                          Remove host reserve
                        </button>
                      </p>
                    )}
                    {state.gpuReservesGiB && state.mode === 'inference' && (
                      <p className="text-xs text-[var(--color-text-muted)]">
                        OS and display reserves in GPU order are {state.gpuReservesGiB.join(', ')}{' '}
                        GiB.{' '}
                        <button
                          type="button"
                          className="underline"
                          onClick={() => updateState({ gpuReservesGiB: undefined })}
                        >
                          Remove GPU reserves
                        </button>
                      </p>
                    )}
                    {!!state.gpuReserveGiB && state.mode === 'inference' && (
                      <p className="text-xs text-[var(--color-text-muted)]">
                        This setup reserves {state.gpuReserveGiB} GiB for the OS and display.{' '}
                        <button
                          type="button"
                          className="underline"
                          onClick={() => updateState({ gpuReserveGiB: undefined })}
                        >
                          Remove reserve
                        </button>
                      </p>
                    )}
                    {breakdown.cpuFriendlyHint && (
                      <div className="tw-note">
                        <p>
                          CPU alternative ·{' '}
                          {breakdown.cpuFriendlyHint.fitsAtCurrentQuant
                            ? breakdown.cpuFriendlyHint.currentRamGB + ' GiB RAM with these weights'
                            : breakdown.cpuFriendlyHint.q4RamGB + ' GiB RAM with Q4_K_M'}
                        </p>
                        <button
                          className="tw-action tw-bordered"
                          type="button"
                          onClick={() => {
                            const hint = breakdown.cpuFriendlyHint!;
                            updateState(
                              {
                                gpuId: hint.targetCpuId,
                                gpuCount: 1,
                                offloadLayers: 0,
                                offloadTables: false,
                                runtime: 'llamacpp',
                                ...(hint.fitsAtCurrentQuant ? {} : { quantId: 'q4_k_m' }),
                              },
                              null,
                              hint.targetCpuShortName,
                            );
                          }}
                        >
                          Test on {breakdown.cpuFriendlyHint.targetCpuShortName}
                        </button>
                        {breakdown.cpuFriendlyHint.suggestQuantSwitch && (
                          <button
                            className="tw-action tw-bordered"
                            type="button"
                            onClick={() => updateState({ quantId: 'q4_k_m' })}
                          >
                            Try Q4_K_M ({breakdown.cpuFriendlyHint.q4RamGB} GiB)
                          </button>
                        )}
                      </div>
                    )}
                    {breakdown.isMoeExpertOffloadActive &&
                      choices.runtimeIds.includes('strata') && (
                        <button
                          className="tw-action tw-bordered"
                          type="button"
                          onClick={() =>
                            updateState(
                              {
                                runtime: 'strata',
                                llamaMoeCache: false,
                                offloadLayers: 0,
                                moeOffloadLayers: 0,
                                offloadTables: breakdown.sparseTableGB > 0,
                              },
                              null,
                              'Stream experts with Strata',
                            )
                          }
                        >
                          Try Strata streaming
                        </button>
                      )}
                    {/* Engine-Specific Controls */}
                    {activeGpu.isUnified && state.runtime !== 'strata' ? (
                      <p className="tw-note">
                        The CPU and GPU share memory. Use the memory pool setting beside the result
                        to adjust the reserve.
                      </p>
                    ) : activeGpu.isCpuOnly ? (
                      <p className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
                        Pure CPU mode runs all {breakdown.resolvedModel.layers} layers in system RAM
                        (<code className="font-mono text-[var(--color-accent-text)]">-ngl 0</code>).
                      </p>
                    ) : state.runtime === 'strata' ? (
                      breakdown.isMoeStreamingMode ? (
                        <div className="flex flex-col gap-2.5">
                          <div className="flex items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-2 text-xs">
                            <div className="min-w-0">
                              <span className="font-semibold text-[var(--color-text)]">
                                KV Streaming{' '}
                                <code className="font-mono text-[11px] font-normal text-[var(--color-accent-text)]">
                                  --kv-streaming
                                </code>
                              </span>
                              <p className="mt-0.5 text-[11px] text-[var(--color-text-muted)]">
                                {state.contextLength > STRATA_KV_RESIDENT_TOKENS
                                  ? `Keeps ${formatContextLabel(STRATA_KV_RESIDENT_TOKENS)} KV in VRAM and streams older pages from RAM to preserve hot-expert cache.`
                                  : `Activates automatically above ${formatContextLabel(STRATA_KV_RESIDENT_TOKENS)} context.`}
                              </p>
                            </div>
                            <button
                              type="button"
                              aria-pressed={state.kvStreaming}
                              onClick={() => updateState({ kvStreaming: !state.kvStreaming })}
                              className={`min-h-[28px] min-w-[48px] shrink-0 cursor-pointer rounded-full border px-2.5 font-mono text-xs font-bold ${
                                state.kvStreaming
                                  ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-[var(--color-bg)]'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                              }`}
                            >
                              {state.kvStreaming ? 'ON' : 'OFF'}
                            </button>
                          </div>
                        </div>
                      ) : (
                        <p className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
                          {breakdown.strataUnsupportedReason ??
                            'Strata dynamic expert streaming applies to MoE models on discrete GPUs.'}
                        </p>
                      )
                    ) : !isServingRuntime ? (
                      <div className="flex flex-col gap-3">
                        {state.runtime === 'llamacpp' &&
                          breakdown.resolvedModel.isMoE &&
                          !activeGpu.isUnified &&
                          breakdown.routedExpertsGB > 0.1 && (
                            <div className="flex flex-col gap-2.5">
                              <div>
                                <div className="flex items-center gap-1.5">
                                  <span className="text-xs font-semibold text-[var(--color-text-muted)]">
                                    MoE Cache / Offload Mode (llama.cpp)
                                  </span>
                                  <InfoTip
                                    label="llama.cpp ClassLRU GPU MoE Cache (v1.0+)"
                                    body="Static --n-cpu-moe pins fixed expert layers to CPU RAM. GPU LRU Cache (--moe-cache-mib, llama.cpp v1.0.0+ b12191+) dynamically caches hot experts in leftover GPU VRAM and maps cold experts from RAM/NVMe via --load-mode mmap."
                                  />
                                </div>
                                <div
                                  className="mt-1.5 flex gap-1.5"
                                  role="group"
                                  aria-label="llama.cpp MoE mode"
                                >
                                  <button
                                    type="button"
                                    aria-pressed={!state.llamaMoeCache}
                                    onClick={() => updateState({ llamaMoeCache: false })}
                                    className={`min-h-[32px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 font-mono text-[11px] font-semibold ${
                                      !state.llamaMoeCache
                                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                                    }`}
                                  >
                                    Static (--n-cpu-moe)
                                  </button>
                                  <button
                                    type="button"
                                    aria-pressed={state.llamaMoeCache}
                                    onClick={() =>
                                      updateState({
                                        llamaMoeCache: true,
                                        offloadLayers: 0,
                                        moeOffloadLayers: 0,
                                        ...(breakdown.sparseTableGB > 0
                                          ? { offloadTables: true }
                                          : {}),
                                      })
                                    }
                                    className={`min-h-[32px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 font-mono text-[11px] font-semibold ${
                                      state.llamaMoeCache
                                        ? 'border-[var(--color-domain-7)] bg-[var(--color-domain-7)] text-[var(--color-bg)]'
                                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-7)]'
                                    }`}
                                  >
                                    GPU LRU (--moe-cache-mib)
                                  </button>
                                </div>
                              </div>

                              {state.llamaMoeCache ? (
                                <div className="flex flex-col gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-2 text-xs">
                                  <p className="font-mono text-[11px] text-[var(--color-text-muted)]">
                                    Auto-tuned:{' '}
                                    <span className="text-[var(--color-accent-text)]">
                                      --moe-cache-mib {breakdown.llamaMoeCacheMib}{' '}
                                      --moe-cache-cpu-share{' '}
                                      {breakdown.llamaMoeCacheCpuShare.toFixed(2)}
                                    </span>
                                  </p>
                                </div>
                              ) : (
                                <div>
                                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                                    <label
                                      htmlFor={moeOffloadSliderId}
                                      className="font-medium text-[var(--color-text-muted)]"
                                    >
                                      MoE Experts to RAM ({state.moeOffloadLayers}/
                                      {breakdown.resolvedModel.layers}L ·{' '}
                                      <code className="font-mono text-[var(--color-accent-text)]">
                                        --n-cpu-moe
                                      </code>
                                      )
                                    </label>
                                    <div className="flex items-center gap-2">
                                      <span className="font-mono font-semibold text-[var(--color-text)]">
                                        {state.moeOffloadLayers > 0
                                          ? `${breakdown.displayOffloadedMoeGB} GB MoE`
                                          : 'All on GPU'}
                                      </span>
                                      {state.moeOffloadLayers > 0 && (
                                        <button
                                          type="button"
                                          onClick={() => updateState({ moeOffloadLayers: 0 })}
                                          className="cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)] hover:border-[var(--color-accent)]"
                                        >
                                          Reset
                                        </button>
                                      )}
                                    </div>
                                  </div>
                                  <input
                                    id={moeOffloadSliderId}
                                    type="range"
                                    min={0}
                                    max={breakdown.resolvedModel.layers}
                                    step={1}
                                    value={Math.min(
                                      state.moeOffloadLayers,
                                      breakdown.resolvedModel.layers,
                                    )}
                                    onChange={(e) =>
                                      updateState({
                                        moeOffloadLayers: Number(e.target.value),
                                        offloadLayers: 0,
                                        llamaMoeCache: false,
                                      })
                                    }
                                    className="vdb-range mt-1.5 w-full"
                                  />
                                  <p className="mt-1 text-[11px] text-[var(--color-text-muted)]">
                                    Keeps attention, shared experts &amp; KV cache 100% on GPU (
                                    {round2(breakdown.routedExpertPerLayerGB)} GB/L routed experts).
                                  </p>
                                </div>
                              )}
                            </div>
                          )}

                        {!(
                          state.runtime === 'llamacpp' &&
                          state.llamaMoeCache &&
                          breakdown.resolvedModel.isMoE &&
                          !activeGpu.isUnified
                        ) && (
                          <div>
                            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                              <label
                                htmlFor={offloadSliderId}
                                className="font-medium text-[var(--color-text-muted)]"
                              >
                                Whole-Layer Offload ({state.offloadLayers}/
                                {breakdown.resolvedModel.layers} layers · {layerWeightLabel})
                              </label>
                              <div className="flex items-center gap-2">
                                <span className="font-mono font-semibold text-[var(--color-text)]">
                                  {ramOffload ? `${ramOffload} ${offloadUnit} RAM` : 'All on GPU'}
                                </span>
                                {state.offloadLayers > 0 && (
                                  <button
                                    type="button"
                                    onClick={() => updateState({ offloadLayers: 0 })}
                                    className="cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)] hover:border-[var(--color-accent)]"
                                  >
                                    Reset (0L)
                                  </button>
                                )}
                              </div>
                            </div>
                            <input
                              id={offloadSliderId}
                              type="range"
                              min={0}
                              max={breakdown.resolvedModel.layers}
                              step={1}
                              value={Math.min(state.offloadLayers, breakdown.resolvedModel.layers)}
                              onChange={(e) =>
                                updateState({
                                  offloadLayers: Number(e.target.value),
                                  moeOffloadLayers: 0,
                                  llamaMoeCache: false,
                                })
                              }
                              className="vdb-range mt-1.5 w-full"
                            />
                          </div>
                        )}

                        {state.runtime === 'llamacpp' && state.kvStreaming && (
                          <button
                            type="button"
                            className="tw-action tw-bordered"
                            onClick={() => updateState({ kvStreaming: false })}
                          >
                            Turn off hypothetical cache split
                          </button>
                        )}
                      </div>
                    ) : (
                      <div className="grid grid-cols-2 gap-3">
                        <div>
                          <div className="flex justify-between text-xs">
                            <label
                              htmlFor={memUtilSliderId}
                              className="text-[var(--color-text-muted)]"
                            >
                              GPU memory limit
                            </label>
                            <span className="font-mono font-semibold text-[var(--color-text)]">
                              {Math.round(state.gpuMemUtil * 100)}%
                            </span>
                          </div>
                          <input
                            id={memUtilSliderId}
                            data-tool-control="util"
                            type="range"
                            min={70}
                            max={98}
                            step={2}
                            value={Math.round(state.gpuMemUtil * 100)}
                            onChange={(e) =>
                              updateState({ gpuMemUtil: Number(e.target.value) / 100 })
                            }
                            className="vdb-range mt-1.5 w-full"
                          />
                        </div>
                        <div>
                          <div className="flex justify-between text-xs">
                            <label
                              htmlFor={prefixSliderId}
                              className="text-[var(--color-text-muted)]"
                            >
                              Shared prefix
                            </label>
                            <span className="font-mono font-semibold text-[var(--color-text)]">
                              {Math.round(state.prefixCacheShare * 100)}%
                            </span>
                          </div>
                          <input
                            id={prefixSliderId}
                            disabled={
                              state.batchSize === 1 || !canShareServingPrefix(state.runtime)
                            }
                            type="range"
                            min={0}
                            max={75}
                            step={5}
                            value={Math.round(state.prefixCacheShare * 100)}
                            onChange={(e) =>
                              updateState({ prefixCacheShare: Number(e.target.value) / 100 })
                            }
                            className="vdb-range mt-1.5 w-full"
                          />
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    {/* Training Advanced Controls */}
                    {state.mode !== 'full_ft' && (
                      <div>
                        <span className="block text-xs font-semibold text-[var(--color-text-muted)]">
                          LoRA Target Modules
                        </span>
                        <div
                          className="mt-1.5 flex gap-1.5"
                          role="group"
                          aria-label="LoRA target modules"
                        >
                          {(
                            [
                              { id: 'all_linear', label: 'All Linear (QKV+MLP)' },
                              { id: 'attention_only', label: 'Attention Only' },
                            ] as const
                          ).map((opt) => {
                            const active = state.loraTargets === opt.id;
                            return (
                              <button
                                key={opt.id}
                                type="button"
                                aria-pressed={active}
                                onClick={() => updateState({ loraTargets: opt.id as LoraTargets })}
                                className={`min-h-[34px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 text-xs font-medium ${
                                  active
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
                                }`}
                              >
                                {opt.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    <div>
                      <span className="block text-xs font-semibold text-[var(--color-text-muted)]">
                        {activeGpu.isAppleSilicon ? 'Optimizer (MLX)' : 'Optimizer'}
                      </span>
                      <div className="mt-1.5 flex gap-1.5" role="group" aria-label="Optimizer">
                        {(activeGpu.isAppleSilicon
                          ? ([
                              { id: 'adamw_fp32', label: 'AdamW (FP32)' },
                              { id: 'adamw_8bit', label: 'Adafactor (Low-Mem)' },
                              { id: 'sgd', label: 'SGD' },
                            ] as const)
                          : ([
                              { id: 'adamw_fp32', label: 'AdamW FP32' },
                              { id: 'adamw_8bit', label: '8-bit AdamW' },
                              { id: 'sgd', label: 'SGD' },
                            ] as const)
                        ).map((opt) => {
                          const active = state.optimizer === opt.id;
                          return (
                            <button
                              key={opt.id}
                              type="button"
                              aria-pressed={active}
                              onClick={() => updateState({ optimizer: opt.id as OptimizerType })}
                              className={`min-h-[34px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 text-xs font-semibold ${
                                active
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
                              }`}
                            >
                              {opt.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {activeGpu.isAppleSilicon && state.gpuCount === 1 ? (
                      <p className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
                        Single Apple Silicon Mac trains directly on Unified Memory via{' '}
                        <strong className="text-[var(--color-text)]">MLX</strong> (no CUDA
                        bitsandbytes or DeepSpeed ZeRO needed).
                      </p>
                    ) : (
                      <div>
                        <div className="flex items-center gap-1.5">
                          <span className="text-xs font-semibold text-[var(--color-text-muted)]">
                            {activeGpu.isAppleSilicon
                              ? 'MLX Distributed Sharding'
                              : 'Multi-GPU Sharding'}
                            {state.gpuCount === 1 && (
                              <span className="ml-1 font-normal text-[var(--color-text-subtle)]">
                                (applies at Qty ≥ 2)
                              </span>
                            )}
                          </span>
                          <InfoTip
                            label={
                              activeGpu.isAppleSilicon
                                ? 'MLX Distributed (Thunderbolt / RDMA)'
                                : 'DDP vs ZeRO-2 vs ZeRO-3 / FSDP'
                            }
                            body={
                              activeGpu.isAppleSilicon
                                ? 'Distributes training across multiple Macs using mlx.distributed over Thunderbolt / RDMA.'
                                : 'DDP replicates full weights, gradients, and optimizer states on every GPU. ZeRO-2 shards optimizer states and gradients. ZeRO-3 / FSDP shards weights as well.'
                            }
                          />
                        </div>
                        <div
                          className="mt-1.5 flex gap-1.5"
                          role="group"
                          aria-label="Sharding strategy"
                        >
                          {(activeGpu.isAppleSilicon
                            ? ([
                                { id: 'none', label: 'Replicated' },
                                { id: 'zero2', label: 'MLX Ring' },
                                { id: 'zero3', label: 'MLX Full Shard' },
                              ] as const)
                            : ([
                                { id: 'none', label: 'DDP' },
                                { id: 'zero2', label: 'ZeRO-2' },
                                { id: 'zero3', label: 'ZeRO-3 / FSDP' },
                              ] as const)
                          ).map((sh) => {
                            const active = state.sharding === sh.id;
                            return (
                              <button
                                key={sh.id}
                                type="button"
                                aria-pressed={active}
                                onClick={() => updateState({ sharding: sh.id as ShardingStrategy })}
                                className={`min-h-[34px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 text-xs font-semibold ${
                                  active
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
                                }`}
                              >
                                {sh.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    <div>
                      <span className="block text-xs font-semibold text-[var(--color-text-muted)]">
                        Micro-Batch per GPU
                      </span>
                      <div
                        className="mt-1.5 flex flex-wrap gap-1"
                        role="group"
                        aria-label="Micro-batch size"
                      >
                        {[1, 2, 4, 8, 16, 32].map((b) => {
                          const active = state.batchSize === b;
                          return (
                            <button
                              key={b}
                              type="button"
                              aria-pressed={active}
                              onClick={() => updateState({ batchSize: b })}
                              className={`min-h-[32px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-semibold ${
                                active
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
                              }`}
                            >
                              {b}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        </section>

        <section
          id={resultId}
          tabIndex={-1}
          className="tw-output"
          aria-label="Memory estimate"
          data-tool-result={result}
          data-tone={tone}
        >
          <div className="tw-between tw-output-top">
            <h2>
              <ToolIcon name="chip" />
              {state.gpuCount > 1 ? state.gpuCount + ' × ' : ''}
              {activeGpu.shortName}
            </h2>
            <span className="tw-status" role="status">
              <ToolIcon name={tone === 'fit' ? 'check' : 'warn'} />
              {fit}
              <span className="sr-only">
                {unsupported
                  ? breakdown.unsupportedReason
                  : breakdown.totalVramGB + ' of ' + breakdown.usableGpuCapacityGB + ' GiB'}
              </span>
            </span>
          </div>
          {adjustment && (
            <div className="tw-auto" role="status">
              <span>{adjustment.message}</span>
              <button type="button" onClick={undoAdjustment}>
                Undo
              </button>
            </div>
          )}
          {unsupported ? (
            <div className="tw-alert">
              <h3>This combination can’t be verified</h3>
              <p>{breakdown.unsupportedReason}</p>
              {compatibleSetup && (
                <>
                  <p className="tw-note">
                    {compatibleSetup.label}
                    {!compatibleSetup.fits && ' · Supported, but still exceeds available memory.'}
                  </p>
                  <button type="button" className="tw-primary" onClick={() => updateState({})}>
                    {compatibleSetup.fits
                      ? 'Use compatible settings'
                      : 'Check memory with these settings'}
                  </button>
                </>
              )}
              <button type="button" className="tw-action" onClick={handleReset}>
                Restore defaults
              </button>
            </div>
          ) : (
            <>
              <div className="tw-gauge">
                <div className="tw-between">
                  <span>
                    Estimated {pool} {state.gpuCount > 1 ? 'across all devices' : 'needed'}
                  </span>
                  {failed ? (
                    <span className="calc-short">
                      {host?.status === 'oom'
                        ? 'RAM · '
                        : limit
                          ? 'GPU ' + (limit.limitingSlot + 1) + ' · '
                          : ''}
                      {shortage}
                    </span>
                  ) : (
                    <span>
                      {limit ? 'Peak device' : 'Used'} · {breakdown.utilizationPct}%
                    </span>
                  )}
                </div>
                <div className="tw-total">
                  <strong>{breakdown.totalVramGB}</strong>
                  <span>/ {breakdown.usableGpuCapacityGB} GiB usable</span>
                  <InfoTip
                    label="Binary GiB & Usable Pool"
                    body="Memory uses binary gibibytes (1 GiB = 1024^3 bytes), while Hugging Face file sizes often display decimal GB. Unified and CPU RAM systems reserve part of memory for the OS by default."
                  />
                </div>
                <div className="tw-meter" aria-hidden="true">
                  {memoryLayers
                    .filter((layer) => layer.gb > 0)
                    .map((layer) => (
                      <span
                        key={layer.id}
                        style={{ width: layer.pctOfTank + '%', background: layer.color }}
                      />
                    ))}
                  {limitMarkerPct < 100 && <i style={{ left: limitMarkerPct + '%' }} />}
                </div>
                <dl className="tw-legend">
                  {memoryLayers
                    .filter((layer) => layer.gb > 0)
                    .map((layer) => (
                      <div key={layer.id}>
                        <dt>
                          <i style={{ background: layer.color }} />
                          {layer.label}
                        </dt>
                        <dd>
                          {round2(layer.gb) || '<0.01'} <small>GiB</small>
                        </dd>
                      </div>
                    ))}
                </dl>
                <CalculatorReceipt
                  state={state}
                  current={breakdown}
                  pool={pool}
                  layers={memoryLayers}
                  placement={placement}
                />
              </div>
              {limit && limit.hostLayers !== breakdown.resolvedModel.layers && (
                <div className="tw-devices">
                  <p>GPU {limit.limitingSlot + 1} limits this split</p>
                  {limit.devices.map(({ memory }, i) => (
                    <div key={i} data-limiting={i === limit.limitingSlot}>
                      <span>GPU {i + 1}</span>
                      <span className="tw-mini">
                        <i
                          style={{
                            width:
                              Math.min(
                                100,
                                (100 * memory.requiredBytes) /
                                  Math.max(1, memory.budget.usableBytes),
                              ) + '%',
                          }}
                        />
                      </span>
                      <span>
                        {round2(memory.requiredBytes / GIB)} /{' '}
                        {round2(memory.budget.usableBytes / GIB)} GiB
                      </span>
                    </div>
                  ))}
                </div>
              )}
              {showPlacement && <CalculatorHostMemory {...memoryProps} resultId={resultId} />}
              {failed ? (
                <div className="calc-issue">
                  <p className="tw-note">
                    {host?.status === 'oom'
                      ? 'The CPU needs more system RAM for this setup.'
                      : limit
                        ? 'Each GPU needs enough space for its share of the model.'
                        : breakdown.gpuWeightsGB > breakdown.usableGpuCapacityGB
                          ? 'The weights alone exceed available memory. Shortening the context won’t be enough.'
                          : state.mode === 'inference'
                            ? 'The weights, cache and runtime need more memory than is available.'
                            : 'Training this model needs more memory than is available.'}
                  </p>
                  <button
                    type="button"
                    className="tw-action tw-bordered"
                    onClick={() => focusCalculatorSection(recoveryId)}
                  >
                    <ToolIcon name="arrow" /> Make it fit
                  </button>
                </div>
              ) : (
                <dl className="tw-metrics">
                  <div>
                    <dt>{limit ? 'Limiting GPU free' : 'Memory free'}</dt>
                    <dd>
                      {round2(margin)} <small>GiB</small>
                    </dd>
                  </div>
                  {breakdown.maxSafeContextTokens > 0 && (
                    <div>
                      <dt>
                        {state.mode !== 'inference'
                          ? 'Max sequence'
                          : multiUser
                            ? 'Max per user'
                            : 'Max context'}
                      </dt>
                      <dd
                        title={breakdown.maxSafeContextTokens.toLocaleString('en-US') + ' tokens'}
                      >
                        {formatContextLabel(breakdown.maxSafeContextTokens)}
                      </dd>
                    </div>
                  )}
                  {state.mode !== 'inference' ? (
                    <div>
                      <dt>Trainable</dt>
                      <dd>
                        {breakdown.trainableParamsM >= 1000
                          ? round2(breakdown.trainableParamsM / 1000) + 'B'
                          : breakdown.trainableParamsM + 'M'}
                      </dd>
                    </div>
                  ) : (
                    speed !== null && (
                      <div>
                        <dt>{multiUser ? 'Speed per user' : 'Est. speed'} · full context</dt>
                        <dd>
                          {speed} <small>tok/s</small>
                        </dd>
                      </div>
                    )
                  )}
                </dl>
              )}
              {multiUser && !failed && speed !== null && breakdown.batchedTokPerSec !== null && (
                <p className="tw-note">
                  Estimated total across {state.batchSize} users · {breakdown.batchedTokPerSec}{' '}
                  tok/s
                </p>
              )}
              {!showPlacement && <CalculatorHostMemory {...memoryProps} resultId={resultId} />}
              {/* Contextual Unified / CPU System RAM Pool Toggle (ONLY when Unified or CPU RAM selected) */}
              {(breakdown.isUnifiedSystem || breakdown.isCpuOnlySystem) && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-xs">
                  <div className="flex items-center gap-1.5 text-[var(--color-text-muted)]">
                    <strong className="text-[var(--color-text)]">
                      {breakdown.isCpuOnlySystem ? 'Available System RAM:' : 'Unified GPU Pool:'}
                    </strong>
                    <span>
                      {Math.round(breakdown.unifiedUsableRatio * 100)}% (
                      {breakdown.usableGpuCapacityGB} / {breakdown.rawGpuCapacityGB} GB)
                    </span>
                    <InfoTip
                      label={
                        breakdown.isCpuOnlySystem
                          ? 'System RAM OS Reserve'
                          : 'Unified Memory GPU Limit'
                      }
                      body={
                        activeGpu.unifiedOsNote ??
                        'This is an estimated share of installed memory. Raising it leaves less room for the OS and other apps. It does not change your system settings.'
                      }
                    />
                  </div>
                  <button
                    type="button"
                    aria-pressed={state.unifiedOverride}
                    onClick={() => updateState({ unifiedOverride: !state.unifiedOverride })}
                    className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                      state.unifiedOverride
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {state.unifiedOverride
                      ? `Max (${Math.round((activeGpu.maxUsableRatio ?? 0.88) * 100)}%)`
                      : `Raise to ${Math.round((activeGpu.maxUsableRatio ?? 0.88) * 100)}%`}
                  </button>
                </div>
              )}

              {!failed && needsArtifact && (
                <p className="tw-note">
                  {state.mode === 'inference'
                    ? 'This estimate uses the model configuration. Speed and launch commands require a compatible model file.'
                    : 'This estimate uses the imported model architecture.'}
                </p>
              )}
              {!failed && unverifiedDevice && (
                <p className="tw-note">
                  Memory estimate only. Choose a known device to check runtime support and speed.
                </p>
              )}
              {!failed && !unverifiedDevice && !needsArtifact && (
                <div className="tw-command">
                  <div className="tw-between">
                    <button
                      type="button"
                      className="tw-action"
                      aria-expanded={showRunCommand}
                      aria-controls={commandId}
                      onClick={() => setShowRunCommand((v) => !v)}
                    >
                      <ToolIcon name="terminal" />
                      {showRunCommand ? 'Hide' : 'View'} {canCopy ? 'command' : 'instructions'}{' '}
                      <ToolIcon name="down" />
                    </button>
                    {canCopy && (
                      <button
                        type="button"
                        className="tw-primary"
                        data-tool-action="copy"
                        onClick={handleCopyRunCommand}
                      >
                        <ToolIcon name={cmdState === 'copied' ? 'check' : 'copy'} />
                        {cmdState === 'copied' ? 'Copied' : 'Copy command'}
                      </button>
                    )}
                  </div>
                  <span role="status" className={cmdState === 'failed' ? 'tw-note' : 'sr-only'}>
                    {cmdStatus}
                  </span>
                  <div id={commandId} hidden={!showRunCommand}>
                    <p className="tw-note">{breakdown.runCommandLabel}</p>
                    <pre tabIndex={0}>
                      <code>{breakdown.runCommand}</code>
                    </pre>
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      </div>
      <details className="tw-analysis">
        <summary>
          <ToolIcon name="chart" />
          Context and memory <span>See how longer prompts change the estimate</span>
        </summary>
        <section
          aria-labelledby={cliffHeadingId}
          className="rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-6"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2
                id={cliffHeadingId}
                className="mt-0.5 text-base font-bold text-[var(--color-text)] sm:text-lg"
              >
                {state.mode === 'inference'
                  ? 'Memory by context length'
                  : 'Sequence length and gradient checkpointing'}
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {state.mode === 'inference' && (
                <button
                  type="button"
                  aria-pressed={kvDeltaOnly}
                  onClick={() => setKvDeltaOnly((v) => !v)}
                  className={`min-h-[34px] cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    kvDeltaOnly
                      ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-[var(--color-bg)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-3)]'
                  }`}
                >
                  {kvDeltaOnly ? 'KV Growth Only' : 'Zoom KV Growth'}
                </button>
              )}
              <button
                type="button"
                aria-pressed={showAttentionComparison}
                onClick={() => setShowAttentionComparison((v) => !v)}
                className={`min-h-[34px] cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  showAttentionComparison
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                }`}
              >
                {state.mode === 'inference'
                  ? showAttentionComparison
                    ? 'Showing MHA / GQA / MLA'
                    : 'Compare MHA / GQA / MLA'
                  : showAttentionComparison
                    ? 'Showing Checkpointing'
                    : 'Compare Checkpointing'}
              </button>
            </div>
          </div>

          <div className="mt-4 overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
            <svg
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="h-auto w-full"
              role="img"
              aria-label={`Context Cliff chart plotting VRAM in GB across 2K to ${formatContextLabel(maxCtx)} tokens against your ${cliffSeries.gpuLimitGB} GB usable GPU limit.`}
            >
              <defs>
                <clipPath id={clipPathId}>
                  <rect x={padL} y={padT} width={plotW} height={plotH} />
                </clipPath>
              </defs>

              {yTicks.map((t) => (
                <g key={t.gb}>
                  <line
                    x1={padL}
                    y1={t.y}
                    x2={svgW - padR}
                    y2={t.y}
                    stroke="var(--color-border-subtle)"
                    strokeWidth="1"
                  />
                  <text
                    x={padL - 10}
                    y={t.y + 4}
                    textAnchor="end"
                    fill="var(--color-text-muted)"
                    fontSize="11"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {t.gb} GB
                  </text>
                </g>
              ))}

              {xTicks.map((ctx) => {
                const x = xScale(ctx);
                return (
                  <g key={ctx}>
                    <line
                      x1={x}
                      y1={padT + plotH}
                      x2={x}
                      y2={padT + plotH + 5}
                      stroke="var(--color-border)"
                      strokeWidth="1"
                    />
                    <text
                      x={x}
                      y={padT + plotH + 20}
                      textAnchor="middle"
                      fill="var(--color-text-muted)"
                      fontSize="11"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {formatContextLabel(ctx)}
                    </text>
                  </g>
                );
              })}

              <text
                x={padL + plotW / 2}
                y={svgH - 6}
                textAnchor="middle"
                fill="var(--color-text-muted)"
                fontSize="11"
                fontFamily="Inter, sans-serif"
              >
                Context Length (Tokens)
              </text>

              <g clipPath={`url(#${clipPathId})`}>
                <rect
                  x={padL}
                  y={weightsFloorY}
                  width={plotW}
                  height={Math.max(0, padT + plotH - weightsFloorY)}
                  fill="var(--color-accent)"
                  opacity="0.16"
                />
                <line
                  x1={padL}
                  y1={weightsFloorY}
                  x2={padL + plotW}
                  y2={weightsFloorY}
                  stroke="var(--color-accent)"
                  strokeWidth="1.2"
                  strokeDasharray="3 3"
                  opacity="0.7"
                />

                <path d={activeAreaPath} fill="var(--color-domain-3)" opacity="0.18" />

                {showAttentionComparison && (
                  <>
                    <path
                      d={mhaLinePath}
                      fill="none"
                      stroke="var(--color-domain-5)"
                      strokeWidth="2"
                      strokeDasharray="6 4"
                      opacity="0.9"
                    />
                    <path
                      d={gqaLinePath}
                      fill="none"
                      stroke="var(--color-domain-3)"
                      strokeWidth="2"
                      strokeDasharray="4 3"
                      opacity="0.75"
                    />
                    {state.mode === 'inference' && (
                      <path
                        d={mlaLinePath}
                        fill="none"
                        stroke="var(--color-domain-4)"
                        strokeWidth="2"
                        strokeDasharray="2 3"
                        opacity="0.95"
                      />
                    )}
                  </>
                )}

                <path
                  d={activeLinePath}
                  fill="none"
                  stroke="var(--color-domain-3)"
                  strokeWidth="3"
                  strokeLinecap="round"
                />

                <line
                  x1={currentCtxX}
                  y1={padT}
                  x2={currentCtxX}
                  y2={padT + plotH}
                  stroke="var(--color-text-muted)"
                  strokeWidth="1"
                  strokeDasharray="2 3"
                  opacity="0.6"
                />
                <circle
                  cx={currentCtxX}
                  cy={currentTotalY}
                  r="5"
                  fill="var(--color-accent)"
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
              </g>

              {!isDeltaChart && (
                <>
                  <line
                    x1={padL}
                    y1={gpuLimitY}
                    x2={padL + plotW}
                    y2={gpuLimitY}
                    stroke="var(--color-domain-6)"
                    strokeWidth="1.8"
                    strokeDasharray="6 4"
                  />

                  <g
                    transform={`translate(${padL + plotW - 156}, ${Math.max(padT + 2, Math.min(padT + plotH - 22, gpuLimitY - 22))})`}
                  >
                    <rect
                      width="152"
                      height="18"
                      rx="9"
                      fill="var(--color-bg-elevated)"
                      stroke="var(--color-domain-6)"
                      strokeWidth="1"
                    />
                    <text
                      x="76"
                      y="12.5"
                      textAnchor="middle"
                      fill="var(--color-domain-6)"
                      fontSize="10"
                      fontWeight="700"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      USABLE LIMIT: {cliffSeries.gpuLimitGB} GB
                    </text>
                  </g>
                </>
              )}

              {activeCliffX !== null && (
                <g>
                  <circle
                    cx={activeCliffX}
                    cy={gpuLimitY}
                    r="11"
                    fill="var(--color-domain-6)"
                    opacity="0.24"
                  />
                  <circle
                    cx={activeCliffX}
                    cy={gpuLimitY}
                    r="5.5"
                    fill="var(--color-domain-6)"
                    stroke="var(--color-bg)"
                    strokeWidth="2"
                  />
                  <g
                    transform={`translate(${Math.min(padL + plotW - 134, Math.max(padL + 6, activeCliffX - 58))}, ${Math.min(padT + plotH - 24, gpuLimitY + 10)})`}
                  >
                    <rect width="116" height="20" rx="6" fill="var(--color-domain-6)" />
                    <text
                      x="58"
                      y="13.5"
                      textAnchor="middle"
                      fill="#ffffff"
                      fontSize="10.5"
                      fontWeight="700"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      Max fit {formatContextLabel(cliffSeries.activeCliffTokens)}
                    </text>
                  </g>
                </g>
              )}
            </svg>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span
                className="h-2.5 w-4 rounded-sm bg-[var(--color-accent)] opacity-60"
                aria-hidden="true"
              />
              <span>
                {breakdown.isMoeStreamingMode ? 'Pinned Backbone' : 'Static Floor'} (
                {round1(cliffSeries.points[0]?.weightsFloorGB ?? 0)} GB)
              </span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-4 bg-[var(--color-domain-3)]" aria-hidden="true" />
              <span>
                Active (
                {state.mode === 'inference'
                  ? breakdown.resolvedModel.attentionType.toUpperCase()
                  : state.mode.toUpperCase()}
                {breakdown.hybridSavedPct > 0 ? ' + Hybrid SSM' : ''}
                {breakdown.swaSavedPct > 0 ? ' + SWA' : ''})
              </span>
            </span>
            {showAttentionComparison && state.mode === 'inference' && (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-5)]"
                    aria-hidden="true"
                  />
                  <span>
                    MHA:{' '}
                    <strong className="font-mono text-[var(--color-text)]">
                      {cliffSeries.mhaCliffTokens > 0
                        ? formatContextLabel(cliffSeries.mhaCliffTokens)
                        : 'OOM'}
                    </strong>
                  </span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-3)]"
                    aria-hidden="true"
                  />
                  <span>
                    GQA:{' '}
                    <strong className="font-mono text-[var(--color-text)]">
                      {cliffSeries.gqaCliffTokens > 0
                        ? formatContextLabel(cliffSeries.gqaCliffTokens)
                        : 'OOM'}
                    </strong>
                  </span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-0.5 w-4 border-t-2 border-dotted border-[var(--color-domain-4)]"
                    aria-hidden="true"
                  />
                  <span>
                    MLA:{' '}
                    <strong className="font-mono text-[var(--color-text)]">
                      {cliffSeries.mlaCliffTokens > 0
                        ? formatContextLabel(cliffSeries.mlaCliffTokens)
                        : 'OOM'}
                    </strong>
                  </span>
                </span>
              </>
            )}
          </div>
        </section>
      </details>
      {!embedMode && (
        <details className="tw-analysis">
          <summary>
            <ToolIcon name="compare" />
            Compare hardware{' '}
            <span>
              {hardwareRows.length} options for {breakdown.resolvedModel.shortName}
            </span>
          </summary>
          <section
            aria-labelledby={matrixHeadingId}
            className="rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-6"
          >
            <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
              <div>
                <span className="font-mono text-xs font-semibold uppercase tracking-widest text-[var(--color-domain-4)]">
                  Hardware Comparison ({filteredHardware.length} of {hardwareRows.length} shown)
                </span>
                <h2
                  id={matrixHeadingId}
                  className="mt-0.5 text-base font-bold text-[var(--color-text)] sm:text-lg"
                >
                  Can Other GPUs, Macs &amp; CPUs Run {breakdown.resolvedModel.shortName}?
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5"
                  role="group"
                  aria-label="Sort hardware"
                >
                  {(
                    [
                      { id: 'vram', label: 'Popular' },
                      { id: 'speed', label: 'Fastest' },
                      { id: 'value', label: 'tok/s per $' },
                    ] as const
                  ).map((s) => {
                    const active = matrixSort === s.id;
                    return (
                      <button
                        key={s.id}
                        type="button"
                        aria-pressed={active}
                        onClick={() => setMatrixSort(s.id)}
                        className={`min-h-[30px] cursor-pointer rounded-full px-2.5 text-xs font-semibold transition-colors ${
                          active
                            ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                            : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                        }`}
                      >
                        {s.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <div
              className="mt-3 flex flex-wrap gap-1.5"
              role="group"
              aria-label="Filter hardware category"
            >
              {GPU_FILTER_CATS.map((cat) => {
                const active = matrixFilter === cat;
                return (
                  <button
                    key={cat}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setMatrixFilter(cat)}
                    className={`min-h-[32px] cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                    }`}
                  >
                    {cat}
                  </button>
                );
              })}
            </div>

            <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
              {filteredHardware.map((row) => {
                const isSelected = row.gpu.id === state.gpuId;
                const pillClass =
                  row.status === 'fit'
                    ? 'bg-[var(--color-domain-4)]/18 text-[var(--color-domain-4)] border-[var(--color-domain-4)]/40'
                    : row.status === 'tight'
                      ? 'bg-[var(--color-domain-5)]/18 text-[var(--color-domain-5)] border-[var(--color-domain-5)]/40'
                      : 'bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)] border-[var(--color-domain-6)]/40';
                const barColor =
                  row.status === 'fit'
                    ? 'var(--color-domain-4)'
                    : row.status === 'tight'
                      ? 'var(--color-domain-5)'
                      : 'var(--color-domain-6)';
                const isStreamingRow =
                  row.status !== 'oom' &&
                  row.isMoeStreamingActive &&
                  row.coldExpertsGB > 0.05 &&
                  row.hotExpertFraction < 0.999;
                const streamingRamLabel =
                  isStreamingRow && row.requiredHostRamGB > 0.1
                    ? `+ ${row.requiredHostRamGB >= 10 ? Math.round(row.requiredHostRamGB) : round1(row.requiredHostRamGB)} GB RAM`
                    : null;
                const statusLabel =
                  row.status === 'oom'
                    ? isSingleNodeCpuOnly(row.gpu)
                      ? 'Too big'
                      : !row.isClusterFeasible
                        ? 'Needs cluster'
                        : `OOM · ${row.minGpusNeeded}x`
                    : isStreamingRow
                      ? row.nvmeExpertSpillGB > 0.1
                        ? state.storageType === 'sata'
                          ? 'Stream · SATA'
                          : 'Stream · NVMe'
                        : row.hotExpertFraction < 0.02
                          ? 'Tight / Low Cache'
                          : row.status === 'tight'
                            ? 'Stream (Tight)'
                            : 'Streams'
                      : row.status === 'fit'
                        ? 'Fits'
                        : 'Tight';

                return (
                  <button
                    key={row.gpu.id}
                    type="button"
                    onClick={() => {
                      const allowedCounts = getValidGpuCounts(row.gpu);
                      const targetCount =
                        row.status === 'oom' && row.isClusterFeasible && row.minGpusNeeded > 1
                          ? (allowedCounts.find((n) => n >= row.minGpusNeeded) ?? 1)
                          : 1;
                      const prevIsCpuOrUnified = Boolean(
                        activeGpu.isCpuOnly || activeGpu.isUnified,
                      );
                      const nextIsCpuOrUnified = Boolean(row.gpu.isCpuOnly || row.gpu.isUnified);
                      updateState({
                        gpuId: row.gpu.id,
                        gpuCount: targetCount,
                        clusterInterconnect: 'auto',
                        offloadLayers: 0,
                        moeOffloadLayers: 0,
                        ...(nextIsCpuOrUnified ? { kvStreaming: false, llamaMoeCache: false } : {}),
                        ...(prevIsCpuOrUnified !== nextIsCpuOrUnified
                          ? { offloadTables: false }
                          : {}),
                      });
                    }}
                    className={`flex cursor-pointer flex-col gap-2 rounded-[var(--radius-lg)] border p-3.5 text-left transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                      isSelected
                        ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/60'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <span className="block truncate text-sm font-semibold text-[var(--color-text)]">
                          {row.gpu.shortName}
                        </span>
                        <span className="block font-mono text-xs text-[var(--color-text-muted)]">
                          {row.gpu.isCpuOnly
                            ? `${row.usableVramGB} GB free RAM · ${row.gpu.bandwidthGBs} GB/s`
                            : row.gpu.isUnified
                              ? `${row.usableVramGB} GB usable · ${row.gpu.bandwidthGBs} GB/s`
                              : `${row.gpu.vramGB} GB · ${row.gpu.bandwidthGBs.toLocaleString()} GB/s`}
                        </span>
                      </div>
                      <span
                        className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[11px] font-bold uppercase ${pillClass}`}
                      >
                        {statusLabel}
                      </span>
                    </div>

                    <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                      <div
                        className={`h-full rounded-full ${transitionClass}`}
                        style={{
                          width: `${Math.min(100, row.utilizationPct)}%`,
                          backgroundColor: barColor,
                        }}
                      />
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-xs text-[var(--color-text-muted)]">
                      <span>{row.utilizationPct}% used</span>
                      <span>
                        {isSingleNodeCpuOnly(row.gpu) && row.status === 'oom'
                          ? 'Needs more RAM'
                          : !row.isClusterFeasible
                            ? 'Exceeds single node'
                            : row.estimatedTokPerSec !== null
                              ? `~${row.estimatedTokPerSec} tok/s${row.status === 'oom' ? ` (${row.minGpusNeeded}x)` : ''}`
                              : row.maxSafeContextTokens > 0
                                ? `Max ${formatContextLabel(row.maxSafeContextTokens)}`
                                : 'Needs cluster'}
                      </span>
                    </div>

                    {(row.gpu.priceUsd || row.gpu.cloudUsdPerHr || streamingRamLabel) && (
                      <div className="flex flex-wrap items-center justify-between gap-1 border-t border-[var(--color-border-subtle)] pt-1.5 font-mono text-[11px] text-[var(--color-text-muted)]">
                        <span>
                          {row.gpu.priceUsd
                            ? row.status === 'oom' && row.isClusterFeasible && row.minGpusNeeded > 1
                              ? `~$${(row.gpu.priceUsd * row.minGpusNeeded).toLocaleString()} (${row.minGpusNeeded}x)`
                              : `~$${row.gpu.priceUsd.toLocaleString()}${streamingRamLabel ? ` ${streamingRamLabel}` : ''}`
                            : row.gpu.cloudUsdPerHr
                              ? row.status === 'oom' &&
                                row.isClusterFeasible &&
                                row.minGpusNeeded > 1
                                ? `~$${((row.gpu.cloudUsdPerHr ?? 0) * row.minGpusNeeded).toFixed(2)}/hr (${row.minGpusNeeded}x)`
                                : `~$${row.gpu.cloudUsdPerHr.toFixed(2)}/hr${streamingRamLabel ? ` ${streamingRamLabel}` : ' cloud'}`
                              : streamingRamLabel}
                        </span>
                        {row.tokPerSecPer1kUsd !== null ? (
                          <span className="text-[var(--color-accent-text)]">
                            {row.tokPerSecPer1kUsd} tok/s per $1K
                          </span>
                        ) : row.gpu.priceUsd && !row.isClusterFeasible ? (
                          <span className="text-[var(--color-text-subtle)]">N/A (OOM)</span>
                        ) : null}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>

            {/* Progressive Expander: Show all 45 GPUs & Macs on demand */}
            {matrixFilter === 'All' && matrixSort === 'vram' && (
              <div className="mt-4 flex justify-center">
                <button
                  type="button"
                  aria-expanded={showAllHardware}
                  onClick={() => setShowAllHardware((v) => !v)}
                  className="min-h-[38px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-5 py-1.5 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-elevated)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  {showAllHardware
                    ? 'Show top 9 benchmark tiers'
                    : `Compare all ${hardwareRows.length} GPUs, Macs & CPUs (+${hardwareRows.length - filteredHardware.length} more)`}
                </button>
              </div>
            )}
          </section>
        </details>
      )}
    </div>
  );
}
