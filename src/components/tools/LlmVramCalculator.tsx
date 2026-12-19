// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  BATCH_OPTIONS,
  CLUSTER_INTERCONNECTS,
  CONTEXT_STEPS,
  DEFAULT_CALCULATOR_STATE,
  HOST_RAM_OPTIONS,
  KV_PRECISIONS,
  QUANT_FORMATS,
  QUICK_SCENARIOS,
  RUNTIME_ENGINES,
  STORAGE_TIERS,
  STRATA_KV_RESIDENT_TOKENS,
  SYSTEM_RAM_TYPES,
  applyCalculatorPatch,
  buildContextCliffSeries,
  buildSpecCardViewModel,
  calculateVramBreakdown,
  calculatorShareRestriction,
  evaluateHardwareMatrix,
  formatContextLabel,
  formatLlamaCppOtFlag,
  getQuantFormat,
  getRamTypeSpec,
  getStorageTierSpec,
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
  type StorageTierId,
  type SystemRamType,
  type VramBreakdown,
} from '@lib/utils/llmVramEngine';
import { llamaGpuLayerFlag } from '@lib/inference/llamaLayers';
import { llamaExecutionFlag } from '@lib/utils/llamaLaunch';
import { ResidentMemoryDetails } from './ResidentMemoryDetails';
import { EmbedButton } from '@components/ui/EmbedButton';
import { InfoTip } from './InfoTip';
import { GpuPicker, ModelPicker } from './SearchablePickers';

interface LlmVramCalculatorProps {
  embedMode?: boolean;
}

type MatrixSort = 'vram' | 'speed' | 'value';

const LORA_RANKS: readonly (8 | 16 | 32 | 64)[] = [8, 16, 32, 64];
const PRIMARY_QUANT_IDS: readonly QuantId[] = ['fp16', 'fp8', 'q8_0', 'q4_k_m'];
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
  const oomBarLabel = breakdown.hostMemory?.status === 'oom' ? 'Host RAM OOM' : `+${vm.displayOverflowGB || '<0.01'} GiB OOM`;
  ctx.font = '600 13.5px "JetBrains Mono", monospace';
  const freeLabelW = ctx.measureText(freeLabel).width;
  const oomLabelW = ctx.measureText(oomBarLabel).width;
  const placeFreeInsideBar =
    breakdown.status !== 'oom' &&
    vm.displayFreeGB >= 0.1 &&
    breakdown.utilizationPct <= 85 &&
    remainingBarPx >= freeLabelW + 28;
  const oomLimitX = barX + (breakdown.usableGpuCapacityGB / tankMaxGB) * barW;
  const placeOomInsideBar =
    breakdown.status === 'oom' && barX + barW - oomLimitX >= oomLabelW + 24;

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
      breakdown.status === 'oom' && placeOomInsideBar ? barX + barW - (oomLabelW + 18) - 16 : barX + barW;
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
        sum + 18 + ctx.measureText(`${seg.label}: ${seg.displayText}`).width + (i < vm.segments.length - 1 ? itemGap : 0),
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

// An edited architecture no longer describes the file. Copy only geometry so
// no tensor counts, format assumptions or repository references survive.
function editableArchitecture(model: CustomModelSpec): CustomModelSpec {
  if (!model.gguf) return model;
  return {
    name: 'Custom model',
    localOnly: true,
    totalParamsB: model.totalParamsB,
    activeParamsB: model.activeParamsB,
    layers: model.layers,
    hiddenDim: model.hiddenDim,
    numHeads: model.numHeads,
    numKvHeads: model.numKvHeads,
    headDim: model.headDim,
    attentionType: model.attentionType,
    vocabSize: model.vocabSize,
    intermediateSize: model.intermediateSize,
    tieWordEmbeddings: model.tieWordEmbeddings,
    maxContext: model.maxContext,
  };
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
    !state.gpuReserveGiB && !state.gpuReservesGiB && !state.hostReserveGiB &&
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
  const [resetSignal, setResetSignal] = useState(0);
  const [unavailable, setUnavailable] = useState<string[]>([]);
  const [hasHydratedParams, setHasHydratedParams] = useState(false);

  // Progressive disclosure states: clean by default, expand on demand
  const [showAllQuants, setShowAllQuants] = useState(false);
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

  const ctxSliderId = useId();
  const gpuCountSelectId = useId();
  const offloadSliderId = useId();
  const moeOffloadSliderId = useId();
  const hostRamSelectId = useId();
  const cardHostRamSelectId = useId();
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
        const query = calculatorShareRestriction(next)
          ? ''
          : '?' + serializeStateToQuery(next);
        window.history.replaceState(window.history.state, '', `${window.location.pathname}${query}${window.location.hash}`);
      }
    },
    [embedMode, hasHydratedParams],
  );

  const updateState = useCallback(
    (patch: Partial<CalculatorState>, scenarioId: string | null = null) => {
      setActiveScenarioId(scenarioId);
      setState((prev) => {
        const next = applyCalculatorPatch(prev, patch);
        syncUrl(next);
        return next;
      });
    },
    [syncUrl],
  );

  const updateCustomModel = useCallback(
    (patch: Partial<CustomModelSpec>) => {
      setActiveScenarioId(null);
      setState((prev) => {
        const raw: CustomModelSpec = { ...editableArchitecture(prev.customModel), ...patch };
        const merged: CustomModelSpec = {
          ...raw,
          activeParamsB: Math.min(raw.activeParamsB, raw.totalParamsB),
          numKvHeads: Math.min(raw.numKvHeads, raw.numHeads),
        };
        const next: CalculatorState = {
          ...prev,
          modelId: 'custom',
          customModel: merged,
          offloadLayers: Math.min(prev.offloadLayers, merged.layers),
          moeOffloadLayers: Math.min(prev.moeOffloadLayers, merged.layers),
        };
        syncUrl(next);
        return next;
      });
    },
    [syncUrl],
  );

  const updateCustomGpu = useCallback(
    (patch: Partial<CustomGpuSpec>) => {
      setActiveScenarioId(null);
      setState((prev) => {
        const nextCustom = { ...prev.customGpu, ...patch };
        const resetLayers = patch.vramGB !== undefined || patch.isCpuOnly !== undefined || patch.isUnified !== undefined;
        const prevIsCpuOrUnified = Boolean(prev.customGpu.isCpuOnly || prev.customGpu.isUnified);
        const nextIsCpuOrUnified = Boolean(nextCustom.isCpuOnly || nextCustom.isUnified);
        const next: CalculatorState = {
          ...prev,
          gpuId: 'custom',
          customGpu: nextCustom,
          gpuReserveGiB: undefined,
          gpuReservesGiB: undefined,
          hostReserveGiB: undefined,
          ...(resetLayers ? { offloadLayers: 0, moeOffloadLayers: 0 } : {}),
          ...(nextIsCpuOrUnified
            ? { kvStreaming: false, llamaMoeCache: false }
            : {}),
          ...(prevIsCpuOrUnified !== nextIsCpuOrUnified ? { offloadTables: false } : {}),
        };
        syncUrl(next);
        return next;
      });
    },
    [syncUrl],
  );

  const handleReset = useCallback(() => {
    setActiveScenarioId(null);
    setShowAllQuants(false);
    setShowAdvanced(false);
    setResetSignal((n) => n + 1);
    setUnavailable([]);
    setState(DEFAULT_CALCULATOR_STATE);
    if (typeof window !== 'undefined' && !embedMode) {
      window.history.replaceState(window.history.state, '', `${window.location.pathname}${window.location.hash}`);
    }
  }, [embedMode]);

  const breakdown = useMemo(() => calculateVramBreakdown(state), [state]);
  const cliffSeries = useMemo(() => buildContextCliffSeries(state, breakdown), [state, breakdown]);
  const hardwareRows = useMemo(
    () => (embedMode ? [] : evaluateHardwareMatrix(state)),
    [embedMode, state],
  );
  const activeGpu = breakdown.resolvedGpu;
  const modified = useMemo(() => !isDefaultState(state), [state]);

  // Only show the 4 non-default showcase presets so the strip stays ultra-clean
  const showcaseScenarios = useMemo(() => QUICK_SCENARIOS.slice(1), []);

  // Build concise summary of active advanced settings so collapsed drawer stays transparent
  const advancedSummary = useMemo(() => {
    const parts: string[] = [];
    if (state.mode === 'inference') {
      if (state.kvPrecisionId !== 'fp16') parts.push(`KV ${state.kvPrecisionId.toUpperCase()}`);
      if (state.batchSize > 1) parts.push(`Batch ${state.batchSize}`);
      if (state.runtime !== 'llamacpp') {
        const rt = RUNTIME_ENGINES.find((r) => r.id === state.runtime);
        if (rt) parts.push(rt.shortLabel);
      }
      if (state.offloadLayers > 0) parts.push(`Offload ${state.offloadLayers}L`);
      if (state.moeOffloadLayers > 0) parts.push(`MoE ${state.moeOffloadLayers}L`);
      if (state.llamaMoeCache && state.runtime === 'llamacpp') parts.push('MoE LRU');
      if (state.kvStreaming && (state.runtime === 'strata' || state.runtime === 'llamacpp')) {
        parts.push(state.runtime === 'llamacpp' ? 'KV Offload' : 'KV Stream');
      }
      if (
        state.hostRamGB > 0 &&
        (state.runtime === 'strata' || (state.runtime === 'llamacpp' && (state.llamaMoeCache || breakdown.hostMemory)))
      ) {
        parts.push(`${state.hostRamGB}G RAM`);
      }
      if (breakdown.showRamTypeSelector && state.ramType !== 'ddr5') {
        parts.push(state.ramType.toUpperCase());
      }
      if (breakdown.showStorageTierSelector && state.storageType !== 'nvme4') {
        parts.push(getStorageTierSpec(state.storageType).shortLabel);
      }
      if (state.prefixCacheShare > 0) parts.push(`Prefix ${Math.round(state.prefixCacheShare * 100)}%`);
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
  }, [
    state,
    activeGpu.isAppleSilicon,
    breakdown.showRamTypeSelector,
    breakdown.showStorageTierSelector,
  ]);

  const contextStepIndex = useMemo(() => {
    const exact = CONTEXT_STEPS.indexOf(state.contextLength);
    if (exact >= 0) return exact;
    let closestIdx = 0;
    let bestDiff = Infinity;
    CONTEXT_STEPS.forEach((step, i) => {
      const diff = Math.abs(step - state.contextLength);
      if (diff < bestDiff) {
        bestDiff = diff;
        closestIdx = i;
      }
    });
    return closestIdx;
  }, [state.contextLength]);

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
    const origin =
      typeof window !== 'undefined' ? window.location.origin : 'https://seeingml.com';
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
  const tankMaxGB = Math.max(breakdown.usableGpuCapacityGB, breakdown.totalVramGB);
  const limitMarkerPct = Math.min(100, (breakdown.usableGpuCapacityGB / tankMaxGB) * 100);

  const memoryLayers = useMemo(() => {
    const denom = Math.max(0.01, breakdown.totalVramGB);
    if (state.mode === 'inference') {
      if (breakdown.isMoeStreamingActive) {
        return [
          {
            id: 'weights',
            label: 'Backbone',
            gb: breakdown.nonExpertWeightsGB,
            pctOfTank: (breakdown.nonExpertWeightsGB / tankMaxGB) * 100,
            pctOfTotal: (breakdown.nonExpertWeightsGB / denom) * 100,
            color: 'var(--color-accent)',
          },
          {
            id: 'hot_cache',
            label: 'Hot Experts',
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
        ? [p.activeTotalGB - p.weightsFloorGB, p.gqaTotalGB - p.weightsFloorGB, p.mlaTotalGB - p.weightsFloorGB]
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
    Number((padL + ((Math.max(minCtx, Math.min(maxCtx, ctx)) - minCtx) / (maxCtx - minCtx)) * plotW).toFixed(2));
  const yScale = (gb: number) =>
    Number((padT + plotH - (Math.max(0, Math.min(effectiveMaxYGB, gb)) / effectiveMaxYGB) * plotH).toFixed(2));

  const buildPath = (getter: (p: (typeof cliffSeries.points)[number]) => number) =>
    cliffSeries.points
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xScale(p.contextTokens)} ${yScale(getter(p))}`)
      .join(' ');

  const activeLinePath = buildPath((p) => (isDeltaChart ? Math.max(0, p.activeTotalGB - p.weightsFloorGB) : p.activeTotalGB));
  const mhaLinePath = buildPath((p) => (isDeltaChart ? Math.max(0, p.mhaTotalGB - p.weightsFloorGB) : p.mhaTotalGB));
  const gqaLinePath = buildPath((p) => (isDeltaChart ? Math.max(0, p.gqaTotalGB - p.weightsFloorGB) : p.gqaTotalGB));
  const mlaLinePath = buildPath((p) => (isDeltaChart ? Math.max(0, p.mlaTotalGB - p.weightsFloorGB) : p.mlaTotalGB));

  const weightsFloorY = isDeltaChart ? yScale(0) : yScale(cliffSeries.points[0]?.weightsFloorGB ?? 0);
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

  const statusBadgeClasses =
    breakdown.unsupportedReason || breakdown.status === 'oom'
      ? 'border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)] text-white'
      : breakdown.status === 'tight'
        ? 'border-[var(--color-domain-5)]/50 bg-[var(--color-domain-5)] text-white'
        : 'border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)] text-white';

  const statusBadgeText = breakdown.unsupportedReason ? 'UNSUPPORTED' :
    breakdown.hostMemory?.status === 'oom' ? 'HOST RAM OOM' :
    breakdown.hostMemory?.status === 'unknown' && breakdown.hostMemory.requiredBytes > 0 && breakdown.status !== 'oom'
      ? 'GPU FITS · HOST UNKNOWN' :
    breakdown.status === 'oom'
      ? `OOM (+${breakdown.displayOverflowGB || '<0.01'} GiB)`
      : breakdown.isMoeStreamingActive
        ? breakdown.nvmeExpertSpillGB > 0.1
          ? state.storageType === 'sata'
            ? `SATA SPILL · <3 TOK/S`
            : `STREAM · NVME SPILL`
          : breakdown.hotExpertFraction < 0.02
            ? `TIGHT / LOW CACHE`
            : `STREAMING · ${Math.round(breakdown.expertCacheHitRate * 100)}% HIT`
        : breakdown.status === 'tight'
          ? `TIGHT · ${breakdown.utilizationPct}%`
          : `FITS · ${breakdown.utilizationPct}%`;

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

  // Compact 4-pill default row always keeps the model's Native format AND current selection visible
  const compactQuantFormats = useMemo(() => {
    const ids: QuantId[] = [];
    const pushUnique = (id: QuantId) => {
      if (!ids.includes(id)) ids.push(id);
    };
    const nativeId = breakdown.nativeQuantId;
    if (!PRIMARY_QUANT_IDS.includes(nativeId)) {
      pushUnique(nativeId);
    }
    if (!PRIMARY_QUANT_IDS.includes(state.quantId)) {
      pushUnique(state.quantId);
    }
    for (const pid of ['fp16', 'fp8', 'q8_0', 'q4_k_m'] as const) {
      if (ids.length >= 4) break;
      pushUnique(pid);
    }
    // If native/custom bumped q8_0, prefer showing fp16, fp8, q4_k_m alongside it
    if (ids.length === 4 && !ids.includes('q4_k_m') && state.quantId !== 'q8_0' && nativeId !== 'q8_0') {
      const idx = ids.indexOf('q8_0');
      if (idx >= 0) ids[idx] = 'q4_k_m';
    }
    return ids.map(resolveQuantDisplay);
  }, [breakdown.nativeQuantId, breakdown.resolvedModel.nativeQuantLabel, breakdown.resolvedModel.nativeWeightsBpw, state.quantId]);

  const allQuantFormats = useMemo(() => {
    const list: QuantId[] =
      breakdown.nativeQuantId === 'native' ||
      (!breakdown.resolvedModel.gguf && breakdown.resolvedModel.nativeQuantLabel && breakdown.resolvedModel.nativeWeightsBpw)
        ? ['native', ...QUANT_FORMATS.map((q) => q.id)]
        : QUANT_FORMATS.map((q) => q.id);
    return list.map(resolveQuantDisplay);
  }, [breakdown.nativeQuantId, breakdown.resolvedModel.nativeQuantLabel, breakdown.resolvedModel.nativeWeightsBpw, breakdown.resolvedModel.gguf]);

  const validGpuCounts = getValidGpuCounts(activeGpu);
  const shareRestriction = calculatorShareRestriction(state);
  const ggufPlacement = breakdown.resolvedModel.gguf && breakdown.singleLlama;
  const offloadUnit = breakdown.resolvedModel.gguf ? 'GiB' : 'GB';
  const ramOffload = breakdown.displayRamOffloadGB || (ggufPlacement?.host.requiredBytes ? '<0.01' : 0);
  const layerOffload = breakdown.displayOffloadedLayersGB || (ggufPlacement?.hostLayers ? '<0.01' : 0);
  const layerWeightLabel = breakdown.resolvedModel.gguf
    ? `avg ${breakdown.weightPerLayerGB || '<0.001'} GiB per layer`
    : `${round2(breakdown.weightPerLayerGB)} GB/L`;

  if (unavailable.length) {
    return (
      <div role="alert" className="space-y-3 rounded-lg border border-[var(--color-border)] p-4">
        <p>Unable to restore this setup. Check the following settings in the link.</p>
        <p className="font-medium">{unavailable.join(', ')}</p>
        <button type="button" className="underline" onClick={handleReset}>Start a new calculation</button>
      </div>
    );
  }

  return (
    <div className={`flex flex-col ${embedMode ? 'gap-4' : 'gap-5'}`}>
      {/* Top Bar: Mode Switcher + Quiet Utility Actions */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div
          className="inline-flex flex-wrap items-center gap-1 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-1"
          role="group"
          aria-label="Workload mode"
        >
          {([
            { id: 'inference', label: 'Inference' },
            { id: 'lora', label: 'LoRA' },
            { id: 'qlora', label: 'QLoRA' },
            { id: 'full_ft', label: 'Full Fine-Tune' },
          ] as const).map((m) => {
            const active = state.mode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                aria-pressed={active}
                onClick={() => {
                  const patch: Partial<CalculatorState> = {
                    mode: m.id as CalculatorMode,
                    ...(m.id === 'qlora' ? { optimizer: 'adamw_8bit' as OptimizerType } : {}),
                    ...(m.id === 'full_ft'
                      ? { sharding: (state.gpuCount > 1 ? 'zero3' : 'none') as ShardingStrategy }
                      : {}),
                    ...(m.id !== 'inference' && state.contextLength > 8192 ? { contextLength: 2048 } : {}),
                  };
                  updateState(patch);
                }}
                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  active
                    ? 'bg-[var(--color-accent)] text-white shadow-sm'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {m.label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {modified && (
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex min-h-[34px] cursor-pointer items-center gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path
                  d="M2.5 8a5.5 5.5 0 1 0 1.4-3.7L2.5 5.8M2.5 2.5v3.3h3.3"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>Reset</span>
            </button>
          )}

          {!embedMode && (
            <>
              {shareRestriction && (
                <span className="text-xs text-[var(--color-text-muted)]">
                  {shareRestriction}
                </span>
              )}
              <div className="copy-control">
                <button
                  type="button"
                  onClick={handleCopyShareLink}
                  disabled={Boolean(shareRestriction)}
                  title="Copy inputs for recalculation with the current catalog"
                  className="inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  <span>{shareState === 'copied' ? 'Copied!' : 'Share setup'}</span>
                </button>
                <span role="status" className={shareStatus ? 'text-xs font-medium text-[var(--color-domain-4)]' : 'sr-only'}>
                  {shareStatus}
                </span>
              </div>

              <button
                type="button"
                onClick={handleExportPng}
                className="inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                <span>{exportStatus || 'PNG Card'}</span>
              </button>

              <EmbedButton
                embedId="llm-vram-calculator"
                title="LLM VRAM, KV Cache & GPU Planner"
                canonicalUrl="https://seeingml.com/tools/llm-vram-calculator/"
                compactHeight={640}
                standardHeight={780}
                tallHeight={940}
              />
            </>
          )}
        </div>
      </div>

      {/* MOBILE-ONLY Compact Live Summary Strip (So mobile users see live fit + customize immediately with ZERO scroll!) */}
      {!embedMode && (
        <div className="sticky top-[3.6rem] z-30 flex items-center justify-between gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)]/95 px-3.5 py-2.5 shadow-md backdrop-blur-md lg:hidden">
          <div className="min-w-0 flex-1">
            <div className="flex items-baseline gap-1.5">
              <span className="font-mono text-sm font-bold text-[var(--color-text)]">
                {breakdown.displayTotalVramGB} / {breakdown.usableGpuCapacityGB} GiB
              </span>
              {state.mode !== 'inference' && state.gpuCount > 1 && !breakdown.isCpuOnlySystem && (
                <span className="font-mono text-xs text-[var(--color-text-muted)]">
                  · {round1(breakdown.totalVramGB / state.gpuCount)} GB/GPU
                </span>
              )}
              {state.mode === 'inference' && breakdown.estimatedTokPerSec !== null && (
                <span className="font-mono text-xs text-[var(--color-text-muted)]">
                  · ~{breakdown.estimatedTokPerSec} tok/s
                </span>
              )}
            </div>
            <div className="mt-1.5 flex h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg)]">
              {memoryLayers.map((layer) =>
                layer.gb > 0.01 ? (
                  <div
                    key={layer.id}
                    className={transitionClass}
                    style={{ width: `${Math.max(1.5, layer.pctOfTank)}%`, backgroundColor: layer.color }}
                  />
                ) : null,
              )}
            </div>
          </div>
          <span
            className={`shrink-0 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-bold ${statusBadgeClasses}`}
          >
            {statusBadgeText}
          </span>
        </div>
      )}

      {/* =================================================================== */}
      {/* 2-COLUMN WORKBENCH: ESSENTIAL CONTROLS FIRST, STICKY TANK RIGHT     */}
      {/* On mobile: Controls appear FIRST (right below compact sticky strip) */}
      {/* On desktop: Controls left (5 cols) + Sticky Live Tank right (7 cols)*/}
      {/* =================================================================== */}
      <div
        className={`grid grid-cols-1 gap-5 ${
          embedMode ? '' : 'lg:grid-cols-12 lg:items-start'
        }`}
      >
        {/* LEFT COLUMN (Controls First on Mobile AND Desktop!) */}
        <section
          aria-label="Model and hardware configuration"
          className={`flex flex-col gap-3.5 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-5 ${
            embedMode ? '' : 'lg:col-span-5'
          }`}
        >
          {/* 1. Model Picker + HF config.json Import */}
          <ModelPicker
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
                quantId: spec.gguf?.quantId ?? detectedQuantId ??
                  (isGpuOnlyQuant(state.quantId) ? 'fp16' : state.quantId),
                ...(spec.gguf
                  ? {
                      mode: 'inference' as const,
                      runtime: 'llamacpp' as const,
                      kvPrecisionId: state.kvPrecisionId === 'fp8' ? ('fp16' as const) : state.kvPrecisionId,
                      batchSize: 1,
                      prefixCacheShare: 0,
                    }
                  : {}),
                ...(maxContext
                  ? { contextLength: Math.min(state.contextLength, Math.max(2048, maxContext)) }
                  : {}),
              })
            }
          />

          {/* Custom Model Architecture (ONLY shown when Custom or HF Imported) */}
          {state.modelId === 'custom' && (
            <div className="flex flex-col gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5">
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
                          updateCustomModel({ activeParamsB: Math.min(v, state.customModel.totalParamsB) });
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
                        if (Number.isFinite(v) && v >= 4 && v <= 256) updateCustomModel({ layers: Math.round(v) });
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
                        if (Number.isFinite(v) && v >= 512 && v <= 32768) updateCustomModel({ hiddenDim: Math.round(v) });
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
                        if (Number.isFinite(v) && v >= 1 && v <= 256) updateCustomModel({ numHeads: Math.round(v) });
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
                          updateCustomModel({ numKvHeads: Math.min(state.customModel.numHeads, Math.round(v)) });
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
                      if (Number.isFinite(v) && v >= 32 && v <= 512) updateCustomModel({ headDim: Math.round(v) });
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
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                      }`}
                    >
                      {attn}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* 2. Target Hardware + Inline GPU / Cluster Node Count */}
          <div>
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                2. GPU / Mac / CPU
              </span>
              {isSingleNodeCpuOnly(activeGpu) ? (
                <span className="rounded-full border border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/12 px-2 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-domain-4)]">
                  Pure CPU RAM
                </span>
              ) : (
                <div className="flex items-center gap-1.5">
                  <label htmlFor={gpuCountSelectId} className="text-xs text-[var(--color-text-muted)]">
                    {activeGpu.isClusterableCpu ? 'Nodes' : 'Qty'}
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
                        <option key={cnt} value={cnt}>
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
                  {activeGpu.isAppleSilicon && activeGpu.maxClusterNodes && activeGpu.maxClusterNodes >= 16 && (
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

            {/* Contextual System RAM Generation Selector (ONLY when System RAM is actively in decode path) */}
            {breakdown.showRamTypeSelector && (
              <div className="mt-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-2 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-[var(--color-text-muted)]">
                    <span className="font-medium text-[var(--color-text)]">System RAM</span>
                    <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                      ~{breakdown.effectiveHostRamBwGBs} GB/s
                    </span>
                    <InfoTip
                      label="System RAM Generation"
                      body="Effective host memory bandwidth: consumer 2-ch DDR5 (~55-85 GB/s), DDR4 (~34-42 GB/s), DDR3 (~18-23 GB/s), or multi-channel server 8-ch DDR4 (~150-190 GB/s) and 12-ch DDR5 (~320-420 GB/s). Shown only when System RAM actively streams weights or experts during decode."
                    />
                  </div>
                  <div className="flex flex-wrap gap-1" role="group" aria-label="System RAM generation">
                    {SYSTEM_RAM_TYPES.map((rt) => {
                      const active = state.ramType === rt.id;
                      return (
                        <button
                          key={rt.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => updateState({ ramType: rt.id as SystemRamType })}
                          className={`min-h-[26px] cursor-pointer rounded-full border px-2.5 font-mono text-[11px] font-semibold transition-colors ${
                            active
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                              : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                          }`}
                        >
                          {rt.shortLabel}
                        </button>
                      );
                    })}
                  </div>
                </div>
                {state.ramType === 'ddr3' && (
                  <p className="mt-1.5 text-[11px] leading-snug text-[var(--color-domain-5)]">
                    Older DDR3 CPUs lack AVX-512 (and use PCIe Gen3), reducing compute and prompt-processing throughput.
                  </p>
                )}
              </div>
            )}

            {/* Contextual Cluster Interconnect Selector (ONLY when multi-node mini-PC / Unified AI Box / Mac / Custom cluster is active) */}
            {!isSingleNodeCpuOnly(activeGpu) &&
              state.gpuCount > 1 &&
              (activeGpu.isClusterableCpu || activeGpu.isUnified || state.gpuId === 'custom') && (
                <div className="mt-2 flex items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-1.5 text-xs">
                  <div className="flex items-center gap-1.5 text-[var(--color-text-muted)]">
                    <label htmlFor={interconnectSelectId} className="font-medium text-[var(--color-text)]">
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
                      Auto ({activeGpu.defaultInterconnect
                        ? CLUSTER_INTERCONNECTS.find((l) => l.id === activeGpu.defaultInterconnect)?.shortLabel
                        : activeGpu.isUnified
                          ? 'TB / RDMA'
                          : 'Default'})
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
                  <label htmlFor={customGpuVramId} className="block text-xs text-[var(--color-text-muted)]">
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
                  <label htmlFor={customGpuBwId} className="block text-xs text-[var(--color-text-muted)]">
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
                      if (Number.isFinite(v) && v >= 15 && v <= 20000) updateCustomGpu({ bandwidthGBs: v });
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
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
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

          {/* 3. Precision (4 Everyday Quants + Expandable "All formats") OR Primary Training Control */}
          {state.mode === 'inference' ? (
            <div>
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                    3. Quantization
                  </span>
                  <InfoTip
                    label="Quantization & Native Precision"
                    body="Most models ship in 16-bit and can be downloaded in smaller quantized formats (like Q4_K_M) to save VRAM. Going above a model's Native format adds VRAM without improving quality."
                  />
                </div>
                <button
                  type="button"
                  aria-expanded={showAllQuants}
                  onClick={() => setShowAllQuants((v) => !v)}
                  className="cursor-pointer font-mono text-xs font-medium text-[var(--color-accent-text)] hover:underline"
                >
                  {showAllQuants ? 'Fewer formats' : `All ${allQuantFormats.length} formats ▾`}
                </button>
              </div>

              {/* Clean 4-pill default row (always keeps Native + current format visible) */}
              {!showAllQuants ? (
                <div className="mt-1.5 grid grid-cols-4 gap-1.5" role="group" aria-label="Weight quantization format">
                  {compactQuantFormats.map((q) => {
                    const active = state.quantId === q.id;
                    const isNative = q.id === breakdown.nativeQuantId;
                    return (
                      <button
                        key={q.id}
                        type="button"
                        aria-pressed={active}
                        onClick={() => updateState({ quantId: q.id as QuantId })}
                        className={`flex min-h-[44px] cursor-pointer flex-col items-center justify-center rounded-[var(--radius-md)] border px-1.5 py-1 text-center transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                          active
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                        }`}
                      >
                        <span className="flex max-w-full flex-wrap items-center justify-center gap-1 font-mono text-xs font-bold leading-tight">
                          <span className="truncate">{q.shortLabel}</span>
                          {isNative && (
                            <span
                              className={`rounded px-1 py-[1px] font-sans text-[9px] font-semibold uppercase tracking-wide ${
                                active
                                  ? 'bg-white/20 text-white'
                                  : 'bg-[var(--color-domain-4)]/18 text-[var(--color-domain-4)]'
                              }`}
                            >
                              Native
                            </span>
                          )}
                        </span>
                        <span className={`text-[11px] leading-tight ${active ? 'text-white/90' : 'text-[var(--color-text-muted)]'}`}>
                          {q.bpw} bpw
                        </span>
                      </button>
                    );
                  })}
                </div>
              ) : (
                <div className="mt-1.5 grid grid-cols-3 gap-1.5" role="group" aria-label="All weight quantization formats">
                  {allQuantFormats.map((q) => {
                    const active = state.quantId === q.id;
                    const isNative = q.id === breakdown.nativeQuantId;
                    return (
                      <button
                        key={q.id}
                        type="button"
                        aria-pressed={active}
                        onClick={() => updateState({ quantId: q.id as QuantId })}
                        className={`flex min-h-[44px] cursor-pointer flex-col items-start justify-center rounded-[var(--radius-md)] border px-2 py-1 text-left transition-colors ${
                          active
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                        }`}
                      >
                        <span className="flex w-full items-center justify-between gap-1 font-mono text-xs font-bold leading-tight">
                          <span className="truncate">{q.shortLabel}</span>
                          {isNative && (
                            <span
                              className={`shrink-0 rounded px-1 py-[1px] font-sans text-[9px] font-semibold uppercase tracking-wide ${
                                active
                                  ? 'bg-white/20 text-white'
                                  : 'bg-[var(--color-domain-4)]/18 text-[var(--color-domain-4)]'
                              }`}
                            >
                              Native
                            </span>
                          )}
                        </span>
                        <span className={`text-[11px] leading-tight ${active ? 'text-white/90' : 'text-[var(--color-text-muted)]'}`}>
                          {q.bpw} bpw
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}

              {/* Guardrail Warnings (Warn, don't hard-disable - keeps what-if planning open!) */}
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
                    3. LoRA Rank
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
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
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
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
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
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {state.flashAttnChunkedCe ? 'ON' : 'OFF'}
                </button>
              </div>
            </div>
          )}

          {/* 4. Context / Sequence Length Slider (Single clean control, 512 to 1M) */}
          <div>
            <div className="flex items-center justify-between">
              <label
                htmlFor={ctxSliderId}
                className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text-muted)]"
              >
                4. {state.mode === 'inference' ? 'Context Length' : 'Sequence Length'}
              </label>
              <span className="font-mono text-sm font-bold text-[var(--color-text)]">
                {formatContextLabel(state.contextLength)} tokens
              </span>
            </div>
            <input
              id={ctxSliderId}
              type="range"
              min={0}
              max={CONTEXT_STEPS.length - 1}
              step={1}
              value={contextStepIndex}
              onChange={(e) => {
                const idx = Number(e.target.value);
                updateState({ contextLength: CONTEXT_STEPS[idx] ?? 8192 });
              }}
              className="vdb-range mt-1.5 w-full"
            />
            <div className="mt-0.5 flex justify-between font-mono text-[11px] text-[var(--color-text-muted)]">
              <span>512</span>
              <span>8K</span>
              <span>32K</span>
              <span>128K</span>
              <span>1M</span>
            </div>
          </div>

          {/* Progressive Disclosure Drawer: Advanced Serving / Training Controls */}
          <div className="border-t border-[var(--color-border-subtle)] pt-3">
            <button
              type="button"
              aria-expanded={showAdvanced}
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex min-h-[36px] w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1.5 text-left text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span className="flex flex-wrap items-center gap-1.5">
                <span>
                  {state.mode === 'inference'
                    ? 'Advanced: KV Quant, Batch, Engine & Offload'
                    : activeGpu.isAppleSilicon
                      ? 'Advanced: MLX Optimizer, Targets & Batch'
                      : 'Advanced: Optimizer, ZeRO Sharding & Batch'}
                </span>
                {advancedSummary.length > 0 && !showAdvanced && (
                  <span className="rounded-full bg-[var(--color-accent-subtle)] px-2 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">
                    {advancedSummary.join(' · ')}
                  </span>
                )}
              </span>
              <svg
                width="14"
                height="14"
                viewBox="0 0 16 16"
                fill="none"
                className={`shrink-0 text-[var(--color-text-muted)] transition-transform ${showAdvanced ? 'rotate-180' : ''}`}
                aria-hidden="true"
              >
                <path d="M4 6l4 4 4-4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>

            {showAdvanced && (
              <div className="mt-3 flex flex-col gap-3.5 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
                {state.mode === 'inference' ? (
                  <>
                    {/* KV Cache Precision */}
                    <div>
                      <span className="block text-xs font-semibold text-[var(--color-text-muted)]">
                        KV Cache Precision
                      </span>
                      <div className="mt-1.5 flex gap-1.5" role="group" aria-label="KV cache precision">
                        {KV_PRECISIONS.map((kv) => {
                          const active = state.kvPrecisionId === kv.id;
                          return (
                            <button
                              key={kv.id}
                              type="button"
                              aria-pressed={active}
                              onClick={() => updateState({ kvPrecisionId: kv.id as KvPrecisionId })}
                              className={`min-h-[34px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-semibold ${
                                active
                                  ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-white'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-3)]'
                              }`}
                            >
                              {kv.shortLabel}
                            </button>
                          );
                        })}
                      </div>
                      {isServingRuntime && (state.kvPrecisionId === 'q4' || state.kvPrecisionId === 'q8') && (
                        <p className="mt-1.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                          {state.kvPrecisionId === 'q4'
                            ? 'vLLM uses --kv-cache-dtype int4_per_token_head (or fp8 on stable builds); q4_0 is llama.cpp-only.'
                            : 'vLLM / SGLang use FP8 KV cache in place of GGUF Q8_0.'}
                        </p>
                      )}
                    </div>

                    {/* Batch / Concurrent Users */}
                    <div>
                      <span className="block text-xs font-semibold text-[var(--color-text-muted)]">
                        Concurrent Users (Batch Size)
                      </span>
                      <div className="mt-1.5 flex flex-wrap gap-1" role="group" aria-label="Batch size">
                        {BATCH_OPTIONS.map((b) => {
                          const active = state.batchSize === b;
                          return (
                            <button
                              key={b}
                              type="button"
                              aria-pressed={active}
                              onClick={() => updateState({ batchSize: b })}
                              className={`min-h-[32px] min-w-[36px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-semibold ${
                                active
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                              }`}
                            >
                              {b}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {/* Serving Runtime Engine */}
                    <div>
                      <span className="block text-xs font-semibold text-[var(--color-text-muted)]">
                        Runtime / Serving Engine
                      </span>
                      <div className="mt-1.5 flex flex-wrap gap-1" role="group" aria-label="Inference runtime">
                        {RUNTIME_ENGINES.map((rt) => {
                          const active = state.runtime === rt.id;
                          return (
                            <button
                              key={rt.id}
                              type="button"
                              aria-pressed={active}
                              onClick={() =>
                                updateState({
                                  runtime: rt.id as RuntimeEngine,
                                  ...(rt.isServing
                                    ? { offloadLayers: 0, moeOffloadLayers: 0, llamaMoeCache: false, kvStreaming: false }
                                    : rt.id === 'strata'
                                      ? {
                                          offloadLayers: 0,
                                          moeOffloadLayers: 0,
                                          llamaMoeCache: false,
                                          ...(breakdown.sparseTableGB > 0 &&
                                          !activeGpu.isCpuOnly &&
                                          !activeGpu.isUnified
                                            ? { offloadTables: true }
                                            : {}),
                                        }
                                      : {
                                          ...(rt.id !== 'llamacpp'
                                            ? { kvStreaming: false, moeOffloadLayers: 0, llamaMoeCache: false }
                                            : {}),
                                        }),
                                })
                              }
                              className={`min-h-[32px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 font-mono text-xs font-semibold ${
                                active
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                              }`}
                            >
                              {rt.shortLabel}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {/* Engine-Specific Controls */}
                    {activeGpu.isCpuOnly ? (
                      <p className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
                        Pure CPU mode runs all {breakdown.resolvedModel.layers} layers in system RAM (<code className="font-mono text-[var(--color-accent-text)]">-ngl 0</code>).
                      </p>
                    ) : state.runtime === 'strata' ? (
                      breakdown.isMoeStreamingMode ? (
                        <div className="flex flex-col gap-2.5">
                          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                            <div className="flex items-center gap-1.5">
                              <label htmlFor={hostRamSelectId} className="font-medium text-[var(--color-text-muted)]">
                                Host System RAM (Warm Tier)
                              </label>
                              <InfoTip
                                label="Strata Host RAM Pool"
                                body="Strata pins routed experts in DDR5 System RAM and caches the hottest ones in leftover GPU VRAM. Select your machine's RAM to check whether cold experts fit in RAM or spill to NVMe SSD."
                              />
                            </div>
                            <select
                              id={hostRamSelectId}
                              value={state.hostRamGB}
                              onChange={(e) => updateState({ hostRamGB: Number(e.target.value) })}
                              className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 font-mono text-xs font-semibold text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                            >
                              {HOST_RAM_OPTIONS.map((ram) => (
                                <option key={ram} value={ram}>
                                  {ram === 0
                                    ? `Auto (~${round1(breakdown.requiredHostRamGB)} GB needed)`
                                    : `${ram} GB RAM`}
                                </option>
                              ))}
                            </select>
                          </div>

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
                                  ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-white'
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
                                <div className="mt-1.5 flex gap-1.5" role="group" aria-label="llama.cpp MoE mode">
                                  <button
                                    type="button"
                                    aria-pressed={!state.llamaMoeCache}
                                    onClick={() => updateState({ llamaMoeCache: false })}
                                    className={`min-h-[32px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 font-mono text-[11px] font-semibold ${
                                      !state.llamaMoeCache
                                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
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
                                        ...(breakdown.sparseTableGB > 0 ? { offloadTables: true } : {}),
                                      })
                                    }
                                    className={`min-h-[32px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 font-mono text-[11px] font-semibold ${
                                      state.llamaMoeCache
                                        ? 'border-[var(--color-domain-7)] bg-[var(--color-domain-7)] text-white'
                                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-7)]'
                                    }`}
                                  >
                                    GPU LRU (--moe-cache-mib)
                                  </button>
                                </div>
                              </div>

                              {state.llamaMoeCache ? (
                                <div className="flex flex-col gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-2 text-xs">
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <div className="flex items-center gap-1.5">
                                      <label htmlFor={hostRamSelectId} className="font-medium text-[var(--color-text-muted)]">
                                        Host System RAM (mmap Pool)
                                      </label>
                                      <InfoTip
                                        label="llama.cpp mmap Host RAM Pool"
                                        body="With --load-mode mmap --lazy-mode on (PAGE_READONLY), 16 GB RAM provides ~13.5 GB usable OS page cache, keeping ~11-12 GB IQ2_S/Q2_K experts resident in RAM while lazily paging O(1) lookup tables from NVMe."
                                      />
                                    </div>
                                    <select
                                      id={hostRamSelectId}
                                      value={state.hostRamGB}
                                      onChange={(e) => updateState({ hostRamGB: Number(e.target.value) })}
                                      className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 font-mono text-xs font-semibold text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                                    >
                                      {HOST_RAM_OPTIONS.map((ram) => (
                                        <option key={ram} value={ram}>
                                          {ram === 0
                                            ? `Auto (~${round1(breakdown.requiredHostRamGB)} GB needed)`
                                            : `${ram} GB RAM`}
                                        </option>
                                      ))}
                                    </select>
                                  </div>
                                  <p className="font-mono text-[11px] text-[var(--color-text-muted)]">
                                    Auto-tuned:{' '}
                                    <span className="text-[var(--color-accent-text)]">
                                      --moe-cache-mib {breakdown.llamaMoeCacheMib} --moe-cache-cpu-share {breakdown.llamaMoeCacheCpuShare.toFixed(2)}
                                    </span>
                                  </p>
                                </div>
                              ) : (
                                <div>
                                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                                    <label htmlFor={moeOffloadSliderId} className="font-medium text-[var(--color-text-muted)]">
                                      MoE Experts to RAM ({state.moeOffloadLayers}/{breakdown.resolvedModel.layers}L ·{' '}
                                      <code className="font-mono text-[var(--color-accent-text)]">--n-cpu-moe</code>)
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
                                    value={Math.min(state.moeOffloadLayers, breakdown.resolvedModel.layers)}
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
                                    Keeps attention, shared experts &amp; KV cache 100% on GPU ({round2(breakdown.routedExpertPerLayerGB)} GB/L routed experts).
                                  </p>
                                </div>
                              )}
                            </div>
                          )}

                        {(breakdown.singleLlama || breakdown.devicePlan?.host) && (
                          <label className="flex items-center justify-between gap-2 text-xs">
                            Host system RAM
                            <select
                              value={state.hostRamGB}
                              onChange={(e) => updateState({ hostRamGB: Number(e.target.value) })}
                              className="min-h-[28px] rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 font-mono"
                            >
                              {!HOST_RAM_OPTIONS.includes(state.hostRamGB) && (
                                <option value={state.hostRamGB}>{state.hostRamGB} GiB</option>
                              )}
                              {HOST_RAM_OPTIONS.map((ram) => (
                                <option key={ram} value={ram}>{ram ? `${ram} GiB` : 'Unknown'}</option>
                              ))}
                            </select>
                          </label>
                        )}
                        {!(state.runtime === 'llamacpp' && state.llamaMoeCache && breakdown.resolvedModel.isMoE && !activeGpu.isUnified) && (
                          <div>
                            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                              <label htmlFor={offloadSliderId} className="font-medium text-[var(--color-text-muted)]">
                                Whole-Layer Offload ({state.offloadLayers}/{breakdown.resolvedModel.layers} layers · {layerWeightLabel})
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

                        {state.runtime === 'llamacpp' && !activeGpu.isUnified && !activeGpu.isCpuOnly && (
                          <div className="flex items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-2 text-xs">
                            <div className="min-w-0">
                              <span className="font-semibold text-[var(--color-text)]">
                                Hypothetical cache split
                              </span>
                              <p className="mt-0.5 text-[11px] text-[var(--color-text-muted)]">
                                Estimate {formatContextLabel(STRATA_KV_RESIDENT_TOKENS)} tokens on the GPU and older
                                positions in host RAM. No matching llama.cpp launch option is verified.
                              </p>
                            </div>
                            <button
                              type="button"
                              aria-pressed={state.kvStreaming}
                              onClick={() => updateState({ kvStreaming: !state.kvStreaming })}
                              className={`min-h-[28px] min-w-[48px] shrink-0 cursor-pointer rounded-full border px-2.5 font-mono text-xs font-bold ${
                                state.kvStreaming
                                  ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-white'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                              }`}
                            >
                              {state.kvStreaming ? 'ON' : 'OFF'}
                            </button>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="grid grid-cols-2 gap-3">
                        <div>
                          <div className="flex justify-between text-xs">
                            <label htmlFor={memUtilSliderId} className="text-[var(--color-text-muted)]">
                              VRAM Cap Util
                            </label>
                            <span className="font-mono font-semibold text-[var(--color-text)]">
                              {Math.round(state.gpuMemUtil * 100)}%
                            </span>
                          </div>
                          <input
                            id={memUtilSliderId}
                            type="range"
                            min={70}
                            max={98}
                            step={2}
                            value={Math.round(state.gpuMemUtil * 100)}
                            onChange={(e) => updateState({ gpuMemUtil: Number(e.target.value) / 100 })}
                            className="vdb-range mt-1.5 w-full"
                          />
                        </div>
                        <div>
                          <div className="flex justify-between text-xs">
                            <label htmlFor={prefixSliderId} className="text-[var(--color-text-muted)]">
                              Prefix Share
                            </label>
                            <span className="font-mono font-semibold text-[var(--color-text)]">
                              {Math.round(state.prefixCacheShare * 100)}%
                            </span>
                          </div>
                          <input
                            id={prefixSliderId}
                            type="range"
                            min={0}
                            max={75}
                            step={5}
                            value={Math.round(state.prefixCacheShare * 100)}
                            onChange={(e) => updateState({ prefixCacheShare: Number(e.target.value) / 100 })}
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
                        <div className="mt-1.5 flex gap-1.5" role="group" aria-label="LoRA target modules">
                          {([
                            { id: 'all_linear', label: 'All Linear (QKV+MLP)' },
                            { id: 'attention_only', label: 'Attention Only' },
                          ] as const).map((opt) => {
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
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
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
                        Single Apple Silicon Mac trains directly on Unified Memory via <strong className="text-[var(--color-text)]">MLX</strong> (no CUDA bitsandbytes or DeepSpeed ZeRO needed).
                      </p>
                    ) : (
                      <div>
                        <div className="flex items-center gap-1.5">
                          <span className="text-xs font-semibold text-[var(--color-text-muted)]">
                            {activeGpu.isAppleSilicon ? 'MLX Distributed Sharding' : 'Multi-GPU Sharding'}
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
                        <div className="mt-1.5 flex gap-1.5" role="group" aria-label="Sharding strategy">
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
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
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
                      <div className="mt-1.5 flex flex-wrap gap-1" role="group" aria-label="Micro-batch size">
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
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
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

          {/* Quiet Example Quick-Jumps (Compact footer inside Controls panel) */}
          <div className="flex flex-wrap items-center gap-1.5 border-t border-[var(--color-border-subtle)] pt-3" role="group" aria-label="Example presets">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
              Examples:
            </span>
            {showcaseScenarios.map((sc) => {
              const isSelected = activeScenarioId === sc.id;
              return (
                <button
                  key={sc.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => updateState(sc.state, sc.id)}
                  className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    isSelected
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {sc.label}
                </button>
              );
            })}
          </div>
        </section>

        {/* RIGHT COLUMN (Desktop Sticky): CALM, HIGH-SIGNAL LIVE VRAM TANK */}
        <section
          aria-label="Live GPU VRAM cutaway tank"
          className={`flex flex-col gap-4 rounded-[var(--radius-xl)] border p-4 sm:p-6 ${
            embedMode ? '' : 'lg:col-span-7 lg:sticky lg:top-[4.25rem]'
          } ${
            breakdown.status === 'oom'
              ? 'border-[var(--color-domain-6)]/75 bg-[var(--color-bg-subtle)]'
              : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)]'
          }`}
        >
          {/* Header: Target + Big GB Readout + Fit Pill */}
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                  {isSingleNodeCpuOnly(activeGpu) ? activeGpu.shortName : `${state.gpuCount}x ${activeGpu.shortName}`}
                </span>
                {breakdown.isCpuOnlySystem && (
                  <span className="rounded-full border border-[var(--color-domain-4)]/45 bg-[var(--color-domain-4)]/12 px-2 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-domain-4)]">
                    {breakdown.isDistributedCpuCluster ? 'CPU Cluster · No GPU' : 'No GPU Required'}
                  </span>
                )}
                {breakdown.cloudCostPerHr !== null && (
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2 py-0.5 font-mono text-xs text-[var(--color-domain-5)]">
                    ~${breakdown.cloudCostPerHr.toFixed(2)}/hr
                  </span>
                )}
              </div>

              <div className="mt-1 flex flex-wrap items-baseline gap-2">
                <span className="font-mono text-3xl font-bold tracking-tight text-[var(--color-text)]">
                  {breakdown.displayTotalVramGB} GiB
                </span>
                <span className="inline-flex items-center gap-1.5 font-mono text-sm text-[var(--color-text-muted)]">
                  <span>
                    / {breakdown.usableGpuCapacityGB} GiB{' '}
                    {breakdown.isCpuOnlySystem
                      ? `free (${breakdown.rawGpuCapacityGB} GB RAM)`
                      : breakdown.isUnifiedSystem
                        ? `usable (${breakdown.rawGpuCapacityGB} GB unified)`
                        : 'VRAM'}
                  </span>
                  <InfoTip
                    label="Binary GiB & Usable Pool"
                    body="Memory uses binary gibibytes (1 GiB = 1024^3 bytes), while Hugging Face file sizes often display decimal GB. Unified and CPU RAM systems reserve part of memory for the OS by default."
                  />
                </span>
                {state.mode !== 'inference' && state.gpuCount > 1 && !breakdown.isCpuOnlySystem && (
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-0.5 font-mono text-xs font-semibold text-[var(--color-text-muted)]">
                    {round1(breakdown.totalVramGB / state.gpuCount)} / {round1(breakdown.usableGpuCapacityGB / state.gpuCount)} GB per GPU
                  </span>
                )}
              </div>
            </div>

            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-xs font-bold tracking-wide ${statusBadgeClasses}`}
            >
              <span
                className={`h-2 w-2 rounded-full bg-white ${
                  breakdown.status === 'oom' && !prefersReducedMotion ? 'animate-pulse' : ''
                }`}
                aria-hidden="true"
              />
              <span>{statusBadgeText}</span>
            </span>
          </div>

          {breakdown.residentMemory && <ResidentMemoryDetails memory={breakdown.residentMemory} host={breakdown.hostMemory} />}
          {state.hostReserveGiB && state.mode === 'inference' && (
            <p className="text-xs text-[var(--color-text-muted)]">
              This setup reserves {round2(state.hostReserveGiB)} GiB of host RAM for the OS.{' '}
              <button type="button" className="underline" onClick={() => updateState({ hostReserveGiB: undefined })}>
                Remove host reserve
              </button>
            </p>
          )}
          {state.gpuReservesGiB && state.mode === 'inference' && (
            <p className="text-xs text-[var(--color-text-muted)]">
              OS and display reserves in GPU order are {state.gpuReservesGiB.join(', ')} GiB.{' '}
              <button type="button" className="underline" onClick={() => updateState({ gpuReservesGiB: undefined })}>
                Remove GPU reserves
              </button>
            </p>
          )}
          {state.gpuReserveGiB && state.mode === 'inference' && (
            <p className="text-xs text-[var(--color-text-muted)]">
              This setup reserves {state.gpuReserveGiB} GiB for the OS and display.{' '}
              <button type="button" className="underline" onClick={() => updateState({ gpuReserveGiB: undefined })}>
                Remove reserve
              </button>
            </p>
          )}

          {/* Contextual Unified / CPU System RAM Pool Toggle (ONLY when Unified or CPU RAM selected) */}
          {(breakdown.isUnifiedSystem || breakdown.isCpuOnlySystem) && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-xs">
              <div className="flex items-center gap-1.5 text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-text)]">
                  {breakdown.isCpuOnlySystem ? 'Available System RAM:' : 'Unified GPU Pool:'}
                </strong>
                <span>
                  {Math.round(breakdown.unifiedUsableRatio * 100)}% ({breakdown.usableGpuCapacityGB} /{' '}
                  {breakdown.rawGpuCapacityGB} GB)
                </span>
                <InfoTip
                  label={breakdown.isCpuOnlySystem ? 'System RAM OS Reserve' : 'Unified Memory GPU Limit'}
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
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {state.unifiedOverride
                  ? `Max (${Math.round((activeGpu.maxUsableRatio ?? 0.88) * 100)}%)`
                  : `Raise to ${Math.round((activeGpu.maxUsableRatio ?? 0.88) * 100)}%`}
              </button>
            </div>
          )}

          {/* Cutaway Memory Tank Bar */}
          <div>
            <div className="relative h-12 w-full overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-1">
              <div className="pointer-events-none absolute inset-0 flex" aria-hidden="true">
                {[25, 50, 75].map((tick) => (
                  <div
                    key={tick}
                    className="absolute bottom-0 top-0 border-l border-dashed border-[var(--color-border-subtle)]"
                    style={{ left: `${(tick / 100) * limitMarkerPct}%` }}
                  />
                ))}
              </div>

              <div className="relative flex h-full w-full items-stretch gap-0.5 overflow-hidden rounded-[calc(var(--radius-lg)-4px)]">
                {memoryLayers.map((layer) =>
                  layer.gb > 0.01 ? (
                    <div
                      key={layer.id}
                      className={`relative flex h-full items-center justify-center overflow-hidden rounded-[4px] ${transitionClass}`}
                      style={{
                        width: `${Math.max(1.2, layer.pctOfTank)}%`,
                        backgroundColor: layer.color,
                      }}
                    >
                      {layer.pctOfTank >= 18 && (
                        <span className="truncate px-1.5 font-mono text-xs font-bold text-white drop-shadow-[0_1px_1px_rgba(0,0,0,0.45)]">
                          {layer.label} {round1(layer.gb)} GB
                        </span>
                      )}
                    </div>
                  ) : null,
                )}

                {breakdown.status !== 'oom' &&
                  100 - breakdown.utilizationPct >= 18 &&
                  breakdown.headroomGB > 0.2 && (
                    <div className="flex flex-1 items-center justify-end overflow-hidden pr-2.5">
                      <span className="hidden whitespace-nowrap font-mono text-xs text-[var(--color-text-muted)] sm:inline">
                        {round1(breakdown.headroomGB)} GB free
                      </span>
                    </div>
                  )}
              </div>

              {breakdown.status === 'oom' && breakdown.overflowGB > 0 && (
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute bottom-0 top-0 z-10 border-r-2 border-dashed border-[var(--color-domain-6)]"
                  style={{ left: `${limitMarkerPct}%`, boxShadow: '0 0 12px var(--color-domain-6)' }}
                />
              )}
            </div>

            {/* Clean Inline Layer Breakdown (Replaces 3-4 tall redundant sub-cards!) */}
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs">
              {memoryLayers.map((layer) => (
                <div key={layer.id} className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-[2px]"
                    style={{ backgroundColor: layer.color }}
                    aria-hidden="true"
                  />
                  <span className="text-[var(--color-text-muted)]">{layer.label}:</span>
                  <strong className="font-mono text-[var(--color-text)]">
                    {layer.gb > 0 && layer.gb < 0.095
                      ? `~${Math.round(layer.gb * 1024)} MB`
                      : `${round1(layer.gb)} GB`}
                  </strong>
                  <span className="font-mono text-[var(--color-text-subtle)]">({Math.round(layer.pctOfTotal)}%)</span>
                </div>
              ))}
              {breakdown.status !== 'oom' && breakdown.headroomGB > 0.05 && (
                <div
                  className={`inline-flex items-center gap-1.5 whitespace-nowrap ${
                    100 - breakdown.utilizationPct >= 18 ? 'sm:hidden' : ''
                  }`}
                >
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-[2px] border border-dashed border-[var(--color-border)] bg-[var(--color-bg)]"
                    aria-hidden="true"
                  />
                  <span className="text-[var(--color-text-muted)]">Free:</span>
                  <strong className="font-mono text-[var(--color-domain-4)]">
                    {round1(breakdown.headroomGB)} GB
                  </strong>
                </div>
              )}
            </div>

            {/* Contextual QLoRA Unquantized Embeddings Breakdown (ONLY in QLoRA) */}
            {state.mode === 'qlora' && breakdown.unquantizedEmbedGB >= 0.3 && (
              <p className="mt-2 font-mono text-[11px] text-[var(--color-text-muted)]">
                Base Weights include {round1(breakdown.unquantizedEmbedGB)} GB unquantized BF16{' '}
                {breakdown.resolvedModel.pleParamsB && !state.offloadTables
                  ? `word + Per-Layer Embeddings (${breakdown.resolvedModel.pleParamsB}B PLE) + norms`
                  : 'embeddings/lm_head + norms'}{' '}
                {activeGpu.isAppleSilicon
                  ? '(MLX 4-bit group quantization; embeddings/norms remain BF16).'
                  : '(bitsandbytes NF4 quantizes transformer linear layers only).'}
              </p>
            )}

            {/* Strata Unsupported Note (Dense / Unified / CPU when user manually picks Strata) */}
            {state.mode === 'inference' && breakdown.strataUnsupportedReason && (
              <p className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-text)]">Strata MoE Streaming:</strong>{' '}
                {breakdown.strataUnsupportedReason}
              </p>
            )}

            {/* Unified Multi-Tier MoE Expert Streaming (Strata OR llama.cpp ClassLRU) OR Host RAM Offload Card */}
            {(() => {
              // 1. 3-Tier Dynamic MoE Cache Card (GPU Hot Cache -> System RAM -> NVMe)
              if (state.mode === 'inference' && breakdown.isMoeStreamingMode) {
                const isLlamaLru = breakdown.moeStreamingEngine === 'llamacpp_lru';
                const displaySparseTableGB = round1(breakdown.sparseTableGB);
                const tableMeta = breakdown.resolvedModel.offloadableTableLabel ?? 'Sparse lookup table';
                const hitPct = Math.round(breakdown.expertCacheHitRate * 100);
                const vramSharePct = Math.round(breakdown.hotExpertFraction * 100);
                const cliPreview = isLlamaLru
                  ? `--moe-cache-mib ${breakdown.llamaMoeCacheMib} --moe-cache-cpu-share ${breakdown.llamaMoeCacheCpuShare.toFixed(2)}`
                  : state.kvStreaming && state.contextLength > STRATA_KV_RESIDENT_TOKENS
                    ? `--expert-cache auto --kv-streaming on`
                    : `--expert-cache auto`;

                return (
                  <div className="mt-3 rounded-[var(--radius-lg)] border border-[var(--color-domain-7)]/45 bg-[var(--color-bg)] p-3 text-xs">
                    {/* Header */}
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-[var(--color-text)]">
                          {isLlamaLru ? 'MoE GPU LRU Cache (llama.cpp v1.0+)' : 'MoE Expert Streaming (Strata)'}
                        </span>
                        <span
                          className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold ${
                            breakdown.status === 'oom'
                              ? 'bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                              : breakdown.nvmeExpertSpillGB > 0.1 ||
                                  (breakdown.isMoeStreamingActive && breakdown.hotExpertFraction < 0.02)
                                ? 'bg-[var(--color-domain-5)]/15 text-[var(--color-domain-5)]'
                                : 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                          }`}
                        >
                          {breakdown.status === 'oom'
                            ? 'Backbone exceeds VRAM'
                            : breakdown.isMoeStreamingActive
                              ? breakdown.hotExpertFraction < 0.02
                                ? `Low cache (~${hitPct}% hit · ~${round1(breakdown.requiredHostRamGB)} GB RAM)`
                                : `~${hitPct}% hit · ~${round1(breakdown.requiredHostRamGB)} GB RAM`
                              : '100% Experts in VRAM'}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <code className="hidden rounded bg-[var(--color-bg-subtle)] px-2 py-0.5 font-mono text-[11px] text-[var(--color-accent-text)] sm:inline">
                          {cliPreview}
                        </code>
                        <button
                          type="button"
                          onClick={() =>
                            isLlamaLru
                              ? updateState({ llamaMoeCache: false })
                              : updateState({ runtime: 'llamacpp', kvStreaming: false })
                          }
                          className="min-h-[26px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-0.5 text-[11px] font-semibold text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
                        >
                          Disable
                        </button>
                      </div>
                    </div>

                    {/* Tier 1: GPU Hot-Expert Cache */}
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-semibold text-[var(--color-text)]">GPU Hot-Expert Cache</span>
                          <span
                            className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                              breakdown.status === 'oom'
                                ? 'bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                                : breakdown.isMoeStreamingActive && breakdown.hotExpertFraction < 0.02
                                  ? 'bg-[var(--color-domain-5)]/18 text-[var(--color-domain-5)]'
                                  : 'bg-[var(--color-domain-7)]/15 text-[var(--color-domain-7)]'
                            }`}
                          >
                            {breakdown.status === 'oom'
                              ? '0% in VRAM · OOM'
                              : breakdown.isMoeStreamingActive && breakdown.hotExpertFraction < 0.02
                                ? `${vramSharePct}% in VRAM · Low cache (~${hitPct}% hit)`
                                : `${vramSharePct}% in VRAM → ~${hitPct}% hit`}
                          </span>
                          <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                            {breakdown.displayHotExpertCacheGB} / {round1(breakdown.routedExpertsGB)} GB routed
                          </span>
                        </div>
                        <p className="mt-0.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                          Pinned backbone ({breakdown.displayPinnedBackboneGB} GB attn/shared/embeds) stays in VRAM; leftover VRAM dynamically caches the hottest experts{isLlamaLru ? ` (ClassLRU · cpu-share ${breakdown.llamaMoeCacheCpuShare.toFixed(2)})` : ''}.
                        </p>
                      </div>
                      {!isLlamaLru && state.contextLength > STRATA_KV_RESIDENT_TOKENS && (
                        <button
                          type="button"
                          aria-pressed={state.kvStreaming}
                          onClick={() => updateState({ kvStreaming: !state.kvStreaming })}
                          className={`min-h-[28px] shrink-0 cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-semibold transition-colors ${
                            state.kvStreaming
                              ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-white'
                              : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text)] hover:border-[var(--color-domain-3)]'
                          }`}
                        >
                          {state.kvStreaming
                            ? `KV Streamed (-${round1(breakdown.ramStreamedKvGB)} GB)`
                            : `Stream KV (${formatContextLabel(STRATA_KV_RESIDENT_TOKENS)} VRAM)`}
                        </button>
                      )}
                    </div>

                    {/* Tier 2: System RAM Pool (Warm Tier) */}
                    {(breakdown.isMoeStreamingActive || breakdown.coldExpertsGB > 0.05) && (
                      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold text-[var(--color-text)]">System RAM Pool</span>
                            <span
                              className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                                breakdown.nvmeExpertSpillGB > 0.1
                                  ? 'bg-[var(--color-domain-5)]/18 text-[var(--color-domain-5)]'
                                  : 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                              }`}
                            >
                              {breakdown.nvmeExpertSpillGB > 0.1
                                ? state.storageType === 'sata'
                                  ? 'SATA SPILL: Severe Bottleneck (<3 tok/s)'
                                  : `${getStorageTierSpec(state.storageType).shortLabel} Spill (+${round1(breakdown.nvmeExpertSpillGB)} GB)`
                                : isLlamaLru
                                  ? state.ramType !== 'ddr5'
                                    ? `mmap · ${getRamTypeSpec(state.ramType).shortLabel}`
                                    : 'mmap (PAGE_READONLY)'
                                  : `Pinned ${getRamTypeSpec(state.ramType).shortLabel}`}
                            </span>
                            <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                              ~{round1(breakdown.requiredHostRamGB)} GB required
                            </span>
                          </div>
                          <p className="mt-0.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                            {isLlamaLru
                              ? 'Maps cold routed experts in OS RAM page cache (--load-mode mmap --lazy-mode on) for in-place CPU/PCIe cache misses.'
                              : `Holds the routed expert pool${breakdown.ramStreamedKvGB > 0.05 ? ` + ${round1(breakdown.ramStreamedKvGB)} GB streamed KV` : ''} for parallel CPU AVX-512 / PCIe DMA cache misses.`}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-1.5">
                          <label htmlFor={cardHostRamSelectId} className="sr-only">
                            Host System RAM
                          </label>
                          <select
                            id={cardHostRamSelectId}
                            value={state.hostRamGB}
                            onChange={(e) => updateState({ hostRamGB: Number(e.target.value) })}
                            className="min-h-[28px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                          >
                            {HOST_RAM_OPTIONS.map((ram) => (
                              <option key={ram} value={ram}>
                                {ram === 0 ? 'RAM: Auto' : `${ram} GB RAM`}
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>
                    )}

                    {/* Tier 3: O(1) Sparse Lookup Table (N-gram / Engram / PLE) */}
                    {breakdown.sparseTableGB > 0 && (
                      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold text-[var(--color-text)]">Fast Lookup Table</span>
                            <span className="rounded-full bg-[var(--color-domain-4)]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-4)]">
                              {state.hostRamGB > 0 && breakdown.nvmeTableGB > 0.1
                                ? `${getStorageTierSpec(state.storageType).shortLabel} mmap · O(1)`
                                : `RAM / ${getStorageTierSpec(state.storageType).shortLabel} mmap · O(1)`}
                            </span>
                            <span className="text-[11px] text-[var(--color-text-muted)]">
                              {tableMeta} · {displaySparseTableGB} GB
                            </span>
                          </div>
                          <p className="mt-0.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                            Read once per token (O(1)): streams cleanly from Host RAM or OS {getStorageTierSpec(state.storageType).shortLabel} file cache ({state.storageType === 'sata' ? '~4.5 ms/tok SATA AHCI latency' : state.storageType === 'nvme3' ? '~0.75 ms/tok' : '~0.35 ms/tok'}).
                          </p>
                        </div>
                      </div>
                    )}

                    {/* Contextual Storage Tier Selector (ONLY when disk mmap or expert spill is active) */}
                    {breakdown.showStorageTierSelector && (
                      <div className="mt-2.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-1.5 text-[var(--color-text-muted)]">
                            <span className="font-semibold text-[var(--color-text)]">Storage Tier</span>
                            <span className="font-mono text-[11px]">
                              {breakdown.nvmeExpertSpillGB > 0.1
                                ? `~${getStorageTierSpec(state.storageType).spillReadBwGBs} GB/s spill read`
                                : `~${getStorageTierSpec(state.storageType).sparseLookupLatencyMs} ms/tok O(1)`}
                            </span>
                          </div>
                          <div className="flex flex-wrap gap-1" role="group" aria-label="Storage tier">
                            {STORAGE_TIERS.map((tier) => {
                              const active = state.storageType === tier.id;
                              return (
                                <button
                                  key={tier.id}
                                  type="button"
                                  aria-pressed={active}
                                  onClick={() => updateState({ storageType: tier.id as StorageTierId })}
                                  className={`min-h-[26px] cursor-pointer rounded-full border px-2.5 font-mono text-[11px] font-semibold transition-colors ${
                                    active
                                      ? tier.id === 'sata' && breakdown.nvmeExpertSpillGB > 0.1
                                        ? 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)] text-white'
                                        : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                      : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                                  }`}
                                >
                                  {tier.shortLabel}
                                </button>
                              );
                            })}
                          </div>
                        </div>
                        {state.storageType === 'sata' && breakdown.nvmeExpertSpillGB <= 0.1 && (
                          <p className="mt-1.5 text-[11px] leading-snug text-[var(--color-domain-5)]">
                            SATA AHCI random-read latency adds ~4–5 ms/tok for O(1) sparse table lookups.
                          </p>
                        )}
                      </div>
                    )}

                    {/* NVMe Spill Warning if User's Selected Host RAM is Undersized */}
                    {breakdown.strataRamWarning && (
                      <p className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/45 bg-[var(--color-warning-subtle)] px-2.5 py-1.5 text-[11px] leading-snug text-[var(--color-domain-5)]">
                        {breakdown.strataRamWarning}
                      </p>
                    )}
                  </div>
                );
              }

              // 2. Standard Unified Offload Card (Fast Lookup Table -> Host RAM on discrete GPUs OR SSD Direct I/O on CPU/Unified + llama.cpp MoE Experts / Whole Layers)
              const isSsdTableTarget =
                state.mode === 'inference' &&
                (activeGpu.isCpuOnly || activeGpu.isUnified) &&
                breakdown.sparseTableGB > 0;
              const showTableRow =
                isSsdTableTarget ||
                ((state.mode === 'inference' || state.mode === 'qlora' || state.mode === 'lora') &&
                  breakdown.sparseTableGB > 0 &&
                  !activeGpu.isCpuOnly);
              const showMoeRow =
                state.mode === 'inference' &&
                breakdown.isMoeExpertOffloadActive;
              const showLayersRow =
                state.mode === 'inference' &&
                !activeGpu.isCpuOnly &&
                !showMoeRow &&
                state.offloadLayers > 0;
              if (!showTableRow && !showMoeRow && !showLayersRow) return null;

              const displaySparseTableGB = round1(breakdown.sparseTableGB);
              const tableMeta = breakdown.resolvedModel.offloadableTableLabel ?? 'Sparse lookup table';
              const otFlag = formatLlamaCppOtFlag(breakdown.resolvedModel.sparseTableCliPattern);
              const storageSpec = getStorageTierSpec(state.storageType);
              const ramSpec = getRamTypeSpec(state.ramType);
              const moeFlag =
                breakdown.moeOffloadLayersUsed >= breakdown.resolvedModel.layers
                  ? '--cpu-moe'
                  : `--n-cpu-moe ${breakdown.moeOffloadLayersUsed}`;
              const showLlamaCliChip =
                !breakdown.unsupportedReason && state.mode === 'inference' &&
                (state.runtime === 'llamacpp' || state.runtime === 'ollama') &&
                (breakdown.offloadedTableGB > 0 || breakdown.isSsdTableActive || showMoeRow || showLayersRow);
              const ssdDioPreview = activeGpu.isUnified
                ? `--load-mode dio --lazy-mode on ${otFlag}`
                : `--load-mode dio --lazy-mode on`;
              const layers = breakdown.resolvedModel.layers;
              const hostLayers = breakdown.singleLlama?.hostLayers ?? breakdown.devicePlan?.hostLayers;
              const layerFlags = hostLayers !== undefined
                ? `-ngl ${llamaGpuLayerFlag(layers, hostLayers)} ${llamaExecutionFlag(layers - hostLayers)}`
                : `-ngl ${layers - state.offloadLayers}`;
              const cliPreview = breakdown.isSsdTableActive
                ? ssdDioPreview
                : showMoeRow && breakdown.offloadedTableGB > 0
                  ? `-ngl 999 ${moeFlag} ${otFlag}`
                  : showMoeRow
                    ? `-ngl 999 ${moeFlag}`
                    : showLayersRow && breakdown.offloadedTableGB > 0
                      ? `${layerFlags} ${otFlag}`
                      : showLayersRow
                        ? layerFlags
                        : otFlag;

              return (
                <div className="mt-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3 text-xs">
                  {/* Card Header */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-[var(--color-text)]">
                        {isSsdTableTarget ? (breakdown.isSsdTableActive ? 'SSD Offload' : 'Fast Lookup Table') : 'Host RAM Offload'}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold ${
                          breakdown.isSsdTableActive || ramOffload
                            ? 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                            : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                        }`}
                      >
                        {breakdown.isSsdTableActive
                          ? `SSD Offload: ${breakdown.displaySsdOffloadedTableGB} GB (O(1) lazy)`
                          : isSsdTableTarget
                            ? activeGpu.isCpuOnly
                              ? 'In System RAM'
                              : 'In Unified Memory'
                            : ramOffload
                              ? `${ramOffload} ${offloadUnit} in ${state.ramType !== 'ddr5' && breakdown.showRamTypeSelector ? `${ramSpec.shortLabel} ` : ''}RAM`
                              : breakdown.sparseTableOffloadUnsupportedOnUnified
                                ? 'Unified Memory'
                                : 'All on GPU'}
                      </span>
                    </div>
                    {showLlamaCliChip && (
                      <code className="rounded bg-[var(--color-bg-subtle)] px-2 py-0.5 font-mono text-[11px] text-[var(--color-accent-text)]">
                        {cliPreview}
                      </code>
                    )}
                  </div>

                  {/* Row 1: Fast O(1) Lookup Table (N-gram / Engram / PLE) */}
                  {showTableRow && (
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-semibold text-[var(--color-text)]">Fast Lookup Table</span>
                          {isSsdTableTarget ? (
                            <span className="rounded-full bg-[var(--color-domain-4)]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-4)]">
                              {breakdown.isSsdTableActive
                                ? `O(1) lazy · ${storageSpec.shortLabel}`
                                : 'O(1) lazy read'}
                            </span>
                          ) : (
                            !breakdown.sparseTableOffloadUnsupportedOnUnified && (
                              <span className="rounded-full bg-[var(--color-domain-4)]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-4)]">
                                Fast · ~3% speed impact
                              </span>
                            )
                          )}
                          <span className="text-[11px] text-[var(--color-text-muted)]">
                            {tableMeta} · {displaySparseTableGB} GB
                          </span>
                        </div>
                        <p className="mt-0.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                          {isSsdTableTarget ? (
                            <>
                              Read once per token (O(1)): stream lazily from SSD via Direct I/O (
                              <code className="font-mono text-[var(--color-accent-text)]">--load-mode dio --lazy-mode on</code>
                              ) to free {displaySparseTableGB} GB of {activeGpu.isCpuOnly ? 'System RAM' : 'Unified Memory'} without OS page-cache bloat.
                            </>
                          ) : breakdown.sparseTableOffloadUnsupportedOnUnified ? (
                            <>
                              Unified Memory shares GPU and System RAM, so Host RAM offload won&apos;t free pool space during training.
                            </>
                          ) : (
                            'Read once per token (O(1)): move to System RAM first with almost no slowdown.'
                          )}
                        </p>
                      </div>
                      {(isSsdTableTarget || !breakdown.sparseTableOffloadUnsupportedOnUnified) && (
                        <button
                          type="button"
                          aria-pressed={state.offloadTables}
                          onClick={() => updateState({ offloadTables: !state.offloadTables })}
                          className={`min-h-[30px] shrink-0 cursor-pointer rounded-full border px-3 py-0.5 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                            state.offloadTables
                              ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white hover:opacity-90'
                              : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                          }`}
                        >
                          {isSsdTableTarget
                            ? state.offloadTables
                              ? `Streaming from SSD (-${breakdown.displaySsdOffloadedTableGB} GB)`
                              : `Stream from SSD (-${displaySparseTableGB} GB)`
                            : state.offloadTables
                              ? `In RAM (-${breakdown.displayOffloadedTableGB} GB)`
                              : `Move to RAM (-${displaySparseTableGB} GB)`}
                        </button>
                      )}
                    </div>
                  )}

                  {/* Contextual Storage Tier Selector (ONLY when O(1) sparse table is actively streamed from SSD) */}
                  {breakdown.isSsdTableActive && (
                    <div className="mt-2.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 text-[var(--color-text-muted)]">
                          <span className="font-semibold text-[var(--color-text)]">Storage Tier</span>
                          <span className="font-mono text-[11px]">
                            ~{storageSpec.sparseLookupLatencyMs} ms/tok O(1)
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-1" role="group" aria-label="Storage tier">
                          {STORAGE_TIERS.map((tier) => {
                            const active = state.storageType === tier.id;
                            return (
                              <button
                                key={tier.id}
                                type="button"
                                aria-pressed={active}
                                onClick={() => updateState({ storageType: tier.id as StorageTierId })}
                                className={`min-h-[26px] cursor-pointer rounded-full border px-2.5 font-mono text-[11px] font-semibold transition-colors ${
                                  active
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                    : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                                }`}
                              >
                                {tier.shortLabel}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                      {state.storageType === 'sata' && (
                        <p className="mt-1.5 text-[11px] leading-snug text-[var(--color-domain-5)]">
                          SATA AHCI random-read latency adds ~4–5 ms/tok for O(1) sparse table lookups.
                        </p>
                      )}
                    </div>
                  )}

                  {/* Row 2a: Offloaded Routed MoE Experts (llama.cpp --n-cpu-moe) */}
                  {showMoeRow && (
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-semibold text-[var(--color-text)]">Routed MoE Experts</span>
                          <span className="rounded-full bg-[var(--color-domain-7)]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-7)]">
                            Attention &amp; KV on GPU
                          </span>
                          <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                            {breakdown.moeOffloadLayersUsed}/{breakdown.resolvedModel.layers}L · {breakdown.displayOffloadedMoeGB} GB ({round2(breakdown.routedExpertPerLayerGB)} GB/L)
                          </span>
                        </div>
                        <p className="mt-0.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                          Runs routed experts of {breakdown.moeOffloadLayersUsed} layers on CPU RAM while keeping attention, shared experts &amp; KV cache on GPU.
                        </p>
                      </div>
                      <div className="flex flex-wrap shrink-0 items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() =>
                            updateState({
                              runtime: 'llamacpp',
                              llamaMoeCache: true,
                              offloadLayers: 0,
                              moeOffloadLayers: 0,
                              ...(breakdown.sparseTableGB > 0 ? { offloadTables: true } : {}),
                            })
                          }
                          className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-2.5 py-0.5 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
                        >
                          Try GPU LRU
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            updateState({
                              runtime: 'strata',
                              llamaMoeCache: false,
                              offloadLayers: 0,
                              moeOffloadLayers: 0,
                              ...(breakdown.sparseTableGB > 0 ? { offloadTables: true } : {}),
                            })
                          }
                          className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-domain-7)]/60 bg-[var(--color-domain-7)]/15 px-2.5 py-0.5 text-xs font-semibold text-[var(--color-domain-7)] transition-colors hover:bg-[var(--color-domain-7)] hover:text-white"
                        >
                          Try Strata
                        </button>
                        <button
                          type="button"
                          onClick={() => updateState({ moeOffloadLayers: 0 })}
                          className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-0.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)]"
                        >
                          Reset MoE (0L)
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Row 2b: Offloaded Transformer Layers (-ngl) */}
                  {showLayersRow && (
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--color-border-subtle)] pt-2.5">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-semibold text-[var(--color-text)]">Transformer Layers</span>
                          <span className="rounded-full bg-[var(--color-domain-5)]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-5)]">
                            Slower · CPU compute
                          </span>
                          <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                            {state.offloadLayers}/{breakdown.resolvedModel.layers} layers · {layerOffload} {offloadUnit} ({layerWeightLabel})
                          </span>
                        </div>
                        <p className="mt-0.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                          Runs these layers on CPU RAM; keep as few here as possible.
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => updateState({ offloadLayers: 0 })}
                        className="min-h-[30px] shrink-0 cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-0.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                      >
                        Reset layers (0L)
                      </button>
                    </div>
                  )}

                  {/* Exact Sum Reconciliation Footer (only when BOTH table and layers/MoE are in RAM) */}
                  {(showLayersRow || showMoeRow) && breakdown.offloadedTableGB > 0 && (
                    <div className="mt-2.5 border-t border-[var(--color-border-subtle)] pt-2 font-mono text-[11px] text-[var(--color-text-muted)]">
                      Total in Host RAM:{' '}
                      <strong className="text-[var(--color-text)]">{breakdown.displayRamOffloadGB} GB</strong> ={' '}
                      {breakdown.displayOffloadedTableGB} GB lookup table +{' '}
                      {showMoeRow ? `${breakdown.displayOffloadedMoeGB} GB MoE experts` : `${breakdown.displayOffloadedLayersGB} GB layers`}
                    </div>
                  )}
                </div>
              );
            })()}
          </div>

          {/* Contextual CPU-Only Friendly Hint (ONLY shown for edge / sparse MoE models that run smoothly GPU-free) */}
          {breakdown.cpuFriendlyHint && (
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-domain-4)]/45 bg-[var(--color-bg)] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0 flex-1 text-xs leading-relaxed text-[var(--color-text-muted)]">
                  <strong className="text-[var(--color-domain-4)]">Runs GPU-free on CPU RAM:</strong>{' '}
                  {breakdown.cpuFriendlyHint.fitsAtCurrentQuant ? (
                    <>
                      Needs ~{breakdown.cpuFriendlyHint.currentRamGB} GB in {breakdown.effectiveQuantLabel} (~
                      {breakdown.cpuFriendlyHint.currentCpuTokPerSec} tok/s on {breakdown.cpuFriendlyHint.targetCpuShortName})
                      {breakdown.cpuFriendlyHint.suggestQuantSwitch
                        ? `, or ~${breakdown.cpuFriendlyHint.q4RamGB} GB (~${breakdown.cpuFriendlyHint.q4CpuTokPerSec} tok/s) in Q4_K_M.`
                        : '.'}
                    </>
                  ) : (
                    <>
                      In Q4_K_M (GGUF), needs ~{breakdown.cpuFriendlyHint.q4RamGB} GB RAM (~
                      {breakdown.cpuFriendlyHint.q4CpuTokPerSec} tok/s on {breakdown.cpuFriendlyHint.targetCpuShortName}).
                    </>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      const hint = breakdown.cpuFriendlyHint;
                      if (!hint) return;
                      updateState({
                        gpuId: hint.targetCpuId,
                        gpuCount: 1,
                        offloadLayers: 0,
                        offloadTables: false,
                        runtime: 'llamacpp',
                        ...(hint.fitsAtCurrentQuant ? {} : { quantId: 'q4_k_m' }),
                      });
                    }}
                    className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-domain-4)]/60 bg-[var(--color-domain-4)]/15 px-3 py-0.5 text-xs font-semibold text-[var(--color-domain-4)] transition-colors hover:bg-[var(--color-domain-4)] hover:text-white focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  >
                    Test on {breakdown.cpuFriendlyHint.targetCpuShortName}
                  </button>
                  {breakdown.cpuFriendlyHint.suggestQuantSwitch && (
                    <button
                      type="button"
                      onClick={() => updateState({ quantId: 'q4_k_m' })}
                      className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-0.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Try Q4_K_M ({breakdown.cpuFriendlyHint.q4RamGB} GB)
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* Contextual 1-Click "Make It Fit" Smart Fix Pills (ONLY on OOM) */}
          {breakdown.status === 'oom' && breakdown.smartFixes.length > 0 && (
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-domain-6)]/50 bg-[var(--color-bg)] p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold text-[var(--color-domain-6)]">
                  Make It Fit (1-Click Fixes)
                </span>
                <span className="font-mono text-xs text-[var(--color-text-muted)]">
                  {breakdown.hostMemory?.status === 'oom'
                    ? 'Host RAM limit'
                    : `Free ${breakdown.displayOverflowGB || '<0.01'} GiB`}
                </span>
              </div>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {breakdown.smartFixes.map((fix) => (
                  <button
                    key={fix.id}
                    type="button"
                    onClick={() => updateState(fix.patch)}
                    className="inline-flex min-h-[34px] cursor-pointer items-center rounded-full border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:border-[var(--color-accent)] hover:bg-[var(--color-accent)] hover:text-white focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  >
                    {fix.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Contextual Hardware / Sharding Notes (ONLY rendered when triggered) */}
          {breakdown.isDistributedCpuCluster && (
            <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/45 bg-[var(--color-bg)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
              <strong className="text-[var(--color-text)]">
                Distributed CPU Cluster ({state.gpuCount}x):
              </strong>{' '}
              {breakdown.rawGpuCapacityGB} GB total RAM ({(activeGpu.bandwidthGBs * state.gpuCount).toLocaleString()} GB/s aggregate DDR) over{' '}
              <strong className="text-[var(--color-text)]">
                {breakdown.resolvedInterconnect?.label ?? activeGpu.clusterLinkLabel ?? '10 Gbps USB 3.2 / Ethernet'}
              </strong>
              . Decode is bounded by per-layer AllReduce tree latency + per-node DDR5 bandwidth
              {!state.unifiedOverride && activeGpu.maxUsableRatio
                ? ` (toggle "Raise to ${Math.round(activeGpu.maxUsableRatio * 100)}%" above for diskless netboot Linux).`
                : '.'}
            </div>
          )}
          {breakdown.appleMultiChipNote && (
            <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/45 bg-[var(--color-warning-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
              <strong className="text-[var(--color-text)]">Clustered Macs ({state.gpuCount}x):</strong>{' '}
              {state.gpuCount >= 8
                ? `Pipeline-parallel across ${state.gpuCount} nodes via ${breakdown.resolvedInterconnect?.label ?? activeGpu.clusterLinkLabel ?? 'Thunderbolt / 10GbE'} (${breakdown.rawGpuCapacityGB} GB unified · ${breakdown.usableGpuCapacityGB} GiB usable). Single-stream speed scales modestly with per-hop network latency.`
                : `Runs over ${breakdown.resolvedInterconnect?.label ?? activeGpu.clusterLinkLabel ?? 'Thunderbolt / RDMA'} (MLX / Exo), scaling below NVLink.`}
            </div>
          )}
          {breakdown.tpKvReplicationFactor > 1 && (
            <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/45 bg-[var(--color-warning-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
              <strong className="text-[var(--color-text)]">KV Replication ({breakdown.tpKvReplicationFactor}x):</strong>{' '}
              {state.gpuCount} GPUs exceed this model's {breakdown.resolvedModel.numKvHeads} KV heads, forcing KV replication across TP ranks.
            </div>
          )}
          {breakdown.pcieZero3Warning && (
            <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/45 bg-[var(--color-warning-subtle)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
              <strong className="text-[var(--color-text)]">PCIe Bottleneck (ZeRO-3):</strong> Consumer GPUs lack NVLink, so ZeRO-3 weight all-gather across {state.gpuCount}x PCIe cards lowers training MFU significantly.
            </div>
          )}

          {/* 3 High-Signal Key Numbers (Compact single row!) */}
          <div className="grid grid-cols-3 gap-2">
            <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2.5">
              <span className="block font-mono text-[11px] uppercase tracking-wider text-[var(--color-text-muted)]">
                Max Context
              </span>
              {(() => {
                const isActiveKvStreamUi =
                  state.mode === 'inference' &&
                  state.kvStreaming &&
                  !activeGpu.isUnified &&
                  !activeGpu.isCpuOnly &&
                  (state.runtime === 'strata' || state.runtime === 'llamacpp');
                const isKvStreamNvmeBound =
                  isActiveKvStreamUi &&
                  breakdown.nvmeExpertSpillGB > 0.1;
                const diskBoundLabel = state.storageType === 'sata' ? 'SATA-bound' : 'NVMe-bound';
                return (
                  <>
                    <span className="mt-0.5 block font-mono text-base font-bold text-[var(--color-text)]">
                      {breakdown.maxSafeContextTokens >= 1048576
                        ? isKvStreamNvmeBound
                          ? `1M+ (${diskBoundLabel})`
                          : '1M+'
                        : breakdown.maxSafeContextTokens > 0
                          ? `~${formatContextLabel(breakdown.maxSafeContextTokens)}`
                          : '0 (OOM)'}
                    </span>
                    {breakdown.isContextArchCapped && (
                      <span className="block text-[11px] font-medium text-[var(--color-domain-5)]">
                        {isKvStreamNvmeBound
                          ? `Model cap (1M+ ${diskBoundLabel})`
                          : isActiveKvStreamUi
                            ? `Model cap (RAM KV ~${formatContextLabel(breakdown.maxVramContextTokens)})`
                            : `Model cap (VRAM ~${formatContextLabel(breakdown.maxVramContextTokens)})`}
                      </span>
                    )}
                    {!breakdown.isContextArchCapped && isKvStreamNvmeBound && breakdown.maxSafeContextTokens > 0 && (
                      <span className="block text-[11px] font-medium text-[var(--color-domain-5)]">
                        {diskBoundLabel} (spills from RAM)
                      </span>
                    )}
                    {!breakdown.isContextArchCapped &&
                      !isKvStreamNvmeBound &&
                      state.mode === 'inference' &&
                      breakdown.minExpertCacheFloorGB > 0.05 &&
                      breakdown.maxSafeContextTokens > 0 && (
                        <span className="block text-[11px] font-medium text-[var(--color-text-muted)]">
                          Keeps ≥{round1(breakdown.minExpertCacheFloorGB)} GB GPU cache
                        </span>
                      )}
                    {state.mode !== 'inference' && !breakdown.isContextArchCapped && breakdown.maxSafeContextTokens > 0 && (
                      <span className="block text-[11px] font-medium text-[var(--color-text-muted)]">
                        {state.flashAttnChunkedCe
                          ? 'Chunked CE (Liger/Unsloth)'
                          : `Full FP32 logits (${Math.round(breakdown.resolvedModel.vocabSize / 1000)}K vocab)`}
                      </span>
                    )}
                  </>
                );
              })()}
            </div>

            <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2.5">
              <div className="flex items-center justify-between gap-1">
                <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-text-muted)]">
                  {state.mode === 'inference' ? 'Est. Speed' : 'Trainable'}
                </span>
                {state.mode === 'inference' && (
                  <InfoTip
                    align="right"
                    label="Decode Speed Estimate"
                    body={
                      breakdown.isMoeStreamingActive
                        ? breakdown.moeStreamingEngine === 'llamacpp_lru'
                          ? 'Models mainline llama.cpp ClassLRU dynamic GPU expert caching (--moe-cache-mib) with Zipfian locality, per-layer CPU-GPU miss sync, sub-4-bit dequantization efficiency, and optional NVMe spill.'
                          : 'Models Strata base decode with Zipfian hot-expert VRAM cache hits, parallel CPU AVX-512 / PCIe DMA cold-expert misses, per-layer sync latency, and optional NVMe spill. Enabling MTP speculative decoding (--spec) can add 1.3x–1.6x extra throughput.'
                        : 'Converts decimal GB/s specs into binary GiB/s, streams active weights plus KV cache, and includes per-layer kernel launch and MoE router overhead.'
                    }
                  />
                )}
              </div>
              <span className="mt-0.5 block font-mono text-base font-bold text-[var(--color-text)]">
                {state.mode === 'inference'
                  ? `~${breakdown.estimatedTokPerSec ?? 0} tok/s`
                  : breakdown.trainableParamsM >= 1000
                    ? `${round2(breakdown.trainableParamsM / 1000)}B`
                    : `${breakdown.trainableParamsM}M`}
              </span>
              {state.mode === 'inference' && breakdown.batchedTokPerSec !== null && (
                <span className="block text-[11px] font-medium text-[var(--color-accent-text)]">
                  ~{breakdown.batchedTokPerSec} tok/s total (batch {state.batchSize})
                </span>
              )}
              {state.mode === 'inference' && breakdown.isMoeStreamingActive ? (
                <span className="block text-[11px] font-medium text-[var(--color-domain-7)]">
                  ~{Math.round(breakdown.expertCacheHitRate * 100)}% hot-cache hit (base)
                </span>
              ) : state.mode === 'inference' && breakdown.isMoeExpertOffloadActive ? (
                <span className="block text-[11px] font-medium text-[var(--color-domain-7)]">
                  {breakdown.moeOffloadLayersUsed}/{breakdown.resolvedModel.layers}L MoE on CPU
                </span>
              ) : (
                state.mode === 'inference' &&
                breakdown.denseComparisonTokPerSec !== null && (
                  <span className="block text-[11px] font-medium text-[var(--color-domain-4)]">
                    MoE vs ~{breakdown.denseComparisonTokPerSec} dense
                  </span>
                )
              )}
            </div>

            <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2.5">
              <div className="flex items-center justify-between gap-1">
                <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-text-muted)]">
                  {state.mode === 'inference'
                    ? 'KV / 1K Tok'
                    : activeGpu.isAppleSilicon
                      ? 'Runtime'
                      : 'Sharding'}
                </span>
                {state.mode === 'inference' && (
                  <InfoTip
                    align="right"
                    label="Attention Compression"
                    body="Marginal KV growth per 1,000 tokens (excluding fixed O(1) SSM recurrent state). GQA shares KV heads across query heads; MLA compresses into a low-rank latent; SWA / Llama-4 chunked layers cap local KV at their window."
                  />
                )}
              </div>
              <span className="mt-0.5 block font-mono text-base font-bold text-[var(--color-text)]">
                {state.mode === 'inference'
                  ? breakdown.kvPer1kTokensGB > 0 && breakdown.kvPer1kTokensGB < 0.001
                    ? `~${round1(breakdown.kvPer1kTokensGB * 1024)} MB`
                    : `${breakdown.kvPer1kTokensGB} GB`
                  : activeGpu.isAppleSilicon
                    ? state.gpuCount === 1
                      ? 'MLX (Unified)'
                      : state.sharding === 'zero3'
                        ? 'MLX Full'
                        : state.sharding === 'zero2'
                          ? 'MLX Ring'
                          : 'MLX RDMA'
                    : state.gpuCount === 1
                      ? 'None (1x GPU)'
                      : state.sharding === 'zero3'
                        ? 'ZeRO-3'
                        : state.sharding === 'zero2'
                          ? 'ZeRO-2'
                          : 'DDP'}
              </span>
              {state.mode === 'inference' && breakdown.fixedSsmStateGB > 0 && (
                <span className="block text-[11px] font-medium text-[var(--color-text-muted)]">
                  +{' '}
                  {breakdown.fixedSsmStateGB < 0.01
                    ? `${Math.round(breakdown.fixedSsmStateGB * 1024)} MB`
                    : `${round2(breakdown.fixedSsmStateGB)} GB`}{' '}
                  fixed SSM state
                </span>
              )}
              {state.mode === 'inference' &&
                breakdown.kvPer1kTokensGB === 0 &&
                breakdown.kvCacheGB > 0 &&
                breakdown.resolvedModel.swaWindow && (
                  <span className="block text-[11px] font-medium text-[var(--color-domain-3)]">
                    Capped @ {formatContextLabel(breakdown.resolvedModel.swaWindow)} SWA
                  </span>
                )}
              {state.mode === 'inference' && breakdown.ramStreamedKvGB > 0.05 && (
                <span className="block text-[11px] font-medium text-[var(--color-domain-3)]">
                  {round1(breakdown.ramStreamedKvGB)} GB KV streamed in RAM
                </span>
              )}
              {state.mode === 'inference' && (breakdown.hybridSavedPct > 0 || breakdown.swaSavedPct > 0) && (
                <span className="block text-[11px] font-medium text-[var(--color-domain-3)]">
                  {breakdown.hybridSavedPct > 0 && breakdown.swaSavedPct > 0
                    ? `Hybrid + SWA`
                    : breakdown.hybridSavedPct > 0
                      ? `Hybrid saves ${breakdown.hybridSavedPct}%`
                      : `SWA saves ${breakdown.swaSavedPct}%`}
                </span>
              )}
            </div>
          </div>

          {/* Accessible Live Verdict */}
          <p
            aria-live="polite"
            className="text-xs leading-relaxed text-[var(--color-text-muted)] sm:text-sm"
          >
            <strong className="text-[var(--color-text)]">{breakdown.resolvedModel.shortName}:</strong>{' '}
            {breakdown.verdict}
          </p>

          {/* Compact Collapsible Run Command Bar (1-click Copy without visual bloat!) */}
          <div className="border-t border-[var(--color-border-subtle)] pt-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                aria-expanded={showRunCommand}
                onClick={() => setShowRunCommand((v) => !v)}
                className="inline-flex cursor-pointer items-center gap-1.5 font-mono text-xs font-semibold text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)]"
              >
                <span>{showRunCommand ? 'Hide' : 'Show'} {breakdown.runCommandLabel}</span>
                <span aria-hidden="true">{showRunCommand ? '▴' : '▾'}</span>
              </button>

              <div className="copy-control">
                <button
                  type="button"
                  onClick={handleCopyRunCommand}
                  className="inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  <span>{cmdState === 'copied' ? 'Copied!' : 'Copy Run Command'}</span>
                </button>
                <span role="status" className={cmdStatus ? 'text-xs font-medium text-[var(--color-domain-4)]' : 'sr-only'}>
                  {cmdStatus}
                </span>
              </div>
            </div>

            {showRunCommand && (
              <pre className="mt-2 overflow-x-auto rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 font-mono text-xs leading-relaxed text-[var(--color-text)]">
                <code>{breakdown.runCommand}</code>
              </pre>
            )}
          </div>
        </section>
      </div>

      {/* =================================================================== */}
      {/* VISUAL 2: INTERACTIVE "CONTEXT CLIFF" SVG CHART                     */}
      {/* =================================================================== */}
      <section
        aria-labelledby={cliffHeadingId}
        className="rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-6"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <span className="font-mono text-xs font-semibold uppercase tracking-widest text-[var(--color-domain-3)]">
              Context Cliff Curve (2K to {formatContextLabel(maxCtx)})
            </span>
            <h2 id={cliffHeadingId} className="mt-0.5 text-base font-bold text-[var(--color-text)] sm:text-lg">
              {state.mode === 'inference'
                ? breakdown.isCpuOnlySystem
                  ? 'Where Long Context Hits Your System RAM Wall (MHA vs GQA vs MLA)'
                  : 'Where Long Context Hits Your GPU Wall (MHA vs GQA vs MLA)'
                : 'Sequence Length Cliff: Gradient Checkpointing Savings'}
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
                    ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-white'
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
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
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
                <line x1={padL} y1={t.y} x2={svgW - padR} y2={t.y} stroke="var(--color-border-subtle)" strokeWidth="1" />
                <text x={padL - 10} y={t.y + 4} textAnchor="end" fill="var(--color-text-muted)" fontSize="11" fontFamily="JetBrains Mono, monospace">
                  {t.gb} GB
                </text>
              </g>
            ))}

            {xTicks.map((ctx) => {
              const x = xScale(ctx);
              return (
                <g key={ctx}>
                  <line x1={x} y1={padT + plotH} x2={x} y2={padT + plotH + 5} stroke="var(--color-border)" strokeWidth="1" />
                  <text x={x} y={padT + plotH + 20} textAnchor="middle" fill="var(--color-text-muted)" fontSize="11" fontFamily="JetBrains Mono, monospace">
                    {formatContextLabel(ctx)}
                  </text>
                </g>
              );
            })}

            <text x={padL + plotW / 2} y={svgH - 6} textAnchor="middle" fill="var(--color-text-muted)" fontSize="11" fontFamily="Inter, sans-serif">
              Context Length (Tokens)
            </text>

            <g clipPath={`url(#${clipPathId})`}>
              <rect x={padL} y={weightsFloorY} width={plotW} height={Math.max(0, padT + plotH - weightsFloorY)} fill="var(--color-accent)" opacity="0.16" />
              <line x1={padL} y1={weightsFloorY} x2={padL + plotW} y2={weightsFloorY} stroke="var(--color-accent)" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.7" />

              <path d={activeAreaPath} fill="var(--color-domain-3)" opacity="0.18" />

              {showAttentionComparison && (
                <>
                  <path d={mhaLinePath} fill="none" stroke="var(--color-domain-5)" strokeWidth="2" strokeDasharray="6 4" opacity="0.9" />
                  <path d={gqaLinePath} fill="none" stroke="var(--color-domain-3)" strokeWidth="2" strokeDasharray="4 3" opacity="0.75" />
                  {state.mode === 'inference' && (
                    <path d={mlaLinePath} fill="none" stroke="var(--color-domain-4)" strokeWidth="2" strokeDasharray="2 3" opacity="0.95" />
                  )}
                </>
              )}

              <path d={activeLinePath} fill="none" stroke="var(--color-domain-3)" strokeWidth="3" strokeLinecap="round" />

              <line x1={currentCtxX} y1={padT} x2={currentCtxX} y2={padT + plotH} stroke="var(--color-text-muted)" strokeWidth="1" strokeDasharray="2 3" opacity="0.6" />
              <circle cx={currentCtxX} cy={currentTotalY} r="5" fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
            </g>

            {!isDeltaChart && (
              <>
                <line x1={padL} y1={gpuLimitY} x2={padL + plotW} y2={gpuLimitY} stroke="var(--color-domain-6)" strokeWidth="1.8" strokeDasharray="6 4" />

                <g transform={`translate(${padL + plotW - 156}, ${Math.max(padT + 2, Math.min(padT + plotH - 22, gpuLimitY - 22))})`}>
                  <rect width="152" height="18" rx="9" fill="var(--color-bg-elevated)" stroke="var(--color-domain-6)" strokeWidth="1" />
                  <text x="76" y="12.5" textAnchor="middle" fill="var(--color-domain-6)" fontSize="10" fontWeight="700" fontFamily="JetBrains Mono, monospace">
                    USABLE LIMIT: {cliffSeries.gpuLimitGB} GB
                  </text>
                </g>
              </>
            )}

            {activeCliffX !== null && (
              <g>
                <circle cx={activeCliffX} cy={gpuLimitY} r="11" fill="var(--color-domain-6)" opacity="0.24" />
                <circle cx={activeCliffX} cy={gpuLimitY} r="5.5" fill="var(--color-domain-6)" stroke="var(--color-bg)" strokeWidth="2" />
                <g
                  transform={`translate(${Math.min(padL + plotW - 134, Math.max(padL + 6, activeCliffX - 58))}, ${Math.min(padT + plotH - 24, gpuLimitY + 10)})`}
                >
                  <rect width="116" height="20" rx="6" fill="var(--color-domain-6)" />
                  <text x="58" y="13.5" textAnchor="middle" fill="#ffffff" fontSize="10.5" fontWeight="700" fontFamily="JetBrains Mono, monospace">
                    Max fit {formatContextLabel(cliffSeries.activeCliffTokens)}
                  </text>
                </g>
              </g>
            )}
          </svg>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-4 rounded-sm bg-[var(--color-accent)] opacity-60" aria-hidden="true" />
            <span>
              {breakdown.isMoeStreamingMode ? 'Pinned Backbone' : 'Static Floor'} ({round1(cliffSeries.points[0]?.weightsFloorGB ?? 0)} GB)
            </span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-[var(--color-domain-3)]" aria-hidden="true" />
            <span>
              Active ({state.mode === 'inference' ? breakdown.resolvedModel.attentionType.toUpperCase() : state.mode.toUpperCase()}
              {breakdown.hybridSavedPct > 0 ? ' + Hybrid SSM' : ''}
              {breakdown.swaSavedPct > 0 ? ' + SWA' : ''})
            </span>
          </span>
          {showAttentionComparison && state.mode === 'inference' && (
            <>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-5)]" aria-hidden="true" />
                <span>
                  MHA:{' '}
                  <strong className="font-mono text-[var(--color-text)]">
                    {cliffSeries.mhaCliffTokens > 0 ? formatContextLabel(cliffSeries.mhaCliffTokens) : 'OOM'}
                  </strong>
                </span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-3)]" aria-hidden="true" />
                <span>
                  GQA:{' '}
                  <strong className="font-mono text-[var(--color-text)]">
                    {cliffSeries.gqaCliffTokens > 0 ? formatContextLabel(cliffSeries.gqaCliffTokens) : 'OOM'}
                  </strong>
                </span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-4 border-t-2 border-dotted border-[var(--color-domain-4)]" aria-hidden="true" />
                <span>
                  MLA:{' '}
                  <strong className="font-mono text-[var(--color-text)]">
                    {cliffSeries.mlaCliffTokens > 0 ? formatContextLabel(cliffSeries.mlaCliffTokens) : 'OOM'}
                  </strong>
                </span>
              </span>
            </>
          )}
        </div>
      </section>

      {/* =================================================================== */}
      {/* VISUAL 3: CURATED HARDWARE COMPARISON (9 KEY TIERS -> EXPAND TO 45) */}
      {/* =================================================================== */}
      {!embedMode && (
        <section
          aria-labelledby={matrixHeadingId}
          className="rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-6"
        >
          <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <span className="font-mono text-xs font-semibold uppercase tracking-widest text-[var(--color-domain-4)]">
                Hardware Comparison ({filteredHardware.length} of {hardwareRows.length} shown)
              </span>
              <h2 id={matrixHeadingId} className="mt-0.5 text-base font-bold text-[var(--color-text)] sm:text-lg">
                Can Other GPUs, Macs &amp; CPUs Run {breakdown.resolvedModel.shortName}?
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex items-center gap-1 rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5" role="group" aria-label="Sort hardware">
                {([
                  { id: 'vram', label: 'Popular' },
                  { id: 'speed', label: 'Fastest' },
                  { id: 'value', label: 'tok/s per $' },
                ] as const).map((s) => {
                  const active = matrixSort === s.id;
                  return (
                    <button
                      key={s.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setMatrixSort(s.id)}
                      className={`min-h-[30px] cursor-pointer rounded-full px-2.5 text-xs font-semibold transition-colors ${
                        active
                          ? 'bg-[var(--color-accent)] text-white'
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

          <div className="mt-3 flex flex-wrap gap-1.5" role="group" aria-label="Filter hardware category">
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
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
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
                    const prevIsCpuOrUnified = Boolean(activeGpu.isCpuOnly || activeGpu.isUnified);
                    const nextIsCpuOrUnified = Boolean(row.gpu.isCpuOnly || row.gpu.isUnified);
                    updateState({
                      gpuId: row.gpu.id,
                      gpuCount: targetCount,
                      clusterInterconnect: 'auto',
                      offloadLayers: 0,
                      moeOffloadLayers: 0,
                      ...(nextIsCpuOrUnified ? { kvStreaming: false, llamaMoeCache: false } : {}),
                      ...(prevIsCpuOrUnified !== nextIsCpuOrUnified ? { offloadTables: false } : {}),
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
                    <span className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[11px] font-bold uppercase ${pillClass}`}>
                      {statusLabel}
                    </span>
                  </div>

                  <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                    <div
                      className={`h-full rounded-full ${transitionClass}`}
                      style={{ width: `${Math.min(100, row.utilizationPct)}%`, backgroundColor: barColor }}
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
                            ? row.status === 'oom' && row.isClusterFeasible && row.minGpusNeeded > 1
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
      )}
    </div>
  );
}
