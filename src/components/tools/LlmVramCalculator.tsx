import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  CONTEXT_STEPS,
  DEFAULT_CALCULATOR_STATE,
  GPU_PRESETS,
  KV_PRECISIONS,
  MODEL_PRESETS,
  QUANT_FORMATS,
  QUICK_SCENARIOS,
  buildContextCliffSeries,
  calculateVramBreakdown,
  evaluateHardwareMatrix,
  formatContextLabel,
  getGpuPreset,
  parseStateFromSearch,
  round1,
  serializeStateToQuery,
  type AttentionType,
  type CalculatorMode,
  type CalculatorState,
  type GpuCategory,
  type KvPrecisionId,
  type QuantId,
  type VramBreakdown,
} from '@lib/utils/llmVramEngine';
import { EmbedButton } from '@components/ui/EmbedButton';

interface LlmVramCalculatorProps {
  embedMode?: boolean;
}

const GPU_GROUPS: readonly GpuCategory[] = ['Consumer GPU', 'Apple Silicon', 'Data Center'];
const GPU_COUNTS: readonly (1 | 2 | 4 | 8)[] = [1, 2, 4, 8];
const BATCH_OPTIONS: readonly number[] = [1, 2, 4, 8, 16];
const LORA_RANKS: readonly (8 | 16 | 32 | 64)[] = [8, 16, 32, 64];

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

  const gpu = getGpuPreset(state.gpuId);

  // Canvas background
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, width, height);

  // Top accent bar
  const grad = ctx.createLinearGradient(0, 0, width, 0);
  grad.addColorStop(0, palette.accent);
  grad.addColorStop(0.55, palette.kv);
  grad.addColorStop(1, palette.lora);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, 8);

  // Header brand + mode badge
  ctx.font = '300 28px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.text;
  ctx.fillText('Seeing', 56, 72);
  const seeingW = ctx.measureText('Seeing').width;
  ctx.font = '700 28px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.accent;
  ctx.fillText('ML', 56 + seeingW, 72);

  const modeBadge =
    state.mode === 'inference'
      ? `INFERENCE · ${breakdown.effectiveQuantLabel}`
      : state.mode === 'qlora'
        ? `QLORA FINE-TUNING · r=${state.loraRank}`
        : `LORA FINE-TUNING · r=${state.loraRank}`;
  ctx.font = '600 14px "JetBrains Mono", monospace';
  const badgeW = ctx.measureText(modeBadge).width + 32;
  drawRoundedRect(ctx, width - 56 - badgeW, 44, badgeW, 34, 17);
  ctx.fillStyle = palette.surface;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = palette.muted;
  ctx.fillText(modeBadge, width - 56 - badgeW + 16, 66);

  // Title + subtitle
  ctx.font = '700 42px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.text;
  ctx.fillText(`${breakdown.resolvedModel.name}`, 56, 146);

  ctx.font = '500 20px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.muted;
  const hwLine = `${state.gpuCount}x ${gpu.name} (${breakdown.gpuCapacityGB} GB) · ${formatContextLabel(state.contextLength)} context · Batch ${state.batchSize}`;
  ctx.fillText(hwLine, 56, 184);

  // Status badge pill
  const statusColor =
    breakdown.status === 'oom'
      ? palette.danger
      : breakdown.status === 'tight'
        ? palette.runtime
        : palette.good;
  const statusText =
    breakdown.status === 'oom'
      ? `OOM OVERFLOW (+${round1(breakdown.overflowGB)} GB)`
      : breakdown.status === 'tight'
        ? `TIGHT FIT (${breakdown.utilizationPct}%)`
        : `FITS COMFORTABLY (${breakdown.utilizationPct}%)`;

  ctx.font = '700 16px "JetBrains Mono", monospace';
  const stW = ctx.measureText(statusText).width + 36;
  drawRoundedRect(ctx, width - 56 - stW, 118, stW, 40, 20);
  ctx.fillStyle = statusColor;
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.fillText(statusText, width - 56 - stW + 18, 144);

  // Main VRAM Cutaway Tank Card
  drawRoundedRect(ctx, 56, 218, width - 112, 168, 18);
  ctx.fillStyle = palette.surface;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.font = '600 14px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.subtle;
  ctx.fillText('GPU VRAM BREAKDOWN', 84, 252);
  const totalStr = `${round1(breakdown.totalVramGB)} GB / ${breakdown.gpuCapacityGB} GB`;
  ctx.font = '700 18px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.text;
  const totalStrW = ctx.measureText(totalStr).width;
  ctx.fillText(totalStr, width - 84 - totalStrW, 252);

  // Tank track
  const barX = 84;
  const barY = 272;
  const barW = width - 168;
  const barH = 44;
  const tankMaxGB = Math.max(breakdown.gpuCapacityGB, breakdown.totalVramGB);

  drawRoundedRect(ctx, barX, barY, barW, barH, 10);
  ctx.fillStyle = palette.elevated;
  ctx.fill();

  const segments = [
    { label: 'Weights', gb: breakdown.gpuWeightsGB, color: palette.accent },
    ...(state.mode === 'inference'
      ? [{ label: 'KV Cache', gb: breakdown.kvCacheGB, color: palette.kv }]
      : [{ label: 'LoRA + Optim', gb: breakdown.optimizerAndGradsGB, color: palette.lora }]),
    { label: 'Activations & Runtime', gb: breakdown.activationsAndRuntimeGB, color: palette.runtime },
  ];

  let curX = barX;
  for (const seg of segments) {
    if (seg.gb <= 0.01) continue;
    const segW = Math.max(4, (seg.gb / tankMaxGB) * barW);
    ctx.fillStyle = seg.color;
    drawRoundedRect(ctx, curX, barY, Math.min(segW, barX + barW - curX), barH, 6);
    ctx.fill();
    curX += segW;
  }

  // GPU Limit vertical marker if OOM
  if (breakdown.status === 'oom') {
    const limitX = barX + (breakdown.gpuCapacityGB / tankMaxGB) * barW;
    ctx.save();
    ctx.strokeStyle = palette.danger;
    ctx.lineWidth = 3;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(limitX, barY - 8);
    ctx.lineTo(limitX, barY + barH + 8);
    ctx.stroke();
    ctx.restore();
  }

  // Legend row under tank
  let legX = 84;
  for (const seg of segments) {
    ctx.fillStyle = seg.color;
    ctx.beginPath();
    ctx.arc(legX + 6, 348, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = '600 15px Inter, system-ui, sans-serif';
    ctx.fillStyle = palette.text;
    const lbl = `${seg.label}: ${round1(seg.gb)} GB`;
    ctx.fillText(lbl, legX + 20, 353);
    legX += ctx.measureText(lbl).width + 54;
  }

  // Bottom 3 KPI cards
  const kpis = [
    {
      label: 'MAX SAFE CONTEXT',
      value:
        breakdown.maxSafeContextTokens >= 131072
          ? '128K+ tokens'
          : breakdown.maxSafeContextTokens > 0
            ? `~${formatContextLabel(breakdown.maxSafeContextTokens)} tokens`
            : 'Weights exceed VRAM',
    },
    {
      label: state.mode === 'inference' ? 'EST. DECODE SPEED' : 'TRAINABLE PARAMS',
      value:
        state.mode === 'inference'
          ? `~${breakdown.estimatedTokPerSec ?? 0} tok/s (BW ceiling)`
          : `${breakdown.trainableParamsM}M LoRA params`,
    },
    {
      label: state.mode === 'inference' ? 'ATTENTION / KV RATE' : 'GRAD CHECKPOINTING',
      value:
        state.mode === 'inference'
          ? `${breakdown.resolvedModel.attentionType.toUpperCase()} · ${breakdown.kvPer1kTokensGB} GB/1K`
          : state.gradCheckpointing
            ? 'Enabled (low activation VRAM)'
            : 'Disabled (full activations)',
    },
  ];

  const cardGap = 20;
  const cardW = (width - 112 - cardGap * 2) / 3;
  kpis.forEach((kpi, idx) => {
    const cx = 56 + idx * (cardW + cardGap);
    drawRoundedRect(ctx, cx, 412, cardW, 108, 14);
    ctx.fillStyle = palette.surface;
    ctx.fill();
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.fillStyle = palette.subtle;
    ctx.fillText(kpi.label, cx + 22, 446);

    ctx.font = '700 23px Inter, system-ui, sans-serif';
    ctx.fillStyle = palette.text;
    ctx.fillText(kpi.value, cx + 22, 488);
  });

  // Footer
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(56, 554);
  ctx.lineTo(width - 56, 554);
  ctx.stroke();

  ctx.font = '500 16px Inter, system-ui, sans-serif';
  ctx.fillStyle = palette.subtle;
  ctx.fillText('Interactive LLM VRAM, KV Cache & GPU Planner', 56, 590);

  const urlText = 'seeingml.com/tools/llm-vram-calculator';
  ctx.font = '600 16px "JetBrains Mono", monospace';
  ctx.fillStyle = palette.accent;
  const urlW = ctx.measureText(urlText).width;
  ctx.fillText(urlText, width - 56 - urlW, 590);

  const dataUrl = canvas.toDataURL('image/png');
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = `seeingml-vram-${state.modelId}-${state.gpuId}.png`;
  document.body.append(link);
  link.click();
  link.remove();
  return true;
}

export function LlmVramCalculator({ embedMode = false }: LlmVramCalculatorProps) {
  const [state, setState] = useState<CalculatorState>(DEFAULT_CALCULATOR_STATE);
  const [hasHydratedParams, setHasHydratedParams] = useState(false);
  const [showAttentionComparison, setShowAttentionComparison] = useState(true);
  const [matrixFilter, setMatrixFilter] = useState<'All' | GpuCategory>('All');
  const [shareStatus, setShareStatus] = useState('');
  const [shareState, setShareState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [exportStatus, setExportStatus] = useState('');
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false);

  const shareTimerRef = useRef<number | null>(null);
  const exportTimerRef = useRef<number | null>(null);

  const modelSelectId = useId();
  const gpuSelectId = useId();
  const ctxSliderId = useId();
  const offloadSliderId = useId();
  const customParamsId = useId();
  const customActiveId = useId();
  const customLayersId = useId();
  const customHiddenId = useId();
  const clipPathId = useId();
  const cliffHeadingId = useId();
  const matrixHeadingId = useId();

  // Read URL params once after hydration so SSR and first client render stay 100% identical
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setPrefersReducedMotion(mq.matches);
    const onMotionChange = (e: MediaQueryListEvent) => setPrefersReducedMotion(e.matches);
    mq.addEventListener?.('change', onMotionChange);

    if (window.location.search.length > 1) {
      setState(parseStateFromSearch(window.location.search));
    }
    setHasHydratedParams(true);

    return () => {
      mq.removeEventListener?.('change', onMotionChange);
      if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
      if (exportTimerRef.current !== null) window.clearTimeout(exportTimerRef.current);
    };
  }, []);

  const updateState = useCallback(
    (patch: Partial<CalculatorState>) => {
      setState((prev) => {
        const next: CalculatorState = { ...prev, ...patch };
        if (typeof window !== 'undefined' && !embedMode && hasHydratedParams) {
          const query = serializeStateToQuery(next);
          const nextUrl = `${window.location.pathname}?${query}${window.location.hash}`;
          window.history.replaceState(null, '', nextUrl);
        }
        return next;
      });
    },
    [embedMode, hasHydratedParams],
  );

  const updateCustomModel = useCallback(
    (patch: Partial<CalculatorState['customModel']>) => {
      setState((prev) => {
        const merged = { ...prev.customModel, ...patch };
        if (merged.activeParamsB > merged.totalParamsB) {
          merged.activeParamsB = merged.totalParamsB;
        }
        const next: CalculatorState = {
          ...prev,
          modelId: 'custom',
          customModel: merged,
          offloadLayers: Math.min(prev.offloadLayers, merged.layers),
        };
        if (typeof window !== 'undefined' && !embedMode && hasHydratedParams) {
          const query = serializeStateToQuery(next);
          window.history.replaceState(null, '', `${window.location.pathname}?${query}${window.location.hash}`);
        }
        return next;
      });
    },
    [embedMode, hasHydratedParams],
  );

  const breakdown = useMemo(() => calculateVramBreakdown(state), [state]);
  const cliffSeries = useMemo(() => buildContextCliffSeries(state, breakdown), [state, breakdown]);
  const hardwareRows = useMemo(
    () => (embedMode ? [] : evaluateHardwareMatrix(state)),
    [embedMode, state],
  );
  const activeGpu = useMemo(() => getGpuPreset(state.gpuId), [state.gpuId]);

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

  const handleCopyShareLink = useCallback(async () => {
    const query = serializeStateToQuery(state);
    const origin =
      typeof window !== 'undefined' ? window.location.origin : 'https://seeingml.com';
    const shareUrl = `${origin}/tools/llm-vram-calculator/?${query}`;

    let ok = false;
    try {
      await navigator.clipboard.writeText(shareUrl);
      ok = true;
    } catch {
      ok = legacyCopy(shareUrl);
    }

    if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
    let msg = ok ? 'Share link copied' : 'Copy failed';
    if (msg === lastCopyAnnouncement) msg += '\u00A0';
    lastCopyAnnouncement = msg;
    setShareStatus(msg);
    setShareState(ok ? 'copied' : 'failed');

    shareTimerRef.current = window.setTimeout(() => {
      setShareStatus('');
      setShareState('idle');
    }, 2200);
  }, [state]);

  const handleExportPng = useCallback(() => {
    const ok = exportSpecCardPng(state, breakdown);
    if (exportTimerRef.current !== null) window.clearTimeout(exportTimerRef.current);
    setExportStatus(ok ? 'Saved PNG card' : 'Export unavailable');
    exportTimerRef.current = window.setTimeout(() => setExportStatus(''), 2200);
  }, [state, breakdown]);

  // ─── Cutaway Tank Geometry ─────────────────────────────────────────────────
  const tankMaxGB = Math.max(breakdown.gpuCapacityGB, breakdown.totalVramGB);
  const limitMarkerPct = Math.min(100, (breakdown.gpuCapacityGB / tankMaxGB) * 100);

  const memoryLayers = useMemo(() => {
    const layers = [
      {
        id: 'weights',
        label: 'Model Weights',
        shortLabel: 'Weights',
        gb: breakdown.gpuWeightsGB,
        pctOfTank: (breakdown.gpuWeightsGB / tankMaxGB) * 100,
        pctOfTotal: breakdown.totalVramGB > 0 ? (breakdown.gpuWeightsGB / breakdown.totalVramGB) * 100 : 0,
        color: 'var(--color-accent)',
        note: `${breakdown.resolvedModel.totalParamsB}B params · ${breakdown.effectiveQuantLabel}`,
      },
      ...(state.mode === 'inference'
        ? [
            {
              id: 'kv',
              label: 'KV Cache',
              shortLabel: 'KV Cache',
              gb: breakdown.kvCacheGB,
              pctOfTank: (breakdown.kvCacheGB / tankMaxGB) * 100,
              pctOfTotal: breakdown.totalVramGB > 0 ? (breakdown.kvCacheGB / breakdown.totalVramGB) * 100 : 0,
              color: 'var(--color-domain-3)',
              note: `${formatContextLabel(state.contextLength)} ctx · ${state.kvPrecisionId.toUpperCase()} · ${breakdown.resolvedModel.attentionType.toUpperCase()}`,
            },
          ]
        : [
            {
              id: 'lora',
              label: 'LoRA & Optimizer',
              shortLabel: 'LoRA + Optim',
              gb: breakdown.optimizerAndGradsGB,
              pctOfTank: (breakdown.optimizerAndGradsGB / tankMaxGB) * 100,
              pctOfTotal:
                breakdown.totalVramGB > 0
                  ? (breakdown.optimizerAndGradsGB / breakdown.totalVramGB) * 100
                  : 0,
              color: 'var(--color-domain-7)',
              note: `r=${state.loraRank} · ${breakdown.trainableParamsM}M trainable + AdamW`,
            },
          ]),
      {
        id: 'runtime',
        label: state.mode === 'inference' ? 'Activations & Runtime' : 'Training Activations',
        shortLabel: 'Activations',
        gb: breakdown.activationsAndRuntimeGB,
        pctOfTank: (breakdown.activationsAndRuntimeGB / tankMaxGB) * 100,
        pctOfTotal:
          breakdown.totalVramGB > 0
            ? (breakdown.activationsAndRuntimeGB / breakdown.totalVramGB) * 100
            : 0,
        color: 'var(--color-domain-5)',
        note:
          state.mode === 'inference'
            ? 'CUDA/Metal kernels + scratchpad'
            : state.gradCheckpointing
              ? 'Checkpointed forward pass'
              : 'Full uncheckpointed activations',
      },
    ];
    return layers;
  }, [breakdown, state, tankMaxGB]);

  // ─── Context Cliff SVG Geometry ────────────────────────────────────────────
  const svgW = 720;
  const svgH = 290;
  const padL = 62;
  const padR = 26;
  const padT = 24;
  const padB = 44;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const minCtx = 2048;
  const maxCtx = 131072;

  const xScale = (ctx: number) =>
    Number((padL + ((Math.max(minCtx, Math.min(maxCtx, ctx)) - minCtx) / (maxCtx - minCtx)) * plotW).toFixed(2));
  const yScale = (gb: number) =>
    Number((padT + plotH - (Math.max(0, Math.min(cliffSeries.maxYGB, gb)) / cliffSeries.maxYGB) * plotH).toFixed(2));

  const buildPath = (getter: (p: (typeof cliffSeries.points)[number]) => number) =>
    cliffSeries.points
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xScale(p.contextTokens)} ${yScale(getter(p))}`)
      .join(' ');

  const activeLinePath = buildPath((p) => p.activeTotalGB);
  const mhaLinePath = buildPath((p) => p.mhaTotalGB);
  const gqaLinePath = buildPath((p) => p.gqaTotalGB);
  const mlaLinePath = buildPath((p) => p.mlaTotalGB);

  const weightsFloorY = yScale(cliffSeries.points[0]?.weightsFloorGB ?? 0);
  const activeAreaPath = `${activeLinePath} L ${xScale(maxCtx)} ${weightsFloorY} L ${xScale(minCtx)} ${weightsFloorY} Z`;
  const gpuLimitY = yScale(cliffSeries.gpuLimitGB);
  const currentCtxX = xScale(state.contextLength);
  const currentTotalY = yScale(breakdown.totalVramGB);

  const activeCliffInChart =
    cliffSeries.activeCliffTokens >= minCtx && cliffSeries.activeCliffTokens <= maxCtx;
  const activeCliffX = activeCliffInChart ? xScale(cliffSeries.activeCliffTokens) : null;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => ({
    gb: round1(cliffSeries.maxYGB * frac),
    y: yScale(cliffSeries.maxYGB * frac),
  }));
  const xTicks = [2048, 16384, 32768, 65536, 98304, 131072];

  const filteredHardware = useMemo(
    () =>
      matrixFilter === 'All'
        ? hardwareRows
        : hardwareRows.filter((row) => row.gpu.category === matrixFilter),
    [hardwareRows, matrixFilter],
  );

  const statusBadgeClasses =
    breakdown.status === 'oom'
      ? 'border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)] text-white'
      : breakdown.status === 'tight'
        ? 'border-[var(--color-domain-5)]/50 bg-[var(--color-domain-5)] text-white'
        : 'border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)] text-white';

  const statusBadgeText =
    breakdown.status === 'oom'
      ? `OOM OVERFLOW (+${round1(breakdown.overflowGB)} GB)`
      : breakdown.status === 'tight'
        ? `TIGHT FIT · ${breakdown.utilizationPct}%`
        : `FITS · ${breakdown.utilizationPct}%`;

  const transitionClass = prefersReducedMotion ? '' : 'transition-all duration-300';

  return (
    <div className={`flex flex-col ${embedMode ? 'gap-4' : 'gap-6'}`}>
      {/* Top Toolbar: Mode Switcher + Share/Export/Embed */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          className="inline-flex flex-wrap items-center gap-1 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-1"
          role="group"
          aria-label="Workload mode"
        >
          {([
            { id: 'inference', label: 'Inference' },
            { id: 'lora', label: 'LoRA Fine-Tune' },
            { id: 'qlora', label: 'QLoRA 4-Bit' },
          ] as const).map((m) => {
            const active = state.mode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                aria-pressed={active}
                onClick={() => updateState({ mode: m.id as CalculatorMode })}
                className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] px-3.5 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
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

        {!embedMode && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="copy-control">
              <button
                type="button"
                onClick={handleCopyShareLink}
                className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <path
                    d="M6.5 9.5l3-3M5.5 10.5l-1 1a2.12 2.12 0 0 1-3-3l1.5-1.5a2.12 2.12 0 0 1 3 0M10.5 5.5l1-1a2.12 2.12 0 0 1 3 3L13 9a2.12 2.12 0 0 1-3 0"
                    stroke="currentColor"
                    strokeWidth="1.4"
                    strokeLinecap="round"
                  />
                </svg>
                <span>{shareState === 'copied' ? 'Copied Link!' : 'Copy Share Link'}</span>
              </button>
              <span
                role="status"
                className={`text-xs font-medium transition-opacity ${
                  shareStatus
                    ? shareState === 'failed'
                      ? 'text-[var(--color-domain-6)] opacity-100'
                      : 'text-[var(--color-domain-4)] opacity-100'
                    : 'sr-only opacity-0'
                }`}
              >
                {shareStatus}
              </span>
            </div>

            <div className="inline-flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleExportPng}
                className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <path
                    d="M8 2.5v7.5m0 0L5 7m3 3l3-3M2.5 11.5v1a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-1"
                    stroke="currentColor"
                    strokeWidth="1.4"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span>Export Spec Card (PNG)</span>
              </button>
              {exportStatus && (
                <span role="status" className="text-xs font-medium text-[var(--color-domain-4)]">
                  {exportStatus}
                </span>
              )}
            </div>

            <EmbedButton
              embedId="llm-vram-calculator"
              title="LLM VRAM, KV Cache & GPU Planner"
              canonicalUrl="https://seeingml.com/tools/llm-vram-calculator/"
              compactHeight={640}
              standardHeight={780}
              tallHeight={940}
            />
          </div>
        )}
      </div>

      {/* Quick Scenario Preset Strip */}
      <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Quick scenarios">
        <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
          Try a setup:
        </span>
        {QUICK_SCENARIOS.map((sc) => (
          <button
            key={sc.id}
            type="button"
            title={sc.caption}
            onClick={() => updateState(sc.state)}
            className="min-h-[32px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1 text-[11px] font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-elevated)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            {sc.label}
          </button>
        ))}
      </div>

      {/* =================================================================== */}
      {/* VISUAL 1: LIVE GPU VRAM CUTAWAY TANK (HERO VISUAL)                  */}
      {/* =================================================================== */}
      <section
        aria-label="Live GPU VRAM cutaway tank"
        className={`rounded-[var(--radius-xl)] border p-4 sm:p-6 ${
          breakdown.status === 'oom'
            ? 'border-[var(--color-domain-6)]/70 bg-[var(--color-bg-subtle)]'
            : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)]'
        }`}
      >
        {/* Tank Header */}
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                {state.gpuCount}x {activeGpu.shortName} · {breakdown.gpuCapacityGB} GB{' '}
                {activeGpu.isUnified ? 'Unified' : 'VRAM'}
              </span>
              <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2 py-0.5 font-mono text-[10px] text-[var(--color-text-subtle)]">
                {activeGpu.bandwidthGBs.toLocaleString()} GB/s/chip
              </span>
            </div>
            <div className="mt-1 flex flex-wrap items-baseline gap-2.5">
              <span className="font-mono text-2xl font-bold tracking-tight text-[var(--color-text)] sm:text-3xl">
                {round1(breakdown.totalVramGB)} GB
              </span>
              <span className="font-mono text-sm text-[var(--color-text-subtle)]">
                / {breakdown.gpuCapacityGB} GB capacity
              </span>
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

        {/* Hardware Cutaway Tank Bar */}
        <div className="mt-5">
          <div className="relative h-12 w-full overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-1">
            {/* Subtle hardware capacity tick guides */}
            <div className="pointer-events-none absolute inset-0 flex" aria-hidden="true">
              {[25, 50, 75].map((tick) => {
                const pos = (tick / 100) * limitMarkerPct;
                return (
                  <div
                    key={tick}
                    className="absolute bottom-0 top-0 border-l border-dashed border-[var(--color-border-subtle)]"
                    style={{ left: `${pos}%` }}
                  />
                );
              })}
            </div>

            {/* Animated stacked memory layers */}
            <div className="relative flex h-full w-full items-stretch gap-0.5 overflow-hidden rounded-[calc(var(--radius-lg)-4px)]">
              {memoryLayers.map((layer) => {
                if (layer.gb <= 0.01) return null;
                return (
                  <div
                    key={layer.id}
                    title={`${layer.label}: ${round1(layer.gb)} GB (${round1(layer.pctOfTotal)}%)`}
                    className={`relative flex h-full items-center justify-center overflow-hidden rounded-[4px] ${transitionClass}`}
                    style={{
                      width: `${Math.max(1.2, layer.pctOfTank)}%`,
                      backgroundColor: layer.color,
                    }}
                  >
                    {layer.pctOfTank >= 14 && (
                      <span className="truncate px-1.5 font-mono text-[11px] font-bold text-white drop-shadow-[0_1px_1px_rgba(0,0,0,0.45)]">
                        {layer.shortLabel} {round1(layer.gb)}G
                      </span>
                    )}
                  </div>
                );
              })}

              {/* Empty headroom indicator */}
              {breakdown.status !== 'oom' && breakdown.headroomGB > 0.2 && (
                <div className="flex flex-1 items-center justify-end pr-2.5">
                  <span className="hidden font-mono text-[11px] text-[var(--color-text-subtle)] sm:inline">
                    {round1(breakdown.headroomGB)} GB free
                  </span>
                </div>
              )}
            </div>

            {/* Glowing OOM Overflow Cap Line */}
            {breakdown.status === 'oom' && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute bottom-0 top-0 z-10 border-r-2 border-dashed border-[var(--color-domain-6)]"
                style={{
                  left: `${limitMarkerPct}%`,
                  boxShadow: '0 0 12px var(--color-domain-6)',
                }}
              />
            )}
          </div>

          {/* Capacity Scale Labels */}
          <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
            <span>0 GB</span>
            {breakdown.status === 'oom' ? (
              <span className="font-semibold text-[var(--color-domain-6)]">
                GPU Limit: {breakdown.gpuCapacityGB} GB (Overflow +{round1(breakdown.overflowGB)} GB)
              </span>
            ) : (
              <span>{round1(breakdown.gpuCapacityGB / 2)} GB</span>
            )}
            <span>{round1(tankMaxGB)} GB</span>
          </div>

          {/* System RAM Offload Bar (when layers are offloaded) */}
          {breakdown.ramOffloadGB > 0 && state.mode === 'inference' && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3.5 py-2 text-xs">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-sm bg-[var(--color-text-subtle)]" aria-hidden="true" />
                <span className="font-semibold text-[var(--color-text)]">
                  System RAM Offload: {round1(breakdown.ramOffloadGB)} GB
                </span>
                <span className="text-[var(--color-text-muted)]">
                  ({state.offloadLayers} of {breakdown.resolvedModel.layers} layers on CPU RAM)
                </span>
              </div>
              <code className="rounded bg-[var(--color-bg)] px-2 py-0.5 font-mono text-[11px] text-[var(--color-accent-text)]">
                llama.cpp -ngl {breakdown.resolvedModel.layers - state.offloadLayers}
              </code>
            </div>
          )}
        </div>

        {/* Layer Legend Breakdown Cards */}
        <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
          {memoryLayers.map((layer) => (
            <div
              key={layer.id}
              className="flex items-start gap-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2.5"
            >
              <span
                className="mt-1 h-3 w-3 shrink-0 rounded-[3px]"
                style={{ backgroundColor: layer.color }}
                aria-hidden="true"
              />
              <div className="min-w-0 flex-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-xs font-semibold text-[var(--color-text)]">{layer.label}</span>
                  <span className="font-mono text-xs font-bold text-[var(--color-text)]">
                    {round1(layer.gb)} GB
                    <span className="ml-1 font-normal text-[var(--color-text-subtle)]">
                      ({Math.round(layer.pctOfTotal)}%)
                    </span>
                  </span>
                </div>
                <p className="mt-0.5 truncate text-[11px] text-[var(--color-text-subtle)]">
                  {layer.note}
                </p>
              </div>
            </div>
          ))}
        </div>

        {/* 1-Click "Make It Fit" Smart Fix Pills (Visible on OOM) */}
        {breakdown.status === 'oom' && breakdown.smartFixes.length > 0 && (
          <div className="mt-4 rounded-[var(--radius-lg)] border border-[var(--color-domain-6)]/45 bg-[var(--color-bg)] p-3.5 sm:p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-bold text-[var(--color-domain-6)]">
                Make It Fit (1-Click Fixes)
              </span>
              <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                Need to free at least {round1(breakdown.overflowGB)} GB
              </span>
            </div>
            <div className="mt-2.5 flex flex-wrap gap-2">
              {breakdown.smartFixes.map((fix) => (
                <button
                  key={fix.id}
                  type="button"
                  title={fix.detail}
                  onClick={() => updateState(fix.patch)}
                  className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-full border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-3.5 py-1.5 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:border-[var(--color-accent)] hover:bg-[var(--color-accent)] hover:text-white focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  <span>{fix.label}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Apple Silicon Unified Memory Caution */}
        {breakdown.unifiedMemoryWarning && (
          <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/40 bg-[var(--color-warning-subtle)] px-3.5 py-2 text-xs text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Apple Silicon note:</strong> macOS reserves roughly 25% of unified memory for the OS by default (~{Math.round(breakdown.gpuCapacityGB * 0.75)} GB default Metal pool). You can raise the GPU wired limit via{' '}
            <code className="font-mono text-[11px]">sysctl iogpu.wired_limit_mb</code>.
          </div>
        )}

        {/* Telemetry KPI Strip */}
        <div className="mt-4 grid grid-cols-2 gap-2.5 lg:grid-cols-4">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]/65 px-3 py-2.5">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Max Safe Context
            </span>
            <span className="mt-1 block font-mono text-base font-bold text-[var(--color-text)]">
              {breakdown.maxSafeContextTokens >= 131072
                ? '128K+'
                : breakdown.maxSafeContextTokens > 0
                  ? `~${formatContextLabel(breakdown.maxSafeContextTokens)}`
                  : '0 (OOM)'}
            </span>
            <span className="block text-[11px] text-[var(--color-text-subtle)]">
              Before hitting {breakdown.gpuCapacityGB} GB wall
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]/65 px-3 py-2.5">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              {state.mode === 'inference' ? 'Est. Decode Speed' : 'Trainable Adapters'}
            </span>
            <span className="mt-1 block font-mono text-base font-bold text-[var(--color-text)]">
              {state.mode === 'inference'
                ? `~${breakdown.estimatedTokPerSec ?? 0} tok/s`
                : `${breakdown.trainableParamsM}M`}
            </span>
            <span className="block text-[11px] text-[var(--color-text-subtle)]">
              {state.mode === 'inference'
                ? breakdown.denseComparisonTokPerSec !== null
                  ? `MoE boost vs ~${breakdown.denseComparisonTokPerSec} tok/s dense`
                  : 'Memory-bandwidth ceiling'
                : `${round1((breakdown.trainableParamsM / (breakdown.resolvedModel.totalParamsB * 1000)) * 100)}% of base weights`}
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]/65 px-3 py-2.5">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              {state.mode === 'inference' ? 'KV Cache Growth' : 'Base Precision'}
            </span>
            <span className="mt-1 block font-mono text-base font-bold text-[var(--color-text)]">
              {state.mode === 'inference'
                ? `${breakdown.kvPer1kTokensGB} GB`
                : state.mode === 'qlora'
                  ? 'NF4 4-bit'
                  : 'BF16 16-bit'}
            </span>
            <span className="block text-[11px] text-[var(--color-text-subtle)]">
              {state.mode === 'inference'
                ? `Per 1K tokens (${breakdown.resolvedModel.attentionType.toUpperCase()})`
                : state.mode === 'qlora'
                  ? 'Double quant + 8-bit AdamW'
                  : 'Full 16-bit frozen weights'}
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]/65 px-3 py-2.5">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Active vs Total Params
            </span>
            <span className="mt-1 block font-mono text-base font-bold text-[var(--color-text)]">
              {breakdown.resolvedModel.activeParamsB}B / {breakdown.resolvedModel.totalParamsB}B
            </span>
            <span className="block text-[11px] text-[var(--color-text-subtle)]">
              {breakdown.resolvedModel.isMoE ? 'Sparse MoE (fast decode)' : 'Dense model (all active)'}
            </span>
          </div>
        </div>

        {/* Accessible Plain-English Verdict Bar */}
        <p
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs font-medium leading-relaxed text-[var(--color-text)] sm:text-sm"
        >
          {breakdown.verdict}
        </p>
      </section>

      {/* =================================================================== */}
      {/* CONTROLS DECK (2-COLUMN RESPONSIVE)                                 */}
      {/* =================================================================== */}
      <section aria-label="Model and hardware configuration" className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Card A: Model & Quantization */}
        <div className="flex flex-col gap-4 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-5">
          <div>
            <label
              htmlFor={modelSelectId}
              className="block text-xs font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]"
            >
              1. Model Architecture
            </label>
            <select
              id={modelSelectId}
              value={state.modelId}
              onChange={(e) => {
                const nextId = e.target.value;
                const preset = MODEL_PRESETS.find((m) => m.id === nextId);
                updateState({
                  modelId: nextId,
                  offloadLayers: 0,
                  ...(preset ? { contextLength: Math.min(state.contextLength, preset.maxContext) } : {}),
                });
              }}
              className="mt-1.5 min-h-[42px] w-full cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-sm font-medium text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {['Meta Llama', 'Alibaba Qwen', 'DeepSeek', 'Google Gemma', 'Mistral'].map((family) => (
                <optgroup key={family} label={family}>
                  {MODEL_PRESETS.filter((m) => m.family === family).map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.totalParamsB}B{m.isMoE ? `, ${m.activeParamsB}B active` : ''})
                    </option>
                  ))}
                </optgroup>
              ))}
              <optgroup label="Custom">
                <option value="custom">Custom Model (configure params, layers &amp; attention)</option>
              </optgroup>
            </select>
            <p className="mt-1.5 font-mono text-[11px] text-[var(--color-text-subtle)]">
              {breakdown.resolvedModel.architectureNote}
            </p>
          </div>

          {/* Custom Model Sliders */}
          {state.modelId === 'custom' && (
            <div className="flex flex-col gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <div className="flex justify-between text-xs">
                    <label htmlFor={customParamsId} className="font-medium text-[var(--color-text-muted)]">
                      Total Params
                    </label>
                    <span className="font-mono font-semibold text-[var(--color-text)]">
                      {state.customModel.totalParamsB}B
                    </span>
                  </div>
                  <input
                    id={customParamsId}
                    type="range"
                    min={1}
                    max={405}
                    step={1}
                    value={Math.round(state.customModel.totalParamsB)}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      updateCustomModel({ totalParamsB: val, activeParamsB: val });
                    }}
                    className="vdb-range mt-1.5 w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs">
                    <label htmlFor={customActiveId} className="font-medium text-[var(--color-text-muted)]">
                      Active Params (MoE)
                    </label>
                    <span className="font-mono font-semibold text-[var(--color-text)]">
                      {state.customModel.activeParamsB}B
                    </span>
                  </div>
                  <input
                    id={customActiveId}
                    type="range"
                    min={1}
                    max={Math.max(1, Math.round(state.customModel.totalParamsB))}
                    step={1}
                    value={Math.round(state.customModel.activeParamsB)}
                    onChange={(e) => updateCustomModel({ activeParamsB: Number(e.target.value) })}
                    className="vdb-range mt-1.5 w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs">
                    <label htmlFor={customLayersId} className="font-medium text-[var(--color-text-muted)]">
                      Layers
                    </label>
                    <span className="font-mono font-semibold text-[var(--color-text)]">
                      {state.customModel.layers}
                    </span>
                  </div>
                  <input
                    id={customLayersId}
                    type="range"
                    min={12}
                    max={128}
                    step={2}
                    value={state.customModel.layers}
                    onChange={(e) => updateCustomModel({ layers: Number(e.target.value) })}
                    className="vdb-range mt-1.5 w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs">
                    <label htmlFor={customHiddenId} className="font-medium text-[var(--color-text-muted)]">
                      Hidden Size
                    </label>
                    <span className="font-mono font-semibold text-[var(--color-text)]">
                      {state.customModel.hiddenDim}
                    </span>
                  </div>
                  <input
                    id={customHiddenId}
                    type="range"
                    min={1024}
                    max={16384}
                    step={512}
                    value={state.customModel.hiddenDim}
                    onChange={(e) => updateCustomModel({ hiddenDim: Number(e.target.value) })}
                    className="vdb-range mt-1.5 w-full"
                  />
                </div>
              </div>

              <div>
                <span className="block text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Attention Type
                </span>
                <div className="mt-1.5 flex flex-wrap gap-1.5" role="group" aria-label="Custom model attention type">
                  {(['mha', 'gqa', 'mqa', 'mla'] as const).map((attn) => {
                    const active = state.customModel.attentionType === attn;
                    return (
                      <button
                        key={attn}
                        type="button"
                        aria-pressed={active}
                        onClick={() => updateCustomModel({ attentionType: attn as AttentionType })}
                        className={`min-h-[34px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs font-semibold uppercase transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                          active
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                        }`}
                      >
                        {attn}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {/* Quantization Pills (Inference) OR LoRA Training Controls */}
          {state.mode === 'inference' ? (
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  2. Weight Quantization (GGUF / FP8 / FP16)
                </span>
                <span className="font-mono text-[11px] text-[var(--color-accent-text)]">
                  {breakdown.effectiveBpw} bpw
                </span>
              </div>
              <div className="mt-2 grid grid-cols-3 gap-1.5" role="group" aria-label="Weight quantization format">
                {QUANT_FORMATS.map((q) => {
                  const active = state.quantId === q.id;
                  return (
                    <button
                      key={q.id}
                      type="button"
                      aria-pressed={active}
                      title={`${q.label}: ${q.qualityNote}`}
                      onClick={() => updateState({ quantId: q.id as QuantId })}
                      className={`flex min-h-[42px] cursor-pointer flex-col items-start justify-center rounded-[var(--radius-md)] border px-2.5 py-1.5 text-left transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      <span className="font-mono text-xs font-bold leading-tight">{q.shortLabel}</span>
                      <span
                        className={`text-[10px] leading-tight ${
                          active ? 'text-white/85' : 'text-[var(--color-text-subtle)]'
                        }`}
                      >
                        {q.bpw} bpw
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="flex flex-col gap-3.5">
              <div>
                <span className="block text-xs font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  2. LoRA Rank (Adapter Capacity)
                </span>
                <div className="mt-2 flex gap-2" role="group" aria-label="LoRA rank">
                  {LORA_RANKS.map((rank) => {
                    const active = state.loraRank === rank;
                    return (
                      <button
                        key={rank}
                        type="button"
                        aria-pressed={active}
                        onClick={() => updateState({ loraRank: rank })}
                        className={`min-h-[38px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-bold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                          active
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                        }`}
                      >
                        r = {rank}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="flex items-center justify-between gap-3 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-2.5">
                <div>
                  <span className="block text-xs font-semibold text-[var(--color-text)]">
                    Gradient Checkpointing
                  </span>
                  <span className="block text-[11px] text-[var(--color-text-subtle)]">
                    Trades ~20% compute time for 5x to 8x lower activation VRAM
                  </span>
                </div>
                <button
                  type="button"
                  aria-pressed={state.gradCheckpointing}
                  onClick={() => updateState({ gradCheckpointing: !state.gradCheckpointing })}
                  className={`min-h-[36px] min-w-[68px] shrink-0 cursor-pointer rounded-full border px-3 font-mono text-xs font-bold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    state.gradCheckpointing
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {state.gradCheckpointing ? 'ON' : 'OFF'}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Card B: Context, KV Cache, Hardware & Offload */}
        <div className="flex flex-col gap-4 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-5">
          {/* Target GPU + Multi-GPU Count */}
          <div>
            <label
              htmlFor={gpuSelectId}
              className="block text-xs font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]"
            >
              3. Target GPU / Apple Silicon
            </label>
            <div className="mt-1.5 flex flex-col gap-2 sm:flex-row">
              <select
                id={gpuSelectId}
                value={state.gpuId}
                onChange={(e) => updateState({ gpuId: e.target.value })}
                className="min-h-[42px] flex-1 cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-sm font-medium text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {GPU_GROUPS.map((cat) => (
                  <optgroup key={cat} label={cat}>
                    {GPU_PRESETS.filter((g) => g.category === cat).map((g) => (
                      <option key={g.id} value={g.id}>
                        {g.name} · {g.bandwidthGBs} GB/s
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>

              <div className="flex gap-1" role="group" aria-label="GPU count">
                {GPU_COUNTS.map((cnt) => {
                  const active = state.gpuCount === cnt;
                  return (
                    <button
                      key={cnt}
                      type="button"
                      aria-pressed={active}
                      onClick={() => updateState({ gpuCount: cnt })}
                      className={`min-h-[42px] min-w-[44px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-bold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] sm:flex-none ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      {cnt}x
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Context Length Slider */}
          <div>
            <div className="flex items-center justify-between">
              <label
                htmlFor={ctxSliderId}
                className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]"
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
              className="vdb-range mt-2 w-full"
            />
            <div className="mt-1 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
              {CONTEXT_STEPS.map((step) => (
                <button
                  key={step}
                  type="button"
                  onClick={() => updateState({ contextLength: step })}
                  className={`cursor-pointer rounded px-1 py-0.5 transition-colors hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-[var(--color-accent)] ${
                    state.contextLength === step ? 'font-bold text-[var(--color-accent-text)]' : ''
                  }`}
                >
                  {formatContextLabel(step)}
                </button>
              ))}
            </div>
          </div>

          {/* KV Cache Precision + Batch Size */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {state.mode === 'inference' && (
              <div>
                <span className="block text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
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
                        title={kv.label}
                        onClick={() => updateState({ kvPrecisionId: kv.id as KvPrecisionId })}
                        className={`min-h-[36px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                          active
                            ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-white'
                            : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-3)]'
                        }`}
                      >
                        {kv.shortLabel}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div className={state.mode === 'inference' ? '' : 'sm:col-span-2'}>
              <span className="block text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                {state.mode === 'inference' ? 'Concurrent Users (Batch)' : 'Micro-Batch Size'}
              </span>
              <div className="mt-1.5 flex gap-1.5" role="group" aria-label="Batch size">
                {BATCH_OPTIONS.map((b) => {
                  const active = state.batchSize === b;
                  return (
                    <button
                      key={b}
                      type="button"
                      aria-pressed={active}
                      onClick={() => updateState({ batchSize: b })}
                      className={`min-h-[36px] flex-1 cursor-pointer rounded-[var(--radius-md)] border font-mono text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      {b}x
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* CPU / RAM Layer Offload Slider (Inference mode) */}
          {state.mode === 'inference' && (
            <div className="border-t border-[var(--color-border-subtle)] pt-3">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor={offloadSliderId}
                  className="text-xs font-medium text-[var(--color-text-muted)]"
                >
                  CPU / RAM Offload ({state.offloadLayers} / {breakdown.resolvedModel.layers} layers off GPU)
                </label>
                <span className="font-mono text-xs font-semibold text-[var(--color-text)]">
                  {breakdown.ramOffloadGB > 0 ? `${round1(breakdown.ramOffloadGB)} GB RAM` : 'All on GPU'}
                </span>
              </div>
              <input
                id={offloadSliderId}
                type="range"
                min={0}
                max={breakdown.resolvedModel.layers}
                step={1}
                value={Math.min(state.offloadLayers, breakdown.resolvedModel.layers)}
                onChange={(e) => updateState({ offloadLayers: Number(e.target.value) })}
                className="vdb-range mt-1.5 w-full"
              />
            </div>
          )}
        </div>
      </section>

      {/* =================================================================== */}
      {/* VISUAL 2: INTERACTIVE "CONTEXT CLIFF" SVG CHART                     */}
      {/* =================================================================== */}
      <section
        aria-labelledby={cliffHeadingId}
        className="rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-6"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <span className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--color-domain-3)]">
              Visual 2 · Memory Growth Curve
            </span>
            <h2 id={cliffHeadingId} className="mt-0.5 text-base font-bold text-[var(--color-text)] sm:text-lg">
              {state.mode === 'inference'
                ? 'The Context Cliff: Why Attention Architecture Decides Long Context'
                : 'Sequence Length Cliff: Activation Memory With vs Without Checkpointing'}
            </h2>
          </div>

          <button
            type="button"
            aria-pressed={showAttentionComparison}
            onClick={() => setShowAttentionComparison((v) => !v)}
            className={`min-h-[36px] cursor-pointer rounded-full border px-3.5 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
              showAttentionComparison
                ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
            }`}
          >
            {state.mode === 'inference'
              ? showAttentionComparison
                ? 'Comparing MHA vs GQA vs MLA'
                : 'Compare MHA vs GQA vs MLA'
              : showAttentionComparison
                ? 'Showing Checkpointing Comparison'
                : 'Compare Grad Checkpointing'}
          </button>
        </div>

        {/* Declarative React SVG Plot */}
        <div className="mt-4 overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="h-auto w-full"
            role="img"
            aria-label={`Context Cliff chart plotting VRAM in GB across 2K to 128K tokens against your ${cliffSeries.gpuLimitGB} GB GPU limit.`}
          >
            <defs>
              <clipPath id={clipPathId}>
                <rect x={padL} y={padT} width={plotW} height={plotH} />
              </clipPath>
            </defs>

            {/* Horizontal grid lines + Y axis labels */}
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
                  fill="var(--color-text-subtle)"
                  fontSize="11"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {t.gb}G
                </text>
              </g>
            ))}

            {/* X axis labels */}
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
                    fill="var(--color-text-subtle)"
                    fontSize="11"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {formatContextLabel(ctx)}
                  </text>
                </g>
              );
            })}

            {/* Axis Titles */}
            <text
              x={padL + plotW / 2}
              y={svgH - 6}
              textAnchor="middle"
              fill="var(--color-text-subtle)"
              fontSize="11"
              fontFamily="Inter, sans-serif"
            >
              Context Length (Tokens)
            </text>

            {/* Clipped Data Area */}
            <g clipPath={`url(#${clipPathId})`}>
              {/* Constant Weights Floor band */}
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

              {/* Active KV Cache growing wedge */}
              <path d={activeAreaPath} fill="var(--color-domain-3)" opacity="0.18" />

              {/* Comparison curves: MHA, GQA, MLA */}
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

              {/* Active primary curve */}
              <path
                d={activeLinePath}
                fill="none"
                stroke="var(--color-domain-3)"
                strokeWidth="3"
                strokeLinecap="round"
              />

              {/* Current selected context vertical guide */}
              <line
                x1={currentCtxX}
                y1={padT}
                x2={currentCtxX}
                y2={padT + plotH}
                stroke="var(--color-text-subtle)"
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

            {/* Horizontal GPU Capacity Limit Line */}
            <line
              x1={padL}
              y1={gpuLimitY}
              x2={padL + plotW}
              y2={gpuLimitY}
              stroke="var(--color-domain-6)"
              strokeWidth="1.8"
              strokeDasharray="6 4"
            />

            {/* GPU Limit Pill Label */}
            <g transform={`translate(${padL + plotW - 146}, ${Math.max(padT + 2, gpuLimitY - 22)})`}>
              <rect
                width="142"
                height="18"
                rx="9"
                fill="var(--color-bg-elevated)"
                stroke="var(--color-domain-6)"
                strokeWidth="1"
              />
              <text
                x="71"
                y="12.5"
                textAnchor="middle"
                fill="var(--color-domain-6)"
                fontSize="10"
                fontWeight="700"
                fontFamily="JetBrains Mono, monospace"
              >
                GPU LIMIT: {cliffSeries.gpuLimitGB} GB
              </text>
            </g>

            {/* Glowing Intersection Marker at Exact OOM Context Cliff */}
            {activeCliffX !== null && (
              <g>
                <circle cx={activeCliffX} cy={gpuLimitY} r="11" fill="var(--color-domain-6)" opacity="0.24" />
                <circle
                  cx={activeCliffX}
                  cy={gpuLimitY}
                  r="5.5"
                  fill="var(--color-domain-6)"
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
                <g
                  transform={`translate(${Math.min(
                    padL + plotW - 134,
                    Math.max(padL + 6, activeCliffX - 58),
                  )}, ${Math.min(padT + plotH - 24, gpuLimitY + 10)})`}
                >
                  <rect
                    width="116"
                    height="20"
                    rx="6"
                    fill="var(--color-domain-6)"
                  />
                  <text
                    x="58"
                    y="13.5"
                    textAnchor="middle"
                    fill="#ffffff"
                    fontSize="10.5"
                    fontWeight="700"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    OOM @ {formatContextLabel(cliffSeries.activeCliffTokens)}
                  </text>
                </g>
              </g>
            )}
          </svg>
        </div>

        {/* Comparison Legend & Plain-English Takeaway */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
              <span className="h-2.5 w-4 rounded-sm bg-[var(--color-accent)] opacity-60" aria-hidden="true" />
              <span>Weights Floor ({round1(cliffSeries.points[0]?.weightsFloorGB ?? 0)} GB)</span>
            </span>
            <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
              <span className="h-0.5 w-4 bg-[var(--color-domain-3)]" aria-hidden="true" />
              <span>
                Active ({state.mode === 'inference' ? breakdown.resolvedModel.attentionType.toUpperCase() : state.mode.toUpperCase()})
              </span>
            </span>
            {showAttentionComparison && state.mode === 'inference' && (
              <>
                <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                  <span className="h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-5)]" aria-hidden="true" />
                  <span>
                    MHA Cliff:{' '}
                    <strong className="font-mono text-[var(--color-text)]">
                      {cliffSeries.mhaCliffTokens > 0
                        ? cliffSeries.mhaCliffTokens >= 131072
                          ? '128K+'
                          : formatContextLabel(cliffSeries.mhaCliffTokens)
                        : 'OOM'}
                    </strong>
                  </span>
                </span>
                <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                  <span className="h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-3)]" aria-hidden="true" />
                  <span>
                    GQA Cliff:{' '}
                    <strong className="font-mono text-[var(--color-text)]">
                      {cliffSeries.gqaCliffTokens > 0
                        ? cliffSeries.gqaCliffTokens >= 131072
                          ? '128K+'
                          : formatContextLabel(cliffSeries.gqaCliffTokens)
                        : 'OOM'}
                    </strong>
                  </span>
                </span>
                <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                  <span className="h-0.5 w-4 border-t-2 border-dotted border-[var(--color-domain-4)]" aria-hidden="true" />
                  <span>
                    MLA Cliff:{' '}
                    <strong className="font-mono text-[var(--color-text)]">
                      {cliffSeries.mlaCliffTokens > 0
                        ? cliffSeries.mlaCliffTokens >= 131072
                          ? '128K+'
                          : formatContextLabel(cliffSeries.mlaCliffTokens)
                        : 'OOM'}
                    </strong>
                  </span>
                </span>
              </>
            )}
            {showAttentionComparison && state.mode !== 'inference' && (
              <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                <span className="h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-5)]" aria-hidden="true" />
                <span>No Grad Checkpointing (amber dashed)</span>
              </span>
            )}
          </div>
        </div>
      </section>

      {/* =================================================================== */}
      {/* VISUAL 3: "CAN MY HARDWARE RUN IT?" LIVE HARDWARE MATRIX            */}
      {/* =================================================================== */}
      {!embedMode && (
        <section
          aria-labelledby={matrixHeadingId}
          className="rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-6"
        >
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <span className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--color-domain-4)]">
                Visual 3 · Live Compatibility Grid
              </span>
              <h2 id={matrixHeadingId} className="mt-0.5 text-base font-bold text-[var(--color-text)] sm:text-lg">
                Can My Hardware Run {breakdown.resolvedModel.shortName} ({breakdown.effectiveQuantLabel})?
              </h2>
              <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                Click any GPU or Mac below to switch your target hardware immediately.
              </p>
            </div>

            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter hardware category">
              {(['All', ...GPU_GROUPS] as const).map((cat) => {
                const active = matrixFilter === cat;
                return (
                  <button
                    key={cat}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setMatrixFilter(cat)}
                    className={`min-h-[34px] cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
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
              const statusLabel =
                row.status === 'fit'
                  ? 'Fits'
                  : row.status === 'tight'
                    ? 'Tight'
                    : `OOM · ${row.minGpusNeeded}x`;

              return (
                <button
                  key={row.gpu.id}
                  type="button"
                  onClick={() => {
                    updateState({
                      gpuId: row.gpu.id,
                      gpuCount: 1,
                      offloadLayers: 0,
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
                      <span className="block font-mono text-[11px] text-[var(--color-text-subtle)]">
                        {row.gpu.vramGB} GB · {row.gpu.bandwidthGBs} GB/s
                      </span>
                    </div>
                    <span
                      className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${pillClass}`}
                    >
                      {statusLabel}
                    </span>
                  </div>

                  {/* Mini utilization bar */}
                  <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                    <div
                      className={`h-full rounded-full ${transitionClass}`}
                      style={{
                        width: `${Math.min(100, row.utilizationPct)}%`,
                        backgroundColor: barColor,
                      }}
                    />
                  </div>

                  <div className="flex items-center justify-between font-mono text-[11px] text-[var(--color-text-muted)]">
                    <span>{row.utilizationPct}% VRAM</span>
                    <span>
                      {row.estimatedTokPerSec !== null
                        ? `~${row.estimatedTokPerSec} tok/s${row.status === 'oom' ? ` (${row.minGpusNeeded}x)` : ''}`
                        : row.maxSafeContextTokens > 0
                          ? `Max ${formatContextLabel(row.maxSafeContextTokens)}`
                          : 'Exceeds 1x'}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
