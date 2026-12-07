// Pure deterministic LLM VRAM, KV Cache, Bandwidth Speed & Context Cliff Engine.
// Zero React or DOM imports so Node SSR and browser hydration stay identical.

export type AttentionType = 'mha' | 'gqa' | 'mqa' | 'mla';
export type CalculatorMode = 'inference' | 'lora' | 'qlora';
export type QuantId =
  | 'fp32'
  | 'fp16'
  | 'fp8'
  | 'q8_0'
  | 'q6_k'
  | 'q5_k_m'
  | 'q4_k_m'
  | 'q3_k_m'
  | 'q2_k';
export type KvPrecisionId = 'fp16' | 'fp8' | 'q8' | 'q4';
export type GpuCategory = 'Consumer GPU' | 'Apple Silicon' | 'Data Center';
export type FitStatus = 'fit' | 'tight' | 'oom';

export interface ModelPreset {
  readonly id: string;
  readonly name: string;
  readonly shortName: string;
  readonly family: string;
  readonly totalParamsB: number;
  readonly activeParamsB: number;
  readonly isMoE: boolean;
  readonly layers: number;
  readonly hiddenDim: number;
  readonly numHeads: number;
  readonly numKvHeads: number;
  readonly headDim: number;
  readonly attentionType: AttentionType;
  readonly mlaLatentDim?: number;
  readonly defaultContext: number;
  readonly maxContext: number;
  readonly architectureNote: string;
}

export interface CustomModelSpec {
  readonly totalParamsB: number;
  readonly activeParamsB: number;
  readonly layers: number;
  readonly hiddenDim: number;
  readonly attentionType: AttentionType;
}

export interface QuantFormat {
  readonly id: QuantId;
  readonly label: string;
  readonly shortLabel: string;
  readonly bpw: number;
  readonly qualityNote: string;
  readonly runtimeTag: string;
}

export interface KvPrecisionFormat {
  readonly id: KvPrecisionId;
  readonly label: string;
  readonly shortLabel: string;
  readonly bytesPerElement: number;
}

export interface GpuPreset {
  readonly id: string;
  readonly name: string;
  readonly shortName: string;
  readonly vramGB: number;
  readonly bandwidthGBs: number;
  readonly category: GpuCategory;
  readonly isUnified?: boolean;
}

export interface CalculatorState {
  readonly modelId: string; // preset id or 'custom'
  readonly customModel: CustomModelSpec;
  readonly quantId: QuantId;
  readonly kvPrecisionId: KvPrecisionId;
  readonly contextLength: number;
  readonly batchSize: number;
  readonly mode: CalculatorMode;
  readonly loraRank: 8 | 16 | 32 | 64;
  readonly gradCheckpointing: boolean;
  readonly gpuId: string;
  readonly gpuCount: 1 | 2 | 4 | 8;
  readonly offloadLayers: number;
}

export interface SmartFixAction {
  readonly id: string;
  readonly label: string;
  readonly savingsGB: number;
  readonly detail: string;
  readonly patch: Partial<CalculatorState>;
}

export interface VramBreakdown {
  readonly resolvedModel: ModelPreset;
  readonly effectiveQuantLabel: string;
  readonly effectiveBpw: number;
  readonly totalWeightsGB: number;
  readonly gpuWeightsGB: number;
  readonly ramOffloadGB: number;
  readonly kvCacheGB: number;
  readonly activationsAndRuntimeGB: number;
  readonly optimizerAndGradsGB: number;
  readonly trainableParamsM: number;
  readonly totalVramGB: number;
  readonly gpuCapacityGB: number;
  readonly utilizationPct: number;
  readonly overflowGB: number;
  readonly headroomGB: number;
  readonly status: FitStatus;
  readonly unifiedMemoryWarning: boolean;
  readonly estimatedTokPerSec: number | null;
  readonly denseComparisonTokPerSec: number | null;
  readonly maxSafeContextTokens: number;
  readonly kvPer1kTokensGB: number;
  readonly weightPerLayerGB: number;
  readonly smartFixes: readonly SmartFixAction[];
  readonly verdict: string;
}

export interface ContextCliffPoint {
  readonly contextTokens: number;
  readonly label: string;
  readonly weightsFloorGB: number;
  readonly activeTotalGB: number;
  readonly mhaTotalGB: number;
  readonly gqaTotalGB: number;
  readonly mlaTotalGB: number;
}

export interface ContextCliffSeries {
  readonly points: readonly ContextCliffPoint[];
  readonly gpuLimitGB: number;
  readonly maxYGB: number;
  readonly activeCliffTokens: number;
  readonly mhaCliffTokens: number;
  readonly gqaCliffTokens: number;
  readonly mlaCliffTokens: number;
}

export interface HardwareMatrixRow {
  readonly gpu: GpuPreset;
  readonly status: FitStatus;
  readonly utilizationPct: number;
  readonly estimatedTokPerSec: number | null;
  readonly maxSafeContextTokens: number;
  readonly minGpusNeeded: number;
}

const GIB = 1024 ** 3;
const CPU_DDR_BANDWIDTH_GBS = 55;

export function round1(v: number): number {
  return Number(v.toFixed(1));
}

export function round2(v: number): number {
  return Number(v.toFixed(2));
}

export function round3(v: number): number {
  return Number(v.toFixed(3));
}

export const MODEL_PRESETS: readonly ModelPreset[] = [
  {
    id: 'llama-3.1-8b',
    name: 'Llama 3.1 8B',
    shortName: 'Llama 3.1 8B',
    family: 'Meta Llama',
    totalParamsB: 8.03,
    activeParamsB: 8.03,
    isMoE: false,
    layers: 32,
    hiddenDim: 4096,
    numHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 8B · 4x GQA compression (32 Q / 8 KV heads)',
  },
  {
    id: 'llama-3.1-70b',
    name: 'Llama 3.1 70B',
    shortName: 'Llama 3.1 70B',
    family: 'Meta Llama',
    totalParamsB: 70.55,
    activeParamsB: 70.55,
    isMoE: false,
    layers: 80,
    hiddenDim: 8192,
    numHeads: 64,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 8192,
    maxContext: 131072,
    architectureNote: 'Dense 70B · 8x GQA compression (64 Q / 8 KV heads)',
  },
  {
    id: 'llama-3.3-70b',
    name: 'Llama 3.3 70B',
    shortName: 'Llama 3.3 70B',
    family: 'Meta Llama',
    totalParamsB: 70.55,
    activeParamsB: 70.55,
    isMoE: false,
    layers: 80,
    hiddenDim: 8192,
    numHeads: 64,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 70B · 8x GQA (64 Q / 8 KV heads) · Instruct tuned',
  },
  {
    id: 'qwen-2.5-7b',
    name: 'Qwen 2.5 7B',
    shortName: 'Qwen 2.5 7B',
    family: 'Alibaba Qwen',
    totalParamsB: 7.62,
    activeParamsB: 7.62,
    isMoE: false,
    layers: 28,
    hiddenDim: 3584,
    numHeads: 28,
    numKvHeads: 4,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 8192,
    maxContext: 131072,
    architectureNote: 'Dense 7.6B · 7x GQA compression (28 Q / 4 KV heads)',
  },
  {
    id: 'qwen-2.5-32b',
    name: 'Qwen 2.5 32B',
    shortName: 'Qwen 2.5 32B',
    family: 'Alibaba Qwen',
    totalParamsB: 32.76,
    activeParamsB: 32.76,
    isMoE: false,
    layers: 64,
    hiddenDim: 5120,
    numHeads: 40,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 8192,
    maxContext: 131072,
    architectureNote: 'Dense 32.8B · 5x GQA compression (40 Q / 8 KV heads)',
  },
  {
    id: 'qwen-3-30b-a3b',
    name: 'Qwen 3 30B-A3B (MoE)',
    shortName: 'Qwen 3 30B-A3B',
    family: 'Alibaba Qwen',
    totalParamsB: 30.5,
    activeParamsB: 3.3,
    isMoE: true,
    layers: 48,
    hiddenDim: 2048,
    numHeads: 32,
    numKvHeads: 4,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'MoE 30.5B total / 3.3B active per token · 8x GQA',
  },
  {
    id: 'deepseek-r1-671b',
    name: 'DeepSeek R1 / V3 671B (MoE + MLA)',
    shortName: 'DeepSeek R1 671B',
    family: 'DeepSeek',
    totalParamsB: 671,
    activeParamsB: 37,
    isMoE: true,
    layers: 61,
    hiddenDim: 7168,
    numHeads: 128,
    numKvHeads: 128,
    headDim: 128,
    attentionType: 'mla',
    mlaLatentDim: 576,
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'MoE 671B total / 37B active · MLA 576-dim latent KV cache',
  },
  {
    id: 'gemma-3-12b',
    name: 'Gemma 3 12B',
    shortName: 'Gemma 3 12B',
    family: 'Google Gemma',
    totalParamsB: 12.2,
    activeParamsB: 12.2,
    isMoE: false,
    layers: 48,
    hiddenDim: 3840,
    numHeads: 16,
    numKvHeads: 8,
    headDim: 256,
    attentionType: 'gqa',
    defaultContext: 8192,
    maxContext: 131072,
    architectureNote: 'Dense 12.2B · GQA (16 Q / 8 KV heads, head dim 256)',
  },
  {
    id: 'gemma-3-27b',
    name: 'Gemma 3 27B',
    shortName: 'Gemma 3 27B',
    family: 'Google Gemma',
    totalParamsB: 27.4,
    activeParamsB: 27.4,
    isMoE: false,
    layers: 62,
    hiddenDim: 5376,
    numHeads: 32,
    numKvHeads: 16,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 8192,
    maxContext: 131072,
    architectureNote: 'Dense 27.4B · GQA (32 Q / 16 KV heads)',
  },
  {
    id: 'mistral-small-24b',
    name: 'Mistral Small 24B',
    shortName: 'Mistral Small 24B',
    family: 'Mistral',
    totalParamsB: 23.6,
    activeParamsB: 23.6,
    isMoE: false,
    layers: 40,
    hiddenDim: 5120,
    numHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 8192,
    maxContext: 32768,
    architectureNote: 'Dense 23.6B · 4x GQA compression (32 Q / 8 KV heads)',
  },
] as const;

export const QUANT_FORMATS: readonly QuantFormat[] = [
  {
    id: 'fp32',
    label: 'FP32 (32-bit)',
    shortLabel: 'FP32',
    bpw: 32.0,
    qualityNote: 'Reference full float32',
    runtimeTag: 'Research',
  },
  {
    id: 'fp16',
    label: 'FP16 / BF16 (16-bit)',
    shortLabel: 'FP16',
    bpw: 16.0,
    qualityNote: 'Lossless standard inference',
    runtimeTag: 'vLLM / PyTorch',
  },
  {
    id: 'fp8',
    label: 'FP8 (8-bit)',
    shortLabel: 'FP8',
    bpw: 8.0,
    qualityNote: 'Near-lossless Hopper/Ada',
    runtimeTag: 'vLLM / TensorRT',
  },
  {
    id: 'q8_0',
    label: 'GGUF Q8_0 (~8.5 bpw)',
    shortLabel: 'Q8_0',
    bpw: 8.5,
    qualityNote: 'Virtually identical to FP16',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q6_k',
    label: 'GGUF Q6_K (~6.6 bpw)',
    shortLabel: 'Q6_K',
    bpw: 6.6,
    qualityNote: 'Very low perplexity loss',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q5_k_m',
    label: 'GGUF Q5_K_M (~5.7 bpw)',
    shortLabel: 'Q5_K_M',
    bpw: 5.7,
    qualityNote: 'High quality balanced quant',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q4_k_m',
    label: 'GGUF Q4_K_M (~4.85 bpw)',
    shortLabel: 'Q4_K_M',
    bpw: 4.85,
    qualityNote: 'Recommended local sweet spot',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q3_k_m',
    label: 'GGUF Q3_K_M (~3.9 bpw)',
    shortLabel: 'Q3_K_M',
    bpw: 3.9,
    qualityNote: 'Compact with slight quality dip',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q2_k',
    label: 'GGUF Q2_K (~3.1 bpw)',
    shortLabel: 'Q2_K',
    bpw: 3.1,
    qualityNote: 'Extreme compression',
    runtimeTag: 'llama.cpp',
  },
] as const;

export const KV_PRECISIONS: readonly KvPrecisionFormat[] = [
  { id: 'fp16', label: 'FP16 (Default)', shortLabel: 'FP16', bytesPerElement: 2.0 },
  { id: 'fp8', label: 'FP8 (2x smaller)', shortLabel: 'FP8', bytesPerElement: 1.0 },
  { id: 'q8', label: 'Q8_0 (~1.9x smaller)', shortLabel: 'Q8', bytesPerElement: 1.06 },
  { id: 'q4', label: 'Q4_0 (~3.6x smaller)', shortLabel: 'Q4', bytesPerElement: 0.56 },
] as const;

export const GPU_PRESETS: readonly GpuPreset[] = [
  {
    id: 'rtx-4060-8',
    name: 'RTX 4060 (8 GB)',
    shortName: 'RTX 4060',
    vramGB: 8,
    bandwidthGBs: 272,
    category: 'Consumer GPU',
  },
  {
    id: 'rtx-3060-12',
    name: 'RTX 3060 (12 GB)',
    shortName: 'RTX 3060',
    vramGB: 12,
    bandwidthGBs: 360,
    category: 'Consumer GPU',
  },
  {
    id: 'rtx-4060-ti-16',
    name: 'RTX 4060 Ti (16 GB)',
    shortName: 'RTX 4060 Ti',
    vramGB: 16,
    bandwidthGBs: 288,
    category: 'Consumer GPU',
  },
  {
    id: 'rtx-4090-24',
    name: 'RTX 4090 (24 GB)',
    shortName: 'RTX 4090',
    vramGB: 24,
    bandwidthGBs: 1008,
    category: 'Consumer GPU',
  },
  {
    id: 'rtx-5090-32',
    name: 'RTX 5090 (32 GB)',
    shortName: 'RTX 5090',
    vramGB: 32,
    bandwidthGBs: 1792,
    category: 'Consumer GPU',
  },
  {
    id: 'm4-pro-48',
    name: 'Apple M4 Pro (48 GB)',
    shortName: 'M4 Pro 48GB',
    vramGB: 48,
    bandwidthGBs: 273,
    category: 'Apple Silicon',
    isUnified: true,
  },
  {
    id: 'm4-max-64',
    name: 'Apple M4 Max (64 GB)',
    shortName: 'M4 Max 64GB',
    vramGB: 64,
    bandwidthGBs: 546,
    category: 'Apple Silicon',
    isUnified: true,
  },
  {
    id: 'm4-max-128',
    name: 'Apple M4 Max (128 GB)',
    shortName: 'M4 Max 128GB',
    vramGB: 128,
    bandwidthGBs: 546,
    category: 'Apple Silicon',
    isUnified: true,
  },
  {
    id: 'l40s-48',
    name: 'NVIDIA L40S (48 GB)',
    shortName: 'L40S 48GB',
    vramGB: 48,
    bandwidthGBs: 864,
    category: 'Data Center',
  },
  {
    id: 'a100-80',
    name: 'NVIDIA A100 (80 GB)',
    shortName: 'A100 80GB',
    vramGB: 80,
    bandwidthGBs: 2039,
    category: 'Data Center',
  },
  {
    id: 'h100-80',
    name: 'NVIDIA H100 (80 GB)',
    shortName: 'H100 80GB',
    vramGB: 80,
    bandwidthGBs: 3350,
    category: 'Data Center',
  },
] as const;

export const CONTEXT_STEPS: readonly number[] = [
  2048, 4096, 8192, 16384, 32768, 65536, 98304, 131072,
];

export const DEFAULT_CUSTOM_MODEL: CustomModelSpec = {
  totalParamsB: 14,
  activeParamsB: 14,
  layers: 40,
  hiddenDim: 5120,
  attentionType: 'gqa',
};

export const DEFAULT_CALCULATOR_STATE: CalculatorState = {
  modelId: 'llama-3.1-8b',
  customModel: DEFAULT_CUSTOM_MODEL,
  quantId: 'fp16',
  kvPrecisionId: 'fp16',
  contextLength: 16384,
  batchSize: 1,
  mode: 'inference',
  loraRank: 16,
  gradCheckpointing: true,
  gpuId: 'rtx-4090-24',
  gpuCount: 1,
  offloadLayers: 0,
};

export interface QuickScenario {
  readonly id: string;
  readonly label: string;
  readonly caption: string;
  readonly state: Partial<CalculatorState>;
}

export const QUICK_SCENARIOS: readonly QuickScenario[] = [
  {
    id: 'rtx-4090-llama8b',
    label: 'RTX 4090 · Llama 8B FP16',
    caption: 'Fits comfortably with visible MHA vs GQA cliff',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'fp16',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      mode: 'inference',
      gpuId: 'rtx-4090-24',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: '8gb-local',
    label: '8 GB GPU · Local Q4_K_M',
    caption: 'Llama 3.1 8B tuned for an 8 GB RTX 4060',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp8',
      contextLength: 8192,
      batchSize: 1,
      mode: 'inference',
      gpuId: 'rtx-4060-8',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'oom-70b-demo',
    label: '70B OOM -> Make It Fit',
    caption: 'Trigger overflow on 24 GB and test 1-click fixes',
    state: {
      modelId: 'llama-3.3-70b',
      quantId: 'q6_k',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      mode: 'inference',
      gpuId: 'rtx-4090-24',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'moe-qwen3-speed',
    label: 'Qwen 3 MoE Speed Boost',
    caption: '30.5B total / 3.3B active rockets past dense 32B',
    state: {
      modelId: 'qwen-3-30b-a3b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      mode: 'inference',
      gpuId: 'rtx-4090-24',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'deepseek-mla',
    label: 'DeepSeek R1 671B · MLA',
    caption: 'See 50x MLA KV savings on 8x H100',
    state: {
      modelId: 'deepseek-r1-671b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp16',
      contextLength: 32768,
      batchSize: 1,
      mode: 'inference',
      gpuId: 'h100-80',
      gpuCount: 8,
      offloadLayers: 0,
    },
  },
  {
    id: 'qlora-12gb',
    label: 'QLoRA Fine-Tune · 12 GB',
    caption: 'Fine-tune Llama 8B on an RTX 3060 with QLoRA',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp16',
      contextLength: 4096,
      batchSize: 1,
      mode: 'qlora',
      loraRank: 16,
      gradCheckpointing: true,
      gpuId: 'rtx-3060-12',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
];

export function formatContextLabel(tokens: number): string {
  if (tokens >= 1024) {
    const k = tokens / 1024;
    return Number.isInteger(k) ? `${k}K` : `${k.toFixed(1)}K`;
  }
  return String(tokens);
}

export function getQuantFormat(id: QuantId): QuantFormat {
  return QUANT_FORMATS.find((q) => q.id === id) ?? QUANT_FORMATS[6];
}

export function getKvPrecision(id: KvPrecisionId): KvPrecisionFormat {
  return KV_PRECISIONS.find((k) => k.id === id) ?? KV_PRECISIONS[0];
}

export function getGpuPreset(id: string): GpuPreset {
  return GPU_PRESETS.find((g) => g.id === id) ?? GPU_PRESETS[3];
}

export function resolveModel(modelId: string, custom: CustomModelSpec): ModelPreset {
  if (modelId !== 'custom') {
    const found = MODEL_PRESETS.find((m) => m.id === modelId);
    if (found) return found;
  }

  const totalParamsB = Math.max(0.5, Math.min(1000, custom.totalParamsB));
  const activeParamsB = Math.max(0.5, Math.min(totalParamsB, custom.activeParamsB));
  const layers = Math.max(8, Math.min(160, Math.round(custom.layers)));
  const hiddenDim = Math.max(1024, Math.min(16384, Math.round(custom.hiddenDim / 256) * 256));
  const numHeads = Math.max(8, Math.round(hiddenDim / 128));
  const headDim = Math.round(hiddenDim / numHeads);

  let numKvHeads = numHeads;
  if (custom.attentionType === 'gqa') {
    numKvHeads = numHeads >= 32 ? 8 : numHeads >= 16 ? 4 : 2;
  } else if (custom.attentionType === 'mqa') {
    numKvHeads = 1;
  }

  const mlaLatentDim =
    custom.attentionType === 'mla'
      ? Math.max(256, Math.min(768, Math.round((hiddenDim * 0.08) / 64) * 64 + 64))
      : undefined;

  return {
    id: 'custom',
    name: `Custom ${round1(totalParamsB)}B`,
    shortName: `Custom ${round1(totalParamsB)}B`,
    family: 'Custom Architecture',
    totalParamsB,
    activeParamsB,
    isMoE: activeParamsB < totalParamsB * 0.95,
    layers,
    hiddenDim,
    numHeads,
    numKvHeads,
    headDim,
    attentionType: custom.attentionType,
    mlaLatentDim,
    defaultContext: 8192,
    maxContext: 131072,
    architectureNote: `${activeParamsB < totalParamsB * 0.95 ? `MoE ${round1(activeParamsB)}B active` : 'Dense'} · ${layers}L · d=${hiddenDim} · ${custom.attentionType.toUpperCase()}`,
  };
}

/**
 * Number of scalar elements stored in the KV cache per token per layer.
 * - MHA / GQA / MQA: 2 (K and V) * numKvHeads * headDim
 * - MLA (DeepSeek-V2/V3/R1): compressed latent c_KV + RoPE key (default 576, no 2x factor)
 */
export function kvElementsPerTokenPerLayer(
  model: ModelPreset,
  overrideAttention?: AttentionType,
): number {
  const attn = overrideAttention ?? model.attentionType;
  if (attn === 'mla') {
    return model.mlaLatentDim ?? 576;
  }
  if (attn === 'mha') {
    return 2 * model.numHeads * model.headDim;
  }
  if (attn === 'mqa') {
    return 2 * 1 * model.headDim;
  }
  // GQA: if model is natively GQA, use its exact kv heads; otherwise simulate 8x GQA compression
  const gqaKvHeads =
    model.attentionType === 'gqa'
      ? model.numKvHeads
      : Math.max(2, Math.min(8, Math.round(model.numHeads / 8)));
  return 2 * gqaKvHeads * model.headDim;
}

export function computeKvCacheGB(
  model: ModelPreset,
  contextLength: number,
  batchSize: number,
  kvPrecisionId: KvPrecisionId,
  overrideAttention?: AttentionType,
): number {
  const kvFormat = getKvPrecision(kvPrecisionId);
  const elemsPerTokLayer = kvElementsPerTokenPerLayer(model, overrideAttention);
  const bytes = model.layers * elemsPerTokLayer * kvFormat.bytesPerElement * contextLength * batchSize;
  return bytes / GIB;
}

function estimateInferenceRuntimeGB(
  model: ModelPreset,
  contextLength: number,
  batchSize: number,
  gpuCount: number,
  isUnified: boolean,
): number {
  const baseContextGB = (isUnified ? 0.32 : 0.48) * Math.min(gpuCount, 2);
  // FlashAttention keeps scratch activations linear in sequence chunk rather than quadratic
  const effectiveChunk = Math.min(contextLength, 8192);
  const computeScratchGB =
    (batchSize * effectiveChunk * model.hiddenDim * 4 * 2) / GIB * 0.35 +
    model.layers * 0.008;
  return baseContextGB + computeScratchGB;
}

function estimateTrainingMemory(
  model: ModelPreset,
  mode: 'lora' | 'qlora',
  loraRank: 8 | 16 | 32 | 64,
  contextLength: number,
  batchSize: number,
  gradCheckpointing: boolean,
  isUnified: boolean,
): {
  baseWeightsGB: number;
  effectiveBpw: number;
  effectiveLabel: string;
  optimizerAndGradsGB: number;
  activationsAndRuntimeGB: number;
  trainableParamsM: number;
} {
  const effectiveBpw = mode === 'qlora' ? 4.5 : 16.0;
  const effectiveLabel = mode === 'qlora' ? 'NF4 4-bit (~4.5 bpw)' : 'BF16 (16-bit)';
  const baseWeightsGB = (model.totalParamsB * 1e9 * (effectiveBpw / 8)) / GIB;

  // All-linear LoRA adapters (q, k, v, o, gate, up, down) per layer
  const trainableParams = model.layers * 7 * 2 * loraRank * model.hiddenDim * 1.45;
  const trainableParamsM = trainableParams / 1e6;

  // Adapter weights (2B) + Gradients (2B) + AdamW states (12B for FP32 AdamW, 6B for 8-bit paged AdamW in QLoRA)
  const bytesPerTrainable = mode === 'qlora' ? 2 + 2 + 6 : 2 + 2 + 12;
  const optimizerAndGradsGB = (trainableParams * bytesPerTrainable) / GIB;

  // Forward activations saved for backward pass
  const baseCudaGB = isUnified ? 0.45 : 0.75;
  const layerFactor = gradCheckpointing ? Math.sqrt(model.layers) * 1.15 : model.layers;
  // ~10 hidden-dim activation buffers per Transformer block in BF16 (2 bytes)
  const activationsGB =
    (layerFactor * batchSize * contextLength * model.hiddenDim * 10 * 2) / GIB;

  return {
    baseWeightsGB,
    effectiveBpw,
    effectiveLabel,
    optimizerAndGradsGB,
    activationsAndRuntimeGB: baseCudaGB + activationsGB,
    trainableParamsM,
  };
}

export function estimateDecodeTokPerSec(
  model: ModelPreset,
  bpw: number,
  kvCacheGB: number,
  gpu: GpuPreset,
  gpuCount: number,
  offloadLayers: number,
  useDenseActive = false,
): number {
  const activeParamsB = useDenseActive ? model.totalParamsB : model.activeParamsB;
  const activeWeightsGB = (activeParamsB * 1e9 * (bpw / 8)) / GIB;
  const clampedOffload = Math.max(0, Math.min(model.layers, offloadLayers));
  const offloadRatio = clampedOffload / model.layers;

  const gpuActiveGB = activeWeightsGB * (1 - offloadRatio);
  const cpuActiveGB = activeWeightsGB * offloadRatio;

  // Real-world achievable HBM/GDDR bandwidth utilization (~78%) + multi-GPU AllReduce scaling
  const multiGpuFactor = gpuCount === 1 ? 1 : 1 + (gpuCount - 1) * 0.72;
  const effectiveGpuBW = gpu.bandwidthGBs * 0.78 * multiGpuFactor;

  const gpuReadSeconds = (gpuActiveGB + kvCacheGB) / effectiveGpuBW;
  const cpuReadSeconds = cpuActiveGB > 0 ? cpuActiveGB / CPU_DDR_BANDWIDTH_GBS : 0;
  const totalSecondsPerTok = Math.max(0.0005, gpuReadSeconds + cpuReadSeconds);

  return 1 / totalSecondsPerTok;
}

function solveMaxContextForCapacity(
  model: ModelPreset,
  gpuCapacityGB: number,
  fixedMemoryGB: number,
  batchSize: number,
  kvPrecisionId: KvPrecisionId,
  mode: CalculatorMode,
  gradCheckpointing: boolean,
  overrideAttention?: AttentionType,
): number {
  const availableGB = gpuCapacityGB - fixedMemoryGB;
  if (availableGB <= 0.05) return 0;

  if (mode === 'inference') {
    const kvPerTokenGB =
      computeKvCacheGB(model, 1, batchSize, kvPrecisionId, overrideAttention);
    if (kvPerTokenGB <= 0) return model.maxContext;
    const rawMax = Math.floor(availableGB / kvPerTokenGB);
    // Cap neatly at 512K so charts/displays stay realistic
    return Math.min(524288, Math.max(0, rawMax));
  }

  // Training modes: activation memory scales linearly with sequence length
  const layerFactor = gradCheckpointing ? Math.sqrt(model.layers) * 1.15 : model.layers;
  const actPerTokenGB = (layerFactor * batchSize * model.hiddenDim * 10 * 2) / GIB;
  if (actPerTokenGB <= 0) return 0;
  return Math.min(131072, Math.max(0, Math.floor(availableGB / actPerTokenGB)));
}

function buildSmartFixes(
  state: CalculatorState,
  model: ModelPreset,
  gpu: GpuPreset,
  breakdown: {
    totalWeightsGB: number;
    gpuWeightsGB: number;
    kvCacheGB: number;
    activationsAndRuntimeGB: number;
    optimizerAndGradsGB: number;
    totalVramGB: number;
    gpuCapacityGB: number;
    overflowGB: number;
    maxSafeContextTokens: number;
  },
): SmartFixAction[] {
  if (breakdown.overflowGB <= 0) return [];

  const fixes: SmartFixAction[] = [];

  if (state.mode === 'inference') {
    // 1. Try lowering quantization to the best format that fits (or Q4_K_M if significantly smaller)
    const quantOrder: QuantId[] = ['fp8', 'q8_0', 'q6_k', 'q5_k_m', 'q4_k_m', 'q3_k_m', 'q2_k'];
    const currentBpw = getQuantFormat(state.quantId).bpw;
    let bestFittingQuant: { q: QuantFormat; savedGB: number } | null = null;
    let q4Fallback: { q: QuantFormat; savedGB: number } | null = null;

    for (const qId of quantOrder) {
      const q = getQuantFormat(qId);
      if (q.bpw >= currentBpw - 0.1) continue;
      const newWeightsGB =
        ((model.totalParamsB * 1e9 * (q.bpw / 8)) / GIB) *
        (1 - Math.min(model.layers, state.offloadLayers) / model.layers);
      const savedGB = breakdown.gpuWeightsGB - newWeightsGB;
      if (qId === 'q4_k_m' && savedGB > 0.5) {
        q4Fallback = { q, savedGB };
      }
      if (breakdown.totalVramGB - savedGB <= breakdown.gpuCapacityGB && !bestFittingQuant) {
        bestFittingQuant = { q, savedGB };
      }
    }

    const chosenQuant = bestFittingQuant ?? q4Fallback;
    if (chosenQuant) {
      fixes.push({
        id: `quant-${chosenQuant.q.id}`,
        label: `Switch to ${chosenQuant.q.shortLabel} (-${round1(chosenQuant.savedGB)} GB)`,
        savingsGB: round1(chosenQuant.savedGB),
        detail: bestFittingQuant ? 'Fits in VRAM with minimal quality trade-off' : 'Slashes weight footprint significantly',
        patch: { quantId: chosenQuant.q.id },
      });
    }

    // 2. Quantize KV Cache if FP16 and meaningfully sized
    if (state.kvPrecisionId === 'fp16' && breakdown.kvCacheGB >= 0.8) {
      const targetKv: KvPrecisionId =
        breakdown.kvCacheGB * 0.5 >= breakdown.overflowGB ? 'fp8' : 'q4';
      const newKvGB = computeKvCacheGB(model, state.contextLength, state.batchSize, targetKv);
      const savedGB = breakdown.kvCacheGB - newKvGB;
      if (savedGB >= 0.4) {
        fixes.push({
          id: `kv-${targetKv}`,
          label: `Quantize KV Cache to ${targetKv.toUpperCase()} (-${round1(savedGB)} GB)`,
          savingsGB: round1(savedGB),
          detail: 'Compresses cached attention keys & values',
          patch: { kvPrecisionId: targetKv },
        });
      }
    }

    // 3. Trim context if weights fit cleanly on their own
    if (
      breakdown.maxSafeContextTokens >= 2048 &&
      breakdown.maxSafeContextTokens < state.contextLength
    ) {
      // Pick the largest standard context step <= maxSafeContextTokens
      const safeStep =
        [...CONTEXT_STEPS].reverse().find((c) => c <= breakdown.maxSafeContextTokens) ??
        Math.floor(breakdown.maxSafeContextTokens / 1024) * 1024;
      if (safeStep >= 2048 && safeStep < state.contextLength) {
        const newKvGB = computeKvCacheGB(model, safeStep, state.batchSize, state.kvPrecisionId);
        const savedGB = breakdown.kvCacheGB - newKvGB;
        fixes.push({
          id: `ctx-${safeStep}`,
          label: `Trim context to ${formatContextLabel(safeStep)} (-${round1(savedGB)} GB)`,
          savingsGB: round1(savedGB),
          detail: 'Stays right below the OOM context cliff',
          patch: { contextLength: safeStep },
        });
      }
    }

    // 4. Scale GPU count if <= 8x makes it fit
    const counts: (1 | 2 | 4 | 8)[] = [2, 4, 8];
    const nextCount = counts.find(
      (n) => n > state.gpuCount && n * gpu.vramGB >= breakdown.totalVramGB + 0.5,
    );
    if (nextCount) {
      fixes.push({
        id: `gpus-${nextCount}`,
        label: `Use ${nextCount}x ${gpu.shortName} (${nextCount * gpu.vramGB} GB)`,
        savingsGB: round1(nextCount * gpu.vramGB - breakdown.gpuCapacityGB),
        detail: 'Tensor-parallel split across multiple GPUs',
        patch: { gpuCount: nextCount, offloadLayers: 0 },
      });
    }

    // 5. Offload exact minimum layers to CPU/System RAM
    const weightPerLayerGB = breakdown.totalWeightsGB / model.layers;
    if (weightPerLayerGB > 0.01) {
      const extraLayersNeeded = Math.ceil((breakdown.overflowGB + 0.25) / weightPerLayerGB);
      const targetOffload = state.offloadLayers + extraLayersNeeded;
      if (targetOffload > state.offloadLayers && targetOffload < model.layers) {
        const savedGB = extraLayersNeeded * weightPerLayerGB;
        fixes.push({
          id: `offload-${targetOffload}`,
          label: `Offload ${targetOffload} layers to RAM (-${round1(savedGB)} GB)`,
          savingsGB: round1(savedGB),
          detail: `Keep ${model.layers - targetOffload}/${model.layers} layers on GPU (-ngl ${model.layers - targetOffload})`,
          patch: { offloadLayers: targetOffload },
        });
      }
    }
  } else {
    // Training modes (LoRA / QLoRA)
    if (state.mode === 'lora') {
      const nf4WeightsGB = (model.totalParamsB * 1e9 * (4.5 / 8)) / GIB;
      const savedGB = breakdown.totalWeightsGB - nf4WeightsGB;
      fixes.push({
        id: 'switch-qlora',
        label: `Switch to QLoRA 4-bit (-${round1(savedGB)} GB)`,
        savingsGB: round1(savedGB),
        detail: 'Quantizes frozen base weights to NF4 + 8-bit paged AdamW',
        patch: { mode: 'qlora' },
      });
    }

    if (!state.gradCheckpointing) {
      const withCkpt = estimateTrainingMemory(
        model,
        state.mode,
        state.loraRank,
        state.contextLength,
        state.batchSize,
        true,
        Boolean(gpu.isUnified),
      );
      const savedGB = breakdown.activationsAndRuntimeGB - withCkpt.activationsAndRuntimeGB;
      if (savedGB > 0.5) {
        fixes.push({
          id: 'enable-ckpt',
          label: `Enable Grad Checkpointing (-${round1(savedGB)} GB)`,
          savingsGB: round1(savedGB),
          detail: 'Recomputes forward activations on backward pass',
          patch: { gradCheckpointing: true },
        });
      }
    }

    if (state.contextLength > 2048) {
      const shorterCtx = state.contextLength >= 8192 ? 4096 : 2048;
      const withShorter = estimateTrainingMemory(
        model,
        state.mode,
        state.loraRank,
        shorterCtx,
        state.batchSize,
        state.gradCheckpointing,
        Boolean(gpu.isUnified),
      );
      const savedGB = breakdown.activationsAndRuntimeGB - withShorter.activationsAndRuntimeGB;
      if (savedGB > 0.5) {
        fixes.push({
          id: `train-ctx-${shorterCtx}`,
          label: `Use ${formatContextLabel(shorterCtx)} seq length (-${round1(savedGB)} GB)`,
          savingsGB: round1(savedGB),
          detail: 'Trims activation buffer size per micro-batch',
          patch: { contextLength: shorterCtx },
        });
      }
    }

    const counts: (1 | 2 | 4 | 8)[] = [2, 4, 8];
    const nextCount = counts.find(
      (n) => n > state.gpuCount && n * gpu.vramGB >= breakdown.totalVramGB + 0.5,
    );
    if (nextCount) {
      fixes.push({
        id: `gpus-${nextCount}`,
        label: `Scale to ${nextCount}x ${gpu.shortName} (${nextCount * gpu.vramGB} GB)`,
        savingsGB: round1(nextCount * gpu.vramGB - breakdown.gpuCapacityGB),
        detail: 'Distribute training across multiple GPUs',
        patch: { gpuCount: nextCount },
      });
    }
  }

  return fixes.slice(0, 4);
}

export function calculateVramBreakdown(state: CalculatorState): VramBreakdown {
  const model = resolveModel(state.modelId, state.customModel);
  const gpu = getGpuPreset(state.gpuId);
  const gpuCapacityGB = gpu.vramGB * state.gpuCount;
  const clampedOffload =
    state.mode === 'inference'
      ? Math.max(0, Math.min(model.layers, state.offloadLayers))
      : 0;

  let effectiveQuantLabel = '';
  let effectiveBpw = 16;
  let totalWeightsGB = 0;
  let gpuWeightsGB = 0;
  let ramOffloadGB = 0;
  let kvCacheGB = 0;
  let activationsAndRuntimeGB = 0;
  let optimizerAndGradsGB = 0;
  let trainableParamsM = 0;
  let estimatedTokPerSec: number | null = null;
  let denseComparisonTokPerSec: number | null = null;

  if (state.mode === 'inference') {
    const quant = getQuantFormat(state.quantId);
    effectiveQuantLabel = quant.shortLabel;
    effectiveBpw = quant.bpw;
    totalWeightsGB = (model.totalParamsB * 1e9 * (quant.bpw / 8)) / GIB;
    const offloadRatio = clampedOffload / model.layers;
    ramOffloadGB = totalWeightsGB * offloadRatio;
    gpuWeightsGB = totalWeightsGB - ramOffloadGB;
    kvCacheGB = computeKvCacheGB(
      model,
      state.contextLength,
      state.batchSize,
      state.kvPrecisionId,
    );
    activationsAndRuntimeGB = estimateInferenceRuntimeGB(
      model,
      state.contextLength,
      state.batchSize,
      state.gpuCount,
      Boolean(gpu.isUnified),
    );

    const rawTok = estimateDecodeTokPerSec(
      model,
      quant.bpw,
      kvCacheGB,
      gpu,
      state.gpuCount,
      clampedOffload,
      false,
    );
    estimatedTokPerSec = round1(rawTok);

    if (model.isMoE) {
      denseComparisonTokPerSec = round1(
        estimateDecodeTokPerSec(
          model,
          quant.bpw,
          kvCacheGB,
          gpu,
          state.gpuCount,
          clampedOffload,
          true,
        ),
      );
    }
  } else {
    const train = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      state.contextLength,
      state.batchSize,
      state.gradCheckpointing,
      Boolean(gpu.isUnified),
    );
    effectiveQuantLabel = train.effectiveLabel;
    effectiveBpw = train.effectiveBpw;
    totalWeightsGB = train.baseWeightsGB;
    gpuWeightsGB = train.baseWeightsGB;
    optimizerAndGradsGB = train.optimizerAndGradsGB;
    activationsAndRuntimeGB = train.activationsAndRuntimeGB;
    trainableParamsM = train.trainableParamsM;
  }

  const totalVramGB =
    gpuWeightsGB + kvCacheGB + activationsAndRuntimeGB + optimizerAndGradsGB;
  const utilizationPct = (totalVramGB / gpuCapacityGB) * 100;
  const overflowGB = Math.max(0, totalVramGB - gpuCapacityGB);
  const headroomGB = Math.max(0, gpuCapacityGB - totalVramGB);

  const status: FitStatus =
    overflowGB > 0.01 ? 'oom' : utilizationPct >= 86 ? 'tight' : 'fit';

  // macOS reserves ~20-25% of Unified Memory for the OS unless wired limit is tuned
  const unifiedMemoryWarning = Boolean(gpu.isUnified) && utilizationPct > 75 && status !== 'oom';

  const fixedMemoryForCliff =
    state.mode === 'inference'
      ? gpuWeightsGB + activationsAndRuntimeGB
      : gpuWeightsGB + optimizerAndGradsGB + (gpu.isUnified ? 0.45 : 0.75);

  const maxSafeContextTokens = solveMaxContextForCapacity(
    model,
    gpuCapacityGB,
    fixedMemoryForCliff,
    state.batchSize,
    state.kvPrecisionId,
    state.mode,
    state.gradCheckpointing,
  );

  const kvPer1kTokensGB = computeKvCacheGB(
    model,
    1024,
    state.batchSize,
    state.kvPrecisionId,
  );

  const smartFixes = buildSmartFixes(state, model, gpu, {
    totalWeightsGB,
    gpuWeightsGB,
    kvCacheGB,
    activationsAndRuntimeGB,
    optimizerAndGradsGB,
    totalVramGB,
    gpuCapacityGB,
    overflowGB,
    maxSafeContextTokens,
  });

  const gpuLabel = `${state.gpuCount}x ${gpu.shortName}`;
  let verdict = '';
  if (status === 'oom') {
    verdict = `Exceeds ${gpuLabel} by +${round1(overflowGB)} GB (${round1(totalVramGB)} / ${gpuCapacityGB} GB). Pick a 1-click Make It Fit option below.`;
  } else if (state.mode === 'inference') {
    const comfort = status === 'tight' ? 'Fits tightly' : 'Fits comfortably';
    const ctxNote =
      maxSafeContextTokens >= 131072
        ? '128K+ max context'
        : `room for ~${formatContextLabel(maxSafeContextTokens)} max context`;
    const speedNote = estimatedTokPerSec !== null ? ` at ~${estimatedTokPerSec} tok/s` : '';
    const offloadNote =
      clampedOffload > 0
        ? ` (${clampedOffload} layers in ${round1(ramOffloadGB)} GB system RAM)`
        : '';
    verdict = `${comfort} on ${gpuLabel} (${round1(totalVramGB)} / ${gpuCapacityGB} GB) with ${ctxNote}${speedNote}${offloadNote}.`;
  } else {
    const modeLabel = state.mode === 'qlora' ? 'QLoRA' : 'LoRA';
    const comfort = status === 'tight' ? 'Fits tightly' : 'Fits comfortably';
    verdict = `${modeLabel} (r=${state.loraRank}) ${comfort.toLowerCase()} on ${gpuLabel} (${round1(totalVramGB)} / ${gpuCapacityGB} GB), training ${round1(trainableParamsM)}M adapter params.`;
  }

  return {
    resolvedModel: model,
    effectiveQuantLabel,
    effectiveBpw,
    totalWeightsGB: round2(totalWeightsGB),
    gpuWeightsGB: round2(gpuWeightsGB),
    ramOffloadGB: round2(ramOffloadGB),
    kvCacheGB: round2(kvCacheGB),
    activationsAndRuntimeGB: round2(activationsAndRuntimeGB),
    optimizerAndGradsGB: round2(optimizerAndGradsGB),
    trainableParamsM: round1(trainableParamsM),
    totalVramGB: round2(totalVramGB),
    gpuCapacityGB,
    utilizationPct: round1(utilizationPct),
    overflowGB: round2(overflowGB),
    headroomGB: round2(headroomGB),
    status,
    unifiedMemoryWarning,
    estimatedTokPerSec,
    denseComparisonTokPerSec,
    maxSafeContextTokens,
    kvPer1kTokensGB: round3(kvPer1kTokensGB),
    weightPerLayerGB: round3(totalWeightsGB / model.layers),
    smartFixes,
    verdict,
  };
}

export function buildContextCliffSeries(
  state: CalculatorState,
  breakdown: VramBreakdown,
): ContextCliffSeries {
  const model = breakdown.resolvedModel;
  const gpu = getGpuPreset(state.gpuId);
  const gpuLimitGB = breakdown.gpuCapacityGB;
  const sampleContexts = [2048, 4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072];

  const weightsFloorGB = round2(breakdown.gpuWeightsGB + breakdown.optimizerAndGradsGB);

  const points: ContextCliffPoint[] = sampleContexts.map((ctx) => {
    if (state.mode === 'inference') {
      const runtimeGB = estimateInferenceRuntimeGB(
        model,
        ctx,
        state.batchSize,
        state.gpuCount,
        Boolean(gpu.isUnified),
      );
      const activeKv = computeKvCacheGB(model, ctx, state.batchSize, state.kvPrecisionId);
      const mhaKv = computeKvCacheGB(model, ctx, state.batchSize, state.kvPrecisionId, 'mha');
      const gqaKv = computeKvCacheGB(model, ctx, state.batchSize, state.kvPrecisionId, 'gqa');
      const mlaKv = computeKvCacheGB(model, ctx, state.batchSize, state.kvPrecisionId, 'mla');

      return {
        contextTokens: ctx,
        label: formatContextLabel(ctx),
        weightsFloorGB,
        activeTotalGB: round2(weightsFloorGB + runtimeGB + activeKv),
        mhaTotalGB: round2(weightsFloorGB + runtimeGB + mhaKv),
        gqaTotalGB: round2(weightsFloorGB + runtimeGB + gqaKv),
        mlaTotalGB: round2(weightsFloorGB + runtimeGB + mlaKv),
      };
    }

    // In training modes, plot memory growth with sequence length (and compare grad checkpointing ON vs OFF)
    const trainActive = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      ctx,
      state.batchSize,
      state.gradCheckpointing,
      Boolean(gpu.isUnified),
    );
    const trainNoCkpt = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      ctx,
      state.batchSize,
      false,
      Boolean(gpu.isUnified),
    );
    const trainWithCkpt = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      ctx,
      state.batchSize,
      true,
      Boolean(gpu.isUnified),
    );

    return {
      contextTokens: ctx,
      label: formatContextLabel(ctx),
      weightsFloorGB,
      activeTotalGB: round2(weightsFloorGB + trainActive.activationsAndRuntimeGB),
      mhaTotalGB: round2(weightsFloorGB + trainNoCkpt.activationsAndRuntimeGB),
      gqaTotalGB: round2(weightsFloorGB + trainWithCkpt.activationsAndRuntimeGB),
      mlaTotalGB: round2(weightsFloorGB + trainWithCkpt.activationsAndRuntimeGB * 0.6),
    };
  });

  const fixedBase =
    state.mode === 'inference'
      ? breakdown.gpuWeightsGB + breakdown.activationsAndRuntimeGB
      : breakdown.gpuWeightsGB + breakdown.optimizerAndGradsGB + (gpu.isUnified ? 0.45 : 0.75);

  const activeCliffTokens = solveMaxContextForCapacity(
    model,
    gpuLimitGB,
    fixedBase,
    state.batchSize,
    state.kvPrecisionId,
    state.mode,
    state.gradCheckpointing,
  );
  const mhaCliffTokens = solveMaxContextForCapacity(
    model,
    gpuLimitGB,
    fixedBase,
    state.batchSize,
    state.kvPrecisionId,
    state.mode,
    false,
    'mha',
  );
  const gqaCliffTokens = solveMaxContextForCapacity(
    model,
    gpuLimitGB,
    fixedBase,
    state.batchSize,
    state.kvPrecisionId,
    state.mode,
    true,
    'gqa',
  );
  const mlaCliffTokens = solveMaxContextForCapacity(
    model,
    gpuLimitGB,
    fixedBase,
    state.batchSize,
    state.kvPrecisionId,
    state.mode,
    true,
    'mla',
  );

  // Set chart Y ceiling cleanly so GPU limit line and active curve always read well
  const maxActiveAt128k = points[points.length - 1]?.activeTotalGB ?? gpuLimitGB;
  const rawMaxY = Math.max(gpuLimitGB * 1.35, Math.min(maxActiveAt128k * 1.15, gpuLimitGB * 2.6));
  const niceCeiling = rawMaxY <= 20 ? Math.ceil(rawMaxY / 4) * 4 : Math.ceil(rawMaxY / 10) * 10;

  return {
    points,
    gpuLimitGB,
    maxYGB: Math.max(12, niceCeiling),
    activeCliffTokens,
    mhaCliffTokens,
    gqaCliffTokens,
    mlaCliffTokens,
  };
}

export function evaluateHardwareMatrix(state: CalculatorState): readonly HardwareMatrixRow[] {
  const model = resolveModel(state.modelId, state.customModel);

  return GPU_PRESETS.map((gpu) => {
    const singleGpuState: CalculatorState = {
      ...state,
      gpuId: gpu.id,
      gpuCount: 1,
      offloadLayers: 0,
    };
    const res = calculateVramBreakdown(singleGpuState);
    const minGpusNeeded =
      res.status === 'oom' ? Math.max(2, Math.ceil(res.totalVramGB / (gpu.vramGB * 0.92))) : 1;

    // Even if 1x is OOM, show bandwidth ceiling speed at minGpusNeeded so clusters make sense
    const tokPerSec =
      state.mode === 'inference'
        ? round1(
            estimateDecodeTokPerSec(
              model,
              res.effectiveBpw,
              res.kvCacheGB,
              gpu,
              res.status === 'oom' ? minGpusNeeded : 1,
              0,
              false,
            ),
          )
        : null;

    return {
      gpu,
      status: res.status,
      utilizationPct: res.utilizationPct,
      estimatedTokPerSec: tokPerSec,
      maxSafeContextTokens: res.maxSafeContextTokens,
      minGpusNeeded,
    };
  });
}

// ─── URL State Serialization ─────────────────────────────────────────────────

export function serializeStateToQuery(state: CalculatorState): string {
  const params = new URLSearchParams();
  params.set('model', state.modelId);
  if (state.modelId === 'custom') {
    params.set('params', String(round1(state.customModel.totalParamsB)));
    params.set('active', String(round1(state.customModel.activeParamsB)));
    params.set('layers', String(state.customModel.layers));
    params.set('hidden', String(state.customModel.hiddenDim));
    params.set('attn', state.customModel.attentionType);
  }
  params.set('quant', state.quantId);
  params.set('ctx', String(state.contextLength));
  params.set('gpu', state.gpuId);
  if (state.gpuCount !== 1) params.set('gpus', String(state.gpuCount));
  if (state.mode !== 'inference') {
    params.set('mode', state.mode);
    params.set('rank', String(state.loraRank));
    if (!state.gradCheckpointing) params.set('ckpt', '0');
  } else {
    if (state.kvPrecisionId !== 'fp16') params.set('kv', state.kvPrecisionId);
    if (state.offloadLayers > 0) params.set('offload', String(state.offloadLayers));
  }
  if (state.batchSize !== 1) params.set('batch', String(state.batchSize));
  return params.toString();
}

export function parseStateFromSearch(search: string): CalculatorState {
  const params = new URLSearchParams(search);
  if (Array.from(params.keys()).length === 0) return DEFAULT_CALCULATOR_STATE;

  const modelParam = params.get('model') ?? DEFAULT_CALCULATOR_STATE.modelId;
  const validModel =
    modelParam === 'custom' || MODEL_PRESETS.some((m) => m.id === modelParam)
      ? modelParam
      : DEFAULT_CALCULATOR_STATE.modelId;

  const attnRaw = params.get('attn');
  const validAttn: AttentionType =
    attnRaw === 'mha' || attnRaw === 'gqa' || attnRaw === 'mqa' || attnRaw === 'mla'
      ? attnRaw
      : DEFAULT_CUSTOM_MODEL.attentionType;

  const totalP = Number(params.get('params'));
  const activeP = Number(params.get('active'));
  const layersP = Number(params.get('layers'));
  const hiddenP = Number(params.get('hidden'));

  const customModel: CustomModelSpec = {
    totalParamsB:
      Number.isFinite(totalP) && totalP >= 0.5 && totalP <= 1000
        ? totalP
        : DEFAULT_CUSTOM_MODEL.totalParamsB,
    activeParamsB:
      Number.isFinite(activeP) && activeP >= 0.5 && activeP <= 1000
        ? activeP
        : Number.isFinite(totalP) && totalP >= 0.5
          ? totalP
          : DEFAULT_CUSTOM_MODEL.activeParamsB,
    layers:
      Number.isFinite(layersP) && layersP >= 8 && layersP <= 160
        ? Math.round(layersP)
        : DEFAULT_CUSTOM_MODEL.layers,
    hiddenDim:
      Number.isFinite(hiddenP) && hiddenP >= 1024 && hiddenP <= 16384
        ? Math.round(hiddenP / 256) * 256
        : DEFAULT_CUSTOM_MODEL.hiddenDim,
    attentionType: validAttn,
  };

  const quantParam = params.get('quant') as QuantId | null;
  const validQuant: QuantId =
    quantParam && QUANT_FORMATS.some((q) => q.id === quantParam)
      ? quantParam
      : DEFAULT_CALCULATOR_STATE.quantId;

  const kvParam = params.get('kv') as KvPrecisionId | null;
  const validKv: KvPrecisionId =
    kvParam && KV_PRECISIONS.some((k) => k.id === kvParam)
      ? kvParam
      : DEFAULT_CALCULATOR_STATE.kvPrecisionId;

  const ctxNum = Number(params.get('ctx'));
  const validCtx =
    Number.isFinite(ctxNum) && ctxNum >= 512 && ctxNum <= 262144
      ? Math.round(ctxNum)
      : DEFAULT_CALCULATOR_STATE.contextLength;

  const batchNum = Number(params.get('batch'));
  const validBatch =
    Number.isFinite(batchNum) && batchNum >= 1 && batchNum <= 64
      ? Math.round(batchNum)
      : DEFAULT_CALCULATOR_STATE.batchSize;

  const modeRaw = params.get('mode');
  const validMode: CalculatorMode =
    modeRaw === 'inference' || modeRaw === 'lora' || modeRaw === 'qlora'
      ? modeRaw
      : DEFAULT_CALCULATOR_STATE.mode;

  const rankNum = Number(params.get('rank'));
  const validRank: 8 | 16 | 32 | 64 =
    rankNum === 8 || rankNum === 16 || rankNum === 32 || rankNum === 64 ? rankNum : 16;

  const ckptParam = params.get('ckpt');
  const validCkpt = ckptParam === '0' ? false : true;

  const gpuParam = params.get('gpu');
  const validGpu =
    gpuParam && GPU_PRESETS.some((g) => g.id === gpuParam)
      ? gpuParam
      : DEFAULT_CALCULATOR_STATE.gpuId;

  const gpusNum = Number(params.get('gpus'));
  const validGpus: 1 | 2 | 4 | 8 =
    gpusNum === 1 || gpusNum === 2 || gpusNum === 4 || gpusNum === 8 ? gpusNum : 1;

  const offloadNum = Number(params.get('offload'));
  const resolved = resolveModel(validModel, customModel);
  const validOffload =
    Number.isFinite(offloadNum) && offloadNum >= 0
      ? Math.min(resolved.layers, Math.round(offloadNum))
      : 0;

  return {
    modelId: validModel,
    customModel,
    quantId: validQuant,
    kvPrecisionId: validKv,
    contextLength: validCtx,
    batchSize: validBatch,
    mode: validMode,
    loraRank: validRank,
    gradCheckpointing: validCkpt,
    gpuId: validGpu,
    gpuCount: validGpus,
    offloadLayers: validOffload,
  };
}
