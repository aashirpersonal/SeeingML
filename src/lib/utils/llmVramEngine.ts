// Pure deterministic LLM VRAM, KV Cache, SWA/MLA, Speed, Training & Run Command Engine.
// Zero React or DOM imports so Node SSR and browser hydration stay identical.

export type AttentionType = 'mha' | 'gqa' | 'mqa' | 'mla';
export type CalculatorMode = 'inference' | 'lora' | 'qlora' | 'full_ft';
export type RuntimeEngine = 'llamacpp' | 'ollama' | 'vllm' | 'sglang' | 'trtllm';
export type OptimizerType = 'adamw_fp32' | 'adamw_8bit' | 'sgd';
export type ShardingStrategy = 'none' | 'zero2' | 'zero3';
export type LoraTargets = 'all_linear' | 'attention_only';
export type QuantId =
  | 'fp32'
  | 'fp16'
  | 'fp8'
  | 'nvfp4'
  | 'awq'
  | 'q8_0'
  | 'q6_k'
  | 'q5_k_m'
  | 'q4_k_m'
  | 'q3_k_m'
  | 'q2_k';
export type KvPrecisionId = 'fp16' | 'fp8' | 'q8' | 'q4';
export type GpuCategory = 'Consumer GPU' | 'Unified Memory' | 'Workstation' | 'Data Center';
export type FitStatus = 'fit' | 'tight' | 'oom';

export interface ModelPreset {
  readonly id: string;
  readonly name: string;
  readonly shortName: string;
  readonly family: string;
  readonly hfRepoId?: string;
  readonly ollamaTag?: string;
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
  // Sliding Window Attention (e.g. Gemma 3/4 5:1 local-to-global ratio at 1024 window)
  readonly swaLocalRatio?: number;
  readonly swaWindow?: number;
  readonly defaultContext: number;
  readonly maxContext: number;
  readonly defaultQuantId?: QuantId;
  readonly architectureNote: string;
}

export interface CustomModelSpec {
  readonly name: string;
  readonly hfRepoId?: string;
  readonly totalParamsB: number;
  readonly activeParamsB: number;
  readonly layers: number;
  readonly hiddenDim: number;
  readonly numHeads: number;
  readonly numKvHeads: number;
  readonly headDim: number;
  readonly attentionType: AttentionType;
  readonly mlaLatentDim?: number;
  readonly swaLocalRatio?: number;
  readonly swaWindow?: number;
}

export interface CustomGpuSpec {
  readonly name: string;
  readonly vramGB: number;
  readonly bandwidthGBs: number;
  readonly isUnified: boolean;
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
  readonly isAppleSilicon?: boolean;
  readonly defaultUsableRatio?: number;
  readonly maxUsableRatio?: number;
  readonly unifiedOsNote?: string;
  readonly clusterLinkLabel?: string;
  readonly priceUsd?: number;
  readonly cloudUsdPerHr?: number;
  readonly extraNote?: string;
}

export interface CalculatorState {
  readonly modelId: string; // preset id or 'custom'
  readonly customModel: CustomModelSpec;
  readonly quantId: QuantId;
  readonly kvPrecisionId: KvPrecisionId;
  readonly contextLength: number;
  readonly batchSize: number;
  readonly mode: CalculatorMode;
  readonly runtime: RuntimeEngine;
  readonly gpuMemUtil: number; // 0.70 - 0.98 for vLLM / SGLang / TensorRT-LLM
  readonly prefixCacheShare: number; // 0 - 0.75 shared system/RAG prefix ratio across batch > 1
  readonly loraRank: 8 | 16 | 32 | 64;
  readonly loraTargets: LoraTargets;
  readonly optimizer: OptimizerType;
  readonly sharding: ShardingStrategy;
  readonly gradCheckpointing: boolean;
  readonly gpuId: string; // preset id or 'custom'
  readonly customGpu: CustomGpuSpec;
  readonly gpuCount: 1 | 2 | 4 | 8 | 16 | 32 | 64;
  readonly unifiedOverride: boolean;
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
  readonly resolvedGpu: GpuPreset;
  readonly effectiveQuantLabel: string;
  readonly effectiveBpw: number;
  readonly totalWeightsGB: number;
  readonly gpuWeightsGB: number;
  readonly ramOffloadGB: number;
  readonly kvCacheGB: number;
  readonly gradientsGB: number;
  readonly optimizerGB: number;
  readonly activationsAndRuntimeGB: number;
  readonly trainableParamsM: number;
  readonly totalVramGB: number;
  readonly rawGpuCapacityGB: number;
  readonly usableGpuCapacityGB: number;
  readonly gpuCapacityGB: number; // effective usable limit used for fit/OOM math
  readonly utilizationPct: number;
  readonly overflowGB: number;
  readonly headroomGB: number;
  readonly status: FitStatus;
  readonly isUnifiedSystem: boolean;
  readonly unifiedUsableRatio: number;
  readonly appleMultiChipNote: boolean;
  readonly estimatedTokPerSec: number | null;
  readonly denseComparisonTokPerSec: number | null;
  readonly moeOverheadNote: boolean;
  readonly maxSafeContextTokens: number;
  readonly kvPer1kTokensGB: number;
  readonly swaSavedPct: number;
  readonly weightPerLayerGB: number;
  readonly cloudCostPerHr: number | null;
  readonly smartFixes: readonly SmartFixAction[];
  readonly verdict: string;
  readonly runCommandLabel: string;
  readonly runCommand: string;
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
  readonly maxChartContext: number;
  readonly gpuLimitGB: number;
  readonly maxYGB: number;
  readonly activeCliffTokens: number;
  readonly mhaCliffTokens: number;
  readonly gqaCliffTokens: number;
  readonly mlaCliffTokens: number;
}

export interface HardwareMatrixRow {
  readonly gpu: GpuPreset;
  readonly usableVramGB: number;
  readonly status: FitStatus;
  readonly utilizationPct: number;
  readonly estimatedTokPerSec: number | null;
  readonly tokPerSecPer1kUsd: number | null;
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
  // Meta Llama
  {
    id: 'llama-3.2-3b',
    name: 'Llama 3.2 3B',
    shortName: 'Llama 3.2 3B',
    family: 'Meta Llama',
    hfRepoId: 'meta-llama/Llama-3.2-3B-Instruct',
    ollamaTag: 'llama3.2:3b',
    totalParamsB: 3.21,
    activeParamsB: 3.21,
    isMoE: false,
    layers: 28,
    hiddenDim: 3072,
    numHeads: 24,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 8192,
    maxContext: 131072,
    architectureNote: 'Dense 3.2B · 3x GQA (24 Q / 8 KV heads) · Edge friendly',
  },
  {
    id: 'llama-3.1-8b',
    name: 'Llama 3.1 8B',
    shortName: 'Llama 3.1 8B',
    family: 'Meta Llama',
    hfRepoId: 'meta-llama/Llama-3.1-8B-Instruct',
    ollamaTag: 'llama3.1:8b',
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
    architectureNote: 'Dense 8.0B · 4x GQA (32 Q / 8 KV heads)',
  },
  {
    id: 'llama-3.3-70b',
    name: 'Llama 3.3 70B',
    shortName: 'Llama 3.3 70B',
    family: 'Meta Llama',
    hfRepoId: 'meta-llama/Llama-3.3-70B-Instruct',
    ollamaTag: 'llama3.3:70b',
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
    architectureNote: 'Dense 70.6B · 8x GQA (64 Q / 8 KV heads)',
  },
  {
    id: 'llama-4-scout-109b',
    name: 'Llama 4 Scout 109B-A17B (MoE)',
    shortName: 'Llama 4 Scout 109B',
    family: 'Meta Llama',
    hfRepoId: 'meta-llama/Llama-4-Scout-17B-16E-Instruct',
    ollamaTag: 'llama4:scout',
    totalParamsB: 109,
    activeParamsB: 17,
    isMoE: true,
    layers: 48,
    hiddenDim: 5120,
    numHeads: 40,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    swaLocalRatio: 0.75,
    swaWindow: 8192,
    defaultContext: 32768,
    maxContext: 1048576,
    architectureNote: 'MoE 109B / 17B active · 16 experts · 3:1 chunked 8K attention',
  },
  {
    id: 'llama-4-maverick-400b',
    name: 'Llama 4 Maverick 400B-A17B (MoE)',
    shortName: 'Llama 4 Maverick 400B',
    family: 'Meta Llama',
    hfRepoId: 'meta-llama/Llama-4-Maverick-17B-128E-Instruct',
    ollamaTag: 'llama4:maverick',
    totalParamsB: 400,
    activeParamsB: 17,
    isMoE: true,
    layers: 48,
    hiddenDim: 5120,
    numHeads: 40,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    swaLocalRatio: 0.75,
    swaWindow: 8192,
    defaultContext: 32768,
    maxContext: 1048576,
    architectureNote: 'MoE 400B / 17B active · 128 experts · 3:1 chunked 8K attention',
  },

  // OpenAI Open-Weight
  {
    id: 'gpt-oss-20b',
    name: 'OpenAI gpt-oss-20b (MoE)',
    shortName: 'gpt-oss-20b',
    family: 'OpenAI Open',
    hfRepoId: 'openai/gpt-oss-20b',
    ollamaTag: 'gpt-oss:20b',
    totalParamsB: 21,
    activeParamsB: 3.6,
    isMoE: true,
    layers: 24,
    hiddenDim: 2880,
    numHeads: 64,
    numKvHeads: 8,
    headDim: 64,
    attentionType: 'gqa',
    swaLocalRatio: 0.5,
    swaWindow: 128,
    defaultContext: 16384,
    maxContext: 131072,
    defaultQuantId: 'nvfp4',
    architectureNote: 'MoE 21B / 3.6B active · Native MXFP4 · 1:1 alternating SWA',
  },
  {
    id: 'gpt-oss-120b',
    name: 'OpenAI gpt-oss-120b (MoE)',
    shortName: 'gpt-oss-120b',
    family: 'OpenAI Open',
    hfRepoId: 'openai/gpt-oss-120b',
    ollamaTag: 'gpt-oss:120b',
    totalParamsB: 117,
    activeParamsB: 5.1,
    isMoE: true,
    layers: 36,
    hiddenDim: 2880,
    numHeads: 64,
    numKvHeads: 8,
    headDim: 64,
    attentionType: 'gqa',
    swaLocalRatio: 0.5,
    swaWindow: 128,
    defaultContext: 32768,
    maxContext: 131072,
    defaultQuantId: 'nvfp4',
    architectureNote: 'MoE 117B / 5.1B active · Native MXFP4 · Fits single 80 GB GPU',
  },

  // Alibaba Qwen
  {
    id: 'qwen-3-4b',
    name: 'Qwen 3 4B',
    shortName: 'Qwen 3 4B',
    family: 'Alibaba Qwen',
    hfRepoId: 'Qwen/Qwen3-4B',
    ollamaTag: 'qwen3:4b',
    totalParamsB: 4.0,
    activeParamsB: 4.0,
    isMoE: false,
    layers: 36,
    hiddenDim: 2560,
    numHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 4.0B · 4x GQA · Fits easily on 8 GB GPUs & laptops',
  },
  {
    id: 'qwen-2.5-7b',
    name: 'Qwen 2.5 7B',
    shortName: 'Qwen 2.5 7B',
    family: 'Alibaba Qwen',
    hfRepoId: 'Qwen/Qwen2.5-7B-Instruct',
    ollamaTag: 'qwen2.5:7b',
    totalParamsB: 7.62,
    activeParamsB: 7.62,
    isMoE: false,
    layers: 28,
    hiddenDim: 3584,
    numHeads: 28,
    numKvHeads: 4,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 7.6B · 7x GQA (28 Q / 4 KV heads)',
  },
  {
    id: 'qwen-3-8b',
    name: 'Qwen 3 8B',
    shortName: 'Qwen 3 8B',
    family: 'Alibaba Qwen',
    hfRepoId: 'Qwen/Qwen3-8B',
    ollamaTag: 'qwen3:8b',
    totalParamsB: 8.2,
    activeParamsB: 8.2,
    isMoE: false,
    layers: 36,
    hiddenDim: 4096,
    numHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 8.2B · Hybrid thinking · 4x GQA (32 Q / 8 KV heads)',
  },
  {
    id: 'qwen-3-14b',
    name: 'Qwen 3 14B',
    shortName: 'Qwen 3 14B',
    family: 'Alibaba Qwen',
    hfRepoId: 'Qwen/Qwen3-14B',
    ollamaTag: 'qwen3:14b',
    totalParamsB: 14.8,
    activeParamsB: 14.8,
    isMoE: false,
    layers: 40,
    hiddenDim: 5120,
    numHeads: 40,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 14.8B · 5x GQA · Sweet spot for 16 GB GPUs',
  },
  {
    id: 'qwen-3-32b',
    name: 'Qwen 3 32B',
    shortName: 'Qwen 3 32B',
    family: 'Alibaba Qwen',
    hfRepoId: 'Qwen/Qwen3-32B',
    ollamaTag: 'qwen3:32b',
    totalParamsB: 32.8,
    activeParamsB: 32.8,
    isMoE: false,
    layers: 64,
    hiddenDim: 5120,
    numHeads: 64,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 32.8B · 8x GQA · Flagship 24 to 32 GB dense reasoning',
  },
  {
    id: 'qwen-3-30b-a3b',
    name: 'Qwen 3 30B-A3B (MoE)',
    shortName: 'Qwen 3 30B-A3B',
    family: 'Alibaba Qwen',
    hfRepoId: 'Qwen/Qwen3-30B-A3B',
    ollamaTag: 'qwen3:30b',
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
    architectureNote: 'MoE 30.5B total / 3.3B active · 8x GQA · Ultra-fast local MoE',
  },
  {
    id: 'qwen-3.5-122b-a10b',
    name: 'Qwen 3.5 122B-A10B (MoE)',
    shortName: 'Qwen 3.5 122B-A10B',
    family: 'Alibaba Qwen',
    hfRepoId: 'Qwen/Qwen3.5-122B-A10B',
    ollamaTag: 'qwen3.5:122b',
    totalParamsB: 122,
    activeParamsB: 10,
    isMoE: true,
    layers: 64,
    hiddenDim: 4096,
    numHeads: 32,
    numKvHeads: 4,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 32768,
    maxContext: 262144,
    architectureNote: 'MoE 122B / 10B active · Fits 96 GB workstation or 128 GB unified',
  },
  {
    id: 'qwen-3-235b-a22b',
    name: 'Qwen 3 235B-A22B (MoE)',
    shortName: 'Qwen 3 235B-A22B',
    family: 'Alibaba Qwen',
    hfRepoId: 'Qwen/Qwen3-235B-A22B',
    ollamaTag: 'qwen3:235b',
    totalParamsB: 235,
    activeParamsB: 22,
    isMoE: true,
    layers: 94,
    hiddenDim: 4096,
    numHeads: 64,
    numKvHeads: 4,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 32768,
    maxContext: 262144,
    architectureNote: 'MoE 235B / 22B active · 16x GQA compression (64 Q / 4 KV)',
  },

  // DeepSeek
  {
    id: 'deepseek-r1-distill-7b',
    name: 'DeepSeek R1 Distill 7B',
    shortName: 'DeepSeek R1 7B',
    family: 'DeepSeek',
    hfRepoId: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
    ollamaTag: 'deepseek-r1:7b',
    totalParamsB: 7.62,
    activeParamsB: 7.62,
    isMoE: false,
    layers: 28,
    hiddenDim: 3584,
    numHeads: 28,
    numKvHeads: 4,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 7.6B reasoning distill · 7x GQA',
  },
  {
    id: 'deepseek-r1-distill-14b',
    name: 'DeepSeek R1 Distill 14B',
    shortName: 'DeepSeek R1 14B',
    family: 'DeepSeek',
    hfRepoId: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B',
    ollamaTag: 'deepseek-r1:14b',
    totalParamsB: 14.8,
    activeParamsB: 14.8,
    isMoE: false,
    layers: 48,
    hiddenDim: 5120,
    numHeads: 40,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 14.8B reasoning distill · 5x GQA',
  },
  {
    id: 'deepseek-r1-distill-32b',
    name: 'DeepSeek R1 Distill 32B',
    shortName: 'DeepSeek R1 32B',
    family: 'DeepSeek',
    hfRepoId: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B',
    ollamaTag: 'deepseek-r1:32b',
    totalParamsB: 32.8,
    activeParamsB: 32.8,
    isMoE: false,
    layers: 64,
    hiddenDim: 5120,
    numHeads: 40,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 32.8B reasoning distill · 5x GQA',
  },
  {
    id: 'deepseek-r1-distill-70b',
    name: 'DeepSeek R1 Distill 70B',
    shortName: 'DeepSeek R1 70B',
    family: 'DeepSeek',
    hfRepoId: 'deepseek-ai/DeepSeek-R1-Distill-Llama-70B',
    ollamaTag: 'deepseek-r1:70b',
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
    architectureNote: 'Dense 70.6B reasoning distill · 8x GQA',
  },
  {
    id: 'deepseek-r1-671b',
    name: 'DeepSeek R1 / V3 671B (MoE + MLA)',
    shortName: 'DeepSeek R1 671B',
    family: 'DeepSeek',
    hfRepoId: 'deepseek-ai/DeepSeek-R1',
    ollamaTag: 'deepseek-r1:671b',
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
    defaultContext: 32768,
    maxContext: 131072,
    architectureNote: 'MoE 671B / 37B active · MLA 576-dim latent KV cache',
  },
  {
    id: 'deepseek-v4-1t',
    name: 'DeepSeek V4 1T (MoE + MLA)',
    shortName: 'DeepSeek V4 1T',
    family: 'DeepSeek',
    hfRepoId: 'deepseek-ai/DeepSeek-V4',
    ollamaTag: 'deepseek-v4',
    totalParamsB: 1000,
    activeParamsB: 45,
    isMoE: true,
    layers: 76,
    hiddenDim: 8192,
    numHeads: 128,
    numKvHeads: 128,
    headDim: 128,
    attentionType: 'mla',
    mlaLatentDim: 576,
    defaultContext: 65536,
    maxContext: 1048576,
    architectureNote: 'Frontier MoE 1T / 45B active · MLA 576-dim · 1M context',
  },

  // Google Gemma (with accurate 5:1 Sliding Window Attention!)
  {
    id: 'gemma-3-4b',
    name: 'Gemma 3 4B (SWA)',
    shortName: 'Gemma 3 4B',
    family: 'Google Gemma',
    hfRepoId: 'google/gemma-3-4b-it',
    ollamaTag: 'gemma3:4b',
    totalParamsB: 4.3,
    activeParamsB: 4.3,
    isMoE: false,
    layers: 34,
    hiddenDim: 2560,
    numHeads: 8,
    numKvHeads: 4,
    headDim: 256,
    attentionType: 'gqa',
    swaLocalRatio: 5 / 6,
    swaWindow: 1024,
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 4.3B · 5:1 SWA (1024-tok local window cuts long KV ~5.5x)',
  },
  {
    id: 'gemma-3-12b',
    name: 'Gemma 3 12B (SWA)',
    shortName: 'Gemma 3 12B',
    family: 'Google Gemma',
    hfRepoId: 'google/gemma-3-12b-it',
    ollamaTag: 'gemma3:12b',
    totalParamsB: 12.2,
    activeParamsB: 12.2,
    isMoE: false,
    layers: 48,
    hiddenDim: 3840,
    numHeads: 16,
    numKvHeads: 8,
    headDim: 256,
    attentionType: 'gqa',
    swaLocalRatio: 5 / 6,
    swaWindow: 1024,
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 12.2B · 5:1 SWA (40 local 1K + 8 global layers)',
  },
  {
    id: 'gemma-3-27b',
    name: 'Gemma 3 27B (SWA)',
    shortName: 'Gemma 3 27B',
    family: 'Google Gemma',
    hfRepoId: 'google/gemma-3-27b-it',
    ollamaTag: 'gemma3:27b',
    totalParamsB: 27.4,
    activeParamsB: 27.4,
    isMoE: false,
    layers: 62,
    hiddenDim: 5376,
    numHeads: 32,
    numKvHeads: 16,
    headDim: 128,
    attentionType: 'gqa',
    swaLocalRatio: 5 / 6,
    swaWindow: 1024,
    defaultContext: 16384,
    maxContext: 131072,
    architectureNote: 'Dense 27.4B · 5:1 SWA (52 local 1K + 10 global layers)',
  },
  {
    id: 'gemma-4-31b',
    name: 'Gemma 4 31B (SWA)',
    shortName: 'Gemma 4 31B',
    family: 'Google Gemma',
    hfRepoId: 'google/gemma-4-31b-it',
    ollamaTag: 'gemma4:31b',
    totalParamsB: 31.2,
    activeParamsB: 31.2,
    isMoE: false,
    layers: 60,
    hiddenDim: 5376,
    numHeads: 32,
    numKvHeads: 8,
    headDim: 256,
    attentionType: 'gqa',
    swaLocalRatio: 5 / 6,
    swaWindow: 1024,
    defaultContext: 32768,
    maxContext: 262144,
    architectureNote: 'Dense 31.2B · 5:1 SWA + 4x GQA · 256K native context',
  },

  // Microsoft, Mistral, Moonshot, Zhipu
  {
    id: 'phi-4-14b',
    name: 'Microsoft Phi-4 14B',
    shortName: 'Phi-4 14B',
    family: 'Phi & Mistral',
    hfRepoId: 'microsoft/phi-4',
    ollamaTag: 'phi4:14b',
    totalParamsB: 14.7,
    activeParamsB: 14.7,
    isMoE: false,
    layers: 40,
    hiddenDim: 5120,
    numHeads: 40,
    numKvHeads: 10,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 16384,
    architectureNote: 'Dense 14.7B · 4x GQA (40 Q / 10 KV heads)',
  },
  {
    id: 'mistral-small-24b',
    name: 'Mistral Small 24B',
    shortName: 'Mistral Small 24B',
    family: 'Phi & Mistral',
    hfRepoId: 'mistralai/Mistral-Small-24B-Instruct-2501',
    ollamaTag: 'mistral-small:24b',
    totalParamsB: 23.6,
    activeParamsB: 23.6,
    isMoE: false,
    layers: 40,
    hiddenDim: 5120,
    numHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    defaultContext: 16384,
    maxContext: 32768,
    architectureNote: 'Dense 23.6B · 4x GQA · Fast 24B workhorse',
  },
  {
    id: 'glm-5-355b',
    name: 'GLM-5 355B-A32B (MoE + MLA)',
    shortName: 'GLM-5 355B',
    family: 'Frontier MoE',
    hfRepoId: 'zai-org/GLM-5',
    ollamaTag: 'glm5',
    totalParamsB: 355,
    activeParamsB: 32,
    isMoE: true,
    layers: 92,
    hiddenDim: 5120,
    numHeads: 96,
    numKvHeads: 96,
    headDim: 128,
    attentionType: 'mla',
    mlaLatentDim: 576,
    defaultContext: 32768,
    maxContext: 262144,
    architectureNote: 'MoE 355B / 32B active · MLA 576-dim latent cache',
  },
  {
    id: 'kimi-k2-1t',
    name: 'Kimi K2 1T (MoE + MLA)',
    shortName: 'Kimi K2 1T',
    family: 'Frontier MoE',
    hfRepoId: 'moonshotai/Kimi-K2-Instruct',
    ollamaTag: 'kimi-k2',
    totalParamsB: 1000,
    activeParamsB: 32,
    isMoE: true,
    layers: 61,
    hiddenDim: 7168,
    numHeads: 64,
    numKvHeads: 64,
    headDim: 128,
    attentionType: 'mla',
    mlaLatentDim: 576,
    defaultContext: 32768,
    maxContext: 262144,
    architectureNote: 'MoE 1T total / 32B active · MLA 576-dim · 384 experts',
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
    qualityNote: 'Near-lossless Hopper / Blackwell',
    runtimeTag: 'vLLM / SGLang',
  },
  {
    id: 'nvfp4',
    label: 'NVFP4 / MXFP4 (~4.25 bpw)',
    shortLabel: 'NVFP4 / MXFP4',
    bpw: 4.25,
    qualityNote: 'Blackwell & gpt-oss native 4-bit',
    runtimeTag: 'vLLM / TRT-LLM',
  },
  {
    id: 'awq',
    label: 'AWQ / GPTQ 4-bit (~4.5 bpw)',
    shortLabel: 'AWQ / GPTQ',
    bpw: 4.5,
    qualityNote: 'Production GPU 4-bit serving',
    runtimeTag: 'vLLM / SGLang',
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

export const RUNTIME_ENGINES: readonly {
  readonly id: RuntimeEngine;
  readonly label: string;
  readonly shortLabel: string;
  readonly note: string;
  readonly isServing: boolean;
}[] = [
  { id: 'llamacpp', label: 'llama.cpp', shortLabel: 'llama.cpp', note: 'GGUF + CPU layer offload (-ngl)', isServing: false },
  { id: 'ollama', label: 'Ollama', shortLabel: 'Ollama', note: 'Local GGUF runner built on llama.cpp', isServing: false },
  { id: 'vllm', label: 'vLLM', shortLabel: 'vLLM', note: 'PagedAttention + FP8/AWQ + prefix cache', isServing: true },
  { id: 'sglang', label: 'SGLang', shortLabel: 'SGLang', note: 'RadixAttention prefix sharing + FP8', isServing: true },
  { id: 'trtllm', label: 'TensorRT-LLM', shortLabel: 'TRT-LLM', note: 'Compiled FP8 / NVFP4 NVIDIA serving', isServing: true },
] as const;

export const GPU_PRESETS: readonly GpuPreset[] = [
  // Consumer GPUs
  { id: 'rtx-4060-8', name: 'RTX 4060 (8 GB)', shortName: 'RTX 4060 (8 GB)', vramGB: 8, bandwidthGBs: 272, category: 'Consumer GPU', priceUsd: 299 },
  { id: 'rtx-3060-12', name: 'RTX 3060 (12 GB)', shortName: 'RTX 3060 (12 GB)', vramGB: 12, bandwidthGBs: 360, category: 'Consumer GPU', priceUsd: 280 },
  { id: 'rtx-4060-ti-16', name: 'RTX 4060 Ti (16 GB)', shortName: 'RTX 4060 Ti (16 GB)', vramGB: 16, bandwidthGBs: 288, category: 'Consumer GPU', priceUsd: 449 },
  { id: 'rtx-5060-ti-16', name: 'RTX 5060 Ti (16 GB)', shortName: 'RTX 5060 Ti (16 GB)', vramGB: 16, bandwidthGBs: 448, category: 'Consumer GPU', priceUsd: 429 },
  { id: 'rtx-4070-ti-super-16', name: 'RTX 4070 Ti Super (16 GB)', shortName: 'RTX 4070 Ti Super', vramGB: 16, bandwidthGBs: 672, category: 'Consumer GPU', priceUsd: 799 },
  { id: 'rtx-5070-ti-16', name: 'RTX 5070 Ti (16 GB)', shortName: 'RTX 5070 Ti (16 GB)', vramGB: 16, bandwidthGBs: 896, category: 'Consumer GPU', priceUsd: 749 },
  { id: 'rtx-4080-super-16', name: 'RTX 4080 Super (16 GB)', shortName: 'RTX 4080 Super', vramGB: 16, bandwidthGBs: 736, category: 'Consumer GPU', priceUsd: 999 },
  { id: 'rtx-5080-16', name: 'RTX 5080 (16 GB)', shortName: 'RTX 5080 (16 GB)', vramGB: 16, bandwidthGBs: 960, category: 'Consumer GPU', priceUsd: 999 },
  { id: 'rx-9070-xt-16', name: 'AMD RX 9070 XT (16 GB)', shortName: 'RX 9070 XT (16 GB)', vramGB: 16, bandwidthGBs: 640, category: 'Consumer GPU', priceUsd: 599 },
  { id: 'rtx-3090-24', name: 'RTX 3090 (24 GB)', shortName: 'RTX 3090 (24 GB)', vramGB: 24, bandwidthGBs: 936, category: 'Consumer GPU', priceUsd: 750, extraNote: 'Budget local-LLM favorite' },
  { id: 'rx-7900-xtx-24', name: 'AMD RX 7900 XTX (24 GB)', shortName: 'RX 7900 XTX (24 GB)', vramGB: 24, bandwidthGBs: 960, category: 'Consumer GPU', priceUsd: 899 },
  { id: 'rtx-4090-24', name: 'RTX 4090 (24 GB)', shortName: 'RTX 4090 (24 GB)', vramGB: 24, bandwidthGBs: 1008, category: 'Consumer GPU', priceUsd: 1799 },
  { id: 'rtx-5090-32', name: 'RTX 5090 (32 GB)', shortName: 'RTX 5090 (32 GB)', vramGB: 32, bandwidthGBs: 1792, category: 'Consumer GPU', priceUsd: 1999 },

  // Unified Memory (Apple Silicon + AI Desktops)
  { id: 'mac-m4-16', name: 'Apple M4 (16 GB Unified)', shortName: 'M4 (16 GB)', vramGB: 16, bandwidthGBs: 120, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.72, maxUsableRatio: 0.84, priceUsd: 999, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'mac-m4-24', name: 'Apple M4 Pro (24 GB Unified)', shortName: 'M4 Pro (24 GB)', vramGB: 24, bandwidthGBs: 273, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.86, priceUsd: 1599, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'mac-m4-max-36', name: 'Apple M4 Max (36 GB Unified)', shortName: 'M4 Max (36 GB)', vramGB: 36, bandwidthGBs: 410, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.87, priceUsd: 3199, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'm4-pro-48', name: 'Apple M4 Pro (48 GB Unified)', shortName: 'M4 Pro (48 GB)', vramGB: 48, bandwidthGBs: 273, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.88, priceUsd: 2399, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'm4-max-64', name: 'Apple M4 Max (64 GB Unified)', shortName: 'M4 Max (64 GB)', vramGB: 64, bandwidthGBs: 546, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.88, priceUsd: 3699, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'm5-max-64', name: 'Apple M5 Max (64 GB Unified)', shortName: 'M5 Max (64 GB)', vramGB: 64, bandwidthGBs: 614, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.88, priceUsd: 3799, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'm3-ultra-96', name: 'Apple M3 Ultra (96 GB Unified)', shortName: 'M3 Ultra (96 GB)', vramGB: 96, bandwidthGBs: 800, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.88, priceUsd: 3999, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'm4-max-128', name: 'Apple M4 Max (128 GB Unified)', shortName: 'M4 Max (128 GB)', vramGB: 128, bandwidthGBs: 546, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.88, priceUsd: 4699, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'm5-max-128', name: 'Apple M5 Max (128 GB Unified)', shortName: 'M5 Max (128 GB)', vramGB: 128, bandwidthGBs: 614, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.88, priceUsd: 4799, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'm3-ultra-256', name: 'Apple M3 Ultra (256 GB Unified)', shortName: 'M3 Ultra (256 GB)', vramGB: 256, bandwidthGBs: 800, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.89, priceUsd: 5599, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'm3-ultra-512', name: 'Apple M3 Ultra (512 GB Unified)', shortName: 'M3 Ultra (512 GB)', vramGB: 512, bandwidthGBs: 800, category: 'Unified Memory', isUnified: true, isAppleSilicon: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.90, priceUsd: 9499, clusterLinkLabel: 'RDMA / Thunderbolt' },
  { id: 'strix-halo-128', name: 'AMD Ryzen AI Max+ 395 Strix Halo (128 GB)', shortName: 'Strix Halo (128 GB)', vramGB: 128, bandwidthGBs: 256, category: 'Unified Memory', isUnified: true, defaultUsableRatio: 0.75, maxUsableRatio: 0.875, unifiedOsNote: 'BIOS / GTT GPU memory split (~96 GB default, up to 112 GB tuned)', priceUsd: 2199, clusterLinkLabel: 'LAN Cluster' },
  { id: 'dgx-spark-128', name: 'NVIDIA DGX Spark GB10 (128 GB)', shortName: 'DGX Spark (128 GB)', vramGB: 128, bandwidthGBs: 273, category: 'Unified Memory', isUnified: true, defaultUsableRatio: 0.85, maxUsableRatio: 0.90, unifiedOsNote: 'DGX OS reserves ~12 to 19 GB of unified LPDDR5X; link 2x via ConnectX-7', priceUsd: 3999, clusterLinkLabel: 'ConnectX-7 200GbE' },

  // Workstation GPUs
  { id: 'arc-pro-b60-24', name: 'Intel Arc Pro B60 (24 GB)', shortName: 'Arc Pro B60 (24 GB)', vramGB: 24, bandwidthGBs: 456, category: 'Workstation', priceUsd: 599 },
  { id: 'arc-pro-b60-dual-48', name: 'Intel Arc Pro B60 Dual (48 GB)', shortName: 'Arc Pro B60 Dual (48 GB)', vramGB: 48, bandwidthGBs: 912, category: 'Workstation', priceUsd: 1199 },
  { id: 'radeon-ai-pro-r9700-32', name: 'AMD Radeon AI PRO R9700 (32 GB)', shortName: 'Radeon R9700 (32 GB)', vramGB: 32, bandwidthGBs: 640, category: 'Workstation', priceUsd: 1299 },
  { id: 'rtx-6000-ada-48', name: 'NVIDIA RTX 6000 Ada (48 GB)', shortName: 'RTX 6000 Ada (48 GB)', vramGB: 48, bandwidthGBs: 960, category: 'Workstation', priceUsd: 6800 },
  { id: 'rtx-pro-6000-96', name: 'NVIDIA RTX PRO 6000 Blackwell (96 GB)', shortName: 'RTX PRO 6000 (96 GB)', vramGB: 96, bandwidthGBs: 1792, category: 'Workstation', priceUsd: 8500 },
  { id: 'dgx-station-gb300', name: 'NVIDIA DGX Station GB300 (252 GB HBM3e)', shortName: 'DGX Station GB300', vramGB: 252, bandwidthGBs: 8000, category: 'Workstation', priceUsd: 35000, extraNote: '252 GB HBM3e GPU + 496 GB coherent Grace LPDDR5X' },

  // Data Center / Cloud GPUs
  { id: 't4-16', name: 'NVIDIA T4 (16 GB)', shortName: 'T4 (16 GB)', vramGB: 16, bandwidthGBs: 320, category: 'Data Center', cloudUsdPerHr: 0.35 },
  { id: 'l4-24', name: 'NVIDIA L4 (24 GB)', shortName: 'L4 (24 GB)', vramGB: 24, bandwidthGBs: 300, category: 'Data Center', cloudUsdPerHr: 0.65 },
  { id: 'a10g-24', name: 'NVIDIA A10G (24 GB)', shortName: 'A10G (24 GB)', vramGB: 24, bandwidthGBs: 600, category: 'Data Center', cloudUsdPerHr: 0.75 },
  { id: 'a100-40', name: 'NVIDIA A100 (40 GB)', shortName: 'A100 (40 GB)', vramGB: 40, bandwidthGBs: 1555, category: 'Data Center', cloudUsdPerHr: 1.15 },
  { id: 'l40s-48', name: 'NVIDIA L40S (48 GB)', shortName: 'L40S (48 GB)', vramGB: 48, bandwidthGBs: 864, category: 'Data Center', cloudUsdPerHr: 1.10 },
  { id: 'a100-80', name: 'NVIDIA A100 (80 GB)', shortName: 'A100 (80 GB)', vramGB: 80, bandwidthGBs: 2039, category: 'Data Center', cloudUsdPerHr: 1.65 },
  { id: 'h100-80', name: 'NVIDIA H100 (80 GB)', shortName: 'H100 (80 GB)', vramGB: 80, bandwidthGBs: 3350, category: 'Data Center', cloudUsdPerHr: 2.65 },
  { id: 'h200-141', name: 'NVIDIA H200 (141 GB)', shortName: 'H200 (141 GB)', vramGB: 141, bandwidthGBs: 4800, category: 'Data Center', cloudUsdPerHr: 3.60 },
  { id: 'b200-192', name: 'NVIDIA B200 (192 GB)', shortName: 'B200 (192 GB)', vramGB: 192, bandwidthGBs: 8000, category: 'Data Center', cloudUsdPerHr: 5.50 },
  { id: 'b300-288', name: 'NVIDIA B300 (288 GB)', shortName: 'B300 (288 GB)', vramGB: 288, bandwidthGBs: 8000, category: 'Data Center', cloudUsdPerHr: 7.25 },
  { id: 'mi300x-192', name: 'AMD MI300X (192 GB)', shortName: 'MI300X (192 GB)', vramGB: 192, bandwidthGBs: 5300, category: 'Data Center', cloudUsdPerHr: 2.80 },
  { id: 'mi325x-256', name: 'AMD MI325X (256 GB)', shortName: 'MI325X (256 GB)', vramGB: 256, bandwidthGBs: 6000, category: 'Data Center', cloudUsdPerHr: 3.50 },
  { id: 'mi355x-288', name: 'AMD MI355X (288 GB)', shortName: 'MI355X (288 GB)', vramGB: 288, bandwidthGBs: 8000, category: 'Data Center', cloudUsdPerHr: 4.80 },
] as const;

export const CONTEXT_STEPS: readonly number[] = [
  512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
];

export const GPU_COUNTS: readonly (1 | 2 | 4 | 8 | 16 | 32 | 64)[] = [1, 2, 4, 8, 16, 32, 64];
export const BATCH_OPTIONS: readonly number[] = [1, 2, 4, 8, 16, 32, 64, 128, 256];

export const DEFAULT_CUSTOM_MODEL: CustomModelSpec = {
  name: 'Custom 14B',
  totalParamsB: 14,
  activeParamsB: 14,
  layers: 40,
  hiddenDim: 5120,
  numHeads: 40,
  numKvHeads: 8,
  headDim: 128,
  attentionType: 'gqa',
};

export const DEFAULT_CUSTOM_GPU: CustomGpuSpec = {
  name: 'Mixed Rig (3090 + 3060)',
  vramGB: 36,
  bandwidthGBs: 650,
  isUnified: false,
};

export const DEFAULT_CALCULATOR_STATE: CalculatorState = {
  modelId: 'llama-3.1-8b',
  customModel: DEFAULT_CUSTOM_MODEL,
  quantId: 'fp16',
  kvPrecisionId: 'fp16',
  contextLength: 16384,
  batchSize: 1,
  mode: 'inference',
  runtime: 'llamacpp',
  gpuMemUtil: 0.9,
  prefixCacheShare: 0,
  loraRank: 16,
  loraTargets: 'all_linear',
  optimizer: 'adamw_fp32',
  sharding: 'zero2',
  gradCheckpointing: true,
  gpuId: 'rtx-4090-24',
  customGpu: DEFAULT_CUSTOM_GPU,
  gpuCount: 1,
  unifiedOverride: false,
  offloadLayers: 0,
};

export interface QuickScenario {
  readonly id: string;
  readonly label: string;
  readonly caption: string;
  readonly state: Partial<CalculatorState>;
}

// Exactly 5 concise setups so they sit cleanly on one single row on desktop
export const QUICK_SCENARIOS: readonly QuickScenario[] = [
  {
    id: 'rtx-4090-8b',
    label: 'RTX 4090 · 8B FP16',
    caption: 'Fits comfortably with visible MHA vs GQA context cliff',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'fp16',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      mode: 'inference',
      runtime: 'llamacpp',
      gpuId: 'rtx-4090-24',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: '8gb-local',
    label: '8 GB · Local Q4_K_M',
    caption: 'Llama 3.1 8B tuned for an 8 GB RTX 4060',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp8',
      contextLength: 8192,
      batchSize: 1,
      mode: 'inference',
      runtime: 'llamacpp',
      gpuId: 'rtx-4060-8',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'oom-70b-demo',
    label: '70B OOM -> Fix',
    caption: 'Trigger overflow on 24 GB and test 1-click Make It Fit fixes',
    state: {
      modelId: 'llama-3.3-70b',
      quantId: 'q6_k',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      mode: 'inference',
      runtime: 'llamacpp',
      gpuId: 'rtx-4090-24',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'spark-gpt-oss',
    label: 'DGX Spark · gpt-oss 120B',
    caption: 'Native MXFP4 120B MoE on 128 GB unified DGX Spark',
    state: {
      modelId: 'gpt-oss-120b',
      quantId: 'nvfp4',
      kvPrecisionId: 'fp16',
      contextLength: 32768,
      batchSize: 1,
      mode: 'inference',
      runtime: 'vllm',
      gpuId: 'dgx-spark-128',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'qlora-12gb',
    label: 'QLoRA · 12 GB',
    caption: 'Fine-tune Llama 8B at 2K seq length on RTX 3060 12 GB',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp16',
      contextLength: 2048,
      batchSize: 1,
      mode: 'qlora',
      loraRank: 16,
      loraTargets: 'all_linear',
      optimizer: 'adamw_8bit',
      sharding: 'none',
      gradCheckpointing: true,
      gpuId: 'rtx-3060-12',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
];

export function formatContextLabel(tokens: number): string {
  if (tokens >= 1048576) {
    const m = tokens / 1048576;
    return Number.isInteger(m) ? `${m}M` : `${m.toFixed(1)}M`;
  }
  if (tokens >= 1024) {
    const k = tokens / 1024;
    return Number.isInteger(k) ? `${k}K` : `${k.toFixed(1)}K`;
  }
  return String(tokens);
}

export function getQuantFormat(id: QuantId): QuantFormat {
  return QUANT_FORMATS.find((q) => q.id === id) ?? QUANT_FORMATS[8];
}

export function getKvPrecision(id: KvPrecisionId): KvPrecisionFormat {
  return KV_PRECISIONS.find((k) => k.id === id) ?? KV_PRECISIONS[0];
}

export function getGpuPreset(id: string, customGpu?: CustomGpuSpec): GpuPreset {
  if (id === 'custom' && customGpu) {
    const vram = Math.max(2, Math.min(4096, customGpu.vramGB));
    const bw = Math.max(50, Math.min(20000, customGpu.bandwidthGBs));
    return {
      id: 'custom',
      name: `${customGpu.name.trim() || 'Custom GPU'} (${round1(vram)} GB)`,
      shortName: customGpu.name.trim() || `Custom (${round1(vram)} GB)`,
      vramGB: round1(vram),
      bandwidthGBs: Math.round(bw),
      category: customGpu.isUnified ? 'Unified Memory' : 'Consumer GPU',
      isUnified: customGpu.isUnified,
      defaultUsableRatio: customGpu.isUnified ? 0.78 : 1,
      maxUsableRatio: customGpu.isUnified ? 0.88 : 1,
    };
  }
  return GPU_PRESETS.find((g) => g.id === id) ?? GPU_PRESETS[11];
}

export function resolveModel(modelId: string, custom: CustomModelSpec): ModelPreset {
  if (modelId !== 'custom') {
    const found = MODEL_PRESETS.find((m) => m.id === modelId);
    if (found) return found;
  }

  const totalParamsB = Math.max(0.1, Math.min(2000, custom.totalParamsB));
  const activeParamsB = Math.max(0.1, Math.min(totalParamsB, custom.activeParamsB));
  const layers = Math.max(4, Math.min(256, Math.round(custom.layers)));
  const hiddenDim = Math.max(512, Math.min(32768, Math.round(custom.hiddenDim)));
  const numHeads = Math.max(1, Math.min(256, Math.round(custom.numHeads || hiddenDim / 128)));
  const headDim = Math.max(32, Math.min(512, Math.round(custom.headDim || hiddenDim / numHeads)));

  let numKvHeads = Math.max(1, Math.min(numHeads, Math.round(custom.numKvHeads || 8)));
  if (custom.attentionType === 'mha') numKvHeads = numHeads;
  if (custom.attentionType === 'mqa') numKvHeads = 1;

  const mlaLatentDim =
    custom.attentionType === 'mla'
      ? custom.mlaLatentDim ?? Math.max(256, Math.min(768, Math.round((hiddenDim * 0.08) / 64) * 64 + 64))
      : undefined;

  const isMoE = activeParamsB < totalParamsB * 0.95;
  const swaPart =
    custom.swaLocalRatio && custom.swaWindow
      ? ` · SWA ${Math.round(custom.swaLocalRatio * 100)}% @ ${formatContextLabel(custom.swaWindow)}`
      : '';

  const label = custom.name.trim() || `Custom ${round1(totalParamsB)}B`;

  return {
    id: 'custom',
    name: label,
    shortName: label.length > 26 ? `${label.slice(0, 24)}...` : label,
    family: 'Custom / Hugging Face',
    hfRepoId: custom.hfRepoId,
    totalParamsB: round2(totalParamsB),
    activeParamsB: round2(activeParamsB),
    isMoE,
    layers,
    hiddenDim,
    numHeads,
    numKvHeads,
    headDim,
    attentionType: custom.attentionType,
    mlaLatentDim,
    swaLocalRatio: custom.swaLocalRatio,
    swaWindow: custom.swaWindow,
    defaultContext: 16384,
    maxContext: 1048576,
    architectureNote: `${isMoE ? `MoE ${round1(activeParamsB)}B active` : 'Dense'} · ${layers}L · ${numHeads}Q/${numKvHeads}KV (d=${headDim}) · ${custom.attentionType.toUpperCase()}${swaPart}`,
  };
}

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
  const gqaKvHeads =
    model.attentionType === 'gqa'
      ? model.numKvHeads
      : Math.max(2, Math.min(8, Math.round(model.numHeads / 8)));
  return 2 * gqaKvHeads * model.headDim;
}

/**
 * Computes KV cache in GiB, accounting for:
 * - Attention compression (MHA / GQA / MQA / MLA)
 * - Sliding Window Attention (Gemma 3/4, Llama 4, gpt-oss local layers capped at swaWindow)
 * - Prefix caching share across concurrent requests (vLLM / SGLang when batch > 1)
 */
export function computeKvCacheGB(
  model: ModelPreset,
  contextLength: number,
  batchSize: number,
  kvPrecisionId: KvPrecisionId,
  overrideAttention?: AttentionType,
  prefixCacheShare = 0,
  ignoreSwa = false,
): number {
  const kvFormat = getKvPrecision(kvPrecisionId);
  const elemsPerTokLayer = kvElementsPerTokenPerLayer(model, overrideAttention);

  // Prefix caching shares the common prompt prefix across batch > 1 requests
  const effectiveBatch =
    batchSize > 1 && prefixCacheShare > 0
      ? 1 + (batchSize - 1) * (1 - Math.max(0, Math.min(0.85, prefixCacheShare)))
      : batchSize;

  let totalLayerTokens = model.layers * contextLength;
  if (!ignoreSwa && model.swaLocalRatio && model.swaWindow && model.swaLocalRatio > 0) {
    const localLayers = Math.round(model.layers * model.swaLocalRatio);
    const globalLayers = Math.max(1, model.layers - localLayers);
    const cappedLocalCtx = Math.min(contextLength, model.swaWindow);
    totalLayerTokens = globalLayers * contextLength + localLayers * cappedLocalCtx;
  }

  const bytes = totalLayerTokens * elemsPerTokLayer * kvFormat.bytesPerElement * effectiveBatch;
  return bytes / GIB;
}

function estimateInferenceRuntimeGB(
  model: ModelPreset,
  contextLength: number,
  batchSize: number,
  gpuCount: number,
  runtime: RuntimeEngine,
  isUnified: boolean,
): number {
  const isServing = runtime === 'vllm' || runtime === 'sglang' || runtime === 'trtllm';
  // Serving engines reserve extra CUDA graph + paged attention metadata buffers
  const baseContextPerGpu = isUnified ? 0.35 : isServing ? 0.85 : 0.45;
  const baseContextGB = baseContextPerGpu * Math.min(gpuCount, 4);
  const effectiveChunk = Math.min(contextLength, 8192);
  const effectiveBatchForScratch = Math.min(batchSize, 16);
  const computeScratchGB =
    ((effectiveBatchForScratch * effectiveChunk * model.hiddenDim * 4 * 2) / GIB) * 0.32 +
    model.layers * (isServing ? 0.012 : 0.008);
  return baseContextGB + computeScratchGB;
}

function estimateTrainingMemory(
  model: ModelPreset,
  mode: 'lora' | 'qlora' | 'full_ft',
  loraRank: 8 | 16 | 32 | 64,
  loraTargets: LoraTargets,
  optimizer: OptimizerType,
  sharding: ShardingStrategy,
  contextLength: number,
  batchSize: number,
  gpuCount: number,
  gradCheckpointing: boolean,
  isUnified: boolean,
): {
  baseWeightsGB: number;
  effectiveBpw: number;
  effectiveLabel: string;
  gradientsGB: number;
  optimizerGB: number;
  activationsAndRuntimeGB: number;
  trainableParamsM: number;
} {
  const effectiveBpw = mode === 'qlora' ? 4.5 : 16.0;
  const effectiveLabel =
    mode === 'qlora'
      ? 'NF4 4-bit (~4.5 bpw)'
      : mode === 'full_ft'
        ? 'BF16 Mixed Precision'
        : 'BF16 (16-bit Base)';

  const rawBaseWeightsGB = (model.totalParamsB * 1e9 * (effectiveBpw / 8)) / GIB;

  // Trainable parameter count
  let trainableParams = 0;
  if (mode === 'full_ft') {
    trainableParams = model.totalParamsB * 1e9;
  } else {
    // Attention-only (Q/K/V/O) vs All-Linear (Q/K/V/O + Gate/Up/Down MLP)
    const projMultiplier = loraTargets === 'attention_only' ? 4.0 : 10.15;
    trainableParams = model.layers * projMultiplier * 2 * loraRank * model.hiddenDim;
  }
  const trainableParamsM = trainableParams / 1e6;

  // Gradient bytes per trainable param (BF16 = 2 bytes) + LoRA adapter weights
  const rawGradsGB =
    ((trainableParams * (mode === 'full_ft' ? 2 : 4)) / GIB); // includes BF16 LoRA adapter copy for LoRA/QLoRA

  // Optimizer states bytes per trainable param:
  // AdamW FP32 (master FP32 + m + v) = 12 bytes; 8-bit AdamW = 6 bytes; SGD+Momentum = 4 bytes
  const optBytesPerParam =
    optimizer === 'adamw_fp32' ? 12 : optimizer === 'adamw_8bit' ? 6 : 4;
  const rawOptGB = (trainableParams * optBytesPerParam) / GIB;

  // ZeRO / FSDP sharding across gpuCount:
  // Note: total cluster VRAM capacity = gpuCount * singleGpuVram, so non-sharded items replicate
  // across every GPU (x gpuCount), while sharded items stay 1x total across the cluster!
  const weightReplication = sharding === 'zero3' ? 1 : gpuCount;
  const gradOptReplication = sharding === 'none' ? gpuCount : 1;

  const baseWeightsGB = rawBaseWeightsGB * weightReplication;
  const gradientsGB = rawGradsGB * gradOptReplication;
  const optimizerGB = rawOptGB * gradOptReplication;

  // Forward activations per GPU (scaled by gpuCount for total cluster tank, assuming micro-batch per GPU)
  const baseCudaGB = (isUnified ? 0.45 : 0.8) * gpuCount;
  const layerFactor = gradCheckpointing ? Math.sqrt(model.layers) * 1.15 : model.layers;
  const perGpuActivationsGB =
    (layerFactor * batchSize * contextLength * model.hiddenDim * 10 * 2) / GIB;
  const activationsAndRuntimeGB = baseCudaGB + perGpuActivationsGB * gpuCount;

  return {
    baseWeightsGB,
    effectiveBpw,
    effectiveLabel,
    gradientsGB,
    optimizerGB,
    activationsAndRuntimeGB,
    trainableParamsM,
  };
}

/**
 * Estimates single-stream autoregressive decode speed (tok/s):
 * - Memory-bandwidth bound read of active weights + KV cache
 * - Realistic per-layer kernel launch & MoE router dispatch overhead floor so tiny-active
 *   MoE models don't show inflated 300+ tok/s numbers on consumer cards
 * - Appropriate multi-chip interconnect scaling (NVLink/PCIe vs Apple Thunderbolt/RDMA)
 */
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

  // Apple Silicon / LAN clusters over Thunderbolt/RDMA scale far below NVLink tensor parallelism
  const perExtraGpuScale = gpu.isAppleSilicon ? 0.35 : gpu.isUnified ? 0.48 : 0.72;
  const multiGpuFactor = gpuCount === 1 ? 1 : 1 + (gpuCount - 1) * perExtraGpuScale;
  const effectiveGpuBW = gpu.bandwidthGBs * 0.78 * multiGpuFactor;

  const gpuReadSeconds = (gpuActiveGB + kvCacheGB) / effectiveGpuBW;
  const cpuReadSeconds = cpuActiveGB > 0 ? cpuActiveGB / CPU_DDR_BANDWIDTH_GBS : 0;

  // Kernel launch + MoE router dispatch latency floor per token
  const perLayerOverheadMs = model.isMoE && !useDenseActive ? 0.042 : 0.016;
  const syncOverheadMs = gpuCount > 1 ? (gpu.isAppleSilicon ? 3.5 : 0.35) * Math.log2(gpuCount) : 0;
  const overheadSeconds = (model.layers * perLayerOverheadMs + syncOverheadMs) / 1000;

  const totalSecondsPerTok = Math.max(0.001, gpuReadSeconds + cpuReadSeconds + overheadSeconds);
  return 1 / totalSecondsPerTok;
}

function getUsableGpuCapacityGB(
  gpu: GpuPreset,
  gpuCount: number,
  unifiedOverride: boolean,
  mode: CalculatorMode,
  runtime: RuntimeEngine,
  gpuMemUtil: number,
): { rawGB: number; usableGB: number; ratio: number } {
  const rawGB = gpu.vramGB * gpuCount;
  let ratio = 1;
  if (gpu.isUnified) {
    ratio = unifiedOverride
      ? (gpu.maxUsableRatio ?? 0.88)
      : (gpu.defaultUsableRatio ?? 0.75);
  } else if (mode === 'inference' && (runtime === 'vllm' || runtime === 'sglang' || runtime === 'trtllm')) {
    ratio = Math.max(0.7, Math.min(0.98, gpuMemUtil));
  }
  return {
    rawGB: round1(rawGB),
    usableGB: round1(rawGB * ratio),
    ratio,
  };
}

function solveMaxContextForCapacity(
  model: ModelPreset,
  gpuCapacityGB: number,
  fixedMemoryGB: number,
  batchSize: number,
  kvPrecisionId: KvPrecisionId,
  mode: CalculatorMode,
  gradCheckpointing: boolean,
  gpuCount: number,
  prefixCacheShare: number,
  overrideAttention?: AttentionType,
): number {
  const availableGB = gpuCapacityGB - fixedMemoryGB;
  if (availableGB <= 0.05) return 0;

  if (mode === 'inference') {
    // Binary search smoothly handles non-linear SWA curves (flat local layers + linear global layers)
    let lo = 0;
    let hi = 1048576;
    const atMax = computeKvCacheGB(model, hi, batchSize, kvPrecisionId, overrideAttention, prefixCacheShare);
    if (atMax <= availableGB) return hi;

    for (let i = 0; i < 22; i++) {
      const mid = Math.floor((lo + hi) / 2);
      const kv = computeKvCacheGB(model, mid, batchSize, kvPrecisionId, overrideAttention, prefixCacheShare);
      if (kv <= availableGB) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  const layerFactor = gradCheckpointing ? Math.sqrt(model.layers) * 1.15 : model.layers;
  const actPerTokenGB = (layerFactor * batchSize * model.hiddenDim * 10 * 2 * gpuCount) / GIB;
  if (actPerTokenGB <= 0) return 0;
  return Math.min(262144, Math.max(0, Math.floor(availableGB / actPerTokenGB)));
}

function buildRunCommand(
  state: CalculatorState,
  model: ModelPreset,
  offloadLayers: number,
): { label: string; command: string } {
  const repo = model.hfRepoId ?? `<org/${model.id}>`;
  const ollamaTag = model.ollamaTag ?? model.id;

  if (state.mode !== 'inference') {
    const method = state.mode === 'full_ft' ? 'full' : state.mode;
    const dsFlag =
      state.sharding === 'zero3'
        ? ' --deepspeed ds_z3_config.json'
        : state.sharding === 'zero2'
          ? ' --deepspeed ds_z2_config.json'
          : '';
    const ckptFlag = state.gradCheckpointing ? ' --gradient_checkpointing' : '';
    const loraFlag =
      state.mode !== 'full_ft'
        ? ` --lora_r ${state.loraRank} --lora_target ${state.loraTargets === 'all_linear' ? 'all-linear' : 'q_proj,k_proj,v_proj,o_proj'}`
        : '';
    return {
      label: `Training CLI (${method.toUpperCase()})`,
      command: `accelerate launch --num_processes ${state.gpuCount} train.py --model ${repo} --mode ${method} --seq_len ${state.contextLength} --batch_size ${state.batchSize} --optim ${state.optimizer}${loraFlag}${ckptFlag}${dsFlag}`,
    };
  }

  if (state.runtime === 'ollama') {
    return {
      label: 'Ollama Command',
      command: `OLLAMA_NUM_CTX=${state.contextLength} ollama run ${ollamaTag}`,
    };
  }

  if (state.runtime === 'vllm') {
    const quantFlag =
      state.quantId === 'fp8'
        ? ' --quantization fp8'
        : state.quantId === 'awq'
          ? ' --quantization awq'
          : state.quantId === 'nvfp4'
            ? ' --quantization fp4'
            : '';
    const kvFlag = state.kvPrecisionId === 'fp8' ? ' --kv-cache-dtype fp8' : '';
    const prefixFlag = state.prefixCacheShare > 0 ? ' --enable-prefix-caching' : '';
    return {
      label: 'vLLM Serve Command',
      command: `vllm serve ${repo} --tensor-parallel-size ${state.gpuCount} --max-model-len ${state.contextLength} --gpu-memory-utilization ${state.gpuMemUtil.toFixed(2)}${quantFlag}${kvFlag}${prefixFlag}`,
    };
  }

  if (state.runtime === 'sglang') {
    const quantFlag = state.quantId === 'fp8' ? ' --quantization fp8' : '';
    return {
      label: 'SGLang Launch Command',
      command: `python3 -m sglang.launch_server --model-path ${repo} --tp ${state.gpuCount} --context-length ${state.contextLength} --mem-fraction-static ${state.gpuMemUtil.toFixed(2)}${quantFlag}`,
    };
  }

  if (state.runtime === 'trtllm') {
    return {
      label: 'TensorRT-LLM Serve Command',
      command: `trtllm-serve ${repo} --tp_size ${state.gpuCount} --max_seq_len ${state.contextLength} --kv_cache_free_gpu_memory_fraction ${state.gpuMemUtil.toFixed(2)}`,
    };
  }

  // Default: llama.cpp
  const gpuLayers = Math.max(0, model.layers - offloadLayers);
  const nglFlag = offloadLayers === 0 ? '999' : String(gpuLayers);
  const kvMap: Record<KvPrecisionId, string> = {
    fp16: 'f16',
    fp8: 'q8_0',
    q8: 'q8_0',
    q4: 'q4_0',
  };
  const kvFlag =
    state.kvPrecisionId !== 'fp16'
      ? ` -ctk ${kvMap[state.kvPrecisionId]} -ctv ${kvMap[state.kvPrecisionId]}`
      : '';
  const quantTag = state.quantId.toUpperCase();
  return {
    label: 'llama.cpp CLI Command',
    command: `llama-cli -hf ${repo}:${quantTag} -ngl ${nglFlag} -c ${state.contextLength}${kvFlag} -fa on`,
  };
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
    totalVramGB: number;
    usableGpuCapacityGB: number;
    overflowGB: number;
    maxSafeContextTokens: number;
  },
): SmartFixAction[] {
  if (breakdown.overflowGB <= 0) return [];

  const fixes: SmartFixAction[] = [];

  // Unified memory override fix if applicable
  if (gpu.isUnified && !state.unifiedOverride && gpu.maxUsableRatio && gpu.defaultUsableRatio) {
    const extraGB = gpu.vramGB * state.gpuCount * (gpu.maxUsableRatio - gpu.defaultUsableRatio);
    if (extraGB >= 1) {
      fixes.push({
        id: 'unified-override',
        label: `Raise unified GPU pool (+${round1(extraGB)} GB)`,
        savingsGB: round1(extraGB),
        detail: gpu.isAppleSilicon
          ? 'Raises macOS wired GPU limit via sysctl iogpu.wired_limit_mb'
          : 'Allocates higher GPU memory share in BIOS / OS settings',
        patch: { unifiedOverride: true },
      });
    }
  }

  if (state.mode === 'inference') {
    const quantOrder: QuantId[] = ['fp8', 'q8_0', 'q6_k', 'q5_k_m', 'q4_k_m', 'nvfp4', 'q3_k_m', 'q2_k'];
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
      if (qId === 'q4_k_m' && savedGB > 0.5) q4Fallback = { q, savedGB };
      if (breakdown.totalVramGB - savedGB <= breakdown.usableGpuCapacityGB && !bestFittingQuant) {
        bestFittingQuant = { q, savedGB };
      }
    }

    const chosenQuant = bestFittingQuant ?? q4Fallback;
    if (chosenQuant) {
      fixes.push({
        id: `quant-${chosenQuant.q.id}`,
        label: `Switch to ${chosenQuant.q.shortLabel} (-${round1(chosenQuant.savedGB)} GB)`,
        savingsGB: round1(chosenQuant.savedGB),
        detail: bestFittingQuant ? 'Fits cleanly in VRAM' : 'Cuts weight footprint sharply',
        patch: { quantId: chosenQuant.q.id },
      });
    }

    if (state.kvPrecisionId === 'fp16' && breakdown.kvCacheGB >= 0.8) {
      const targetKv: KvPrecisionId =
        breakdown.kvCacheGB * 0.5 >= breakdown.overflowGB ? 'fp8' : 'q4';
      const newKvGB = computeKvCacheGB(
        model,
        state.contextLength,
        state.batchSize,
        targetKv,
        undefined,
        state.prefixCacheShare,
      );
      const savedGB = breakdown.kvCacheGB - newKvGB;
      if (savedGB >= 0.4) {
        fixes.push({
          id: `kv-${targetKv}`,
          label: `Quantize KV to ${targetKv.toUpperCase()} (-${round1(savedGB)} GB)`,
          savingsGB: round1(savedGB),
          detail: 'Compresses cached attention Keys & Values',
          patch: { kvPrecisionId: targetKv },
        });
      }
    }

    if (
      breakdown.maxSafeContextTokens >= 1024 &&
      breakdown.maxSafeContextTokens < state.contextLength
    ) {
      const safeStep =
        [...CONTEXT_STEPS].reverse().find((c) => c <= breakdown.maxSafeContextTokens) ??
        Math.floor(breakdown.maxSafeContextTokens / 512) * 512;
      if (safeStep >= 512 && safeStep < state.contextLength) {
        const newKvGB = computeKvCacheGB(
          model,
          safeStep,
          state.batchSize,
          state.kvPrecisionId,
          undefined,
          state.prefixCacheShare,
        );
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

    const nextCount = GPU_COUNTS.find(
      (n) =>
        n > state.gpuCount &&
        (!gpu.isAppleSilicon || n <= 4) &&
        getUsableGpuCapacityGB(gpu, n, state.unifiedOverride, state.mode, state.runtime, state.gpuMemUtil).usableGB >=
          breakdown.totalVramGB + 0.5,
    );
    if (nextCount) {
      const nextCap = getUsableGpuCapacityGB(
        gpu,
        nextCount,
        state.unifiedOverride,
        state.mode,
        state.runtime,
        state.gpuMemUtil,
      ).usableGB;
      fixes.push({
        id: `gpus-${nextCount}`,
        label: `Use ${nextCount}x ${gpu.shortName} (${nextCap} GB)`,
        savingsGB: round1(nextCap - breakdown.usableGpuCapacityGB),
        detail: gpu.isAppleSilicon
          ? 'RDMA / Thunderbolt cluster'
          : 'Tensor-parallel split across multiple GPUs',
        patch: { gpuCount: nextCount, offloadLayers: 0 },
      });
    }

    const weightPerLayerGB = breakdown.totalWeightsGB / model.layers;
    if (weightPerLayerGB > 0.01 && (state.runtime === 'llamacpp' || state.runtime === 'ollama')) {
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
    // Training modes (LoRA / QLoRA / Full FT)
    if (state.mode === 'full_ft') {
      fixes.push({
        id: 'switch-qlora-from-full',
        label: 'Switch to QLoRA 4-bit',
        savingsGB: round1(breakdown.totalVramGB * 0.7),
        detail: 'Freezes base model in 4-bit NF4 and trains tiny adapters',
        patch: { mode: 'qlora', optimizer: 'adamw_8bit' },
      });
    } else if (state.mode === 'lora') {
      const nf4WeightsGB = (model.totalParamsB * 1e9 * (4.5 / 8)) / GIB;
      const savedGB = Math.max(1, breakdown.totalWeightsGB - nf4WeightsGB);
      fixes.push({
        id: 'switch-qlora',
        label: `Switch to QLoRA 4-bit (-${round1(savedGB)} GB)`,
        savingsGB: round1(savedGB),
        detail: 'Quantizes frozen base weights to 4-bit NF4',
        patch: { mode: 'qlora', optimizer: 'adamw_8bit' },
      });
    }

    if (!state.gradCheckpointing) {
      const withCkpt = estimateTrainingMemory(
        model,
        state.mode,
        state.loraRank,
        state.loraTargets,
        state.optimizer,
        state.sharding,
        state.contextLength,
        state.batchSize,
        state.gpuCount,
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

    if (state.gpuCount > 1 && state.sharding !== 'zero3') {
      fixes.push({
        id: 'enable-zero3',
        label: 'Enable ZeRO-3 / FSDP Sharding',
        savingsGB: round1(breakdown.totalWeightsGB * 0.5),
        detail: 'Shards weights, gradients, and optimizer states across all GPUs',
        patch: { sharding: 'zero3' },
      });
    }

    if (state.optimizer === 'adamw_fp32') {
      fixes.push({
        id: 'opt-8bit',
        label: 'Use 8-bit AdamW Optimizer',
        savingsGB: round1((model.totalParamsB * 6) / 2),
        detail: 'Cuts optimizer state memory in half',
        patch: { optimizer: 'adamw_8bit' },
      });
    }

    if (state.contextLength > 1024) {
      const shorterCtx = state.contextLength >= 8192 ? 4096 : state.contextLength >= 4096 ? 2048 : 1024;
      fixes.push({
        id: `train-ctx-${shorterCtx}`,
        label: `Use ${formatContextLabel(shorterCtx)} seq length`,
        savingsGB: round1(breakdown.activationsAndRuntimeGB * 0.45),
        detail: 'Trims activation buffer size per micro-batch',
        patch: { contextLength: shorterCtx },
      });
    }

    const nextCount = GPU_COUNTS.find(
      (n) =>
        n > state.gpuCount &&
        getUsableGpuCapacityGB(gpu, n, state.unifiedOverride, state.mode, state.runtime, state.gpuMemUtil).usableGB >=
          breakdown.totalVramGB * 0.65,
    );
    if (nextCount) {
      fixes.push({
        id: `gpus-${nextCount}`,
        label: `Scale to ${nextCount}x ${gpu.shortName} + ZeRO-3`,
        savingsGB: round1(gpu.vramGB * (nextCount - state.gpuCount)),
        detail: 'Distribute training across multiple GPUs with FSDP/ZeRO-3',
        patch: { gpuCount: nextCount, sharding: 'zero3' },
      });
    }
  }

  return fixes.slice(0, 4);
}

export function calculateVramBreakdown(state: CalculatorState): VramBreakdown {
  const model = resolveModel(state.modelId, state.customModel);
  const gpu = getGpuPreset(state.gpuId, state.customGpu);
  const cap = getUsableGpuCapacityGB(
    gpu,
    state.gpuCount,
    state.unifiedOverride,
    state.mode,
    state.runtime,
    state.gpuMemUtil,
  );
  const canOffload =
    state.mode === 'inference' && (state.runtime === 'llamacpp' || state.runtime === 'ollama');
  const clampedOffload = canOffload ? Math.max(0, Math.min(model.layers, state.offloadLayers)) : 0;

  let effectiveQuantLabel = '';
  let effectiveBpw = 16;
  let totalWeightsGB = 0;
  let gpuWeightsGB = 0;
  let ramOffloadGB = 0;
  let kvCacheGB = 0;
  let gradientsGB = 0;
  let optimizerGB = 0;
  let activationsAndRuntimeGB = 0;
  let trainableParamsM = 0;
  let estimatedTokPerSec: number | null = null;
  let denseComparisonTokPerSec: number | null = null;
  let swaSavedPct = 0;

  if (state.mode === 'inference') {
    const quant = getQuantFormat(state.quantId);
    effectiveQuantLabel = quant.shortLabel;
    effectiveBpw = quant.bpw;
    totalWeightsGB = (model.totalParamsB * 1e9 * (quant.bpw / 8)) / GIB;
    const offloadRatio = clampedOffload / model.layers;
    ramOffloadGB = totalWeightsGB * offloadRatio;
    gpuWeightsGB = totalWeightsGB - ramOffloadGB;

    const effectivePrefixShare =
      state.runtime === 'vllm' || state.runtime === 'sglang' ? state.prefixCacheShare : 0;
    kvCacheGB = computeKvCacheGB(
      model,
      state.contextLength,
      state.batchSize,
      state.kvPrecisionId,
      undefined,
      effectivePrefixShare,
    );

    if (model.swaLocalRatio && model.swaWindow && state.contextLength > model.swaWindow) {
      const noSwaKv = computeKvCacheGB(
        model,
        state.contextLength,
        state.batchSize,
        state.kvPrecisionId,
        undefined,
        effectivePrefixShare,
        true,
      );
      if (noSwaKv > 0) {
        swaSavedPct = Math.round(((noSwaKv - kvCacheGB) / noSwaKv) * 100);
      }
    }

    activationsAndRuntimeGB = estimateInferenceRuntimeGB(
      model,
      state.contextLength,
      state.batchSize,
      state.gpuCount,
      state.runtime,
      Boolean(gpu.isUnified),
    );

    estimatedTokPerSec = round1(
      estimateDecodeTokPerSec(
        model,
        quant.bpw,
        kvCacheGB,
        gpu,
        state.gpuCount,
        clampedOffload,
        false,
      ),
    );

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
      state.loraTargets,
      state.optimizer,
      state.sharding,
      state.contextLength,
      state.batchSize,
      state.gpuCount,
      state.gradCheckpointing,
      Boolean(gpu.isUnified),
    );
    effectiveQuantLabel = train.effectiveLabel;
    effectiveBpw = train.effectiveBpw;
    totalWeightsGB = train.baseWeightsGB;
    gpuWeightsGB = train.baseWeightsGB;
    gradientsGB = train.gradientsGB;
    optimizerGB = train.optimizerGB;
    activationsAndRuntimeGB = train.activationsAndRuntimeGB;
    trainableParamsM = train.trainableParamsM;
  }

  const totalVramGB =
    gpuWeightsGB + kvCacheGB + gradientsGB + optimizerGB + activationsAndRuntimeGB;
  const utilizationPct = (totalVramGB / cap.usableGB) * 100;
  const overflowGB = Math.max(0, totalVramGB - cap.usableGB);
  const headroomGB = Math.max(0, cap.usableGB - totalVramGB);

  const status: FitStatus =
    overflowGB > 0.01 ? 'oom' : utilizationPct >= 86 ? 'tight' : 'fit';

  const fixedMemoryForCliff =
    state.mode === 'inference'
      ? gpuWeightsGB + activationsAndRuntimeGB
      : gpuWeightsGB + gradientsGB + optimizerGB + (gpu.isUnified ? 0.45 : 0.8) * state.gpuCount;

  const effectivePrefixShare =
    state.mode === 'inference' && (state.runtime === 'vllm' || state.runtime === 'sglang')
      ? state.prefixCacheShare
      : 0;

  const maxSafeContextTokens = solveMaxContextForCapacity(
    model,
    cap.usableGB,
    fixedMemoryForCliff,
    state.batchSize,
    state.kvPrecisionId,
    state.mode,
    state.gradCheckpointing,
    state.gpuCount,
    effectivePrefixShare,
  );

  // Average marginal KV rate per 1K tokens at current context
  const kvPer1kTokensGB =
    state.contextLength > 0 ? (kvCacheGB / state.contextLength) * 1024 : 0;

  const smartFixes = buildSmartFixes(state, model, gpu, {
    totalWeightsGB,
    gpuWeightsGB,
    kvCacheGB,
    activationsAndRuntimeGB,
    totalVramGB,
    usableGpuCapacityGB: cap.usableGB,
    overflowGB,
    maxSafeContextTokens,
  });

  const gpuLabel = `${state.gpuCount}x ${gpu.shortName}`;
  const capLabel = gpu.isUnified
    ? `${cap.usableGB} GB usable of ${cap.rawGB} GB unified`
    : `${cap.usableGB} GB`;

  let verdict = '';
  if (status === 'oom') {
    verdict = `Exceeds ${gpuLabel} by +${round1(overflowGB)} GB (${round1(totalVramGB)} GB needed vs ${capLabel}). Pick a 1-click Make It Fit option below.`;
  } else if (state.mode === 'inference') {
    const comfort = status === 'tight' ? 'Fits tightly' : 'Fits comfortably';
    const ctxNote =
      maxSafeContextTokens >= 1048576
        ? '1M+ max context'
        : `room for ~${formatContextLabel(maxSafeContextTokens)} max context`;
    const speedNote = estimatedTokPerSec !== null ? ` at ~${estimatedTokPerSec} tok/s` : '';
    const offloadNote =
      clampedOffload > 0
        ? ` (${clampedOffload} layers in ${round1(ramOffloadGB)} GB system RAM)`
        : '';
    verdict = `${comfort} on ${gpuLabel} (${round1(totalVramGB)} / ${capLabel}) with ${ctxNote}${speedNote}${offloadNote}.`;
  } else {
    const modeLabel =
      state.mode === 'full_ft'
        ? 'Full Fine-Tuning'
        : state.mode === 'qlora'
          ? `QLoRA (r=${state.loraRank})`
          : `LoRA (r=${state.loraRank})`;
    const comfort = status === 'tight' ? 'fits tightly' : 'fits comfortably';
    verdict = `${modeLabel} ${comfort} on ${gpuLabel} (${round1(totalVramGB)} / ${capLabel}), training ${trainableParamsM >= 1000 ? `${round1(trainableParamsM / 1000)}B` : `${round1(trainableParamsM)}M`} params.`;
  }

  const runCmd = buildRunCommand(state, model, clampedOffload);
  const cloudCostPerHr = gpu.cloudUsdPerHr ? round2(gpu.cloudUsdPerHr * state.gpuCount) : null;

  return {
    resolvedModel: model,
    resolvedGpu: gpu,
    effectiveQuantLabel,
    effectiveBpw,
    totalWeightsGB: round2(totalWeightsGB),
    gpuWeightsGB: round2(gpuWeightsGB),
    ramOffloadGB: round2(ramOffloadGB),
    kvCacheGB: round2(kvCacheGB),
    gradientsGB: round2(gradientsGB),
    optimizerGB: round2(optimizerGB),
    activationsAndRuntimeGB: round2(activationsAndRuntimeGB),
    trainableParamsM: round1(trainableParamsM),
    totalVramGB: round2(totalVramGB),
    rawGpuCapacityGB: cap.rawGB,
    usableGpuCapacityGB: cap.usableGB,
    gpuCapacityGB: cap.usableGB,
    utilizationPct: round1(utilizationPct),
    overflowGB: round2(overflowGB),
    headroomGB: round2(headroomGB),
    status,
    isUnifiedSystem: Boolean(gpu.isUnified),
    unifiedUsableRatio: cap.ratio,
    appleMultiChipNote: Boolean(gpu.isAppleSilicon) && state.gpuCount > 1,
    estimatedTokPerSec,
    denseComparisonTokPerSec,
    moeOverheadNote: model.isMoE && state.mode === 'inference',
    maxSafeContextTokens,
    kvPer1kTokensGB: round3(kvPer1kTokensGB),
    swaSavedPct,
    weightPerLayerGB: round3(totalWeightsGB / model.layers),
    cloudCostPerHr,
    smartFixes,
    verdict,
    runCommandLabel: runCmd.label,
    runCommand: runCmd.command,
  };
}

export function buildContextCliffSeries(
  state: CalculatorState,
  breakdown: VramBreakdown,
): ContextCliffSeries {
  const model = breakdown.resolvedModel;
  const gpu = breakdown.resolvedGpu;
  const gpuLimitGB = breakdown.usableGpuCapacityGB;

  // Dynamically expand chart X ceiling up to 256K / 512K / 1M when user selects long context
  const maxChartContext =
    state.contextLength > 524288
      ? 1048576
      : state.contextLength > 262144
        ? 524288
        : state.contextLength > 131072
          ? 262144
          : 131072;

  const sampleContexts =
    maxChartContext === 1048576
      ? [2048, 32768, 65536, 131072, 262144, 524288, 786432, 1048576]
      : maxChartContext === 524288
        ? [2048, 16384, 65536, 131072, 262144, 393216, 524288]
        : maxChartContext === 262144
          ? [2048, 8192, 32768, 65536, 131072, 196608, 262144]
          : [2048, 4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072];

  const weightsFloorGB = round2(
    breakdown.gpuWeightsGB + breakdown.gradientsGB + breakdown.optimizerGB,
  );
  const effectivePrefixShare =
    state.mode === 'inference' && (state.runtime === 'vllm' || state.runtime === 'sglang')
      ? state.prefixCacheShare
      : 0;

  const points: ContextCliffPoint[] = sampleContexts.map((ctx) => {
    if (state.mode === 'inference') {
      const runtimeGB = estimateInferenceRuntimeGB(
        model,
        ctx,
        state.batchSize,
        state.gpuCount,
        state.runtime,
        Boolean(gpu.isUnified),
      );
      const activeKv = computeKvCacheGB(
        model,
        ctx,
        state.batchSize,
        state.kvPrecisionId,
        undefined,
        effectivePrefixShare,
      );
      const mhaKv = computeKvCacheGB(
        model,
        ctx,
        state.batchSize,
        state.kvPrecisionId,
        'mha',
        effectivePrefixShare,
        true,
      );
      const gqaKv = computeKvCacheGB(
        model,
        ctx,
        state.batchSize,
        state.kvPrecisionId,
        'gqa',
        effectivePrefixShare,
        true,
      );
      const mlaKv = computeKvCacheGB(
        model,
        ctx,
        state.batchSize,
        state.kvPrecisionId,
        'mla',
        effectivePrefixShare,
        true,
      );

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

    const trainActive = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      state.loraTargets,
      state.optimizer,
      state.sharding,
      ctx,
      state.batchSize,
      state.gpuCount,
      state.gradCheckpointing,
      Boolean(gpu.isUnified),
    );
    const trainNoCkpt = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      state.loraTargets,
      state.optimizer,
      state.sharding,
      ctx,
      state.batchSize,
      state.gpuCount,
      false,
      Boolean(gpu.isUnified),
    );
    const trainWithCkpt = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      state.loraTargets,
      state.optimizer,
      state.sharding,
      ctx,
      state.batchSize,
      state.gpuCount,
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
      : breakdown.gpuWeightsGB +
        breakdown.gradientsGB +
        breakdown.optimizerGB +
        (gpu.isUnified ? 0.45 : 0.8) * state.gpuCount;

  const activeCliffTokens = solveMaxContextForCapacity(
    model,
    gpuLimitGB,
    fixedBase,
    state.batchSize,
    state.kvPrecisionId,
    state.mode,
    state.gradCheckpointing,
    state.gpuCount,
    effectivePrefixShare,
  );
  const mhaCliffTokens = solveMaxContextForCapacity(
    model,
    gpuLimitGB,
    fixedBase,
    state.batchSize,
    state.kvPrecisionId,
    state.mode,
    false,
    state.gpuCount,
    effectivePrefixShare,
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
    state.gpuCount,
    effectivePrefixShare,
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
    state.gpuCount,
    effectivePrefixShare,
    'mla',
  );

  const maxActiveAtCeiling = points[points.length - 1]?.activeTotalGB ?? gpuLimitGB;
  const rawMaxY = Math.max(gpuLimitGB * 1.35, Math.min(maxActiveAtCeiling * 1.15, gpuLimitGB * 2.5));
  const niceCeiling = rawMaxY <= 20 ? Math.ceil(rawMaxY / 4) * 4 : Math.ceil(rawMaxY / 10) * 10;

  return {
    points,
    maxChartContext,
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
      res.status === 'oom'
        ? Math.max(2, Math.ceil(res.totalVramGB / Math.max(1, res.usableGpuCapacityGB * 0.94)))
        : 1;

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

    const totalHardwareUsd = gpu.priceUsd ? gpu.priceUsd * (res.status === 'oom' ? minGpusNeeded : 1) : null;
    const tokPerSecPer1kUsd =
      tokPerSec !== null && totalHardwareUsd
        ? round1((tokPerSec / totalHardwareUsd) * 1000)
        : null;

    return {
      gpu,
      usableVramGB: res.usableGpuCapacityGB,
      status: res.status,
      utilizationPct: res.utilizationPct,
      estimatedTokPerSec: tokPerSec,
      tokPerSecPer1kUsd,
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
    params.set('name', state.customModel.name);
    params.set('params', String(round2(state.customModel.totalParamsB)));
    params.set('active', String(round2(state.customModel.activeParamsB)));
    params.set('layers', String(state.customModel.layers));
    params.set('hidden', String(state.customModel.hiddenDim));
    params.set('heads', String(state.customModel.numHeads));
    params.set('kvheads', String(state.customModel.numKvHeads));
    params.set('hdim', String(state.customModel.headDim));
    params.set('attn', state.customModel.attentionType);
  }
  params.set('quant', state.quantId);
  params.set('ctx', String(state.contextLength));
  params.set('gpu', state.gpuId);
  if (state.gpuId === 'custom') {
    params.set('gvram', String(round1(state.customGpu.vramGB)));
    params.set('gbw', String(Math.round(state.customGpu.bandwidthGBs)));
    if (state.customGpu.isUnified) params.set('gunified', '1');
  }
  if (state.gpuCount !== 1) params.set('gpus', String(state.gpuCount));
  if (state.unifiedOverride) params.set('uover', '1');
  if (state.mode !== 'inference') {
    params.set('mode', state.mode);
    params.set('optim', state.optimizer);
    params.set('shard', state.sharding);
    if (state.mode !== 'full_ft') {
      params.set('rank', String(state.loraRank));
      if (state.loraTargets !== 'all_linear') params.set('ltarget', state.loraTargets);
    }
    if (!state.gradCheckpointing) params.set('ckpt', '0');
  } else {
    if (state.runtime !== 'llamacpp') params.set('rt', state.runtime);
    if (state.kvPrecisionId !== 'fp16') params.set('kv', state.kvPrecisionId);
    if (state.offloadLayers > 0) params.set('offload', String(state.offloadLayers));
    if (state.prefixCacheShare > 0) params.set('pcache', String(Math.round(state.prefixCacheShare * 100)));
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
  const headsP = Number(params.get('heads'));
  const kvHeadsP = Number(params.get('kvheads'));
  const hdimP = Number(params.get('hdim'));

  const customModel: CustomModelSpec = {
    name: params.get('name') || DEFAULT_CUSTOM_MODEL.name,
    totalParamsB:
      Number.isFinite(totalP) && totalP >= 0.1 && totalP <= 2000
        ? totalP
        : DEFAULT_CUSTOM_MODEL.totalParamsB,
    activeParamsB:
      Number.isFinite(activeP) && activeP >= 0.1 && activeP <= 2000
        ? activeP
        : Number.isFinite(totalP) && totalP >= 0.1
          ? totalP
          : DEFAULT_CUSTOM_MODEL.activeParamsB,
    layers:
      Number.isFinite(layersP) && layersP >= 4 && layersP <= 256
        ? Math.round(layersP)
        : DEFAULT_CUSTOM_MODEL.layers,
    hiddenDim:
      Number.isFinite(hiddenP) && hiddenP >= 512 && hiddenP <= 32768
        ? Math.round(hiddenP)
        : DEFAULT_CUSTOM_MODEL.hiddenDim,
    numHeads:
      Number.isFinite(headsP) && headsP >= 1 && headsP <= 256
        ? Math.round(headsP)
        : DEFAULT_CUSTOM_MODEL.numHeads,
    numKvHeads:
      Number.isFinite(kvHeadsP) && kvHeadsP >= 1 && kvHeadsP <= 256
        ? Math.round(kvHeadsP)
        : DEFAULT_CUSTOM_MODEL.numKvHeads,
    headDim:
      Number.isFinite(hdimP) && hdimP >= 32 && hdimP <= 512
        ? Math.round(hdimP)
        : DEFAULT_CUSTOM_MODEL.headDim,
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
    Number.isFinite(ctxNum) && ctxNum >= 256 && ctxNum <= 2097152
      ? Math.round(ctxNum)
      : DEFAULT_CALCULATOR_STATE.contextLength;

  const batchNum = Number(params.get('batch'));
  const validBatch =
    Number.isFinite(batchNum) && batchNum >= 1 && batchNum <= 512
      ? Math.round(batchNum)
      : DEFAULT_CALCULATOR_STATE.batchSize;

  const modeRaw = params.get('mode');
  const validMode: CalculatorMode =
    modeRaw === 'inference' || modeRaw === 'lora' || modeRaw === 'qlora' || modeRaw === 'full_ft'
      ? modeRaw
      : DEFAULT_CALCULATOR_STATE.mode;

  const rtRaw = params.get('rt') as RuntimeEngine | null;
  const validRt: RuntimeEngine =
    rtRaw && RUNTIME_ENGINES.some((r) => r.id === rtRaw)
      ? rtRaw
      : DEFAULT_CALCULATOR_STATE.runtime;

  const optimRaw = params.get('optim');
  const validOptim: OptimizerType =
    optimRaw === 'adamw_fp32' || optimRaw === 'adamw_8bit' || optimRaw === 'sgd'
      ? optimRaw
      : DEFAULT_CALCULATOR_STATE.optimizer;

  const shardRaw = params.get('shard');
  const validShard: ShardingStrategy =
    shardRaw === 'none' || shardRaw === 'zero2' || shardRaw === 'zero3'
      ? shardRaw
      : DEFAULT_CALCULATOR_STATE.sharding;

  const ltargetRaw = params.get('ltarget');
  const validLtarget: LoraTargets =
    ltargetRaw === 'attention_only' || ltargetRaw === 'all_linear'
      ? ltargetRaw
      : DEFAULT_CALCULATOR_STATE.loraTargets;

  const rankNum = Number(params.get('rank'));
  const validRank: 8 | 16 | 32 | 64 =
    rankNum === 8 || rankNum === 16 || rankNum === 32 || rankNum === 64 ? rankNum : 16;

  const ckptParam = params.get('ckpt');
  const validCkpt = ckptParam === '0' ? false : true;

  const gpuParam = params.get('gpu');
  const validGpu =
    gpuParam === 'custom' || (gpuParam && GPU_PRESETS.some((g) => g.id === gpuParam))
      ? gpuParam
      : DEFAULT_CALCULATOR_STATE.gpuId;

  const gvramNum = Number(params.get('gvram'));
  const gbwNum = Number(params.get('gbw'));
  const customGpu: CustomGpuSpec = {
    name: DEFAULT_CUSTOM_GPU.name,
    vramGB:
      Number.isFinite(gvramNum) && gvramNum >= 2 && gvramNum <= 4096
        ? gvramNum
        : DEFAULT_CUSTOM_GPU.vramGB,
    bandwidthGBs:
      Number.isFinite(gbwNum) && gbwNum >= 50 && gbwNum <= 20000
        ? gbwNum
        : DEFAULT_CUSTOM_GPU.bandwidthGBs,
    isUnified: params.get('gunified') === '1',
  };

  const gpusNum = Number(params.get('gpus'));
  const validGpus = (GPU_COUNTS.find((c) => c === gpusNum) ?? 1) as CalculatorState['gpuCount'];

  const pcacheNum = Number(params.get('pcache'));
  const validPcache =
    Number.isFinite(pcacheNum) && pcacheNum >= 0 && pcacheNum <= 75 ? pcacheNum / 100 : 0;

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
    runtime: validRt,
    gpuMemUtil: DEFAULT_CALCULATOR_STATE.gpuMemUtil,
    prefixCacheShare: validPcache,
    loraRank: validRank,
    loraTargets: validLtarget,
    optimizer: validOptim,
    sharding: validShard,
    gradCheckpointing: validCkpt,
    gpuId: validGpu,
    customGpu,
    gpuCount: validGpus,
    unifiedOverride: params.get('uover') === '1',
    offloadLayers: validOffload,
  };
}
