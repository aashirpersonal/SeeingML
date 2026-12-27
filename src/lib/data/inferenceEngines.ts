// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Audited late-2026 Inference & Serving Engine Capability Registry.
// Pure deterministic metadata module (zero React/DOM imports) shared by both
// /tools/llm-vram-calculator/ and /tools/llm-rig-lab/.

import type { HardwareVendor, OsEnvId } from './hardwareCatalog';

export type InferenceEngineId =
  | 'llamacpp'
  | 'ollama'
  | 'ik_llamacpp'
  | 'strata'
  | 'basalt'
  | 'mlx'
  | 'exllamav3'
  | 'ktransformers'
  | 'vllm'
  | 'sglang'
  | 'trtllm';

export type EngineKind = 'engine' | 'wrapper';

export type QuantFormatFamily =
  | 'fp32'
  | 'fp16'
  | 'fp8'
  | 'nvfp4'
  | 'mxfp4'
  | 'awq'
  | 'gptq'
  | 'gguf'
  | 'iqk'
  | 'exl3'
  | 'mlx_quant';

export type KvCacheMode = 'contiguous' | 'paged' | 'radix' | 'elastic_stream' | 'unified_metal';

export type SpeculativeSupport = {
  readonly supportsMtp: boolean;
  readonly mtpCliPattern?: string;
  readonly maxMtpDraftTokens: number;
  readonly supportsDflash: boolean;
  readonly supportsDflash2: boolean;
  readonly supportsDraftModel: boolean;
};

export interface InferenceEngineSpec {
  readonly id: InferenceEngineId;
  readonly label: string;
  readonly shortLabel: string;
  readonly kind: EngineKind;
  readonly wrapsEngineId?: InferenceEngineId;
  readonly isServing: boolean;
  readonly summary: string;
  readonly supportedVendors: readonly HardwareVendor[];
  readonly supportedOs: readonly OsEnvId[];
  readonly requiresBlackwell?: boolean;
  readonly requiresAppleSilicon?: boolean;
  readonly requiresDiscreteGpu?: boolean;
  readonly requiresX86Avx512OrAmx?: boolean;
  readonly supportedQuantFamilies: readonly QuantFormatFamily[];
  /** Can be evaluated explicitly. Excluded from automatic search until validated. */
  readonly manualOnlyQuantFamilies?: readonly QuantFormatFamily[];
  readonly supportedKvPrecisions: readonly ('fp16' | 'fp8' | 'q8' | 'q4')[];
  readonly kvCacheMode: KvCacheMode;
  readonly kvPagingOverheadPct: number;
  readonly supportsHeterogeneousSameVendor: boolean;
  readonly supportsMixedVendorVulkan: boolean;
  readonly supportsTensorParallel: boolean;
  readonly supportsPipelineLayerSplit: boolean;
  readonly supportsCpuLayerOffload: boolean;
  readonly supportsMoeExpertOffload: boolean;
  readonly supportsDynamicMoeCache: boolean;
  readonly supportsKvRamStreaming: boolean;
  /** The adapter models separate sparse table placement, independent of layer offload. */
  readonly supportsTablePlacement: boolean;
  readonly supportsSsdTableDirectIo: boolean;
  readonly supportsPrefixCache: boolean;
  readonly speculative: SpeculativeSupport;
  // Base decode & prefill kernel efficiency relative to standard CUDA/Metal baseline (1.00).
  // IMPORTANT: Never bake MTP/DFlash gains into base multipliers (speculative decoding is modeled separately!).
  readonly baseDecodeEfficiency: number;
  readonly basePrefillEfficiency: number;
  readonly hybridMoeCpuBonus: number; // Extra CPU/hybrid efficiency for AVX-512/AMX engines (ik_llama.cpp, KTransformers)
  readonly vramRuntimeOverheadGB: number;
  readonly wrapperNote?: string;
  readonly projectUrl: string;
}

export const INFERENCE_ENGINE_CATALOG: readonly InferenceEngineSpec[] = [
  {
    id: 'llamacpp',
    label: 'llama.cpp',
    shortLabel: 'llama.cpp',
    kind: 'engine',
    isServing: false,
    summary:
      'Universal GGUF engine across CUDA, ROCm, Vulkan, Metal, SYCL, and CPU with ClassLRU MoE cache, --n-cpu-moe, --tensor-split, RPC clustering, and Direct I/O sparse tables.',
    supportedVendors: ['nvidia', 'amd', 'intel', 'apple', 'cpu'],
    supportedOs: ['linux_headless', 'linux_desktop', 'windows_wddm', 'macos_metal'],
    // FP4 GGUF profiles are checkpoint-specific. See inference/compatibility.ts.
    supportedQuantFamilies: ['fp16', 'gguf', 'iqk', 'mxfp4', 'nvfp4'],
    manualOnlyQuantFamilies: ['iqk', 'nvfp4'],
    supportedKvPrecisions: ['fp16', 'q8', 'q4'],
    kvCacheMode: 'contiguous',
    kvPagingOverheadPct: 0,
    supportsHeterogeneousSameVendor: true,
    supportsMixedVendorVulkan: true,
    supportsTensorParallel: false,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: true,
    supportsMoeExpertOffload: true,
    supportsDynamicMoeCache: true,
    supportsKvRamStreaming: false,
    supportsTablePlacement: true,
    supportsSsdTableDirectIo: true,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--spec-type draft-mtp --spec-draft-n-max 4',
      maxMtpDraftTokens: 4,
      supportsDflash: true,
      supportsDflash2: true,
      supportsDraftModel: true,
    },
    baseDecodeEfficiency: 1.0,
    basePrefillEfficiency: 0.92,
    hybridMoeCpuBonus: 1.0,
    vramRuntimeOverheadGB: 0.45,
    wrapperNote: 'Also runnable via LM Studio or Ollama on standard single-node builds.',
    projectUrl: 'https://github.com/ggml-org/llama.cpp',
  },
  {
    id: 'ollama',
    label: 'Ollama',
    shortLabel: 'Ollama',
    kind: 'wrapper',
    wrapsEngineId: 'llamacpp',
    isServing: false,
    summary:
      'One-command local runner wrapping llama.cpp with automatic model pulling and OpenAI-compatible API, trading away fine-grained MoE cache, DIO, and custom tensor-split flags.',
    supportedVendors: ['nvidia', 'amd', 'apple', 'cpu'],
    supportedOs: ['linux_headless', 'linux_desktop', 'windows_wddm', 'macos_metal'],
    supportedQuantFamilies: ['fp16', 'gguf'],
    supportedKvPrecisions: ['fp16', 'q8', 'q4'],
    kvCacheMode: 'contiguous',
    kvPagingOverheadPct: 0,
    supportsHeterogeneousSameVendor: true,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: false,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: true,
    supportsMoeExpertOffload: false,
    supportsDynamicMoeCache: false,
    supportsKvRamStreaming: false,
    supportsTablePlacement: false,
    supportsSsdTableDirectIo: false,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: false,
      maxMtpDraftTokens: 0,
      supportsDflash: false,
      supportsDflash2: false,
      supportsDraftModel: false,
    },
    baseDecodeEfficiency: 0.96,
    basePrefillEfficiency: 0.89,
    hybridMoeCpuBonus: 0.95,
    vramRuntimeOverheadGB: 0.55,
    wrapperNote: 'Wrapper around llama.cpp (~4% daemon/API overhead; no manual --tensor-split or --moe-cache-mib).',
    projectUrl: 'https://ollama.com',
  },
  {
    id: 'ik_llamacpp',
    label: 'ik_llama.cpp',
    shortLabel: 'ik_llama.cpp',
    kind: 'engine',
    isServing: false,
    summary:
      'High-efficiency llama.cpp fork with IQK/KT/KS quants, FlashMLA, fused AVX-512/AMX CPU repacking, and fine-grained -ot tensor overrides for hybrid CPU+GPU MoE rigs.',
    supportedVendors: ['nvidia', 'cpu'],
    supportedOs: ['linux_headless', 'linux_desktop', 'windows_wddm'],
    supportedQuantFamilies: ['fp16', 'gguf', 'iqk'],
    supportedKvPrecisions: ['fp16', 'q8', 'q4'],
    kvCacheMode: 'contiguous',
    kvPagingOverheadPct: 0,
    supportsHeterogeneousSameVendor: true,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: false,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: true,
    supportsMoeExpertOffload: true,
    supportsDynamicMoeCache: false,
    supportsKvRamStreaming: false,
    supportsTablePlacement: true,
    supportsSsdTableDirectIo: true,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--draft-max 4',
      maxMtpDraftTokens: 4,
      supportsDflash: false,
      supportsDflash2: false,
      supportsDraftModel: true,
    },
    baseDecodeEfficiency: 1.05,
    basePrefillEfficiency: 1.12,
    hybridMoeCpuBonus: 1.32,
    vramRuntimeOverheadGB: 0.45,
    projectUrl: 'https://github.com/ikawrakow/ik_llama.cpp',
  },
  {
    id: 'strata',
    label: 'Strata (MoE)',
    shortLabel: 'Strata',
    kind: 'engine',
    isServing: false,
    summary:
      'Memory-hierarchy-native MoE streaming engine with dynamic hot-expert VRAM caching, async RAM/NVMe DMA streaming, optional --kv-streaming, and native MTP (--mtp --spec 4) + DFlash2 (--dflash2 --spec 8).',
    supportedVendors: ['nvidia'],
    supportedOs: ['linux_headless', 'linux_desktop', 'windows_wddm'],
    requiresDiscreteGpu: true,
    supportedQuantFamilies: ['fp16', 'fp8', 'mxfp4', 'nvfp4', 'gguf'],
    supportedKvPrecisions: ['fp16', 'q8', 'q4'],
    kvCacheMode: 'elastic_stream',
    kvPagingOverheadPct: 0,
    supportsHeterogeneousSameVendor: false,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: false,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: false,
    supportsMoeExpertOffload: true,
    supportsDynamicMoeCache: true,
    supportsKvRamStreaming: true,
    supportsTablePlacement: true,
    supportsSsdTableDirectIo: true,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--mtp --spec 4',
      maxMtpDraftTokens: 4,
      supportsDflash: true,
      supportsDflash2: true,
      supportsDraftModel: false,
    },
    baseDecodeEfficiency: 1.04,
    basePrefillEfficiency: 1.02,
    hybridMoeCpuBonus: 1.15,
    vramRuntimeOverheadGB: 0.55,
    projectUrl: 'https://stratallm.org',
  },
  {
    id: 'basalt',
    label: 'Basalt (Blackwell)',
    shortLabel: 'Basalt',
    kind: 'engine',
    isServing: false,
    summary:
      'Strata-derived C++ engine tuned for NVIDIA Blackwell (sm_120/sm_100): 3-tier MoE hot-expert VRAM cache, Host RAM/SSD streaming (--ple-io ram), elastic KV, and native MTP + DFlash2.',
    supportedVendors: ['nvidia'],
    supportedOs: ['linux_headless', 'linux_desktop', 'windows_wddm'],
    requiresBlackwell: true,
    supportedQuantFamilies: ['fp16', 'fp8', 'nvfp4', 'mxfp4', 'gguf'],
    supportedKvPrecisions: ['fp16', 'fp8', 'q8', 'q4'],
    kvCacheMode: 'elastic_stream',
    kvPagingOverheadPct: 0,
    supportsHeterogeneousSameVendor: false,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: true,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: false,
    supportsMoeExpertOffload: true,
    supportsDynamicMoeCache: true,
    supportsKvRamStreaming: true,
    supportsTablePlacement: true,
    supportsSsdTableDirectIo: true,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--mtp --spec 4',
      maxMtpDraftTokens: 4,
      supportsDflash: true,
      supportsDflash2: true,
      supportsDraftModel: false,
    },
    // Modest ~1.12x base Blackwell NVFP4 kernel advantage; real-world 1.8x to 2.5x comes from stacking MTP / DFlash2.
    baseDecodeEfficiency: 1.12,
    basePrefillEfficiency: 1.14,
    hybridMoeCpuBonus: 1.18,
    vramRuntimeOverheadGB: 0.55,
    projectUrl: 'https://github.com/basalt-llm/basalt',
  },
  {
    id: 'mlx',
    label: 'MLX (Apple Silicon)',
    shortLabel: 'MLX',
    kind: 'engine',
    isServing: false,
    summary:
      'Apple Silicon native Metal framework (mlx-lm) with zero-copy unified memory, group-64 4/6/8-bit & MXFP4 quantization, native MTP speculative decoding, and Thunderbolt RDMA clustering.',
    supportedVendors: ['apple'],
    supportedOs: ['macos_metal'],
    requiresAppleSilicon: true,
    supportedQuantFamilies: ['fp16', 'mxfp4', 'mlx_quant'],
    supportedKvPrecisions: ['fp16', 'q8', 'q4'],
    kvCacheMode: 'unified_metal',
    kvPagingOverheadPct: 0,
    supportsHeterogeneousSameVendor: true,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: true,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: false,
    supportsMoeExpertOffload: false,
    supportsDynamicMoeCache: false,
    supportsKvRamStreaming: false,
    supportsTablePlacement: false,
    supportsSsdTableDirectIo: false,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--draft-model auto',
      maxMtpDraftTokens: 4,
      supportsDflash: false,
      supportsDflash2: false,
      supportsDraftModel: true,
    },
    // Real-world Apple Silicon MLX achieves ~81% peak unified bandwidth (vs ~70% on llama.cpp Metal)
    baseDecodeEfficiency: 1.04,
    basePrefillEfficiency: 1.12,
    hybridMoeCpuBonus: 1.0,
    vramRuntimeOverheadGB: 0.3,
    wrapperNote: 'Also runnable via LM Studio MLX runtime on Apple Silicon.',
    projectUrl: 'https://github.com/ml-explore/mlx-lm',
  },
  {
    id: 'exllamav3',
    label: 'ExLlamaV3 (TabbyAPI)',
    shortLabel: 'ExLlamaV3',
    kind: 'engine',
    isServing: false,
    summary:
      'NVIDIA CUDA trellis-coded quantization engine (EXL3 / QTIP) delivering superior quality-per-bit at 2.5 to 4.5 bpw, fast CUDA prefill, mixed NVIDIA GPU splits, and smart MoE VRAM caching.',
    supportedVendors: ['nvidia'],
    supportedOs: ['linux_headless', 'linux_desktop', 'windows_wddm'],
    requiresDiscreteGpu: true,
    supportedQuantFamilies: ['exl3'],
    supportedKvPrecisions: ['fp16', 'q8', 'q4'],
    kvCacheMode: 'paged',
    kvPagingOverheadPct: 2,
    supportsHeterogeneousSameVendor: true,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: true,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: false,
    supportsMoeExpertOffload: true,
    supportsDynamicMoeCache: true,
    supportsKvRamStreaming: false,
    supportsTablePlacement: false,
    supportsSsdTableDirectIo: false,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: false,
      maxMtpDraftTokens: 0,
      supportsDflash: false,
      supportsDflash2: false,
      supportsDraftModel: true,
    },
    baseDecodeEfficiency: 1.08,
    basePrefillEfficiency: 1.18,
    hybridMoeCpuBonus: 1.0,
    vramRuntimeOverheadGB: 0.5,
    projectUrl: 'https://github.com/turboderp-org/exllamav3',
  },
  {
    id: 'ktransformers',
    label: 'KTransformers',
    shortLabel: 'KTransformers',
    kind: 'engine',
    isServing: false,
    summary:
      'Heterogeneous CPU+GPU MoE specialist pinning attention/MLA and shared experts on NVIDIA GPU(s) while executing routed experts on Intel AMX / AMD AVX-512 server RAM with Expert Deferral.',
    supportedVendors: ['nvidia'],
    supportedOs: ['linux_headless', 'linux_desktop'],
    requiresDiscreteGpu: true,
    requiresX86Avx512OrAmx: true,
    supportedQuantFamilies: ['fp16', 'fp8', 'gguf'],
    supportedKvPrecisions: ['fp16', 'fp8', 'q8'],
    kvCacheMode: 'paged',
    kvPagingOverheadPct: 2,
    supportsHeterogeneousSameVendor: true,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: false,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: false,
    supportsMoeExpertOffload: true,
    supportsDynamicMoeCache: false,
    supportsKvRamStreaming: false,
    supportsTablePlacement: false,
    supportsSsdTableDirectIo: false,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--speculative_method mtp',
      maxMtpDraftTokens: 2,
      supportsDflash: false,
      supportsDflash2: false,
      supportsDraftModel: false,
    },
    baseDecodeEfficiency: 1.02,
    basePrefillEfficiency: 1.08,
    hybridMoeCpuBonus: 1.48,
    vramRuntimeOverheadGB: 0.85,
    projectUrl: 'https://github.com/kvcache-ai/ktransformers',
  },
  {
    id: 'vllm',
    label: 'vLLM',
    shortLabel: 'vLLM',
    kind: 'engine',
    isServing: true,
    summary:
      'Production continuous-batching server with PagedAttention, prefix caching, FP8/NVFP4/MXFP4/AWQ/GPTQ serving, Tensor/Pipeline Parallelism, and native MTP + DFlash speculative decoding.',
    supportedVendors: ['nvidia', 'amd', 'intel'],
    supportedOs: ['linux_headless', 'linux_desktop'],
    supportedQuantFamilies: ['fp16', 'fp8', 'nvfp4', 'mxfp4', 'awq', 'gptq'],
    supportedKvPrecisions: ['fp16', 'fp8'],
    kvCacheMode: 'paged',
    kvPagingOverheadPct: 4,
    supportsHeterogeneousSameVendor: false,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: true,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: false,
    supportsMoeExpertOffload: false,
    supportsDynamicMoeCache: false,
    supportsKvRamStreaming: false,
    supportsTablePlacement: false,
    supportsSsdTableDirectIo: false,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--speculative-config \'{"method":"mtp","num_speculative_tokens":2}\'',
      maxMtpDraftTokens: 3,
      supportsDflash: true,
      supportsDflash2: true,
      supportsDraftModel: true,
    },
    baseDecodeEfficiency: 1.04,
    basePrefillEfficiency: 1.15,
    hybridMoeCpuBonus: 1.0,
    vramRuntimeOverheadGB: 0.85,
    projectUrl: 'https://github.com/vllm-project/vllm',
  },
  {
    id: 'sglang',
    label: 'SGLang',
    shortLabel: 'SGLang',
    kind: 'engine',
    isServing: true,
    summary:
      'High-throughput serving runtime featuring RadixAttention prefix trees, FP8/NVFP4/MXFP4 kernels, optimized DeepSeek MLA + MoE expert parallelism, and MTP/EAGLE/DFlash decoding.',
    supportedVendors: ['nvidia', 'amd'],
    supportedOs: ['linux_headless', 'linux_desktop'],
    supportedQuantFamilies: ['fp16', 'fp8', 'nvfp4', 'mxfp4', 'awq', 'gptq'],
    supportedKvPrecisions: ['fp16', 'fp8'],
    kvCacheMode: 'radix',
    kvPagingOverheadPct: 4,
    supportsHeterogeneousSameVendor: false,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: true,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: false,
    supportsMoeExpertOffload: false,
    supportsDynamicMoeCache: false,
    supportsKvRamStreaming: false,
    supportsTablePlacement: false,
    supportsSsdTableDirectIo: false,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--speculative-algorithm NEXTN --speculative-num-steps 3',
      maxMtpDraftTokens: 4,
      supportsDflash: true,
      supportsDflash2: true,
      supportsDraftModel: true,
    },
    baseDecodeEfficiency: 1.06,
    basePrefillEfficiency: 1.18,
    hybridMoeCpuBonus: 1.0,
    vramRuntimeOverheadGB: 0.85,
    projectUrl: 'https://github.com/sgl-project/sglang',
  },
  {
    id: 'trtllm',
    label: 'TensorRT-LLM',
    shortLabel: 'TRT-LLM',
    kind: 'engine',
    isServing: true,
    summary:
      'Compiled NVIDIA enterprise serving engine (Ada/Hopper/Blackwell) with peak FP8/NVFP4 Tensor Core throughput, minimal TTFT, and native MTP speculative decoding.',
    supportedVendors: ['nvidia'],
    supportedOs: ['linux_headless', 'linux_desktop'],
    supportedQuantFamilies: ['fp16', 'fp8', 'nvfp4'],
    supportedKvPrecisions: ['fp16', 'fp8'],
    kvCacheMode: 'paged',
    kvPagingOverheadPct: 4,
    supportsHeterogeneousSameVendor: false,
    supportsMixedVendorVulkan: false,
    supportsTensorParallel: true,
    supportsPipelineLayerSplit: true,
    supportsCpuLayerOffload: false,
    supportsMoeExpertOffload: false,
    supportsDynamicMoeCache: false,
    supportsKvRamStreaming: false,
    supportsTablePlacement: false,
    supportsSsdTableDirectIo: false,
    supportsPrefixCache: true,
    speculative: {
      supportsMtp: true,
      mtpCliPattern: '--speculative_decoding_mode mtp',
      maxMtpDraftTokens: 3,
      supportsDflash: false,
      supportsDflash2: false,
      supportsDraftModel: true,
    },
    baseDecodeEfficiency: 1.11,
    basePrefillEfficiency: 1.24,
    hybridMoeCpuBonus: 1.0,
    vramRuntimeOverheadGB: 0.95,
    projectUrl: 'https://github.com/NVIDIA/TensorRT-LLM',
  },
] as const;

export function getInferenceEngine(id: InferenceEngineId): InferenceEngineSpec {
  return INFERENCE_ENGINE_CATALOG.find((e) => e.id === id) ?? INFERENCE_ENGINE_CATALOG[0];
}
