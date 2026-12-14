// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Lightweight, physics-aligned reference data shared across Path 06 interactive labs.
// Numbers match SeeingML's llmVramEngine.ts, hardwareCatalog.ts, and inferenceEngines.ts
// without bundling the full 150-model calculator engine into guide pages.

export interface GuideHardwareTier {
  readonly id: string;
  readonly name: string;
  readonly shortName: string;
  readonly kind: 'discrete' | 'unified' | 'cpu' | 'datacenter';
  readonly totalMemGB: number;
  readonly usableMemGB: number;
  readonly bandwidthGBs: number;
  readonly fp16Tflops: number;
  readonly osNote: string;
  readonly accent: string;
}

export const GUIDE_HARDWARE_TIERS: readonly GuideHardwareTier[] = [
  {
    id: 'cpu-ddr4',
    name: 'Desktop CPU (DDR4 Dual-Ch)',
    shortName: 'CPU DDR4',
    kind: 'cpu',
    totalMemGB: 32,
    usableMemGB: 26,
    bandwidthGBs: 38,
    fp16Tflops: 1.4,
    osNote: 'CPU RAM only (~34-42 GB/s dual-channel DDR4)',
    accent: 'var(--color-domain-6)',
  },
  {
    id: 'cpu-ddr5',
    name: 'Desktop CPU (DDR5 Dual-Ch)',
    shortName: 'CPU DDR5',
    kind: 'cpu',
    totalMemGB: 64,
    usableMemGB: 54,
    bandwidthGBs: 75,
    fp16Tflops: 2.8,
    osNote: 'CPU RAM only (~60-85 GB/s dual-channel DDR5)',
    accent: 'var(--color-domain-5)',
  },
  {
    id: 'rtx-4060-8',
    name: 'RTX 4060 (8 GB)',
    shortName: 'RTX 4060 8G',
    kind: 'discrete',
    totalMemGB: 8,
    usableMemGB: 6.9,
    bandwidthGBs: 272,
    fp16Tflops: 121,
    osNote: 'Windows WDDM reserves ~1.1 GB for display compositor',
    accent: 'var(--color-domain-3)',
  },
  {
    id: 'rtx-5060-ti-16',
    name: 'RTX 5060 Ti (16 GB)',
    shortName: 'RTX 5060 Ti 16G',
    kind: 'discrete',
    totalMemGB: 16,
    usableMemGB: 14.9,
    bandwidthGBs: 448,
    fp16Tflops: 185,
    osNote: 'Blackwell GDDR7 with native NVFP4 Tensor Cores',
    accent: 'var(--color-domain-8)',
  },
  {
    id: 'rtx-3090-24',
    name: 'RTX 3090 (24 GB)',
    shortName: 'RTX 3090 24G',
    kind: 'discrete',
    totalMemGB: 24,
    usableMemGB: 23.0,
    bandwidthGBs: 936,
    fp16Tflops: 142,
    osNote: 'Classic 24 GB local LLM workhorse (GDDR6X)',
    accent: 'var(--color-domain-1)',
  },
  {
    id: 'rtx-4090-24',
    name: 'RTX 4090 (24 GB)',
    shortName: 'RTX 4090 24G',
    kind: 'discrete',
    totalMemGB: 24,
    usableMemGB: 23.0,
    bandwidthGBs: 1008,
    fp16Tflops: 330,
    osNote: 'Ada Lovelace with native FP8 Tensor Cores',
    accent: 'var(--color-domain-1)',
  },
  {
    id: 'rtx-5090-32',
    name: 'RTX 5090 (32 GB)',
    shortName: 'RTX 5090 32G',
    kind: 'discrete',
    totalMemGB: 32,
    usableMemGB: 31.0,
    bandwidthGBs: 1792,
    fp16Tflops: 419,
    osNote: 'Blackwell GDDR7 + native NVFP4/MXFP4 hardware',
    accent: 'var(--color-domain-4)',
  },
  {
    id: 'rx-7900-xtx-24',
    name: 'AMD RX 7900 XTX (24 GB)',
    shortName: 'RX 7900 XTX',
    kind: 'discrete',
    totalMemGB: 24,
    usableMemGB: 23.0,
    bandwidthGBs: 960,
    fp16Tflops: 123,
    osNote: 'RDNA 3 (ROCm on Linux, Vulkan cross-platform)',
    accent: 'var(--color-domain-6)',
  },
  {
    id: 'm4-max-128',
    name: 'Mac Studio M4 Max (128 GB)',
    shortName: 'M4 Max 128G',
    kind: 'unified',
    totalMemGB: 128,
    usableMemGB: 96,
    bandwidthGBs: 546,
    fp16Tflops: 54,
    osNote: 'macOS default 75% wired GPU cap (96 GB usable; tunable higher)',
    accent: 'var(--color-domain-7)',
  },
  {
    id: 'dgx-spark-128',
    name: 'NVIDIA DGX Spark GB10 (128 GB)',
    shortName: 'DGX Spark 128G',
    kind: 'unified',
    totalMemGB: 128,
    usableMemGB: 108.8,
    bandwidthGBs: 273,
    fp16Tflops: 1000,
    osNote: 'Unified LPDDR5X + Blackwell NVFP4 + 200G ConnectX-7 clustering',
    accent: 'var(--color-domain-4)',
  },
  {
    id: 'h100-80',
    name: 'NVIDIA H100 SXM (80 GB)',
    shortName: 'H100 80G',
    kind: 'datacenter',
    totalMemGB: 80,
    usableMemGB: 78.0,
    bandwidthGBs: 3350,
    fp16Tflops: 989,
    osNote: 'Datacenter HBM3 + 900 GB/s NVLink + native FP8',
    accent: 'var(--color-domain-2)',
  },
];

export type QuantFamily =
  | 'float'
  | 'microscaling-fp4'
  | 'gguf-k'
  | 'gguf-i'
  | 'gpu-serving'
  | 'engine-native';

export interface GuideQuantVariant {
  readonly id: string;
  readonly label: string;
  readonly family: QuantFamily;
  readonly familyLabel: string;
  readonly container: 'Safetensors' | 'GGUF' | 'MLX' | 'EXL3';
  readonly bpw: number;
  readonly qualityRetentionPct: number;
  readonly bestFor: string;
  readonly hardwareTargets: readonly ('nvidia-rtx30-40' | 'nvidia-blackwell' | 'amd' | 'apple-silicon' | 'cpu')[];
  readonly engines: readonly string[];
  readonly plainSummary: string;
  readonly suffixBreakdown: readonly { part: string; meaning: string }[];
}

export const GUIDE_QUANT_VARIANTS: readonly GuideQuantVariant[] = [
  {
    id: 'fp32',
    label: 'FP32',
    family: 'float',
    familyLabel: 'Uncompressed Float',
    container: 'Safetensors',
    bpw: 32.0,
    qualityRetentionPct: 100,
    bestFor: 'Training master weights only (never needed for local inference)',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['vLLM', 'SGLang', 'llama.cpp'],
    plainSummary: 'Full 32-bit decimal precision. Four bytes per parameter: 2x larger than FP16 with zero chat quality gain.',
    suffixBreakdown: [
      { part: 'FP', meaning: 'Floating Point number (sign + exponent + decimal fraction)' },
      { part: '32', meaning: '32 bits (4 bytes) stored for every single weight' },
    ],
  },
  {
    id: 'fp16',
    label: 'FP16 / BF16',
    family: 'float',
    familyLabel: 'Uncompressed Float',
    container: 'Safetensors',
    bpw: 16.0,
    qualityRetentionPct: 100,
    bestFor: 'Gold-standard reference weights and cloud datacenter baseline',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['vLLM', 'SGLang', 'TensorRT-LLM', 'llama.cpp', 'MLX'],
    plainSummary: 'Half-precision float (2 bytes per parameter). Most open LLMs are trained natively in BF16.',
    suffixBreakdown: [
      { part: 'BF / FP', meaning: 'Brain Float (wide exponent range) or IEEE Float' },
      { part: '16', meaning: '16 bits (2 bytes) per parameter' },
    ],
  },
  {
    id: 'fp8',
    label: 'FP8 (E4M3)',
    family: 'float',
    familyLabel: 'Native Low-Bit Float',
    container: 'Safetensors',
    bpw: 8.0,
    qualityRetentionPct: 99.7,
    bestFor: 'Lossless 2x speedup on RTX 40/50, H100, B200, and MI300X',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd'],
    engines: ['vLLM', 'SGLang', 'TensorRT-LLM', 'Basalt'],
    plainSummary: '8-bit floating point with hardware Tensor Core support on Ada/Hopper/Blackwell. Cuts VRAM in half with virtually zero perplexity loss.',
    suffixBreakdown: [
      { part: 'FP8', meaning: '8-bit floating point (1 byte per weight)' },
      { part: 'E4M3', meaning: '4 exponent bits + 3 mantissa bits for high precision' },
    ],
  },
  {
    id: 'nvfp4',
    label: 'NVFP4',
    family: 'microscaling-fp4',
    familyLabel: 'Microscaling FP4 (2026)',
    container: 'Safetensors',
    bpw: 4.5,
    qualityRetentionPct: 98.4,
    bestFor: 'Peak 4-bit speed + quality on Blackwell (RTX 5090, 5060 Ti, B200, DGX Spark)',
    hardwareTargets: ['nvidia-blackwell'],
    engines: ['Basalt', 'TensorRT-LLM', 'vLLM', 'SGLang'],
    plainSummary: 'NVIDIA Blackwell native 4-bit floating point using tiny 16-weight micro-blocks with FP8 block scales + global FP32 scale.',
    suffixBreakdown: [
      { part: 'NV', meaning: 'NVIDIA dual-level microscaling (block size 16, FP8 scale)' },
      { part: 'FP4', meaning: '4-bit floating point (E2M1) executed directly in Blackwell Tensor Cores' },
    ],
  },
  {
    id: 'mxfp4',
    label: 'MXFP4',
    family: 'microscaling-fp4',
    familyLabel: 'Microscaling FP4 (2026)',
    container: 'Safetensors',
    bpw: 4.25,
    qualityRetentionPct: 97.9,
    bestFor: 'Native FP4 models (like gpt-oss-120b) on Blackwell, RDNA 4, and MLX',
    hardwareTargets: ['nvidia-blackwell', 'amd', 'apple-silicon'],
    engines: ['vLLM', 'SGLang', 'Basalt', 'MLX', 'llama.cpp'],
    plainSummary: 'Open Compute Project (OCP) standard 4-bit float sharing one 8-bit exponent across every 32 weights (~4.25 bits/weight total).',
    suffixBreakdown: [
      { part: 'MX', meaning: 'OCP Microscaling format (shared E8M0 exponent per 32 values)' },
      { part: 'FP4', meaning: '4-bit floating point elements (E2M1)' },
    ],
  },
  {
    id: 'q8_0',
    label: 'Q8_0',
    family: 'gguf-k',
    familyLabel: 'GGUF Legacy / K-Quant',
    container: 'GGUF',
    bpw: 8.5,
    qualityRetentionPct: 99.8,
    bestFor: 'Near-lossless local quality when you have spare VRAM or Unified RAM',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'Ollama', 'LM Studio', 'ik_llama.cpp', 'Strata'],
    plainSummary: '8-bit integer quantization in 32-weight blocks with one FP16 scale per block (~8.5 bpw). Indistinguishable from FP16 for almost all tasks.',
    suffixBreakdown: [
      { part: 'Q8', meaning: '8-bit integer buckets (256 levels per block)' },
      { part: '_0', meaning: 'Legacy symmetric block scaling (1 scale per 32 weights, no min offset)' },
    ],
  },
  {
    id: 'q6_k',
    label: 'Q6_K',
    family: 'gguf-k',
    familyLabel: 'GGUF Legacy / K-Quant',
    container: 'GGUF',
    bpw: 6.6,
    qualityRetentionPct: 99.3,
    bestFor: 'Coding, math, and writing when Q8_0 is slightly too big',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'Ollama', 'LM Studio', 'ik_llama.cpp', 'Strata'],
    plainSummary: '6-bit K-quant super-blocks (~6.6 bpw). Keeps virtually all FP16 nuance while saving ~22% memory over Q8_0.',
    suffixBreakdown: [
      { part: 'Q6', meaning: '6-bit quantized weights (64 discrete levels)' },
      { part: '_K', meaning: 'K-quant super-blocks (256 weights with nested quantized sub-scales)' },
    ],
  },
  {
    id: 'q5_k_m',
    label: 'Q5_K_M',
    family: 'gguf-k',
    familyLabel: 'GGUF Legacy / K-Quant',
    container: 'GGUF',
    bpw: 5.7,
    qualityRetentionPct: 98.7,
    bestFor: 'High-accuracy everyday driver when 4-bit leaves extra VRAM headroom',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'Ollama', 'LM Studio', 'ik_llama.cpp', 'Strata'],
    plainSummary: '5-bit mixed K-quant (~5.7 bpw) that upgrades sensitive attention and output tensors to 6-bit for cleaner reasoning.',
    suffixBreakdown: [
      { part: 'Q5', meaning: '5-bit base precision (32 levels)' },
      { part: '_K', meaning: 'K-quant super-block scaling' },
      { part: '_M', meaning: 'Medium mix: promotes critical tensors (attn_v, ffn_down) to 6-bit' },
    ],
  },
  {
    id: 'q4_k_m',
    label: 'Q4_K_M',
    family: 'gguf-k',
    familyLabel: 'GGUF Legacy / K-Quant',
    container: 'GGUF',
    bpw: 4.85,
    qualityRetentionPct: 97.5,
    bestFor: 'The default local LLM sweet spot (size, speed, and quality balance)',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'Ollama', 'LM Studio', 'ik_llama.cpp', 'Strata', 'Basalt'],
    plainSummary: 'The most popular local quant on Earth (~4.85 bpw). Uses 4-bit for most weights and bumps key attention/feed-forward layers to 6-bit.',
    suffixBreakdown: [
      { part: 'Q4', meaning: '4-bit base quantization (16 levels per sub-block)' },
      { part: '_K', meaning: 'K-quant super-blocks (quantized sub-block scales + mins)' },
      { part: '_M', meaning: 'Medium mix: promotes sensitive layers to Q6_K (~4.85 bpw avg)' },
    ],
  },
  {
    id: 'q4_k_s',
    label: 'Q4_K_S',
    family: 'gguf-k',
    familyLabel: 'GGUF Legacy / K-Quant',
    container: 'GGUF',
    bpw: 4.58,
    qualityRetentionPct: 96.8,
    bestFor: 'Squeezing a model into tight VRAM when Q4_K_M misses by ~5%',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'Ollama', 'LM Studio', 'ik_llama.cpp'],
    plainSummary: 'Small variant of Q4_K (~4.58 bpw): keeps nearly all layers at 4-bit instead of promoting as many to 6-bit.',
    suffixBreakdown: [
      { part: 'Q4_K', meaning: '4-bit K-quant super-blocks' },
      { part: '_S', meaning: 'Small mix: fewer tensors promoted to higher precision' },
    ],
  },
  {
    id: 'iq4_xs',
    label: 'IQ4_XS',
    family: 'gguf-i',
    familyLabel: 'GGUF I-Quant (imatrix)',
    container: 'GGUF',
    bpw: 4.25,
    qualityRetentionPct: 97.2,
    bestFor: 'Fitting 27B-35B models into 16 GB VRAM or 109B MoEs into 64 GB RAM',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'ik_llama.cpp', 'LM Studio', 'Strata'],
    plainSummary: 'Non-linear 4-bit lookup-table quant (~4.25 bpw) calibrated with an Importance Matrix (imatrix). Saves ~12% VRAM over Q4_K_M with nearly identical quality.',
    suffixBreakdown: [
      { part: 'IQ', meaning: 'Importance-aware non-linear lookup quantization' },
      { part: '4', meaning: '4-bit non-uniform codebook (dense around 0 where weights cluster)' },
      { part: '_XS', meaning: 'Extra-Small block metadata (~4.25 bpw effective)' },
    ],
  },
  {
    id: 'q3_k_m',
    label: 'Q3_K_M',
    family: 'gguf-k',
    familyLabel: 'GGUF Legacy / K-Quant',
    container: 'GGUF',
    bpw: 3.9,
    qualityRetentionPct: 94.6,
    bestFor: 'Running a larger model (e.g., 70B on 32-48 GB) when 4-bit overflows',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'Ollama', 'LM Studio', 'ik_llama.cpp'],
    plainSummary: '3-bit K-quant (~3.9 bpw). Noticeable accuracy drop on small 7B models, but still very capable on large 32B-70B models.',
    suffixBreakdown: [
      { part: 'Q3', meaning: '3-bit base weights (8 discrete buckets)' },
      { part: '_K_M', meaning: 'K-quant super-blocks with medium 4/5-bit promotions' },
    ],
  },
  {
    id: 'iq3_xxs',
    label: 'IQ3_XXS',
    family: 'gguf-i',
    familyLabel: 'GGUF I-Quant (imatrix)',
    container: 'GGUF',
    bpw: 3.1,
    qualityRetentionPct: 93.2,
    bestFor: 'Tight VRAM budgets on large 32B-235B models calibrated with imatrix',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'ik_llama.cpp'],
    plainSummary: 'Ultra-compact ~3.1 bpw vector-codebook I-quant. Outperforms legacy Q3_K_S at a smaller file size, especially with imatrix calibration.',
    suffixBreakdown: [
      { part: 'IQ3', meaning: '3-bit Importance-Matrix vector codebook quantization' },
      { part: '_XXS', meaning: 'Extra-Extra-Small mix (~3.1 bpw effective)' },
    ],
  },
  {
    id: 'q2_k',
    label: 'Q2_K',
    family: 'gguf-k',
    familyLabel: 'GGUF Legacy / K-Quant',
    container: 'GGUF',
    bpw: 3.0,
    qualityRetentionPct: 89.5,
    bestFor: 'Emergency compression on giant 70B-671B models only',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'Ollama', 'LM Studio'],
    plainSummary: '2-bit K-quant (~3.0 bpw with metadata). Heavy quality degradation on small models; usually beaten by IQ2_S or IQ3_XXS.',
    suffixBreakdown: [
      { part: 'Q2', meaning: '2-bit weights (only 4 possible values per bucket)' },
      { part: '_K', meaning: 'K-quant super-blocks with higher-bit scales' },
    ],
  },
  {
    id: 'iq2_s',
    label: 'IQ2_S',
    family: 'gguf-i',
    familyLabel: 'GGUF I-Quant (imatrix)',
    container: 'GGUF',
    bpw: 2.5,
    qualityRetentionPct: 88.4,
    bestFor: 'Squeezing massive MoE models (35B-671B) into 8 GB GPUs + 16-128 GB RAM',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'ik_llama.cpp', 'Strata'],
    plainSummary: '2.5-bit importance-aware vector quant. Uses multi-weight lattice codebooks to keep giant MoEs coherent where naive 2-bit collapses.',
    suffixBreakdown: [
      { part: 'IQ2', meaning: '2-bit vector-lattice quantization guided by imatrix' },
      { part: '_S', meaning: 'Small profile (~2.5 bpw average)' },
    ],
  },
  {
    id: 'iq1_s',
    label: 'IQ1_S',
    family: 'gguf-i',
    familyLabel: 'GGUF I-Quant (imatrix)',
    container: 'GGUF',
    bpw: 1.75,
    qualityRetentionPct: 76.0,
    bestFor: 'Extreme experimentation on 400B-671B frontier models on consumer RAM',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd', 'apple-silicon', 'cpu'],
    engines: ['llama.cpp', 'ik_llama.cpp'],
    plainSummary: 'Sub-2-bit (~1.75 bpw) extreme lattice compression. Keeps huge 671B models barely coherent under 150 GB, but noticeably hurts precision.',
    suffixBreakdown: [
      { part: 'IQ1', meaning: '1.5-bit ternary/lattice codebook quantization' },
      { part: '_S', meaning: 'Small profile (~1.75 bpw with scales and head tensors)' },
    ],
  },
  {
    id: 'awq',
    label: 'AWQ (4-bit)',
    family: 'gpu-serving',
    familyLabel: 'GPU Serving Quant',
    container: 'Safetensors',
    bpw: 4.5,
    qualityRetentionPct: 97.8,
    bestFor: 'Fast multi-user GPU serving in vLLM, SGLang, and TensorRT-LLM',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd'],
    engines: ['vLLM', 'SGLang', 'TensorRT-LLM'],
    plainSummary: 'Activation-Aware Weight Quantization. Scales up the top ~1% most active weight channels before rounding to INT4 so salient features survive.',
    suffixBreakdown: [
      { part: 'AWQ', meaning: 'Activation-Aware Weight Quantization (protects salient channels)' },
      { part: '4-bit', meaning: 'Group-128 INT4 packed inside Safetensors for GPU Marlin kernels' },
    ],
  },
  {
    id: 'gptq',
    label: 'GPTQ (4-bit)',
    family: 'gpu-serving',
    familyLabel: 'GPU Serving Quant',
    container: 'Safetensors',
    bpw: 4.5,
    qualityRetentionPct: 97.3,
    bestFor: 'Legacy/broad GPU serving checkpoints in vLLM and ExLlamaV2',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell', 'amd'],
    engines: ['vLLM', 'SGLang', 'TensorRT-LLM'],
    plainSummary: 'Post-training layer-by-layer Hessian optimization: when one weight is rounded, neighboring weights adjust to cancel out the error.',
    suffixBreakdown: [
      { part: 'GPTQ', meaning: 'Optimal Brain Quantization adapted for billion-parameter transformers' },
      { part: '4-bit', meaning: 'INT4 group quantization stored in Safetensors' },
    ],
  },
  {
    id: 'exl3_4bpw',
    label: 'EXL3 (4.0 bpw)',
    family: 'engine-native',
    familyLabel: 'Engine-Native Quant',
    container: 'EXL3',
    bpw: 4.0,
    qualityRetentionPct: 98.1,
    bestFor: 'Highest quality-per-bit + blazing CUDA speed when 100% fits in NVIDIA VRAM',
    hardwareTargets: ['nvidia-rtx30-40', 'nvidia-blackwell'],
    engines: ['ExLlamaV3'],
    plainSummary: 'ExLlamaV3 trellis quantization (QTIP-inspired) hitting exact fractional bit rates (3.0, 4.0, 6.0 bpw) with superior perplexity vs GGUF at equal size.',
    suffixBreakdown: [
      { part: 'EXL3', meaning: 'ExLlamaV3 trellis-coded quantization format' },
      { part: '4.0 bpw', meaning: 'Exact target average bits per weight (supports fractional rates)' },
    ],
  },
  {
    id: 'mlx_4bit',
    label: 'MLX 4-bit',
    family: 'engine-native',
    familyLabel: 'Engine-Native Quant',
    container: 'MLX',
    bpw: 4.5,
    qualityRetentionPct: 97.6,
    bestFor: 'Fastest everyday inference on Apple Silicon (M1-M5 Macs)',
    hardwareTargets: ['apple-silicon'],
    engines: ['MLX', 'LM Studio'],
    plainSummary: 'Apple Silicon native affine group-64 4-bit format (`mlx-community/*-4bit`). Runs ~15-25% faster than Metal GGUF on Macs.',
    suffixBreakdown: [
      { part: 'MLX', meaning: 'Apple native unified-memory array framework' },
      { part: '4-bit', meaning: 'Group-64 affine quantized weights tuned for Apple Metal shaders' },
    ],
  },
];

export interface GuideEngineProfile {
  readonly id: string;
  readonly name: string;
  readonly category: 'wrapper' | 'local-core' | 'specialist' | 'production-server';
  readonly categoryLabel: string;
  readonly wrapsEngine?: string;
  readonly primaryFormat: string;
  readonly platforms: readonly string[];
  readonly moeStreaming: string;
  readonly speculativeSupport: string;
  readonly batchingTier: 'Single / Light' | 'Moderate' | 'High Concurrency (Continuous)';
  readonly bestFor: string;
  readonly howItWorks: string;
  readonly sampleCommand: string;
  readonly speedIndexSingle: number; // Relative 1-user score (0..100)
  readonly speedIndexBatch16: number; // Relative 16-user score (0..100)
  readonly accent: string;
}

export const GUIDE_ENGINE_PROFILES: readonly GuideEngineProfile[] = [
  {
    id: 'ollama',
    name: 'Ollama',
    category: 'wrapper',
    categoryLabel: 'Beginner Wrapper',
    wrapsEngine: 'llama.cpp',
    primaryFormat: 'GGUF (OCI registry)',
    platforms: ['Windows', 'macOS', 'Linux', 'NVIDIA', 'AMD', 'CPU'],
    moeStreaming: 'Basic layer offload',
    speculativeSupport: 'Limited',
    batchingTier: 'Single / Light',
    bestFor: 'Fastest 1-command install and local OpenAI-compatible API',
    howItWorks: 'Background Go daemon that downloads curated GGUF models automatically and delegates tensor math to an embedded llama.cpp backend.',
    sampleCommand: 'ollama run qwen3:32b',
    speedIndexSingle: 78,
    speedIndexBatch16: 26,
    accent: 'var(--color-domain-1)',
  },
  {
    id: 'lmstudio',
    name: 'LM Studio',
    category: 'wrapper',
    categoryLabel: 'Desktop GUI Wrapper',
    wrapsEngine: 'llama.cpp + Apple MLX',
    primaryFormat: 'GGUF & MLX',
    platforms: ['Windows', 'macOS', 'Linux', 'NVIDIA', 'AMD', 'Apple Silicon'],
    moeStreaming: 'llama.cpp offload + LRU flags',
    speculativeSupport: 'Draft model toggle',
    batchingTier: 'Single / Light',
    bestFor: 'Beginners who want a visual chat UI, Hugging Face browser, and instant GPU gauges',
    howItWorks: 'Polished desktop application that auto-detects your GPU or Mac and launches either a llama.cpp runtime (Windows/Linux/Mac) or native Apple MLX runtime (macOS).',
    sampleCommand: 'lms load qwen3-32b-q4_k_m --gpu max',
    speedIndexSingle: 82,
    speedIndexBatch16: 28,
    accent: 'var(--color-domain-2)',
  },
  {
    id: 'llamacpp',
    name: 'llama.cpp',
    category: 'local-core',
    categoryLabel: 'Universal Local Engine',
    primaryFormat: 'GGUF',
    platforms: ['Windows', 'macOS', 'Linux', 'CUDA', 'ROCm', 'Vulkan', 'Metal', 'CPU'],
    moeStreaming: 'Static --n-cpu-moe & ClassLRU --moe-cache-mib',
    speculativeSupport: 'Draft models & DFlash2/MTP',
    batchingTier: 'Moderate',
    bestFor: 'Universal power-user control across any GPU, mixed GPUs, CPU RAM, or RPC clusters',
    howItWorks: 'Zero-dependency C++/GGML tensor engine with native CUDA, Metal, Vulkan, ROCm, and AVX-512/NEON kernels, supporting partial offloading, KV offload, and ClassLRU MoE cache.',
    sampleCommand: 'llama-server -hf Qwen/Qwen3-32B-GGUF:Q4_K_M -ngl 999 -c 32768 -fa on',
    speedIndexSingle: 86,
    speedIndexBatch16: 46,
    accent: 'var(--color-domain-3)',
  },
  {
    id: 'ik_llamacpp',
    name: 'ik_llama.cpp',
    category: 'specialist',
    categoryLabel: 'Hybrid CPU/GPU Specialist',
    primaryFormat: 'GGUF (IQ / custom quants)',
    platforms: ['Linux', 'Windows', 'macOS', 'CUDA', 'CPU AVX-512'],
    moeStreaming: 'Tuned tensor-override & hybrid CPU+GPU MoE',
    speculativeSupport: 'Draft models',
    batchingTier: 'Moderate',
    bestFor: 'Squeezing maximum speed out of hybrid CPU+GPU MoE rigs and custom IQ quants',
    howItWorks: 'Performance-focused fork of llama.cpp with hand-tuned SIMD CPU kernels, flash-attention quant optimizations, and aggressive multi-thread NUMA scheduling.',
    sampleCommand: 'llama-server -m deepseek-r1-IQ2_XXS.gguf -ngl 999 -ot ".ffn_.*_exps.=CPU" -fa',
    speedIndexSingle: 89,
    speedIndexBatch16: 44,
    accent: 'var(--color-domain-5)',
  },
  {
    id: 'mlx',
    name: 'Apple MLX (mlx-lm)',
    category: 'specialist',
    categoryLabel: 'Apple Silicon Native',
    primaryFormat: 'MLX (4/6/8-bit, MXFP4)',
    platforms: ['macOS Apple Silicon (M1-M5)', 'TB5 RDMA Mac Clusters'],
    moeStreaming: 'Unified memory (zero PCIe copy)',
    speculativeSupport: 'Native MTP & draft models',
    batchingTier: 'Moderate',
    bestFor: 'Fastest native inference and multi-Mac Thunderbolt 5 clustering on Apple Silicon',
    howItWorks: 'Apple Machine Learning Research array framework built around zero-copy unified memory and fused Metal shaders, typically 15-25% faster than Metal llama.cpp.',
    sampleCommand: 'mlx_lm.server --model mlx-community/Llama-3.3-70B-Instruct-4bit',
    speedIndexSingle: 91,
    speedIndexBatch16: 42,
    accent: 'var(--color-domain-7)',
  },
  {
    id: 'exllamav3',
    name: 'ExLlamaV3',
    category: 'specialist',
    categoryLabel: 'CUDA VRAM Speed Specialist',
    primaryFormat: 'EXL3 (Trellis Quant)',
    platforms: ['Linux', 'Windows', 'NVIDIA CUDA'],
    moeStreaming: 'VRAM-first (best when 100% fits in GPU)',
    speculativeSupport: 'N-gram & draft models',
    batchingTier: 'Moderate',
    bestFor: 'Peak quality-per-bit and speed on single or multi-GPU NVIDIA rigs when weights fit in VRAM',
    howItWorks: 'Custom CUDA kernels paired with EXL3 trellis quantization and Q4/Q6 KV cache, maximizing bandwidth efficiency on RTX 30/40/50 GPUs.',
    sampleCommand: 'tabbyapi --model-name Qwen3-32B-exl3-4.0bpw --cache-mode Q4',
    speedIndexSingle: 93,
    speedIndexBatch16: 54,
    accent: 'var(--color-domain-4)',
  },
  {
    id: 'strata',
    name: 'Strata',
    category: 'specialist',
    categoryLabel: '3-Tier MoE Streaming Engine',
    primaryFormat: 'GGUF / Safetensors MoE',
    platforms: ['Linux', 'Windows', 'NVIDIA CUDA', 'AMD'],
    moeStreaming: '3-Tier GPU Hot-Expert Cache + Pinned RAM + NVMe + --kv-streaming',
    speculativeSupport: 'Native MTP',
    batchingTier: 'Moderate',
    bestFor: 'Running 35B-180B MoE models smoothly on 8 GB to 24 GB consumer GPUs',
    howItWorks: 'Pins attention and shared backbone in VRAM, dynamically caches the hottest Zipfian routed experts in leftover VRAM, streams misses from pinned DDR5 RAM over PCIe DMA, and optionally streams cold KV pages.',
    sampleCommand: 'strata serve Qwen4-35B-A3B-Q4_K_M.gguf --expert-cache auto --kv-streaming on',
    speedIndexSingle: 94,
    speedIndexBatch16: 58,
    accent: 'var(--color-domain-8)',
  },
  {
    id: 'basalt',
    name: 'Basalt',
    category: 'specialist',
    categoryLabel: 'Blackwell NVFP4 + MoE + DFlash2',
    primaryFormat: 'NVFP4 / MXFP4 / GGUF',
    platforms: ['Linux', 'Windows', 'NVIDIA Blackwell & Ada', 'Unified AI Boxes'],
    moeStreaming: '3-Tier MoE Cache + O(1) SSD Lookup Tables (--ple-io ssd)',
    speculativeSupport: 'Native DFlash2 & MTP',
    batchingTier: 'Moderate',
    bestFor: 'Peak throughput on Blackwell RTX 50-series GPUs, MoE streaming, and speculative DFlash2',
    howItWorks: 'Combines Blackwell native NVFP4 Tensor Core kernels, 3-tier MoE hot-expert caching, lazy O(1) SSD/RAM lookup tables, and parallel DFlash2/MTP speculative decoding.',
    sampleCommand: 'basalt serve Qwen4-35B-A3B-NVFP4 --speculative dflash2 --kv-cache q4',
    speedIndexSingle: 98,
    speedIndexBatch16: 66,
    accent: 'var(--color-domain-4)',
  },
  {
    id: 'ktransformers',
    name: 'KTransformers',
    category: 'specialist',
    categoryLabel: 'NUMA / AMX Hybrid Server',
    primaryFormat: 'GGUF + Safetensors Hybrid',
    platforms: ['Linux', 'NVIDIA CUDA + Multi-Socket Xeon AMX / EPYC AVX-512'],
    moeStreaming: 'GPU Attention + Multi-Socket NUMA CPU MoE Experts',
    speculativeSupport: 'MTP',
    batchingTier: 'Moderate',
    bestFor: 'Running 671B DeepSeek-class MoEs on 1 GPU + 512 GB dual-socket server RAM',
    howItWorks: 'Splits the Transformer graph: keeps heavy MLA/attention matrices on GPU while executing routed MoE experts in NUMA-pinned server DDR5 using Intel AMX / AVX-512 kernels.',
    sampleCommand: 'ktransformers --model_path deepseek-ai/DeepSeek-R1 --gguf_path ./DeepSeek-R1-Q4_K_M',
    speedIndexSingle: 84,
    speedIndexBatch16: 48,
    accent: 'var(--color-domain-6)',
  },
  {
    id: 'vllm',
    name: 'vLLM',
    category: 'production-server',
    categoryLabel: 'Production Serving Engine',
    primaryFormat: 'Safetensors (BF16, FP8, AWQ, GPTQ, NVFP4, MXFP4)',
    platforms: ['Linux', 'NVIDIA CUDA', 'AMD ROCm', 'DGX Spark'],
    moeStreaming: 'VRAM Tensor/Expert Parallelism (TP/EP)',
    speculativeSupport: 'MTP, Eagle, Draft models',
    batchingTier: 'High Concurrency (Continuous)',
    bestFor: 'Industry-standard multi-user OpenAI API serving with PagedAttention & broad model support',
    howItWorks: 'Eliminates KV cache memory fragmentation using OS-style PagedAttention blocks and continuous iteration-level batching to serve dozens of concurrent users at high utilization.',
    sampleCommand: 'vllm serve meta-llama/Llama-3.3-70B-Instruct --quantization fp8 --tensor-parallel-size 2',
    speedIndexSingle: 88,
    speedIndexBatch16: 94,
    accent: 'var(--color-domain-1)',
  },
  {
    id: 'sglang',
    name: 'SGLang',
    category: 'production-server',
    categoryLabel: 'Production Serving Engine',
    primaryFormat: 'Safetensors (BF16, FP8, AWQ, NVFP4, MXFP4)',
    platforms: ['Linux', 'NVIDIA CUDA', 'AMD ROCm'],
    moeStreaming: 'VRAM Tensor/Data/Expert Parallelism',
    speculativeSupport: 'Native Eagle-3 & MTP',
    batchingTier: 'High Concurrency (Continuous)',
    bestFor: 'AI agents, multi-turn chat, RAG, and fast structured JSON decoding with shared prefixes',
    howItWorks: 'Stores cached KV blocks inside a RadixAttention prefix tree so shared system prompts, tool schemas, and RAG branches are reused automatically across concurrent requests, plus zero-overhead FSM JSON decoding.',
    sampleCommand: 'python -m sglang.launch_server --model-path Qwen/Qwen3-32B --tp 2 --kv-cache-dtype fp8_e4m3',
    speedIndexSingle: 90,
    speedIndexBatch16: 97,
    accent: 'var(--color-domain-8)',
  },
  {
    id: 'trtllm',
    name: 'TensorRT-LLM',
    category: 'production-server',
    categoryLabel: 'Compiled NVIDIA Datacenter Engine',
    primaryFormat: 'Compiled TRT Engine (FP8, NVFP4, FP16)',
    platforms: ['Linux', 'NVIDIA Hopper / Blackwell / Ada'],
    moeStreaming: 'Multi-GPU NVLink TP/EP',
    speculativeSupport: 'Native MTP, Medusa, Eagle',
    batchingTier: 'High Concurrency (Continuous)',
    bestFor: 'Absolute peak datacenter throughput and lowest tail latency on NVIDIA H100 / B200 fleets',
    howItWorks: 'Compiles the model ahead-of-time into fused NVIDIA TensorRT CUDA graphs with custom FP8/NVFP4 GEMM kernels, in-flight batching, and hardware NVLink collectives.',
    sampleCommand: 'trtllm-serve Qwen/Qwen3-32B-FP8 --tp_size 2 --kv_cache_free_gpu_memory_fraction 0.90',
    speedIndexSingle: 95,
    speedIndexBatch16: 100,
    accent: 'var(--color-domain-4)',
  },
];

export interface GuideReferenceModel {
  readonly id: string;
  readonly name: string;
  readonly shortName: string;
  readonly totalParamsB: number;
  readonly activeParamsB: number;
  readonly isMoE: boolean;
  readonly layers: number;
  readonly kvAttentionType: 'MHA' | 'GQA' | 'SWA' | 'MLA' | 'Hybrid SSM';
  readonly kvMbPer1kTokensFp16: number;
  readonly q4WeightGB: number;
  readonly routedExpertsCount?: number;
  readonly activeExpertsCount?: number;
  readonly lookupTableGB?: number;
  readonly note: string;
}

export const GUIDE_REFERENCE_MODELS: readonly GuideReferenceModel[] = [
  {
    id: 'llama-3.1-8b',
    name: 'Llama 3.1 8B',
    shortName: 'Llama 3.1 8B',
    totalParamsB: 8.0,
    activeParamsB: 8.0,
    isMoE: false,
    layers: 32,
    kvAttentionType: 'GQA',
    kvMbPer1kTokensFp16: 128,
    q4WeightGB: 4.9,
    note: 'Fits comfortably on 8 GB GPUs with room for 8K-32K context',
  },
  {
    id: 'qwen-3-32b',
    name: 'Qwen 3 32B (Dense)',
    shortName: 'Qwen 3 32B',
    totalParamsB: 32.8,
    activeParamsB: 32.8,
    isMoE: false,
    layers: 64,
    kvAttentionType: 'GQA',
    kvMbPer1kTokensFp16: 256,
    q4WeightGB: 19.9,
    note: 'Sweet-spot 24 GB single-GPU dense model (~36 tok/s on RTX 4090)',
  },
  {
    id: 'qwen-4-35b-a3b',
    name: 'Qwen 4 35B-A3B (MoE)',
    shortName: 'Qwen 4 35B-A3B',
    totalParamsB: 35.0,
    activeParamsB: 3.0,
    isMoE: true,
    layers: 40,
    kvAttentionType: 'Hybrid SSM',
    kvMbPer1kTokensFp16: 20,
    q4WeightGB: 21.2,
    routedExpertsCount: 128,
    activeExpertsCount: 8,
    lookupTableGB: 2.1,
    note: '35B knowledge at 3B active speed (~235 tok/s base, ~350 tok/s MTP on RTX 4090)',
  },
  {
    id: 'llama-3.3-70b',
    name: 'Llama 3.3 70B (Dense)',
    shortName: 'Llama 3.3 70B',
    totalParamsB: 70.6,
    activeParamsB: 70.6,
    isMoE: false,
    layers: 80,
    kvAttentionType: 'GQA',
    kvMbPer1kTokensFp16: 320,
    q4WeightGB: 42.8,
    note: 'Classic 2x 24 GB GPU (~15.7 tok/s on 2x 3090) or 64-128 GB Mac model',
  },
  {
    id: 'gpt-oss-120b',
    name: 'gpt-oss 120B (MoE MXFP4)',
    shortName: 'gpt-oss 120B',
    totalParamsB: 117.0,
    activeParamsB: 5.1,
    isMoE: true,
    layers: 36,
    kvAttentionType: 'GQA',
    kvMbPer1kTokensFp16: 72,
    q4WeightGB: 61.8,
    routedExpertsCount: 128,
    activeExpertsCount: 4,
    note: 'Native MXFP4 MoE: fits on 1x 128 GB Mac/DGX Spark and runs fast (~80 tok/s MLX)',
  },
  {
    id: 'deepseek-r1-671b',
    name: 'DeepSeek R1 671B (MoE MLA)',
    shortName: 'DeepSeek R1 671B',
    totalParamsB: 671.0,
    activeParamsB: 37.0,
    isMoE: true,
    layers: 61,
    kvAttentionType: 'MLA',
    kvMbPer1kTokensFp16: 69,
    q4WeightGB: 406.0,
    routedExpertsCount: 256,
    activeExpertsCount: 8,
    note: 'MLA shrinks KV cache >90% vs MHA; runs on 8x H100, 2x M3 Ultra 512G, or 512G EPYC + GPU',
  },
];

export interface GuideInterconnectTier {
  readonly id: string;
  readonly label: string;
  readonly shortLabel: string;
  readonly effectiveBwGBs: number;
  readonly latencyUsPerHop: number;
  readonly tpFriendly: boolean;
  readonly note: string;
}

export const GUIDE_INTERCONNECT_TIERS: readonly GuideInterconnectTier[] = [
  {
    id: 'nvlink',
    label: 'NVLink 4/5 (Datacenter)',
    shortLabel: 'NVLink',
    effectiveBwGBs: 450,
    latencyUsPerHop: 1.5,
    tpFriendly: true,
    note: 'Built for Tensor Parallelism: per-layer AllReduce is nearly invisible',
  },
  {
    id: 'pcie5',
    label: 'PCIe 5.0 x16 (Local Bus)',
    shortLabel: 'PCIe 5.0',
    effectiveBwGBs: 52,
    latencyUsPerHop: 5,
    tpFriendly: true,
    note: 'Fast enough for 2-4 GPU TP or MoE DMA streaming',
  },
  {
    id: 'pcie4',
    label: 'PCIe 4.0 x16 (Consumer GPU)',
    shortLabel: 'PCIe 4.0',
    effectiveBwGBs: 26,
    latencyUsPerHop: 7,
    tpFriendly: true,
    note: 'Standard desktop slot: ~38x slower than RTX 4090 internal VRAM',
  },
  {
    id: 'nic-200g',
    label: '200 GbE ConnectX-7 RDMA',
    shortLabel: '200G RDMA',
    effectiveBwGBs: 22,
    latencyUsPerHop: 8,
    tpFriendly: true,
    note: 'Connects 2x-4x DGX Spark nodes for viable vLLM TP=2/4',
  },
  {
    id: 'tb5',
    label: 'Thunderbolt 5 RDMA (120 Gbps)',
    shortLabel: 'TB5 RDMA',
    effectiveBwGBs: 10.5,
    latencyUsPerHop: 18,
    tpFriendly: true,
    note: 'Connects clustered Mac Studios with MLX distributed',
  },
  {
    id: 'tb4',
    label: 'Thunderbolt 4 / USB4 (40 Gbps)',
    shortLabel: 'TB4 / eGPU',
    effectiveBwGBs: 3.4,
    latencyUsPerHop: 45,
    tpFriendly: false,
    note: 'Fine when a model fits inside the eGPU; throttles heavily on spill or TP',
  },
  {
    id: 'eth-10g',
    label: '10 GbE Ethernet',
    shortLabel: '10GbE',
    effectiveBwGBs: 1.1,
    latencyUsPerHop: 75,
    tpFriendly: false,
    note: 'Use Pipeline Parallelism (--rpc / -pp) instead of Tensor Parallelism',
  },
  {
    id: 'eth-1g',
    label: '1 GbE Home LAN',
    shortLabel: '1GbE LAN',
    effectiveBwGBs: 0.11,
    latencyUsPerHop: 210,
    tpFriendly: false,
    note: 'TP collapses under 2x layers network syncs; PP only passes 1 activation per hop',
  },
];

/** Exact decimal-GB weight sizing formula matching llmVramEngine.ts */
export function estimateWeightGB(paramsB: number, bpw: number): number {
  return Math.round(((paramsB * bpw) / 8) * 10) / 10;
}

/** Exact single-stream memory-bound tok/s approximation matching SeeingML calibration */
export function estimateSingleStreamTokPerSec(
  activeWeightsGB: number,
  kvReadGB: number,
  bandwidthGBs: number,
  efficiency = 0.78,
): number {
  const bytesReadGB = Math.max(0.2, activeWeightsGB + kvReadGB);
  const raw = (bandwidthGBs * efficiency) / bytesReadGB;
  return Math.round(raw * 10) / 10;
}
