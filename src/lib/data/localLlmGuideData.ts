// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Small teaching cases. All usable capacities, rates and scale factors below
// are scenario inputs, separate from predictions in the planning tools.

export const GUIDE_HARDWARE_TIERS = [
  { name: 'DDR5 host', total: 64, budget: 54, bandwidth: 75 },
  { name: 'RTX 4060', total: 8, budget: 6.9, bandwidth: 272 },
  { name: 'RTX 5060 Ti', total: 16, budget: 14.9, bandwidth: 448 },
  { name: 'RTX 3090', total: 24, budget: 23, bandwidth: 936 },
  { name: 'RTX 4090', total: 24, budget: 23, bandwidth: 1008 },
  { name: 'RTX 5090', total: 32, budget: 31, bandwidth: 1792 },
  { name: 'RX 7900 XTX', total: 24, budget: 23, bandwidth: 960 },
  { name: 'M4 Max', total: 128, budget: 96, bandwidth: 546 },
  { name: 'DGX Spark', total: 128, budget: 108, bandwidth: 273 },
  { name: 'H100 SXM', total: 80, budget: 72, bandwidth: 3350 },
] as const; // GiB capacity, GiB available, decimal GB/s

// These dense shapes are teaching budgets. Packed weights are assumptions,
// not measurements of any specific GGUF. KV is the full-attention FP16 payload.
export const GUIDE_REFERENCE_MODELS = [
  { name: '8B', params: 8, packedGiB: 4.52, kvKiB: 128 },
  { name: '32B', params: 32.8, packedGiB: 19.9, kvKiB: 256 },
  { name: '70B', params: 70.6, packedGiB: 39.86, kvKiB: 320 },
  { name: '1B', params: 1, packedGiB: 0.57, kvKiB: 32 },
  { name: '3B', params: 3, packedGiB: 1.69, kvKiB: 64 },
  { name: '14B', params: 14, packedGiB: 7.9, kvKiB: 192 },
] as const;

export function deskBudget(
  model: (typeof GUIDE_REFERENCE_MODELS)[number],
  packed: boolean,
  tokens: number,
) {
  const weights = packed ? model.packedGiB : (model.params * 1e9 * 2) / 2 ** 30;
  const kv = (model.kvKiB * tokens) / 2 ** 20;
  const runtime = 0.5;
  return { weights, kv, runtime, total: weights + kv + runtime };
}

// Worked averages in bits per weight, not guaranteed by the suffix.
// https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
function tag(label: string, bpw: number, parts: string[]) {
  return { label, bpw, parts };
}
export const GUIDE_QUANT_VARIANTS = [
  tag('Q4_K_M', 4.85, ['Q4|Four-bit family', 'K|Block layout', 'M|Medium mixed recipe']),
  tag('IQ4_XS', 4.25, ['IQ4|Nonuniform four-bit codes', 'XS|Compact variant']),
  tag('Q8_0', 8.5, ['Q8|Eight-bit weights', '0|Block format with scale']),
  tag('Q5_K_M', 5.7, ['Q5|Five-bit family', 'K|Block layout', 'M|Medium mixed recipe']),
  tag('Q6_K', 6.6, ['Q6|Six-bit family', 'K|Block layout']),
  tag('Q4_K_S', 4.58, ['Q4|Four-bit family', 'K|Block layout', 'S|Small recipe']),
  tag('Q3_K_M', 3.9, ['Q3|Three-bit family', 'K|Block layout', 'M|Medium mixed recipe']),
  tag('Q2_K', 3, ['Q2|Two-bit family', 'K|Block layout']),
  tag('IQ3_XXS', 3.1, ['IQ3|Three-bit family', 'XXS|Very compact variant']),
  tag('IQ2_S', 2.5, ['IQ2|Two-bit family', 'S|Small variant']),
  tag('IQ1_S', 1.75, ['IQ1|Low-bit codebook', 'S|Small variant']),
  tag('FP32', 32, ['FP|Floating point', '32|Four bytes per value']),
  tag('FP16', 16, ['FP|Floating point', '16|Two bytes per value']),
  tag('FP8', 8, ['FP|Floating point', '8|One byte before scales']),
  tag('NVFP4', 4.5, ['NV|NVIDIA block scaling', 'FP4|Four-bit floating point']),
  tag('MXFP4', 4.25, ['MX|Microscaling', 'FP4|Four-bit floating point']),
  tag('AWQ', 4.5, ['AWQ|Activation-aware weight quantization', '4-bit|Example packing choice']),
  tag('GPTQ', 4.5, ['GPTQ|Post-training quantization method', '4-bit|Example packing choice']),
  tag('EXL3', 4, ['EXL3|ExLlamaV3 format', '4 bpw|Example target average']),
  tag('MLX 4-bit', 4.5, ['MLX|Runtime ecosystem', '4-bit|Example grouped quantization']),
] as const;

// Each profile describes an example route, never a claim about every build.
function route(
  name: string,
  app: string,
  engine: string,
  file: string,
  hardware: string,
  check: string,
  href: string,
) {
  return { name, app, engine, file, hardware, check, href };
}
export const GUIDE_ENGINE_PROFILES = [
  route(
    'Ollama',
    'Ollama CLI',
    'llama.cpp',
    'GGUF',
    'CPU or supported GPU',
    'The service can reuse a loaded runner for the next request.',
    'https://docs.ollama.com/import',
  ),
  route(
    'Basalt',
    'Basalt server',
    'Basalt',
    '.basalt pack',
    'Two Blackwell GPUs',
    'In Qwen4 NVFP4 peer mode, a second GPU can hold experts and take on prompt layers.',
    'https://github.com/jesdga95/basalt',
  ),
  route(
    'llama.cpp',
    'llama-server',
    'llama.cpp',
    'GGUF',
    'CPU or supported GPU',
    'Run the server directly to control which layers the GPU computes.',
    'https://github.com/ggml-org/llama.cpp',
  ),
  route(
    'Strata',
    'Strata server',
    'Strata',
    'Selected GGUF',
    'Supported host and GPU',
    'On the Qwen3.6 split path, both processors contribute to one token.',
    'https://github.com/Niko1221/Strata',
  ),
  route(
    'LM Studio',
    'LM Studio',
    'llama.cpp',
    'GGUF',
    'CPU or supported GPU',
    'LM Studio is calling llama.cpp. Switch to the Apple MLX path to change the engine.',
    'https://lmstudio.ai/docs/app',
  ),
  route(
    'MLX LM',
    'mlx_lm',
    'MLX',
    'MLX safetensors',
    'Apple silicon',
    'Choose compatible MLX weights. CPU and GPU allocations draw on one memory pool.',
    'https://github.com/ml-explore/mlx-lm',
  ),
  route(
    'ExLlamaV3',
    'Python',
    'ExLlamaV3',
    'EXL3',
    'Supported CUDA GPU',
    'Check the kernel requirements. Expert offload and KV offload are separate capabilities.',
    'https://github.com/turboderp-org/exllamav3',
  ),
  route(
    'ik_llama.cpp',
    'Fork CLI',
    'ik_llama.cpp',
    'Selected GGUF',
    'Compatible CPU or GPU',
    'Match the quantization to the fork and build.',
    'https://github.com/ikawrakow/ik_llama.cpp',
  ),
  route(
    'KTransformers',
    'Python',
    'KTransformers',
    'Model-specific weights',
    'Compatible CPU + GPU',
    'Check CPU instruction support, RAM and the documented placement.',
    'https://github.com/kvcache-ai/ktransformers',
  ),
  route(
    'vLLM',
    'vLLM API',
    'vLLM',
    'Supported safetensors',
    'Supported accelerator',
    'Inspect the cache block size and simultaneous requests.',
    'https://docs.vllm.ai/en/latest/',
  ),
  route(
    'SGLang',
    'SGLang API',
    'SGLang',
    'Supported safetensors',
    'Supported accelerator',
    'Measure reuse with realistic branches.',
    'https://github.com/sgl-project/sglang',
  ),
  route(
    'TensorRT-LLM',
    'Server',
    'TensorRT-LLM',
    'Supported checkpoint',
    'Supported NVIDIA GPU',
    'Check precision and kernel support.',
    'https://github.com/NVIDIA/TensorRT-LLM',
  ),
] as const;

export const GUIDE_INTERCONNECT_TIERS = [
  { label: 'NVLink', gbps: 450, us: 1.5 },
  { label: 'PCIe 5 x16', gbps: 52, us: 5 },
  { label: 'PCIe 4 x16', gbps: 26, us: 7 },
  { label: '200G RDMA', gbps: 22, us: 8 },
  { label: 'Thunderbolt 5', gbps: 8, us: 18 },
  { label: 'Thunderbolt 4', gbps: 3.4, us: 45 },
  { label: '10 GbE', gbps: 1.1, us: 75 },
  { label: '1 GbE', gbps: 0.11, us: 210 },
] as const; // illustrative effective GB/s and microseconds per exchange

export const guideStyle = {
  frame:
    'not-prose my-7 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-sm text-[var(--color-text)]',
  heading:
    'px-4 py-3 sm:px-6 bg-[var(--color-bg-elevated)] border-b border-[var(--color-border)] font-semibold',
  stage: 'm-4 sm:m-6 space-y-4',
  row: 'flex flex-wrap items-center gap-2',
  option:
    'min-h-10 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-xs font-semibold cursor-pointer hover:border-[var(--color-accent)] aria-pressed:border-[var(--color-accent)] aria-pressed:bg-[var(--color-accent)]/15 aria-pressed:text-[var(--color-accent-text)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] disabled:opacity-50 disabled:cursor-default',
  note: 'text-xs leading-relaxed text-[var(--color-text-muted)]',
  caption:
    'border-t border-[var(--color-border)] bg-[var(--color-bg)] px-4 py-3 sm:px-6 leading-relaxed text-[var(--color-text)]',
  metric: 'text-xl sm:text-2xl font-semibold tracking-tight tabular-nums',
  track: 'relative flex h-7 w-full rounded-md bg-[var(--color-border-subtle)]',
  slider: 'w-full h-8 cursor-pointer accent-[var(--color-accent)]',
} as const;
