// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import type { EmbedId } from './embeds';
import { CPU_FAMILIES, GPU_PRESETS } from './hardwareCatalog';
import { INFERENCE_ENGINE_CATALOG } from './inferenceEngines';
import { MODEL_PRESETS } from './llmModels';
import { RETAIL_HARDWARE_BUILDS, VPS_CATALOG, VPS_PROVIDERS } from './vpsCatalog';

const GPU_PRESET_COUNT = GPU_PRESETS.length;
const CPU_FAMILY_COUNT = CPU_FAMILIES.length;
const MODEL_COUNT_LABEL = `${MODEL_PRESETS.length}+`;
const ENGINE_COUNT = INFERENCE_ENGINE_CATALOG.length;
const VPS_PROVIDER_COUNT = VPS_PROVIDERS.length;
const VPS_PLAN_COUNT = VPS_CATALOG.length;
const RETAIL_BUILD_COUNT = RETAIL_HARDWARE_BUILDS.length;

export interface ToolFaqItem {
  readonly question: string;
  readonly answer: string;
}

export interface ToolRelatedGuide {
  readonly slug: string;
  readonly title: string;
  readonly reason: string;
}

export interface InteractiveTool {
  readonly slug: string;
  readonly title: string;
  readonly shortTitle: string;
  readonly tagline: string;
  readonly description: string;
  readonly category: string;
  readonly applicationCategory: 'DeveloperApplication' | 'EducationalApplication';
  readonly badge: string;
  readonly status: 'live' | 'planned';
  readonly accent: string;
  readonly embedId?: EmbedId;
  readonly relatedLinks?: readonly string[];
  readonly highlights: readonly string[];
  readonly relatedGuides: readonly ToolRelatedGuide[];
  readonly seo: {
    readonly title: string;
    readonly description: string;
    readonly keywords: readonly string[];
    readonly ogImage: string;
    readonly ogImageAlt: string;
  };
  readonly faq: readonly ToolFaqItem[];
  readonly publishedAt: string;
  readonly updatedAt: string;
}

export const INTERACTIVE_TOOLS: readonly InteractiveTool[] = [
  {
    slug: 'llm-vram-calculator',
    title: 'LLM VRAM Calculator, KV Cache & GPU Planner',
    shortTitle: 'LLM VRAM Calculator',
    tagline: `Size exact VRAM, CPU RAM, KV cache cliffs, and tok/s across ${MODEL_COUNT_LABEL} 2026 models (or any Hugging Face repo), ${GPU_PRESET_COUNT} GPUs/Macs/CPUs, clusters, MoE streaming, and LoRA/QLoRA training.`,
    description: `Interactive LLM VRAM calculator, KV cache cliff visualizer, and GPU cluster planner for ${MODEL_COUNT_LABEL} curated models plus live Hugging Face safetensors import, llama.cpp GGUF, Strata MoE streaming, vLLM/SGLang/TensorRT-LLM, and LoRA/QLoRA/Full Fine-Tuning.`,
    category: 'LLM Systems & Hardware',
    applicationCategory: 'DeveloperApplication',
    badge: 'Live Tool · Embeddable',
    status: 'live',
    accent: 'var(--color-domain-7)',
    embedId: 'llm-vram-calculator',
    relatedLinks: ['https://seeingml.com/tools/llm-rig-lab/'],
    highlights: [
      `${MODEL_COUNT_LABEL} curated 2026 models across 11 families (Llama 4, Qwen 3.5/4, Gemma 4, DeepSeek V4, Nemotron 3.5, gpt-oss) + live Hugging Face config.json & safetensors header import`,
      `${GPU_PRESET_COUNT} hardware targets across RTX/AMD GPUs, Apple Silicon & Mac mini clusters (up to 64 nodes), DGX Spark, Strix Halo, CPU-only DDR5 & H200/B200/MI355X`,
      '14 quantizations (GGUF Q4_K_M/IQ2_S, NVFP4, MXFP4, FP8, AWQ), 6 runtimes with 1-click CLI commands, plus Strata & llama.cpp ClassLRU MoE streaming',
      'Exact MHA, GQA, SWA, Hybrid SSM/DeltaNet & MLA context cliffs up to 1M tokens, plus LoRA, QLoRA & Full Fine-Tuning with ZeRO-2/ZeRO-3 sharding',
    ],
    relatedGuides: [
      {
        slug: 'kv-cache-context-window',
        title: 'KV Cache & Context Window Explained',
        reason: 'See visually why long contexts hit sudden OOM cliffs and how GQA, SWA, MLA, FlashAttention, and Q4 KV shrink memory.',
      },
      {
        slug: 'llm-quantization',
        title: 'LLM Quantization & All 20+ Formats',
        reason: 'Decode Q4_K_M, IQ4_XS, NVFP4, MXFP4, AWQ, GPTQ, EXL3, MLX, and GGUF vs. Safetensors interactively.',
      },
      {
        slug: 'local-llm-hardware',
        title: 'How Local LLMs Use Hardware: VRAM & Bandwidth',
        reason: 'Understand why memory bandwidth (GB/s) governs tokens/sec and how VRAM, CPU RAM, and Apple Unified Memory compare.',
      },
      {
        slug: 'mixture-of-experts-moe',
        title: 'Mixture of Experts (MoE) & Expert Streaming',
        reason: 'Learn why 35B-A3B and 671B-A37B MoEs run fast and how 3-tier hot-expert caching fits them on 8-16 GB GPUs.',
      },
    ],
    seo: {
      title: 'LLM VRAM Calculator: KV Cache & GPU Planner | SeeingML',
      description:
        'Free LLM VRAM & GPU calculator for 145+ models + any Hugging Face repo. Size GGUF, NVFP4, KV cache cliffs, MoE streaming, CPU RAM, clusters & QLoRA.',
      keywords: [
        'llm vram calculator',
        'vram calculator',
        'vram calculator for llm',
        'llama.cpp calculate vram',
        'kv cache calculator',
        'ai model gpu calculator',
        'gpu llm calculator',
        'what llm can i run locally calculator',
        'how much vram do i need for llms',
        '8gb vram llm',
        'llm training calculator',
        'llm ram calculator',
        'Q4_K_M vram',
        'NVFP4 MXFP4 vram',
        'FP8 vs FP16 vram',
        'GQA vs MHA vs MLA kv cache',
        'QLoRA vram calculator',
        'MoE expert offloading calculator',
        'Hugging Face safetensors vram calculator',
        'Mac mini LLM cluster calculator',
      ],
      ogImage: 'https://seeingml.com/og/llm-vram-calculator.png',
      ogImageAlt: 'LLM VRAM Calculator: live GPU memory tank, 145+ models, Hugging Face safetensors import, and KV cache cliff chart on SeeingML',
    },
    faq: [
      {
        question: 'How much VRAM do I need to run an LLM locally?',
        answer:
          'Start with model weights: for 4-bit GGUF Q4_K_M, estimate roughly 0.57 to 0.61 GB per billion parameters including block scales (or 0.53 GB/B for native MXFP4/NVFP4, 1.0 GB/B for FP8, and 2.0 GB/B for FP16/BF16). Then add KV cache for your target context length and batch size, plus 0.5 to 1.5 GB for CUDA or Metal compute buffers. An 8B to 9B dense model in Q4_K_M takes roughly 5.8 to 7.4 GB at 8K context, while a 70B dense model takes roughly 42 to 46 GB.',
      },
      {
        question: 'What LLM can I run locally on an 8 GB, 16 GB, or 24 GB GPU?',
        answer:
          'On an 8 GB VRAM GPU (RTX 4060 / 4070 Laptop), 8B to 9B dense models like Llama 3.1 8B or Qwen 3.5 9B fit comfortably in Q4_K_M, and sparse 35B MoE models can stream via llama.cpp --moe-cache-mib with 16+ GB system RAM. On 16 GB (RTX 4060 Ti / 5070 Ti), 12B to 14B models (Qwen 3 14B, Phi-4 14B, Gemma 3 12B) run fast with long context or 8B QLoRA training. On 24 GB to 32 GB (RTX 3090 / 4090 / 5090), 30B to 32B dense models fit cleanly, and 125B to 180B ultra-sparse MoEs can stream hot experts using Strata or llama.cpp --n-cpu-moe with 64+ GB DDR5 RAM.',
      },
      {
        question: 'How does llama.cpp calculate VRAM for GGUF formats and MoE offloading?',
        answer:
          'GGUF stores weights in quantized super-blocks with per-block scale constants, so effective bits per weight (bpw) exceed the nominal bit width: Q4_K_M averages ~4.85 bpw, Q5_K_M ~5.7 bpw, Q6_K ~6.6 bpw, Q8_0 ~8.5 bpw, and dynamic 2-bit IQ2_S ~2.9 bpw (while keeping attention and shared tensors near 4.8 bpw). Total GPU VRAM equals GPU-resident layers (-ngl) plus KV cache (FP16, Q8_0, or Q4_0) plus scratch buffers. On MoE models, llama.cpp supports selective expert offloading (--n-cpu-moe) and mainline v1.0+ ClassLRU GPU expert caching (--moe-cache-mib), both modeled automatically here with copy-ready CLI commands.',
      },
      {
        question: 'How does Hugging Face Repo ID and safetensors auto-import work?',
        answer:
          'Paste any Hugging Face model Repo ID (such as Qwen/Qwen3.5-35B-A3B), a full huggingface.co URL, or raw config.json text. The planner reads config.json alongside Hub metadata and multi-shard safetensors headers directly in your browser to detect logical parameter counts, packed FP4x2 uint8 tensors and companion scale tensors, exact per-layer byte sizes, routed MoE expert pools, hybrid SSM/SWA/MLA attention geometry, and CPU-offloadable sparse lookup tables (such as Engram, N-gram, or Gemma 4 Per-Layer Embeddings).',
      },
      {
        question: 'Why does the KV cache explode at long context, and how do GQA, SWA, Hybrid SSM, and MLA stop it?',
        answer:
          'Every token in a conversation caches Key and Value tensors across attention layers so the model avoids recomputing earlier tokens. Classic Multi-Head Attention (MHA) stores full KV heads for every query head and hits a steep VRAM cliff. Grouped-Query Attention (GQA) shares KV heads across 4 to 8 query heads (4x to 8x smaller). Sliding Window Attention (SWA, used in Gemma 3/4 and Llama 4) caps local layers to a fixed window. Hybrid SSM / Linear Attention models (Nemotron 3, Granite 4 H, Qwen 3.5/4, Kimi Linear) replace 75% to 90% of KV layers with constant O(1) recurrent state, and DeepSeek MLA compresses Keys and Values into a 576-element latent vector.',
      },
      {
        question: 'Can I run large LLMs on CPU-only System RAM, Unified Memory Macs, or multi-node clusters?',
        answer:
          'Yes. Because sparse MoE models activate only a small fraction of parameters per token (such as 3B active out of 30B total), DDR5 system RAM can decode 15 to 60+ tok/s without a discrete GPU. On Apple Silicon Macs, AMD Strix Halo, and NVIDIA DGX Spark, the OS reserves a slice of unified memory by default (roughly 15% to 28%, tunable via macOS sysctl iogpu.wired_limit_mb or BIOS GTT settings). This planner also models multi-node clusters up to 64x Mac mini M4/M4 Pro (Exo / MLX over Thunderbolt 4/5 RDMA), 4x DGX Spark (200G ConnectX-7), and up to 64x x86 mini-PC DDR5 nodes.',
      },
      {
        question: 'How do Strata and llama.cpp ClassLRU dynamic MoE expert streaming work?',
        answer:
          'In ultra-sparse MoE architectures where 90% to 97% of weights live in routed experts, Strata and mainline llama.cpp ClassLRU (--moe-cache-mib) pin only the always-active non-expert backbone, resident KV cache, and reserve buffer inside GPU VRAM. Leftover VRAM becomes a dynamic cache holding the hottest routed experts; under Zipfian token-routing locality, cache hits execute at full GPU bandwidth while misses stream from pinned DDR5 Host RAM (or spill to NVMe if RAM is undersized).',
      },
      {
        question: 'How do NVFP4, MXFP4, FP8, AWQ, and GGUF Q4_K_M compare for VRAM and speed?',
        answer:
          'FP16/BF16 uses 16 bits per weight (2 bytes). FP8 halves weight memory to 8 bpw with near-lossless accuracy on Hopper, Ada, and Blackwell GPUs. Native 4-bit floating-point formats shrink further: OCP MXFP4 averages ~4.25 bpw (32-element microscaling, used natively by gpt-oss) and NVIDIA Blackwell NVFP4 averages ~4.5 bpw (16-element FP8 scales), while GPU serving quantizations AWQ and GPTQ-Int4 average ~4.5 bpw and llama.cpp GGUF Q4_K_M averages ~4.85 bpw. Hardware without native FP8 or FP4 tensor cores must dequantize to higher precision, which this calculator flags automatically.',
      },
      {
        question: 'Why do MoE models like Qwen 3 30B-A3B and DeepSeek V4 decode faster than dense models?',
        answer:
          'Single-stream LLM token generation is memory-bandwidth bound: each generated token requires streaming every active parameter plus the KV cache from memory. Mixture-of-Experts (MoE) models must hold all total parameters in VRAM or Host RAM, yet each token activates only a small subset of experts (for example 3.3B active out of 30.5B total in Qwen 3 30B-A3B, or 16B active out of 763B in DeepSeek V4.1 Flash). Reading 8x to 40x fewer bytes per token produces dramatically higher tokens per second on the exact same hardware.',
      },
      {
        question: 'How much extra VRAM do LoRA, QLoRA, and Full Fine-Tuning need with ZeRO-2 or ZeRO-3?',
        answer:
          'Training adds gradients, optimizer states (AdamW FP32 uses 8 bytes per trainable parameter, 8-bit AdamW uses 2 bytes, SGD uses 4 bytes), and saved forward activations. QLoRA freezes transformer linear layers in 4-bit NF4 while keeping embed_tokens, lm_head, and norms in BF16, cutting base weights nearly 4x compared to standard LoRA. Turning on Gradient Checkpointing and FlashAttention / Chunked Cross-Entropy cuts activation memory 5x to 8x, and multi-GPU ZeRO-2 or ZeRO-3 / FSDP shards optimizer states, gradients, and weights across GPUs while accounting for NCCL and all-gather overhead.',
      },
    ],
    publishedAt: '2026-12-06T00:00:00Z',
    updatedAt: '2026-12-10T00:00:00Z',
  },
  {
    slug: 'llm-rig-lab',
    title: 'LLM Simulation Lab: Rig Builder, Optimizer & Cost Planner',
    shortTitle: 'LLM Simulation Lab',
    tagline: `Simulate any GPU, multi-GPU, Mac, CPU, or mixed rig across ${GPU_PRESET_COUNT} hardware presets and ${ENGINE_COUNT} engines, rank ${MODEL_COUNT_LABEL} local LLMs, and compare 24/7 VPS vs buying new hardware.`,
    description: `Interactive local LLM hardware simulator, ${ENGINE_COUNT}-engine inference optimizer, ${MODEL_COUNT_LABEL} model catalog ranker, and 24/7 monthly VPS vs new retail hardware TCO planner across ${GPU_PRESET_COUNT} hardware presets, ${CPU_FAMILY_COUNT} everyday CPU families, and ${VPS_PROVIDER_COUNT} verified VPS providers.`,
    category: 'LLM Systems & Hardware',
    applicationCategory: 'DeveloperApplication',
    badge: 'Live Tool · Embeddable',
    status: 'live',
    accent: 'var(--color-domain-5)',
    embedId: 'llm-rig-lab',
    relatedLinks: ['https://seeingml.com/tools/llm-vram-calculator/'],
    highlights: [
      `${ENGINE_COUNT} audited inference engines (llama.cpp, Ollama, ik_llama.cpp, Strata, Basalt, MLX, ExLlamaV3, KTransformers, vLLM, SGLang, TensorRT-LLM) with 1-click CLI flags`,
      `${GPU_PRESET_COUNT} hardware presets and ${CPU_FAMILY_COUNT} everyday CPU families modeling mixed GPUs, Vulkan fallback, PCIe/OCuLink/eGPU clamping, and NUMA RAM`,
      `Rank ${MODEL_COUNT_LABEL} audited models (or any Hugging Face repo) on your rig with Pareto-optimal Speed, Quality, and Max Context recipes plus live latency waterfalls`,
      `Compare 24/7 monthly costs across ${VPS_PROVIDER_COUNT} verified VPS providers (${VPS_PLAN_COUNT} plans) against ${RETAIL_BUILD_COUNT} new-retail builds with electricity and payback timelines`,
    ],
    relatedGuides: [
      {
        slug: 'local-llm-engines',
        title: 'Local LLM Engines: Ollama, llama.cpp, MLX, Strata & Basalt',
        reason: 'Compare all 9 local and specialist runners visually, see what wraps llama.cpp, and pick the best engine for your rig.',
      },
      {
        slug: 'llm-serving-engines',
        title: 'Production Serving: vLLM vs. SGLang vs. TensorRT-LLM',
        reason: 'See PagedAttention, RadixAttention prefix trees, and why serving engines crush single-user runners at 16+ users.',
      },
      {
        slug: 'gpu-offloading-parallelism',
        title: 'GPU Offloading, Multi-GPU Splits & Clusters',
        reason: 'Visualize -ngl offload cliffs, Tensor vs. Pipeline Parallelism wire traffic, mixed-GPU splits, and 200G/TB5 clusters.',
      },
      {
        slug: 'llm-inference-prefill-decode',
        title: 'Prefill vs. Decode, Batching & Speculative Decoding',
        reason: 'Understand TTFT vs. tok/s rooflines, continuous batching, and how MTP / DFlash2 accelerates decode without quality loss.',
      },
    ],
    seo: {
      title: 'LLM Rig Lab: Local Hardware Optimizer & Planner | SeeingML',
      description:
        'Simulate any GPU, multi-GPU, Mac, CPU, or mixed rig. Find optimal inference settings, rank 145+ local LLMs, and compare 24/7 VPS vs buying new hardware.',
      keywords: [
        'llm rig lab',
        'llm simulation lab',
        'local llm hardware planner',
        'llm inference optimizer',
        'multi gpu llm simulator',
        'mixed gpu llama.cpp tensor split',
        'what llm can my pc run',
        'local llm vs vps cost calculator',
        '24/7 gpu vps vs buy hardware llm',
        'llama.cpp vs vllm vs sglang vs mlx',
        'egpu llm pcie bottleneck',
        'moe speculative decoding mtp',
        'ik_llama.cpp vs ktransformers',
        'strata basalt moe streaming',
      ],
      ogImage: 'https://seeingml.com/og/llm-rig-lab.png',
      ogImageAlt: 'LLM Simulation Lab: multi-GPU rig builder, 11-engine optimizer, 145+ local LLM ranker, and 24/7 VPS vs buy planner on SeeingML',
    },
    faq: [
      {
        question: 'What is the difference between the LLM Simulation Lab and the LLM VRAM Calculator?',
        answer:
          'The LLM VRAM Calculator focuses on single-model memory anatomy, interactive KV cache context cliffs up to 1M tokens, and LoRA/QLoRA/ZeRO-3 training budgets. The LLM Simulation Lab starts from your exact hardware rig (single GPU, heterogeneous multi-GPU, Mac, CPU-only, or mixed-vendor PCIe/eGPU setup) to solve for the fastest inference engine and flags across 11 engines, rank all 145+ local models on your rig, and compare 24/7 monthly VPS plans against buying new hardware.',
      },
      {
        question: 'Can I simulate mixed GPUs like an RTX 5090 paired with an RTX 3090 or an AMD card?',
        answer:
          'Yes. Add up to 8 identical or heterogeneous GPUs with per-slot PCIe, OCuLink, Thunderbolt eGPU, or NVLink connections. Same-vendor mixed cards (such as RTX 5090 + RTX 3090) compute exact --tensor-split layer shares and precision intersection warnings, while mixed-vendor combinations (such as NVIDIA + AMD) automatically detect that CUDA/ROCm engines cannot span across vendors and evaluate llama.cpp Vulkan fallback with realistic efficiency factors.',
      },
      {
        question: 'Why does the optimizer sometimes recommend using only my fastest GPU instead of all GPUs?',
        answer:
          'When pipeline-splitting layers sequentially across mismatched cards, effective decode bandwidth follows the weighted harmonic mean across active GPUs. If a model already fits comfortably inside a fast primary card (for example a 1,792 GB/s RTX 5090), spilling layers onto a slower secondary GPU (such as a 360 GB/s card) drags down tokens per second and adds inter-GPU transfer hops. The fastest-GPU-first packer keeps idle secondary cards out of the hot path unless extra VRAM is genuinely required.',
      },
      {
        question: 'How do PCIe lane clamps, OCuLink, and Thunderbolt eGPUs affect local LLM performance?',
        answer:
          'Each GPU slot is clamped to the physical minimum of the motherboard slot, the card hardware limit (for example an RTX 4060 wired for PCIe 4.0 x8), and the host CPU PCIe generation (such as older Xeon E5 hosts capped at PCIe 3.0). Pure in-VRAM models mostly pay a brief startup load penalty, whereas MoE expert streaming, CPU layer offloading, or multi-GPU activation hops over Thunderbolt 4 (~3.2 GB/s) or PCIe 3.0 x4 hit severe DMA latency walls shown directly in the latency waterfall.',
      },
      {
        question: 'Which of the 11 inference engines should I choose for my hardware?',
        answer:
          'Use llama.cpp for universal GGUF compatibility across NVIDIA, AMD, Intel, Apple, and CPU rigs (including mixed-vendor Vulkan and ClassLRU MoE caching). Pick MLX on Apple Silicon Macs for zero-copy Metal speed, Basalt or Strata for dynamic MoE expert streaming on NVIDIA/Blackwell GPUs, ExLlamaV3 for high-quality 2.5 to 4.5 bpw CUDA quants, ik_llama.cpp or KTransformers for hybrid AVX-512/AMX CPU+GPU MoE servers, and vLLM, SGLang, or TensorRT-LLM for batched Linux serving.',
      },
      {
        question: 'Why can Multi-Token Prediction (MTP) slow down MoE streaming on an 8 GB or 12 GB GPU?',
        answer:
          'Speculative decoding verifies d+1 tokens in parallel, which produces great speedups when a model sits comfortably in VRAM. On a tight VRAM MoE cache, however, the MTP draft head consumes 0.35 to 2.4 GB of VRAM directly out of the hot-expert cache pool, and verifying multiple tokens triggers the coupon-collector effect across routed experts. That expands unique expert reads per step and amplifies slow PCIe/RAM cache misses, which the Simulation Lab models and flags automatically.',
      },
      {
        question: 'How does the 24/7 Monthly VPS vs Buy New Hardware comparison calculate break-even?',
        answer:
          'Mode 3 runs the exact same physics engine across 29 verified monthly VPS and bare-metal plans from 5 providers (Database Mart, Contabo, Hostinger, Cherry Servers, and AlphaVPS) alongside 20 new-retail hardware builds. It models shared vCPU contention derating, legacy host PCIe/DDR ceilings, promotional vs renewal billing rates, upfront hardware cost, and continuous idle/load electricity at your $/kWh rate to show real cost per million tokens and exact break-even months.',
      },
      {
        question: 'How do I pick my CPU if I do not know whether it supports AVX-512 or AMX?',
        answer:
          'You never need to guess ISA flags or memory channels manually. Pick one of 9 everyday CPU families (such as Modern Standard Desktop, AMD Ryzen 7000/9000, Intel Core 12th to 14th Gen, or AMD EPYC Server), or type your exact processor name (like 7950X, i7-13700K, 5800X, or Xeon E5-2690 v2) into the Smart Chip Search box to infer DDR generation, channel count, PCIe host generation, SIMD class, and realistic host RAM bandwidth automatically.',
      },
    ],
    publishedAt: '2026-12-10T00:00:00Z',
    updatedAt: '2026-12-10T00:00:00Z',
  },
  {
    slug: 'confusion-matrix-calculator',
    title: 'Confusion Matrix Calculator: Precision, Recall, F1 & ROC-AUC',
    shortTitle: 'Confusion Matrix Calculator',
    tagline:
      'Calculate Precision, Recall/Sensitivity, Specificity, F1, MCC, LR+/LR-, and 95% Wilson CIs from counts or y_true/y_pred, or paste y_true/y_score for real ROC & PR curves.',
    description:
      'Visual confusion matrix, F1 score, sensitivity, specificity, MCC, Wilson 95% CI, and real empirical ROC-AUC / Precision-Recall calculator with interactive threshold sandbox and Markdown/CSV/Python/PNG exports.',
    category: 'Evaluation & Metrics',
    applicationCategory: 'EducationalApplication',
    badge: 'Live Tool · Embeddable',
    status: 'live',
    accent: 'var(--color-domain-4)',
    embedId: 'confusion-matrix-calculator',
    highlights: [
      'Direct 2x2, 3x3 & 4x4 calculator with Swap Rows/Cols + raw y_true/y_pred paste builder',
      'Paste y_true + y_score for exact empirical ROC-AUC, PR-AUC, Max F1 & Youden J cutoffs',
      'Sensitivity, Specificity, LR+/LR-, Gorodkin MCC, Prevalence & 95% Wilson confidence intervals',
      'Hover-to-Spotlight cell formulas, Visual Cutoff Sandbox + Markdown, CSV, Python sklearn & PNG export',
    ],
    relatedGuides: [
      {
        slug: 'imbalanced-data',
        title: 'Precision, Recall, F1 Score & Imbalanced Data',
        reason: 'Explore the 99% accuracy trap visually and see how thresholds reshape Precision, Recall, F1, and PR curves.',
      },
      {
        slug: 'logistic-regression',
        title: 'Logistic Regression & Classification Thresholds',
        reason: 'See how a sigmoid curve turns raw feature scores into probabilities before your decision gate splits them.',
      },
      {
        slug: 'decision-trees',
        title: 'Decision Trees & Split Impurity',
        reason: 'Understand how tree leaves output class proportions that feed straight into a confusion matrix.',
      },
      {
        slug: 'cross-validation',
        title: 'Cross-Validation & K-Fold Evaluation',
        reason: 'Learn why averaging F1 and ROC-AUC across stratified folds prevents lucky test-split illusions.',
      },
    ],
    seo: {
      title: 'Confusion Matrix & F1 Score Calculator | SeeingML',
      description:
        'Free confusion matrix, F1, sensitivity, specificity & ROC-AUC calculator. Paste y_true/y_score or 2x2/3x3/4x4 counts for Wilson CIs, PR curves, CSV & Python.',
      keywords: [
        'confusion matrix calculator',
        'f1 score calculator',
        'f1 score calculation',
        'how to calculate f1 score',
        'precision calculator',
        'recall calculator',
        'sensitivity specificity calculator',
        'accuracy calculator',
        'confusion matrix accuracy',
        '3x3 confusion matrix',
        'roc auc calculator',
        'precision recall calculator',
        'accuracy precision recall f1 score formula',
        'precision_recall_fscore_support',
        'matthews correlation coefficient calculator',
        'youden j calculator',
        'how to read a roc curve',
      ],
      ogImage: 'https://seeingml.com/og/confusion-matrix-calculator.png',
      ogImageAlt: 'Confusion Matrix Calculator: interactive 2x2/3x3/4x4 matrix, F1 score, Wilson CI, and ROC-AUC curve on SeeingML',
    },
    faq: [
      {
        question: 'How do I calculate F1 score from a confusion matrix step by step?',
        answer:
          'First find Precision = TP / (TP + FP) and Recall = TP / (TP + FN). Then take their harmonic mean: F1 = 2 * (Precision * Recall) / (Precision + Recall), which simplifies directly to 2 * TP / (2 * TP + FP + FN). For example, if TP = 45, FP = 5, and FN = 10, Precision = 45/50 = 90.0%, Recall = 45/55 = 81.8%, and F1 = 90 / 105 = 0.857.',
      },
      {
        question: 'What is a good F1 score or ROC-AUC score?',
        answer:
          'It depends heavily on domain difficulty and class imbalance. As a rule of thumb, ROC-AUC of 0.50 is random guessing, 0.70 to 0.80 is fair, 0.80 to 0.90 is strong, and above 0.90 is excellent. For F1 on balanced data, above 0.80 is typically solid; on rare events (such as 1% fraud), an F1 of 0.45 to 0.65 can already represent high business value. Always compare against a simple baseline and report 95% confidence intervals on small test sets.',
      },
      {
        question: 'What is the difference between Sensitivity and Specificity?',
        answer:
          'Sensitivity (also called Recall or True Positive Rate) measures how well a test catches actual positives: TP / (TP + FN). Specificity (True Negative Rate) measures how well a test clears actual negatives without false alarms: TN / (TN + FP). High-sensitivity tests are used to rule out disease when negative (low LR-), while high-specificity tests help confirm disease when positive (high LR+).',
      },
      {
        question: 'What is a confusion matrix and how do you read it?',
        answer:
          'A confusion matrix compares what a classifier predicted against ground truth. Machine learning tools like scikit-learn place Actual Truth in rows and Predictions in columns, while some medical textbooks place Actual Disease in columns and Test Results in rows (use the Swap Rows/Cols button above to match your convention). Correct calls always sit on the main diagonal (TP and TN), while mistakes sit off the diagonal (FP and FN).',
      },
      {
        question: 'What is the difference between Precision and Recall?',
        answer:
          'Precision (PPV) asks: out of every item flagged positive, what fraction was genuinely positive (TP / (TP + FP))? Recall (Sensitivity / TPR) asks: out of every real positive case in the dataset, what fraction did the model catch (TP / (TP + FN))? Raising the decision cutoff usually increases Precision while lowering Recall.',
      },
      {
        question: 'Why does F1 score use the harmonic mean instead of a simple average?',
        answer:
          'A simple arithmetic average lets a broken classifier cheat: predicting every item positive gives 100% Recall and 1% Precision on rare fraud, averaging 50.5%. The harmonic mean 2 * P * R / (P + R) heavily penalizes lopsided scores, collapsing that same classifier down to an F1 of 0.02 so both Precision and Recall must stay strong.',
      },
      {
        question: 'When should I use ROC-AUC vs a Precision-Recall curve on imbalanced data?',
        answer:
          'Use ROC-AUC when classes are roughly balanced or when both False Positive Rate and True Positive Rate matter equally. When positives are rare (such as 1% bank fraud), huge True Negative counts keep FPR artificially tiny, making ROC-AUC look optimistic (~0.95). A Precision-Recall curve ignores True Negatives and immediately exposes true alert quality against the class prevalence baseline.',
      },
      {
        question: 'How do Macro, Micro, and Weighted F1 differ on a 3x3 or 4x4 confusion matrix?',
        answer:
          'Macro F1 averages each class F1 equally regardless of class size, so rare classes have full voice. Weighted F1 weights each class by its actual support, so majority classes dominate the number. Micro F1 pools all True Positives, False Positives, and False Negatives globally before dividing, which equals overall Accuracy for single-label multi-class classification.',
      },
      {
        question: 'What does Matthews Correlation Coefficient (MCC) measure?',
        answer:
          'MCC produces a single correlation score between -1 (total disagreement), 0 (random guessing), and +1 (perfect predictions) using all four quadrants of the confusion matrix (TP, FP, FN, TN). Unlike Accuracy or even F1, MCC only scores high when the classifier performs well on both positive and negative classes simultaneously, making it one of the most reliable summaries for imbalanced datasets.',
      },
      {
        question: 'How do I reproduce these confusion matrix metrics in Python scikit-learn?',
        answer:
          'Use sklearn.metrics.confusion_matrix(y_true, y_pred) to build the matrix and precision_recall_fscore_support(y_true, y_pred, average=None) or classification_report(y_true, y_pred) for per-class Precision, Recall, F1, and support. For probability scores, call roc_auc_score(y_true, y_score) and average_precision_score(y_true, y_score). Click Copy Python inside the tool above to copy a runnable script pre-filled with your exact numbers.',
      },
    ],
    publishedAt: '2026-12-06T00:00:00Z',
    updatedAt: '2026-12-08T00:00:00Z',
  },
  {
    slug: 'token-context-budgeter',
    title: 'Token & Context Window Budgeter',
    shortTitle: 'Token Budgeter',
    tagline: 'Compare BPE tokenization cost, system prompt overhead, and RAG context budgets side by side.',
    description: 'Interactive token counter and API context window cost visualizer.',
    category: 'LLM Systems & Hardware',
    applicationCategory: 'DeveloperApplication',
    badge: 'Coming Next',
    status: 'planned',
    accent: 'var(--color-domain-3)',
    highlights: ['Live prompt vs RAG vs output token slices', 'Multi-model cost and latency breakdown'],
    relatedGuides: [],
    seo: {
      title: 'Token & Context Window Budgeter | SeeingML',
      description: 'Compare tokenization and context budgets visually.',
      keywords: ['token budgeter'],
      ogImage: 'https://seeingml.com/og/tools.png',
      ogImageAlt: 'SeeingML Interactive Tools',
    },
    faq: [],
    publishedAt: '2026-12-06T00:00:00Z',
    updatedAt: '2026-12-08T00:00:00Z',
  },
  {
    slug: 'vector-ram-estimator',
    title: 'Vector Database RAM & Index Planner',
    shortTitle: 'Vector RAM Planner',
    tagline: 'Size HNSW, IVF-Flat, SQ8, and Product Quantization memory budgets from 100K to 100M embeddings.',
    description: 'Interactive memory sizing calculator for Qdrant, pgvector, Milvus, and FAISS.',
    category: 'RAG & Search Infrastructure',
    applicationCategory: 'DeveloperApplication',
    badge: 'Coming Next',
    status: 'planned',
    accent: 'var(--color-domain-4)',
    highlights: ['Exact HNSW graph edge overhead sizing', 'SQ8 vs PQ vs Binary quantization savings'],
    relatedGuides: [],
    seo: {
      title: 'Vector Database RAM & Index Planner | SeeingML',
      description: 'Estimate vector database RAM across HNSW, IVF, and PQ.',
      keywords: ['vector database ram calculator'],
      ogImage: 'https://seeingml.com/og/tools.png',
      ogImageAlt: 'SeeingML Interactive Tools',
    },
    faq: [],
    publishedAt: '2026-12-06T00:00:00Z',
    updatedAt: '2026-12-08T00:00:00Z',
  },
] as const;

export const LIVE_TOOLS = INTERACTIVE_TOOLS.filter((t) => t.status === 'live');
export const PLANNED_TOOLS = INTERACTIVE_TOOLS.filter((t) => t.status === 'planned');

export function getToolBySlug(slug: string): InteractiveTool | undefined {
  return INTERACTIVE_TOOLS.find((t) => t.slug === slug);
}
