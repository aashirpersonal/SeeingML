// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { GpuPreset } from '../data/hardwareCatalog';
import type { ModelPreset } from '../data/llmModels';
import { type DenseArchitecture, uniformAttention } from './cache';
import { GIB } from './residentMemory';

export const ARC_DPAS_BUILD = 11980; // ggml-org/llama.cpp #31125

export function validArcBuild(build: unknown): build is number {
  return typeof build === 'number' && Number.isInteger(build) && build >= 8000 && build <= 99999;
}

interface HybridDecode {
  gpu: ArcKvRead['gpu'];
  model: ModelPreset;
  engine: string;
  backend: string;
  quant: string | undefined;
  build?: number;
  windows?: boolean;
  precision: string | undefined;
  depth: number;
}

/**
 * Single-sequence resident llama.cpp decode. Callers exclude speculative,
 * multi-device, offloaded and custom-bandwidth paths. The build selects
 * historical weight kernels independently of the legacy attention toggle.
 * Keep the independent weight, dispatch and attention terms separate.
 */
export function arcHybridDecode({
  gpu, model, engine, backend, quant, build, windows, precision, depth,
}: HybridDecode) {
  if (
    engine !== 'llamacpp' || gpu.vendor !== 'intel' || gpu.arch !== 'xe2' ||
    (gpu.gpusPerBoard ?? 1) !== 1 ||
    (backend !== 'sycl' && backend !== 'sycl_legacy' && backend !== 'vulkan') ||
    (build !== undefined && !validArcBuild(build)) ||
    (precision !== 'fp16' && precision !== 'q4' && precision !== 'q8') ||
    !Number.isFinite(depth) || depth < 0 ||
    model.attentionType !== 'gqa' || model.attentionLayerRatio !== 0.25 ||
    model.headDim !== 256 || model.swaWindow || model.sparseAttnTopK ||
    model.kvEffectiveLayers || model.kvNativeBytesPerElem || model.sparseTableParamsB ||
    model.kvGlobalLayers !== undefined || model.kvLocalLayers !== undefined ||
    (model.recurrentLayers !== undefined && model.recurrentLayers !== model.layers * 0.75)
  ) return;

  // Limit this empirical model to the measured 3:1 DeltaNet layouts.
  const small = !model.isMoE && model.layers === 32 && model.numHeads === 16 &&
    model.numKvHeads === 4 && (model.hiddenDim === 2560 || model.hiddenDim === 4096);
  const dense = !model.isMoE && model.layers === 64 && model.numHeads === 24 &&
    model.numKvHeads === 4 && model.hiddenDim === 5120;
  const moe = model.isMoE && model.layers === 40 && model.numHeads === 16 &&
    model.numKvHeads === 2 && model.hiddenDim === 2048 &&
    model.numExperts === 256 && model.expertsPerTok === 8;
  const b70 = gpu.id === 'arc-pro-b70-32';
  if (!b70 && gpu.id !== 'arc-b580-12' && gpu.id !== 'arc-pro-b60-24') return;
  const format = model.gguf?.quantId ?? quant;
  const sycl = backend !== 'vulkan';
  const version = build ?? Infinity;

  let stream: number;
  let extraPerLayerOhMs: number;
  // #21527 is specific to SYCL. For Vulkan the slow weight path is
  // supported by early measurements through b8657, with no known fix tag.
  // Do not infer a Vulkan speedup from the SYCL merge.
  const earlyWeights = sycl ? version < 8685 : version <= 8657;
  if ((small || (b70 && dense)) && format === 'q8_0' && earlyWeights) {
    // Pre-reorder SYCL and contemporaneous Vulkan: 21–24% stream
    // utilization on 9B/27B, not the Q4 path. See llama.cpp #21517/#21527.
    stream = sycl ? 0.23 : 0.26;
    extraPerLayerOhMs = 0.006;
  } else if (
    (small && sycl && format === 'q8_0') ||
    (b70 && dense && (format === 'q4_k_m' || format === 'q5_k_m' || format === 'q6_k' || format === 'q8_0'))
  ) {
    // Early Q4 reports run at ~40–55% of peak. Newer single-card
    // measurements reach ~70% (#26643, #32456), including state updates.
    stream = earlyWeights ? (sycl ? 0.5 : 0.42) : 0.72;
    extraPerLayerOhMs = 0.006;
  } else if (b70 && moe && (format === 'q4_k_m' || format === 'q5_k_m')) {
    // tg128 with mixed K weights on Arc Pro B70. #21920 collapsed
    // eight launches per projection into one and removed a host sync.
    // (1/33.31 - 1/45.95) * 1000 / 40 = 0.206 ms saved per block.
    // #24452 adds reordered Q6_K down projections (~0.02 ms/block).
    stream = 0.62;
    // Do not apply a Linux Mesa dispatch penalty to Intel's Windows ICD.
    // The same B70 and Q4_K_XL measured ~101 tok/s on Windows and 44–81
    // on Linux. Windows uses the standard fine-grained hybrid overhead.
    // https://forum.level1techs.com/t/thoughts-from-existing-b70-users/248928/29
    extraPerLayerOhMs = sycl ? 0.085 : windows ? 0.008 + 0.006 : 0.12;
    if (sycl && version < 9664) extraPerLayerOhMs += 0.02;
    if (sycl && version < 8896) extraPerLayerOhMs += 0.206;
  } else return;

  // Net scan time per occupied position and *full-attention* block.
  // The other three blocks have fixed recurrent state. At head size 256
  // the vector path can be latency-bound well before exhausting DRAM.
  // #26581 (Vulkan FA), #26689 (SYCL VEC / TILE), r/LocalLLM/1uzspbo.
  let ns = 0;
  if (b70 && (moe || dense)) {
    // Limit the high Vulkan latency to builds preceding the Xe-specific
    // kernels (#24406). The later Linux B70 results in #35083 are much
    // closer to bandwidth-limited. Driver-specific paths remain unknown.
    if (!sycl) ns = version < 11111 ? 25 * model.numKvHeads : 0;
    else if (precision === 'fp16') ns = moe ? 50 : 28;
    else if (version < 10670) ns = moe ? 54 : 100;
    else if (version < ARC_DPAS_BUILD || backend === 'sycl_legacy') ns = moe ? 16 : 42;
    // Newer DPAS scan times for this layout are not calibrated.
  }
  return {
    weightGiBs: gpu.bandwidthGBs * 1e9 * stream / GIB,
    extraPerLayerOhMs,
    scanFloorSec: depth * model.layers * model.attentionLayerRatio * ns * 1e-9,
  };
}

// Effective fraction of peak GB/s from delta KV bytes / delta seconds per token
// at fixed weights. The native Q4 scan depends strongly on the query head count
// for eight KV heads. No second depth was reported for the 40-head Q8 case.
// https://www.reddit.com/r/IntelArc/comments/1x810ua/comment/phnosfg/
// https://github.com/ggml-org/llama.cpp/pull/31125
const SCAN_FRACTIONS = {
  q4: {
    32: { sycl: 0.39, sycl_legacy: 0.071 },
    40: { sycl: 0.39, sycl_legacy: 0.024 },
  },
  q8: {
    32: { sycl: 0.272, sycl_legacy: 0.157 },
    40: undefined,
  },
} as const;

interface ArcKvRead {
  readonly gpu: Pick<GpuPreset, 'id' | 'vendor' | 'arch' | 'bandwidthGBs' | 'gpusPerBoard'>;
  readonly model: Pick<ModelPreset, keyof DenseArchitecture>;
  readonly backend: string | undefined;
  readonly engine: string | undefined;
  readonly precision: string | undefined;
  readonly vramKvReadGB: number; // GiB of active K + V, including block scales
  readonly effectiveGpuBWGiBs: number;
  readonly attentionComputeSec: number;
}

/**
 * GPU KV read time for a single sequence with fully resident attention on one GPU.
 * The caller adds attention compute separately. Other paths retain the bandwidth estimate.
 */
export function arcKvReadSeconds({
  gpu,
  model,
  backend,
  engine,
  precision,
  vramKvReadGB,
  effectiveGpuBWGiBs,
  attentionComputeSec,
}: ArcKvRead): number {
  const generic = vramKvReadGB / effectiveGpuBWGiBs;
  if (
    engine !== 'llamacpp' ||
    (backend !== 'sycl' && backend !== 'sycl_legacy') ||
    (precision !== 'q4' && precision !== 'q8') ||
    gpu.vendor !== 'intel' ||
    gpu.arch !== 'xe2' ||
    (gpu.gpusPerBoard ?? 1) !== 1 ||
    (gpu.id !== 'arc-pro-b60-24' && gpu.id !== 'arc-b580-12') ||
    model.attentionType !== 'gqa' ||
    model.headDim !== 128 ||
    model.numKvHeads !== 8 ||
    (model.numHeads !== 32 && model.numHeads !== 40) ||
    model.recurrentLayers ||
    model.kvNativeBytesPerElem ||
    !uniformAttention(model)
  ) {
    return generic;
  }

  const fraction = SCAN_FRACTIONS[precision][model.numHeads]?.[backend];
  if (!fraction) return generic;
  const scanSec = (vramKvReadGB * GIB) / (gpu.bandwidthGBs * 1e9 * fraction);
  // The measured slope includes compute. Never make the GPU beat its read-time floor.
  return Math.max(generic, scanSec - attentionComputeSec);
}
