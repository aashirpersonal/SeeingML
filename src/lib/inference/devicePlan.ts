// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { cpuExecutionProfile } from './llamaCpu';
import { cudaPromptProfile } from './llamaCudaGraph';
import {
  type DenseArchitecture as Architecture,
  uniformAttention,
  estimateCacheBytes,
  kvElementsPerTokenPerLayer,
  type KvPrecisionId,
} from './cache';
import { evaluateHostMemory, type HostMemory } from './hostMemory';
import {
  GIB,
  deviceBudget,
  runtimeBudget,
  evaluateResidentMemory,
  largestFittingContext,
  type ResidentMemory,
} from './residentMemory';
import { estimateWorkspaceBytes } from './workspace';
import type { WeightBuckets } from './weights';
import { llamaWeightLayout, llamaCacheLayout, llamaPlanIssue } from './llamaLayers';
import {
  llamaCacheLength,
  llamaWorkspaceAllowance,
  llamaKvConversionPerCell,
  type LlamaGpu,
  planLlamaWorkspace,
  type LlamaWorkspace,
} from './llamaWorkspace';
import { usesPaddedBuffers } from './llamaAllocation';

interface Device {
  readonly gpu?: LlamaGpu;
  readonly slotIndex: number;
  readonly rawVramGB: number;
  readonly osReserveGB: number;
  readonly bandwidthGBs: number;
}

interface Request {
  readonly model: Architecture;
  readonly weights: WeightBuckets;
  readonly devices: readonly Device[];
  readonly engine: {
    readonly id: string;
    readonly vramRuntimeOverheadGB: number;
    readonly kvPagingOverheadPct: number;
  };
  readonly contextLength: number;
  readonly batchSize: number;
  readonly precision: KvPrecisionId;
  readonly prefixShare: number;
  readonly utilization: number;
  readonly hostGiB: number | null;
  readonly hostLayers?: number;
}

export interface DevicePlan {
  readonly kind: 'layer' | 'tensor';
  readonly devices: readonly {
    readonly slotIndex: number;
    readonly layerCount: number;
    readonly memory: ResidentMemory;
  }[];
  readonly hostLayers: number;
  readonly hostWeightsBytes: number;
  /** Cache on all repeating blocks. Excludes shared host rotation tables. */
  readonly blockCacheBytes: number;
  readonly host: HostMemory | null;
  readonly allocatedTokensPerSequence: number;
  readonly kvReplication: number;
  readonly replicatedProjectionBytes: number;
  readonly weightsBytes: number;
  readonly cacheBytes: number;
  readonly workspace: LlamaWorkspace | null;
  readonly workspaceBytes: number;
  readonly requiredBytes: number;
  readonly usableBytes: number;
  readonly limitingSlot: number;
  readonly marginBytes: number;
  readonly maxUtilization: number;
  readonly status: 'fit' | 'tight' | 'oom';
  readonly maxContext: number;
}

// GQA splits complete KV heads or replicates each KV head on an equal group of ranks.
export function tensorIssue(model: Architecture, ranks: number): string | null {
  if (ranks < 2 || !uniformAttention(model)) return null;
  const kv =
    model.attentionType === 'mqa'
      ? 1
      : model.attentionType === 'mha'
        ? model.numHeads
        : model.numKvHeads;
  if (model.numHeads % ranks !== 0 || (kv % ranks !== 0 && ranks % kv !== 0)) {
    return `Cannot evenly distribute ${model.numHeads} attention heads and ${kv} KV heads across ${ranks} tensor ranks.`;
  }
  return null;
}

// Split integer totals without accumulating rounding error. Remainder bytes
// go to the first ranks. Every prefix is monotone as its allocation grows.
function equalPart(total: number, count: number, index: number) {
  return Math.floor(total / count) + (index < total % count ? 1 : 0);
}

// Discrete layer placement uses one extra unit for the output projection.
// On identical cards use the same cumulative boundaries as equal split ratios
// in llama.cpp (upper_bound). On uneven cards prefer the faster cards, while
// reserving a complete repeating layer for every participating device.
function chooseLayers(
  devices: readonly Device[],
  caps: number[],
  layers: number,
  base: number,
  perLayer: number,
  output: number,
): number[] {
  const count = devices.length;
  // Exactly one unit per card. The last card only runs the projection.
  if (layers + 1 === count) return devices.map((_, i) => Number(i < layers));
  const fastest = Math.max(...devices.map((d) => d.bandwidthGBs));
  if (
    devices.every((d) => d.rawVramGB === devices[0].rawVramGB && d.bandwidthGBs >= fastest * 0.95)
  ) {
    return devices.map(
      (_, i) =>
        Math.ceil(((i + 1) * (layers + 1)) / count) -
        Math.ceil((i * (layers + 1)) / count) -
        Number(i === count - 1),
    );
  }
  const order = devices
    .map((_, i) => i)
    .sort((i, j) => devices[j].bandwidthGBs - devices[i].bandwidthGBs);
  // A forced small workload uses the existing capacity-proportional policy.
  // Only accept it when each device can hold its layers and local buffers.
  if (base * count + output + layers * perLayer <= caps[order[0]] * 0.95) {
    const totalCap = caps.reduce((a, b) => a + b, 0);
    let cumulative = 0;
    let assigned = 0;
    const balanced = caps.map((cap, i) => {
      cumulative += cap;
      const end = i === count - 1 ? layers : Math.round((cumulative * layers) / totalCap);
      const n = end - assigned;
      assigned = end;
      return n;
    });
    if (
      balanced.every(
        (n, i) => n >= 1 && n * perLayer + base + (i === count - 1 ? output : 0) <= caps[i],
      )
    )
      return balanced;
  }
  const result = devices.map(() => 1);
  let remaining = layers - count;
  for (const scale of [0.96, 1]) {
    for (const i of order) {
      const available = caps[i] * scale - base - (i === count - 1 ? output : 0);
      const extra = Math.min(remaining, Math.max(0, Math.floor(available / perLayer) - result[i]));
      result[i] += extra;
      remaining -= extra;
    }
  }
  // Keep every layer in the ledger even if a card overflows.
  result[order[count - 1]] += remaining;
  return result;
}

// ggml-backend.cpp:1179–1180,2543 and llama-context.cpp:531–536.
// The default 16 backend slots include the CPU even at full offload.
export function llamaBackendIssue(count: number) {
  return count > 15
    ? 'Standard llama.cpp supports at most 15 GPUs alongside the CPU. Use fewer cards.'
    : null;
}

// Every selected card must take a repeating block or the output. An
// explicitly host-only placement disables the model devices instead.
export function llamaSplitIssue(gpuLayers: number, count: number) {
  if (!gpuLayers) return null;
  const limit = llamaBackendIssue(count);
  if (limit) return limit;
  return count > gpuLayers + 1
    ? 'This split has fewer GPU layers and output units than selected GPUs. Use fewer cards or keep more layers on them.'
    : null;
}

/** Fixed dense single-node recipe. The llama.cpp CPU prefix and GPU
 * suffix are contiguous. The output belongs to the last active GPU unless
 * the entire model is on the host. A tensor-parallel plan has no prefix. */
export function planDenseDevices(req: Request): DevicePlan | null {
  return evaluateSplit(req, true);
}

/** Check each proposed split in increasing CPU-prefix order. A different
 * layer can change quantization, padding or ownership of the output, so
 * feasibility need not be monotone. Only solve context for the chosen split. */
export function autoLlamaSplit(req: Request, forceAll: boolean): DevicePlan | null {
  if (req.engine.id !== 'llamacpp') return null;
  const last = req.model.layers + 1 - req.devices.length;
  if (last < 0 && forceAll) return null;
  let gpuFallback: number | undefined;
  for (let k = 0; k <= last; k++) {
    const candidate = { ...req, hostLayers: k };
    const plan = evaluateSplit(candidate, false);
    if (!plan) return null;
    if (plan.status !== 'oom') return planDenseDevices(candidate);
    // The first CPU block disables pipeline copies and can *reduce* host
    // use. Keep the earliest GPU-feasible split for the failure diagnosis
    // if no candidate fits both budgets.
    if (plan.marginBytes >= 0) gpuFallback ??= k;
  }
  return planDenseDevices({
    ...req,
    hostLayers: gpuFallback ?? (forceAll ? last : req.model.layers),
  });
}

function evaluateSplit(req: Request, solveContext: boolean): DevicePlan | null {
  const { model, weights, devices, engine, contextLength, batchSize } = req;
  const count = devices.length;
  const hostLayers = req.hostLayers ?? 0;
  const gpuLayers = model.layers - hostLayers;
  const cpuOnly = gpuLayers === 0;
  const tensor = ['vllm', 'sglang', 'trtllm'].includes(engine.id);
  if (
    count < 2 ||
    !Number.isSafeInteger(hostLayers) ||
    hostLayers < 0 ||
    gpuLayers < 0 ||
    (tensor && hostLayers !== 0) ||
    (!tensor && llamaSplitIssue(gpuLayers, count)) ||
    !uniformAttention(model) ||
    weights.sparseTableGB ||
    (!tensor &&
      (engine.id !== 'llamacpp' || batchSize !== 1 || llamaPlanIssue(model, req.precision))) ||
    (tensor && tensorIssue(model, count))
  )
    return null;

  const { total, repeating, input, output, shared, padding } = llamaWeightLayout(
    weights,
    model.tieWordEmbeddings,
  );
  if (
    !Number.isSafeInteger(total) ||
    !Number.isSafeInteger(repeating) ||
    repeating <= 0 ||
    repeating > total
  )
    return null;
  const budgets = devices.map((d) =>
    runtimeBudget(
      deviceBudget(d.rawVramGB, Math.min(d.osReserveGB, d.rawVramGB - 0.5), 1),
      engine.id,
      req.utilization,
    ),
  );

  const layerCache = tensor ? null : llamaCacheLayout(model, req.precision);
  const prefixBytes =
    weights.gguf?.blockOffsets[hostLayers] ?? Math.round(repeating * (hostLayers / model.layers));
  const hostWeightsBytes = tensor
    ? 0
    : cpuOnly
      ? total
      : input + prefixBytes + (hostLayers ? shared : 0);
  const hostCacheAt = (n: number) => (layerCache ? hostLayers * layerCache.perLayerAt(n) : 0);
  const kvHeads =
    model.attentionType === 'mqa'
      ? 1
      : model.attentionType === 'mha'
        ? model.numHeads
        : model.numKvHeads;
  const kvReplication = tensor ? Math.max(1, count / kvHeads) : 1;
  // Each replicated head needs its K and V projections at the weight
  // precision, independent of the cache precision. Estimate them at the
  // dense block average when the native format mixes storage types.
  const replicatedProjectionBytes = Math.round(
    ((kvReplication - 1) *
      kvElementsPerTokenPerLayer(model) *
      model.hiddenDim *
      model.layers *
      weights.blockBpw) /
      8,
  );
  const allocatedLength = (n: number) => (tensor ? n : llamaCacheLength(n));
  const cacheAt = (n: number) =>
    layerCache
      ? layerCache.perLayerAt(n) * model.layers
      : Math.round(
          estimateCacheBytes(model, {
            length: allocatedLength(n),
            batch: batchSize,
            precision: req.precision,
            prefixShare: req.prefixShare,
            multiplier: kvReplication * (1 + engine.kvPagingOverheadPct / 100),
          }).allocatedBytes,
        );

  // Choose a candidate with the inherited split policy. Evaluate the graph
  // on each resulting executor before deciding whether the split fits.
  const base = engine.vramRuntimeOverheadGB * GIB;
  const counts = cpuOnly
    ? devices.map(() => 0)
    : tensor
      ? devices.map(() => model.layers)
      : chooseLayers(
          devices,
          budgets.map((b) => b.usableBytes),
          gpuLayers,
          base + shared,
          (repeating -
            prefixBytes +
            cacheAt(contextLength) -
            hostCacheAt(contextLength) +
            llamaWorkspaceAllowance(model, contextLength, count, engine.vramRuntimeOverheadGB) -
            base * count) /
            gpuLayers,
          output,
        );

  // A mixed-vendor launch uses Vulkan on the entire selected subset.
  const padded =
    !tensor &&
    devices.every((d) => usesPaddedBuffers(d.gpu) && d.gpu?.vendor === devices[0].gpu?.vendor);
  const placement = cpuOnly
    ? []
    : counts.map((layerCount, i) => ({
        layerCount,
        cuda: padded ? cudaPromptProfile(model, weights, req.precision, devices[i].gpu) : null,
        conversionBytesPerCell: padded
          ? llamaKvConversionPerCell(model, req.precision, devices[i].gpu)
          : 0,
      }));
  const cpuProfile = layerCache
    ? cpuExecutionProfile(model, weights, req.precision, hostLayers)
    : null;
  const workspaceAt = (n: number) => {
    const detail = layerCache
      ? planLlamaWorkspace(model, n, engine.vramRuntimeOverheadGB, placement, true, cpuProfile)
      : null;
    const total =
      detail?.deviceBytes ??
      estimateWorkspaceBytes({
        layers: model.layers,
        hiddenDim: model.hiddenDim,
        contextLength: n,
        batchSize,
        executors: count,
        baseBytes: base,
        serving: true,
      });
    return { detail, total };
  };
  const work = workspaceAt(contextLength);
  const host =
    layerCache && work.detail
      ? evaluateHostMemory(
          req.hostGiB,
          hostWeightsBytes / GIB,
          (layerCache.hostTables + hostCacheAt(contextLength)) / GIB,
          work.detail.host.totalBytes / GIB,
        )
      : null;

  // Freeze placement before searching. Increasing the context cannot silently
  // move a block, drop a device or change a command.
  let start = hostLayers;
  const shards = devices.map((d, i) => {
    const first = start;
    start += counts[i];
    const last = start;
    const byLayer = (bytes: number) =>
      Math.round(bytes * (last / model.layers)) - Math.round(bytes * (first / model.layers));
    const offsets = weights.gguf?.blockOffsets;
    const blockBytes = offsets ? offsets[last] - offsets[first] : byLayer(repeating);
    const hasOutput = !cpuOnly && i === count - 1;
    const weightsBytes = tensor
      ? equalPart(total + replicatedProjectionBytes, count, i)
      : blockBytes +
        (counts[i] > 0 ? shared : 0) +
        (hasOutput ? output : 0) +
        (padded ? padding(first, last, hasOutput) : 0);
    const extraCache = padded && layerCache ? counts[i] * layerCache.paddingPerLayer : 0;
    return {
      slotIndex: d.slotIndex,
      layerCount: counts[i],
      memoryAt: (cache: number, work: ReturnType<typeof workspaceAt>) =>
        evaluateResidentMemory(budgets[i], {
          weightsBytes,
          cacheBytes: tensor ? equalPart(cache, count, i) : byLayer(cache) + extraCache,
          workspaceBytes: cpuOnly
            ? 0
            : (work.detail?.devices[i].totalBytes ?? equalPart(work.total, count, i)),
        }),
    };
  });
  const baseCache = cacheAt(contextLength);
  const workspaceBytes = work.total;
  const rows = shards.map((s) => ({
    slotIndex: s.slotIndex,
    layerCount: s.layerCount,
    memory: s.memoryAt(baseCache, work),
  }));
  const cacheBytes = rows.reduce((sum, r) => sum + r.memory.allocations.cacheBytes, 0);
  const limiting = rows.reduce((a, b) => (a.memory.marginBytes <= b.memory.marginBytes ? a : b));
  const weightsBytes = rows.reduce((sum, r) => sum + r.memory.allocations.weightsBytes, 0);
  const usableBytes = rows.reduce((sum, r) => sum + r.memory.budget.usableBytes, 0);
  const maxUtilization = Math.max(
    ...rows.map((r) => r.memory.requiredBytes / r.memory.budget.usableBytes),
  );
  const status =
    host?.status === 'oom' || limiting.memory.marginBytes < 0
      ? 'oom'
      : host?.status === 'tight' || rows.some((r) => r.memory.status === 'tight')
        ? 'tight'
        : 'fit';
  const maxContext = !solveContext
    ? 0
    : largestFittingContext(2_097_152, (n) => {
        const candidate = workspaceAt(n);
        if (
          host &&
          layerCache &&
          host.usableBytes !== null &&
          candidate.detail &&
          hostWeightsBytes +
            layerCache.hostTables +
            hostCacheAt(n) +
            candidate.detail.host.totalBytes >
            host.usableBytes
        )
          return false;
        const cache = cacheAt(n);
        return shards.every((s) => s.memoryAt(cache, candidate).marginBytes >= 0);
      });
  return {
    kind: tensor ? 'tensor' : 'layer',
    devices: rows,
    hostLayers,
    hostWeightsBytes,
    blockCacheBytes: cacheBytes + hostCacheAt(contextLength),
    host,
    allocatedTokensPerSequence: allocatedLength(contextLength),
    kvReplication,
    replicatedProjectionBytes,
    weightsBytes,
    cacheBytes,
    workspace: work.detail,
    workspaceBytes,
    requiredBytes: weightsBytes + cacheBytes + workspaceBytes,
    usableBytes,
    limitingSlot: limiting.slotIndex,
    marginBytes: limiting.memory.marginBytes,
    maxUtilization,
    status,
    maxContext,
  };
}

// Integers summing to GPU blocks + 1 avoid drifting across a layer boundary when
// rendering percentages. A decimal percentage is only for display.
export function layerSplitUnits(plan: DevicePlan) {
  if (plan.workspace?.devices.length === 0) return [];
  return plan.devices.map((d, i) => d.layerCount + Number(i === plan.devices.length - 1));
}
