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
  type DeviceBudget,
  type ResidentMemory,
} from './residentMemory';
import { estimateWorkspaceBytes } from './workspace';
import type { WeightBuckets } from './weights';
import {
  llamaWeightLayout,
  llamaCacheLayout,
  llamaPlanIssue,
  validLlamaSlots,
} from './llamaLayers';
import {
  llamaCacheLength,
  llamaWorkspaceAllowance,
  llamaWorkspaceSizing,
  llamaKvConversionPerCell,
  type LlamaGpu,
  planLlamaWorkspace,
  type LlamaWorkspace,
} from './llamaWorkspace';
import { usesPaddedBuffers } from './llamaAllocation';
import { decodeLlamaUnits, findLlamaPartition } from './llamaPartition';
import { llamaPrefixBounds } from './llamaSplitBounds';
import { llamaCudaAttentionIssue } from './llamaCudaAttention';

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
  /** Try other contiguous boundaries on overflow. Omit to price the original proposal alone. */
  readonly repairLayerSplit?: boolean;
}

export interface DevicePlan {
  /** Nominal per-tensor recipe. Physical peaks and staging remain unmeasured. */
  readonly moe?: {
    readonly expertWidth: number;
    readonly storedExpertBytes: number;
    readonly activeExpertBytes: number;
    readonly outputBytes: number;
    readonly payloadBytes: number;
    readonly paddingBytes: number;
    readonly graphFloorBytes: readonly number[];
  };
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

/** A feasibility probe must not compute or publish a command-specific inverse. */
export function fitsLlamaSplit(req: Request) {
  const plan = evaluateSplit({ ...req, repairLayerSplit: true }, false);
  return !!plan && plan.status !== 'oom';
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

export type PreloadPlacement =
  | { readonly hostLayers: number; readonly units?: readonly number[] }
  | { readonly hostLayers: 'auto'; readonly forceAll?: boolean };

interface SplitPolicy {
  readonly budgets: readonly DeviceBudget[];
  readonly units?: readonly number[];
  readonly headOnly: boolean;
}

/** Search host prefixes separately. The first CPU block changes the pipeline
 * and host workspace, so a failure at k=0 cannot rule out larger prefixes. */
export function planPreloadDevices(
  req: Request,
  budgets: readonly DeviceBudget[],
  choice: PreloadPlacement,
) {
  const { model, devices } = req;
  const n = devices.length;
  if (
    req.engine.id !== 'llamacpp' ||
    req.batchSize !== 1 ||
    n < 2 ||
    llamaBackendIssue(n) ||
    budgets.length !== n ||
    !Number.isSafeInteger(model.layers) ||
    model.layers < 1 ||
    model.layers > 256 ||
    !choice ||
    req.hostGiB === null
  )
    return null;
  const attention = devices.map((d) => d.gpu && llamaCudaAttentionIssue(model, d.gpu));
  const auto = choice.hostLayers === 'auto';
  if (!auto && 'forceAll' in choice) return null;
  if (
    auto &&
    ('units' in choice || (choice.forceAll !== undefined && typeof choice.forceAll !== 'boolean'))
  )
    return null;
  const policy: SplitPolicy = {
    budgets,
    units: auto ? undefined : choice.units,
    headOnly: Boolean(attention[n - 1]),
  };
  const solve = (hostLayers: number, context: boolean) =>
    evaluateSplit({ ...req, hostLayers }, context, policy);
  function run() {
    if (!auto && choice.hostLayers === model.layers) return solve(model.layers, true);
    if (attention.slice(0, -1).some(Boolean)) return null;
    if (!auto)
      return Number.isSafeInteger(choice.hostLayers) ? solve(choice.hostLayers, true) : null;
    const last = model.layers + 1 - n;
    let fallback: number | undefined;
    for (let k = 0; k <= last; k++) {
      const candidate = solve(k, false);
      if (!candidate) return null;
      if (candidate.status !== 'oom') return solve(k, true);
      if (candidate.marginBytes >= 0) fallback ??= k;
    }
    if (choice.forceAll) return last < 0 ? null : solve(fallback ?? last, true);
    const cpu = solve(model.layers, true);
    return cpu?.status === 'oom' && fallback !== undefined ? solve(fallback, true) : cpu;
  }
  const plan = run();
  if (!plan) return null;
  // Positive demand with a zero ceiling has no finite utilization ratio.
  return {
    ...plan,
    maxUtilization: Number.isFinite(plan.maxUtilization) ? plan.maxUtilization : null,
  };
}

/** Maximum over an ordered group, separate from the inverse for one command.
 * Every card receives at least one unit. Auto minimizes CPU blocks at the
 * winning length. The group cannot disappear into a CPU-only fallback. */
export function maximizeLlamaSplit(
  req: Omit<Request, 'contextLength' | 'hostLayers' | 'repairLayerSplit'>,
  ceiling: number,
  hostLayers: number | 'auto',
  observed?: readonly DeviceBudget[],
) {
  const { devices, model, hostGiB } = req;
  const count = devices.length;
  const last = model.layers + 1 - count;
  if (
    req.engine.id !== 'llamacpp' ||
    req.batchSize !== 1 ||
    count < 2 ||
    llamaBackendIssue(count) ||
    last < 0 ||
    !uniformAttention(model) ||
    llamaPlanIssue(model, req.precision) ||
    model.hiddenDim < 512 ||
    model.layers > 256 ||
    !Number.isSafeInteger(ceiling) ||
    ceiling < 256 ||
    ceiling > 2_097_152 ||
    hostGiB === null ||
    !Number.isSafeInteger(Math.floor(hostGiB * GIB)) ||
    hostGiB < 0 ||
    (hostLayers !== 'auto' &&
      (!Number.isInteger(hostLayers) || hostLayers < 0 || hostLayers > last)) ||
    (observed && observed.length !== count)
  )
    return null;
  let headOnly = false;
  for (const [i, { gpu }] of devices.entries()) {
    if (!gpu || gpu.vendor !== 'nvidia' || gpu.id === 'custom') return null;
    if (llamaCudaAttentionIssue(model, gpu)) {
      // Only the explicit pre-load planner can enforce this exception.
      if (!observed || i !== count - 1) return null;
      headOnly = true;
    }
  }
  const policy: SplitPolicy = { budgets: observed ?? splitBudgets(req), headOnly };
  const bounds = llamaPrefixBounds(req, policy.budgets, Math.floor(hostGiB * GIB));
  if (!bounds) return null;
  const firstPrefix = hostLayers === 'auto' ? 0 : hostLayers;
  const lastPrefix = hostLayers === 'auto' ? last : hostLayers;
  const probe = (contextLength: number) => {
    const { hostOverflow, gpuOverflow } = bounds(contextLength);
    for (let k = firstPrefix; k <= lastPrefix; k++) {
      if (hostOverflow(k)) break;
      if (gpuOverflow(k)) continue;
      const plan = evaluateSplit({ ...req, contextLength, hostLayers: k }, false, policy);
      if (!plan) return null;
      if (plan.status !== 'oom') return k;
    }
    return -1;
  };

  // Each fixed placement has a nondecreasing charge. Up to 512 rows even
  // a one-block share grows by >= 5 bytes before rounding (h >= 512, L <=
  // 256). After that, page growth covers the possible loss of a CUDA norm
  // scratch gap. Host ID storage still grows per token through 2048.
  // Existence over the same set of placements is therefore monotone too.
  let low = 256;
  let high = ceiling;
  let winner = probe(low);
  if (winner === null) return null;
  if (winner < 0)
    return { status: 'infeasible', maxContextTokens: 0, plan: null, units: [] } as const;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    const prefix = probe(mid);
    if (prefix === null) return null;
    if (prefix < 0) high = mid - 1;
    else {
      low = mid;
      winner = prefix;
    }
  }
  // Only the winning placement needs a fixed-command inverse.
  const plan = evaluateSplit({ ...req, contextLength: low, hostLayers: winner }, true, policy);
  if (!plan || plan.status === 'oom' || Math.min(ceiling, plan.maxContext) !== low) return null;
  return { status: 'planned', maxContextTokens: low, plan, units: layerSplitUnits(plan) } as const;
}

function splitBudgets(req: Pick<Request, 'devices' | 'engine' | 'utilization'>) {
  return req.devices.map((d) =>
    runtimeBudget(
      deviceBudget(d.rawVramGB, Math.min(d.osReserveGB, d.rawVramGB - 0.5), 1),
      req.engine.id,
      req.utilization,
    ),
  );
}

function evaluateSplit(
  req: Request,
  solveContext: boolean,
  policy?: SplitPolicy,
): DevicePlan | null {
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
      (engine.id !== 'llamacpp' ||
        !validLlamaSlots(batchSize, contextLength) ||
        llamaPlanIssue(model, req.precision))) ||
    (tensor && tensorIssue(model, count))
  )
    return null;

  const { total, repeating, input, output, shared, padding, prefix } = llamaWeightLayout(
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
  const budgets = policy?.budgets ?? splitBudgets(req);

  const layerCache = tensor ? null : llamaCacheLayout(model, req.precision);
  const prefixBytes = prefix(model.layers, hostLayers);
  const hostWeightsBytes = tensor
    ? 0
    : cpuOnly
      ? total
      : input + prefixBytes + (hostLayers ? shared : 0);
  const cellsAt = (n: number) => llamaCacheLength(n) * batchSize;
  const hostCacheAt = (n: number) =>
    layerCache ? hostLayers * layerCache.perLayerAt(cellsAt(n)) : 0;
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
      ? layerCache.perLayerAt(cellsAt(n)) * model.layers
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
  let counts = cpuOnly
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
            llamaWorkspaceAllowance(
              model,
              contextLength * batchSize,
              count,
              engine.vramRuntimeOverheadGB,
            ) -
            base * count) /
            gpuLayers,
          output,
        );

  // A mixed-vendor launch uses Vulkan on the entire selected subset.
  const padded =
    !tensor &&
    devices.every((d) => usesPaddedBuffers(d.gpu) && d.gpu?.vendor === devices[0].gpu?.vendor);
  const placementFor = (counts: readonly number[]) =>
    cpuOnly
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
  const byLayer = (bytes: number, first: number, last: number) =>
    Math.round(bytes * (last / model.layers)) - Math.round(bytes * (first / model.layers));
  const shardWeights = (i: number, first: number, last: number) => {
    if (tensor) return equalPart(total + replicatedProjectionBytes, count, i);
    const offsets = weights.gguf?.blockOffsets;
    const blockBytes = offsets ? offsets[last] - offsets[first] : byLayer(repeating, first, last);
    const hasOutput = !cpuOnly && i === count - 1;
    return (
      blockBytes +
      (last > first ? shared : 0) +
      (hasOutput ? output : 0) +
      (padded ? padding(first, last, hasOutput) : 0)
    );
  };
  const shardCache = (cache: number, i: number, first: number, last: number) =>
    tensor
      ? equalPart(cache, count, i)
      : byLayer(cache, first, last) +
        (padded && layerCache ? (last - first) * layerCache.paddingPerLayer : 0);
  const baseCache = cacheAt(contextLength);
  // Both the prefix scan and the final context solve must use the same
  // cut for the requested length. Keep incompatible devices on the
  // original proposal so the caller can report the unsupported kernel.
  const repair =
    req.repairLayerSplit &&
    !tensor &&
    Number.isSafeInteger(model.layers) &&
    model.layers <= 256 &&
    devices.every(
      ({ gpu }) =>
        gpu?.vendor === 'nvidia' && gpu.id !== 'custom' && !llamaCudaAttentionIssue(model, gpu),
    );
  if (policy?.units !== undefined) {
    const exact = decodeLlamaUnits(policy.units, gpuLayers, count);
    if (!exact || (policy.headOnly && exact[count - 1] > 0)) return null;
    counts = exact;
  } else if ((policy || repair) && !cpuOnly) {
    const headOnly = policy?.headOnly;
    if (headOnly) {
      counts[count - 2] += counts[count - 1];
      counts[count - 1] = 0;
    }
    const sizing = llamaWorkspaceSizing(
      model,
      contextLength,
      engine.vramRuntimeOverheadGB,
      placementFor(counts),
      true,
      cpuProfile,
      undefined,
      batchSize,
    );
    const fits = (i: number, first: number, end: number) => {
      if (headOnly && i === count - 1 && first !== end) return false;
      const remaining =
        budgets[i].usableBytes - shardWeights(i, first, end) - shardCache(baseCache, i, first, end);
      return remaining >= 0 && sizing.deviceAt(i, first, end - first).totalBytes <= remaining;
    };
    let start = hostLayers;
    const preferred = counts.every((blocks, i) => {
      const first = start;
      start += blocks;
      return fits(i, first, start);
    });
    // Preserve a concrete overflowing proposal for diagnosis if no partition fits.
    if (!preferred) counts = findLlamaPartition(model.layers, hostLayers, count, fits) ?? counts;
  }
  const placement = placementFor(counts);
  const workspaceAt = (n: number) => {
    const detail = layerCache
      ? planLlamaWorkspace(
          model,
          n,
          engine.vramRuntimeOverheadGB,
          placement,
          true,
          cpuProfile,
          undefined,
          batchSize,
        )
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
    const weightsBytes = shardWeights(i, first, last);
    return {
      slotIndex: d.slotIndex,
      layerCount: counts[i],
      memoryAt: (cache: number, work: ReturnType<typeof workspaceAt>) =>
        evaluateResidentMemory(budgets[i], {
          weightsBytes,
          cacheBytes: shardCache(cache, i, first, last),
          workspaceBytes: cpuOnly
            ? 0
            : (work.detail?.devices[i].totalBytes ?? equalPart(work.total, count, i)),
        }),
    };
  });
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
    ...rows.map((r) =>
      r.memory.requiredBytes ? r.memory.requiredBytes / r.memory.budget.usableBytes : 0,
    ),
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
export function layerSplitUnits(plan: Pick<DevicePlan, 'workspace' | 'devices'>) {
  if (plan.workspace?.devices.length === 0) return [];
  return plan.devices.map((d, i) => d.layerCount + Number(i === plan.devices.length - 1));
}
