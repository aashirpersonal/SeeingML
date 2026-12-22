// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { ModelPreset } from '../utils/llmVramEngine';
import type { KvPrecisionId } from './cache';
import type { DevicePlan } from './devicePlan';
import { evaluateHostMemory } from './hostMemory';
import { LLAMA_UBATCH, llamaCacheLength, llamaServerContext } from './llamaContext';
import { llamaCacheLayout, validLlamaSlots } from './llamaLayers';
import { findLlamaPartition } from './llamaPartition';
import { llamaOutputBuffers, llamaTextOutput } from './llamaOutput';
import { llamaKvConversionPerCell, llamaWorkspaceAllowance, type LlamaGpu } from './llamaWorkspace';
import { moeWeightLayout, residentMoeProfile } from './moeWeights';
import { deviceBudget, evaluateResidentMemory, GIB, largestFittingContext } from './residentMemory';

export { residentMoeProfile } from './moeWeights';

interface Request {
  readonly model: ModelPreset;
  readonly engine: { readonly id: string; readonly vramRuntimeOverheadGB: number };
  readonly quantId: string;
  readonly precision: KvPrecisionId;
  readonly devices: readonly {
    readonly slotIndex: number;
    readonly gpu?: LlamaGpu;
    readonly rawVramGB: number;
    readonly osReserveGB: number;
  }[];
  readonly contextLength: number;
  readonly batchSize?: number;
  readonly hostGiB: number | null;
  readonly ratios?: readonly number[];
  /** Try a new cut only when pricing the proposal fails. */
  readonly repairLayerSplit?: boolean;
}

/** Follow the pinned cumulative float split. Keep the proposed cuts unless
 * they leave a selected device empty. Bound each cut to reserve one unit
 * for every remaining participant. The last unit owns the output. */
export function moeLayerUnits(layers: number, ratios: readonly number[]) {
  if (
    !Number.isInteger(layers) ||
    layers < 1 ||
    layers > 256 ||
    ratios.length < 2 ||
    ratios.length > Math.min(15, layers + 1) ||
    ratios.some((x) => !Number.isSafeInteger(x) || x < 0 || x > 100)
  )
    return null;
  const sum = ratios.reduce((a, b) => a + b, 0);
  if (!sum) return null;
  let prefix = 0,
    previous = 0;
  return ratios.map((r, i) => {
    prefix += r;
    const fraction = Math.fround(prefix / sum);
    let end = previous + 1;
    const last = layers + 1 - (ratios.length - i - 1);
    while (end < last && Math.fround(end / (layers + 1)) < fraction) end++;
    const units = end - previous;
    previous = end;
    return units;
  });
}

/** Conditional resident estimate at one immutable integer cut.
 * This never calls the dense FFN graph model. Buffers for runtime pools,
 * custom tensor overrides and startup staging cannot be inferred from a preset. */
export function planResidentMoe(req: Request): DevicePlan | null {
  const { model, quantId, precision, devices, contextLength, hostGiB, engine } = req;
  const slots = req.batchSize ?? 1;
  const p = residentMoeProfile(model, quantId, precision);
  if (
    !p || !validLlamaSlots(slots, contextLength) ||
    engine.id !== 'llamacpp' ||
    !Number.isSafeInteger(contextLength) ||
    contextLength < 256 ||
    contextLength > p.ceiling ||
    !Number.isFinite(engine.vramRuntimeOverheadGB) ||
    engine.vramRuntimeOverheadGB < 0 ||
    (hostGiB !== null && (hostGiB < 0 || !Number.isSafeInteger(Math.floor(hostGiB * GIB)))) ||
    devices.some(
      (d, i) =>
        d.gpu?.vendor !== 'nvidia' ||
        d.gpu.id === 'custom' ||
        !Number.isInteger(d.slotIndex) ||
        d.slotIndex < 0 ||
        d.slotIndex >= 15 ||
        (i > 0 && devices[i - 1].slotIndex >= d.slotIndex) ||
        !Number.isSafeInteger(Math.round(d.rawVramGB * GIB)) ||
        d.rawVramGB <= 0 ||
        !Number.isFinite(d.osReserveGB) ||
        d.osReserveGB < 0 ||
        d.osReserveGB >= d.rawVramGB,
    )
  )
    return null;
  const units = devices.length === 1 && slots > 1 && !req.ratios ? [p.layers + 1] : moeLayerUnits(p.layers, req.ratios ?? devices.map(() => 1));
  if (!units || units.length !== devices.length) return null;
  const cache = llamaCacheLayout(model, precision);
  const weights = moeWeightLayout(p);
  const runtime = Math.round(engine.vramRuntimeOverheadGB * GIB);
  const offsets = [0];
  for (const block of weights.blocks)
    offsets.push(offsets[offsets.length - 1] + block.bytes + block.padding);
  const cards = devices.map((device, i) => ({
    slotIndex: device.slotIndex,
    output: i === devices.length - 1,
    budget: deviceBudget(device.rawVramGB, device.osReserveGB, 1),
    conversion: llamaKvConversionPerCell(model, precision, device.gpu),
  }));
  function shard(i: number, first: number, end: number) {
    const card = cards[i];
    return {
      ...card,
      first,
      layerCount: end - first,
      weightsBytes: offsets[end] - offsets[first] + (card.output ? weights.outputBytes : 0),
    };
  }
  function place(counts: readonly number[]) {
    let offset = 0;
    return counts.map((count, i) => {
      const first = offset;
      offset += count;
      return shard(i, first, offset);
    });
  }
  let shards = place(units.map((n, i) => n - Number(cards[i].output)));

  // Gather one output per slot. Four pipeline copies are assumed
  // for standard multi-GPU CUDA. Only the active experts contribute to the
  // live GLU and MUL_MAT_ID outputs. All experts stay in weights above.
  const { hidden: h, active: k, expertWidth: f } = p;
  const ffnRow = 4 * (h + Math.max(3 * f * k, (f + h) * k));
  function costs(n: number) {
    const cells = llamaCacheLength(n);
    const server = slots > 1 ? llamaServerContext(n, slots) : null;
    const { batchTokens, hostIdBytes, hostOutputBytes } = server
      ? llamaOutputBuffers(model.vocabSize, server)!
      : llamaTextOutput(model.vocabSize, n);
    const rows = server?.prefill.tokens ?? Math.min(LLAMA_UBATCH, batchTokens);
    const copies = devices.length === 1 ? 1 : 4;
    const hidden = 4 * rows * h;
    const shared = 2 * cells * rows + 20 * rows;
    const input = shared + 4 * slots + 2 * hidden + 16 * rows;
    const hostWorkspace = copies * input + 2 * hidden + hostIdBytes + hostOutputBytes;
    const variable = Math.max(
      0,
      llamaWorkspaceAllowance(model, rows, devices.length, engine.vramRuntimeOverheadGB) -
        runtime * devices.length,
    );
    const perBlock = cache.perLayerAt(cells * slots, true);
    const price = ({ first, layerCount, conversion, output }: ReturnType<typeof shard>) => {
      const finalBlock = first + layerCount === model.layers;
      const ffn = layerCount ? ffnRow * (finalBlock && layerCount === 1 ? slots : rows) : 0;
      const head = output ? 4 * slots * (h + model.vocabSize) : 0;
      const attention =
        8 * rows * model.numHeads * model.headDim +
        (layerCount > 1 ? hidden : 0) +
        conversion * cells * slots;
      const crossing =
        shared + hidden + (first === 0 ? 2 * hidden + 8 * rows : 0) + (finalBlock ? 4 * slots : 0);
      const graph = layerCount
        ? copies * crossing + (first === 0 ? hidden : 0) + Math.max(attention, ffn, head)
        : copies * 4 * h * slots + head;
      const workspaceBytes =
        runtime + Math.max(graph, Math.ceil((variable * layerCount) / model.layers));
      return { cacheBytes: layerCount * perBlock, workspaceBytes, graph };
    };
    return { hostWorkspace, cards: shards.map(price), price };
  }
  let current = costs(contextLength);
  const host = evaluateHostMemory(
    hostGiB,
    weights.inputBytes / GIB,
    cache.hostTables / GIB,
    current.hostWorkspace / GIB,
  );
  // For a fixed end on an interior device, advancing the start can
  // only remove positive tensor and KV costs. The residual, FFN rows
  // and allowance never increase. The first card starts at zero and the
  // final card (including a possible head-only cut) is tested explicitly.
  // Keep the chosen cut immutable during the inverse below.
  if (
    req.repairLayerSplit && devices.length > 1 &&
    host.status !== 'oom' &&
    shards.some(
      (s, i) =>
        s.weightsBytes + current.cards[i].cacheBytes + current.cards[i].workspaceBytes >
        s.budget.usableBytes,
    )
  ) {
    const alternative = findLlamaPartition(model.layers, 0, devices.length, (i, first, end) => {
      const s = shard(i, first, end);
      const { cacheBytes, workspaceBytes } = current.price(s);
      return s.weightsBytes + cacheBytes + workspaceBytes <= s.budget.usableBytes;
    });
    if (alternative) {
      shards = place(alternative);
      current = costs(contextLength);
    }
  }
  const rows = shards.map(({ slotIndex, layerCount, budget, weightsBytes }, i) => {
    const { cacheBytes, workspaceBytes } = current.cards[i];
    return {
      slotIndex,
      layerCount,
      memory: evaluateResidentMemory(budget, { weightsBytes, cacheBytes, workspaceBytes }),
    };
  });
  const limiting = rows.reduce((a, b) => (a.memory.marginBytes <= b.memory.marginBytes ? a : b));
  const maxUtilization = Math.max(
    ...rows.map((r) => r.memory.requiredBytes / r.memory.budget.usableBytes),
  );
  const marginBytes = limiting.memory.marginBytes;
  const status =
    marginBytes < 0 || host.status === 'oom'
      ? 'oom'
      : maxUtilization >= 0.86 || host.status === 'tight'
        ? 'tight'
        : 'fit';
  // Fixed layout. Every term is constant or nondecreasing in length
  // (256-cell pages, bounded rows, max of per-stage scratch and allowance).
  const maxContext = largestFittingContext(p.ceiling, (n) => {
    const c = costs(n);
    return (
      (host.usableBytes === null ||
        host.weightsBytes + host.cacheBytes + c.hostWorkspace <= host.usableBytes) &&
      shards.every(
        (s, i) =>
          s.weightsBytes + c.cards[i].cacheBytes + c.cards[i].workspaceBytes <=
          s.budget.usableBytes,
      )
    );
  });
  const weightsBytes = shards.reduce((s, d) => s + d.weightsBytes, 0);
  const cacheBytes = current.cards.reduce((s, c) => s + c.cacheBytes, 0);
  const workspaceBytes = current.cards.reduce((s, c) => s + c.workspaceBytes, 0);
  return {
    kind: 'layer',
    devices: rows,
    hostLayers: 0,
    hostWeightsBytes: weights.inputBytes,
    host,
    weightsBytes,
    cacheBytes,
    blockCacheBytes: cacheBytes,
    allocatedTokensPerSequence: llamaCacheLength(contextLength),
    kvReplication: 1,
    replicatedProjectionBytes: 0,
    workspace: null,
    workspaceBytes,
    requiredBytes: weightsBytes + cacheBytes + workspaceBytes,
    usableBytes: shards.reduce((s, d) => s + d.budget.usableBytes, 0),
    limitingSlot: limiting.slotIndex,
    marginBytes,
    maxUtilization,
    status,
    maxContext,
    moe: {
      expertWidth: f,
      storedExpertBytes: weights.storedExpertBytes,
      activeExpertBytes: weights.activeExpertBytes,
      outputBytes: weights.outputBytes,
      payloadBytes: weights.payloadBytes,
      paddingBytes: weights.paddingBytes,
      graphFloorBytes: current.cards.map((c) => c.graph),
    },
  };
}
