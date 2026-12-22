// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { fitsLlamaSplit, layerSplitUnits, planDenseDevices } from './devicePlan';
import { llamaCudaAttentionIssue } from './llamaCudaAttention';
import { llamaCacheLayout, llamaWeightLayout, planSingleLlama } from './llamaLayers';
import { llamaPrefixBounds } from './llamaSplitBounds';
import type { LlamaGpu } from './llamaWorkspace';
import { deviceBudget, GIB, type DeviceBudget } from './residentMemory';

type Split = Parameters<typeof planDenseDevices>[0];
type Card = Split['devices'][number] & { readonly gpu: LlamaGpu };
type Request = Pick<Split, 'model' | 'weights' | 'engine' | 'precision'> & {
  readonly devices: readonly Card[];
  readonly hostGiB: number;
  readonly forceAll: boolean;
  readonly allowCpu: boolean;
};

type Ranked = Card & { readonly budget: DeviceBudget };

/** Selection order is only a tie-break. Device order in the returned group
 * always follows the original CUDA ordinals, including unused gaps.
 * Within a consecutive run of identical slots only the earliest choice
 * matters. Replacing it changes neither allocation nor future choices. */
function* choices(
  cards: readonly Ranked[],
  count: number,
  start = 0,
  picked: Ranked[] = [],
): Generator<Ranked[]> {
  if (picked.length === count) {
    yield [...picked].sort((a, b) => a.slotIndex - b.slotIndex);
    return;
  }
  for (let i = start; i <= cards.length - count + picked.length; i++) {
    const d = cards[i],
      prev = cards[i - 1];
    if (
      i > start &&
      d.slotIndex === prev.slotIndex + 1 &&
      d.gpu.id === prev.gpu.id &&
      d.budget.usableBytes === prev.budget.usableBytes &&
      d.bandwidthGBs === prev.bandwidthGBs
    )
      continue;
    picked.push(d);
    yield* choices(cards, count, i + 1, picked);
    picked.pop();
  }
}

/** Even the smallest block needs its weights and KV on one card.
 * Ignore padding and variable workspace here to overestimate
 * each card's capacity. The runtime term is a rounded cumulative share,
 * so every participant pays at least floor(base). */
function blockCapacity(req: Request, largest: readonly DeviceBudget[]) {
  const { model, weights, precision, engine } = req;
  const layout = llamaWeightLayout(weights, model.tieWordEmbeddings);
  let minWeight = Infinity;
  for (let i = 0; i < model.layers; i++)
    minWeight = Math.min(
      minWeight,
      layout.prefix(model.layers, i + 1) - layout.prefix(model.layers, i),
    );
  const cache = llamaCacheLayout(model, precision);
  const base = Math.floor(engine.vramRuntimeOverheadGB * GIB);
  return (length: number) => {
    const block = minWeight + cache.perLayerAt(length);
    const possible = (d: DeviceBudget, final: boolean) =>
      Math.max(0, Math.floor((d.usableBytes - base - (final ? layout.output : 0)) / block));
    const capacities = [0];
    for (const d of largest) capacities.push(capacities.at(-1)! + possible(d, false));
    return {
      capacities,
      total: (devices: readonly Ranked[]) =>
        devices.reduce((sum, d, i) => sum + possible(d.budget, i === devices.length - 1), 0),
    };
  };
}

/** Nominal, single-sequence CUDA only. A measured group has physical
 * bindings and must never enter a search that drops or renumbers cards.
 * At a fixed length prefer fewer CPU blocks, then fewer GPUs. Neither
 * fewer crossings nor a bandwidth tie-break predicts wall-clock speed. */
export function searchLlamaGpuGroups(req: Request, ceiling: number, at?: number) {
  const { model, weights, engine, precision, hostGiB } = req;
  const cards = req.devices
    .filter((d) => !llamaCudaAttentionIssue(model, d.gpu))
    .map((d) => ({
      ...d,
      budget: deviceBudget(d.rawVramGB, d.osReserveGB, 1),
    }))
    .sort(
      (a, b) =>
        b.bandwidthGBs - a.bandwidthGBs ||
        b.budget.usableBytes - a.budget.usableBytes ||
        a.slotIndex - b.slotIndex,
    );
  const first = req.forceAll ? req.devices.length : 1;
  const last = Math.min(cards.length, model.layers + 1);
  if (first > last) return null;
  const largest = cards.map((d) => d.budget).sort((a, b) => b.usableBytes - a.usableBytes);
  const capacity = blockCapacity(req, largest);
  const bounds = Array.from({ length: last - first + 1 }, (_, i) =>
    llamaPrefixBounds(req, largest.slice(0, first + i), Math.floor(hostGiB * GIB)),
  );
  if (bounds.some((b) => !b)) return null;
  const single = (d: Ranked, contextLength: number, hostLayers: number) =>
    planSingleLlama({
      model,
      weights,
      precision,
      gpu: d.gpu,
      budget: d.budget,
      hostGiB,
      baseGiB: engine.vramRuntimeOverheadGB,
      contextLength,
      hostLayers,
    });
  const split = (devices: Card[], contextLength: number, hostLayers: number) => ({
    model,
    weights,
    engine,
    precision,
    hostGiB,
    devices,
    contextLength,
    hostLayers,
    batchSize: 1,
    prefixShare: 0,
    utilization: 1,
    repairLayerSplit: true,
  });
  function probe(contextLength: number) {
    const maxBlocks = capacity(contextLength);
    const costs = bounds.map((make) => make!(contextLength));
    const maxPrefix = req.allowCpu ? model.layers - 1 : 0;
    for (let k = 0; k <= maxPrefix; k++) {
      if (costs.every((c) => c.hostOverflow(k))) break;
      for (let count = first; count <= Math.min(last, model.layers - k + 1); count++) {
        const bound = costs[count - first];
        // First reject the entire cardinality using its largest conceivable
        // pool. The actual pool is still only a necessary condition.
        if (bound.gpuOverflow(k) || (count > 1 && maxBlocks.capacities[count] < model.layers - k))
          continue;
        for (const devices of choices(cards, count)) {
          if (count > 1 && maxBlocks.total(devices) < model.layers - k) continue;
          if (
            bound.gpuOverflow(
              k,
              devices.reduce((n, d) => n + d.budget.usableBytes, 0),
            )
          )
            continue;
          if (count === 1) {
            const plan = single(devices[0], contextLength, k);
            if (plan && plan.status !== 'oom') return { devices, k, contextLength };
          } else if (fitsLlamaSplit(split(devices, contextLength, k)))
            return { devices, k, contextLength };
        }
      }
    }
    return null;
  }
  // The supported set of groups and legal cuts is independent of length.
  // The union of their feasible initial intervals is an initial interval.
  let winner = probe(at ?? 256);
  if (!winner)
    return {
      status: 'infeasible',
      maxContextTokens: 0,
      plan: null,
      units: [],
      slotIndices: [],
    } as const;
  if (at === undefined) {
    const capped = probe(ceiling);
    if (capped) winner = capped;
    let high = ceiling - 1;
    while (winner.contextLength < high) {
      const mid = Math.ceil((winner.contextLength + high) / 2);
      const attempt = probe(mid);
      if (attempt) winner = attempt;
      else high = mid - 1;
    }
  }
  const { devices, k, contextLength } = winner;
  const plan =
    devices.length === 1
      ? single(devices[0], contextLength, k)
      : planDenseDevices(split(devices, contextLength, k));
  if (
    !plan ||
    plan.status === 'oom' ||
    (at === undefined && Math.min(ceiling, plan.maxContext) !== contextLength)
  )
    return null;
  return {
    status: 'planned',
    plan,
    slotIndices: devices.map((d) => d.slotIndex),
    units: 'devices' in plan ? layerSplitUnits(plan) : [plan.gpuLayers + 1],
    maxContextTokens: Math.min(ceiling, plan.maxContext),
  } as const;
}
