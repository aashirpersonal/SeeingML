// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { ModelPreset } from '../data/llmModels';
import { cachePositions } from './cache';
import type { CpuExpertPlacement } from './cpuExperts';
import { GIB } from './residentMemory';
import { validGgufLayerTotals } from './weights';

interface Request {
  model: Pick<
    ModelPreset,
    | 'isMoE'
    | 'layers'
    | 'gguf'
    | 'tieWordEmbeddings'
    | 'swaWindow'
    | 'kvGlobalLayers'
    | 'kvLocalLayers'
    | 'recurrentLayers'
    | 'kvEffectiveLayers'
    | 'sparseAttnTopK'
    | 'attentionLayerRatio'
  >;
  placement: CpuExpertPlacement;
  devices: readonly {
    usableVramGB: number;
    slotIndex?: number;
    gpu?: { vendor: string };
  }[];
  cacheGiB: number;
  workspaceGiB: number;
  contextLength: number;
  batchSize: number;
  prefixShare: number;
}

interface Split {
  ratios: number[];
  weightsGiB: number[];
  cacheGiB: number[];
  workspaceGiB: number[];
  marginGiB: number;
  hostWeightsGiB: number;
}

function prefix(offsets: readonly number[] | undefined, layers: number, total?: number) {
  if (
    !offsets ||
    offsets.length !== layers + 1 ||
    offsets[0] !== 0 ||
    (total !== undefined && offsets[layers] !== total)
  )
    return false;
  for (let i = 1; i <= layers; i++) {
    if (!Number.isSafeInteger(offsets[i]) || offsets[i] < offsets[i - 1]) return false;
  }
  return true;
}

/**
 * Two ordered CUDA cards, llama.cpp, native GGUF, static CPU experts and no
 * streamed KV. The caller checks engine and placement eligibility. Price
 * exact resident tensor bytes at each possible cut against the Lab's cache
 * and workspace estimates. A negative margin means even the best cut fails.
 */
export function staticExpertSplit(req: Request): Split | null {
  const { model, placement, devices, contextLength, batchSize, prefixShare } = req;
  const { gguf: file, layers } = model;
  if (
    !file ||
    !model.isMoE ||
    model.tieWordEmbeddings ||
    !Number.isInteger(layers) ||
    layers < 1 ||
    layers > 256 ||
    !validGgufLayerTotals(file, layers) ||
    devices.length !== 2 ||
    devices.some(
      (d) =>
        (d.gpu && d.gpu.vendor !== 'nvidia') ||
        d.usableVramGB <= 0 ||
        !Number.isSafeInteger(Math.floor(d.usableVramGB * GIB)),
    ) ||
    (devices[0].slotIndex !== undefined &&
      devices[1].slotIndex !== undefined &&
      devices[0].slotIndex >= devices[1].slotIndex) ||
    !Number.isSafeInteger(contextLength) ||
    contextLength <= 0 ||
    !Number.isSafeInteger(batchSize) ||
    batchSize <= 0 ||
    !Number.isFinite(prefixShare) ||
    prefixShare < 0 ||
    prefixShare > 0.85 ||
    [req.cacheGiB, req.workspaceGiB].some(
      (x) => x < 0 || !Number.isSafeInteger(Math.round(x * GIB)),
    )
  )
    return null;

  // ggufLayout validates equal local/global head widths on GPT-OSS, with
  // even-numbered blocks local. Qwen3 MoE uses uniform full attention.
  const alternating = file.architecture === 'gpt-oss';
  if (
    model.recurrentLayers ||
    model.kvEffectiveLayers ||
    model.sparseAttnTopK ||
    (model.attentionLayerRatio ?? 1) !== 1 ||
    (alternating
      ? !Number.isSafeInteger(model.swaWindow) ||
        (model.swaWindow ?? 0) <= 0 ||
        model.kvLocalLayers !== Math.ceil(layers / 2) ||
        model.kvGlobalLayers !== Math.floor(layers / 2)
      : file.architecture !== 'qwen3moe' || model.swaWindow || model.kvLocalLayers)
  )
    return null;

  const gate = placement === 'gate';
  const hostLayers = placement === 'all' || gate ? layers : placement;
  const { blockOffsets, devicePadding: pad } = file;
  const expert = gate ? file.gateExpertOffsets : file.routedExpertOffsets;
  const expertPad = gate ? file.gateExpertPaddingOffsets : file.routedExpertPaddingOffsets;
  const total = gate ? file.gateExpertBytes : file.routedExpertBytes;
  if (
    !Number.isInteger(hostLayers) ||
    hostLayers <= 0 ||
    hostLayers > layers ||
    !expert ||
    !total ||
    (gate && total >= (file.routedExpertBytes ?? 0)) ||
    !prefix(expert, layers, total) ||
    (expertPad && !prefix(expertPad, layers))
  )
    return null;

  const resident = [0];
  for (let i = 1; i <= layers; i++) {
    const excluded = expert[i] - expert[i - 1];
    const excludedPad = expertPad ? expertPad[i] - expertPad[i - 1] : 0;
    if (
      excluded <= 0 ||
      excluded >= blockOffsets[i] - blockOffsets[i - 1] ||
      excludedPad > pad.blockOffsets[i] - pad.blockOffsets[i - 1]
    )
      return null;
    const hostEnd = Math.min(i, hostLayers);
    resident.push(
      blockOffsets[i] + pad.blockOffsets[i] - expert[hostEnd] - (expertPad?.[hostEnd] ?? 0),
    );
  }

  const shared = file.sharedBytes + pad.sharedBytes;
  const head =
    file.payloadBytes -
    (file.skippedDraftBytes ?? 0) -
    file.inputBytes -
    blockOffsets[layers] -
    file.sharedBytes +
    pad.outputBytes;
  const hostWeightsGiB = (file.inputBytes + expert[hostLayers]) / GIB;
  const pos = cachePositions(contextLength, batchSize, prefixShare, model.swaWindow);
  const cells = (n: number) =>
    alternating ? Math.ceil(n / 2) * pos.local + Math.floor(n / 2) * pos.global : n;
  const cache = Math.round(req.cacheGiB * GIB);
  const workspace = Math.round(req.workspaceGiB * GIB);
  // workspace.ts charges 0.008 GiB per repeating block. The
  // remaining per-device contexts and pooled scratch are shared equally.
  const perBlock = Math.min(workspace / layers, 0.008 * GIB);
  const fixed = (workspace - perBlock * layers) / 2;
  const budgets = devices.map((d) => Math.floor(d.usableVramGB * GIB));
  let best: Split | null = null;
  // --tensor-split counts repeating blocks and one final output unit.
  // An output-only second card has no RoPE copy and no KV cache.
  for (let cut = 1; cut <= layers; cut++) {
    const first = resident[cut] + shared;
    const second = resident[layers] - resident[cut] + head + (cut < layers ? shared : 0);
    const kv = Math.round(cache * (cells(cut) / cells(layers)));
    const work = Math.round(fixed + perBlock * cut);
    const marginGiB =
      Math.min(
        budgets[0] - first - kv - work,
        budgets[1] - second - (cache - kv) - (workspace - work),
      ) / GIB;
    if (!best || marginGiB > best.marginGiB) {
      best = {
        ratios: [cut, layers + 1 - cut],
        hostWeightsGiB,
        marginGiB,
        weightsGiB: [first / GIB, second / GIB],
        cacheGiB: [kv / GIB, (cache - kv) / GIB],
        workspaceGiB: [work / GIB, (workspace - work) / GIB],
      };
    }
  }
  return best;
}
