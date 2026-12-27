// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { formatIssue, precisionIssue } from '../inference/compatibility';
import { llamaPlanIssue } from '../inference/llamaLayers';
import { compatibleCalculatorChoices, resolveCalculatorChoice } from './calculatorChoices';
import {
  calculateVramBreakdown,
  getInferenceEngine,
  getLabQuantFormat,
  getQuantFormat,
  KV_PRECISIONS,
  QUANT_FORMATS,
  round1,
  round2,
  type CalculatorState,
  type VramBreakdown,
} from './llmVramEngine';

type Patch = Partial<CalculatorState>;

export function calculatorSpeed(state: CalculatorState, estimate: VramBreakdown) {
  if (
    estimate.unsupportedReason ||
    estimate.status === 'oom' ||
    (state.modelId === 'custom' && !state.customModel.gguf) ||
    (state.gpuId === 'custom' && !estimate.isCpuOnlySystem)
  )
    return null;
  return estimate.estimatedTokPerSec;
}

export function needsRamCheck(estimate: VramBreakdown) {
  const host = estimate.hostMemory;
  return host?.status === 'unknown' && host.requiredBytes > 0;
}

// Change only one input at a time. Never resolve an unsupported format into
// a different one just to produce a comparison number.
export function compareCalculatorFormats(
  state: CalculatorState,
  current: VramBreakdown,
  kind: 'weights' | 'cache',
) {
  const { resolvedModel: model, resolvedGpu: gpu } = current;
  const choices = compatibleCalculatorChoices(state);
  const engine = getInferenceEngine(state.runtime);
  const weights = kind === 'weights';
  const baseSpeed = calculatorSpeed(state, current);
  const rows = (weights ? choices.quantIds : choices.kvIds).map((id) => {
    const patch: Patch = weights
      ? { quantId: id as CalculatorState['quantId'] }
      : { kvPrecisionId: id as CalculatorState['kvPrecisionId'] };
    const selected = id === (weights ? state.quantId : state.kvPrecisionId);
    const next = { ...state, ...patch };
    const estimate = selected ? current : calculateVramBreakdown(next);
    const speed = calculatorSpeed(next, estimate);
    return {
      id,
      selected,
      patch,
      label: weights ? estimate.effectiveQuantLabel : id.toUpperCase(),
      estimate,
      speed,
      deltaGiB: round2(estimate.totalVramGB - current.totalVramGB),
      deltaSpeed: speed === null || baseSpeed === null ? null : round1(speed - baseSpeed),
    };
  });

  const unavailable: string[] = [];
  if (weights && model.gguf) {
    unavailable.push('To change the weights, choose another GGUF file.');
  } else if (weights) {
    const other = QUANT_FORMATS.filter((q) => !choices.quantIds.includes(q.id));
    const excluded = other.filter((q) =>
      formatIssue(
        engine,
        getLabQuantFormat(q.id),
        undefined,
        model,
        gpu.vendor === 'nvidia' ? 'cuda' : gpu.vendor,
      ),
    );
    if (excluded.length)
      unavailable.push(
        `${engine.shortLabel} has no supported setup for ${excluded.map((q) => q.shortLabel).join(', ')} weights.`,
      );
    for (const q of other) {
      if (!excluded.includes(q))
        unavailable.push(
          precisionIssue(
            gpu,
            q.id,
            undefined,
            model.nativeQuantId,
            engine.id === 'llamacpp' && state.offloadLayers >= model.layers,
          ) ?? `${q.shortLabel} weights are unverified on this device.`,
        );
    }
  } else {
    for (const kv of KV_PRECISIONS) {
      if (choices.kvIds.includes(kv.id)) continue;
      unavailable.push(
        !engine.supportedKvPrecisions.includes(kv.id)
          ? `${engine.shortLabel} has no supported setup for ${kv.shortLabel} cache.`
          : (state.runtime === 'llamacpp' && llamaPlanIssue(model, kv.id)) ||
              `${kv.shortLabel} cache is unverified on this device.`,
      );
    }
  }
  return { rows, unavailable: [...new Set(unavailable)] };
}

export interface CalculatorFix {
  label: string;
  patch: Patch;
  next: CalculatorState;
  estimate: VramBreakdown;
}

function fits(state: CalculatorState, estimate: VramBreakdown) {
  if (estimate.unsupportedReason || estimate.status === 'oom') return false;
  // Some table and expert placements report RAM use without a host plan.
  // Count only the portion that the engine actually places in memory.
  if (
    estimate.hostMemory ||
    !state.hostRamGB ||
    estimate.isUnifiedSystem ||
    estimate.isCpuOnlySystem
  )
    return true;
  return (
    round2(estimate.requiredHostRamGB - estimate.nvmeExpertSpillGB) <=
    state.hostRamGB - (state.hostReserveGiB ?? 0)
  );
}

export function calculatorFitOptions(state: CalculatorState, current: VramBreakdown) {
  const local: CalculatorFix[] = [];
  const hardware: CalculatorFix[] = [];
  if (current.status !== 'oom' || current.unsupportedReason) return { local, hardware };

  // Replay the exact UI action, including the effects of a device-count or
  // runtime change. Never claim a fix from a pooled memory sum.
  for (const fix of current.smartFixes) {
    const next = resolveCalculatorChoice(state, fix.patch);
    const estimate = calculateVramBreakdown(next);
    if (!fits(next, estimate)) continue;
    const same =
      next.gpuId === state.gpuId &&
      next.gpuCount === state.gpuCount &&
      next.hostRamGB === state.hostRamGB;
    (same ? local : hardware).push({ label: fix.label, patch: fix.patch, next, estimate });
  }

  // For discrete llama.cpp plans the planner knows the minimum number of
  // blocks the CPU must take, including their KV buffers. Recheck host memory
  // at that exact cut. Only consider equal or lower precision at this workload.
  if (
    state.mode !== 'inference' ||
    local.some(
      ({ next }) =>
        next.contextLength === state.contextLength &&
        next.runtime === state.runtime &&
        next.offloadLayers === 0,
    )
  )
    return { local, hardware };

  const choices = compatibleCalculatorChoices(state);
  const cacheBytes = (id: CalculatorState['kvPrecisionId']) =>
    KV_PRECISIONS.find((k) => k.id === id)!.bytesPerElement;
  const candidates: CalculatorFix[] = [];
  for (const quantId of choices.quantIds) {
    const bits =
      quantId === 'native' ? current.resolvedModel.nativeWeightsBpw : getQuantFormat(quantId).bpw;
    if (quantId !== state.quantId && (!bits || bits >= current.effectiveBpw)) continue;
    for (const kvPrecisionId of choices.kvIds) {
      if (cacheBytes(kvPrecisionId) > cacheBytes(state.kvPrecisionId)) continue;
      const format = { quantId, kvPrecisionId };
      const probe =
        quantId === state.quantId && kvPrecisionId === state.kvPrecisionId
          ? current
          : calculateVramBreakdown({ ...state, ...format });
      // On other runtimes test the new formats at the existing placement.
      if (probe.unsupportedReason || (!probe.singleLlama && probe.status === 'oom')) continue;
      const offloadLayers = probe.singleLlama?.minimumHostLayers ?? state.offloadLayers;
      if (offloadLayers >= current.resolvedModel.layers) continue;
      const patch = { ...format, offloadLayers };
      const next = resolveCalculatorChoice(state, patch);
      if (
        next.quantId !== quantId ||
        next.kvPrecisionId !== kvPrecisionId ||
        next.runtime !== state.runtime ||
        next.contextLength !== state.contextLength ||
        next.batchSize !== state.batchSize ||
        next.gpuCount !== state.gpuCount
      )
        continue;
      const estimate = calculateVramBreakdown(next);
      if (!fits(next, estimate)) continue;
      const label = [
        estimate.effectiveQuantLabel,
        kvPrecisionId.toUpperCase() + ' cache',
        offloadLayers
          ? `${offloadLayers} CPU ${offloadLayers === 1 ? 'layer' : 'layers'}`
          : estimate.singleLlama
            ? 'All layers on GPU'
            : '',
      ]
        .filter(Boolean)
        .join(' · ');
      candidates.push({ next, estimate, patch, label });
    }
  }
  if (candidates.length) {
    const byPrecision = candidates.sort(
      (a, b) =>
        b.estimate.effectiveBpw - a.estimate.effectiveBpw ||
        cacheBytes(b.next.kvPrecisionId) - cacheBytes(a.next.kvPrecisionId),
    )[0];
    const fastest = candidates.sort(
      (a, b) =>
        (calculatorSpeed(b.next, b.estimate) ?? 0) - (calculatorSpeed(a.next, a.estimate) ?? 0),
    )[0];
    const preferred = [...new Set([byPrecision, fastest])];
    const others = local.filter(
      ({ next }) =>
        !preferred.some(
          ({ next: choice }) =>
            next.quantId === choice.quantId &&
            next.kvPrecisionId === choice.kvPrecisionId &&
            next.offloadLayers === choice.offloadLayers &&
            next.contextLength === choice.contextLength,
        ),
    );
    return { local: [...preferred, ...others], hardware };
  }
  return { local, hardware };
}
