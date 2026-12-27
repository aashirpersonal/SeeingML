// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  applyCalculatorPatch,
  canShareServingPrefix,
  getGpuPreset,
  getInferenceEngine,
  getLabQuantFormat,
  getValidGpuCounts,
  isGpuOnlyQuant,
  resolveModel,
  KV_PRECISIONS,
  QUANT_FORMATS,
  RUNTIME_ENGINES,
  type CalculatorState,
  type CalculatorMode,
  type QuantId,
  type RuntimeEngine,
} from './llmVramEngine';
import { precisionIssue, formatIssue, modelIssue, boardIssue } from '../inference/compatibility';
import { llamaPlanIssue } from '../inference/llamaLayers';
import { llamaCudaAttentionIssue } from '../inference/llamaCudaAttention';
import { tensorIssue, llamaBackendIssue, llamaSplitIssue } from '../inference/devicePlan';
import { uniformAttention } from '../inference/cache';
import { LLAMA_MAX_SLOTS } from '../inference/llamaContext';

// Dependency order: artifact, device/count, runtime, format, workload. Availability
// is distinct from capacity. Deliberately allow a valid configuration to be too large.
export function compatibleCalculatorChoices(state: CalculatorState, preferredFormat?: QuantId) {
  const model = resolveModel(state.modelId, state.customModel);
  const gpu = getGpuPreset(state.gpuId, state.customGpu);
  const file = model.gguf;
  const native = model.nativeQuantId;
  const modeIds: CalculatorMode[] = file
    ? ['inference']
    : ['inference', 'lora', 'qlora', 'full_ft'];
  const formats: QuantId[] = file ? [file.quantId] : QUANT_FORMATS.map((q) => q.id);
  if (!file && native === 'native') formats.unshift('native');
  const weightsFor = (id: RuntimeEngine) => {
    const runtime = getInferenceEngine(id);
    return formats.filter((q) => {
      if (
        formatIssue(
          runtime,
          getLabQuantFormat(q),
          undefined,
          model,
          gpu.vendor === 'nvidia' ? 'cuda' : gpu.vendor,
        )
      )
        return false;
      if (
        precisionIssue(
          gpu,
          q,
          undefined,
          native,
          id === 'llamacpp' && state.offloadLayers >= model.layers,
        )
      )
        return false;
      if (file || (id === 'llamacpp' && q === 'mxfp4')) return true;
      if (gpu.id === 'custom' && isGpuOnlyQuant(q)) return false;
      if (gpu.isCpuOnly || gpu.isAppleSilicon) return !isGpuOnlyQuant(q);
      return true;
    });
  };
  const cacheFor = (id: RuntimeEngine) => {
    const runtime = getInferenceEngine(id);
    return KV_PRECISIONS.map((kv) => kv.id).filter(
      (kv) =>
        runtime.supportedKvPrecisions.includes(kv) &&
        (kv !== 'fp8' || (gpu.id !== 'custom' && gpu.supportsFp8)) &&
        (id !== 'llamacpp' || !llamaPlanIssue(model, kv)),
    );
  };
  const runtimeIds = RUNTIME_ENGINES.map((rt) => rt.id).filter((id) => {
    const rt = getInferenceEngine(id);
    if (file && id !== 'llamacpp') return false;
    if (
      boardIssue(gpu) ||
      !rt.supportedVendors.includes(gpu.vendor) ||
      (rt.requiresDiscreteGpu && gpu.isUnified) ||
      modelIssue(id, model.isMoE)
    )
      return false;
    if (id === 'llamacpp') {
      if (
        !gpu.isCpuOnly &&
        state.offloadLayers < model.layers &&
        llamaCudaAttentionIssue(model, gpu)
      )
        return false;
      if (state.gpuCount > 1) {
        if (file && (gpu.isUnified || gpu.isCpuOnly || !uniformAttention(model))) return false;
        if (
          !gpu.isUnified &&
          !gpu.isCpuOnly &&
          (llamaBackendIssue(state.gpuCount) ||
            (uniformAttention(model) && llamaSplitIssue(model.layers, state.gpuCount)))
        )
          return false;
      }
    }
    if (rt.isServing && !gpu.isUnified && tensorIssue(model, state.gpuCount)) return false;
    return weightsFor(id).length > 0 && cacheFor(id).length > 0;
  });
  let runtime = runtimeIds.includes(state.runtime) ? state.runtime : runtimeIds[0];
  if (preferredFormat && runtime && !weightsFor(runtime).includes(preferredFormat)) {
    // Show the native checkpoint's memory requirement before suggesting CPU or SSD streaming.
    const matches = runtimeIds.filter((id) => weightsFor(id).includes(preferredFormat));
    runtime = matches.find((id) => getInferenceEngine(id).isServing) ?? matches[0] ?? runtime;
  }
  return {
    modeIds,
    runtimeIds,
    runtime,
    quantIds: runtime ? weightsFor(runtime) : [],
    kvIds: runtime ? cacheFor(runtime) : [],
    maxBatch: file ? 1 : LLAMA_MAX_SLOTS,
    maxContext: Math.min(model.maxContext, 2097152),
  };
}

// On shared-memory devices the only separate destination for these tables is SSD.
export function supportsLookupTableMove(runtime: RuntimeEngine, discrete: boolean) {
  const engine = getInferenceEngine(runtime);
  return engine.supportsTablePlacement && (discrete || engine.supportsSsdTableDirectIo);
}

export function resolveCalculatorChoice(
  state: CalculatorState,
  patch: Partial<CalculatorState>,
): CalculatorState {
  const next = { ...applyCalculatorPatch(state, patch) };
  const gpu = getGpuPreset(next.gpuId, next.customGpu);
  const model = resolveModel(next.modelId, next.customModel);
  if (!getValidGpuCounts(gpu).includes(next.gpuCount)) {
    next.gpuCount = 1;
    next.gpuReservesGiB = undefined;
  }
  // A new repository supplies its own weight format. Later edits remain user-controlled.
  const importedFormat =
    next.mode === 'inference' &&
    patch.modelId === 'custom' &&
    patch.customModel?.sourceKind === 'hub-config' &&
    patch.runtime === undefined
      ? model.nativeQuantId
      : undefined;
  let options = compatibleCalculatorChoices(next, importedFormat);
  if (next.mode === 'inference' && !options.runtimeIds.length && next.gpuCount > 1) {
    // Keep the selected device type when changing a model invalidates its split.
    next.gpuCount = 1;
    next.gpuReservesGiB = undefined;
    options = compatibleCalculatorChoices(next, importedFormat);
  }
  if (!options.modeIds.includes(next.mode)) next.mode = 'inference';
  next.contextLength = Math.min(options.maxContext, Math.max(256, next.contextLength));
  next.batchSize = Math.max(
    1,
    Math.min(next.mode === 'inference' ? options.maxBatch : 32, next.batchSize),
  );
  if (next.mode !== 'inference') return next;
  next.runtime = options.runtime ?? 'llamacpp';
  if (importedFormat) next.quantId = importedFormat;
  if (!options.quantIds.includes(next.quantId)) {
    next.quantId =
      [model.defaultQuantId, model.nativeQuantId, 'fp16', 'q4_k_m'].find(
        (id): id is QuantId => !!id && options.quantIds.includes(id as QuantId),
      ) ??
      options.quantIds[0] ??
      model.gguf?.quantId ??
      next.quantId;
  }
  if (!options.kvIds.includes(next.kvPrecisionId)) next.kvPrecisionId = options.kvIds[0] ?? 'fp16';
  const rt = getInferenceEngine(next.runtime);
  if (!canShareServingPrefix(next.runtime) || next.batchSize === 1) next.prefixCacheShare = 0;
  const discrete = !gpu.isUnified && !gpu.isCpuOnly;
  if (!discrete || !rt.supportsCpuLayerOffload) next.offloadLayers = 0;
  if (!supportsLookupTableMove(next.runtime, discrete)) next.offloadTables = false;
  if (!discrete || !model.isMoE || next.runtime !== 'llamacpp') {
    next.moeOffloadLayers = 0;
    next.llamaMoeCache = false;
  }
  if (next.runtime !== 'strata') next.kvStreaming = false;
  if (
    discrete &&
    next.runtime === 'llamacpp' &&
    next.gpuCount > 1 &&
    llamaSplitIssue(model.layers - next.offloadLayers, next.gpuCount)
  ) {
    next.offloadLayers = Math.max(0, model.layers - next.gpuCount + 1);
  }
  return next;
}
