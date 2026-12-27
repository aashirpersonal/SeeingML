// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { LLAMA_UBATCH, llamaCacheLength } from './llamaContext';
import { GIB } from './residentMemory';
import type { ModelPreset } from '../data/llmModels';

export type CpuExpertPlacement = number | 'all' | 'gate';

type ExpertModel = Pick<ModelPreset, 'id' | 'layers' | 'gguf' | 'isMoE'>;

// Fused gate/up tensors cannot be split with --override-tensor. For catalog
// estimates only expose models with a known separate gate projection.
export function hasExpertGates(model: ExpertModel) {
  return model.gguf
    ? (model.gguf.gateExpertBytes ?? 0) > 0
    : model.id === 'gpt-oss-20b' || model.id === 'gpt-oss-120b';
}

export function validCpuExperts(model: ExpertModel, value: CpuExpertPlacement) {
  return (
    model.isMoE &&
    (value === 'gate'
      ? hasExpertGates(model)
      : value === 'all' || (Number.isInteger(value) && value > 0 && value <= model.layers))
  );
}

/** CPU share of routed tensors only. A mixed-quant GGUF can vary by block and projection. */
export function cpuExpertFraction(model: ExpertModel, placement: CpuExpertPlacement): number {
  const file = model.gguf;
  if (placement === 'all') return 1;
  if (placement === 'gate') {
    return file?.routedExpertBytes && file.gateExpertBytes
      ? file.gateExpertBytes / file.routedExpertBytes
      : 1 / 3;
  }
  const bytes = file?.routedExpertOffsets?.[placement];
  return bytes !== undefined && file?.routedExpertBytes
    ? bytes / file.routedExpertBytes
    : placement / model.layers;
}

// Effective system bandwidth already accounts for channels and NUMA.
// Sparse matvecs sustain about half a streaming copy in the initial
// desktop/laptop runs. Do not apply the dynamic cache miss model again.
export const CPU_EXPERT_STREAM_EFFICIENCY = 0.5;

/** Estimate live buffers for one CUDA llama.cpp GGUF with static expert
 * placement. Graph storage is reused between blocks. The untied input
 * embedding stays on the host even with all attention layers on CUDA. */
export function staticExpertMemory(model: ModelPreset, context: number, baseGiB: number) {
  const file = model.gguf;
  if (!file?.routedExpertParameters || !model.numExperts || !model.expertsPerTok) return null;
  const h = model.hiddenDim;
  const width = file.routedExpertParameters / (3 * h * model.layers * model.numExperts);
  const rows = Math.min(LLAMA_UBATCH, context);
  const crossing = rows * (2 * llamaCacheLength(context) + 16 * h + 28) + 8;
  const attention = 8 * rows * model.numHeads * model.headDim + 4 * rows * h;
  const ffn = 4 * rows * (h + model.expertsPerTok * Math.max(width * 3, width + h));
  const output = 4 * (h + model.vocabSize);
  return {
    inputGiB: model.tieWordEmbeddings ? 0 : file.inputBytes / GIB,
    workspaceGiB: baseGiB + (crossing + Math.max(ffn, attention, output)) / GIB,
  };
}
