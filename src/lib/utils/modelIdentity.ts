// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import type { CustomModelSpec } from './llmVramEngine';

// An edited architecture no longer describes the file. Copy only geometry so
// no tensor counts, format assumptions or repository references survive.
export function editableArchitecture(model: CustomModelSpec): CustomModelSpec {
  if (!model.gguf && !model.hfRepoId && !model.sourceKind) return model;
  return {
    name: 'Custom model',
    localOnly: true,
    sourceKind: 'edited',
    totalParamsB: model.totalParamsB,
    activeParamsB: model.activeParamsB,
    layers: model.layers,
    hiddenDim: model.hiddenDim,
    numHeads: model.numHeads,
    numKvHeads: model.numKvHeads,
    headDim: model.headDim,
    attentionType: model.attentionType,
    vocabSize: model.vocabSize,
    intermediateSize: model.intermediateSize,
    tieWordEmbeddings: model.tieWordEmbeddings,
    maxContext: model.maxContext,
  };
}
