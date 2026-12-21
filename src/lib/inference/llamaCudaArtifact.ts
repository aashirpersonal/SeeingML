// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { uniformAttention } from './cache';
import { GGUF_PROJECTIONS, ggufGatePair } from './ggufPrompt';
import { IncompleteGgufHeader } from './ggufReader';
import { cudaProjectionBlock } from './llamaCudaMatrix';
import type { CudaSequenceModel } from './llamaCudaSequence';
import { llamaDirectoryFromLayout, readLlamaLayout, type LlamaLoadFile } from './llamaDirectory';
import { supportsLlamaPrompt } from './llamaGraph';

export type LlamaArtifactId = Pick<LlamaLoadFile, 'repoId' | 'revision' | 'filename' | 'fileSize'>;

/** Static projection coverage only. Never infer execution from a file
 * recipe. O and down read ordinary activations and can have different
 * storage from the converted RMS readers. */
export function llamaCudaModelIssue(model: CudaSequenceModel) {
  const { gguf, layers, hiddenDim, intermediateSize, vocabSize, maxContext } = model;
  const matrices = gguf?.cpuMatrices;
  if (!gguf?.prompt || !matrices) return 'directory';
  if (
    gguf.prompt.architecture !== 'llama' ||
    (model.llamaGraph !== undefined && model.llamaGraph !== 'llama')
  )
    return 'architecture';
  if (
    !uniformAttention(model) ||
    !supportsLlamaPrompt(model, { gguf }, 'fp16') ||
    layers > 128 ||
    ![vocabSize, maxContext].every((n) => Number.isSafeInteger(n) && n > 0) ||
    !Number.isSafeInteger(intermediateSize) ||
    model.sparseAttnIndexerPool ||
    model.sparseAttnIndexerDim
  )
    return 'geometry';
  if (gguf.prompt.normScratch !== true) return 'normalization';
  const valid = (t: number, n: number) => {
    const size = cudaProjectionBlock(t);
    return size > 0 && n % size === 0;
  };
  if (!valid(matrices.output, hiddenDim)) return 'output-matrix';
  if (!Array.isArray(matrices.blocks) || matrices.blocks.length !== layers) return 'directory';
  for (const block of matrices.blocks) {
    if (!Array.isArray(block) || block.length !== GGUF_PROJECTIONS.length) return 'directory';
    for (const [i, role] of GGUF_PROJECTIONS.entries()) {
      if (!valid(block[i], role === 'ffn_down' ? intermediateSize : hiddenDim)) return 'matrix';
    }
    if (!ggufGatePair(block[4], block[5], intermediateSize)) return 'gate-pair';
  }
  if (gguf.prompt.matchedGateLayers !== layers) return 'gate-pair';
  return null;
}

// llama-model.cpp:1729–1788,1830 and models/llama.cpp:7. Typed
// metadata can disappear from the compact projection inventory.
function metadataIssue({
  metadataTypes: types,
  metadata,
}: ReturnType<typeof readLlamaLayout>['header']) {
  const rms = 'llama.attention.layer_norm_rms_epsilon';
  if (!types.has(rms)) return 'missing-rms';
  if (types.get(rms) !== 6) return 'rms-type';
  const rope = 'llama.rope.';
  if (types.has(rope + 'section_order') && metadata.get(rope + 'section_order') !== 'tyxz')
    return 'section-order';
  if (types.has(rope + 'scaling.finetuned') && types.get(rope + 'scaling.finetuned') !== 7)
    return 'rope-type';
  const factor = types.has(rope + 'scaling.factor') ? 'scaling.factor' : 'scale_linear';
  for (const k of [
    factor,
    ...[
      'alpha',
      'attn_factor',
      'yarn_ext_factor',
      'yarn_attn_factor',
      'yarn_beta_fast',
      'yarn_beta_slow',
    ].map((s) => 'scaling.' + s),
  ]) {
    if (types.has(rope + k) && types.get(rope + k) !== 6) return 'rope-type';
  }
  return null;
}

// The parser owns these fresh records. Bind file identity to the exact
// inspected matrices and geometry. A spread or structured clone must
// be inspected again before it can represent the original file.
class InspectedArtifact {
  readonly status = 'candidate' as const;
  constructor(
    readonly identity: LlamaArtifactId,
    readonly model: CudaSequenceModel,
  ) {
    Object.freeze(identity);
    const gguf = model.gguf;
    if (gguf?.cpuMatrices) {
      for (const block of gguf.cpuMatrices.blocks) Object.freeze(block);
      Object.freeze(gguf.cpuMatrices.blocks);
      Object.freeze(gguf.cpuMatrices);
      Object.freeze(gguf.prompt);
      Object.freeze(gguf);
    }
    Object.freeze(model);
    Object.freeze(this);
  }
}

export function isInspectedLlamaArtifact(value: unknown) {
  return value instanceof InspectedArtifact;
}

/** Read the same-revision directory once. The projection and metadata
 * checks cannot establish successful loading, tokenizer validity or
 * effective runtime overrides. Keep the result separate from public
 * GGUF import, which also supports other backends and graph families. */
export function inspectLlamaCudaArtifact(file: LlamaLoadFile) {
  const result = inspectLlamaCudaLayout(file);
  return result.status === 'candidate' ? result.artifact : result;
}

// Keep the load inventory local to the caller. A compact inspected
// artifact does not retain the tensor directory or raw header.
export function inspectLlamaCudaLayout(file: LlamaLoadFile) {
  const { repoId, revision, filename, fileSize } = file;
  const identity = { repoId, revision, filename, fileSize };
  if (!repoId || !/^[0-9a-f]{40}$/i.test(revision) || !filename)
    return { status: 'unknown', reason: 'artifact-identity' } as const;
  let layout: ReturnType<typeof readLlamaLayout>;
  try {
    layout = readLlamaLayout({ ...identity, headerBytes: file.headerBytes });
  } catch (error) {
    if (error instanceof IncompleteGgufHeader)
      return { status: 'unknown', reason: 'directory-prefix' } as const;
    if (!(error instanceof Error)) throw error;
    return {
      status: 'outside-profile',
      reason: 'directory-layout',
      detail: error.message,
    } as const;
  }
  const { model: spec, prompt, vocabSize } = layout;
  if (prompt.architecture !== 'llama')
    return { status: 'outside-profile', reason: 'architecture' } as const;
  const metadata = metadataIssue(layout.header);
  if (metadata === 'missing-rms') return { status: 'unknown', reason: metadata } as const;
  if (metadata) return { status: 'outside-profile', reason: metadata } as const;
  const { intermediateSize, maxContext, isMoE, tieWordEmbeddings } = spec;
  if (!intermediateSize || !maxContext || isMoE === undefined || tieWordEmbeddings === undefined)
    return { status: 'unknown', reason: 'geometry' } as const;
  const model: CudaSequenceModel = {
    ...spec,
    vocabSize,
    intermediateSize,
    maxContext,
    isMoE,
    tieWordEmbeddings,
  };
  const issue = llamaCudaModelIssue(model);
  if (issue) return { status: 'outside-profile', reason: issue } as const;
  return {
    status: 'candidate',
    artifact: new InspectedArtifact(identity, model),
    directory: llamaDirectoryFromLayout(identity, layout),
  } as const;
}
