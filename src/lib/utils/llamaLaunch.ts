// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { KvPrecisionId } from '../inference/cache';
import { LLAMA_BATCH, LLAMA_UBATCH, llamaServerContext } from '../inference/llamaContext';

const llamaCacheTypes: Record<KvPrecisionId, string> = {
  fp16: 'f16',
  fp8: 'q8_0',
  q8: 'q8_0',
  q4: 'q4_0',
};

// Keep an out-of-memory result distinct from a backend incompatibility.
export const moeMemoryFailure = {
  label: 'Insufficient memory for this split',
  command: '# This MoE placement exceeds its memory budget.',
} as const;

export function llamaCacheFlags(precision: KvPrecisionId, fixed: boolean) {
  if (!fixed && precision === 'fp16') return '';
  const type = llamaCacheTypes[precision];
  return ` -ctk ${type} -ctv ${type}`;
}

// A base repository and a quantization tag do not identify a GGUF artifact.
export function fixedLlamaModel(modelId: string, quantTag: string, filename?: string, shardCount = 1) {
  if (filename) {
    // The file path is untrusted Hub data. Use a neutral path if the name
    // contains shell metacharacters, even inside a quoted argument.
    const local = /^[a-zA-Z0-9 @._+/-]+$/.test(filename) ? filename : 'model.gguf';
    return {
      note: shardCount > 1
        ? '# Point to the first GGUF shard and place all parts in the same directory.\n'
        : '# Replace the path with the selected local GGUF file.\n',
      target: `-m "path/to/${local}"`,
      flags: '',
    };
  }
  const name = modelId.replace(/[^a-zA-Z0-9._-]/g, '-');
  return {
    note: '# Replace the path with the matching GGUF file.\n',
    target: `-m "path/to/${name}-${quantTag}.gguf"`,
    flags: '',
  };
}

// Upstream llama.cpp only. Forks have independent CLI contracts.
// https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
// https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md
export function llamaModelArgs(
  modelId: string,
  repo: string,
  quantTag: string,
  spec: { readonly effectiveMode: 'off' | 'mtp' | 'dflash'; readonly draftTokens: number },
) {
  if (spec.effectiveMode === 'off') {
    if (quantTag === 'NVFP4' || quantTag === 'MXFP4') return fixedLlamaModel(modelId, quantTag);
    return { note: '', target: `-hf ${repo}:${quantTag}`, flags: '' };
  }

  // No GGUF inventory is pinned for these profiles. Use explicit local path
  // templates so a base repository cannot select a different quant or draft.
  const name = modelId.replace(/[^a-zA-Z0-9._-]/g, '-');
  const { target } = fixedLlamaModel(name, quantTag);
  const limit = `--spec-draft-n-max ${spec.draftTokens}`;
  if (spec.effectiveMode === 'mtp') {
    return {
      note: '# Replace the path with a target GGUF containing MTP heads.\n',
      target,
      flags: ` --spec-type draft-mtp ${limit}`,
    };
  }
  return {
    note: '# Replace both paths with the target GGUF and its matching DFlash2 draft.\n',
    target,
    flags: ` --spec-type draft-dflash2 ${limit} --spec-draft-model "path/to/${name}-DFlash2.gguf"`,
  };
}

// ggml-org/llama.cpp 7b923e60, ggml-backend.cpp:1433–1446. A host
// weight can be copied to CUDA during prefill even with zero GPU layers.
// Pin host operations for fixed GPU plans (including embedding lookup).
// At zero layers remove model GPU backends entirely, see common/arg.cpp:1153.
export function llamaExecutionFlag(gpuLayers: number) {
  return gpuLayers === 0 ? '--device none' : '--no-op-offload';
}

export function fixedLlamaFlags(gpuLayers: number, split?: string, cudaCount = 0, slots = 1): string {
  const placement = split
    ? `--split-mode layer --fit off --tensor-split ${split}`
    : '--split-mode none --fit off';
  // --device names are logical ordinals after CUDA_VISIBLE_DEVICES.
  // Without a list llama.cpp can include extra cards in the split.
  const devices = gpuLayers > 0 && cudaCount > 0
    ? ` --device ${Array.from({ length: cudaCount }, (_, i) => `CUDA${i}`).join(',')}`
    : '';
  const main = gpuLayers > 0 && cudaCount === 1 ? ' --main-gpu 0' : '';
  const kv = gpuLayers > 0 ? ' --kv-offload' : '';
  return ` ${placement} -b ${LLAMA_BATCH} -ub ${LLAMA_UBATCH} ${llamaExecutionFlag(gpuLayers)}${devices}${main}${kv}${slots === 1 ? ' -np 1' : ''}`;
}

export const serverMemoryFailure = {
  label: 'Insufficient memory for concurrent users',
  command: '# Reduce the number of users or tokens per user before starting the server.',
} as const;

// Positive -np avoids the server's auto-parallel shared pool. Keep idle
// prompt history out of host RAM and separate these limits from -b / -ub.
export function llamaFrontend(length: number, slots: number, fixed: boolean) {
  if (slots === 1) return { program: 'llama-cli', context: `-c ${length}` };
  const { requested, slotLimit } = llamaServerContext(length, slots);
  const sizing = fixed ? '' : `--fit off -b ${LLAMA_BATCH} -ub ${LLAMA_UBATCH} `;
  return {
    program: 'llama-server',
    context: `${sizing}-np ${slots} -c ${requested} --no-kv-unified --kv-unified-per-slot ${slotLimit} --cache-ram 0 --no-cache-idle-slots`,
  };
}
