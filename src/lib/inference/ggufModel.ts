// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { tensorPaddingBytes } from './llamaAllocation';
import { ggufMatrixTypes, ggufPrompt, type GgufMatrices, type GgufPrompt } from './ggufPrompt';
import { ggmlQuantBytesPerElement, type readGgufHeader } from './ggufReader';
import type { CustomModelSpec, QuantId } from '../utils/llmVramEngine';

type Directory = ReturnType<typeof readGgufHeader>;

// Keep the selected file's identity and compact per-layer totals. Tensor names,
// tokenizer entries and raw header bytes do not need to enter calculator state.
export interface GgufInventory {
  readonly revision: string;
  readonly filename: string;
  readonly quantId: QuantId;
  readonly prompt?: GgufPrompt;
  /** Shared by CPU and CUDA dispatch. Keep the existing inventory key. */
  readonly cpuMatrices?: GgufMatrices;
  readonly fileSize: number;
  readonly dataStart: number;
  readonly payloadBytes: number;
  readonly tensorCount: number;
  readonly inputBytes: number;
  readonly sharedBytes: number;
  /** Prefix sum, including zero. Subtract endpoints for an arbitrary device range. */
  readonly blockOffsets: readonly number[];
  readonly blockParameters: number;
  /** Extra device allocation only. Never add this to stored payload or host weights. */
  readonly devicePadding: {
    readonly blockOffsets: readonly number[];
    readonly sharedBytes: number;
    readonly outputBytes: number;
  };
}

// File recipes and tensor types use different enums. A K_M recipe can contain
// several actual encodings. Its label never determines the allocation size.
// llama.cpp 7b923e60, gguf-py/gguf/constants.py, LlamaFileType.
const recipes = new Map<number, readonly [QuantId, number]>([
  [1, ['fp16', 1]],
  [7, ['q8_0', 8]],
  [10, ['q2_k', 10]],
  [12, ['q3_k_m', 11]],
  [15, ['q4_k_m', 12]],
  [17, ['q5_k_m', 13]],
  [18, ['q6_k', 14]],
  [28, ['iq2_s', 22]],
]);

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error('Cannot verify this GGUF. ' + message);
}

/** Require the dense text layouts loaded by src/models/{llama,qwen2,qwen3}.cpp.
 * A complete single-file directory is a prerequisite for detecting a tied head. */
export function modelFromGguf(
  repoId: string,
  revision: string,
  file: { filename: string; fileSize: number; header: Directory },
): CustomModelSpec & { gguf: GgufInventory } {
  const { filename, fileSize, header } = file;
  const { metadata, arrayLengths, tensors, dataStart, payloadBytes } = header;
  const arch = metadata.get('general.architecture');
  check(
    arch === 'llama' || arch === 'qwen2' || arch === 'qwen3',
    'Supported architectures are dense Llama, Qwen2 and Qwen3.',
  );
  check(
    !arrayLengths.has('general.type') && (metadata.get('general.type') ?? 'model') === 'model',
    'A complete model is required.',
  );
  // llama-model.cpp:1638, llama-context.cpp:328–332,363. Noncausal
  // attention does not clamp the logical batch to the requested context.
  const causal = arch + '.attention.causal';
  check(
    !arrayLengths.has(causal) && (metadata.get(causal) ?? true) === true,
    'Only causal text attention is supported.',
  );
  const recipe = metadata.get('general.file_type');
  const format = typeof recipe === 'number' ? recipes.get(recipe) : undefined;
  check(
    format && tensors.some((t) => t.type === format[1] && t.dimensions.length === 2),
    'Missing, unsupported or inconsistent weight format. Choose a supported single-file quantization.',
  );
  const [quantId] = format;
  function integer(field: string, min: number, max: number, fallback?: number) {
    const key = arch + '.' + field;
    const v = metadata.get(key) ?? fallback;
    check(
      !arrayLengths.has(key) &&
        typeof v === 'number' &&
        Number.isSafeInteger(v) &&
        v >= min &&
        v <= max,
      'Missing or unsupported ' + field + '.',
    );
    return v;
  }
  for (const key of [
    'attention.sliding_window',
    'expert_count',
    'expert_group_count',
    'expert_used_count',
    'leading_dense_block_count',
    'nextn_predict_layers',
  ]) {
    integer(key, 0, 0, 0); // Absent or zero only. Other layouts need their own placement model.
  }
  const layers = integer('block_count', 4, 256);
  const hiddenDim = integer('embedding_length', 512, 32768);
  const intermediateSize = integer('feed_forward_length', 512, 262144);
  const maxContext = integer('context_length', 2048, 2097152);
  const numHeads = integer('attention.head_count', 1, 256);
  const numKvHeads = integer('attention.head_count_kv', 1, numHeads, numHeads);
  check(numHeads % numKvHeads === 0, 'KV heads must divide the query head count.');
  const defaultWidth = hiddenDim / numHeads;
  const headDim = integer('attention.key_length', 32, 512, defaultWidth);
  const valueDim = integer('attention.value_length', 32, 512, defaultWidth);
  check(
    headDim === valueDim && (arch !== 'qwen2' || headDim === defaultWidth),
    'This head layout needs a different KV calculation.',
  );
  const q = numHeads * headDim,
    kv = numKvHeads * headDim;

  const remaining = new Map(tensors.map((t) => [t.name, t]));
  const prompt = ggufPrompt(remaining, arch, layers, intermediateSize);
  const cpuMatrices = prompt ? ggufMatrixTypes(remaining, layers) : undefined;
  let parameters = 0;
  let padding = 0;
  function take(name: string, dimensions: number[], optional = false) {
    const t = remaining.get(name);
    if (!t && optional) return 0;
    check(
      t &&
        t.dimensions.length === dimensions.length &&
        dimensions.every((n, i) => n === t.dimensions[i]),
      'Missing or inconsistent tensor ' + name + '.',
    );
    remaining.delete(name);
    padding += tensorPaddingBytes(t.bytes, t.dimensions[0], ggmlQuantBytesPerElement(t.type));
    parameters += dimensions.reduce((a, b) => a * b, 1);
    return t.bytes;
  }
  const vocabSize = remaining.get('token_embd.weight')?.dimensions[1];
  check(
    vocabSize && vocabSize >= 1000 && vocabSize <= 2_097_152,
    'The token embedding matrix is incomplete.',
  );
  check(
    integer('vocab_size', 1, 2_097_152, vocabSize) === vocabSize &&
      integer('vocab_size_out', 1, 2_097_152, vocabSize) === vocabSize &&
      (arrayLengths.get('tokenizer.ggml.tokens') ?? vocabSize) === vocabSize,
    'Vocabulary and embedding counts disagree.',
  );
  const inputBytes = take('token_embd.weight', [hiddenDim, vocabSize]);
  const tieWordEmbeddings = !remaining.has('output.weight');
  // The output device loads either its own tensor or a copy of the input.
  if (!tieWordEmbeddings) padding = 0;
  take('output.weight', [hiddenDim, vocabSize], true);
  take('output_norm.weight', [hiddenDim]);
  if (arch === 'qwen2') take('output.bias', [vocabSize], true);
  const outputPadding = padding;
  padding = 0;
  // The same RoPE tensor can be referenced by each layer. It needs one
  // payload per distinct layer device, independently of the output head.
  // llama-model-loader.cpp:1089–1100 constructs a RoPE probe with
  // this weight as the factor tensor. ggml.c:4386–4389 requires F32.
  const factors = remaining.get('rope_freqs.weight');
  check(!factors || factors.type === 0, 'RoPE frequencies must use F32 storage.');
  const sharedBytes =
    arch === 'llama'
      ? take('rope_freqs.weight', [integer('rope.dimension_count', 1, headDim, headDim) / 2], true)
      : 0;
  const sharedPadding = padding;
  padding = 0;
  const paddingOffsets = [0];
  const nonBlockParameters = parameters;
  const blockOffsets = [0];
  for (let i = 0; i < layers; i++) {
    let bytes = 0;
    const block = (name: string, dims: number[], optional = false) => {
      bytes += take('blk.' + i + '.' + name, dims, optional);
    };
    block('attn_norm.weight', [hiddenDim]);
    block('ffn_norm.weight', [hiddenDim]);
    if (remaining.has('blk.' + i + '.attn_qkv.weight')) {
      block('attn_qkv.weight', [hiddenDim, q + 2 * kv]);
      block('attn_qkv.bias', [q + 2 * kv], true);
    } else {
      for (const [key, width] of [
        ['q', q],
        ['k', kv],
        ['v', kv],
      ] as const) {
        block('attn_' + key + '.weight', [hiddenDim, width]);
        block('attn_' + key + '.bias', [width], true);
      }
    }
    block('attn_output.weight', [q, hiddenDim]);
    if (arch === 'llama') block('attn_output.bias', [hiddenDim], true);
    if (arch === 'qwen3') {
      block('attn_q_norm.weight', [headDim]);
      block('attn_k_norm.weight', [headDim]);
    }
    block('ffn_gate.weight', [hiddenDim, intermediateSize]);
    block('ffn_up.weight', [hiddenDim, intermediateSize]);
    block('ffn_down.weight', [intermediateSize, hiddenDim]);
    blockOffsets.push(blockOffsets[i] + bytes);
    paddingOffsets.push(padding);
  }
  check(
    remaining.size === 0,
    'The directory contains tensors outside the supported text model layout.',
  );
  const totalParamsB = parameters / 1e9;
  check(
    Number.isSafeInteger(parameters) && totalParamsB >= 0.1 && totalParamsB <= 3000,
    'Stored parameter count exceeds calculator limits.',
  );
  const gguf: GgufInventory = {
    filename,
    revision,
    fileSize,
    dataStart,
    tensorCount: tensors.length,
    payloadBytes,
    quantId,
    ...(prompt && { prompt, cpuMatrices }),
    inputBytes,
    sharedBytes,
    blockOffsets,
    blockParameters: parameters - nonBlockParameters,
    devicePadding: {
      blockOffsets: paddingOffsets,
      sharedBytes: sharedPadding,
      outputBytes: outputPadding,
    },
  };
  return {
    name: repoId.split('/')[1],
    hfRepoId: repoId,
    gguf,
    totalParamsB,
    activeParamsB: totalParamsB,
    isMoE: false,
    layers,
    hiddenDim,
    intermediateSize,
    numHeads,
    numKvHeads,
    headDim,
    vocabSize,
    maxContext,
    tieWordEmbeddings,
    attentionType: numHeads === numKvHeads ? 'mha' : numKvHeads === 1 ? 'mqa' : 'gqa',
    nativeQuantId: quantId,
    nativeQuantLabel: 'GGUF ' + quantId.toUpperCase(),
    nativeWeightsBpw: (8 * payloadBytes) / parameters,
  };
}
