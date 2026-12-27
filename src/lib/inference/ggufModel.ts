// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { check, ggufLayout } from './ggufLayout';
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
  readonly architecture?: string;
  readonly shardCount?: number;
  readonly quantLabel?: string;
  /** Which expert projections use MXFP4 in the verified mixed recipe. */
  readonly mixedMxfp4Experts?: 'routed' | 'shared';
  /** Included in payloadBytes on disk. Unloaded for the base model estimate. */
  readonly skippedDraftBytes?: number;
  readonly routedExpertBytes?: number;
  /** Cumulative routed bytes after each block, starting with zero for --n-cpu-moe. */
  readonly routedExpertOffsets?: readonly number[];
  /** Only standalone gate projections, excluding routers and fused gate/up tensors. */
  readonly gateExpertBytes?: number;
  readonly gateExpertOffsets?: readonly number[];
  readonly gateExpertPaddingOffsets?: readonly number[];
  readonly routedExpertPaddingOffsets?: readonly number[];
  readonly routedExpertParameters?: number;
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
const recipes = new Map<number, readonly [QuantId, number, string?]>([
  [1, ['fp16', 1]],
  [2, ['native', 2, 'Q4_0']],
  [3, ['native', 3, 'Q4_1']],
  [7, ['q8_0', 8]],
  [8, ['native', 6, 'Q5_0']],
  [9, ['native', 7, 'Q5_1']],
  [10, ['q2_k', 10]],
  [11, ['native', 11, 'Q3_K_S']],
  [12, ['q3_k_m', 11]],
  [13, ['native', 11, 'Q3_K_L']],
  [14, ['native', 12, 'Q4_K_S']],
  [15, ['q4_k_m', 12]],
  [16, ['native', 13, 'Q5_K_S']],
  [17, ['q5_k_m', 13]],
  [18, ['q6_k', 14]],
  [19, ['native', 16, 'IQ2_XXS']],
  [20, ['native', 17, 'IQ2_XS']],
  [21, ['native', 10, 'Q2_K_S']],
  [23, ['native', 18, 'IQ3_XXS']],
  [24, ['native', 19, 'IQ1_S']],
  [25, ['native', 20, 'IQ4_NL']],
  [26, ['native', 21, 'IQ3_S']],
  [27, ['native', 21, 'IQ3_M']],
  [28, ['iq2_s', 22]],
  [29, ['native', 22, 'IQ2_M']],
  [30, ['native', 23, 'IQ4_XS']],
  [31, ['native', 29, 'IQ1_M']],
  [32, ['native', 30, 'BF16']],
  [38, ['mxfp4', 39]],
  [39, ['nvfp4', 40]],
]);

// A Qwen3.5 MoE export can retain the base Q4_K_M file tag after every Q4_K
// matrix has been replaced. Verify the replacement recipe by tensor role,
// independently of the filename. validateBlock still checks every name and axis.
function hasRoutedMxfp4Experts(
  tensors: ReadonlyMap<string, Directory['tensors'][number]>,
  layers: number,
): boolean {
  let mxLayers = 0;
  for (let i = 0; i < layers; i++) {
    const prefix = 'blk.' + i + '.ffn_';
    const gate = tensors.get(prefix + 'gate_exps.weight')?.type;
    const up = tensors.get(prefix + 'up_exps.weight')?.type;
    const down = tensors.get(prefix + 'down_exps.weight')?.type;
    if (gate !== up) return false;
    if (gate === 39 && down === 13) mxLayers++; // MXFP4 gate/up, Q5_K down
    else if (gate !== 13 || down !== 14) return false; // Q5_K gate/up, Q6_K down
  }
  if (!mxLayers) return false;
  for (const { name, dimensions, type } of tensors.values()) {
    if (name.endsWith('_exps.weight')) continue;
    const fp32 =
      dimensions.length === 1 ||
      name.endsWith('.ffn_gate_inp.weight') ||
      name.endsWith('.ssm_conv1d.weight');
    if (type !== (fp32 ? 0 : 8)) return false; // F32 controls, Q8_0 matrices
  }
  return true;
}

// Qwen3-Coder-Next Q3_K_M stores only the small, always-on shared expert
// matrices as MXFP4. The routed experts use K-quants throughout.
function hasSharedMxfp4Experts(tensors: Directory['tensors'], layers: number): boolean {
  let shared = 0;
  for (const { name, type, dimensions } of tensors) {
    if (/\.ffn_(gate|up|down)_shexp\.weight$/.test(name)) {
      if (type !== 39) return false;
      shared++;
    } else if (
      dimensions.length === 1 ||
      name.endsWith('.ffn_gate_inp.weight') ||
      name.endsWith('.ssm_conv1d.weight')
    ) {
      if (type !== 0) return false;
    } else if (type < 11 || type > 14) return false;
  }
  return shared === 3 * layers;
}

/** A complete directory across all shards is required to detect a tied head. */
export function modelFromGguf(
  repoId: string,
  revision: string,
  file: { filename: string; fileSize: number; header: Directory },
): CustomModelSpec & { gguf: GgufInventory } {
  const { filename, fileSize, header } = file;
  const { metadata, arrayLengths, tensors, dataStart, payloadBytes } = header;
  const { arch, integer, validateBlock, shape, numExperts, expertsPerTok, draftLayers } =
    ggufLayout(header);
  const { layers, hiddenDim, numHeads, numKvHeads, headDim, intermediateSize } = shape;
  const shardCount = metadata.get('split.count');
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
  const trunk = draftLayers
    ? tensors.filter((t) => !t.name.startsWith('blk.' + layers + '.'))
    : tensors;
  const recipe = metadata.get('general.file_type');
  const format = typeof recipe === 'number' ? recipes.get(recipe) : undefined;
  const remaining = new Map(tensors.map((t) => [t.name, t]));
  check(remaining.size === tensors.length, 'The model directory contains duplicate tensors.');
  const routedMx =
    arch === 'qwen35moe' &&
    !draftLayers &&
    (recipe === 15 || recipe === 38) &&
    hasRoutedMxfp4Experts(remaining, layers);
  const sharedMx =
    arch === 'qwen3next' && recipe === 12 && hasSharedMxfp4Experts(trunk, layers);
  check(
    format &&
      (routedMx ||
        trunk.some(
          (t) => t.type === format[1] && (t.dimensions.length === 2 || t.dimensions.length === 3),
        )),
    'Missing, unsupported or inconsistent weight format. Choose a supported quantization.',
  );
  // A mixed recipe can advertise Q8_0 for the attention projections while
  // storing all routed weights as MXFP4. Keep the FP4 capability checks active.
  const mx = trunk.some((t) => t.type === 39);
  const nv = trunk.some((t) => t.type === 40);
  check(!(mx && nv), 'Mixed MXFP4 and NVFP4 tensors require separate runtime support.');
  check(!mx || arch !== 'qwen3next' || sharedMx, 'Unverified Qwen3-Next MXFP4 expert layout.');
  const quantId = mx && !sharedMx ? 'mxfp4' : nv ? 'nvfp4' : format[0];
  const recipeLabel = format[2] ?? format[0].toUpperCase();
  const recipeType = format[1];
  // Dense prompt scratch and dispatch observations only apply to these layouts.
  const prompt =
    arch === 'llama' || arch === 'qwen2' || arch === 'qwen3'
      ? ggufPrompt(remaining, arch, layers, intermediateSize)
      : undefined;
  const cpuMatrices = prompt ? ggufMatrixTypes(remaining, layers) : undefined;
  let parameters = 0;
  let recipeParameters = 0;
  let routedExpertBytes = 0;
  const routedExpertOffsets = [0];
  let gateExpertBytes = 0;
  let gatePadding = 0;
  let routedPadding = 0;
  const gateExpertOffsets = [0];
  const gateExpertPaddingOffsets = [0];
  const routedExpertPaddingOffsets = [0];
  let routedExpertParameters = 0;
  let padding = 0;
  function take(
    name: string,
    dimensions: number[],
    optional = false,
    role: 'weight' | 'scale' | 'draft' = 'weight',
  ) {
    const t = remaining.get(name);
    if (!t && optional) return 0;
    check(
      t &&
        t.dimensions.length === dimensions.length &&
        dimensions.every((n, i) => n === t.dimensions[i]),
      'Missing or inconsistent tensor ' + name + '.',
    );
    remaining.delete(name);
    if (role === 'draft') return t.bytes;
    const tensorPadding = tensorPaddingBytes(t.bytes, t.dimensions[0], ggmlQuantBytesPerElement(t.type));
    padding += tensorPadding;
    // Quantization scales contribute to storage and device padding only.
    if (role === 'scale') return t.bytes;
    const elements = dimensions.reduce((a, b) => a * b, 1);
    parameters += elements;
    if (t.type === recipeType) recipeParameters += elements;
    // Router and always-on shared experts stay in the backbone.
    if (name.includes('_exps.')) {
      routedExpertBytes += t.bytes;
      routedPadding += tensorPadding;
      if (name.includes('.ffn_gate_exps.')) {
        gateExpertBytes += t.bytes;
        gatePadding += tensorPadding;
      }
      routedExpertParameters += elements;
    }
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
    arch === 'gemma4'
      ? take('rope_freqs.weight', [shape.globalHeadDim! / 2])
      : arch === 'llama'
        ? take(
            'rope_freqs.weight',
            [integer('rope.dimension_count', 1, headDim, headDim) / 2],
            true,
          )
        : 0;
  const sharedPadding = padding;
  padding = 0;
  const paddingOffsets = [0];
  const nonBlockParameters = parameters;
  const blockOffsets = [0];
  for (let i = 0; i < layers; i++) {
    let bytes = 0;
    const block = (name: string, dims: number[], optional = false) => {
      const key = 'blk.' + i + '.' + name;
      const isNvProjection =
        arch === 'qwen35' &&
        dims.length === 2 &&
        name.endsWith('.weight') &&
        name !== 'ssm_conv1d.weight' &&
        remaining.get(key)?.type === 40;
      bytes += take(key, dims, optional);
      // llama_model::create_tensor loads optional FP32 scaling factors
      // beside NVFP4 matrices. They occupy space on the projection's device.
      if (isNvProjection) {
        for (const suffix of ['scale', 'input_scale']) {
          const scale = key.slice(0, -'weight'.length) + suffix;
          if (!remaining.has(scale)) continue;
          check(remaining.get(scale)?.type === 0, 'NVFP4 scaling factors must use F32 storage.');
          bytes += take(scale, [1], false, 'scale');
        }
      }
    };
    validateBlock(i, block, remaining.has('blk.' + i + '.attn_qkv.weight'));
    blockOffsets.push(blockOffsets[i] + bytes);
    paddingOffsets.push(padding);
    routedExpertOffsets.push(routedExpertBytes);
    gateExpertOffsets.push(gateExpertBytes);
    gateExpertPaddingOffsets.push(gatePadding);
    routedExpertPaddingOffsets.push(routedPadding);
  }
  // Verify the complete draft layout too. It cannot be mistaken for a
  // resident layer, an opaque trailing tensor or a supported speculative run.
  let skippedDraftBytes = 0;
  if (draftLayers) {
    const draft = (name: string, dims: number[], optional = false) => {
      skippedDraftBytes += take('blk.' + layers + '.' + name, dims, optional, 'draft');
    };
    validateBlock(layers, draft, false);
    draft('nextn.eh_proj.weight', [2 * hiddenDim, hiddenDim]);
    draft('nextn.enorm.weight', [hiddenDim]);
    draft('nextn.hnorm.weight', [hiddenDim]);
    draft('nextn.shared_head_norm.weight', [hiddenDim], true);
    draft('nextn.embed_tokens.weight', [hiddenDim, vocabSize], true);
    draft('nextn.shared_head_head.weight', [hiddenDim, vocabSize], true);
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
  // Some dynamic MoE files tag the backbone as Q8_0 even though the
  // majority of their parameters are lower-bit expert projections.
  let quantLabel = recipeLabel;
  if (routedMx || (quantId === 'q8_0' && recipeParameters < parameters / 2)) {
    const bpw = (8 * (payloadBytes - skippedDraftBytes)) / parameters;
    quantLabel = (routedMx ? 'Mixed MXFP4' : 'Mixed') + ' · ' + bpw.toFixed(2) + ' bpw';
  } else if (sharedMx || quantId !== format[0]) {
    quantLabel += ' + ' + (sharedMx ? 'MXFP4' : quantId.toUpperCase());
  }
  const gguf: GgufInventory = {
    filename,
    revision,
    fileSize,
    dataStart,
    tensorCount: tensors.length,
    payloadBytes,
    quantId,
    quantLabel,
    architecture: arch,
    ...(routedMx && { mixedMxfp4Experts: 'routed' }),
    ...(sharedMx && { mixedMxfp4Experts: 'shared' }),
    ...(skippedDraftBytes && { skippedDraftBytes }),
    ...(typeof shardCount === 'number' && shardCount > 1 && { shardCount }),
    ...(numExperts && {
      routedExpertBytes, routedExpertParameters, routedExpertOffsets, gateExpertBytes, gateExpertOffsets,
      ...(gatePadding && { gateExpertPaddingOffsets }),
      ...(routedPadding && { routedExpertPaddingOffsets }),
    }),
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
  const activeFraction = numExperts ? expertsPerTok / numExperts : 0;
  // Untied input embeddings only require a row lookup at decode. The output
  // head is still read in full, including when its matrix is tied to the input.
  const separateInput = numExperts && !tieWordEmbeddings;
  const activeParameters =
    parameters -
    routedExpertParameters * (1 - activeFraction) -
    (separateInput ? hiddenDim * vocabSize : 0);
  const activeBytes =
    payloadBytes -
    skippedDraftBytes -
    routedExpertBytes * (1 - activeFraction) -
    (separateInput ? inputBytes : 0);
  return {
    name: repoId.split('/')[1],
    hfRepoId: repoId,
    gguf,
    totalParamsB,
    activeParamsB: activeParameters / 1e9,
    isMoE: numExperts > 0,
    ...shape,
    ...(numExperts && {
      numExperts,
      expertsPerTok,
      transformerLayersParamsB: gguf.blockParameters / 1e9,
      transformerLayersNativeGB: blockOffsets[layers] / 2 ** 30,
      nonLayerParamsB: nonBlockParameters / 1e9,
      routedExpertsParamsB: routedExpertParameters / 1e9,
      routedExpertsNativeGB: routedExpertBytes / 2 ** 30,
      activeRoutedParamsB: (routedExpertParameters * activeFraction) / 1e9,
      nativeActiveBpw: (8 * activeBytes) / activeParameters,
    }),
    vocabSize,
    tieWordEmbeddings,
    attentionType: numHeads === numKvHeads ? 'mha' : numKvHeads === 1 ? 'mqa' : 'gqa',
    nativeQuantId: quantId,
    nativeQuantLabel: 'GGUF ' + quantLabel,
    nativeWeightsBpw: (8 * (payloadBytes - skippedDraftBytes)) / parameters,
  };
}
