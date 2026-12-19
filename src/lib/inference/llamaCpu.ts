// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DenseArchitecture, KvPrecisionId } from './cache';
import { supportsLlamaPrompt } from './llamaGraph';
import type { WeightBuckets } from './weights';

// ggml-org/llama.cpp 7b923e60. These are GGML tensor types in projection
// order, distinct from the GGUF file recipe. Keep no tensor names or data.
export interface CpuMatrices {
  readonly blocks: readonly (readonly number[])[];
  readonly output: number;
}

export function cpuMatrixTypes(
  tensors: ReadonlyMap<string, { readonly type: number }>,
  layers: number,
): CpuMatrices {
  const names = ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'];
  return {
    blocks: Array.from({ length: layers }, (_, i) =>
      names.map((name) => tensors.get('blk.' + i + '.' + name + '.weight')?.type ?? -1),
    ),
    output: (tensors.get('output.weight') ?? tensors.get('token_embd.weight'))?.type ?? -1,
  };
}

interface Matrix {
  type: number;
  input: number;
  output: number;
  gathered: boolean;
}

export interface CpuDispatch {
  readonly batchThreads: number;
  readonly decodeThreads: number;
  /** AVX2 includes tiled fallback. NEON assumes dot product or i8mm. */
  readonly kernel: 'plain' | 'avx-tiled' | 'avx2-repack' | 'neon-repack';
  readonly blas: boolean;
}

// ggml-cpu.c type_traits_cpu. A dequantizing matmul converts its F32
// input to the dot-product companion format. F16 uses F32 directly.
const kTypes = new Set([10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29]);
function activationBytes(type: number, width: number) {
  if (kTypes.has(type)) return width % 256 === 0 ? (width * 292) / 256 : null;
  if (type === 0 || type === 1) return 0;
  if (type === 30) return width * 2;
  if (type === 3 || type === 7) return (width * 36) / 32;
  if ([2, 6, 8, 20].includes(type)) return (width * 34) / 32;
  return null;
}

// llama-quant.cpp:460–510,820–821. A 256-element recipe cannot be used
// on every projection. Qwen2.5 72B has a 29,568-element FFN input.
function nominalProjection(type: number, width: number) {
  if (!kTypes.has(type) || width % 256 === 0) return type;
  switch (type) {
    case 10:
    case 11:
      return 2; // Q4_0
    case 12:
      return 6; // Q5_0
    case 13:
      return 7; // Q5_1
    case 14:
      return 8; // Q8_0
    default:
      return 20; // IQ4_NL
  }
}

// repack.cpp:4929–5164. GET_ROWS uses the ordinary input table. A tied
// MUL_MAT head in a different buffer context requires its own copy.
function repacks(type: number, output: number, kernel: CpuDispatch['kernel']) {
  if (kernel === 'avx2-repack') return [2, 12, 20].includes(type) && output % 8 === 0;
  if (kernel !== 'neon-repack') return false;
  if ([2, 8, 20].includes(type)) return output % 4 === 0;
  return [12, 13, 14].includes(type) && output % 8 === 0;
}

/** Build once per placement. A single CPU workspace is reused across
 * layers and splits, so repeated matrices with the same shape and type
 * only need one entry. The last FFN runs after the one-row gather. */
export function cpuExecutionProfile(
  model: DenseArchitecture,
  weights: WeightBuckets,
  precision: KvPrecisionId,
  hostLayers: number,
) {
  if (
    !Number.isInteger(hostLayers) ||
    hostLayers < 1 ||
    hostLayers > model.layers ||
    !supportsLlamaPrompt(model, weights, precision)
  )
    return null;
  const { hiddenDim: h, intermediateSize: f, headDim: d, numHeads } = model;
  const k = model.numKvHeads * d;
  const only = hostLayers === model.layers;
  const observed = weights.gguf?.cpuMatrices;
  const nominal = weights.nominalCpuType;
  const matrices = new Map<string, Matrix>();
  const add = (type: number, input: number, output: number, gathered: boolean) => {
    matrices.set([type, input, output, Number(gathered)].join('/'), {
      type,
      input,
      output,
      gathered,
    });
  };
  if (observed) {
    if (observed.blocks.length !== model.layers) return null;
    const widths = [h, k, k, h, f, f, h];
    for (let i = 0; i < hostLayers; i++) {
      const types = observed.blocks[i];
      if (types.length !== 7) return null;
      types.forEach((type, j) =>
        add(type, j === 6 ? f : h, widths[j], i === model.layers - 1 && j >= 4),
      );
    }
    if (only) add(observed.output, h, model.vocabSize, true);
  } else if (nominal !== undefined) {
    // Nominal K recipes model K-block projections. Mixed files can use
    // other types. Explicit repacking requires the real matrix directory.
    const hidden = nominalProjection(nominal, h);
    // llama-quant.cpp:523–524,687–710. In the ordered mixed recipes
    // use the largest conversion in the CPU prefix *after* promotion and
    // shape fallback. The first Q3_K_M down matrix starts at Q5_K, while
    // Q5_K_M starts with a run of Q6_K before the first Q5_K.
    // Lab IQ estimates assume no importance matrix. IQ4_XS then starts
    // at Q5_K, IQ3_XXS at Q4_K. A file's actual types always take priority.
    let downType = nominal;
    if (nominal === 11 && model.layers >= 16) downType = 13;
    if (nominal === 13 && hostLayers <= Math.floor(model.layers / 8)) downType = 14;
    if (nominal === 23 && model.layers >= 8) downType = 13;
    if (nominal === 18 && model.layers >= 8) downType = 12;
    const down = nominalProjection(downType, f);
    add(hidden, h, h, false);
    add(hidden, h, f, false);
    add(down, f, h, false);
    if (only) {
      add(hidden, h, f, true);
      add(down, f, h, true);
      add(hidden, h, model.vocabSize, true);
    }
  }
  return {
    source: observed ? 'directory' : matrices.size ? 'nominal' : 'attention-only',
    matrices: [...matrices.values()],
    attentionPerThread: 4 * Math.max(257 * d + 8192, numHeads * (d + 2) + 3 * d),
    tiedOutput: only && model.tieWordEmbeddings && observed ? observed.output : null,
    tiedBytes: weights.gguf?.inputBytes ?? 0,
    vocab: model.vocabSize,
  } as const;
}
export type CpuExecutionProfile = ReturnType<typeof cpuExecutionProfile>;

/** ggml-cpu.c:3008–3255, ggml-cpu.cpp:166–184. At capacity, consider all
 * prompt widths up to the microbatch limit and one-token generation.
 * The CPU and BLAS backends each retain their largest work buffer.
 * Unknown dispatch gives a conditional minimum for these paths, using
 * one worker and the unrounded activation payload. No AMX or KleidiAI. */
export function cpuExecution(
  profile: NonNullable<CpuExecutionProfile>,
  rows: number,
  dispatch?: CpuDispatch,
) {
  if (!Number.isInteger(rows) || rows < 1 || rows > 512) return null;
  if (
    dispatch &&
    (typeof dispatch.blas !== 'boolean' ||
      !['plain', 'avx-tiled', 'avx2-repack', 'neon-repack'].includes(dispatch.kernel) ||
      ![dispatch.batchThreads, dispatch.decodeThreads].every(
        (t) => Number.isInteger(t) && t > 0 && t <= 512,
      ) ||
      profile.source === 'attention-only' ||
      (profile.source === 'nominal' &&
        (dispatch.kernel === 'avx2-repack' || dispatch.kernel === 'neon-repack')))
  )
    return null;
  const base = executionAt(profile, rows, dispatch);
  if (!base) return null;
  let best = base;
  // A narrow K/V projection can have a smaller F32 BLAS weight copy
  // than a full prompt conversion. If it sets the maximum, compare
  // whole backend combinations, including retained CPU prompt tails.
  if (!dispatch && base.checkBlas && profile.source === 'directory') {
    for (const kernel of ['plain', 'avx2-repack', 'neon-repack'] as const) {
      const cost = executionAt(profile, rows, {
        batchThreads: 1,
        decodeThreads: 1,
        kernel,
        blas: true,
      });
      if (cost && cost.executionBytes < best.executionBytes) best = cost;
    }
  }
  const tied = profile.tiedOutput;
  const extraWeightBytes =
    dispatch && tied !== null && repacks(tied, profile.vocab, dispatch.kernel)
      ? profile.tiedBytes
      : 0;
  return {
    kind: dispatch ? 'configured' : 'minimum',
    source: profile.source,
    workerBytes: best.workerBytes,
    attentionBytes: best.attentionBytes,
    matrixBytes: best.matrixBytes,
    blasBytes: best.blasBytes,
    extraWeightBytes,
    executionBytes: best.executionBytes,
  } as const;
}

function executionAt(
  profile: NonNullable<CpuExecutionProfile>,
  rows: number,
  dispatch?: CpuDispatch,
) {
  const kernel = dispatch?.kernel ?? 'plain';
  let checkBlas = false;
  const batch = rows > 1 ? (dispatch?.batchThreads ?? 1) : (dispatch?.decodeThreads ?? 1);
  const decode = dispatch?.decodeThreads ?? 1;
  const attentionBytes = profile.attentionPerThread * Math.max(batch, decode);
  let workerBytes = attentionBytes + 64 * Math.max(batch, decode),
    matrixBytes = 0,
    blasBytes = 0;
  for (const m of profile.matrices) {
    const bytes = activationBytes(m.type, m.input);
    if (bytes === null) return null;
    const packed = repacks(m.type, m.output, kernel);
    // tiled.cpp:597–663. Reserve a slot even for a one-row operation.
    const tiled =
      !packed && kTypes.has(m.type) && (kernel === 'avx-tiled' || kernel === 'avx2-repack');
    const price = (n: number, t: number) => {
      // ggml-blas.cpp:50–65,413–441. Packed weights are not host buffers.
      if (dispatch?.blas && !packed && Math.min(n, m.input, m.output) >= 32) {
        if (m.type !== 0) blasBytes = Math.max(blasBytes, 4 * m.input * m.output);
        return;
      }
      const raw = n * bytes;
      const conversion = packed || !dispatch ? raw : 64 * Math.ceil(raw / 64);
      const op = conversion + (tiled ? 64 + 524288 * t : 0);
      matrixBytes = Math.max(matrixBytes, op);
      if (op > 0 && op + 64 * t > workerBytes) {
        workerBytes = op + 64 * t;
        checkBlas = !dispatch && n >= 32 && raw > 4 * m.input * m.output;
      }
    };
    price(m.gathered ? 1 : rows, batch);
    // Below the BLAS threshold a prompt tail can run on CPU with more
    // threads than generation. Both backends retain their work buffers.
    if (dispatch?.blas && !packed && rows >= 32 && !m.gathered) price(31, batch);
    price(1, decode);
  }
  return {
    workerBytes,
    attentionBytes,
    matrixBytes,
    blasBytes,
    executionBytes: workerBytes + blasBytes,
    checkBlas,
  };
}
