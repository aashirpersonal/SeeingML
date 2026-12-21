// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DenseArchitecture, KvPrecisionId } from './cache';
import {
  type CpuKernel,
  isCpuKernel,
  repacksCpuMatrix,
  usesCpuRepack,
  usesCpuTiles,
} from './llamaCpuKernel';
import { supportsLlamaPrompt } from './llamaGraph';
import type { WeightBuckets } from './weights';

interface Matrix {
  type: number;
  input: number;
  output: number;
  gathered: boolean;
}

export interface CpuDispatch {
  readonly batchThreads: number;
  readonly decodeThreads: number;
  readonly kernel: CpuKernel;
  /** AVX2 and AVX512 builds can independently disable GGML_CPU_TILED_MM. */
  readonly tiled?: boolean;
  readonly blas: boolean;
}

// ggml-cpu.c type_traits_cpu. A dequantizing matmul converts its F32
// input to the dot-product companion format. F16 uses F32 directly.
const kTypes = new Set([10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29]);
export function cpuActivationBytes(type: number, width: number) {
  if (kTypes.has(type)) return width % 256 === 0 ? (width * 292) / 256 : null;
  if (type === 0 || type === 1) return 0;
  if (type === 30) return width * 2;
  if (type === 3 || type === 7) return (width * 36) / 32;
  if ([2, 6, 8, 20].includes(type)) return (width * 34) / 32;
  return null;
}

export function cpuAttentionPerThread(d: number, numHeads: number) {
  return 4 * Math.max(257 * d + 8192, numHeads * (d + 2) + 3 * d);
}

/** One non-BLAS CPU matrix plan before per-thread padding. Empty
 * tiled nodes still reserve one task (ggml-cpu.c:2449–2457). */
export function cpuProjectionWorkspace(
  type: number,
  bytesPerRow: number,
  rows: number,
  threads: number,
  packed: boolean,
  tiled: boolean,
  aligned = true,
) {
  const raw = rows * bytesPerRow;
  const conversion = packed || !aligned ? raw : 64 * Math.ceil(raw / 64);
  return (
    conversion + (tiled && !packed && kTypes.has(type) ? 64 + 524288 * (rows ? threads : 1) : 0)
  );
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

/** Build once per placement. A single CPU workspace is reused across
 * layers and splits, so repeated matrices with the same shape and type
 * only need one entry. The last FFN runs after the one-row gather. */
export function cpuExecutionProfile(
  model: DenseArchitecture,
  weights: Pick<WeightBuckets, 'gguf' | 'nominalCpuType'>,
  precision: KvPrecisionId,
  hostLayers: number,
  hostHead = hostLayers === model.layers,
) {
  if (
    !Number.isInteger(hostLayers) ||
    hostLayers < 1 ||
    hostLayers > model.layers ||
    typeof hostHead !== 'boolean' ||
    (hostHead && hostLayers !== model.layers) ||
    !supportsLlamaPrompt(model, weights, precision)
  )
    return null;
  const { hiddenDim: h, intermediateSize: f, headDim: d, numHeads } = model;
  const k = model.numKvHeads * d;
  const finalBlock = hostLayers === model.layers;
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
    if (hostHead) add(observed.output, h, model.vocabSize, true);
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
    if (finalBlock) {
      add(hidden, h, f, true);
      add(down, f, h, true);
    }
    if (hostHead) add(hidden, h, model.vocabSize, true);
  }
  return {
    source: observed ? 'directory' : matrices.size ? 'nominal' : 'attention-only',
    matrices: [...matrices.values()],
    attentionPerThread: cpuAttentionPerThread(d, numHeads),
    tiedOutput: hostHead && model.tieWordEmbeddings && observed ? observed.output : null,
    tiedBytes: weights.gguf?.inputBytes ?? 0,
    vocab: model.vocabSize,
  } as const;
}
export type CpuExecutionProfile = ReturnType<typeof cpuExecutionProfile>;

function validCpuDispatch(
  profile: NonNullable<CpuExecutionProfile>,
  rows: number,
  dispatch?: CpuDispatch,
) {
  if (!Number.isInteger(rows) || rows < 1 || rows > 512) return false;
  if (
    dispatch !== undefined &&
    (!dispatch ||
      typeof dispatch.blas !== 'boolean' ||
      !isCpuKernel(dispatch.kernel) ||
      (dispatch.tiled !== undefined &&
        (typeof dispatch.tiled !== 'boolean' ||
          (dispatch.kernel !== 'avx2-repack' && dispatch.kernel !== 'avx512-repack'))) ||
      ![dispatch.batchThreads, dispatch.decodeThreads].every(
        (t) => Number.isInteger(t) && t > 0 && t <= 512,
      ) ||
      profile.source === 'attention-only' ||
      (profile.source === 'nominal' && usesCpuRepack(dispatch.kernel)))
  )
    return false;
  return true;
}

/** ggml-cpu.c:3008–3255, ggml-cpu.cpp:166–184. At capacity, consider all
 * prompt widths up to the microbatch limit and one-token generation.
 * The CPU and BLAS backends each retain their largest work buffer.
 * Unknown dispatch gives a conditional minimum for these paths, using
 * one worker and the unrounded activation payload. Its component minima
 * may come from different kernels. No AMX or KleidiAI. */
export function cpuExecution(
  profile: NonNullable<CpuExecutionProfile>,
  rows: number,
  dispatch?: CpuDispatch,
) {
  if (!validCpuDispatch(profile, rows, dispatch)) return null;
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
    dispatch && tied !== null && repacksCpuMatrix(tied, profile.vocab, dispatch.kernel)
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

/** Actual CPU split for a single nonempty text microbatch. Unlike
 * capacity planning, only this stage's thread count and gathered rows
 * contribute. Retention across stages is accounted for by the caller.
 * No BLAS, auxiliary backends or opportunistic GPU execution. */
export function llamaCpuStage(
  profile: NonNullable<CpuExecutionProfile>,
  rows: number,
  outputs: number,
  dispatch: CpuDispatch,
) {
  if (
    !Number.isInteger(outputs) ||
    outputs < 0 ||
    outputs > rows ||
    dispatch?.blas !== false ||
    profile.source !== 'directory' ||
    !validCpuDispatch(profile, rows, dispatch)
  )
    return null;
  const threads = rows > 1 ? dispatch.batchThreads : dispatch.decodeThreads;
  const cost = executionAt(profile, rows, { ...dispatch, decodeThreads: threads }, outputs);
  if (!cost) return null;
  const { workerBytes, attentionBytes, matrixBytes } = cost;
  return { threads, workerBytes, attentionBytes, matrixBytes };
}

function executionAt(
  profile: NonNullable<CpuExecutionProfile>,
  rows: number,
  dispatch?: CpuDispatch,
  stageOutputs?: number,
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
    const bytes = cpuActivationBytes(m.type, m.input);
    if (bytes === null) return null;
    const packed = repacksCpuMatrix(m.type, m.output, kernel);
    // tiled.cpp:597–663. Reserve a slot even for a one-row operation.
    const tiled = usesCpuTiles(kernel) && dispatch?.tiled !== false;
    const price = (n: number, t: number) => {
      // ggml-blas.cpp:50–65,413–441. Packed weights are not host buffers.
      if (dispatch?.blas && !packed && Math.min(n, m.input, m.output) >= 32) {
        if (m.type !== 0) blasBytes = Math.max(blasBytes, 4 * m.input * m.output);
        return;
      }
      const op = cpuProjectionWorkspace(m.type, bytes, n, t, packed, tiled, !!dispatch);
      matrixBytes = Math.max(matrixBytes, op);
      if (op > 0 && op + 64 * t > workerBytes) {
        workerBytes = op + 64 * t;
        checkBlas = !dispatch && n >= 32 && n * bytes > 4 * m.input * m.output;
      }
    };
    if (stageOutputs !== undefined) {
      const count = m.gathered ? stageOutputs : rows;
      price(count, batch);
      continue;
    }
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
