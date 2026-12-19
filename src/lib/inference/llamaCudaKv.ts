// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DenseArchitecture } from './cache';
import type { LlamaKvInputs } from './llamaKvRows';

export interface CudaKvBuild {
  /** NVIDIA device and highest usable compiled architecture, in SM notation. */
  readonly cc: number;
  readonly compiled: number;
  readonly flash: boolean;
  /** Matching quantized K/V pair compiled for vector and tile kernels. */
  readonly quantPair: boolean;
}

type Precision = 'fp16' | 'q8' | 'q4';
type Heads = Pick<DenseArchitecture, 'headDim' | 'numHeads' | 'numKvHeads'>;
type Mask = Pick<LlamaKvInputs, 'maskType' | 'maskShape' | 'rows' | 'span' | 'tokens'>;
const targets = new Set([70, 75, 80, 86, 87, 89, 90, 100, 110, 120, 121]);

// ggml-cuda/fattn.cu:949–983. Dense GQA and aligned mask, D=64/128,
// no sparse or indexed path. Shared with the one-sequence launch planner.
export function cudaDenseUsesVector(
  cc: number,
  quantized: boolean,
  ratio: number,
  span: number,
  queries: number,
  groups: number,
) {
  if (quantized) return queries <= (cc >= 89 ? 2 : 1);
  return cc >= 89 && queries === 1 && groups === 1 && !(ratio > 4 && span >= 8192);
}

function kernelFor(
  build: CudaKvBuild,
  quantized: boolean,
  ratio: number,
  span: number,
  queries: number,
  groups: number,
  indexed: boolean,
) {
  const { cc, compiled, quantPair } = build;
  if (indexed) {
    if (compiled < 75) return null;
    return quantized && queries === 1 && quantPair ? 'vec' : 'mma';
  }
  if (compiled >= 75)
    return cudaDenseUsesVector(cc, quantized, ratio, span, queries, groups) ? 'vec' : 'mma';

  // fattn.cu:460–475,986–999. The column grouping uses the physical
  // device even when a newer GPU is using a Volta build.
  let columns = 1;
  while (columns < 8 && (cc === 70 ? ratio % (2 * columns) === 0 : columns < ratio)) columns *= 2;
  const work = queries * columns;
  return work <= 2 ? 'vec' : work <= 16 ? 'tile' : 'mma';
}

// convert.cu:294–313. An indexed callback can still choose a full Q8
// conversion when including padding row zero would launch as many blocks.
function q8Conversion(width: number, cells: number, listEntries: number) {
  const all = Math.ceil((width * cells) / 2048);
  const parts = Math.ceil(width / 2048);
  const selected = (listEntries + 1) * parts;
  if (listEntries && selected < all && parts <= 65535 && ((width / 32) * 34) % 4 === 0)
    return { launch: 'rows' as const, blocksPerTensor: selected };
  return { launch: 'full' as const, blocksPerTensor: all };
}

/** 7b923e60, fattn.cu:925–941,1051–1088 and fattn-common.cuh:84–115,
 * 821–886. Standard separate contiguous K/V bases, same precision,
 * no bias, softcap or sparse gather. A partial span across multiple
 * streams is strided. Returns the graph tensor allocation for one
 * attention node, excluding pool scratch. No CUDA execution guarantee. */
export function cudaKvAttention(
  heads: Heads,
  precision: Precision,
  build: CudaKvBuild,
  cellsPerStream: number,
  mask: Mask,
) {
  const { headDim, numHeads, numKvHeads } = heads;
  const { cc, compiled, flash, quantPair } = build;
  const {
    maskShape: [width, queries, channels, groups],
    span,
    tokens,
    rows,
  } = mask;
  const ratio = numHeads / numKvHeads;
  if (
    !targets.has(cc) ||
    !targets.has(compiled) ||
    compiled > cc ||
    flash !== true ||
    typeof quantPair !== 'boolean' ||
    !['fp16', 'q4', 'q8'].includes(precision) ||
    (headDim !== 64 && headDim !== 128) ||
    ![numHeads, numKvHeads, ratio, width, queries, groups, cellsPerStream, span].every(
      (n) => Number.isInteger(n) && n > 0 && n <= 0x7fff_ffff,
    ) ||
    numHeads > 512 ||
    ratio < 2 ||
    ratio > 16 ||
    groups > 256 ||
    tokens !== queries * groups ||
    tokens > 0x7fff_ffff ||
    width % 256 ||
    span % 256 ||
    cellsPerStream % 256 ||
    span > cellsPerStream ||
    width > span ||
    channels !== 1 ||
    mask.maskType !== 'f16' ||
    (rows === 0 ? width !== span : rows !== width)
  )
    return null;

  const indexed = rows > 0;
  const quantized = precision !== 'fp16';
  const kernel = kernelFor(build, quantized, ratio, span, queries, groups, indexed);
  if (!kernel) return null;
  const outputBytes = 4 * headDim * numHeads * tokens;
  const streams = indexed ? 1 : groups;
  if (cellsPerStream * streams > 0x7fff_ffff) return null;
  const cells = span * streams;
  const kvWidth = headDim * numKvHeads;
  const convert = quantized && (kernel === 'mma' || !quantPair);
  const conversionBytes = convert ? 4 * kvWidth * cells : 0;
  const allocationBytes = outputBytes + conversionBytes;
  if (!Number.isSafeInteger(allocationBytes)) return null;
  const shape = { kernel, outputBytes, conversionBytes, allocationBytes };
  if (!convert) return { ...shape, launch: 'none' as const, blocksPerTensor: 0 };
  if (streams > 1 && span < cellsPerStream)
    return { ...shape, launch: 'strided' as const, blocksPerTensor: null };
  if (precision === 'q4') {
    // convert.cu:328–331 stores the number of 32-value blocks in an int.
    if ((kvWidth * cells) / 32 > 0x7fff_ffff) return null;
    return { ...shape, launch: 'full' as const, blocksPerTensor: null };
  }
  const conversion = q8Conversion(kvWidth, cells, rows * groups);
  // convert.cu:283–306. Respect signed block count and grid.x bounds.
  const gridX = conversion.launch === 'rows' ? rows * groups + 1 : conversion.blocksPerTensor;
  return gridX > 0x7fff_ffff ? null : { ...shape, ...conversion };
}
