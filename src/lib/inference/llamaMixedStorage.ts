// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { LlamaDirectory } from './llamaDirectory';
import { llamaLayerSplit } from './llamaCudaSplit';
import { llamaCacheLayout } from './llamaLayers';
import { planLlamaWeightStorage, type LlamaWeightPolicy } from './llamaWeightStorage';
import { llamaMappedFile, planCudaUpload, type CudaUploadPolicy } from './llamaCudaUpload';
import { uniformAttention, type DenseArchitecture } from './cache';
import type { LlamaCachePrecision } from './llamaFlashResolution';

export interface LlamaSplitLoader extends Pick<LlamaWeightPolicy, 'noHost' | 'kernel' | 'repack'> {
  readonly upload: CudaUploadPolicy;
}

/** One selected CUDA backend. A zero offload count leaves the backend
 * registered. CPU_REPACK and CUDA are different loader contexts. Their
 * temporary buffers are destroyed at each context boundary. */
export function planLlamaSplitLoad(
  dir: LlamaDirectory,
  gpuLayers: number,
  loader: LlamaSplitLoader,
) {
  const { noHost, kernel, repack, upload } = loader;
  const mapped = upload.mode === 'mmap';
  const weights = planLlamaWeightStorage(dir, {
    devices: 'cuda',
    gpuLayers,
    noHost,
    kernel,
    repack,
    mode: mapped ? 'mmap' : 'buffered',
    host: !mapped && !noHost ? upload.host : undefined,
  });
  const parts = weights.mappedRanges;
  const aliasesBytes = parts.reduce((total, { start, end }) => total + end - start, 0);
  const mapping = mapped
    ? llamaMappedFile(dir.fileSize, parts[0].start, parts[parts.length - 1].end, upload.pageBytes)
    : null;
  const payload = weights.tensors.filter((t) => t.buffer === 'CUDA0').map((t) => t.payloadBytes);
  // llama-model-loader.cpp:1853–1864. Buffered device payload is
  // sorted before the upload ring is visited. Exclude CUDA padding.
  if (!mapped) payload.sort((a, b) => b - a);
  const cuda = payload.length ? planCudaUpload(payload, upload) : null;
  const stagingBytes = Math.max(weights.repackReadBytes, cuda?.peakStagingBytes ?? 0);
  // Logical aliases remain distinct from allocated host storage and RSS.
  const allocatedHostBytes = weights.hostBytes - aliasesBytes;
  const peakHostBufferBytes = allocatedHostBytes + stagingBytes;
  if (!Number.isSafeInteger(peakHostBufferBytes + aliasesBytes + weights.deviceBytes))
    throw new RangeError('Inexact loader size');
  return {
    weights,
    mapping,
    aliasesBytes,
    allocatedHostBytes,
    cuda,
    stagingBytes,
    peakHostBufferBytes,
  };
}

/** One unified or single-stream dense cache, local to each block.
 * Separate K/V, default rotations and 256-cell page alignment. The
 * head has no KV allocation. Host tables are shared across layers. */
export function llamaSplitCache(
  model: DenseArchitecture,
  gpuLayers: number,
  cells: number,
  precision: LlamaCachePrecision,
) {
  if (
    !uniformAttention(model) ||
    model.attentionType !== 'gqa' ||
    model.numHeads % model.numKvHeads !== 0 ||
    ![64, 128].includes(model.headDim) ||
    !Number.isInteger(cells) ||
    cells < 256 ||
    cells % 256 ||
    cells > 0x7fffffff ||
    !['fp16', 'q4', 'q8'].includes(precision)
  )
    throw new RangeError('Invalid cache geometry');
  const { hostLayers, gpuBlocks } = llamaLayerSplit(model.layers, gpuLayers);
  const cache = llamaCacheLayout(model, precision);
  const hostRotation = hostLayers * cache.rotationPerLayer;
  const deviceRotation = gpuBlocks * cache.rotationPerLayer;
  const hostBytes = hostLayers * cache.perLayerAt(cells) + cache.hostTables;
  const deviceBytes = gpuBlocks * cache.perLayerAt(cells, true);
  if (!Number.isSafeInteger(hostBytes + deviceBytes) || hostBytes < 0 || deviceBytes < 0)
    throw new RangeError('Inexact split cache size');
  return { hostBytes, deviceBytes, hostRotation, deviceRotation, hostTables: cache.hostTables };
}
