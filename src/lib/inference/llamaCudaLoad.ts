// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { llamaWeightUses, readLlamaDirectory, type LlamaLoadFile } from './llamaDirectory';
import { llamaMappedFile, planCudaUpload, type CudaUploadPolicy } from './llamaCudaUpload';
import type { SingleLlamaPlan } from './llamaLayers';
import { llamaTextOutput } from './llamaWorkspace';

interface Weight {
  readonly name: string;
  readonly fileOffset: number;
  readonly payloadBytes: number;
  readonly storageBytes: number;
  /** Offset in allocated destination storage. Mapped views use fileOffset. */
  readonly bufferOffset: number | null;
}

/** Fixed single-file dense Llama or Qwen2. One discrete NVIDIA device running at
 * least one block and the output. Ordinary supported CUDA ops, standard
 * CPU and CUDA_Host preference, no accelerators, overrides, repacking,
 * mlock, lazy weights or direct I/O. POSIX mmap assumes successful trims.
 * Assumes a loadable tokenizer and valid remaining runtime metadata.
 * Run while the actual directory is available, outside context search. */
export function planLlamaCudaLoad(
  file: LlamaLoadFile,
  hostLayers: number,
  policy: CudaUploadPolicy,
) {
  const dir = readLlamaDirectory(file);
  const { repoId, revision, filename, fileSize, layers, vocabSize, prompt } = dir;
  const maxHostBuffer = 4 * 1024 ** 3;
  if (hostLayers >= layers) throw new RangeError('Unsupported dense Llama load layout');
  const mapped = policy.mode === 'mmap';
  // A failed CUDA GET_ROWS probe can put the input in its own
  // ordinary CPU context. This upload trace assumes CUDA_Host for all.
  if (!mapped && !dir.cudaLookup) throw new RangeError('Unsupported CPU lookup buffer');
  const cpu: Weight[] = [];
  const gpu: Weight[] = [];
  let hostPayloadBytes = 0;
  let hostAllocationBytes = 0;
  let deviceWeightBytes = 0;
  let firstByte = fileSize;
  let endByte = 0;
  for (const { name, fileOffset, payloadBytes, device, deviceBytes } of llamaWeightUses(
    dir,
    hostLayers,
    true,
  )) {
    const weight = { name, fileOffset, payloadBytes };
    if (device) {
      gpu.push({ ...weight, storageBytes: deviceBytes, bufferOffset: deviceWeightBytes });
      deviceWeightBytes += deviceBytes;
    } else {
      // ggml-impl.h:44. Mapped tensors alias their file data directly.
      const storageBytes = mapped ? payloadBytes : Math.ceil(payloadBytes / 32) * 32;
      cpu.push({ ...weight, storageBytes, bufferOffset: mapped ? null : hostAllocationBytes });
      if (!mapped) hostAllocationBytes += storageBytes;
      hostPayloadBytes += payloadBytes;
      firstByte = Math.min(firstByte, fileOffset);
      endByte = Math.max(endByte, fileOffset + payloadBytes);
    }
  }
  // ggml-cuda.cu:1930–1947. Each additional host allocation needs its
  // own pinning outcome. Do not project a single result across buffers.
  // ggml-backend.cpp:75–83 flushes only a nonempty chunk. A single
  // allocation can exceed the threshold if its allocator succeeds.
  if (cpu.length > 1 && hostAllocationBytes > maxHostBuffer)
    throw new RangeError('Multiple host buffers required');

  // llama-model.cpp:2035–2186, llama-model-loader.cpp:1853–1864.
  // Both destinations exist before loading. Without mmap, non-host
  // contexts go first, stable-sorted by payload, excluding CUDA padding.
  if (!mapped) gpu.sort((a, b) => b.payloadBytes - a.payloadBytes);
  const mapping = mapped ? llamaMappedFile(fileSize, firstByte, endByte, policy.pageBytes) : null;
  const upload = planCudaUpload(
    gpu.map((t) => t.payloadBytes),
    policy,
  );
  const pinnedWeightBytes = !mapped && policy.host === 'pinned' ? hostAllocationBytes : 0;
  return {
    evidence: 'conditional',
    repoId,
    revision,
    filename,
    vocabSize,
    normScratch: prompt.normScratch,
    fp16KvBytesPerLayerToken: dir.fp16KvBytesPerLayerToken,
    hostLayers,
    gpuLayers: layers - hostLayers,
    firstContext: mapped ? 'cpu' : 'gpu',
    cpu,
    gpu,
    mapping,
    upload,
    hostPayloadBytes,
    hostAllocationBytes,
    deviceWeightBytes,
    duplicatePayloadBytes: hostPayloadBytes + upload.payloadBytes - dir.payloadBytes,
    pinnedWeightBytes,
    peakPinnedBytes: pinnedWeightBytes + upload.pinnedRingBytes,
    // Explicit destination and staging buffers only. Mapped pages, OS
    // cache, driver, metadata and physical process peaks are separate.
    peakHostBufferBytes: hostAllocationBytes + upload.peakStagingBytes,
  } as const;
}

export function assertLlamaCudaPlacement(
  plan: SingleLlamaPlan,
  load: ReturnType<typeof planLlamaCudaLoad>,
) {
  const { host, memory, workspace } = plan;
  const output = llamaTextOutput(load.vocabSize, workspace.batchTokens);
  if (
    !workspace.devices[0]?.cuda ||
    workspace.devices.length !== 1 ||
    workspace.devices[0].cuda.normScratch !== load.normScratch ||
    workspace.batchTokens !== output.batchTokens ||
    workspace.hostOutputBytes !== output.hostOutputBytes ||
    workspace.hostIdBytes !== output.hostIdBytes ||
    plan.hostLayers !== load.hostLayers ||
    plan.gpuLayers !== load.gpuLayers ||
    plan.inputBytes !== load.cpu[0]?.payloadBytes ||
    host.weightsBytes !== load.hostPayloadBytes ||
    memory.allocations.weightsBytes !== load.deviceWeightBytes
  )
    throw new RangeError('Mismatched CUDA load and placement');
}

/** Compare explicit loader allocations with the existing steady estimate
 * from either tool for the same fixed placement. The loader releases all
 * staging before context construction. Never charge it to the graph or KV.
 * A negative margin flags buffer demand above budget. A nonnegative one
 * cannot prove a fit. No mapped RSS estimate, even with full prefetch. */
export function compareLlamaCudaLoad(
  plan: SingleLlamaPlan,
  load: ReturnType<typeof planLlamaCudaLoad>,
) {
  assertLlamaCudaPlacement(plan, load);
  const { host, memory, workspace } = plan;
  const loader = load.mapping ? null : load.peakHostBufferBytes;
  const steady = host.requiredBytes;
  // The common estimate uses GGUF payload. Ordinary host destinations
  // keep their individual 32-byte alignment after upload scratch is gone.
  const padding = load.mapping ? 0 : load.hostAllocationBytes - load.hostPayloadBytes;
  // Separate construction subtotals for the single-output text profile.
  // llama-context.cpp:657–665,2918–2921 creates int32 IDs in addition to
  // the logit row. Count logical payload only. No CPU worker scratch,
  // later CUDA pool, generic runtime allowance or vector spare capacity.
  // The steady plan already includes these vectors once.
  const idPayloadBytes = workspace.hostIdBytes;
  const adjustedSteadyHostBytes = steady + padding;
  const hostPeak = loader === null ? null : Math.max(loader, adjustedSteadyHostBytes);
  const hostGraph = workspace.host.graphReservationBytes;
  const deviceGraph = workspace.devices[0].graphReservationBytes;
  return {
    loaderHostBufferBytes: loader,
    steadyHostEstimateBytes: steady,
    adjustedSteadyHostBytes,
    adjustedSteadyHostMarginBytes:
      host.usableBytes === null ? null : host.usableBytes - adjustedSteadyHostBytes,
    loaderHostMarginBytes:
      loader === null || host.usableBytes === null ? null : host.usableBytes - loader,
    additionalHostBytes: hostPeak === null ? null : hostPeak - steady,
    loaderDeviceWeightBytes: load.deviceWeightBytes,
    retainedStagingBytes: load.upload.retainedStagingBytes,
    idPayloadBytes,
    // For mmap this includes the logical payload of the CPU aliases.
    contextHostSubtotalBytes:
      hostGraph === null
        ? null
        : host.weightsBytes +
          padding +
          host.cacheBytes +
          hostGraph +
          workspace.hostOutputBytes +
          idPayloadBytes,
    contextDeviceSubtotalBytes:
      deviceGraph === null
        ? null
        : load.deviceWeightBytes + memory.allocations.cacheBytes + deviceGraph,
  };
}
