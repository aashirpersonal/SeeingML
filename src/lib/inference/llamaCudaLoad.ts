// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { modelFromGguf } from './ggufModel';
import { ggmlQuantBytesPerElement, readGgufHeader } from './ggufReader';
import { tensorPaddingBytes } from './llamaAllocation';
import { llamaMappedFile, planCudaUpload, type CudaUploadPolicy } from './llamaCudaUpload';
import type { SingleLlamaPlan } from './llamaLayers';
import { llamaTextOutput } from './llamaWorkspace';

interface LoadFile {
  readonly repoId: string;
  readonly revision: string;
  readonly filename: string;
  readonly fileSize: number;
  /** Same-revision GGUF directory prefix. No weight data needed. */
  readonly headerBytes: Uint8Array;
}

interface Weight {
  readonly name: string;
  readonly fileOffset: number;
  readonly payloadBytes: number;
  readonly storageBytes: number;
  /** Offset in allocated destination storage. Mapped views use fileOffset. */
  readonly bufferOffset: number | null;
}

// llama-model-loader.cpp:125,465–500 uses typed reads even for numerically
// equal scalars. Only the ordinary uniform Llama or Qwen2 layout is covered here.
const unsignedFields = [
  'block_count',
  'embedding_length',
  'embedding_length_out',
  'expert_count',
  'expert_used_count',
  'expert_group_count',
  'expert_group_used_count',
  'nextn_predict_layers',
  'rope.scaling.original_context_length',
  'feed_forward_length',
  'context_length',
  'attention.head_count',
  'attention.head_count_kv',
  'attention.key_length',
  'attention.value_length',
  'vocab_size',
  'vocab_size_out',
  'rope.dimension_count',
];

// llama.cpp 7b923e60, src/models/{llama.cpp:37–72,qwen2.cpp:22–45}. Context creation order
// determines destination offsets even when transfer order differs.
function blockWeights(layer: number, includeRope: boolean, qwen: boolean) {
  const prefix = 'blk.' + layer + '.';
  return [
    ...['attn_norm', 'attn_q', 'attn_k', 'attn_v'].map((key) => prefix + key),
    ...(qwen ? ['attn_q', 'attn_k', 'attn_v'].map((key) => prefix + key + '.bias') : []),
    prefix + 'attn_output',
    prefix + 'ffn_norm',
    ...(includeRope ? ['rope_freqs'] : []),
    ...['ffn_gate', 'ffn_down', 'ffn_up'].map((key) => prefix + key),
  ];
}

/** Fixed single-file dense Llama or Qwen2. One discrete NVIDIA device running at
 * least one block and the output. Ordinary supported CUDA ops, standard
 * CPU and CUDA_Host preference, no accelerators, overrides, repacking,
 * mlock, lazy weights or direct I/O. POSIX mmap assumes successful trims.
 * Assumes a loadable tokenizer and valid remaining runtime metadata.
 * Run while the actual directory is available, outside context search. */
export function planLlamaCudaLoad(file: LoadFile, hostLayers: number, policy: CudaUploadPolicy) {
  const { repoId, revision, filename, fileSize, headerBytes } = file;
  const header = readGgufHeader(headerBytes, fileSize);
  const model = modelFromGguf(repoId, revision, { filename, fileSize, header });
  const { layers, gguf, vocabSize } = model;
  const { dataStart, tensors, metadata, metadataTypes } = header;
  const prompt = gguf.prompt;
  if (!prompt) throw new RangeError('Unsupported dense Llama load layout');
  const arch = prompt.architecture;
  const prefix = arch + '.';
  const fields = ['general.file_type', ...unsignedFields.map((name) => prefix + name)];
  const floats = ['attention.layer_norm_rms_epsilon', 'rope.freq_base'];
  const scaling = metadata.get(prefix + 'rope.scaling.type') ?? 'linear';
  const maxHostBuffer = 4 * 1024 ** 3;
  if (
    (arch !== 'llama' && arch !== 'qwen2') ||
    // llama-model.cpp:2199–2502 can construct additional tensors after upload.
    Array.from(metadataTypes.keys()).some((key) => key.startsWith('prism.hadamard.')) ||
    fields.some((key) => metadataTypes.has(key) && metadataTypes.get(key) !== 4) ||
    floats.some((name) => (metadataTypes.get(prefix + name) ?? 6) !== 6) ||
    (metadata.get(prefix + 'embedding_length_out') ?? model.hiddenDim) !== model.hiddenDim ||
    (metadata.get(prefix + 'expert_group_used_count') ?? 0) !== 0 ||
    !vocabSize ||
    !model.numKvHeads ||
    !model.headDim ||
    // llama-model.cpp:1740–1743,1779–1788. LongRoPE has a different tensor set.
    header.arrayLengths.has(prefix + 'rope.scaling.type') ||
    (scaling !== 'linear' && scaling !== 'none' && scaling !== 'yarn') ||
    (metadata.get(prefix + 'rope.dimension_count') ?? model.headDim) !== model.headDim ||
    header.alignment !== 32 ||
    !Number.isInteger(hostLayers) ||
    hostLayers < 0 ||
    hostLayers >= layers ||
    tensors.some((t) => t.bytes > maxHostBuffer)
  )
    throw new RangeError('Unsupported dense Llama load layout');
  const byName = new Map(tensors.map((t) => [t.name, t]));
  const mapped = policy.mode === 'mmap';
  const cpu: Weight[] = [];
  const gpu: Weight[] = [];
  let hostPayloadBytes = 0;
  let hostAllocationBytes = 0;
  let deviceWeightBytes = 0;
  let firstByte = fileSize;
  let endByte = 0;
  function place(key: string, device: boolean) {
    const name = key.endsWith('.bias') ? key : key + '.weight';
    const t = byName.get(name);
    if (!t) throw new RangeError('Missing load tensor ' + name);
    const fileOffset = dataStart + t.offset;
    const payloadBytes = t.bytes;
    const weight = { name, fileOffset, payloadBytes };
    if (device) {
      const storageBytes =
        payloadBytes +
        tensorPaddingBytes(payloadBytes, t.dimensions[0], ggmlQuantBytesPerElement(t.type));
      gpu.push({ ...weight, storageBytes, bufferOffset: deviceWeightBytes });
      deviceWeightBytes += storageBytes;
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
  place('token_embd', false);
  place('output_norm', true);
  place(model.tieWordEmbeddings ? 'token_embd' : 'output', true);
  for (let i = 0; i < layers; i++) {
    // One shared rotary tensor per distinct block context.
    const rope = gguf.sharedBytes > 0 && (i === 0 || i === hostLayers);
    for (const key of blockWeights(i, rope, arch === 'qwen2')) place(key, i >= hostLayers);
  }
  // ggml-cuda.cu:1930–1947. Each additional host allocation needs its
  // own pinning outcome. Do not project a single result across buffers.
  if (hostAllocationBytes > maxHostBuffer) throw new RangeError('Multiple host buffers required');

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
    fp16KvBytesPerLayerToken: 4 * model.numKvHeads * model.headDim,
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
    duplicatePayloadBytes: hostPayloadBytes + upload.payloadBytes - header.payloadBytes,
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
