// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { modelFromGguf } from './ggufModel';
import { ggmlQuantBytesPerElement, readGgufHeader } from './ggufReader';
import { tensorPaddingBytes } from './llamaAllocation';

export interface LlamaLoadFile {
  readonly repoId: string;
  readonly revision: string;
  readonly filename: string;
  readonly fileSize: number;
  /** Same-revision GGUF directory prefix. No weight data needed. */
  readonly headerBytes: Uint8Array;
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

/** Transient directory for load diagnostics. This validates the tensor
 * layout only. A working tokenizer and runtime metadata are prerequisites. */
export function readLlamaLayout(file: LlamaLoadFile) {
  const { repoId, revision, filename, fileSize, headerBytes } = file;
  const header = readGgufHeader(headerBytes, fileSize);
  const model = modelFromGguf(repoId, revision, { filename, fileSize, header });
  const { gguf, vocabSize } = model;
  const { metadata, metadataTypes } = header;
  const prompt = gguf.prompt;
  if (!prompt) throw new RangeError('Unsupported dense Llama load layout');
  const arch = prompt.architecture;
  const prefix = arch + '.';
  const fields = ['general.file_type', ...unsignedFields.map((name) => prefix + name)];
  const floats = ['attention.layer_norm_rms_epsilon', 'rope.freq_base'];
  const scaling = metadata.get(prefix + 'rope.scaling.type') ?? 'linear';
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
    header.alignment !== 32
  )
    throw new RangeError('Unsupported dense Llama load layout');
  return { model, header, prompt, vocabSize };
}

export function readLlamaDirectory(file: LlamaLoadFile) {
  return llamaDirectoryFromLayout(file, readLlamaLayout(file));
}

export function llamaDirectoryFromLayout(
  file: Omit<LlamaLoadFile, 'headerBytes'>,
  { model, header, prompt, vocabSize }: ReturnType<typeof readLlamaLayout>,
) {
  const { repoId, revision, filename, fileSize } = file;
  const { layers, gguf } = model;
  const { dataStart, tensors } = header;
  const byName = new Map(tensors.map((t) => [t.name, t]));
  // ggml-cuda.cu:3703–3739. IQ4_NL blocks hold 32 values but the
  // CUDA embedding lookup iterates over 256-value superblocks.
  const input = byName.get('token_embd.weight')!;
  const cudaLookup = input.type !== 20 || input.dimensions[0] % 256 === 0;
  return {
    cudaLookup,
    repoId,
    revision,
    filename,
    fileSize,
    dataStart,
    layers,
    vocabSize,
    prompt,
    gguf,
    tied: model.tieWordEmbeddings,
    fp16KvBytesPerLayerToken: 4 * model.numKvHeads * model.headDim,
    byName: byName as ReadonlyMap<string, (typeof tensors)[number]>,
    payloadBytes: header.payloadBytes,
  };
}

export type LlamaDirectory = ReturnType<typeof readLlamaDirectory>;
type Role = 'input' | 'output' | 'block' | 'shared';

/** Ordered tensor uses, before backend selection. A tied input and head
 * can become one physical tensor or two. RoPE is shared by the blocks
 * in each device context regardless of matrix repacking. */
export function llamaWeightUses(dir: LlamaDirectory, hostLayers: number, gpuOutput: boolean) {
  const { layers, byName, dataStart } = dir;
  if (
    !Number.isInteger(hostLayers) ||
    hostLayers < 0 ||
    hostLayers > layers ||
    (!gpuOutput && hostLayers !== layers)
  )
    throw new RangeError('Unsupported dense Llama load layout');

  function use(key: string, device: boolean, role: Role, uses = 1) {
    const name = key.endsWith('.bias') ? key : key + '.weight';
    const t = byName.get(name);
    if (!t) throw new RangeError('Missing load tensor ' + name);
    const payloadBytes = t.bytes;
    const deviceBytes = device
      ? payloadBytes +
        tensorPaddingBytes(payloadBytes, t.dimensions[0], ggmlQuantBytesPerElement(t.type))
      : 0;
    return {
      name,
      device,
      role,
      uses,
      payloadBytes,
      deviceBytes,
      fileOffset: dataStart + t.offset,
      type: t.type,
      rows: t.dimensions[1] ?? 1,
    };
  }
  const ordered = [
    use('token_embd', false, 'input'),
    use('output_norm', gpuOutput, 'output'),
    use(dir.tied ? 'token_embd' : 'output', gpuOutput, 'output'),
  ];
  for (let i = 0; i < layers; i++) {
    const rope = dir.gguf.sharedBytes > 0 && (i === 0 || i === hostLayers);
    const device = i >= hostLayers;
    for (const key of blockWeights(i, rope, dir.prompt.architecture === 'qwen2')) {
      ordered.push(
        key === 'rope_freqs'
          ? use(key, device, 'shared', device ? layers - hostLayers : hostLayers)
          : use(key, device, 'block'),
      );
    }
  }
  return ordered;
}
