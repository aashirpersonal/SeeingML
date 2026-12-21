// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { LLAMA_CUDA_REVISION } from '../../inference/llamaCudaEligibility';
import type { LlamaOperationEvidence } from '../../inference/llamaOperationRuntime';

// Directory-only, four-block model. One host block has Q6_K V and
// down projections. Match the ordinary text and frequency layout.
export function file() {
  const bytes = Buffer.alloc(4096);
  let p = bytes.write('GGUF');
  const u32 = (v: number) => {
    p = bytes.writeUInt32LE(v, p);
  };
  const u64 = (v: number) => {
    p = bytes.writeBigUInt64LE(BigInt(v), p);
  };
  const str = (s: string) => {
    u64(s.length);
    p += bytes.write(s, p);
  };
  const items = [
    ['token_embd', 12, 4096, 4096],
    ['output', 14, 4096, 4096],
    ['output_norm', 0, 4096],
    ['rope_freqs', 0, 64],
  ] as [string, number, ...number[]][];
  for (const i of [0, 1, 2, 3]) {
    const b = 'blk.' + i + '.';
    items.push(
      [b + 'attn_norm', 0, 4096],
      [b + 'ffn_norm', 0, 4096],
      [b + 'attn_q', 12, 4096, 4096],
      [b + 'attn_output', 12, 4096, 4096],
      [b + 'attn_k', 12, 4096, 1024],
      [b + 'attn_v', 14, 4096, 1024],
      [b + 'ffn_gate', 12, 4096, 14336],
      [b + 'ffn_up', 12, 4096, 14336],
      [b + 'ffn_down', 14, 14336, 4096],
    );
  }
  const metadata = {
    'general.file_type': 15,
    'llama.context_length': 8192,
    'llama.block_count': 4,
    'llama.embedding_length': 4096,
    'llama.feed_forward_length': 14336,
    'llama.attention.head_count': 32,
    'llama.attention.head_count_kv': 8,
  };
  u32(3);
  u64(items.length);
  u64(Object.keys(metadata).length + 2);
  str('general.architecture');
  u32(8);
  str('llama');
  str('llama.attention.layer_norm_rms_epsilon');
  u32(6);
  p = bytes.writeFloatLE(1e-5, p);
  for (const [k, v] of Object.entries(metadata)) {
    str(k);
    u32(4);
    u32(v);
  }
  let size = 0;
  for (const [name, type, ...dims] of items) {
    str(name + '.weight');
    u32(dims.length);
    dims.forEach(u64);
    u32(type);
    u64(size);
    size +=
      dims.reduce((x, y) => x * y, 1) * (type === 0 ? 4 : type === 12 ? 144 / 256 : 210 / 256);
  }
  p = Math.ceil(p / 32) * 32;
  return {
    repoId: 'test/weights',
    filename: 'dense.gguf',
    revision: 'b'.repeat(40),
    headerBytes: bytes.subarray(0, p),
    fileSize: size + p,
  };
}

export function runtimeEvidence(gpuLayers = 4) {
  const { repoId, revision, filename, fileSize } = file();
  return {
    storage: { gpuLayers, kernel: 'plain', noHost: false, repack: false },
    context: { frontend: 'cli', fit: 'off', context: 513 },
    attention: { flash: 'auto', key: 'fp16', value: 'fp16' },
    build: {
      revision: LLAMA_CUDA_REVISION,
      targets: [89],
      nativeImage: true,
      graphs: false,
      forceCublas: false,
      noVmm: false,
      flash: true,
      vectorPairs: { fp16: true, q4: true, q8: true },
    },
    device: { vendor: 'nvidia', cc: 89, smCount: 128, sharedMemoryBytes: 101376, vmm: false },
    runtime: {
      loaded: { repoId, revision, filename, fileSize },
      standardDecoder: true,
      split: 'layer',
      physicalDevices: 1,
      cudaBackends: 1,
      streams: 1,
      hostLookup: true,
      deviceLayers: gpuLayers - 1,
      deviceHead: true,
      localKv: true,
      opOffload: true,
      rotation: true,
    },
    environment: {},
  } as const satisfies LlamaOperationEvidence;
}
