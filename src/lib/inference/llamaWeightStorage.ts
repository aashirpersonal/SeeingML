// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { type CpuKernel, isCpuKernel, repacksCpuMatrix, usesCpuTiles } from './llamaCpuKernel';
import { type LlamaDirectory, llamaWeightUses } from './llamaDirectory';

export interface LlamaWeightPolicy {
  /** Selected model backends. A registered device can be left unselected. */
  readonly devices: 'none' | 'cuda';
  /** Resolved count including the output head. Zero does not remove CUDA. */
  readonly gpuLayers: number;
  readonly noHost: boolean;
  /** Requires both the compiled CPU_REPACK backend and enabled extra buffers. */
  readonly repack: boolean;
  readonly kernel: CpuKernel;
  /** Projection is the upstream dry pass. For CUDA_Host allocations the
   * buffered mode requires a uniform observed pinning outcome. */
  readonly mode: 'mmap' | 'buffered' | 'projection';
  readonly host?: 'pinned' | 'pageable';
}

type BufferName = 'CPU_Mapped' | 'CPU' | 'CPU_REPACK' | 'CUDA_Host' | 'CUDA0';

// llama.cpp 7b923e60, llama-model.cpp:1362–1420 and
// llama-model-loader.cpp:1165–1176,1418–1433. A chosen CUDA_Host
// buffer can fall back to CPU. Neither mmap nor failed pinning reruns
// the earlier candidate selection. This choice applies to weights only.
function cpuDestination(p: LlamaWeightPolicy) {
  const preferHost = p.devices === 'cuda' && !p.noHost;
  const bufferedHost = preferHost && p.mode === 'buffered';
  if (
    !['none', 'cuda'].includes(p.devices) ||
    !isCpuKernel(p.kernel) ||
    typeof p.repack !== 'boolean' ||
    typeof p.noHost !== 'boolean' ||
    !['mmap', 'buffered', 'projection'].includes(p.mode) ||
    (bufferedHost ? p.host !== 'pinned' && p.host !== 'pageable' : p.host !== undefined)
  )
    throw new RangeError('Unsupported CPU weight policy');
  const ordinary = p.mode === 'mmap' ? 'CPU_Mapped' : preferHost ? 'CUDA_Host' : 'CPU';
  const kernel =
    !preferHost && p.repack ? p.kernel : usesCpuTiles(p.kernel) ? 'avx-tiled' : 'plain';
  return { ordinary, kernel } as const;
}

interface StoredTensor {
  readonly name: string;
  /** Selection before allocation. A failed pin keeps the original context. */
  readonly context: BufferName;
  readonly buffer: BufferName;
  readonly payloadBytes: number;
  readonly storageBytes: number;
  readonly fileOffset: number;
  readonly uses: number;
}

// The backend wraps touching aliases together. A repacked weight
// between two aliases separates the logical buffers even when all
// three intersect the same virtual page. llama-model-loader.cpp:1632–1706.
function mappedRanges(tensors: readonly StoredTensor[]) {
  const ranges: { start: number; end: number }[] = [];
  const aliases = tensors.filter((t) => t.buffer === 'CPU_Mapped');
  for (const t of aliases.sort((a, b) => a.fileOffset - b.fileOffset)) {
    const end = t.fileOffset + t.payloadBytes;
    const last = ranges.at(-1);
    if (last && last.end === t.fileOffset) last.end = end;
    else ranges.push({ start: t.fileOffset, end });
  }
  return ranges;
}

/** Weight buffers for a fixed file and placement. Assumes supported dense
 * F32 operations, no AMX, KleidiAI, other accelerators, overrides, lazy
 * tensors, direct I/O or extra transforms. Counts CPU_REPACK as ordinary
 * host demand even though common/fit.cpp:90–110 leaves it off the Host
 * line. Mapped bytes are logical ranges, not physical residency. */
export function planLlamaWeightStorage(dir: LlamaDirectory, policy: LlamaWeightPolicy) {
  const { gpuLayers, devices, mode } = policy;
  if (
    !Number.isInteger(gpuLayers) ||
    gpuLayers < 0 ||
    gpuLayers > dir.layers + 1 ||
    (devices === 'none' && gpuLayers !== 0)
  )
    throw new RangeError('Invalid resolved GPU layer count');
  const { ordinary, kernel } = cpuDestination(policy);
  const hostLayers = dir.layers - Math.max(0, gpuLayers - 1);
  const tensors: StoredTensor[] = [];
  let hostPayloadBytes = 0,
    devicePayloadBytes = 0,
    hostBytes = 0,
    deviceBytes = 0;
  let repackBytes = 0,
    repackReadBytes = 0;
  for (const t of llamaWeightUses(dir, hostLayers, gpuLayers > 0)) {
    const { name, role, device, rows, type, payloadBytes, fileOffset, uses } = t;
    const packed = !device && role !== 'input' && rows > 1 && repacksCpuMatrix(type, rows, kernel);
    const lookupFallback = role === 'input' && ordinary === 'CUDA_Host' && !dir.cudaLookup;
    const context = device ? 'CUDA0' : packed ? 'CPU_REPACK' : lookupFallback ? 'CPU' : ordinary;
    // llama-model-loader.cpp:1425–1433,1507–1555. mmap redirection
    // precedes the tied lookup. Pin fallback happens after it.
    const buffer = context === 'CUDA_Host' && policy.host === 'pageable' ? 'CPU' : context;
    // Only a tied output can refer to the input. It shares storage if
    // the two operations selected the same buffer context.
    if (role === 'output' && name === 'token_embd.weight' && context === tensors[0].context) {
      tensors[0] = { ...tensors[0], uses: 2 };
      continue;
    }
    const storageBytes = device
      ? t.deviceBytes
      : buffer === 'CPU_Mapped'
        ? payloadBytes
        : Math.ceil(payloadBytes / 32) * 32;
    // ggml-backend.cpp:58–89. A split threshold never divides a
    // single tensor. Aligned totals hold across contiguous chunks.
    tensors.push({ name, context, buffer, payloadBytes, storageBytes, fileOffset, uses });
    if (device) {
      deviceBytes += storageBytes;
      devicePayloadBytes += payloadBytes;
    } else {
      hostBytes += storageBytes;
      hostPayloadBytes += payloadBytes;
      if (packed) {
        repackBytes += storageBytes;
        // Non-host destination. A single reusable read buffer is freed
        // before the next buffer context. Mapped conversion reads in place.
        if (mode === 'buffered') repackReadBytes = Math.max(repackReadBytes, payloadBytes);
      }
    }
  }
  return {
    evidence: 'conditional',
    hostLayers,
    kernel,
    tensors,
    mappedRanges: mappedRanges(tensors),
    hostPayloadBytes,
    devicePayloadBytes,
    hostBytes,
    deviceBytes,
    repackBytes,
    hostPaddingBytes: hostBytes - hostPayloadBytes,
    duplicatePayloadBytes: hostPayloadBytes + devicePayloadBytes - dir.payloadBytes,
    // Compare only the dry pass to an upstream fit projection.
    fitHostWeightBytes: mode === 'projection' ? hostBytes - repackBytes : null,
    // Additional scratch during CPU_REPACK loading only. Other buffer
    // contexts and their transfer mechanisms have separate lifetimes.
    repackReadBytes,
  } as const;
}
