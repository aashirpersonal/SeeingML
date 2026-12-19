// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

const SLOT_BYTES = 1024 * 1024;
const SLOT_COUNT = 4;
type HostStorage = 'pinned' | 'pageable';

// Conditions on actual allocation outcomes. cudaMallocHost failure can
// return usable CPU storage. A null backend buffer is a separate failure.
export type CudaUploadPolicy =
  | { readonly mode: 'mmap'; readonly pageBytes: number }
  | {
      readonly mode: 'none';
      readonly host: HostStorage;
      readonly setup:
        | 'pinning-disabled'
        | 'no-events'
        | {
            readonly slots: readonly HostStorage[];
            readonly events: number;
            readonly backend: boolean;
          };
    };

function checkPageSize(n: number) {
  if (!Number.isSafeInteger(n) || n <= 0 || n > 0x7fff_ffff || n & (n - 1))
    throw new RangeError('Invalid mapping page size');
}

/** llama-mmap.cpp:759–805 and llama-model-loader.cpp:2044–2065, 7b923e60.
 * Successful POSIX unmaps, single file. Only trim entire pages outside the
 * half-open envelope of direct CPU aliases. Holes within it stay mapped.
 * Virtual coverage and prefetch requests cannot establish physical RSS. */
export function llamaMappedFile(
  fileBytes: number,
  firstByte: number,
  endByte: number,
  pageBytes: number,
) {
  checkPageSize(pageBytes);
  const floor = (n: number) => Math.floor(n / pageBytes) * pageBytes;
  const ceil = (n: number) => Math.ceil(n / pageBytes) * pageBytes;
  const initialVirtualBytes = ceil(fileBytes);
  if (
    ![fileBytes, firstByte, endByte, initialVirtualBytes].every(Number.isSafeInteger) ||
    firstByte < 0 ||
    endByte <= firstByte ||
    endByte > fileBytes
  )
    throw new RangeError('Invalid mapped weight range');

  const start = floor(firstByte);
  const end = ceil(endByte);
  const tail = floor(fileBytes);
  // A trailing partial file page can survive as a disjoint mapping.
  const ranges =
    end < tail && tail < initialVirtualBytes
      ? [
          [start, end],
          [tail, initialVirtualBytes],
        ]
      : [[start, end >= tail ? initialVirtualBytes : end]];
  const retainedVirtualBytes = ranges.reduce((total, [a, b]) => total + (b - a), 0);
  const retainedFileBytes = retainedVirtualBytes - (initialVirtualBytes - fileBytes);
  return { initialVirtualBytes, retainedVirtualBytes, retainedFileBytes, ranges };
}

function uploadSetup(policy: CudaUploadPolicy) {
  const empty = { slots: [], events: 0, backend: false };
  if (policy.mode === 'mmap') {
    checkPageSize(policy.pageBytes);
    return empty;
  }
  const { host, setup } = policy;
  const valid = (kind: string) => kind === 'pinned' || kind === 'pageable';
  if (policy.mode !== 'none' || !valid(host)) throw new RangeError('Invalid CUDA load policy');
  if (setup === 'no-events' || (setup === 'pinning-disabled' && host === 'pageable')) return empty;
  // Each buffer precedes its event. A partial pair or a failed backend
  // initialization leaves every successful allocation live until cleanup.
  if (
    !setup ||
    typeof setup !== 'object' ||
    !Array.isArray(setup.slots) ||
    setup.slots.length > SLOT_COUNT ||
    !Array.from(setup.slots).every(valid) ||
    !Number.isInteger(setup.events) ||
    setup.events < 0 ||
    ![0, 1].includes(setup.slots.length - setup.events) ||
    typeof setup.backend !== 'boolean' ||
    (setup.backend && setup.events !== SLOT_COUNT)
  )
    throw new RangeError('Invalid CUDA upload setup');
  return setup;
}

/** Ordinary buffered I/O (alignment 1) or mmap. One CUDA context, successful
 * load, in actual transfer order. No direct I/O, tensor validation or lazy
 * weights. Count API calls even when pageable copies serialize on the driver.
 * llama-model-loader.cpp:1751–1839, 1934–2029. ggml-cuda.cu:1915–1928. */
export function planCudaUpload(tensorBytes: readonly number[], policy: CudaUploadPolicy) {
  const { slots, events, backend } = uploadSetup(policy);
  if (!tensorBytes.length) throw new RangeError('Missing CUDA tensors');
  const ringBytes = slots.length * SLOT_BYTES;
  const pinnedRingBytes = slots.filter((s) => s === 'pinned').length * SLOT_BYTES;
  const readBufferBytes: number[] = [];
  let scratch = 0;
  let peak = 0;
  let transfers = 0;
  let payloadBytes = 0;
  const steps = [];
  for (const bytes of tensorBytes) {
    payloadBytes += bytes;
    if (
      !Number.isSafeInteger(bytes) ||
      bytes <= 0 ||
      !Number.isSafeInteger(payloadBytes + ringBytes)
    )
      throw new RangeError('Invalid CUDA payload size');
    if (policy.mode === 'none' && !backend && (scratch < bytes || scratch > 2 * bytes)) {
      // Free before resizing, including when shrinking after the largest tensor.
      scratch = bytes;
      readBufferBytes.push(bytes);
      peak = Math.max(peak, bytes);
    }
    // Each tensor starts a new chunk. Only the slot index crosses tensors.
    const chunks = backend ? Math.ceil(bytes / SLOT_BYTES) : 1;
    steps.push({
      firstSlot: backend ? transfers % SLOT_COUNT : null,
      chunks,
      lastBytes: bytes - (chunks - 1) * SLOT_BYTES,
      scratchBytes: scratch,
    });
    transfers += chunks;
  }
  const eventRecords = backend ? transfers : 0;
  return {
    asynchronous: backend,
    payloadBytes,
    transfers,
    steps,
    eventRecords,
    eventWaits: eventRecords + events,
    readBufferBytes,
    ringBytes,
    pinnedRingBytes,
    peakStagingBytes: ringBytes + peak,
    retainedStagingBytes: 0,
  } as const;
}
