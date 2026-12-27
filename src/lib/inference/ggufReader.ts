// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// A GGUF directory precedes the weight payload. Only the directory needs
// to be present in memory. The file size must come from the same revision.
export const GGUF_HEADER_LIMIT = 8 * 1024 * 1024;
// Large BPE vocabularies can exceed the ordinary directory budget by
// themselves. Only the two validated, skipped string arrays get extra space.
export const GGUF_PREFIX_LIMIT = 16 * 1024 * 1024;
export const GGUF_MAX_SHARDS = 16;

export class IncompleteGgufHeader extends Error {
  constructor(
    readonly requiredBytes: number,
    readonly minimumBytes = requiredBytes,
    readonly limit = GGUF_HEADER_LIMIT,
  ) {
    super('Read more of the GGUF header.');
    this.name = 'IncompleteGgufHeader';
  }
}

type Scalar = number | string | boolean;
interface Tensor {
  readonly name: string;
  readonly dimensions: readonly number[];
  readonly type: number;
  readonly offset: number;
  readonly bytes: number;
}

// GGML tensor ID -> [elements, encoded bytes] per row block, including
// scales and minima. The general.file_type recipe is a separate enum.
// llama.cpp 7b923e60, gguf-py/gguf/constants.py, GGML_QUANT_SIZES.
const blocks = new Map<number, readonly [number, number]>([
  [0, [1, 4]], // F32
  [1, [1, 2]], // F16
  [2, [32, 18]], // Q4_0
  [3, [32, 20]], // Q4_1
  [6, [32, 22]], // Q5_0
  [7, [32, 24]], // Q5_1
  [8, [32, 34]], // Q8_0
  [10, [256, 84]], // Q2_K
  [11, [256, 110]], // Q3_K
  [12, [256, 144]], // Q4_K
  [13, [256, 176]], // Q5_K
  [14, [256, 210]], // Q6_K
  [16, [256, 66]], // IQ2_XXS
  [17, [256, 74]], // IQ2_XS
  [18, [256, 98]], // IQ3_XXS
  [19, [256, 50]], // IQ1_S
  [20, [32, 18]], // IQ4_NL
  [21, [256, 110]], // IQ3_S
  [22, [256, 82]], // IQ2_S
  [23, [256, 136]], // IQ4_XS
  [29, [256, 56]], // IQ1_M
  [30, [1, 2]], // BF16
  [39, [32, 17]], // MXFP4
  [40, [64, 36]], // NVFP4
]);

// All supported block types occupy an exact binary fraction of a byte
// per element. Scalar types need alignment but no quantized row tail.
export function ggmlQuantBytesPerElement(type: number) {
  const block = blocks.get(type);
  if (!block) throw new Error('Unsupported GGML tensor type ' + type);
  return block[0] === 1 ? 0 : block[1] / block[0];
}

function requireValid(condition: unknown, reason: string): asserts condition {
  if (!condition) throw new Error('Invalid or unsupported GGUF. ' + reason);
}

function safe(value: number) {
  requireValid(Number.isSafeInteger(value), 'Integer exceeds the exact range.');
  return value;
}

// Metadata IDs 8 and 9 identify variable-length strings and arrays.
const widths = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];

export function readGgufHeader(
  bytes: Uint8Array,
  fileSize: number,
  shard?: { index: number; count: number },
) {
  requireValid(
    Number.isSafeInteger(fileSize) && fileSize >= bytes.length && fileSize >= 24,
    'Invalid file size.',
  );
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
  let position = 0;
  let limit = GGUF_HEADER_LIMIT;
  function take(size: number) {
    const start = position;
    const end = start + size;
    requireValid(end <= fileSize, 'Truncated header.');
    requireValid(end <= limit, 'Header exceeds the 8 MiB directory or 16 MiB total import limit.');
    if (end > bytes.length) throw new IncompleteGgufHeader(end, end, limit);
    position = end;
    return start;
  }
  const u32 = () => view.getUint32(take(4), true);
  const u64 = () => safe(Number(view.getBigUint64(take(8), true)));
  function string(limit: number, skip = false) {
    // String lengths in a bounded prefix fit the low word. Avoid allocating
    // a BigInt for every tokenizer entry and skip ASCII tokens in place.
    const at = take(8);
    const length = view.getUint32(at, true);
    requireValid(view.getUint32(at + 4, true) === 0 && length <= limit, 'Invalid string length.');
    const start = take(length);
    if (skip) {
      let i = start;
      while (i < position && bytes[i] < 128) i++;
      if (i === position) return '';
    }
    return decoder.decode(bytes.subarray(start, position));
  }
  function scalar(type: number): Scalar {
    const width = widths[type];
    requireValid(width !== undefined, 'Unknown metadata type.');
    const at = take(width);
    switch (type) {
      case 0:
        return view.getUint8(at);
      case 1:
        return view.getInt8(at);
      case 2:
        return view.getUint16(at, true);
      case 3:
        return view.getInt16(at, true);
      case 4:
        return view.getUint32(at, true);
      case 5:
        return view.getInt32(at, true);
      case 6:
        return view.getFloat32(at, true);
      case 7: {
        const value = view.getUint8(at);
        requireValid(value <= 1, 'Malformed boolean.');
        return value === 1;
      }
      case 8:
        return string(1024 * 1024);
      case 10:
        return safe(Number(view.getBigUint64(at, true)));
      case 11:
        return safe(Number(view.getBigInt64(at, true)));
      case 12:
        return view.getFloat64(at, true);
      default:
        throw new Error('Unsupported GGUF metadata.');
    }
  }

  // ggml/docs/gguf.md, Version History. V2 introduced uint64 lengths.
  // V3 added big-endian encoding, which this reader intentionally rejects.
  const magic = u32();
  const version = u32();
  requireValid(
    magic === 0x46554747 && (version === 2 || version === 3),
    'Expected little-endian GGUF version 2 or 3.',
  );
  const tensorCount = u64();
  const keyCount = u64();
  requireValid(
    // llama.cpp --no-tensor-first-split writes a metadata-only first
    // part. Its file size must still equal the aligned directory below.
    (tensorCount > 0 || shard?.index === 0) && tensorCount <= 32768 && keyCount <= 4096,
    'Invalid directory counts.',
  );
  const metadata = new Map<string, Scalar>();
  // Consumers replaying native reads need to distinguish, for example,
  // unsigned counts from equal-valued signed integers or floats.
  const metadataTypes = new Map<string, number>();
  const arrayLengths = new Map<string, number>();
  const numericArrays = new Map<string, readonly number[]>();
  let stringEntries = 0;
  for (let i = 0; i < keyCount; i++) {
    const key = string(65535);
    requireValid(
      /^[!-~]+$/.test(key) && !metadata.has(key) && !arrayLengths.has(key),
      'Invalid or duplicate metadata key.',
    );
    const type = u32();
    metadataTypes.set(key, type);
    if (key === 'general.alignment') requireValid(type === 4, 'Expected uint32 alignment.');
    const tokenizerStrings = key === 'tokenizer.ggml.tokens' || key === 'tokenizer.ggml.merges';
    if (tokenizerStrings) requireValid(type === 9, 'Expected a tokenizer array.');
    if (type === 9) {
      requireValid(!key.startsWith('split.'), 'Invalid split field.');
      const item = u32();
      if (tokenizerStrings) requireValid(item === 8, 'Expected tokenizer strings.');
      const count = u64();
      arrayLengths.set(key, count);
      if (item === 8) {
        stringEntries += count;
        requireValid(stringEntries <= 1_000_000, 'Too many tokenizer entries.');
        const previous = limit;
        const start = position;
        if (tokenizerStrings) limit = GGUF_PREFIX_LIMIT;
        let j = 0;
        try {
          for (; j < count; j++) string(1024 * 1024, true);
        } catch (error) {
          if (!(error instanceof IncompleteGgufHeader)) throw error;
          // Even empty strings have a uint64 length. The current entry's
          // length or payload is already included in requiredBytes.
          const remaining = count - j - 1;
          throw new IncompleteGgufHeader(
            error.requiredBytes,
            error.requiredBytes + 8 * remaining,
            limit,
          );
        }
        if (tokenizerStrings) limit = Math.min(GGUF_PREFIX_LIMIT, previous + position - start);
      } else {
        const width = widths[item];
        requireValid(
          width && count <= GGUF_HEADER_LIMIT / width,
          'Invalid array size or element type.',
        );
        // Keep short per-layer arrays such as sliding_window_pattern. Do
        // not materialize token IDs, scores or other vocabulary-size arrays.
        if (count <= 256) {
          const values = Array.from({ length: count }, () => Number(scalar(item)));
          requireValid(values.every(Number.isFinite), 'Non-finite metadata.');
          numericArrays.set(key, values);
        } else if (item === 7) {
          const start = take(count);
          for (let j = start; j < position; j++)
            requireValid(bytes[j] <= 1, 'Malformed boolean array.');
        } else take(count * width);
      }
      continue;
    }
    const value = scalar(type);
    requireValid(typeof value !== 'number' || Number.isFinite(value), 'Non-finite metadata.');
    metadata.set(key, value);
  }
  if (shard) {
    // llama.cpp split numbers are zero-based in the directory, one-based
    // in filenames. The tensor count covers *all* files in the set.
    const total = metadata.get('split.tensors.count');
    requireValid(
      shard.count > 1 &&
        shard.count <= GGUF_MAX_SHARDS &&
        shard.index >= 0 &&
        shard.index < shard.count &&
        metadataTypes.get('split.no') === 2 &&
        metadata.get('split.no') === shard.index &&
        metadataTypes.get('split.count') === 2 &&
        metadata.get('split.count') === shard.count &&
        metadataTypes.get('split.tensors.count') === 5 &&
        typeof total === 'number' &&
        total >= Math.max(tensorCount, shard.count - 1) &&
        total <= 32768,
      'GGUF shard metadata disagrees with the expected split.',
    );
  } else {
    requireValid(
      (metadata.get('split.count') ?? 1) === 1 &&
        (metadata.get('split.no') ?? 0) === 0 &&
        (metadata.get('split.tensors.count') ?? tensorCount) === tensorCount,
      'Expected a complete single-file model or a verified set of GGUF shards.',
    );
  }
  const alignment = metadata.get('general.alignment') ?? 32;
  requireValid(
    typeof alignment === 'number' &&
      alignment >= 8 &&
      alignment <= 65536 &&
      (alignment & (alignment - 1)) === 0,
    'Invalid alignment.',
  );
  const align = (n: number) => safe(Math.ceil(n / alignment) * alignment);
  const tensors: Tensor[] = [];
  const names = new Set<string>();
  let payloadBytes = 0;
  let end = 0;
  for (let i = 0; i < tensorCount; i++) {
    const name = string(63);
    requireValid(
      name && !name.includes('\0') && !names.has(name),
      'Invalid or duplicate tensor name.',
    );
    names.add(name);
    const rank = u32();
    requireValid(rank > 0 && rank <= 4, 'Invalid tensor rank.');
    const dimensions: number[] = [];
    let elements = 1;
    for (let j = 0; j < rank; j++) {
      const n = u64();
      requireValid(n > 0, 'Invalid tensor dimension.');
      dimensions.push(n);
      elements = safe(elements * n);
    }
    const type = u32();
    const layout = blocks.get(type);
    requireValid(layout, 'Unsupported GGML tensor type ' + type + '.');
    requireValid(dimensions[0] % layout[0] === 0, 'Incomplete quantization block within a row.');
    const size = safe((elements / layout[0]) * layout[1]);
    const offset = u64();
    // ggml/src/gguf.cpp uses the padded size of all preceding tensors.
    requireValid(offset === align(end), 'Invalid tensor offset.');
    end = safe(offset + size);
    requireValid(end <= fileSize - position, 'Truncated tensor data.');
    payloadBytes = safe(payloadBytes + size);
    tensors.push({ name, dimensions, type, offset, bytes: size });
  }
  const dataStart = align(position);
  const available = fileSize - dataStart;
  requireValid(
    available === end || available === align(end),
    'Tensor sizes do not match the file.',
  );
  return {
    metadata: metadata as ReadonlyMap<string, Scalar>,
    metadataTypes: metadataTypes as ReadonlyMap<string, number>,
    arrayLengths: arrayLengths as ReadonlyMap<string, number>,
    numericArrays: numericArrays as ReadonlyMap<string, readonly number[]>,
    tensors: tensors as readonly Tensor[],
    dataStart,
    alignment,
    payloadBytes,
  };
}
