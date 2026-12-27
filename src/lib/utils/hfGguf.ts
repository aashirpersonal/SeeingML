// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  GGUF_MAX_SHARDS,
  GGUF_PREFIX_LIMIT,
  IncompleteGgufHeader,
  readGgufHeader,
} from '../inference/ggufReader';
import { unsupportedBasalt } from './hfBasalt';
import { fetchRange, RangeSizeMismatch } from './hfImportReader';

const MiB = 1024 * 1024;
const MAX_IMPORT_BYTES = 32 * MiB;
const FIRST_RANGE = 128 * 1024;
const ggufFile = /\.gguf$/i;
const invalidPath = 'Use a Hugging Face file link with a valid revision and file path.';

function safePath(path: string) {
  return (
    path.length <= 2048 &&
    path
      .split('/')
      .every(
        (part) => part && part !== '.' && part !== '..' && !/[\\%?#\u0000-\u001f\u007f]/.test(part),
      )
  );
}

/** Keep the explicit file and ref before normalizing the input to a repository ID.
 * Inspect the original segments before URL parsing can collapse dot segments. */
export function parseHfLink(
  input: string,
  repoId: string,
): { revision: string; filename?: string; params?: boolean } | undefined {
  const raw = input.trim().split(/[?#]/, 1)[0];
  const host = raw.match(/^(?:https?:\/\/)?(?:www\.)?huggingface\.co\//i);
  if (raw.slice(host?.[0].length ?? 0) === repoId + '/params.json') {
    return { revision: 'main', params: true };
  }
  if (!host) return undefined;
  const [owner, repo, route, ref, ...parts] = raw.slice(host[0].length).split('/');
  if (!/^(blob|resolve|raw|tree)$/i.test(route)) return undefined;
  const tree = route.toLowerCase() === 'tree';
  if (`${owner}/${repo}` !== repoId || !ref) throw new Error(invalidPath);

  let revision: string;
  let filename: string;
  try {
    revision = decodeURIComponent(ref);
    filename = parts
      .map((part) => {
        const decoded = decodeURIComponent(part);
        if (decoded.includes('/')) throw new Error(invalidPath);
        return decoded;
      })
      .join('/');
  } catch {
    throw new Error(invalidPath);
  }
  if (
    (!tree && !safePath(filename)) ||
    revision.length > 256 ||
    revision.includes('..') ||
    !revision.split('/').every((part) => /^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/.test(part))
  )
    throw new Error(invalidPath);
  if (tree && filename) throw new Error('Paste a specific model file URL instead of a folder.');
  if (tree || filename === 'config.json') return { revision };
  if (filename === 'params.json') return { revision, params: true };
  if (!ggufFile.test(filename) && !/\.basalt$/i.test(filename))
    throw new Error(
      'Choose a model repository, config.json, params.json, GGUF or Basalt file URL.',
    );
  return { revision, filename };
}

function excludedFile(path: string) {
  if (!safePath(path)) return invalidPath;
  if (/(?:^|[\/_.-])(?:mmproj|projector|adapter|lora|tokenizer)(?:[\/_.-]|$)/i.test(path))
    return 'An adapter, tokenizer or projector cannot determine the full model. Choose the complete model GGUF.';
  return null;
}

export function missingArchitecture(paths: string[]) {
  if (paths.some((p) => /\.basalt$/i.test(p))) return unsupportedBasalt;
  if (paths.some((p) => /(?:^|\/)adapter_(?:config\.json|model\.)/i.test(p)))
    return 'This repository contains an adapter without a full model config.json. Import the complete merged model or its GGUF file.';
  if (paths.some((p) => /(?:^|\/)merge(?:kit)?(?:[_-]config)?\.(?:ya?ml|json)$/i.test(p)))
    return 'A merge recipe cannot verify the final architecture. Use the merged model’s config.json or its complete GGUF file.';
  if (paths.some((p) => /\.(?:safetensors|bin|pth)$/i.test(p)))
    return 'These weights lack config.json. Paste the matching model configuration or choose a complete GGUF file.';
  return 'No config.json or complete GGUF file found. Paste the matching config.json to import manually.';
}

export interface HfFileChoice {
  readonly url: string;
  readonly filename: string;
  readonly fileSize: number;
  readonly shardCount?: number;
}

export type HfGgufChoice = HfFileChoice;

interface GgufPart {
  filename: string;
  fileSize: number;
}

function selectFile(
  repoId: string,
  revision: string,
  siblings: readonly Record<string, unknown>[],
  filename?: string,
) {
  // Null means conflicting sizes, undefined means a duplicated path. A missing
  // or ambiguous entry must never be replaced by a guess from another file.
  const sizes = new Map<string, number | null | undefined>();
  for (const { rfilename, size, lfs } of siblings) {
    if (typeof rfilename !== 'string') continue;
    if (sizes.has(rfilename)) {
      sizes.set(rfilename, undefined);
      continue;
    }
    const lfsSize = lfs && typeof lfs === 'object' && 'size' in lfs ? lfs.size : undefined;
    const n = size ?? lfsSize;
    sizes.set(
      rfilename,
      typeof n === 'number' &&
        Number.isSafeInteger(n) &&
        n >= 24 &&
        (lfsSize == null || lfsSize === n)
        ? n
        : null,
    );
  }

  function verify(path: string) {
    if (!ggufFile.test(path)) throw new Error(invalidPath);
    const issue = excludedFile(path);
    if (issue) throw new Error(issue);
    // llama.cpp derives the siblings from this exact, one-based suffix.
    // Accept a link to any part, but always open the first shard first.
    const split = /^(.+)-(\d+)-of-(\d+)\.gguf$/i.exec(path);
    const count = split ? Number(split[3]) : 1;
    const name = (index: number) =>
      split
        ? split[1] +
          '-' +
          String(index).padStart(5, '0') +
          '-of-' +
          String(count).padStart(5, '0') +
          '.gguf'
        : path;
    if (
      split &&
      (count < 2 ||
        count > GGUF_MAX_SHARDS ||
        Number(split[2]) < 1 ||
        Number(split[2]) > count ||
        name(Number(split[2])) !== path)
    ) {
      throw new Error(`Choose a standard GGUF split with 2 to ${GGUF_MAX_SHARDS} numbered shards.`);
    }
    const parts: GgufPart[] = [];
    let fileSize = 0;
    for (let index = 1; index <= count; index++) {
      const filename = name(index);
      const size = sizes.get(filename);
      if (size === undefined)
        throw new Error(
          split
            ? `GGUF shard ${index} of ${count} is missing or duplicated at this revision.`
            : 'The requested GGUF path cannot be verified at this revision.',
        );
      if (size === null || !Number.isSafeInteger(fileSize + size))
        throw new Error('Cannot verify the GGUF size from Hugging Face file metadata.');
      parts.push({ filename, fileSize: size });
      fileSize += size;
    }
    return { filename: parts[0].filename, fileSize, parts };
  }

  if (filename !== undefined) return verify(filename);
  const candidates = new Map<string, ReturnType<typeof verify>>();
  let problem: unknown;
  for (const path of sizes.keys()) {
    if (!ggufFile.test(path)) continue;
    try {
      const file = verify(path);
      candidates.set(file.filename, file);
    } catch (error) {
      problem ??= error;
    }
  }
  const files = [...candidates.values()];
  if (!files.length) throw problem ?? new Error(missingArchitecture([...sizes.keys()]));
  if (files.length === 1) return files[0];
  const choices: HfGgufChoice[] = files.map(({ filename, fileSize, parts }) => ({
    filename,
    fileSize,
    ...(parts.length > 1 && { shardCount: parts.length }),
    url: `https://huggingface.co/${repoId}/resolve/${revision}/${filename.split('/').map(encodeURIComponent).join('/')}`,
  }));
  const examples = files
    .slice(0, 3)
    .map((file) => file.filename.slice(0, 120))
    .join(', ');
  throw Object.assign(
    new Error(
      `Found ${files.length} GGUF files, including ${examples}. Open Files and versions and paste the exact GGUF file URL to choose one.`,
    ),
    { choices },
  );
}

export async function fetchHfGguf(
  repoId: string,
  revision: string,
  siblings: readonly Record<string, unknown>[],
  filename: string | undefined,
  signal: AbortSignal,
  beginRange?: (part: number, count: number, largeDirectory: boolean) => void,
  onHeader?: (bytes: number) => void,
) {
  signal.throwIfAborted();

  if (!/^[a-f0-9]{40}$/i.test(revision))
    throw new Error('Cannot pin this GGUF to a Hugging Face revision. Retry the import.');
  const { filename: first, fileSize, parts } = selectFile(repoId, revision, siblings, filename);
  const count = parts.length;
  let largeDirectory = count > 1;
  let bytesRead = 0;
  async function readPart({ filename, fileSize }: GgufPart, index: number) {
    const path = filename.split('/').map(encodeURIComponent).join('/');
    const url = `https://huggingface.co/${repoId}/resolve/${revision}/${path}`;
    // Limit both individual directories and the aggregate across a split.
    // A range may include padding but must never request a whole model file.
    const limit = Math.min(fileSize - 1, GGUF_PREFIX_LIMIT, MAX_IMPORT_BYTES - bytesRead);
    let prefix = new Uint8Array(0);
    let end = Math.min(FIRST_RANGE, limit);
    while (end > prefix.length) {
      signal.throwIfAborted();
      beginRange?.(index + 1, count, largeDirectory);
      const { bytes } = await fetchRange(
        url,
        signal,
        prefix.length,
        end - prefix.length,
        fileSize,
      ).catch((cause: unknown) => {
        signal.throwIfAborted();
        if (cause instanceof RangeSizeMismatch) throw cause;
        throw new Error(
          'Could not verify a GGUF byte range. Check public file access or paste the matching config.json for an architecture estimate.',
          { cause },
        );
      });
      const next = new Uint8Array(end);
      next.set(prefix);
      next.set(bytes, prefix.length);
      prefix = next;
      bytesRead += bytes.length;
      onHeader?.(bytesRead);
      try {
        return readGgufHeader(prefix, fileSize, count > 1 ? { index, count } : undefined);
      } catch (error) {
        if (!(error instanceof IncompleteGgufHeader)) throw error;
        const cap = Math.min(limit, error.limit);
        if (error.minimumBytes > cap) break;
        // Skip tiny retries for a verified large tokenizer. Each additional
        // Hub round trip competes with the end-to-end import deadline.
        if (error.limit === GGUF_PREFIX_LIMIT) {
          largeDirectory = true;
          end = Math.min(cap, Math.max(end, error.minimumBytes >= MiB ? 4 * MiB : MiB));
          if (end >= error.minimumBytes) continue;
        }
        do {
          end = Math.min(cap, Math.max(end + Math.min(end, 4 * MiB), error.requiredBytes));
        } while (end < error.minimumBytes);
      }
    }
    throw new Error('GGUF header is truncated or exceeds the browser import limit.');
  }

  const header = await readPart(parts[0], 0);
  if (count === 1) return { filename: first, fileSize, header };

  const total = header.metadata.get('split.tensors.count') as number;
  const tensors = [...header.tensors];
  const names = new Set(tensors.map((t) => t.name));
  let { dataStart, payloadBytes } = header;
  for (let i = 1; i < count; i++) {
    const part = await readPart(parts[i], i);
    // The first part owns the model metadata. Reject disagreements or
    // repeated arrays whose skipped contents cannot be compared safely.
    if (
      part.alignment !== header.alignment ||
      part.arrayLengths.size ||
      [...part.metadata].some(
        ([key, value]) =>
          key !== 'split.no' &&
          (header.metadataTypes.get(key) !== part.metadataTypes.get(key) ||
            header.metadata.get(key) !== value),
      )
    )
      throw new Error('GGUF shards contain inconsistent model metadata.');
    if (tensors.length + part.tensors.length > total)
      throw new Error('GGUF shards exceed their declared tensor count.');
    for (const tensor of part.tensors) {
      if (names.has(tensor.name)) throw new Error('Duplicate tensor across GGUF shards.');
      names.add(tensor.name);
      tensors.push(tensor);
    }
    // Tensor offsets are shard-local. Inventory consumers use byte totals.
    dataStart += part.dataStart;
    payloadBytes += part.payloadBytes;
  }
  if (tensors.length !== total) throw new Error('The GGUF split is missing tensors.');
  return { filename: first, fileSize, header: { ...header, tensors, dataStart, payloadBytes } };
}
