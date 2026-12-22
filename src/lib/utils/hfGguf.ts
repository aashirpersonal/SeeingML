// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { GGUF_HEADER_LIMIT, IncompleteGgufHeader, readGgufHeader } from '../inference/ggufReader';
import { unsupportedBasalt } from './hfBasalt';
import { fetchRange, RangeSizeMismatch } from './hfImportReader';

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
  if (/-\d+-of-\d+\.gguf$/i.test(path))
    return 'Split GGUF files need all shards. Choose a single-file GGUF for this import.';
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
}

export type HfGgufChoice = HfFileChoice;

function selectFile(
  repoId: string,
  revision: string,
  siblings: readonly Record<string, unknown>[],
  filename?: string,
) {
  const paths = siblings.map((s) => s.rfilename).filter((p): p is string => typeof p === 'string');
  if (filename === undefined) {
    const files = paths.filter((p) => ggufFile.test(p));
    if (!files.length) throw new Error(missingArchitecture(paths));
    const candidates = files.filter((p) => !excludedFile(p));
    if (!candidates.length) throw new Error(excludedFile(files[0])!);
    if (candidates.length > 1) {
      const examples = candidates
        .slice(0, 3)
        .map((p) => p.slice(0, 120))
        .join(', ');
      // Offer only files with unique paths and verifiable metadata. A selection
      // remains pinned to this exact snapshot even if main moves before the click.
      const sizes = new Map<string, number | null>();
      for (const item of siblings) {
        const name = item.rfilename;
        if (typeof name !== 'string') continue;
        const lfs = item.lfs;
        const size = lfs && typeof lfs === 'object' && 'size' in lfs ? lfs.size : undefined;
        const n = item.size ?? size;
        sizes.set(
          name,
          !sizes.has(name) &&
            typeof n === 'number' &&
            n >= 24 &&
            Number.isSafeInteger(n) &&
            (size == null || size === n)
            ? n
            : null,
        );
      }
      const choices: HfGgufChoice[] = [];
      for (const name of candidates) {
        const fileSize = sizes.get(name);
        if (!fileSize) continue;
        const path = name.split('/').map(encodeURIComponent).join('/');
        choices.push({
          filename: name,
          fileSize,
          url: 'https://huggingface.co/' + repoId + '/resolve/' + revision + '/' + path,
        });
      }
      const error = new Error(
        `Found ${candidates.length} GGUF files, including ${examples}. Open Files and versions and paste the exact GGUF file URL to choose one.`,
      );
      throw choices.length ? Object.assign(error, { choices }) : error;
    }
    filename = candidates[0];
  }
  if (!ggufFile.test(filename)) throw new Error(invalidPath);
  const issue = excludedFile(filename);
  if (issue) throw new Error(issue);
  const matches = siblings.filter((s) => s.rfilename === filename);
  if (matches.length !== 1)
    throw new Error('The requested GGUF path cannot be verified at this revision.');
  const { size, lfs } = matches[0];
  const lfsSize = lfs && typeof lfs === 'object' && 'size' in lfs ? lfs.size : undefined;
  const fileSize = size ?? lfsSize;
  if (
    typeof fileSize !== 'number' ||
    !Number.isSafeInteger(fileSize) ||
    fileSize < 24 ||
    (lfsSize != null && lfsSize !== fileSize)
  )
    throw new Error('Cannot verify the GGUF size from Hugging Face file metadata.');
  return { filename, fileSize };
}

export async function fetchHfGguf(
  repoId: string,
  revision: string,
  siblings: readonly Record<string, unknown>[],
  filename: string | undefined,
  signal: AbortSignal,
  beginRange?: () => void,
  onHeader?: (bytes: number) => void,
) {
  signal.throwIfAborted();

  if (!/^[a-f0-9]{40}$/i.test(revision))
    throw new Error('Cannot pin this GGUF to a Hugging Face revision. Retry the import.');
  const file = selectFile(repoId, revision, siblings, filename);
  const path = file.filename.split('/').map(encodeURIComponent).join('/');
  const url = `https://huggingface.co/${repoId}/resolve/${revision}/${path}`;

  // GGUF has no fixed header size. Grow only when the reader needs more
  // directory bytes, never re-requesting a prefix or accepting a full response.
  const limit = Math.min(file.fileSize, GGUF_HEADER_LIMIT);
  let prefix = new Uint8Array(0);
  let end = Math.min(FIRST_RANGE, limit);
  for (;;) {
    // Start only after pinning the file or validating the whole prior
    // response and proving that more directory bytes are required.
    beginRange?.();
    const { bytes } = await fetchRange(
      url,
      signal,
      prefix.length,
      end - prefix.length,
      file.fileSize,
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
    onHeader?.(prefix.length);
    try {
      return { ...file, header: readGgufHeader(prefix, file.fileSize) };
    } catch (error) {
      if (!(error instanceof IncompleteGgufHeader)) throw error;
      if (end === limit || error.minimumBytes > limit)
        throw new Error('GGUF header is truncated or exceeds the browser import limit.');
      end = Math.min(limit, Math.max(end * 2, error.requiredBytes));
      // Skip only growth steps already known to end inside this array.
      while (end < error.minimumBytes) end = Math.min(limit, end * 2);
    }
  }
}
