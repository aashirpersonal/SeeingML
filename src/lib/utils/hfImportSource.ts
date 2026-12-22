// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { isBasaltRepo } from './hfBasalt';
import { fetchImportJson } from './hfImportReader';

const commit = /^[a-f0-9]{40}$/i;
const timeout = 'Hugging Face import timed out. Retry or paste the matching config.json.';
const privateRepo =
  'The repository is private or gated. Paste its matching config.json to estimate the architecture.';
const unverified =
  'Could not verify the Hugging Face repository and revision. Check the link or paste the matching config.json.';

// After three seconds, try config.json while the optional lookup continues.
// A missing config may still need this exact lookup to select a pinned GGUF.
async function waitForOptional<T>(lookup: Promise<T>) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const fallback = new Promise<undefined>((resolve) => {
    timer = setTimeout(() => resolve(undefined), 3_000);
  });
  try {
    return await Promise.race([lookup, fallback]);
  } finally {
    clearTimeout(timer);
  }
}

export async function resolveHfSource(
  repoId: string,
  selection: { revision: string; filename?: string; params?: boolean } | undefined,
  signal: AbortSignal,
  onConfiguration?: (name: string) => void,
) {
  const ref = selection?.revision;
  const pinned = ref !== undefined && ref !== 'main';
  const path = pinned ? '/revision/' + encodeURIComponent(ref) : '';
  const apiUrl = `https://huggingface.co/api/models/${repoId}${path}?blobs=true`;
  const raw = (ref: string) => `https://huggingface.co/${repoId}/raw/${ref}/`;
  const name = selection?.params ? 'params.json' : 'config.json';
  const config = (ref: string) => {
    onConfiguration?.(name);
    return fetchImportJson(raw(ref) + name, signal, 2_000_000).catch(() => {
      throw new Error(
        `Could not read ${name} from Hugging Face. Paste ${name} to import manually.`,
      );
    });
  };

  // A Basalt pack is identified by its pinned Hub metadata. It has no config.json.
  const fileOnly = !!selection?.filename || (!selection?.params && isBasaltRepo(repoId));
  const required = fileOnly || selection?.params || pinned;
  const pending = fetchImportJson(apiUrl, signal, 4_000_000).catch(() => null);
  const early = required ? await pending : await waitForOptional(pending);
  if (early === undefined) {
    const response = await config('main');
    // Never mix a main config with a later snapshot. The enclosing deadline
    // cancels any remaining optional read when this import returns.
    if (response.status !== 404) {
      return { apiJson: undefined, revision: 'main', rawUrl: raw('main'), response };
    }
  }
  const lookup = early === undefined ? await pending : early;
  if (signal.aborted) throw new Error(timeout);
  const apiJson = lookup?.data;
  const revision =
    typeof apiJson?.sha === 'string' && commit.test(apiJson.sha) ? apiJson.sha : 'main';
  const gated = lookup?.status === 401 || lookup?.status === 403;
  if ((required || early === undefined) && gated) throw new Error(privateRepo);
  if ((pinned || selection?.params) && revision === 'main')
    throw new Error(
      'The selected Hugging Face revision could not be verified. Check access and the revision name.',
    );
  if (ref && commit.test(ref) && revision.toLowerCase() !== ref.toLowerCase())
    throw new Error('The Hugging Face revision differs from the selected file link.');

  // Main can move while the Hub responds. After an unpinned 404, confirm
  // config absence on the resolved commit before selecting another artifact.
  if ((early === undefined || fileOnly) && revision === 'main') throw new Error(unverified);
  const response = fileOnly ? undefined : await config(revision);
  if (response?.status === 404 && !Array.isArray(apiJson?.siblings))
    throw new Error(gated ? privateRepo : unverified);
  return { apiJson, revision, rawUrl: raw(revision), response };
}
