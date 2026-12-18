// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Keep the deadline active until all reads finish, including chunked responses.
export async function withDeadline<T>(
  ms: number,
  task: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await task(controller.signal);
  } finally {
    clearTimeout(timer);
    controller.abort(); // Also stop sibling reads if a shard failed.
  }
}

function validateRange(headers: Headers, start: number, size: number) {
  // Content-Range may be hidden by CORS. Always check the actual bytes below.
  const length = headers.get('Content-Length');
  if (length !== null && (!/^\d+$/.test(length) || Number(length) !== size)) {
    throw new Error('Incorrect partial response length');
  }
  const range = headers.get('Content-Range');
  if (range === null) return;
  const match = /^bytes (\d+)-(\d+)\/(\d+|\*)$/i.exec(range);
  const end = start + size - 1;
  if (
    !match ||
    Number(match[1]) !== start ||
    Number(match[2]) !== end ||
    (match[3] !== '*' && (!Number.isSafeInteger(Number(match[3])) || Number(match[3]) <= end))
  ) {
    throw new Error('Incorrect partial response range');
  }
  return match[3] === '*' ? undefined : Number(match[3]);
}

async function readBody(response: Response, signal: AbortSignal, limit: number, start?: number) {
  if (!response.body) throw new Error('Missing import body');
  const reader = response.body.getReader();
  // Do not await cancellation. A broken underlying stream may never acknowledge it.
  const cancel = () => {
    void reader.cancel().catch(() => {});
  };
  signal.addEventListener('abort', cancel, { once: true });
  try {
    signal.throwIfAborted();
    let total: number | undefined;
    if (start !== undefined) {
      if (response.status !== 206) throw new Error('Server ignored the byte range');
      total = validateRange(response.headers, start, limit);
    }

    // Grow only for ordinary JSON. A range has an exact, pre-validated size.
    let bytes = new Uint8Array(start === undefined ? Math.min(8192, limit) : limit);
    let size = 0;
    for (;;) {
      const { value, done } = await reader.read();
      signal.throwIfAborted();
      if (done) break;
      const next = size + value.byteLength;
      if (next > limit) throw new Error('Import byte limit exceeded');
      if (next > bytes.length) {
        const grown = new Uint8Array(Math.min(limit, Math.max(next, bytes.length * 2)));
        grown.set(bytes);
        bytes = grown;
      }
      bytes.set(value, size);
      size = next;
    }
    if (start !== undefined && size !== limit) throw new Error('Truncated partial response');
    return { bytes: bytes.subarray(0, size), total };
  } catch (error) {
    cancel();
    throw error;
  } finally {
    signal.removeEventListener('abort', cancel);
    reader.releaseLock();
  }
}

export async function fetchRange(url: string, signal: AbortSignal, start: number, size: number) {
  signal.throwIfAborted();
  const response = await fetch(url, {
    mode: 'cors',
    headers: { Range: `bytes=${start}-${start + size - 1}` },
    signal,
  });
  return readBody(response, signal, size, start);
}

export function decodeObject(bytes: Uint8Array): Record<string, unknown> {
  const json: unknown = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
  if (!json || typeof json !== 'object' || Array.isArray(json))
    throw new Error('Expected JSON object');
  return json as Record<string, unknown>;
}

export async function fetchImportJson(url: string, signal: AbortSignal, limit: number) {
  signal.throwIfAborted();
  const response = await fetch(url, { mode: 'cors', signal });
  if (response.status !== 200) {
    void response.body?.cancel().catch(() => {});
    return { status: response.status, data: undefined };
  }
  // Count decoded bytes. Content-Length can describe a compressed transfer.
  const { bytes } = await readBody(response, signal, limit);
  const data = decodeObject(bytes);
  return { status: response.status, data };
}
