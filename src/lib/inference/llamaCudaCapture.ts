// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { llamaKvReuseChecks, type LlamaKvInputs } from './llamaKvRows';

type Execution = 'direct' | 'capture' | 'replay';

// 7b923e60 ggml-cuda.cu:2499–2550,2910–2976. First use warms up,
// capture visits the host allocator, replay reuses the captured work.
// Each first-node pointer has its own state, including warmup.
export function cudaCaptureState(enabled: boolean) {
  const keys = new Map<
    number,
    { used: number; signature?: string; captured: boolean; uid: number }
  >();
  let lastUse = 0,
    nextSweep = 0;
  // ggml-cuda.cu:899–925. Ten seconds of inactivity postpones
  // eviction for all keys. A sweep examines only the other keys.
  // Context invalidation clears keys and preserves both clocks.
  function visit(key: number, timeUs: number = 0) {
    const expiry = 10_000_000;
    if (!Number.isSafeInteger(timeUs + expiry) || !Number.isSafeInteger(timeUs) || timeUs < lastUse)
      throw new RangeError('Invalid CUDA graph timestamp');
    if (keys.size && timeUs - lastUse >= expiry) nextSweep = timeUs + expiry;
    lastUse = timeUs;
    if (timeUs >= nextSweep) {
      nextSweep = timeUs + 5_000_000;
      for (const [k, v] of keys) if (k !== key && timeUs - v.used >= expiry) keys.delete(k);
    }
    const entry = keys.get(key) ?? { used: timeUs, captured: false, uid: 0 };
    entry.used = timeUs;
    keys.set(key, entry);
    return entry;
  }
  function select(
    key: number,
    signature: string,
    timeUs?: number,
    compatible = true,
    uid = 0,
  ): Execution {
    if (!Number.isSafeInteger(uid) || uid < 0) throw new RangeError('Invalid CUDA graph UID');
    const entry = visit(key, timeUs);
    // ggml-cuda.cu:2505,2926. A matched nonzero UID bypasses both
    // checks and leaves the last compared node properties untouched.
    const sameGraph = uid !== 0 && entry.uid === uid;
    if (!enabled || (!sameGraph && !compatible)) return 'direct';
    entry.uid = uid;
    if (!sameGraph && entry.signature !== signature) {
      entry.signature = signature;
      entry.captured = false;
      return 'direct';
    }
    if (entry.captured) return 'replay';
    entry.captured = true;
    return 'capture';
  }
  return {
    select,
    touch: (key: number, timeUs: number) => {
      visit(key, timeUs);
    },
    keys: () => Array.from(keys.keys()),
    invalidate: () => keys.clear(),
  };
}

/** Fixed three-branch dense graph family, two result arenas for zero vs
 * positive outputs. Assume stable metadata and backing identities until
 * a plan changes, no external invalidation, and compatible
 * GPU operations. Framework graph reuse only checks the active result.
 * CUDA may still have a capture for a previously inactive result. */
export function llamaSlotCapture(enabled: boolean, frameworkReuse = true) {
  const capture = cudaCaptureState(enabled);
  let previous: LlamaKvInputs | undefined;
  function select(shape: LlamaKvInputs, bindings: string, timeUs?: number) {
    const reuse = frameworkReuse && !!previous && llamaKvReuseChecks(previous, shape).eligible;
    previous = shape;
    // Tensor geometry belongs to this execution. Pointers belong to
    // the last plan, which may be much larger than this microbatch.
    const signature = [
      shape.tokens,
      shape.outputs,
      shape.span,
      ...shape.maskShape,
      shape.equal ? shape.ids[0] : 0,
      bindings,
    ].join('/');
    const execution = capture.select(Number(shape.outputs > 0), signature, timeUs);
    return { reuse, execution };
  }
  return {
    select,
    reserve: (timeUs: number) => capture.touch(2, timeUs),
    invalidate: capture.invalidate,
  };
}
