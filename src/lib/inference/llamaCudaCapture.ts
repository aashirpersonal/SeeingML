// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { llamaKvReuseChecks, type LlamaKvInputs } from './llamaKvRows';

type Execution = 'direct' | 'capture' | 'replay';

// 7b923e60 ggml-cuda.cu:2499–2550,2910–2976. First use warms up,
// capture visits the host allocator, replay reuses the captured work.
// Each first-node pointer has its own state, including warmup.
export function cudaCaptureState(enabled: boolean) {
  const keys = new Map<number, { signature: string; captured: boolean }>();
  function select(key: number, signature: string): Execution {
    if (!enabled) return 'direct';
    const last = keys.get(key);
    if (last?.signature !== signature) {
      keys.set(key, { signature, captured: false });
      return 'direct';
    }
    if (last.captured) return 'replay';
    last.captured = true;
    return 'capture';
  }
  return { select, invalidate: () => keys.clear() };
}

/** Fixed three-branch dense graph family, two result arenas for zero vs
 * positive outputs. Assume stable metadata and backing identities until
 * a plan changes, no idle expiry, no external invalidation, and compatible
 * GPU operations. Framework graph reuse only checks the active result.
 * CUDA may still have a capture for a previously inactive result. */
export function llamaSlotCapture(enabled: boolean) {
  const capture = cudaCaptureState(enabled);
  let previous: LlamaKvInputs | undefined;
  function select(shape: LlamaKvInputs, bindings: string) {
    const reuse = !!previous && llamaKvReuseChecks(previous, shape).eligible;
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
    const execution = capture.select(Number(shape.outputs > 0), signature);
    return { reuse, execution };
  }
  return { select, invalidate: capture.invalidate };
}
