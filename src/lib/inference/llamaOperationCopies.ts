// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// ggml-org/llama.cpp 7b923e60, ggml-backend.cpp:1556–1910.
// One discrete GPU, one CPU, one scheduler copy. In this subgraph both
// backends support the unconstrained operations. Views inherit the
// owner's placement but have their own identity for cross-device reads.
export interface OperationTensor {
  readonly role: string;
  readonly layer: number;
  readonly bytes: number;
  readonly tail?: number;
  readonly weight?: boolean;
  readonly owner?: OperationTensor;
  readonly device?: boolean;
}

export interface OperationNode extends OperationTensor {
  readonly inputs: readonly OperationTensor[];
  readonly compute: boolean;
}

interface Crossing {
  readonly role: string;
  readonly layer: number;
  readonly split: number;
  readonly device: boolean;
  readonly weight: boolean;
  readonly bytes: number;
  readonly storageBytes: number;
  lastSplit: number;
  required: boolean;
  active: boolean;
}

// All split inputs precede the first consumer. A destination shared
// across splits survives through its last reader. Count this interval
// only, excluding aliases reused later for results and arena holes.
function peakCopies(copies: Crossing[], device: boolean, splits: number) {
  const changes = new Array<number>(splits + 1).fill(0);
  for (const copy of copies) {
    if (copy.device !== device) continue;
    changes[copy.split] += copy.storageBytes;
    changes[copy.lastSplit + 1] -= copy.storageBytes;
  }
  let live = 0,
    peak = 0;
  for (const delta of changes) {
    live += delta;
    peak = Math.max(peak, live);
  }
  return peak;
}

export function scheduleLlamaOperations(
  nodes: readonly OperationNode[],
  reserve: boolean,
  onCopy?: (source: OperationTensor) => void,
) {
  const placement = new Map<OperationTensor, boolean>();
  // A free run expands onto CUDA from either edge. A CPU anchor
  // stops expansion even when the preceding op was on CUDA.
  let left = false,
    start = 0;
  for (let i = 0; i <= nodes.length; i++) {
    const anchor = i === nodes.length ? false : nodes[i].device;
    if (anchor === undefined) continue;
    while (start < i) placement.set(nodes[start++], left || anchor);
    left = anchor;
    start = i + 1;
  }
  function onDevice(t: OperationTensor) {
    const base = t.owner ?? t;
    const device = base.device ?? placement.get(base);
    if (device === undefined) throw new RangeError('Missing operation placement');
    return device;
  }
  let previous: boolean | undefined,
    split = -1,
    total = 0;
  const copies: Crossing[] = [];
  const shared = new Map<OperationTensor, Crossing>();
  const local = new Map<OperationTensor, Crossing>();
  const operations = nodes.map((node) => {
    const device = onDevice(node);
    const incoming = node.inputs.filter((t) => onDevice(t) !== device);
    // Every foreign weight starts another split, including after a
    // node with no incoming copies. Multiple weights can enter together.
    if (previous !== device || incoming.some((t) => t.weight)) {
      split++;
      previous = device;
      local.clear();
    }
    for (const t of incoming) {
      const cache = t.weight ? local : shared;
      let copy = cache.get(t);
      if (!copy) {
        const alignment = device ? 128 : 32;
        const storageBytes =
          Math.ceil((t.bytes + (device ? (t.tail ?? 0) : 0)) / alignment) * alignment;
        total += storageBytes;
        if (
          !Number.isSafeInteger(total) ||
          !Number.isSafeInteger(t.bytes) ||
          t.bytes < 0 ||
          storageBytes < t.bytes
        )
          throw new RangeError('Invalid scheduler copy size');
        copy = {
          role: t.role,
          layer: t.layer,
          device,
          split,
          lastSplit: split,
          weight: !!t.weight,
          bytes: t.bytes,
          storageBytes,
          required: false,
          active: false,
        };
        onCopy?.(t);
        copies.push(copy);
        cache.set(t, copy);
      }
      copy.lastSplit = split;
      copy.required ||= node.compute;
      copy.active = copy.required && !reserve;
    }
    return { role: node.role, layer: node.layer, device, split };
  });
  const splitCount = split + 1;
  return {
    operations,
    copies,
    splitCount,
    deviceCopyPeakBytes: peakCopies(copies, true, splitCount),
    hostCopyPeakBytes: peakCopies(copies, false, splitCount),
  };
}
