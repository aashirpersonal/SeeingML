// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { CudaKvBuild } from './llamaCudaKv';
import { llamaExecutionFlags, type CudaEnvironment } from './llamaCudaRuntime';
import type { LlamaArenaEvent } from './llamaOperationArena';
import {
  operationWorkspace,
  type OperationBindingPolicy,
  type WorkspaceIdentity,
  type OperationWorkspaceGrowth,
} from './llamaOperationWorkspace';
export type { OperationBindingPolicy, OperationWorkspaceGrowth } from './llamaOperationWorkspace';
export { operationBindingTimes, type OperationGraphClock } from './llamaOperationClock';
import { scheduleLlamaOperations, type OperationTensor } from './llamaOperationCopies';
import {
  llamaOperationNodes,
  type Placement,
  type LlamaOperationShape,
} from './llamaOperationGraph';
import { replayOperationArenas } from './llamaOperationReplay';
import { cudaOperationSplits, operationSplitSchedule } from './llamaOperationSplits';

function addresses() {
  const local = new Map<string, number>();
  const imported: number[] = [];
  function record({ kind, value, offset }: LlamaArenaEvent) {
    if (kind === 'free' || !value.device) return;
    if (value.role.startsWith('copy.')) imported.push(offset);
    else {
      const key = value.layer + '.' + value.role;
      if (local.has(key)) throw new RangeError('Duplicate graph allocation');
      local.set(key, offset);
    }
  }
  function address(t: OperationTensor) {
    const position = local.get(t.layer + '.' + t.role);
    if (position !== undefined) return position;
    if (t.weight || ['kCache', 'vCache', 'storeK', 'storeV', 'mix'].includes(t.role)) return '-';
    throw new RangeError('Missing graph binding');
  }
  return { local, imported, record, address };
}
type Addresses = ReturnType<typeof addresses>;

// ggml-cuda.cu:2499–2550 and ggml-backend.cpp:1877–1910.
// Compare representations within one fixed dense graph family. At the
// same node ordinal, role, type, model dimensions and view transforms
// are invariant. Live extents determine the varying sizes and strides.
// SET_ROWS targets persistent KV or the DUP branch. Its index *values*
// and the contents of position or token tensors are not graph properties.
function describe(
  plan: Placement,
  shape: LlamaOperationShape,
  active: Addresses,
  { handle, baseBytes, region }: WorkspaceIdentity,
) {
  const address = (offset: number) => (region ? region + '.' + offset : baseBytes + offset);
  const { nodes } = llamaOperationNodes(plan, shape);
  const imports = new Map<OperationTensor, number>();
  const { operations, copies } = scheduleLlamaOperations(nodes, shape.reserve, (t) =>
    imports.set(t, imports.size),
  );
  const heads = cudaOperationSplits(operations);
  const signatures = new Map<number, (string | number)[]>();
  if (!shape.reserve) {
    let index = 0;
    if (copies.length !== imports.size) throw new RangeError('Duplicate scheduler copy');
    const offsets = new Map<OperationTensor, number>();
    for (const [tensor, i] of imports) {
      if (copies[i].device) offsets.set(tensor, active.imported[index++]);
    }
    if (index !== active.imported.length) throw new RangeError('Ambiguous scheduler copies');
    for (const [i, { device, split, layer, role }] of operations.entries()) {
      if (!device) continue;
      const node = nodes[i];
      const fields = signatures.get(split) ?? [];
      signatures.set(split, fields);
      const dest = active.address(node);
      fields.push('n', i, node.bytes);
      if (dest === '-') fields.push('-');
      else fields.push(handle, address(dest));
      for (const input of node.inputs) {
        // A scheduler copy has its own metadata slot even when the
        // allocator happens to give it the same address as a prior copy.
        const offset = offsets.get(input);
        if (offset !== undefined)
          fields.push('copy', imports.get(input)!, address(offset), input.bytes);
        else {
          const base = input.owner ?? input;
          const src = active.address(base);
          fields.push('src', src === '-' ? '-' : address(src), input.bytes);
        }
      }
      // Conversion scratch is attached via extra, outside the source
      // array. Its metadata follows the copy descriptors. Compare only
      // inside a fixed arena with invariant producer order per split.
      const scratch = active.local.get(layer + '.scratch.' + role);
      if (scratch !== undefined) fields.push('scratch', copies.length, address(scratch));
    }
  }
  return { heads, signatures };
}

export interface OperationBindingStage {
  readonly reused: boolean;
  readonly splits: readonly {
    readonly split: number;
    readonly layer: number;
    readonly role: string;
    readonly uid: number;
    readonly key: number;
    readonly property: number | null;
  }[];
}

/** One cold scheduler. The key is the first node in a fixed result
 * metadata arena. Property numbers denote equality within a key only.
 * Active data offsets come from the last accepted allocator plan. */
export function projectOperationBindings(
  plan: Placement,
  env: CudaEnvironment,
  shapes: readonly LlamaOperationShape[],
  build: CudaKvBuild,
  policy: OperationBindingPolicy,
  growth?: readonly OperationWorkspaceGrowth[],
): readonly OperationBindingStage[] | null {
  if (!Array.isArray(shapes)) return null;
  const workspace = operationWorkspace(policy, shapes.length, growth);
  if (!workspace) return null;
  const { place } = workspace;
  const keys = new Map<string, { id: number; classes: Map<string, number> }>();
  const stages: OperationBindingStage[] = [];
  let isolated = addresses(),
    active = isolated;
  try {
    const schedule = operationSplitSchedule(llamaExecutionFlags(env).reuse);
    function placed(shape: LlamaOperationShape, replanned: boolean, deviceBytes: number) {
      if (shape.streams !== 1 || shape.groups !== 1 || shape.rows !== 0 || shape.outputs > 1)
        throw new RangeError('Unsupported CUDA bindings');
      if (replanned) active = isolated;
      isolated = addresses();
      const identity = place(stages.length, deviceBytes);
      const { heads, signatures } = describe(plan, shape, active, identity);
      const { reused, splits } = schedule(shape, heads);
      const arena = shape.reserve ? 2 : shape.outputs;
      const entries = splits.map((head) => {
        const name = [arena, head.layer, head.role].join('/');
        const entry = keys.get(name) ?? { id: keys.size + 1, classes: new Map<string, number>() };
        keys.set(name, entry);
        let property: number | null = null;
        if (!shape.reserve) {
          const stamp = signatures.get(head.split)!.join('/');
          property = entry.classes.get(stamp) ?? entry.classes.size + 1;
          entry.classes.set(stamp, property);
        }
        return Object.freeze({ ...head, key: entry.id, property });
      });
      stages.push(Object.freeze({ reused, splits: Object.freeze(entries) }));
    }
    const result = replayOperationArenas(
      plan,
      env,
      shapes,
      build,
      undefined,
      (_, e) => isolated.record(e),
      placed,
    );
    return result && result.failedBuffer === null && workspace.complete()
      ? Object.freeze(stages)
      : null;
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}
