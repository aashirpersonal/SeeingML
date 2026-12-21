// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { llamaContext } from './llamaContext';
import { replayCudaPool } from './llamaCudaPool';
import { cudaHostOptions, llamaExecutionFlags, type CudaEnvironment } from './llamaCudaRuntime';
import type { CudaUploadPolicy } from './llamaCudaUpload';
import type { LlamaDirectory } from './llamaDirectory';
import { llamaSplitCache, planLlamaSplitLoad } from './llamaMixedStorage';
import { planOperationExecution, type OperationExecutionSettings } from './llamaOperationExecution';
import type { LlamaOperationShape, Placement } from './llamaOperationGraph';
import {
  operationCapture,
  operationSubmissions,
  type OperationCaptureEvidence,
  type OperationCaptureStep,
} from './llamaOperationCapture';
import { operationLedger } from './llamaOperationLedger';
import { replayOperationArenas } from './llamaOperationReplay';
import { llamaOutputBuffers } from './llamaOutput';
import type { LlamaWeightPolicy } from './llamaWeightStorage';

export interface OperationResidencySettings extends Omit<
  OperationExecutionSettings,
  'poolCapacityBytes'
> {
  /** Unpadded CLI request. Zero selects the training context. */
  readonly contextTokens: number;
  readonly batch?: number;
  readonly upload: CudaUploadPolicy;
  /** Required exactly when graphs is true. Graph optimization is off. */
  readonly capture?: OperationCaptureEvidence;
  readonly deviceBudgetBytes?: number;
  /** Excludes file mappings, allocator metadata and other process memory. */
  readonly hostBudgetBytes?: number;
}

type Storage = Pick<LlamaWeightPolicy, 'gpuLayers' | 'kernel' | 'noHost' | 'repack'>;

/** 7b923e60. One stream and slot, normal PP/TG/PP reserves then
 * supplied microbatches with at most one output per logical call.
 * Assumes successful probe admission and stable model bindings. Each step
 * closes after its work, including final context setup on the third
 * reserve. Load and KV use aggregate budget checks. A step's launches
 * include only host dispatches. CUDA replay still executes stored work.
 * Omits graph executable storage, driver overhead, RSS and process peaks.
 * Conditional traces cannot establish maximum context. */
export function replayOperationResidency(
  plan: Placement,
  env: CudaEnvironment,
  directory: LlamaDirectory,
  storage: Storage,
  shapes: readonly LlamaOperationShape[],
  settings: OperationResidencySettings,
) {
  if (!settings || typeof settings !== 'object' || 'poolCapacityBytes' in settings) return null;
  const {
    upload: input,
    contextTokens,
    batch,
    hostBudgetBytes,
    deviceBudgetBytes,
    capture: evidence,
  } = settings;
  if (!input || contextTokens === undefined) return null;
  const upload = { ...input };
  if (upload.mode === 'none' && upload.setup && typeof upload.setup === 'object') {
    const setup = { ...upload.setup };
    if (!Array.isArray(setup.slots) || setup.slots.length > 4) return null;
    upload.setup = { ...setup, slots: [...setup.slots] };
  }
  const { model } = plan;
  try {
    if (
      cudaHostOptions(env).noPinned ||
      (upload.mode === 'none' && upload.setup === 'pinning-disabled')
    )
      return null;
    const load = planLlamaSplitLoad(directory, storage.gpuLayers, { ...storage, upload });
    if (evidence !== undefined && !evidence) return null;
    const execution = planOperationExecution(
      plan,
      env,
      load.weights.kernel,
      shapes,
      settings,
      evidence !== undefined,
    );
    if (!execution) return null;
    const { phases, device, forecast, pool } = execution;
    const first = phases[0];
    const context = llamaContext({
      frontend: 'cli',
      fit: 'off',
      trainingContext: model.maxContext,
      context: contextTokens,
      batch,
      microbatch: first.tokens,
    });
    if (
      !context ||
      phases.length < 3 ||
      phases.some(
        (s, i) =>
          s.capacity !== context.totalCells ||
          s.tokens > context.microbatchTokens ||
          s.outputs > 1 ||
          s.streams !== 1 ||
          s.groups !== 1 ||
          s.rows !== 0 ||
          (i < 3
            ? !s.reserve ||
              s.tokens !== (i === 1 ? 1 : context.prefill.tokens) ||
              s.span !== s.capacity ||
              s.outputs !== 1
            : s.reserve),
      )
    )
      return null;
    const output = llamaOutputBuffers(model.vocabSize, context);
    const arenas = replayOperationArenas(plan, env, phases, device);
    if (!output || !arenas || arenas.failedBuffer !== null) return null;
    const cache = llamaSplitCache(model, storage.gpuLayers, context.totalCells, first.precision);
    const deviceBaseBytes = load.weights.deviceBytes + cache.deviceBytes;
    const hostBaseBytes =
      load.allocatedHostBytes + cache.hostBytes + output.hostOutputBytes + output.hostIdBytes;
    if (!Number.isSafeInteger(deviceBaseBytes + hostBaseBytes)) return null;
    const capture = evidence
      ? operationCapture(evidence, phases.length, llamaExecutionFlags(env).reuse)
      : null;
    const ledger = operationLedger(hostBudgetBytes, deviceBudgetBytes);
    const { charge, replace } = ledger;
    const batchIds = 4 * output.batchTokens;
    const vocabularyBytes = output.hostIdBytes - batchIds;
    // llama-context.cpp. The output index and logits precede KV.
    // Full vocabulary IDs are materialized only after scheduler setup.
    const ready =
      charge('host', 'weights', load.allocatedHostBytes) &&
      charge('device', 'weights', load.weights.deviceBytes) &&
      charge('host', 'staging', load.stagingBytes) &&
      charge('host', 'staging', -load.stagingBytes) &&
      charge('host', 'output-ids', batchIds) &&
      charge('host', 'logits', output.hostOutputBytes) &&
      charge('host', 'kv', cache.hostBytes) &&
      charge('device', 'kv', cache.deviceBytes);
    const graphs = arenas.steps;
    const steps: (ReturnType<typeof forecast> & {
      capture?: OperationCaptureStep;
      arena: (typeof graphs)[number];
      state: ReturnType<typeof ledger.snapshot>;
      poolPeakBytes: number;
    })[] = [];
    let counterfactual = false,
      poolPeakBytes = 0,
      worker = 0;
    function* events() {
      if (!ready) return;
      for (const [i, arena] of graphs.entries()) {
        for (const event of arena.events) {
          if (
            !replace(
              event.buffer === 0 ? 'deviceGraphBytes' : 'hostGraphBytes',
              event.kind === 'free' ? 0 : event.bytes,
              i,
            )
          )
            return;
        }
        if (i === 2 && !charge('host', 'vocabulary', vocabularyBytes, i)) return;
        // A failed graph or output allocation ends the trace before any
        // occupancy is needed. There is no intervening pool/cache access.
        const stage = forecast(i, worker);
        const schedule = capture?.begin(i, phases[i], stage.heads ?? []);
        counterfactual ||= stage.occupancyConflict;
        const { cpu, heads, launches } = stage;
        const { issued, before } = operationSubmissions(launches, heads, schedule);
        for (const task of cpu.splits) {
          yield* before(task.split);
          if (task.after > worker && !replace('workerBytes', task.after, i)) return;
          worker = task.after;
        }
        yield* before(Infinity);
        steps.push({
          cpu,
          occupancyConflict: stage.occupancyConflict,
          launches: issued,
          ...(schedule ? { capture: schedule.outcome } : {}),
          arena,
          state: ledger.snapshot(),
          poolPeakBytes,
        });
      }
    }
    const result = replayCudaPool(pool, events(), ledger.poolCapacity, (event) => {
      poolPeakBytes = event.devicePeakBytes;
      ledger.observePool(event.deviceBytes);
      if (event.invalidated) capture?.invalidate();
    });
    if (result.status !== 'ok') {
      if (capture?.capturing()) return null;
      // A failed retry may already have released cached allocations.
      ledger.observePool(result.retainedBytes);
      ledger.poolFailure(steps.length, result.missingBytes);
    }
    return {
      load,
      cache,
      output,
      context,
      hostBaseBytes,
      deviceBaseBytes,
      steps,
      pool: result,
      failure: ledger.failure(),
      state: ledger.snapshot(),
      counterfactual,
    };
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}
