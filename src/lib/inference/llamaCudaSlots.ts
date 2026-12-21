// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { ggufGatePair } from './ggufPrompt';
import { llamaContext, type LlamaContextRequest } from './llamaContext';
import { cudaKvAttentionLaunch } from './llamaCudaAttention';
import { llamaSlotCapture } from './llamaCudaCapture';
import { cudaLaunchEvents } from './llamaCudaExecution';
import { cudaD128BlockLimit } from './llamaCudaOccupancy';
import { replayCudaPool, type CudaPoolPolicy } from './llamaCudaPool';
import {
  llamaCudaDispatch,
  type CudaPhaseLaunch,
  type CudaSequenceModel,
} from './llamaCudaSequence';
import type { CudaCliRequest } from './llamaCudaStartup';
import type { LlamaKvInputs } from './llamaKvRows';
import { llamaSlotBatches, type LlamaSlotCall } from './llamaSlotBatches';
import {
  llamaCudaBindings,
  traceLlamaReservations,
  type LlamaGraphProfile,
} from './llamaTensorLifetimes';

export interface LlamaSlotExecutionRequest extends Pick<
  CudaCliRequest,
  'device' | 'precision' | 'warmup'
> {
  /** Either maintain device bindings at equal layouts or assign new addresses on growth. */
  readonly graphs: CudaCliRequest['graphs'] | 'relocate-on-growth';
  readonly context: Omit<LlamaContextRequest, 'trainingContext'>;
  readonly calls: readonly LlamaSlotCall[];
  /** A resolved CPU prefix requires local KV, direct dispatch and no
   * opportunistic op offload. The output head always runs on CUDA. */
  readonly hostLayers?: number;
  readonly indexed: boolean;
  readonly quantPair: boolean;
  /** LLAMA_GRAPH_REUSE_DISABLE affects the active host result separately from CUDA capture. */
  readonly frameworkReuse?: boolean;
  /** One integer timestamp per reserve and executed microbatch. All
   * graph lookups within a stage share that instant. Supply preceding
   * split-only probes in order, or co-time them with the first reserve.
   * Omit the clock only for a conditional trace without eviction. */
  readonly clock?: {
    readonly stagesUs: readonly number[];
    readonly probesUs?: readonly number[];
  };
  /** Supply occupancy for each executed kernel, including startup. */
  readonly activeBlocksPerSm: (shape: Readonly<LlamaKvInputs>, step: number) => number;
}

interface Stage {
  phase: 'reserve' | 'warmup' | 'probe' | 'live';
  call: number | null;
  shape: LlamaKvInputs;
  /** Indices in the original logical batch, ordered by physical row. */
  outputs: readonly number[];
}

interface CompletedStage extends Stage {
  execution: 'reserve' | 'direct' | 'capture' | 'replay';
  reused: boolean;
  replanned: boolean;
  logitOffset: number;
  graphBytes: number;
  hostBytes: number;
  poolBytes: number;
  eventCount: number;
  invalidated: boolean;
}

function prepare(model: CudaSequenceModel, request: LlamaSlotExecutionRequest) {
  const { device, precision, quantPair, calls, warmup, indexed, graphs } = request;
  const { hostLayers = 0 } = request;
  if (hostLayers && graphs !== 'disabled')
    throw new RangeError('Unverified mixed CUDA graph bindings');
  const context = llamaContext({ ...request.context, trainingContext: model.maxContext });
  if (
    !context ||
    !['disabled', 'stable-bindings', 'relocate-on-growth'].includes(graphs) ||
    typeof indexed !== 'boolean' ||
    typeof quantPair !== 'boolean' ||
    typeof request.activeBlocksPerSm !== 'function' ||
    device.cc < 80 ||
    model.gguf?.prompt?.matchedGateLayers !== model.layers ||
    !model.gguf?.cpuMatrices?.blocks.every(
      (b) => Array.isArray(b) && ggufGatePair(b[4], b[5], model.intermediateSize),
    )
  )
    throw new RangeError('Unsupported CUDA slot execution profile');
  const slots = llamaSlotBatches(
    context,
    { indexed, valueWidth: model.numKvHeads * model.headDim },
    warmup,
    calls,
  );
  const stages: Stage[] = slots.reserves.map((shape) => ({
    shape,
    phase: 'reserve',
    call: null,
    outputs: [],
  }));
  for (const { phase, call, batch } of slots.batches) {
    for (const { inputs: shape, outputs } of batch.batches)
      stages.push({ phase, call: call < 0 ? null : call, shape, outputs });
  }
  const profile: LlamaGraphProfile = {
    model: { ...model, llamaGraph: 'llama' },
    precision,
    hostLayers,
    cellsPerStream: context.cellsPerStream,
    cuda: { ...device, flash: true, quantPair, retainGateInput: true },
  };
  const trace = traceLlamaReservations(
    profile,
    stages.map(({ phase, shape }) => ({ kind: phase === 'reserve' ? 'reserve' : 'live', shape })),
  );
  if (!trace || trace.failedBuffer !== null) throw new RangeError('Unsupported CUDA slot graph');
  return { profile, stages, trace, failedCall: slots.failedCall };
}

/** 7b923e60. One dense Llama GGUF, three input branches, CPU lookup,
 * one native NVIDIA backend, device blocks and logits on stream zero.
 * Requires verified gate fusion eligibility and norm scratch, Flash
 * Attention and the selected binding conditions at equal layouts.
 * No graph reordering, auxiliary streams or external invalidation.
 * Budget covers only device graph backing and this pool.
 * Excludes weights, KV, output staging, CUDA graphs and driver overhead.
 * Conditional on the submitted batches. Never a fit or search predicate.
 * As in operation replay, preserve synthetic allocator controls but mark
 * traces that violate a known attention occupancy limit. */
export function replayLlamaCudaSlots(
  model: CudaSequenceModel,
  request: LlamaSlotExecutionRequest,
  policy: CudaPoolPolicy,
  budgetBytes = Number.MAX_SAFE_INTEGER,
  observe?: (launch: CudaPhaseLaunch) => void,
) {
  if (!Number.isSafeInteger(budgetBytes) || budgetBytes < 0)
    throw new RangeError('Invalid graph and pool budget');
  // The occupancy observer can run arbitrary code. Snapshot the
  // resolved placement, device limits and policy once per replay.
  const snapshot = { ...request };
  request = { ...snapshot, device: { ...snapshot.device } };
  policy = { ...policy };
  const { device, precision, quantPair } = request;
  const { dispatch, headDim } = llamaCudaDispatch(
    model,
    {
      device,
      precision,
      normScratch: true,
      gateEligible: true,
    },
    request.hostLayers,
  );
  const { profile, stages, trace, failedCall } = prepare(model, request);
  const { numHeads, numKvHeads } = model;
  const enabled = request.graphs !== 'disabled' && policy.mode !== 'debug';
  const capture = llamaSlotCapture(enabled, request.frameworkReuse);
  const clock = request.clock
    ? { stagesUs: [...request.clock.stagesUs], probesUs: [...(request.clock.probesUs ?? [])] }
    : undefined;
  if (clock) {
    if (clock.stagesUs.length !== stages.length)
      throw new RangeError('Expected one CUDA time per stage');
    let last = 0;
    for (const times of [clock.probesUs, clock.stagesUs]) {
      for (const time of times) {
        if (
          !Number.isSafeInteger(time) ||
          time < last ||
          time > Number.MAX_SAFE_INTEGER - 10_000_000
        )
          throw new RangeError('Invalid CUDA graph clock');
        last = time;
      }
    }
    for (const time of clock.probesUs) capture.reserve(time);
  }
  const phases: CompletedStage[] = [];
  let graphBytes = 0,
    poolBytes = 0,
    peakBytes = 0,
    eventCount = 0;
  let invalidated = false,
    counterfactual = false,
    graphFailure = false;
  function* requests() {
    let bindings = '';
    for (const [i, stage] of stages.entries()) {
      const { shape, phase } = stage;
      const timeUs = clock?.stagesUs[i];
      if (phase === 'reserve' && timeUs !== undefined) capture.reserve(timeUs);
      const { retainedBytes, replanned, logitOffset } = trace.steps[i];
      // ggml-alloc.c releases the old backing before replacement. A graph
      // allocation failure does not invoke the CUDA pool's retry mechanism.
      if (retainedBytes[0] > budgetBytes - poolBytes) {
        graphBytes = 0;
        graphFailure = true;
        return;
      }
      graphBytes = retainedBytes[0];
      peakBytes = Math.max(peakBytes, graphBytes + poolBytes);
      if (enabled && replanned) {
        // A new address changes the binding without deleting a graph
        // key or resetting its age. Backing can only grow in this trace.
        const base = request.graphs === 'relocate-on-growth' ? graphBytes : 0;
        bindings = base + ':' + llamaCudaBindings(profile, trace.graphs[i].inputs);
      }
      if (logitOffset === null) throw new RangeError('Missing graph output offset');
      const start = eventCount;
      invalidated = false;
      const { execution, reuse } =
        phase === 'reserve'
          ? { execution: 'reserve' as const, reuse: false }
          : capture.select(shape, bindings, timeUs);
      if (execution !== 'reserve') {
        const activeBlocksPerSm =
          profile.hostLayers === model.layers
            ? undefined
            : request.activeBlocksPerSm(
                { ...shape, ids: [...shape.ids], maskShape: [...shape.maskShape] },
                i,
              );
        const attention =
          activeBlocksPerSm === undefined
            ? null
            : cudaKvAttentionLaunch(
                {
                  ...device,
                  precision,
                  quantPair,
                  headDim,
                  numHeads,
                  numKvHeads,
                  activeBlocksPerSm,
                },
                shape,
              );
        if (attention?.graphKvBytes !== trace.graphs[i].attention?.conversionBytes)
          throw new RangeError('Inconsistent KV conversion storage');
        if (attention && headDim === 128 && activeBlocksPerSm !== undefined) {
          const limit = cudaD128BlockLimit(device.cc, attention);
          counterfactual ||= limit !== null && activeBlocksPerSm > limit;
        }
        const launches: CudaPhaseLaunch[] = [];
        dispatch(i, shape.tokens, shape.outputs, attention, activeBlocksPerSm, (l) => {
          if (execution !== 'replay') launches.push(l);
        });
        for (const launch of launches) {
          observe?.({ ...launch, buffers: [...launch.buffers] });
          for (const event of cudaLaunchEvents(launch, { stream: 0 })) {
            eventCount++;
            yield event;
          }
        }
        if (invalidated && execution === 'capture')
          throw new RangeError('Cannot establish CUDA capture after a pool invalidation');
      }
      phases.push({
        ...stage,
        execution,
        reused: reuse,
        replanned,
        logitOffset,
        graphBytes,
        hostBytes: retainedBytes[1],
        poolBytes,
        eventCount: eventCount - start,
        invalidated,
      });
    }
  }
  const pool = replayCudaPool(
    policy,
    requests(),
    () => budgetBytes - graphBytes,
    (step) => {
      poolBytes = step.deviceBytes;
      peakBytes = Math.max(peakBytes, graphBytes + poolBytes);
      if (step.invalidated) {
        invalidated = true;
        capture.invalidate();
      }
    },
  );
  const status = graphFailure
    ? 'graph-oom'
    : pool.status !== 'ok'
      ? 'pool-oom'
      : failedCall === null
        ? 'ok'
        : 'no-slot';
  return {
    evidence: 'conditional' as const,
    counterfactual,
    status,
    phases,
    graphBytes,
    pool,
    peakBytes,
    eventCount,
    failedStep: graphFailure || pool.status !== 'ok' ? phases.length : null,
    failedCall: status === 'no-slot' ? failedCall : null,
  };
}
