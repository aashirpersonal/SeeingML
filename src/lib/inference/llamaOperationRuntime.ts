// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { operationBindingPolicy, type OperationWorkspaceGrowth } from './llamaOperationWorkspace';
import { llamaContext } from './llamaContext';
import { resolveLlamaCudaDevice, type LlamaCudaEvidence } from './llamaCudaEligibility';
import type { LlamaLoadFile } from './llamaDirectory';
import {
  operationBindingTimes,
  type OperationGraphClock,
  type OperationBindingPolicy,
} from './llamaOperationBindings';
import { llamaOperationBatches, type LlamaOperationWorkload } from './llamaOperationBatches';
import { prepareLlamaOffload, type LlamaOperationSettings } from './llamaOperationOffload';
import type { OperationResidencySettings } from './llamaOperationResidency';

export interface LlamaOperationEvidence extends Omit<LlamaCudaEvidence, 'bindings' | 'runtime'> {
  /** Post-fit layer count includes the CUDA output head. The local KV
   * claim covers cache storage and writes, never attention execution. */
  readonly storage: Omit<LlamaOperationSettings, 'env' | 'opOffload'>;
  /** Required only for graph replay. Assumes three stable metadata arenas,
   * unchanged builder and view layout, fixed copy and scratch order and
   * stable weights and KV. Unsupported identities need observed bindings. */
  readonly bindings?: OperationBindingPolicy;
  readonly runtime?: Omit<
    NonNullable<LlamaCudaEvidence['runtime']>,
    'localAttention' | 'deviceAttention' | 'deviceKv'
  >;
}

type Replay = Pick<
  OperationResidencySettings,
  'upload' | 'cpu' | 'activeBlocksPerSm' | 'deviceBudgetBytes' | 'hostBudgetBytes'
> & { readonly clock?: 'no-expiry' | OperationGraphClock };
type Candidate = Extract<ReturnType<typeof prepareLlamaOffload>, { status: 'candidate' }>;
const absent = (reason: string) => ({ status: 'unknown' as const, reason });
const outside = (reason: string) => ({ status: 'outside-profile' as const, reason });

function placement(
  { artifact, hostLayers }: Candidate,
  runtime: LlamaOperationEvidence['runtime'],
) {
  const id = runtime?.loaded;
  if (!id) return absent('loaded-artifact');
  for (const key of ['repoId', 'revision', 'filename', 'fileSize'] as const)
    if (id[key] !== artifact.identity[key]) return absent('artifact-mismatch');
  if (!runtime.split) return absent('split-mode');
  if (runtime.split !== 'none' && runtime.split !== 'layer') return outside('split-mode');
  for (const key of [
    'opOffload',
    'standardDecoder',
    'hostLookup',
    'deviceHead',
    'localKv',
  ] as const) {
    if (runtime[key] === undefined) return absent(key);
    if (runtime[key] !== true) return outside(key);
  }
  for (const key of ['physicalDevices', 'cudaBackends', 'streams', 'deviceLayers'] as const) {
    if (runtime[key] === undefined) return absent(key);
    if (runtime[key] !== (key === 'deviceLayers' ? artifact.model.layers - hostLayers : 1))
      return outside(key);
  }
  return null;
}

/** 7b923e60. One standard CLI slot with successful startup probes,
 * ordinary dense attention on CPU and CUDA, no graph optimization.
 * Independent probe observations, when available, must agree. A resolved
 * configuration is conditional on the supplied load and build evidence.
 * Neither its schedule nor its memory totals are fit/search predicates. */
export function resolveLlamaOperationRuntime(
  file: LlamaLoadFile,
  evidence: LlamaOperationEvidence,
) {
  try {
    return resolve(file, { ...evidence });
  } catch (error) {
    if (error instanceof RangeError) return absent('invalid-evidence');
    throw error;
  }
}

function resolve(file: LlamaLoadFile, source: LlamaOperationEvidence) {
  if (!source.context || !source.attention) return absent('context-settings');
  if (!source.environment) return absent('environment');
  if (!source.storage) return absent('operation-settings');
  const environment = source.environment;
  if (typeof environment !== 'object' || Array.isArray(environment)) return outside('environment');
  const env = { ...environment };
  if (
    Object.values(env).some((v) => v !== undefined && (typeof v !== 'string' || v.includes('\0')))
  )
    return outside('environment');
  const attention = { ...source.attention };
  const runtime = { ...source.runtime };
  if ('deviceAttention' in runtime || 'localAttention' in runtime || 'deviceKv' in runtime)
    return outside('fixed-placement');
  const settings = { ...source.storage, opOffload: true, env };
  const candidate = prepareLlamaOffload(file, settings);
  if (candidate.status !== 'candidate') return candidate;
  const {
    residency,
    bindings: project,
    trace: assign,
    artifact: { model },
  } = candidate;
  const input = { ...source.context };
  const resolved = llamaContext({ ...input, trainingContext: model.maxContext });
  if (
    !resolved ||
    input.frontend !== 'cli' ||
    resolved.slots !== 1 ||
    resolved.unified ||
    resolved.batchTokens < 2 ||
    resolved.microbatchTokens > 512
  )
    return outside('context');
  const issue = placement(candidate, runtime);
  if (issue) return issue;
  const { flash, key, value, flashProbe, rowsProbe } = attention;
  if (flash === undefined || key === undefined || value === undefined)
    return absent('attention-settings');
  // AUTO with quantized V forces FA. OFF with quantized V is
  // incompatible before probing. A CLI slot never probes indexed rows.
  if (flash === 'off' && (value === 'q4' || value === 'q8'))
    return { status: 'incompatible', reason: 'quant-v' } as const;
  if (flash === 'off') return outside('flash-disabled');
  if (key !== value) return outside('mixed-cache');
  if (rowsProbe !== undefined) return absent('unexpected-row-probe');
  const build = { ...source.build };
  const pairs = { ...build.vectorPairs };
  const limits = { ...source.device };
  if (
    [build.graphs, build.noVmm, build.forceCublas, limits.vmm].some(
      (v) => v !== undefined && typeof v !== 'boolean',
    )
  )
    return outside('device-settings');
  const gpu = resolveLlamaCudaDevice({ build, device: limits, environment: env });
  if (gpu.status !== 'resolved') return gpu;
  const policy = source.bindings;
  if (gpu.enabled && !operationBindingPolicy(policy)) return outside('operation-graphs');
  if (!gpu.enabled && policy !== undefined) return outside('unexpected-bindings');
  if (gpu.policy.mode === 'debug') return outside('debug-pool');
  for (const flag of [build.flash, pairs.fp16, pairs[key]]) {
    if (flag === undefined) return absent('attention-build');
    if (flag !== true) return outside('attention-build');
  }
  if (key !== 'fp16') {
    if (runtime.rotation === undefined) return absent('model-rotation');
    if (runtime.rotation !== true || !candidate.rotation) return outside('rotation-disabled');
  }
  const probe = candidate.probe({
    slots: 1,
    unified: false,
    flash,
    key,
    value,
    denseSupported: true,
  });
  const { resolution: fa } = probe;
  if (fa.status !== 'ok') return absent('attention-probe');
  if (flashProbe !== undefined) {
    if (!fa.faChecked) return absent('unexpected-flash-probe');
    if (flashProbe === 'failure') return { status: 'probe-failed', reason: 'fa-failure' } as const;
    if (flashProbe === 'empty') return absent('empty-probe');
    if (flashProbe !== probe.dense?.result) return absent('probe-conflict');
  }
  if (!fa.flash) return { ...outside('flash-disabled'), probe };
  Object.freeze(resolved.prefill);
  Object.freeze(resolved.decode);
  const context = Object.freeze(resolved);
  const { numKvHeads, headDim } = model;
  const device = { ...gpu.device, flash: true, quantPair: true };
  const pool = Object.freeze(gpu.policy);
  const probes = 3 + Number(fa.faChecked);
  function plan(work: LlamaOperationWorkload, growth?: readonly OperationWorkspaceGrowth[]) {
    if (policy === 'observed-bindings' && growth === undefined) return absent('graph-growth');
    if (policy !== 'observed-bindings' && growth !== undefined) return outside('unexpected-growth');
    try {
      const { stages, used, failedCall } = llamaOperationBatches(
        context,
        key,
        numKvHeads * headDim,
        work,
      );
      const shapes = stages.map((s) => s.shape);
      // Only a live device FA launch needs an occupancy observation.
      // Weight ownership alone cannot identify those launches.
      const counts = new Map<string, number>();
      const deviceAttentionLayers = Object.freeze(
        shapes.map((shape) => {
          if (shape.reserve) return 0;
          const id = [shape.tokens, shape.outputs, shape.span].join('/');
          const known = counts.get(id);
          if (known !== undefined) return known;
          const n = assign(shape).operations.filter((op) => op.role === 'fa' && op.device).length;
          counts.set(id, n);
          return n;
        }),
      );
      const graphBindings =
        policy === undefined ? undefined : project(shapes, device, policy, growth);
      if (graphBindings === null)
        return policy === 'observed-bindings' ? absent('graph-growth') : outside('graph-layout');
      function replay(options: Replay) {
        if (
          !options ||
          typeof options !== 'object' ||
          'capture' in options ||
          'graphs' in options ||
          'poolCapacityBytes' in options
        )
          return outside('execution-settings');
        const { cpu, upload, activeBlocksPerSm, deviceBudgetBytes, hostBudgetBytes, clock } =
          options;
        if (!graphBindings && clock !== undefined) return outside('unexpected-clock');
        if (graphBindings && clock === undefined) return absent('graph-timing');
        const capture =
          graphBindings && clock !== undefined
            ? operationBindingTimes(graphBindings, probes, clock)
            : undefined;
        if (capture === null) return absent('graph-timing');
        if (!cpu || !upload || !activeBlocksPerSm) return absent('execution-settings');
        const trace = residency(shapes, {
          device,
          pool,
          cpu,
          upload,
          activeBlocksPerSm,
          deviceBudgetBytes,
          hostBudgetBytes,
          contextTokens: context.requested,
          batch: context.batchTokens,
          graphs: graphBindings !== undefined,
          capture,
          forceCublas: false,
        });
        if (!trace) return absent('execution');
        if (trace.counterfactual) return outside('occupancy-conflict');
        // A terminal allocation failure precedes any future KV rejection.
        return {
          status: 'replayed' as const,
          evidence: 'conditional' as const,
          trace,
          failedCall: trace.failure ? null : failedCall,
          used: trace.failure ? null : used,
        };
      }
      return {
        status: 'planned' as const,
        stages,
        deviceAttentionLayers,
        graphBindings,
        used,
        failedCall,
        replay,
      };
    } catch (error) {
      if (error instanceof RangeError) return { ...outside('workload'), detail: error.message };
      throw error;
    }
  }
  return {
    status: 'resolved' as const,
    context,
    probe,
    probes,
    pool,
    plan,
  };
}
