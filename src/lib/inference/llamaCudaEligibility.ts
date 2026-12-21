// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { llamaContext } from './llamaContext';
import {
  inspectLlamaCudaArtifact,
  isInspectedLlamaArtifact,
  type LlamaArtifactId,
} from './llamaCudaArtifact';
import { llamaLayerSplit } from './llamaCudaSplit';
import { cudaProjectionTarget } from './llamaCudaMatrix';
import type { CudaPoolPolicy } from './llamaCudaPool';
import {
  cudaDispatchOptions,
  cudaGraphsEnabled,
  cudaHostOptions,
  cudaOperationThreshold,
  cudaHostTarget,
  cudaPoolMode,
  llamaExecutionFlags,
  llamaRotationWidths,
  type CudaEnvironment,
} from './llamaCudaRuntime';
import { replayLlamaCudaSlots, type LlamaSlotExecutionRequest } from './llamaCudaSlots';
import {
  resolveLlamaFlash,
  type LlamaFlashSettings,
  type LlamaCachePrecision,
} from './llamaFlashResolution';

export const LLAMA_CUDA_REVISION = '7b923e60af99239b876f33c192b736623ab573cf';

interface Build {
  readonly revision?: string;
  /** Actual host macro, in SM notation. The literal absent means the
   * macro was confirmed absent. CMake requests are insufficient. */
  readonly targets?: 'absent' | readonly number[];
  readonly nativeImage?: boolean;
  readonly graphs?: boolean;
  readonly noVmm?: boolean;
  readonly forceCublas?: boolean;
  readonly flash?: boolean;
  /** Effective GGML_CUDA_FA_*_* macros for the matched K/V pairs. */
  readonly vectorPairs?: Partial<Record<LlamaCachePrecision, boolean>>;
}

interface Device {
  readonly vendor?: string;
  readonly cc?: number;
  readonly smCount?: number;
  /** Opt-in shared memory per block. */
  readonly sharedMemoryBytes?: number;
  readonly vmm?: boolean;
  readonly granularityBytes?: number;
}

interface Runtime {
  /** Successful load of this exact artifact including its tokenizer.
   * No metadata overrides, adapters, auxiliary decoders or cache sharing. */
  readonly loaded?: LlamaArtifactId;
  /** Ordinary dense causal text, standard three input branches, no
   * sampling graph, weight views, scaling tensors or nonstandard fusions. */
  readonly standardDecoder?: boolean;
  readonly split?: 'none' | 'layer' | 'row' | 'tensor';
  readonly physicalDevices?: number;
  readonly cudaBackends?: number;
  readonly streams?: number;
  readonly hostLookup?: boolean;
  /** Actual number of device transformer blocks, excluding the head. */
  readonly deviceLayers?: number;
  /** Partial offload requires local KV and attention on every block,
   * including the CPU prefix, with opportunistic migration disabled. */
  readonly localKv?: boolean;
  readonly localAttention?: boolean;
  readonly opOffload?: boolean;
  readonly deviceHead?: boolean;
  readonly deviceKv?: boolean;
  /** Confirm final FA placement even when forced and thus not probed. */
  readonly deviceAttention?: boolean;
  readonly rotation?: boolean;
}

export interface LlamaCudaEvidence {
  readonly context: LlamaSlotExecutionRequest['context'];
  readonly attention: LlamaFlashSettings;
  readonly device?: Device;
  readonly build?: Build;
  /** Complete effective environment for these switches. */
  readonly environment?: CudaEnvironment;
  readonly runtime?: Runtime;
  /** Equal-layout addresses must either persist or change on every growth. */
  readonly bindings?: 'stable-bindings' | 'relocate-on-growth';
}

type Artifact = ReturnType<typeof inspectLlamaCudaArtifact>;
const absent = (reason: string) => ({ status: 'unknown' as const, reason });
const outside = (reason: string) => ({ status: 'outside-profile' as const, reason });

// Placement and graph-binding evidence are specific to each scheduler.
export function resolveLlamaCudaDevice({
  device,
  build,
  environment: env,
}: Pick<LlamaCudaEvidence, 'device' | 'build' | 'environment'>) {
  if (!device?.vendor) return absent('vendor');
  if (device.vendor !== 'nvidia') return outside('vendor');
  if (!build?.revision) return absent('revision');
  if (build.revision !== LLAMA_CUDA_REVISION) return outside('revision');
  const { cc, smCount, sharedMemoryBytes } = device;
  if (cc === undefined || smCount === undefined || sharedMemoryBytes === undefined)
    return absent('device-limits');
  if (
    !cudaProjectionTarget(cc) ||
    cc < 80 ||
    !Number.isInteger(smCount) ||
    smCount < 1 ||
    smCount > 1024 ||
    !Number.isSafeInteger(sharedMemoryBytes) ||
    sharedMemoryBytes < 49152 ||
    sharedMemoryBytes > 0x7fffffff
  )
    return outside('device-limits');
  if (build.targets === undefined) return absent('compiled-targets');
  const compiled = cudaHostTarget(cc, build.targets);
  if (compiled !== cc) return outside('compiled-target');
  if (build.nativeImage === undefined) return absent('native-image');
  if (build.nativeImage !== true) return outside('native-image');
  if (!env) return absent('environment');
  if (build.forceCublas === undefined) return absent('projection-build');
  const mode = cudaPoolMode(env, build.noVmm, device.vmm);
  if (!mode) return absent('allocator');
  let policy: CudaPoolPolicy;
  if (mode === 'vmm') {
    const granularityBytes = device.granularityBytes;
    if (granularityBytes === undefined) return absent('vmm-granularity');
    if (!Number.isSafeInteger(granularityBytes) || granularityBytes <= 0)
      return outside('vmm-granularity');
    policy = { mode, granularityBytes };
  } else policy = { mode };
  if (build.graphs === undefined && cudaGraphsEnabled(true, cc, env)) return absent('graph-build');
  const enabled = cudaGraphsEnabled(build.graphs === true, cc, env);
  const dispatch = cudaDispatchOptions(env, enabled, build.forceCublas);
  if (!dispatch.mmq) return outside('forced-cublas');
  if (dispatch.managed) return outside('managed-memory');
  if (!dispatch.fusion) return outside('fusion');
  if (dispatch.optimize) return outside('graph-optimization');
  if (!dispatch.scratch) return outside('conversion-scratch');
  if (cudaHostOptions(env).noPinned) return outside('host-buffer');
  return {
    status: 'resolved' as const,
    policy,
    enabled,
    device: { cc, smCount, sharedMemoryBytes, compiled },
    build,
    env,
  };
}

function checkPlacement(
  artifact: Extract<Artifact, { status: 'candidate' }>,
  hostLayers: number,
  runtime?: Runtime,
) {
  const id = runtime?.loaded;
  if (!id) return absent('loaded-artifact');
  for (const key of ['repoId', 'revision', 'filename', 'fileSize'] as const) {
    if (id[key] !== artifact.identity[key]) return absent('artifact-mismatch');
  }
  if (!runtime.split) return absent('split-mode');
  if (runtime.split !== 'none' && runtime.split !== 'layer') return outside('split-mode');
  if (hostLayers) {
    if (runtime.opOffload === undefined) return absent('operation-offload');
    if (runtime.opOffload !== false) return outside('operation-offload');
    if (runtime.deviceKv || runtime.deviceAttention) return outside('placement-conflict');
  }
  const local = hostLayers
    ? (['localKv', 'localAttention'] as const)
    : (['deviceKv', 'deviceAttention'] as const);
  for (const key of ['standardDecoder', 'hostLookup', 'deviceHead', ...local] as const) {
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

/** Eligibility for a specific source-derived execution trace. This
 * decision says nothing about available memory, speed, or other paths
 * that llama.cpp may choose for an excluded setup. */
export function resolveLlamaCudaProfile(artifact: Artifact, evidence: LlamaCudaEvidence) {
  return checkedProfile(artifact, evidence, 0);
}

/** Select the partial profile explicitly. Existing full-device
 * callers never inherit an unverified placement. */
export function resolveLlamaMixedProfile(
  artifact: Artifact,
  evidence: LlamaCudaEvidence,
  gpuLayers: number,
) {
  if (artifact.status !== 'candidate') return artifact;
  if (!isInspectedLlamaArtifact(artifact)) return absent('artifact-mismatch');
  if (!Number.isInteger(gpuLayers) || gpuLayers < 1 || gpuLayers > artifact.model.layers)
    return outside('partial-layer-count');
  return checkedProfile(
    artifact,
    evidence,
    llamaLayerSplit(artifact.model.layers, gpuLayers).hostLayers,
  );
}

function checkedProfile(artifact: Artifact, evidence: LlamaCudaEvidence, hostLayers: number) {
  if (artifact.status !== 'candidate') return artifact;
  if (!isInspectedLlamaArtifact(artifact)) return absent('artifact-mismatch');
  try {
    return resolveProfile(artifact, evidence, hostLayers);
  } catch (error) {
    if (error instanceof RangeError)
      return { status: 'unknown' as const, reason: 'invalid-evidence', detail: error.message };
    throw error;
  }
}

function resolveProfile(
  artifact: Extract<Artifact, { status: 'candidate' }>,
  evidence: LlamaCudaEvidence,
  hostLayers: number,
) {
  const { model } = artifact;
  // Read each effective setting once. The resolved request must use
  // the same context and probe flags that passed these checks.
  const source = { ...evidence };
  if (!source.context || !source.attention) return absent('context-settings');
  const context = { ...source.context };
  const attention = { ...source.attention };
  const runtime = source.runtime ? { ...source.runtime } : undefined;
  const buildSettings = source.build ? { ...source.build } : undefined;
  if (buildSettings?.vectorPairs) buildSettings.vectorPairs = { ...buildSettings.vectorPairs };
  evidence = {
    ...source,
    context,
    attention,
    runtime,
    build: buildSettings,
    device: source.device ? { ...source.device } : undefined,
    environment: source.environment ? { ...source.environment } : undefined,
  };

  const resolved = llamaContext({ ...context, trainingContext: model.maxContext });
  if (!resolved || resolved.batchTokens < 2) return outside('context');
  if (runtime?.split === 'tensor') return outside('split-mode');
  const fa = resolveLlamaFlash(
    attention,
    resolved.unified,
    evidence.environment,
    model.headDim,
    model.headDim,
  );
  if (fa.status !== 'ok') {
    if (
      fa.status === 'missing-fa' ||
      fa.status === 'missing-rows' ||
      fa.status === 'missing-environment'
    )
      return absent(fa.status);
    if (fa.status === 'fa-failure' || fa.status === 'row-failure')
      return { status: 'probe-failed', reason: fa.status } as const;
    return { status: 'incompatible', reason: fa.status } as const;
  }
  if (fa.empty) return absent('empty-probe');
  if (!fa.flash) return outside('flash-disabled');
  if (attention.key !== attention.value) return outside('mixed-cache');
  if (hostLayers && (resolved.slots !== 1 || resolved.microbatchTokens > 512 || fa.indexed))
    return outside('mixed-context');
  const placement = checkPlacement(artifact, hostLayers, runtime);
  if (placement) return placement;
  const profile = resolveLlamaCudaDevice(evidence);
  if (profile.status !== 'resolved') return profile;
  const { env, build, enabled, device, policy } = profile;
  const { bindings } = evidence;
  if (enabled && bindings !== 'stable-bindings' && bindings !== 'relocate-on-growth')
    return absent('graph-bindings');
  const graphs = enabled && bindings ? bindings : ('disabled' as const);
  // GET_ROWS has batch zero. A nonpositive threshold permits an
  // eligible embedding lookup to leave the CPU even under full layer
  // offload. The fixed graph requires an unambiguous host lookup.
  if (runtime?.opOffload !== false && cudaOperationThreshold(env) <= 0)
    return runtime?.opOffload === true ? outside('embedding-offload') : absent('operation-offload');
  if (hostLayers && graphs !== 'disabled') return outside('mixed-graphs');
  const precision = attention.key;
  const deviceAttention = hostLayers < model.layers;
  const quantPair = deviceAttention ? build.vectorPairs?.[precision] : false;
  if (deviceAttention) {
    if (build.flash === false || build.vectorPairs?.fp16 === false)
      return outside('attention-build');
    if (build.flash === undefined || build.vectorPairs?.fp16 === undefined)
      return absent('attention-build');
  }
  if (typeof quantPair !== 'boolean') return absent('vector-pair');
  const quantized = precision !== 'fp16';
  if (quantized && runtime?.rotation === undefined) return absent('model-rotation');
  const rotation = llamaRotationWidths(
    model.headDim,
    model.headDim,
    quantized,
    quantized,
    runtime?.rotation === true,
    env,
  );
  if (quantized && (!rotation.key || !rotation.value)) return outside('rotation-disabled');
  // Three split-only HC checks still touch the reserve graph in an
  // ordinary dense context. They allocate no decoder backing.
  const probes = 3 + Number(fa.faChecked) + Number(fa.rowChecked);
  const request = {
    context,
    hostLayers,
    precision,
    device,
    graphs,
    quantPair,
    indexed: fa.indexed,
    frameworkReuse: llamaExecutionFlags(env).reuse,
  };
  return { status: 'resolved' as const, model, request, policy, probes, rotation, fa };
}

export interface LlamaCudaWorkload extends Pick<LlamaSlotExecutionRequest, 'calls' | 'warmup'> {
  readonly clock?: LlamaSlotExecutionRequest['clock'] | 'no-expiry';
  /** Return undefined if this kernel's occupancy has not been established. */
  readonly occupancy?: (
    ...args: Parameters<LlamaSlotExecutionRequest['activeBlocksPerSm']>
  ) => number | undefined;
}

/** Preserve a successful eligibility decision on a subsequent simulated
 * OOM. Missing occupancy or timing never yields a partial memory claim. */
export function evaluateLlamaCudaSlots(
  artifact: Artifact,
  evidence: LlamaCudaEvidence,
  work: LlamaCudaWorkload,
  budgetBytes?: number,
) {
  const profile = resolveLlamaCudaProfile(artifact, evidence);
  if (profile.status !== 'resolved') return profile;
  return replayResolvedLlamaSlots(profile, work, budgetBytes);
}

export function replayResolvedLlamaSlots(
  profile: Extract<ReturnType<typeof resolveLlamaCudaProfile>, { status: 'resolved' }>,
  work: LlamaCudaWorkload,
  budgetBytes?: number,
) {
  const { request, policy, model } = profile;
  const { occupancy, calls, warmup } = work;
  if (!occupancy && request.hostLayers !== model.layers) return absent('occupancy');
  if (request.graphs !== 'disabled' && work.clock === undefined) return absent('graph-timing');
  const clock = work.clock === 'no-expiry' ? undefined : work.clock;
  if (clock?.probesUs && clock.probesUs.length !== profile.probes) return absent('probe-times');
  const missing = new Error('Missing occupancy');
  try {
    const trace = replayLlamaCudaSlots(
      model,
      {
        ...request,
        calls,
        warmup,
        clock,
        activeBlocksPerSm: (s, i) => {
          const blocks = occupancy?.(s, i);
          if (blocks === undefined) throw missing;
          return blocks;
        },
      },
      policy,
      budgetBytes,
    );
    if (trace.counterfactual) return outside('occupancy-conflict');
    return { status: 'replayed' as const, trace, profile };
  } catch (error) {
    if (error === missing) return absent('occupancy');
    if (error instanceof RangeError)
      return { status: 'outside-profile' as const, reason: 'execution', detail: error.message };
    throw error;
  }
}
