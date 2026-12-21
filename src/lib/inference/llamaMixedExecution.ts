// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { llamaContext } from './llamaContext';
import { cpuExecutionProfile, llamaCpuStage, type CpuDispatch } from './llamaCpu';
import { inspectLlamaCudaLayout } from './llamaCudaArtifact';
import {
  replayResolvedLlamaSlots,
  resolveLlamaMixedProfile,
  type LlamaCudaEvidence,
  type LlamaCudaWorkload,
} from './llamaCudaEligibility';
import { llamaSplitCopies } from './llamaCudaSplit';
import type { LlamaLoadFile } from './llamaDirectory';
import { llamaSplitCache, planLlamaSplitLoad, type LlamaSplitLoader } from './llamaMixedStorage';
import { llamaOutputBuffers } from './llamaOutput';

export interface LlamaMixedSettings {
  /** Resolved NGL value. One means the head alone. */
  readonly gpuLayers: number;
  readonly loader: LlamaSplitLoader;
  /** Use the effective CPU weight kernel selected by the loader. */
  readonly cpu: Omit<CpuDispatch, 'kernel'>;
}

const outside = (reason: string) => ({ status: 'outside-profile' as const, reason });

/** One slot, one CPU split followed by one CUDA split. Ordinary dense
 * llama.cpp 7b923e60 with local Flash Attention, direct CUDA execution
 * and no automatic op offload. Weights must be successfully loaded
 * without overrides. Reports logical components and explicit buffers.
 * Excludes allocator metadata, RSS, OS cache, runtime/driver allocations
 * and other process memory. Never use as a capacity search predicate. */
export function evaluateLlamaMixedOffload(
  file: LlamaLoadFile,
  evidence: LlamaCudaEvidence,
  settings: LlamaMixedSettings,
  work: LlamaCudaWorkload,
) {
  const inspected = inspectLlamaCudaLayout(file);
  if (inspected.status !== 'candidate') return inspected;
  const { directory, artifact } = inspected;
  const { gpuLayers, loader: storage, cpu: threads } = settings;
  if (gpuLayers === undefined) return { status: 'unknown', reason: 'layer-count' } as const;
  const profile = resolveLlamaMixedProfile(artifact, evidence, gpuLayers);
  if (profile.status !== 'resolved') return profile;
  const { request, model } = profile;
  const { precision, hostLayers } = request;
  const context = llamaContext({ ...request.context, trainingContext: model.maxContext });
  if (!context || context.slots !== 1) return outside('mixed-context');
  const output = llamaOutputBuffers(model.vocabSize, context);
  if (!output) return outside('host-output');
  const cpu = { ...threads };
  const loader = { ...storage };
  if (
    !loader.upload ||
    [
      loader.kernel,
      loader.noHost,
      loader.repack,
      cpu.batchThreads,
      cpu.decodeThreads,
      cpu.blas,
    ].some((v) => v === undefined)
  )
    return { status: 'unknown', reason: 'host-configuration' } as const;
  loader.upload = { ...loader.upload };
  const avx = loader.kernel === 'avx2-repack' || loader.kernel === 'avx512-repack';
  if (avx && cpu.tiled === undefined) return { status: 'unknown', reason: 'cpu-tiling' } as const;
  if (avx ? typeof cpu.tiled !== 'boolean' : cpu.tiled !== undefined) return outside('cpu-tiling');
  if (cpu.blas !== false) return outside('cpu-backend');
  if (loader.upload.mode === 'none' && loader.upload.setup === 'pinning-disabled')
    return outside('host-buffer');
  try {
    const load = planLlamaSplitLoad(directory, gpuLayers, loader);
    const { weights, allocatedHostBytes } = load;
    const cache = llamaSplitCache(model, gpuLayers, context.totalCells, precision);
    // CUDA_Host preference can suppress CPU_REPACK. Preserve the
    // caller's separate evidence about the tiled kernel in that case.
    const dispatch: CpuDispatch =
      avx && weights.kernel === 'avx-tiled'
        ? { ...cpu, kernel: cpu.tiled ? 'avx-tiled' : 'plain', tiled: undefined }
        : { ...cpu, kernel: weights.kernel };
    const prefix = cpuExecutionProfile(
      model,
      { gguf: directory.gguf },
      precision,
      hostLayers,
      false,
    );
    if (!prefix || !llamaCpuStage(prefix, 1, 1, dispatch)) return outside('cpu-workspace');
    const run = replayResolvedLlamaSlots(profile, work);
    if (run.status !== 'replayed') return run;
    const { trace } = run;
    if (trace.status !== 'ok') return { status: 'stopped', reason: trace.status, trace } as const;

    // llama-context.cpp. Batch indices and logits precede scheduler
    // setup. Full vocabulary IDs arrive after PP/TG/PP. The CPU work
    // buffer survives KV clears, shorter prompt tails and decode.
    const hostBase =
      allocatedHostBytes + cache.hostBytes + output.hostOutputBytes + output.hostIdBytes;
    const deviceBase = weights.deviceBytes + cache.deviceBytes;
    let retainedWorkerBytes = 0;
    let contextHostBytes = 0;
    const stages = trace.phases.map((p, index) => {
      const reserve = p.phase === 'reserve';
      const { tokens, outputs } = p.shape;
      const copies = llamaSplitCopies(model, gpuLayers, p.shape, reserve);
      const cpuStage = reserve ? null : llamaCpuStage(prefix, tokens, outputs, dispatch);
      if (!reserve && !cpuStage) throw new RangeError('Unsupported CPU split');
      retainedWorkerBytes = Math.max(retainedWorkerBytes, cpuStage?.workerBytes ?? 0);
      const pendingIds = index < 2 ? 4 * model.vocabSize : 0;
      const hostBufferBytes = hostBase - pendingIds + p.hostBytes + retainedWorkerBytes;
      contextHostBytes = Math.max(contextHostBytes, hostBufferBytes);
      return {
        phase: p.phase,
        call: p.call,
        tokens,
        outputs,
        copies,
        cpuStage,
        retainedWorkerBytes,
        hostGraphBytes: p.hostBytes,
        deviceGraphBytes: p.graphBytes,
        poolBytes: p.poolBytes,
        hostBufferBytes,
        deviceRetainedBytes: deviceBase + p.graphBytes + p.poolBytes,
      };
    });
    // The pool can temporarily grow beyond its end-of-stage value.
    // trace.peakBytes already pairs it with the graph live at that time.
    const devicePeakBytes = deviceBase + trace.peakBytes;
    const hostPeakBufferBytes = Math.max(load.peakHostBufferBytes, contextHostBytes);
    if (!Number.isSafeInteger(hostPeakBufferBytes + load.aliasesBytes + devicePeakBytes))
      throw new RangeError('Inexact mixed allocation size');
    return {
      status: 'replayed',
      evidence: 'conditional',
      profile,
      load,
      cache,
      output,
      dispatch,
      stages,
      pool: trace.pool,
      eventCount: trace.eventCount,
      contextHostBytes,
      hostPeakBufferBytes,
      devicePeakBytes,
    } as const;
  } catch (error) {
    if (error instanceof RangeError)
      return { ...outside('mixed-execution'), detail: error.message };
    throw error;
  }
}
