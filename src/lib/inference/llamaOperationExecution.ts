// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { cudaLaunchEvents } from './llamaCudaExecution';
import { replayCudaPool, type CudaPoolPolicy } from './llamaCudaPool';
import {
  cudaDispatchOptions,
  cudaGraphsEnabled,
  cudaPoolMode,
  type CudaEnvironment,
} from './llamaCudaRuntime';
import { cudaProjectionTarget } from './llamaCudaMatrix';
import type { CpuDispatch } from './llamaCpu';
import { type CpuKernel, usesCpuTiles } from './llamaCpuKernel';
import {
  type LlamaOperationShape,
  type Placement,
  traceLlamaOperations,
} from './llamaOperationGraph';
import { cudaOperationSplits } from './llamaOperationSplits';
import { operationWork, operationCpuWork } from './llamaOperationWork';
import { operationCudaWork, type OperationDevice } from './llamaOperationCuda';

export interface OperationExecutionSettings {
  readonly device: OperationDevice;
  /** One entry per stage. Null only where no CUDA attention runs. */
  readonly activeBlocksPerSm: readonly (number | null)[];
  readonly cpu: Omit<CpuDispatch, 'kernel'>;
  readonly graphs: boolean;
  readonly forceCublas: boolean;
  readonly pool: CudaPoolPolicy;
  /** Constant budget net of all non-pool device allocations. */
  readonly poolCapacityBytes?: number;
}

export function planOperationExecution(
  plan: Placement,
  env: CudaEnvironment,
  kernel: CpuKernel,
  shapes: readonly LlamaOperationShape[],
  settings: OperationExecutionSettings,
  capture = false,
) {
  const samples = settings?.activeBlocksPerSm;
  if (!Array.isArray(shapes) || !shapes.length || !settings || !Array.isArray(samples)) return null;
  const { graphs, forceCublas, poolCapacityBytes } = settings;
  const device = { ...settings.device },
    pool = { ...settings.pool },
    cpu = { ...settings.cpu, kernel };
  const phases = Array.from(shapes, (s: LlamaOperationShape) => ({ ...s }));
  const active = [...samples],
    first = phases[0];
  if (
    !first.reserve ||
    graphs !== capture ||
    forceCublas !== false ||
    cpu.blas !== false ||
    ![cpu.batchThreads, cpu.decodeThreads].every((n) => Number.isInteger(n) && n > 0 && n <= 512) ||
    (usesCpuTiles(kernel) ? typeof cpu.tiled !== 'boolean' : cpu.tiled !== undefined) ||
    (pool.mode !== 'legacy' && pool.mode !== 'vmm') ||
    (poolCapacityBytes !== undefined &&
      (!Number.isSafeInteger(poolCapacityBytes) || poolCapacityBytes < 0)) ||
    active.length !== phases.length ||
    active.some((n) => n !== null && (!Number.isInteger(n) || n < 1 || n > 32)) ||
    !cudaProjectionTarget(device.cc) ||
    device.cc < 80 ||
    device.compiled !== device.cc ||
    !Number.isInteger(device.smCount) ||
    device.smCount < 1 ||
    device.smCount > 1024 ||
    !Number.isInteger(device.sharedMemoryBytes) ||
    device.sharedMemoryBytes < 49152 ||
    device.sharedMemoryBytes > 0x7fffffff ||
    device.flash !== true ||
    typeof device.quantPair !== 'boolean' ||
    (!device.quantPair && first.precision !== 'fp16') ||
    plan.model.hiddenDim > 16384 ||
    plan.model.intermediateSize % 128
  )
    return null;
  try {
    if (!cudaDispatchOptions(env, graphs, forceCublas).eligible || cudaPoolMode(env) === 'debug')
      return null;
    if (capture && !cudaGraphsEnabled(true, device.cc, env)) return null;
    const occupancy = new Map<string, number>();
    function forecast(i: number, worker: number) {
      const shape = phases[i];
      if (
        shape.capacity !== first.capacity ||
        shape.precision !== first.precision ||
        shape.tokens > 512 ||
        (shape.reserve && !shape.outputs) ||
        shape.streams !== 1 ||
        shape.groups !== 1 ||
        shape.rows !== 0
      )
        throw new RangeError('Unsupported operation sequence');
      const { operations } = traceLlamaOperations(plan, shape);
      const work = operationWork(plan, shape, operations);
      const host = operationCpuWork(plan, shape, work, cpu, worker);
      const cuda = operationCudaWork(plan, shape, work, device, active[i], occupancy);
      return { cpu: host, ...cuda, ...(capture ? { heads: cudaOperationSplits(operations) } : {}) };
    }
    return { device, phases, pool, poolCapacityBytes, forecast };
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}

/** One stream, dense single slot, direct launches, ordinary contiguous
 * weights. Prospective reservation plans do no work. Only completed
 * steps are returned. A failed stage can have partially executed its
 * splits. No resident model, graph or driver memory is included.
 * counterfactual marks known conflicts with SM86/89 attention resource
 * limits, including a failed stage. A false flag does not establish
 * occupancy or successful hardware execution. */
export function executeLlamaOperations(
  plan: Placement,
  env: CudaEnvironment,
  kernel: CpuKernel,
  shapes: readonly LlamaOperationShape[],
  settings: OperationExecutionSettings,
) {
  const prepared = planOperationExecution(plan, env, kernel, shapes, settings);
  if (!prepared) return null;
  const { phases, pool, poolCapacityBytes, forecast } = prepared;
  try {
    let counterfactual = false;
    let worker = 0,
      poolPeakBytes = 0,
      poolRetainedBytes = 0;
    const steps: (ReturnType<typeof forecast> & {
      poolPeakBytes: number;
      poolRetainedBytes: number;
    })[] = [];
    function* events() {
      for (let i = 0; i < phases.length; i++) {
        const stage = forecast(i, worker);
        counterfactual ||= stage.occupancyConflict;
        for (const launch of stage.launches) yield* cudaLaunchEvents(launch, { stream: 0 });
        worker = stage.cpu.retainedBytes;
        steps.push({ ...stage, poolPeakBytes, poolRetainedBytes });
      }
    }
    const result = replayCudaPool(pool, events(), poolCapacityBytes, (event) => {
      poolPeakBytes = event.devicePeakBytes;
      poolRetainedBytes = event.deviceBytes;
    });
    return {
      steps,
      counterfactual,
      pool: result,
      failedStage: result.status === 'ok' ? null : steps.length,
    };
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}
