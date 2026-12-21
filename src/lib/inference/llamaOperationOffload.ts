// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  projectOperationBindings,
  type OperationBindingPolicy,
  type OperationWorkspaceGrowth,
} from './llamaOperationBindings';
import { replayOperationArenas } from './llamaOperationReplay';
import type { LlamaArenaEvent } from './llamaOperationArena';
import type { CudaKvBuild } from './llamaCudaKv';
import { inspectLlamaCudaLayout } from './llamaCudaArtifact';
import type { LlamaLoadFile } from './llamaDirectory';
import { probeLlamaOperations, type LlamaOperationProbe } from './llamaOperationProbe';
import { llamaLayerSplit } from './llamaCudaSplit';
import {
  cudaOperationThreshold,
  llamaExecutionFlags,
  type CudaEnvironment,
} from './llamaCudaRuntime';
import { traceLlamaOperations, type LlamaOperationShape } from './llamaOperationGraph';
import { executeLlamaOperations, type OperationExecutionSettings } from './llamaOperationExecution';
import {
  replayOperationResidency,
  type OperationResidencySettings,
} from './llamaOperationResidency';
import { planLlamaWeightStorage, type LlamaWeightPolicy } from './llamaWeightStorage';

export interface LlamaOperationSettings extends Pick<
  LlamaWeightPolicy,
  'gpuLayers' | 'noHost' | 'kernel' | 'repack'
> {
  readonly opOffload: boolean;
  readonly env: CudaEnvironment;
}

/** Conditional split diagnostic at 7b923e60. One selected discrete CUDA
 * backend, local KV writes, enabled model
 * rotations and three-branch text. Probe admission and submitted
 * shapes are separate. A trace assumes FA and all modeled operations
 * are supported on both backends. Its copy peak excludes outputs,
 * retained graph backing, weights at rest, and transient workspaces. */
export function prepareLlamaOffload(file: LlamaLoadFile, settings: LlamaOperationSettings) {
  const layout = inspectLlamaCudaLayout(file);
  if (layout.status !== 'candidate') return layout;
  const {
    directory,
    artifact: { model },
  } = layout;
  const { gpuLayers, noHost, kernel, repack, opOffload, env } = settings;
  const outside = (reason: string) => ({ status: 'outside-profile' as const, reason });
  if (!env || [gpuLayers, noHost, kernel, repack, opOffload].some((value) => value === undefined))
    return { status: 'unknown', reason: 'operation-settings' } as const;
  if (typeof env !== 'object' || Array.isArray(env) || typeof opOffload !== 'boolean')
    return outside('operation-settings');
  const { headDim, hiddenDim, intermediateSize, numHeads, numKvHeads } = model;
  if (
    headDim !== 128 ||
    hiddenDim !== numHeads * headDim ||
    numHeads <= numKvHeads ||
    numHeads % numKvHeads !== 0 ||
    hiddenDim % 512 ||
    intermediateSize % 512 ||
    !directory.byName.has('rope_freqs.weight') ||
    directory.tied ||
    !directory.cudaLookup ||
    [...directory.byName.values()].some((t) =>
      t.dimensions.length > 1 ? ![12, 14].includes(t.type) : t.type !== 0,
    )
  )
    return outside('operation-layout');
  try {
    const { hostLayers, gpuHead } = llamaLayerSplit(model.layers, gpuLayers);
    if (!gpuHead) return outside('operation-head');
    const environment = { ...env };
    const threshold = opOffload ? cudaOperationThreshold(environment) : Infinity;
    if (threshold <= 0) return outside('embedding-offload');
    const { rotation } = llamaExecutionFlags(environment);
    const { tensors, kernel: effectiveKernel } = planLlamaWeightStorage(directory, {
      devices: 'cuda',
      gpuLayers,
      noHost,
      kernel,
      repack,
      mode: 'mmap',
    });
    const weights = new Map(tensors.map((t) => [t.name, t]));
    const plan = {
      model,
      hostLayers,
      weights,
      threshold,
      rotation,
      rowsDisabled: environment.LLAMA_KV_ROWS_DISABLE !== undefined,
    };

    return {
      status: 'candidate' as const,
      artifact: layout.artifact,
      rotation,
      hostLayers,
      probe: (request: LlamaOperationProbe) => probeLlamaOperations(plan, { ...request }),
      execute: (shapes: readonly LlamaOperationShape[], options: OperationExecutionSettings) =>
        executeLlamaOperations(plan, environment, effectiveKernel, shapes, options),
      residency: (shapes: readonly LlamaOperationShape[], options: OperationResidencySettings) =>
        replayOperationResidency(
          plan,
          environment,
          directory,
          { gpuLayers, noHost, kernel, repack },
          shapes,
          options,
        ),
      bindings: (
        shapes: readonly LlamaOperationShape[],
        build: CudaKvBuild,
        policy: OperationBindingPolicy,
        growth?: readonly OperationWorkspaceGrowth[],
      ) => projectOperationBindings(plan, environment, shapes, build, policy, growth),
      arenas: (
        shapes: readonly LlamaOperationShape[],
        build: CudaKvBuild,
        budgets?: readonly number[],
        observer?: (index: number, event: LlamaArenaEvent) => void,
      ) => replayOperationArenas(plan, environment, shapes, build, budgets, observer),
      trace: (shape: LlamaOperationShape) => traceLlamaOperations(plan, { ...shape }),
    };
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return outside('operation-settings');
  }
}
