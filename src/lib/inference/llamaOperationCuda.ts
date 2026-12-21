// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { cudaAttentionLaunch } from './llamaCudaAttention';
import { cudaQuantProjection, type CudaQuantInput, type CudaQuantLaunch } from './llamaCudaMatrix';
import { isRotation, type OperationWork } from './llamaOperationWork';
import type { Placement, LlamaOperationShape } from './llamaOperationGraph';
import type { CudaKvBuild } from './llamaCudaKv';

export type OperationDevice = CudaKvBuild & Pick<CudaQuantInput, 'smCount' | 'sharedMemoryBytes'>;
interface OperationLaunch {
  split: number;
  layer: number;
  role: string;
  /** Activation rows of the projection or FA query. For FWHT,
   * the token count before splitting each token into rotation groups. */
  rows: number;
  path: CudaQuantLaunch['path'] | 'fwht' | 'mma' | 'vec';
  scratchHit: boolean;
  fusion: boolean;
  buffers: readonly number[];
}

// ggml-cuda.cu:2803–2807,2973. Only nonempty nodes enter dispatch.
// Each split loses its conversion scratch on return. A foreign
// projection starts a new split, even after other CUDA operations.
export function operationCudaWork(
  { model, hostLayers }: Placement,
  shape: LlamaOperationShape,
  work: OperationWork[],
  device: OperationDevice,
  active: number | null,
  occupancy: Map<string, number>,
) {
  const launches: OperationLaunch[] = [];
  let attention: ReturnType<typeof cudaAttentionLaunch> | undefined;
  let occupancyConflict = false;
  if (shape.reserve) return { launches, occupancyConflict };
  for (let i = 0; i < work.length; i++) {
    const { layer, role, rows, split, device: onGpu, matrix } = work[i];
    if (!onGpu || !rows) continue;
    const base = { layer, role, rows, split, scratchHit: false, fusion: false };
    if (isRotation(role)) {
      launches.push({ ...base, path: 'fwht', buffers: [] });
    } else if (role === 'fa') {
      if (!active) throw new RangeError('Missing attention occupancy');
      if (!attention) {
        attention = cudaAttentionLaunch({
          ...device,
          headDim: 128,
          numHeads: model.numHeads,
          numKvHeads: model.numKvHeads,
          precision: shape.precision,
          rows,
          cells: shape.span,
          activeBlocksPerSm: active,
        });
        const { kernel, ncols1, ncols2 } = attention;
        const tile = [kernel, ncols1, ncols2].join('/');
        if (occupancy.has(tile) && occupancy.get(tile) !== active)
          throw new RangeError('Inconsistent tile occupancy');
        occupancy.set(tile, active);
        // NVIDIA Ada tuning guide 1.4.2.2. A 100 KiB SM reserves
        // 1 KiB per block. This is a necessary bound only. Preserve
        // counterfactual occupancy inputs for host-only controls.
        if (device.cc === 89) {
          // D128, fattn-mma-f16.cuh:74–77,2093–2122. Wider tiles
          // halve the stage footprint. Vector blocks use four warps.
          const dynamic = ncols1 * ncols2 === 8 ? 65536 + 272 * ncols1 : 32768 + 144 * ncols1;
          occupancyConflict = kernel === 'mma' ? (dynamic + 1024) * active > 102400 : active > 12;
        }
      }
      launches.push({ ...base, path: attention.kernel, buffers: attention.buffers });
    } else if (matrix) {
      const gateEligible =
        role === 'gate' &&
        work[i + 1]?.split === split &&
        work[i + 2]?.split === split &&
        work[i + 1]?.role === 'up' &&
        work[i + 2]?.role === 'glu' &&
        work[i + 1]?.matrix?.ggmlType === matrix.ggmlType;
      const converted = layer >= hostLayers && rows <= 8 && role !== 'o' && role !== 'down';
      const { path, buffers, fusion, scratchHit } = cudaQuantProjection(
        { ...device, ...matrix, rows, gateEligible },
        converted,
      );
      launches.push({ ...base, path, buffers, fusion, scratchHit });
      if (fusion) i++;
    }
  }
  return { launches, occupancyConflict };
}
