// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { GIB } from './residentMemory';

interface WorkspaceInputs {
  readonly layers: number;
  readonly hiddenDim: number;
  readonly contextLength: number;
  readonly batchSize: number;
  readonly executors: number;
  readonly baseBytes: number;
  readonly serving: boolean;
}

/** Inherited workspace estimate, not an observed peak. The scratch model assumes
 * a bounded prefill chunk, two 4-byte buffers and 32% concurrent residency. */
export function estimateWorkspaceBytes(input: WorkspaceInputs): number {
  const chunk = Math.min(input.contextLength, 8192);
  const batch = Math.min(input.batchSize, 16);
  const contexts = input.baseBytes * Math.min(4, input.executors);
  const scratch = batch * chunk * input.hiddenDim * 8 * 0.32;
  const layerBuffers = input.layers * (input.serving ? 0.012 : 0.008) * GIB;
  return Math.round(contexts + scratch + layerBuffers);
}
