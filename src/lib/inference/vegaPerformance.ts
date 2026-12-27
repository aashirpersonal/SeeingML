// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { GpuPreset } from '../data/hardwareCatalog';
import type { ModelPreset } from '../data/llmModels';

interface VegaDecodeInput {
  gpu: Pick<GpuPreset, 'vendor' | 'arch' | 'computeCapability'>;
  model: Pick<ModelPreset, 'isMoE' | 'numExperts' | 'expertsPerTok'>;
  engineId: string;
  backend: string;
  bpw: number;
  batchSize: number;
}

/**
 * Per-card resident llama.cpp decode on Vega 20. The caller excludes
 * speculative, offloaded and user-calibrated paths. Return undefined to
 * preserve the existing hardware calibration outside the measured range.
 *
 * MI50/MI60 tg128 data: ggml-org/llama.cpp discussion 15021, portegi.es
 * MI50 ROCm benchmarks, r/LocalLLaMA threads 1ljnoj7 and 1mxgis3.
 */
export function vegaDecodeCalibration({
  gpu,
  model,
  engineId,
  backend,
  bpw,
  batchSize,
}: VegaDecodeInput) {
  if (
    gpu.vendor !== 'amd' ||
    gpu.arch !== 'vega' ||
    gpu.computeCapability !== 'gfx906' ||
    engineId !== 'llamacpp' ||
    (backend !== 'rocm' && backend !== 'vulkan') ||
    batchSize !== 1 ||
    !Number.isFinite(bpw) ||
    bpw < 2.5 ||
    bpw > 9
  )
    return undefined;

  // Regressing token time per layer against Q4 weight bytes per layer
  // gives 46% of peak plus 0.117 ms/layer, including the 0.016 ms base.
  // Q8_0 sustains ~55%. The IQ2_M anchor includes a separate unpack
  // penalty already charged by both engines (0.21 * 0.76–0.80 ≈ 0.16).
  const streamFraction =
    bpw < 4.5
      ? 0.21 + (0.46 - 0.21) * Math.max(0, (bpw - 2.7) / (4.5 - 2.7))
      : 0.46 + (0.55 - 0.46) * Math.min(1, (bpw - 4.5) / (8.5 - 4.5));

  // The MI60 8-of-128 run leaves ~0.08 ms/layer beyond the dense
  // term and the existing 0.026 ms router cost. Narrow, provisional fit.
  const highFanout =
    model.isMoE && (model.numExperts ?? 0) >= 128 && (model.expertsPerTok ?? 0) >= 8;
  return {
    // Both callers already include the generic 78% stream efficiency.
    bwEfficiencyScale: streamFraction / 0.78,
    extraPerLayerOhMs: 0.1 + (highFanout ? 0.08 : 0),
  };
}
