// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

/** A board total cannot be passed to a solver that expects one addressable device. */
export function boardIssue(gpu: {
  readonly shortName: string;
  readonly gpusPerBoard?: number;
  readonly vramGB: number;
}): string | null {
  const n = gpu.gpusPerBoard ?? 1;
  return n > 1
    ? `${gpu.shortName} has ${n} separate GPUs with ${gpu.vramGB / n} GB each. Select the individual GPUs to estimate a layer split.`
    : null;
}

// A chosen file fixes the stored quantization. A different recipe needs
// its own artifact, even if the two files are in the same repository.
export function ggufIssue(
  model: { readonly gguf?: { readonly quantId: string }; readonly maxContext: number },
  runtime: string,
  quant: string,
  batch: number,
  context: number,
  inference = true,
): string | null {
  if (!model.gguf) return null;
  if (!inference || runtime !== 'llamacpp' || batch !== 1)
    return 'Use llama.cpp inference with one sequence for this GGUF file.';
  if (quant !== model.gguf.quantId)
    return `This GGUF contains ${model.gguf.quantId.toUpperCase()} weights. Import another file to change quantization.`;
  if (context > model.maxContext)
    return `This GGUF declares a maximum of ${model.maxContext} tokens. Reduce the context to use this estimate.`;
  return null;
}

interface RuntimeFormats {
  readonly shortLabel: string;
  readonly supportedQuantFamilies: readonly string[];
  readonly supportedKvPrecisions: readonly string[];
}

interface RequestedFormat {
  readonly id: string;
  readonly shortLabel: string;
  readonly quantFamily: string;
}

/** A memory estimate can be computed for a format the runtime cannot launch.
 * Validate against the same capability data for manual and optimized recipes. */
export function formatIssue(
  engine: RuntimeFormats,
  format: RequestedFormat,
  kv: string | undefined,
  nativeId?: string,
): string | null {
  const supported = engine.supportedQuantFamilies;
  const acceptsWeights =
    format.id === 'native'
      ? nativeId === 'native' && supported.includes(format.quantFamily)
      : supported.includes(format.quantFamily);
  if (!acceptsWeights) {
    return `${engine.shortLabel} has no supported launch configuration for ${format.shortLabel} weights on this model.`;
  }
  if (kv && !engine.supportedKvPrecisions.includes(kv)) {
    return `${engine.shortLabel} has no supported launch configuration for ${kv.toUpperCase()} KV cache.`;
  }
  return null;
}

export function unavailableCommand(reason: string) {
  return { label: 'Unsupported configuration', command: '# ' + reason.replace(/[\r\n]+/g, ' ') };
}

// Upstream llama.cpp's offload_kqv enables GPU execution on each layer's
// device. It does not select a token boundary or a separate host paging tier.
export const HYPOTHETICAL_KV_SPLIT =
  'This 32K GPU and host cache split is hypothetical. No matching llama.cpp launch option is verified.';

// A general CPU swap or layer split does not guarantee independent placement
// of a table. Only count a reduction for adapters that model that path.
export function placementIssue(
  engine: {
    readonly shortLabel: string;
    readonly supportsCpuLayerOffload: boolean;
    readonly supportsTablePlacement: boolean;
  },
  tableOffload: boolean,
  layerOffload: boolean,
): string | null {
  const target =
    tableOffload && !engine.supportsTablePlacement
      ? 'sparse table'
      : layerOffload && !engine.supportsCpuLayerOffload
        ? 'layer'
        : null;
  if (!target) return null;
  return `The ${engine.shortLabel} command cannot request this ${target} placement. Keep the weights on the GPU or choose a different runtime.`;
}

export function modelIssue(engineId: string, isMoE: boolean): string | null {
  if (engineId === 'strata' && !isMoE) {
    return 'This Strata setup requires routed experts. Choose a runtime that supports dense models.';
  }
  return null;
}

/** Check native precision on the devices actually running the workload. A
 * software fallback has no verified performance or launch profile here. */
export function precisionIssue(
  devices: { supportsFp8: boolean; supportsNvfp4: boolean; supportsMxfp4: boolean },
  weights: string,
  kv?: string,
  native?: string,
) {
  if (weights === 'nvfp4' && !devices.supportsNvfp4)
    return 'NVFP4 needs native support on every participating GPU. Choose another weight format.';
  if ((weights === 'fp8' || kv === 'fp8') && !devices.supportsFp8)
    return 'FP8 support is unverified on this device selection. Choose another weight or cache format.';
  if (weights === 'mxfp4' && !devices.supportsMxfp4 && native !== 'mxfp4')
    return 'Choose an MXFP4 checkpoint or a device with native MXFP4 support.';
  return null;
}
