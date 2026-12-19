// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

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
