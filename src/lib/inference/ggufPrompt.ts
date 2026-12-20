// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { ggmlQuantBytesPerElement } from './ggufReader';

export const GGUF_PROJECTIONS = [
  'attn_q',
  'attn_k',
  'attn_v',
  'attn_output',
  'ffn_gate',
  'ffn_up',
  'ffn_down',
] as const;

// ggml-org/llama.cpp 7b923e60. These are GGML tensor types in directory lookup
// order, distinct from the GGUF file recipe. Keep no tensor names or data.
export interface GgufMatrices {
  readonly blocks: readonly (readonly number[])[];
  readonly output: number;
}

export function ggufMatrixTypes(
  tensors: ReadonlyMap<string, { readonly type: number }>,
  layers: number,
): GgufMatrices {
  return {
    blocks: Array.from({ length: layers }, (_, i) =>
      GGUF_PROJECTIONS.map((name) => tensors.get('blk.' + i + '.' + name + '.weight')?.type ?? -1),
    ),
    output: (tensors.get('output.weight') ?? tensors.get('token_embd.weight'))?.type ?? -1,
  };
}

export interface GgufPrompt {
  readonly architecture: 'llama' | 'qwen2' | 'qwen3';
  /** Matrix types qualify for conversion scratch subject to width and backend checks. */
  readonly normScratch: boolean;
  /** Static MMQ candidates. Actual fusion depends on dispatch and graph adjacency. */
  readonly matchedGateLayers: number;
}

// llama.cpp 7b923e60 ggml-cuda/mm.cuh:41–49, restricted to supported GGUF types.
const gateTypes = new Set([8, 12, 13, 14, 23]); // Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS
export function ggufGatePair(
  gate: number | undefined,
  up: number | undefined,
  intermediateSize: number,
) {
  return gate !== undefined && gate === up && gateTypes.has(gate) && intermediateSize % 128 === 0;
}

const isQuantized = (type: number) => ggmlQuantBytesPerElement(type) > 0;

/** Inspect projection storage while the directory is available. The importer
 * validates tensor shapes separately. An unfamiliar graph can still be loaded.
 * ggml-cuda/fusion.cu:2635–2646,2776–2837 tracks readers of weighted norms.
 * The attention output and FFN down projections read other activations. */
export function ggufPrompt(
  tensors: ReadonlyMap<string, { readonly type: number }>,
  architecture: GgufPrompt['architecture'],
  layers: number,
  intermediateSize: number,
): GgufPrompt | undefined {
  const output = tensors.get('output.weight') ?? tensors.get('token_embd.weight');
  if (!output || tensors.has('output.bias') || tensors.get('output_norm.weight')?.type !== 0)
    return;
  const normScratch = isQuantized(output.type);
  let matchedGateLayers = 0;
  for (let i = 0; i < layers; i++) {
    const type = (name: string) => tensors.get('blk.' + i + '.' + name)?.type;
    if (type('attn_norm.weight') !== 0 || type('ffn_norm.weight') !== 0) return;
    if (type('attn_output.bias') !== undefined || type('attn_qkv.weight') !== undefined) return;
    if (
      architecture === 'qwen3' &&
      (type('attn_q_norm.weight') !== 0 || type('attn_k_norm.weight') !== 0)
    )
      return;
    for (const p of ['attn_q', 'attn_k', 'attn_v']) {
      if (type(p + '.bias') !== (architecture === 'qwen2' ? 0 : undefined)) return;
    }
    for (const p of ['attn_q', 'attn_k', 'attn_v', 'ffn_gate', 'ffn_up']) {
      const t = type(p + '.weight');
      if (t === undefined || isQuantized(t) !== normScratch) return;
    }
    if (ggufGatePair(type('ffn_gate.weight'), type('ffn_up.weight'), intermediateSize))
      matchedGateLayers++;
  }
  return { architecture, normScratch, matchedGateLayers };
}
