// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { readGgufHeader } from './ggufReader';

export function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error('Cannot verify this GGUF. ' + message);
}

type Block = (name: string, dimensions: number[], optional?: boolean) => void;

/** Text layouts from llama.cpp src/models. Derive geometry from the file,
 * then require every declared block to match it, including all expert axes. */
export function ggufLayout({
  metadata,
  arrayLengths,
  numericArrays,
}: ReturnType<typeof readGgufHeader>) {
  const arch = metadata.get('general.architecture');
  check(
    arch !== 'mllama',
    'Llama Vision uses separate cross-attention layers. Choose a text-only Llama GGUF.',
  );
  check(
    arch !== 'qwen4exp',
    'This Qwen4 GGUF uses sparse lookup tables and an attention indexer. Choose its model configuration for an architecture estimate.',
  );
  const gemma = arch === 'gemma3' || arch === 'gemma4';
  const gpt = arch === 'gpt-oss';
  const glm = arch === 'glm4';
  const qwen35 = arch === 'qwen35' || arch === 'qwen35moe';
  const hybrid = qwen35 || arch === 'qwen3next';
  const basic = arch === 'llama' || arch === 'qwen2' || arch === 'qwen3';
  check(
    basic || gemma || gpt || glm || hybrid || arch === 'qwen3moe',
    'This architecture does not have a verified GGUF text layout.',
  );
  function integer(field: string, min: number, max: number, fallback?: number) {
    const key = arch + '.' + field;
    const v = metadata.get(key) ?? fallback;
    check(
      !arrayLengths.has(key) &&
        typeof v === 'number' &&
        Number.isSafeInteger(v) &&
        v >= min &&
        v <= max,
      'Missing or unsupported ' + field + '.',
    );
    return v;
  }
  for (const key of [
    'expert_group_count',
    'leading_dense_block_count',
    'attention.shared_kv_layers',
    'embedding_length_per_layer_input',
  ])
    integer(key, 0, 0, 0);

  // Qwen3.5/3.6 dense and MoE can bundle one full-attention NextN block.
  // llama_model_base::nextn_flags skips it for ordinary (non-MTP) inference.
  const draftLayers = integer('nextn_predict_layers', 0, qwen35 ? 1 : 0, 0);
  const layers = integer('block_count', 4 + draftLayers, 256) - draftLayers;
  const hiddenDim = integer('embedding_length', 512, 32768);
  const maxContext = integer('context_length', 2048, 2097152);
  const numHeads = integer('attention.head_count', 1, 256);
  const moe =
    arch === 'qwen3moe' ||
    arch === 'qwen35moe' ||
    arch === 'qwen3next' ||
    gpt ||
    (arch === 'gemma4' && integer('expert_count', 0, 1024, 0) > 0);
  const numExperts = moe ? integer('expert_count', 2, 1024) : integer('expert_count', 0, 0, 0);
  const expertsPerTok = moe
    ? integer('expert_used_count', 1, numExperts - 1)
    : integer('expert_used_count', 0, 0, 0);
  const expertWidth = moe ? integer('expert_feed_forward_length', 1, 262144) : 0;
  const sharedWidth =
    hybrid && moe ? integer('expert_shared_feed_forward_length', 1, 262144) : 0;
  const intermediateSize =
    !moe || gemma ? integer('feed_forward_length', 512, 262144) : expertWidth;
  const defaultWidth = hiddenDim / numHeads;
  const globalHeadDim = integer('attention.key_length', 32, 512, defaultWidth);
  check(
    globalHeadDim === integer('attention.value_length', 32, 512, defaultWidth) &&
      (arch !== 'qwen2' || globalHeadDim === defaultWidth),
    'This head layout needs a different KV calculation.',
  );

  // Gemma 4 explicitly lists local layers and their different KV head counts.
  // GPT-OSS alternates starting with local. Gemma 3 defaults to 5 local + 1 full.
  const swaWindow =
    gemma || gpt
      ? integer('attention.sliding_window', 1, maxContext)
      : integer('attention.sliding_window', 0, 0, 0);
  let numKvHeads: number;
  let globalKvHeads: number;
  let headDim = globalHeadDim;
  let local: readonly number[];
  if (arch === 'gemma4') {
    const pattern = numericArrays.get('gemma4.attention.sliding_window_pattern');
    const counts = numericArrays.get('gemma4.attention.head_count_kv');
    check(
      pattern &&
        counts &&
        pattern.length === layers &&
        counts.length === layers &&
        pattern.every((v) => v === 0 || v === 1) &&
        pattern.includes(0) &&
        pattern.includes(1),
      'Gemma 4 requires the full per-layer attention layout.',
    );
    local = pattern;
    numKvHeads = counts[pattern.indexOf(1)];
    globalKvHeads = counts[pattern.indexOf(0)];
    check(
      counts.every((n, i) => n === (pattern[i] ? numKvHeads : globalKvHeads)),
      'KV head counts disagree with the local and global layers.',
    );
    headDim = integer('attention.key_length_swa', 32, 512);
    check(
      headDim === integer('attention.value_length_swa', 32, 512),
      'Local key and value widths must agree.',
    );
  } else {
    numKvHeads = globalKvHeads = integer('attention.head_count_kv', 1, numHeads, numHeads);
    const period =
      arch === 'gemma3' ? integer('attention.sliding_window_pattern', 2, layers, 6) : 2;
    local = Array.from({ length: layers }, (_, i) =>
      Number(swaWindow > 0 && (i + 1) % period !== 0),
    );
  }
  check(
    [numKvHeads, globalKvHeads].every((n) => Number.isInteger(n) && n > 0 && numHeads % n === 0),
    'KV heads must divide the query head count.',
  );
  const kvLocalLayers = local.filter(Boolean).length;
  const interval = hybrid ? integer('full_attention_interval', 2, layers) : 1;
  // Some exporters override the interval with an explicit layer mask.
  // Accept it only when the two descriptions produce the same trunk.
  const recurrentMask = arch + '.attention.recurrent_layers';
  if (arrayLengths.has(recurrentMask) || metadata.has(recurrentMask)) {
    const mask = numericArrays.get(recurrentMask);
    check(
      hybrid &&
        mask &&
        mask.length === layers + draftLayers &&
        mask.every((v, i) => v === Number(i < layers && (i + 1) % interval !== 0)),
      'Recurrent layer order disagrees with the attention interval.',
    );
  }
  const fullLayers = Math.floor(layers / interval);
  const recurrent = hybrid
    ? {
        state: integer('ssm.state_size', 1, 1024),
        groups: integer('ssm.group_count', 1, 1024),
        rank: integer('ssm.time_step_rank', 1, 1024),
        inner: integer('ssm.inner_size', 1, 262144),
        kernel: integer('ssm.conv_kernel', 1, 256),
      }
    : null;
  if (recurrent)
    check(
      recurrent.inner === recurrent.rank * recurrent.state &&
        recurrent.rank % recurrent.groups === 0,
      'Inconsistent recurrent state dimensions.',
    );

  function validateBlock(i: number, block: Block, fused: boolean) {
    const h = hiddenDim;
    block('attn_norm.weight', [h]);
    if (!hybrid && !gpt) block('ffn_norm.weight', [h]);
    if (hybrid || gpt || gemma || glm) block('post_attention_norm.weight', [h]);
    if (gemma || glm) block('post_ffw_norm.weight', [h]);
    if (arch === 'gemma4') block('layer_output_scale.weight', [1]);

    if (recurrent && i < layers && (i + 1) % interval !== 0) {
      const { inner, rank, state, groups, kernel } = recurrent;
      const width = inner + 2 * state * groups;
      block('attn_gate.weight', [h, inner]);
      block('attn_qkv.weight', [h, width]);
      block('ssm_a', [rank]);
      // llama.cpp src/models/qwen3next.cpp uses a combined beta/alpha
      // projection. Retain the split attention projections above.
      if (arch === 'qwen3next') {
        block('ssm_ba.weight', [h, 2 * rank]);
      } else {
        block('ssm_alpha.weight', [h, rank]);
        block('ssm_beta.weight', [h, rank]);
      }
      block('ssm_conv1d.weight', [kernel, width]);
      block('ssm_dt.bias', [rank]);
      block('ssm_norm.weight', [state]);
      block('ssm_out.weight', [inner, h]);
    } else {
      const d = local[i] ? headDim : globalHeadDim;
      const q = numHeads * d;
      const kv = (local[i] ? numKvHeads : globalKvHeads) * d;
      if (basic && fused) {
        block('attn_qkv.weight', [h, q + 2 * kv]);
        block('attn_qkv.bias', [q + 2 * kv], true);
      } else {
        for (const [key, width] of [
          ['q', hybrid ? q * 2 : q],
          ['k', kv],
          ['v', kv],
        ] as const) {
          // Gemma 4 global attention uses tied K/V projections.
          if (key === 'v' && arch === 'gemma4' && !local[i]) continue;
          block('attn_' + key + '.weight', [h, width]);
          if (basic || gpt || glm) block('attn_' + key + '.bias', [width], !gpt);
        }
      }
      block('attn_output.weight', [q, h]);
      if (arch === 'llama' || gpt) block('attn_output.bias', [h], !gpt);
      if (gpt) block('attn_sinks.weight', [numHeads]);
      if (arch !== 'llama' && arch !== 'qwen2' && !gpt && !glm) {
        block('attn_q_norm.weight', [d]);
        block('attn_k_norm.weight', [d]);
      }
    }
    if (glm) {
      // GLM4 combines the gate and up matrices. A vision projector would
      // require a separate artifact and is outside the text estimate.
      block('ffn_up.weight', [h, 2 * intermediateSize]);
      block('ffn_down.weight', [intermediateSize, h]);
    } else if (!moe || gemma) {
      block('ffn_gate.weight', [h, intermediateSize]);
      block('ffn_up.weight', [h, intermediateSize]);
      block('ffn_down.weight', [intermediateSize, h]);
    }
    if (!moe) return;
    block('ffn_gate_inp.weight', [h, numExperts]);
    if (gemma) {
      block('ffn_gate_inp.scale', [h]);
      block('ffn_gate_up_exps.weight', [h, 2 * expertWidth, numExperts]);
      block('ffn_down_exps.scale', [numExperts]);
      for (const key of ['post_ffw_norm_1', 'post_ffw_norm_2', 'pre_ffw_norm_2'])
        block(key + '.weight', [h]);
    } else {
      block('ffn_gate_exps.weight', [h, expertWidth, numExperts]);
      block('ffn_up_exps.weight', [h, expertWidth, numExperts]);
    }
    block('ffn_down_exps.weight', [expertWidth, h, numExperts]);
    if (gpt) {
      block('ffn_gate_inp.bias', [numExperts]);
      block('ffn_gate_exps.bias', [expertWidth, numExperts]);
      block('ffn_up_exps.bias', [expertWidth, numExperts]);
      block('ffn_down_exps.bias', [h, numExperts]);
    }
    if (sharedWidth) {
      block('ffn_gate_inp_shexp.weight', [h]);
      block('ffn_gate_shexp.weight', [h, sharedWidth]);
      block('ffn_up_shexp.weight', [h, sharedWidth]);
      block('ffn_down_shexp.weight', [sharedWidth, h]);
    }
  }
  return {
    arch,
    integer,
    validateBlock,
    draftLayers,
    numExperts,
    expertsPerTok,
    shape: {
      layers,
      hiddenDim,
      maxContext,
      intermediateSize,
      numHeads,
      numKvHeads,
      headDim,
      ...(hybrid && {
        attentionLayerRatio: fullLayers / layers,
        recurrentLayers: layers - fullLayers,
      }),
      ...(swaWindow > 0 && {
        swaWindow,
        swaLocalRatio: kvLocalLayers / layers,
        kvLocalLayers,
        kvGlobalLayers: layers - kvLocalLayers,
        globalHeadDim,
        globalKvHeads,
      }),
    },
  };
}
