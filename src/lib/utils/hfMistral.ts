// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

type Json = Record<string, unknown>;

function object(value: unknown): Json | undefined {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Json) : undefined;
}

function positive(value: unknown, max = 16_777_216): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 && value <= max;
}

/** Native Mistral params.json uses dim for model width and hidden_dim for the FFN.
 * Never infer the architecture from a repository name, a parent or weight sizes. */
export function mistralConfig(source: Json, repo?: string) {
  const moe = object(source.moe);
  const dsa = object(source.dsa);
  const gdp = object(source.gdp);
  const pattern = source.hybrid_layer_pattern;
  const kvHeads = source.n_kv_heads ?? source.n_heads;
  if (
    !positive(source.dim, 32768) ||
    !positive(source.n_layers, 256) ||
    !positive(source.n_heads, 256) ||
    !positive(kvHeads, source.n_heads) ||
    source.n_heads % kvHeads !== 0 ||
    !positive(source.hidden_dim) ||
    !positive(source.vocab_size) ||
    !positive(source.head_dim ?? source.dim / source.n_heads, 512) ||
    (source.max_position_embeddings != null && !positive(source.max_position_embeddings)) ||
    (source.tied_embeddings != null && typeof source.tied_embeddings !== 'boolean') ||
    (source.moe != null &&
      (!moe ||
        !positive(moe.num_experts, 65536) ||
        !positive(moe.num_experts_per_tok, moe.num_experts) ||
        !positive(moe.expert_hidden_dim ?? source.hidden_dim) ||
        (moe.expert_latent_dim != null && !positive(moe.expert_latent_dim)))) ||
    (pattern != null &&
      (typeof pattern !== 'string' ||
        pattern.length !== source.n_layers ||
        !/^[ME*-]+$/.test(pattern) ||
        !pattern.includes('*') ||
        pattern.includes('E') !== !!moe))
  ) {
    throw new Error(
      'Incomplete or unsupported Mistral params.json. Check the model dimensions and expert settings, or choose a complete GGUF file.',
    );
  }
  const attentionCount = typeof pattern === 'string' ? pattern.split('*').length - 1 : undefined;
  const recurrentLayers = typeof pattern === 'string' ? pattern.split('M').length - 1 : undefined;
  const quant = object(source.quantization);
  const mixed =
    !!moe &&
    object(source.converted)?.PackMxfp4RoutedExperts === true &&
    quant?.qformat_weight === 'fp8_e4m3';
  // Published counts for this release include a different set of tensors than
  // the repository archive. Packed byte counts cannot recover logical counts.
  // https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
  const published =
    repo?.toLowerCase() === 'mistralai/nemochonk-nano-95b-a7b-preview' &&
    mixed &&
    source.dim === 3072 &&
    source.hidden_dim === 12288 &&
    source.n_layers === 72 &&
    source.n_heads === 16 &&
    kvHeads === 1 &&
    source.head_dim === 256 &&
    source.vocab_size === 262144 &&
    moe.num_experts === 512 &&
    moe.num_experts_per_tok === 10 &&
    moe.expert_latent_dim === 768 &&
    moe.expert_hidden_dim === 4096 &&
    attentionCount === 8 &&
    typeof pattern === 'string' &&
    pattern.split('E').length === 29 &&
    recurrentLayers === 32
      ? { total: 95.2, active: 6.7 }
      : undefined;

  const config: Json = {
    hidden_size: source.dim,
    num_hidden_layers: source.n_layers,
    num_attention_heads: source.n_heads,
    num_key_value_heads: kvHeads,
    head_dim: source.head_dim,
    intermediate_size: source.hidden_dim,
    hidden_act: source.ffn_type,
    vocab_size: source.vocab_size,
    tie_word_embeddings: source.tied_embeddings ?? false,
    max_position_embeddings: source.max_position_embeddings ?? source.max_seq_len,
    sliding_window: source.sliding_window,
    hybrid_override_pattern: pattern,
    num_experts: moe?.num_experts,
    num_experts_per_tok: moe?.num_experts_per_tok,
    num_shared_experts: moe?.num_shared_experts,
    moe_intermediate_size: moe?.expert_hidden_dim,
    moe_latent_size: moe?.expert_latent_dim,
    first_k_dense_replace: moe?.first_k_dense_replace,
    moe_layer_freq: moe?.route_every_n,
    index_topk: dsa?.topk,
    index_kpool: dsa?.fp8_indexer === true ? 1 : undefined,
    index_head_dim: dsa?.head_dim,
    index_n_heads: dsa?.n_heads,
    linear_num_key_heads: gdp?.n_qk_heads,
    linear_num_value_heads: gdp?.n_v_heads,
    linear_key_head_dim: gdp?.qk_head_dim,
    linear_value_head_dim: gdp?.v_head_dim,
    vision_config: object(source.vision_encoder),
    num_nextn_predict_layers: object(source.mtp)?.n_layers,
    quantization_config:
      quant?.qformat_weight === 'fp8_e4m3'
        ? { quant_method: 'fp8', expert_dtype: mixed ? 'mxfp4' : undefined }
        : undefined,
  };
  return { config, published, mixed, attentionCount, recurrentLayers };
}

/** Only sum a single, complete root checkpoint. An incomplete or duplicated
 * shard set would yield a very plausible but incorrect native weight size. */
export function mistralArchiveBytes(siblings: readonly Json[]) {
  const files = siblings.filter(
    (f) => typeof f.rfilename === 'string' && /^[^/]+\.safetensors$/.test(f.rfilename),
  );
  if (!files.length) return undefined;
  const seen = new Set<number>();
  let bytes = 0;
  for (const file of files) {
    const name = String(file.rfilename);
    const match = /^consolidated-(\d+)-of-(\d+)\.safetensors$/.exec(name);
    const part = match ? Number(match[1]) : 1;
    if (
      match
        ? Number(match[2]) !== files.length
        : files.length !== 1 || name !== 'consolidated.safetensors'
    )
      return undefined;
    if (part < 1 || part > files.length || seen.has(part)) return undefined;
    seen.add(part);
    const lfs = object(file.lfs)?.size;
    const size = file.size ?? lfs;
    if (!positive(size, Number.MAX_SAFE_INTEGER) || (lfs != null && size !== lfs)) return undefined;
    bytes += size;
  }
  return Number.isSafeInteger(bytes) ? bytes : undefined;
}
