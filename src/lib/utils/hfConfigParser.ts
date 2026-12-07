// Pure Hugging Face config.json parser for auto-configuring any open-weight LLM.
// Supports dense Transformers, MoE (Mixtral, Qwen3 MoE, Llama 4, DeepSeek V2/V3/R1, gpt-oss),
// MLA (kv_lora_rank + qk_rope_head_dim), and Sliding Window Attention (Gemma 3/4, Mistral).

import { round2, type AttentionType, type CustomModelSpec } from './llmVramEngine';

export interface HfParseResult {
  readonly spec: CustomModelSpec;
  readonly maxContext?: number;
  readonly detectedNotes: readonly string[];
}

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

export function normalizeHfRepoId(input: string): string {
  let clean = input.trim();
  clean = clean.replace(/^https?:\/\/(www\.)?huggingface\.co\//i, '');
  clean = clean.replace(/\/(blob|raw|tree)\/main\/config\.json$/i, '');
  clean = clean.replace(/\/config\.json$/i, '');
  clean = clean.replace(/^\/+|\/+$/g, '');
  return clean;
}

export function parseHuggingFaceConfigJson(
  rawJson: unknown,
  repoLabel?: string,
): HfParseResult {
  if (!rawJson || typeof rawJson !== 'object') {
    throw new Error('Invalid JSON object: expected a Hugging Face config.json payload.');
  }

  const root = rawJson as Record<string, unknown>;
  // Multimodal models (Gemma 3/4, Llama 4, Qwen-VL) nest LLM fields inside text_config or llm_config
  const cfg = (
    (root.text_config && typeof root.text_config === 'object' ? root.text_config : null) ??
    (root.llm_config && typeof root.llm_config === 'object' ? root.llm_config : null) ??
    root
  ) as Record<string, unknown>;

  const layers =
    num(cfg.num_hidden_layers) ??
    num(cfg.n_layer) ??
    num(cfg.num_layers) ??
    num(root.num_hidden_layers);

  const hiddenDim =
    num(cfg.hidden_size) ??
    num(cfg.n_embd) ??
    num(cfg.d_model) ??
    num(root.hidden_size);

  if (!layers || !hiddenDim) {
    throw new Error(
      'Missing num_hidden_layers or hidden_size. Make sure you pasted a valid Transformer config.json.',
    );
  }

  const numHeads =
    num(cfg.num_attention_heads) ??
    num(cfg.n_head) ??
    num(cfg.num_heads) ??
    Math.max(8, Math.round(hiddenDim / 128));

  const rawKvHeads =
    num(cfg.num_key_value_heads) ??
    num(cfg.num_kv_heads) ??
    num(cfg.multi_query_group_num) ??
    numHeads;

  const headDim =
    num(cfg.head_dim) ??
    num(cfg.v_head_dim) ??
    Math.max(32, Math.round(hiddenDim / numHeads));

  const notes: string[] = [];

  // Detect MLA (DeepSeek V2/V3/R1, Kimi K2, GLM-5)
  const kvLoraRank = num(cfg.kv_lora_rank);
  const qkRopeHeadDim = num(cfg.qk_rope_head_dim) ?? 64;
  let attentionType: AttentionType = 'gqa';
  let mlaLatentDim: number | undefined;

  if (kvLoraRank && kvLoraRank > 0) {
    attentionType = 'mla';
    mlaLatentDim = kvLoraRank + qkRopeHeadDim;
    notes.push(`MLA detected (kv_lora_rank ${kvLoraRank} + rope ${qkRopeHeadDim} = ${mlaLatentDim})`);
  } else if (rawKvHeads === 1) {
    attentionType = 'mqa';
    notes.push('MQA detected (1 KV head)');
  } else if (rawKvHeads >= numHeads) {
    attentionType = 'mha';
    notes.push(`MHA detected (${numHeads} Q / ${rawKvHeads} KV heads)`);
  } else {
    attentionType = 'gqa';
    notes.push(`GQA detected (${numHeads} Q / ${rawKvHeads} KV heads)`);
  }

  // Detect Sliding Window Attention (Gemma 3/4, Llama 4 chunked attention, Mistral)
  let swaLocalRatio: number | undefined;
  let swaWindow: number | undefined;
  const slidingWindow = num(cfg.sliding_window) ?? num(cfg.attention_chunk_size);
  const swaPattern = num(cfg.sliding_window_pattern) ?? num(cfg.no_rope_layer_interval);

  if (Array.isArray(cfg.layer_types) && cfg.layer_types.length > 0 && slidingWindow) {
    const localCount = cfg.layer_types.filter((t) => t === 'sliding_attention' || t === 'local').length;
    if (localCount > 0) {
      swaLocalRatio = localCount / cfg.layer_types.length;
      swaWindow = slidingWindow;
      notes.push(`SWA detected (${localCount}/${cfg.layer_types.length} layers @ ${slidingWindow} window)`);
    }
  } else if (slidingWindow && swaPattern && swaPattern > 1) {
    swaLocalRatio = (swaPattern - 1) / swaPattern;
    swaWindow = slidingWindow;
    notes.push(`SWA pattern ${swaPattern - 1}:1 @ ${slidingWindow} window`);
  } else if (slidingWindow && slidingWindow < 16384 && cfg.use_sliding_window === true) {
    swaLocalRatio = 1;
    swaWindow = slidingWindow;
    notes.push(`Sliding window @ ${slidingWindow} tokens`);
  }

  // Estimate total and active parameter counts accurately from architecture dimensions
  const vocabSize = num(cfg.vocab_size) ?? num(root.vocab_size) ?? 128000;
  const intermediateSize = num(cfg.intermediate_size) ?? num(cfg.ffn_dim) ?? hiddenDim * 4;
  const tieEmbeddings = cfg.tie_word_embeddings === true;

  const numExperts =
    num(cfg.num_local_experts) ??
    num(cfg.n_routed_experts) ??
    num(cfg.num_experts) ??
    1;
  const expertsPerTok =
    num(cfg.num_experts_per_tok) ??
    num(cfg.top_k) ??
    num(cfg.experts_per_token) ??
    1;
  const moeIntermediate =
    num(cfg.moe_intermediate_size) ??
    num(cfg.intermediate_size_mlp) ??
    intermediateSize;
  const sharedExperts = num(cfg.n_shared_experts) ?? 0;

  // Attention params per layer (Q + K + V + O)
  const attnParamsPerLayer =
    hiddenDim * (numHeads * headDim) +
    2 * hiddenDim * (rawKvHeads * headDim) +
    (numHeads * headDim) * hiddenDim;

  const isMoE = numExperts > 1;
  // SwiGLU MLP has 3 matrices (gate, up, down) per expert
  const totalMlpPerLayer = isMoE
    ? (numExperts + sharedExperts) * 3 * hiddenDim * moeIntermediate
    : 3 * hiddenDim * intermediateSize;

  const activeMlpPerLayer = isMoE
    ? (expertsPerTok + sharedExperts) * 3 * hiddenDim * moeIntermediate
    : 3 * hiddenDim * intermediateSize;

  const embedParams = vocabSize * hiddenDim * (tieEmbeddings ? 1 : 2);

  const estTotalParamsB = round2(
    Math.max(0.1, (embedParams + layers * (attnParamsPerLayer + totalMlpPerLayer)) / 1e9),
  );
  const estActiveParamsB = round2(
    Math.max(0.1, Math.min(estTotalParamsB, (embedParams + layers * (attnParamsPerLayer + activeMlpPerLayer)) / 1e9)),
  );

  if (isMoE) {
    notes.push(`MoE detected (${numExperts} experts, ${expertsPerTok} active/token)`);
  }

  const maxContext =
    num(cfg.max_position_embeddings) ??
    num(cfg.n_positions) ??
    num(cfg.seq_length);

  const archName = Array.isArray(root.architectures) && typeof root.architectures[0] === 'string'
    ? root.architectures[0].replace(/ForCausalLM|ForConditionalGeneration$/i, '')
    : undefined;

  const cleanRepo = repoLabel ? normalizeHfRepoId(repoLabel) : undefined;
  const shortRepo = cleanRepo ? cleanRepo.split('/').pop() ?? cleanRepo : undefined;
  const displayName = shortRepo || archName || `HF ${round2(estTotalParamsB)}B`;

  return {
    spec: {
      name: displayName,
      hfRepoId: cleanRepo || undefined,
      totalParamsB: estTotalParamsB,
      activeParamsB: estActiveParamsB,
      layers,
      hiddenDim,
      numHeads,
      numKvHeads: rawKvHeads,
      headDim,
      attentionType,
      mlaLatentDim,
      swaLocalRatio,
      swaWindow,
    },
    maxContext,
    detectedNotes: notes,
  };
}

export async function fetchHuggingFaceConfig(repoInput: string): Promise<HfParseResult> {
  const repoId = normalizeHfRepoId(repoInput);
  if (!repoId || !repoId.includes('/')) {
    throw new Error('Enter a repo ID in org/model format (for example: Qwen/Qwen3-30B-A3B).');
  }

  const url = `https://huggingface.co/${repoId}/raw/main/config.json`;
  let response: Response;
  try {
    response = await fetch(url, { mode: 'cors' });
  } catch {
    throw new Error(
      'Could not reach Hugging Face directly (network or CORS blocked). Click "Paste config.json" to import manually.',
    );
  }

  if (response.status === 401 || response.status === 403) {
    throw new Error(
      `Repo "${repoId}" is gated on Hugging Face. Copy its config.json from your browser and use "Paste config.json".`,
    );
  }
  if (!response.ok) {
    throw new Error(`Hugging Face returned HTTP ${response.status} for "${repoId}/config.json".`);
  }

  const json = await response.json();
  return parseHuggingFaceConfigJson(json, repoId);
}
