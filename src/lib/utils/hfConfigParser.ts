// Pure Hugging Face config.json + Hub API parser for auto-configuring any open-weight LLM.
// Supports dense Transformers, MoE (Mixtral, Qwen3/3.5/4 MoE, Llama 4, DeepSeek V2/V3/V4/R1,
// gpt-oss, Unlimited-SVG), MLA (kv_lora_rank + qk_rope_head_dim), Sliding Window Attention
// (Gemma 3/4, Mistral), Hybrid SSM/Linear Attention (Nemotron-H, Granite 4 H, Qwen3-Next/3.5,
// Jamba, LFM2/3, Kimi Linear), and exact safetensors total parameter counts from the HF Hub API.

import {
  round2,
  round3,
  type AttentionType,
  type CustomModelSpec,
  type QuantId,
} from './llmVramEngine';

export interface HfHubMetadata {
  readonly safetensorsTotal?: number;
  readonly safetensorsDtypes?: Readonly<Record<string, number>>;
}

export interface HfParseResult {
  readonly spec: CustomModelSpec;
  readonly maxContext?: number;
  readonly detectedQuantId?: QuantId;
  readonly detectedNotes: readonly string[];
}

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

// Strict positive number helper so sentinel zeros like "v_head_dim": 0 never override valid defaults.
function posNum(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : undefined;
}

function asObj(v: unknown): Record<string, unknown> | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

export function normalizeHfRepoId(input: string): string {
  let clean = input.trim();
  clean = clean.replace(/^https?:\/\/(www\.)?huggingface\.co\//i, '');
  clean = clean.replace(/\/(blob|raw|tree)\/main\/config\.json$/i, '');
  clean = clean.replace(/\/config\.json$/i, '');
  clean = clean.replace(/^\/+|\/+$/g, '');
  return clean;
}

function detectNativeQuant(
  root: Record<string, unknown>,
  cfg: Record<string, unknown>,
  hubMeta?: HfHubMetadata,
): { quantId?: QuantId; note?: string } {
  const qCfg = asObj(cfg.quantization_config) ?? asObj(root.quantization_config);
  const qMethod = typeof qCfg?.quant_method === 'string' ? qCfg.quant_method.toLowerCase() : '';

  if (qMethod.includes('mxfp4') || qMethod.includes('fp4') || qMethod.includes('nvfp4')) {
    return { quantId: 'nvfp4', note: `Native ${qMethod.toUpperCase()} weights` };
  }
  if (qMethod === 'fp8' || qMethod.includes('fbgemm_fp8')) {
    return { quantId: 'fp8', note: 'Native FP8 weights' };
  }
  if (qMethod === 'awq' || qMethod === 'gptq') {
    return { quantId: 'awq', note: `Native ${qMethod.toUpperCase()} 4-bit weights` };
  }

  if (hubMeta?.safetensorsDtypes) {
    const entries = Object.entries(hubMeta.safetensorsDtypes);
    const total = entries.reduce((sum, [, count]) => sum + count, 0);
    if (total > 0) {
      const fp8Count =
        (hubMeta.safetensorsDtypes['F8_E4M3'] ?? 0) + (hubMeta.safetensorsDtypes['F8_E5M2'] ?? 0);
      if (fp8Count / total >= 0.6) {
        return { quantId: 'fp8', note: 'Native FP8 safetensors' };
      }
      const u8Count = hubMeta.safetensorsDtypes['U8'] ?? 0;
      if (u8Count / total >= 0.6 && (qMethod.includes('fp4') || qMethod.includes('mxfp4'))) {
        return { quantId: 'nvfp4', note: 'Native 4-bit safetensors' };
      }
      const fp32Count = hubMeta.safetensorsDtypes['F32'] ?? 0;
      if (fp32Count / total >= 0.8) {
        return { quantId: 'fp32', note: 'Native FP32 safetensors' };
      }
    }
  }

  return {};
}

function estimateVisionEncoderParams(root: Record<string, unknown>): number {
  const vCfg = asObj(root.vision_config);
  if (!vCfg) return 0;

  let total = 0;
  // Some VLMs (e.g. DeepSeek-OCR / Unlimited-SVG) nest multiple vision encoders under vision_config.width
  const widthMap = asObj(vCfg.width);
  if (widthMap) {
    for (const sub of Object.values(widthMap)) {
      const subObj = asObj(sub);
      if (!subObj) continue;
      const w = posNum(subObj.width) ?? posNum(subObj.hidden_size);
      const l = posNum(subObj.layers) ?? posNum(subObj.num_hidden_layers) ?? 12;
      if (w) total += l * 12 * w * w;
    }
    if (total > 0) return total;
  }

  const vLayers = posNum(vCfg.num_hidden_layers) ?? posNum(vCfg.depth) ?? posNum(vCfg.layers);
  const vHidden = posNum(vCfg.hidden_size) ?? posNum(vCfg.width) ?? posNum(vCfg.embed_dim);
  if (vLayers && vHidden) {
    const vInter = posNum(vCfg.intermediate_size) ?? vHidden * 4;
    total = vLayers * (4 * vHidden * vHidden + 2 * vHidden * vInter);
  }
  return total;
}

export function parseHuggingFaceConfigJson(
  rawJson: unknown,
  repoLabel?: string,
  hubMeta?: HfHubMetadata,
): HfParseResult {
  if (!rawJson || typeof rawJson !== 'object') {
    throw new Error('Invalid JSON object: expected a Hugging Face config.json payload.');
  }

  const root = rawJson as Record<string, unknown>;
  const thinkerCfg = asObj(root.thinker_config);

  // Multimodal & Omni models nest LLM fields inside language_config, text_config, llm_config, or thinker_config.text_config
  const cfg = (
    asObj(root.language_config) ??
    asObj(root.text_config) ??
    asObj(root.llm_config) ??
    asObj(thinkerCfg?.text_config) ??
    root
  ) as Record<string, unknown>;

  const layers =
    posNum(cfg.num_hidden_layers) ??
    posNum(cfg.n_layer) ??
    posNum(cfg.num_layers) ??
    posNum(root.num_hidden_layers);

  const hiddenDim =
    posNum(cfg.hidden_size) ??
    posNum(cfg.n_embd) ??
    posNum(cfg.d_model) ??
    posNum(root.hidden_size);

  if (!layers || !hiddenDim) {
    throw new Error(
      'Missing num_hidden_layers or hidden_size. Make sure you pasted a valid Transformer config.json.',
    );
  }

  const numHeads =
    posNum(cfg.num_attention_heads) ??
    posNum(cfg.n_head) ??
    posNum(cfg.num_heads) ??
    posNum(root.num_attention_heads) ??
    Math.max(8, Math.round(hiddenDim / 128));

  const rawKvHeads =
    posNum(cfg.num_key_value_heads) ??
    posNum(cfg.num_kv_heads) ??
    posNum(cfg.multi_query_group_num) ??
    posNum(root.num_key_value_heads) ??
    numHeads;

  // Use posNum so sentinel 0 values like "v_head_dim": 0 fall back cleanly to qk_nope + qk_rope or hiddenDim / numHeads
  const qkNope = posNum(cfg.qk_nope_head_dim) ?? posNum(root.qk_nope_head_dim);
  const qkRope = posNum(cfg.qk_rope_head_dim) ?? posNum(root.qk_rope_head_dim);
  const mlaCombinedHead = qkNope && qkRope ? qkNope + qkRope : undefined;
  const headDim =
    posNum(cfg.head_dim) ??
    posNum(cfg.v_head_dim) ??
    posNum(root.head_dim) ??
    posNum(root.v_head_dim) ??
    mlaCombinedHead ??
    Math.max(32, Math.round(hiddenDim / numHeads));

  const notes: string[] = [];

  // Detect MLA (DeepSeek V2/V3/V4/R1, Kimi K2/K3, GLM-5, Motif)
  const kvLoraRank = posNum(cfg.kv_lora_rank) ?? posNum(root.kv_lora_rank);
  const qkRopeHeadDim = posNum(cfg.qk_rope_head_dim) ?? posNum(root.qk_rope_head_dim) ?? 64;
  let attentionType: AttentionType = 'gqa';
  let mlaLatentDim: number | undefined;

  if (kvLoraRank) {
    attentionType = 'mla';
    mlaLatentDim = kvLoraRank + qkRopeHeadDim;
    notes.push(`MLA (${kvLoraRank} + ${qkRopeHeadDim} = ${mlaLatentDim}-dim latent)`);
  } else if (rawKvHeads === 1) {
    attentionType = 'mqa';
    notes.push('MQA (1 KV head)');
  } else if (rawKvHeads >= numHeads) {
    attentionType = 'mha';
    notes.push(`MHA (${numHeads} Q / ${rawKvHeads} KV heads, d=${headDim})`);
  } else {
    attentionType = 'gqa';
    notes.push(`GQA (${numHeads} Q / ${rawKvHeads} KV heads, d=${headDim})`);
  }

  // Detect Hybrid SSM / Mamba-2 / Gated DeltaNet / KDA / ShortConv layer ratio
  let attentionLayerRatio: number | undefined;
  let hybridMambaCount = 0;
  let hybridMoeBlockCount = 0;
  const rawLayerTypes = Array.isArray(cfg.layer_types)
    ? cfg.layer_types
    : Array.isArray(root.layer_types)
      ? root.layer_types
      : null;

  const hybridPattern =
    typeof cfg.hybrid_override_pattern === 'string'
      ? cfg.hybrid_override_pattern
      : typeof root.hybrid_override_pattern === 'string'
        ? root.hybrid_override_pattern
        : null;

  const linearAttnCfg = asObj(cfg.linear_attn_config) ?? asObj(root.linear_attn_config);
  const modelTypeStr = `${String(cfg.model_type ?? '')} ${String(root.model_type ?? '')}`.toLowerCase();

  if (rawLayerTypes && rawLayerTypes.length > 0) {
    const strTypes = rawLayerTypes.map((t) => String(t).toLowerCase());
    const hasRecurrent = strTypes.some(
      (t) =>
        t.includes('mamba') ||
        t.includes('linear') ||
        t.includes('conv') ||
        t.includes('delta') ||
        t.includes('ssm') ||
        t.includes('kda'),
    );
    if (hasRecurrent) {
      const attnCount = strTypes.filter(
        (t) =>
          (t.includes('attention') && !t.includes('linear')) ||
          t === 'attn' ||
          t === 'local' ||
          t === 'global',
      ).length;
      hybridMambaCount = strTypes.length - attnCount;
      if (attnCount > 0 && attnCount < strTypes.length) {
        attentionLayerRatio = round3(attnCount / strTypes.length);
        notes.push(`Hybrid SSM/Linear (${attnCount}/${strTypes.length} attn layers)`);
      }
    }
  } else if (linearAttnCfg && Array.isArray(linearAttnCfg.full_attn_layers)) {
    // Kimi-Linear KDA + MLA hybrid config (full_attn_layers vs kda_layers)
    const fullCount = linearAttnCfg.full_attn_layers.length;
    if (fullCount > 0 && fullCount < layers) {
      attentionLayerRatio = round3(fullCount / layers);
      hybridMambaCount = layers - fullCount;
      notes.push(`Hybrid KDA/Attn (${fullCount}/${layers} full attn layers)`);
    }
  } else if (hybridPattern && hybridPattern.length >= 4) {
    // NVIDIA Nemotron-H / Bamba style pattern ('*' = attention, 'M' = Mamba, 'E' = MoE/MLP)
    const starCount = (hybridPattern.match(/\*/g) ?? []).length;
    const attnLetterCount = (hybridPattern.match(/A/g) ?? []).length;
    const attnCount = starCount > 0 ? starCount : attnLetterCount;
    hybridMambaCount = (hybridPattern.match(/M/g) ?? []).length;
    hybridMoeBlockCount = (hybridPattern.match(/E/g) ?? []).length;
    if (attnCount > 0 && attnCount < hybridPattern.length) {
      attentionLayerRatio = round3(attnCount / hybridPattern.length);
      notes.push(`Hybrid SSM (${attnCount}/${hybridPattern.length} attn layers)`);
    }
  } else {
    const attnPeriod =
      posNum(cfg.full_attention_interval) ??
      posNum(cfg.attn_layer_period) ??
      posNum(root.full_attention_interval) ??
      posNum(root.attn_layer_period);
    const looksHybrid =
      modelTypeStr.includes('mamba') ||
      modelTypeStr.includes('jamba') ||
      modelTypeStr.includes('hybrid') ||
      modelTypeStr.includes('qwen3_next') ||
      modelTypeStr.includes('qwen3_5') ||
      modelTypeStr.includes('lfm') ||
      modelTypeStr.includes('kimi_linear') ||
      modelTypeStr.includes('falcon_h1');
    if (attnPeriod && attnPeriod > 1 && looksHybrid) {
      attentionLayerRatio = round3(1 / attnPeriod);
      hybridMambaCount = Math.round(layers * (1 - attentionLayerRatio));
      notes.push(`Hybrid 1:${attnPeriod - 1} attn/recurrent ratio`);
    } else if (modelTypeStr.includes('falcon_h1') || posNum(cfg.mamba_d_ssm)) {
      notes.push('Parallel Hybrid (Mamba-2 + GQA in every layer)');
    }
  }

  // Detect Sliding Window Attention (Gemma 3/4, Llama 4 chunked attention, Mistral)
  let swaLocalRatio: number | undefined;
  let swaWindow: number | undefined;
  const slidingWindow =
    posNum(cfg.sliding_window) ??
    posNum(cfg.attention_chunk_size) ??
    posNum(root.sliding_window);
  const swaPattern =
    posNum(cfg.sliding_window_pattern) ??
    posNum(cfg.no_rope_layer_interval) ??
    posNum(root.sliding_window_pattern);

  if (rawLayerTypes && rawLayerTypes.length > 0 && slidingWindow) {
    const strTypes = rawLayerTypes.map((t) => String(t).toLowerCase());
    const localCount = strTypes.filter((t) => t === 'sliding_attention' || t === 'local').length;
    const attnPool = strTypes.filter(
      (t) => (t.includes('attention') && !t.includes('linear')) || t === 'local' || t === 'global',
    ).length;
    if (localCount > 0) {
      swaLocalRatio = round3(localCount / Math.max(localCount, attnPool || strTypes.length));
      swaWindow = slidingWindow;
      notes.push(`SWA (${localCount}/${attnPool || strTypes.length} attn layers @ ${slidingWindow})`);
    }
  } else if (slidingWindow && swaPattern && swaPattern > 1) {
    swaLocalRatio = round3((swaPattern - 1) / swaPattern);
    swaWindow = slidingWindow;
    notes.push(`SWA ${swaPattern - 1}:1 @ ${slidingWindow} window`);
  } else if (slidingWindow && slidingWindow < 16384 && cfg.use_sliding_window === true) {
    swaLocalRatio = 1;
    swaWindow = slidingWindow;
    notes.push(`Sliding window @ ${slidingWindow} tokens`);
  }

  // Estimate total and active parameter counts accurately from architecture dimensions
  const vocabSize = posNum(cfg.vocab_size) ?? posNum(root.vocab_size) ?? 128000;
  const intermediateSize =
    posNum(cfg.intermediate_size) ?? posNum(cfg.ffn_dim) ?? posNum(root.intermediate_size) ?? hiddenDim * 4;
  // Hugging Face PretrainedConfig defaults tie_word_embeddings to true when omitted (e.g. Gemma 3/4)
  const tieEmbeddings =
    typeof cfg.tie_word_embeddings === 'boolean'
      ? cfg.tie_word_embeddings
      : typeof root.tie_word_embeddings === 'boolean'
        ? root.tie_word_embeddings
        : true;

  const numExperts =
    posNum(cfg.num_local_experts) ??
    posNum(cfg.n_routed_experts) ??
    posNum(cfg.num_experts) ??
    posNum(cfg.moe_num_experts) ??
    posNum(root.n_routed_experts) ??
    posNum(root.num_local_experts) ??
    posNum(root.moe_num_experts) ??
    1;
  const expertsPerTok =
    posNum(cfg.num_experts_per_tok) ??
    posNum(cfg.num_experts_per_token) ??
    posNum(cfg.moe_k) ??
    posNum(cfg.top_k) ??
    posNum(cfg.experts_per_token) ??
    posNum(root.num_experts_per_tok) ??
    posNum(root.num_experts_per_token) ??
    posNum(root.moe_k) ??
    1;
  const moeIntermediate =
    posNum(cfg.moe_intermediate_size) ??
    posNum(cfg.intermediate_size_mlp) ??
    posNum(root.moe_intermediate_size) ??
    intermediateSize;
  const sharedExperts =
    num(cfg.n_shared_experts) ??
    num(cfg.num_shared_experts) ??
    num(cfg.moe_num_shared_experts) ??
    num(root.n_shared_experts) ??
    num(root.num_shared_experts) ??
    num(root.moe_num_shared_experts) ??
    0;
  const sharedIntermediate =
    posNum(cfg.shared_intermediate_size) ??
    posNum(cfg.moe_shared_expert_intermediate_size) ??
    posNum(root.shared_intermediate_size) ??
    posNum(root.moe_shared_expert_intermediate_size);

  const firstKDense = Math.min(
    layers,
    Math.max(
      0,
      Math.round(
        num(cfg.first_k_dense_replace) ??
          num(cfg.moe_layer_start_index) ??
          num(root.first_k_dense_replace) ??
          num(root.moe_layer_start_index) ??
          0,
      ),
    ),
  );
  const moeLayerFreq = Math.max(
    1,
    Math.round(
      posNum(cfg.moe_layer_freq) ??
        posNum(cfg.moe_layer_interval) ??
        posNum(root.moe_layer_freq) ??
        posNum(root.moe_layer_interval) ??
        1,
    ),
  );

  // Detect 3-matrix gated MLP (SwiGLU/GeGLU) vs 2-matrix standard MLP (ReLU/ReLU^2/GELU on Nemotron-H/GPT-2/OPT/Falcon)
  const hiddenAct = String(
    cfg.mlp_hidden_act ?? cfg.hidden_act ?? cfg.activation_function ?? root.mlp_hidden_act ?? root.hidden_act ?? 'silu',
  ).toLowerCase();
  const isLegacy2MatrixMlp =
    modelTypeStr.includes('gpt2') ||
    modelTypeStr.includes('opt') ||
    modelTypeStr.includes('bloom') ||
    modelTypeStr.includes('gpt_neox') ||
    hiddenAct === 'relu' ||
    hiddenAct === 'relu2' ||
    hiddenAct === 'squared_relu' ||
    hiddenAct === 'gelu_new';
  const mlpMatrices = isLegacy2MatrixMlp ? 2 : 3;

  // Accurate per-layer attention parameters (distinguishes MLA low-rank projections from standard MHA/GQA!)
  let attnParamsPerLayer = 0;
  if (kvLoraRank) {
    const qRank = posNum(cfg.q_lora_rank) ?? posNum(root.q_lora_rank);
    const qHead = (qkNope ?? headDim) + (qkRope ?? 64);
    const vHead = posNum(cfg.v_head_dim) ?? posNum(root.v_head_dim) ?? headDim;
    const qParams = qRank
      ? hiddenDim * qRank + qRank * numHeads * qHead
      : hiddenDim * numHeads * qHead;
    const kvParams =
      hiddenDim * (kvLoraRank + (qkRope ?? 64)) +
      kvLoraRank * numHeads * ((qkNope ?? headDim) + vHead);
    const oParams = numHeads * vHead * hiddenDim;
    attnParamsPerLayer = qParams + kvParams + oParams;
  } else {
    attnParamsPerLayer =
      hiddenDim * (numHeads * headDim) +
      2 * hiddenDim * (rawKvHeads * headDim) +
      numHeads * headDim * hiddenDim;
  }

  // Mamba-2 / SSM projection params per recurrent layer (in_proj + out_proj)
  const mambaHeads = posNum(cfg.mamba_n_heads) ?? posNum(cfg.mamba_num_heads);
  const mambaHeadDim = posNum(cfg.mamba_d_head) ?? posNum(cfg.mamba_head_dim);
  const mambaInnerDim = mambaHeads && mambaHeadDim ? mambaHeads * mambaHeadDim : hiddenDim * 2;
  const mambaParamsPerLayer = 3 * hiddenDim * mambaInnerDim;

  const isMoE = numExperts > 1;
  const attnLayersCount = attentionLayerRatio ? Math.max(1, Math.round(layers * attentionLayerRatio)) : layers;
  const moeLayers = isMoE
    ? hybridMoeBlockCount > 0
      ? hybridMoeBlockCount
      : Math.max(0, Math.ceil((layers - firstKDense) / moeLayerFreq))
    : 0;
  const denseLayers =
    hybridMoeBlockCount > 0
      ? 0
      : isMoE
        ? Math.max(0, layers - moeLayers)
        : hybridMambaCount > 0 && hybridPattern
          ? Math.max(0, layers - hybridMambaCount - attnLayersCount)
          : layers;

  const denseMlpPerLayer = mlpMatrices * hiddenDim * intermediateSize;
  const sharedMlpPerLayer = sharedIntermediate
    ? mlpMatrices * hiddenDim * sharedIntermediate * Math.max(1, sharedExperts)
    : sharedExperts * mlpMatrices * hiddenDim * moeIntermediate;
  const moeTotalMlpPerLayer = numExperts * mlpMatrices * hiddenDim * moeIntermediate + sharedMlpPerLayer;
  const moeActiveMlpPerLayer = expertsPerTok * mlpMatrices * hiddenDim * moeIntermediate + sharedMlpPerLayer;

  const totalEmbedParams = vocabSize * hiddenDim * (tieEmbeddings ? 1 : 2);
  // Autoregressive decode computes the output lm_head matmul (1x vocab * hidden); input lookup is O(1)
  const activeEmbedParams = vocabSize * hiddenDim;
  const visionParams = estimateVisionEncoderParams(root);

  const totalAttnAndSsm =
    attnLayersCount * attnParamsPerLayer + hybridMambaCount * mambaParamsPerLayer;

  const rawEstTotal =
    totalEmbedParams +
    visionParams +
    totalAttnAndSsm +
    denseLayers * denseMlpPerLayer +
    moeLayers * moeTotalMlpPerLayer;

  const rawEstActive =
    activeEmbedParams +
    totalAttnAndSsm +
    denseLayers * denseMlpPerLayer +
    moeLayers * moeActiveMlpPerLayer;

  let finalTotalParamsB = round2(Math.max(0.1, rawEstTotal / 1e9));
  let finalActiveParamsB = round2(
    Math.max(0.1, Math.min(finalTotalParamsB, rawEstActive / 1e9)),
  );

  // Ground-truth override from Hugging Face Hub API safetensors.total (captures vision/audio/PLE towers!)
  if (hubMeta?.safetensorsTotal && hubMeta.safetensorsTotal > 1e7) {
    const exactTotalB = round2(Math.max(0.1, hubMeta.safetensorsTotal / 1e9));
    if (isMoE) {
      const estActiveB = rawEstActive / 1e9;
      const activeRatio = Math.max(0.03, Math.min(0.95, rawEstActive / Math.max(1, rawEstTotal)));
      finalActiveParamsB = round2(
        Math.max(0.1, Math.min(exactTotalB, estActiveB > 0.15 ? estActiveB : exactTotalB * activeRatio)),
      );
    } else {
      finalActiveParamsB = exactTotalB;
    }
    finalTotalParamsB = exactTotalB;
    notes.unshift(`Exact ${exactTotalB}B params from HF safetensors`);
  }

  if (isMoE) {
    notes.push(`MoE (${numExperts} experts, ${expertsPerTok} active/tok -> ~${finalActiveParamsB}B active)`);
  }
  if (visionParams > 0 || asObj(root.vision_config)) {
    notes.push('Multimodal (Vision encoder included)');
  }

  const nativeQuant = detectNativeQuant(root, cfg, hubMeta);
  if (nativeQuant.note) {
    notes.push(nativeQuant.note);
  }

  const maxContext =
    posNum(cfg.max_position_embeddings) ??
    posNum(cfg.n_positions) ??
    posNum(cfg.seq_length) ??
    posNum(root.max_position_embeddings);

  const archName =
    Array.isArray(root.architectures) && typeof root.architectures[0] === 'string'
      ? root.architectures[0].replace(/ForCausalLM|ForConditionalGeneration$/i, '')
      : undefined;

  const cleanRepo = repoLabel ? normalizeHfRepoId(repoLabel) : undefined;
  const shortRepo = cleanRepo ? cleanRepo.split('/').pop() ?? cleanRepo : undefined;
  const displayName = shortRepo || archName || `HF ${round2(finalTotalParamsB)}B`;

  return {
    spec: {
      name: displayName,
      hfRepoId: cleanRepo || undefined,
      totalParamsB: finalTotalParamsB,
      activeParamsB: finalActiveParamsB,
      layers,
      hiddenDim,
      numHeads,
      numKvHeads: rawKvHeads,
      headDim,
      vocabSize,
      intermediateSize,
      tieWordEmbeddings: tieEmbeddings,
      maxContext,
      attentionType,
      mlaLatentDim,
      attentionLayerRatio,
      swaLocalRatio,
      swaWindow,
    },
    maxContext,
    detectedQuantId: nativeQuant.quantId,
    detectedNotes: notes,
  };
}

export async function fetchHuggingFaceConfig(repoInput: string): Promise<HfParseResult> {
  const repoId = normalizeHfRepoId(repoInput);
  if (!repoId || !repoId.includes('/')) {
    throw new Error('Enter a repo ID in org/model format (for example: Qwen/Qwen3-30B-A3B or baidu/Unlimited-SVG).');
  }

  const configUrl = `https://huggingface.co/${repoId}/raw/main/config.json`;
  const apiUrl = `https://huggingface.co/api/models/${repoId}`;

  const [configSettled, apiSettled] = await Promise.allSettled([
    fetch(configUrl, { mode: 'cors' }),
    fetch(apiUrl, { mode: 'cors' }),
  ]);

  if (configSettled.status === 'rejected') {
    throw new Error(
      'Could not reach Hugging Face directly (network or CORS blocked). Click "Paste config.json" to import manually.',
    );
  }

  const response = configSettled.value;
  if (response.status === 401 || response.status === 403) {
    throw new Error(
      `Repo "${repoId}" is gated on Hugging Face. Copy its config.json from your browser and use "Paste config.json".`,
    );
  }
  if (!response.ok) {
    throw new Error(`Hugging Face returned HTTP ${response.status} for "${repoId}/config.json".`);
  }

  const json = await response.json();

  let hubMeta: HfHubMetadata | undefined;
  if (apiSettled.status === 'fulfilled' && apiSettled.value.ok) {
    try {
      const apiJson = (await apiSettled.value.json()) as Record<string, unknown>;
      const st = asObj(apiJson.safetensors);
      const stTotal = posNum(st?.total);
      const stParams = asObj(st?.parameters) as Record<string, number> | null;
      if (stTotal || stParams) {
        hubMeta = {
          safetensorsTotal: stTotal,
          safetensorsDtypes: stParams ?? undefined,
        };
      }
    } catch {
      // Optional metadata enhancement; ignore API JSON parse errors
    }
  }

  return parseHuggingFaceConfigJson(json, repoId, hubMeta);
}
