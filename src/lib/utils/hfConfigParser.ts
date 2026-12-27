// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Pure Hugging Face config.json + Hub API parser for auto-configuring any open-weight LLM.
// Supports dense Transformers, MoE (Mixtral, Qwen3/3.5/4 MoE, Llama 4, DeepSeek V2/V3/V4/R1,
// gpt-oss, Unlimited-SVG), MLA (kv_lora_rank + qk_rope_head_dim), Sliding Window Attention
// (Gemma 3/4, Mistral), Hybrid SSM/Linear Attention (Nemotron-H, Granite 4 H, Qwen3-Next/3.5,
// Jamba, LFM2/3, Kimi Linear), and exact safetensors total parameter counts from the HF Hub API.

import { decodeObject, fetchImportJson, fetchRange, withDeadline } from './hfImportReader';
import {
  BASALT_REPO,
  basaltSpec,
  isBasaltRepo,
  unsupportedBasalt,
  verifiedBasaltPacks,
} from './hfBasalt';
import { mistralArchiveBytes, mistralConfig } from './hfMistral';
import { resolveHfSource } from './hfImportSource';
import {
  round1,
  round2,
  round3,
  type AttentionType,
  type CustomModelSpec,
  type LabQuantId,
  type QuantId,
} from './llmVramEngine';

export interface SafetensorsTensorMeta {
  readonly dtype: string;
  readonly shape: readonly number[];
  readonly data_offsets?: readonly [number, number];
}

export interface SafetensorsBucketSummary {
  readonly params: number;
  readonly bytes: number;
}

export interface SafetensorsHeaderAnalysis {
  readonly logicalParams: number;
  readonly totalBytes: number;
  readonly logicalByDtype: Readonly<Record<string, number>>;
  readonly hasNvfp4ScalePattern: boolean;
  readonly packedFp4LogicalParams: number;
  readonly buckets: {
    readonly sparseLookupTables: SafetensorsBucketSummary & {
      readonly layerIds: readonly number[];
      readonly cliPattern?: string;
      readonly labelKind?: 'engram' | 'ngram' | 'ple' | 'sparse';
      readonly nativeBpw?: number;
    };
    readonly nonLayer: SafetensorsBucketSummary;
    readonly transformerLayers: SafetensorsBucketSummary & {
      readonly layerCount: number;
      readonly avgLayerBytes: number;
      readonly perLayerBytes: Readonly<Record<number, number>>;
    };
    readonly routedExperts: SafetensorsBucketSummary;
    readonly other: SafetensorsBucketSummary;
  };
  readonly mtp?: SafetensorsBucketSummary & {
    readonly detectedHeads: number;
  };
}

export interface HfHubMetadata {
  readonly safetensorsTotal?: number;
  readonly safetensorsDtypes?: Readonly<Record<string, number>>;
  readonly safetensorsTotalBytes?: number;
  readonly hfQuantConfig?: Readonly<Record<string, unknown>>;
  readonly safetensorsTensorNames?: readonly string[];
  readonly safetensorsHeader?: Readonly<Record<string, SafetensorsTensorMeta>>;
}

export interface HfParseResult {
  readonly spec: CustomModelSpec;
  readonly maxContext?: number;
  readonly detectedQuantId?: QuantId;
  readonly detectedLabQuantId?: LabQuantId;
  readonly detectedNotes: readonly string[];
  readonly estimateNotice?: string;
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

const HF_SLUG_SEGMENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

export function normalizeHfRepoId(input: string): string {
  let clean = input.trim();
  const isHfUrl = /^(https?:\/\/)?(www\.)?huggingface\.co\//i.test(clean);
  if (isHfUrl) {
    // Strip query string / fragment and common subpaths only from pasted Hugging Face URLs
    clean = clean.replace(/[?#].*$/, '');
    clean = clean.replace(/^(https?:\/\/)?(www\.)?huggingface\.co\//i, '');
    clean = clean.replace(/\/(blob|raw|tree|resolve)\/[^/]+(\/.*)?$/i, '');
    clean = clean.replace(/\/(discussions|community|commits|settings)(\/.*)?$/i, '');
  }
  clean = clean.replace(/\/(?:config|params)\.json$/i, '');
  clean = clean.replace(/^\/+|\/+$/g, '');
  return clean;
}

export function validateHfRepoInput(input: string): { ok: true; repoId: string } | { ok: false; error: string } {
  const raw = input.trim();
  if (!raw) {
    return {
      ok: false,
      error:
        'Paste a Hugging Face Repo ID (like Qwen/Qwen3.5-35B-A3B) or full huggingface.co URL.',
    };
  }
  if (raw.startsWith('{') || raw.startsWith('[')) {
    return {
      ok: false,
      error:
        'That looks like raw JSON. Choose "Paste JSON instead" to use a local configuration.',
    };
  }
  if (/^https?:\/\//i.test(raw) && !/^https?:\/\/(www\.)?huggingface\.co\//i.test(raw)) {
    return {
      ok: false,
      error:
        'Only Hugging Face Repo IDs (org/model) or huggingface.co URLs are supported.',
    };
  }

  const clean = normalizeHfRepoId(raw);
  if (/^(datasets|spaces|docs|collections|models|organizations)\//i.test(clean)) {
    return {
      ok: false,
      error:
        'That looks like a Hugging Face dataset, space, or docs link. Paste a model Repo ID in org/model format instead.',
    };
  }
  if (/\s/.test(clean)) {
    return {
      ok: false,
      error:
        'Repo IDs cannot contain spaces. Use the copy button next to the model title on Hugging Face (e.g. Qwen/Qwen3.5-35B-A3B).',
    };
  }

  const parts = clean.split('/');
  if (parts.length !== 2) {
    return {
      ok: false,
      error:
        parts.length < 2
          ? `Incomplete Repo ID "${raw}": include both owner and model name (org/model), e.g. Qwen/Qwen3.5-35B-A3B.`
          : `Invalid Repo ID "${raw}": expected org/model format (e.g. nvidia/Gemma-4-26B-A4B-NVFP4).`,
    };
  }

  const [org, modelName] = parts;
  if (
    !org ||
    !modelName ||
    org === '.' ||
    org === '..' ||
    modelName === '.' ||
    modelName === '..' ||
    !HF_SLUG_SEGMENT_RE.test(org) ||
    !HF_SLUG_SEGMENT_RE.test(modelName)
  ) {
    return {
      ok: false,
      error: `Invalid Repo ID "${clean}": check for missing or stray characters (expected org/model, e.g. Qwen/Qwen3.5-35B-A3B).`,
    };
  }

  return { ok: true, repoId: `${org}/${modelName}` };
}

function dtypeByteSize(dtype: string): number {
  switch (dtype.toUpperCase()) {
    case 'F64':
    case 'I64':
    case 'U64':
      return 8;
    case 'F32':
    case 'I32':
    case 'U32':
      return 4;
    case 'F16':
    case 'BF16':
    case 'I16':
    case 'U16':
      return 2;
    case 'F8_E4M3':
    case 'F8_E5M2':
    case 'I8':
    case 'U8':
    case 'UINT8':
    case 'BOOL':
      return 1;
    case 'FP4':
    case 'F4':
      return 0.5;
    default:
      return 2;
  }
}

const SCALE_TENSOR_RE =
  /(?:^|[._])(weight_scale|weight_scale_2|input_scale|output_scale|k_scale|v_scale|q_scale|scale_inv|scales|qzeros|g_idx|zero_point)$/i;

const SPARSE_TABLE_TENSOR_RE =
  /engram|ngram|embed_tokens_per_layer|per_layer.*emb|(?:^|[._])ple(?:[._]|$)/i;

const WORD_EMBED_OR_HEAD_RE =
  /(?:^|[._])(embed_tokens|lm_head|wte|wpe|word_embeddings|tok_embeddings|embed_out)(?:[._]|$)|(?:^|\.)shared\.weight$/i;

const NON_LAYER_TENSOR_RE =
  /(?:^|\.)(visual|vision_tower|vision_model|vision_encoder|vision|embed_vision|multi_modal_projector|mm_projector|merger|image_newline|audio_tower|audio_model|audio_encoder|audio|embed_audio|mtp|nextn)(?:\.|$)|(?:^|[._])(embed_tokens|lm_head|wte|wpe|word_embeddings|tok_embeddings|embed_out)(?:[._]|$)|(?:^|\.)shared\.weight$/i;

const TRANSFORMER_LAYER_INDEX_RE = /(?:^|\.)(?:layers|blocks|h)\.(\d+)\./i;

const SHARED_EXPERT_TENSOR_RE = /(?:^|[._])shared_experts?(?:[._]|$)/i;
const ROUTED_EXPERT_TENSOR_RE =
  /(?:^|\.)(?:experts|routed_experts|switch_mlp)(?:\.|$)|(?:^|[._])ffn_(?:gate|up|down)_exps(?:[._]|$)/i;
const EXPERT_ROUTER_EXCLUDE_RE = /(?:^|\.)(?:router|gate_router)(?:\.|$)/i;

const SPARSE_LARGE_2D_THRESHOLD = 1_500_000_000;

function isScaleTensorName(name: string): boolean {
  return SCALE_TENSOR_RE.test(name);
}

function tensorBaseName(name: string): string {
  return name
    .replace(SCALE_TENSOR_RE, '')
    .replace(/(\.weight|\.qweight|_blocks|\.)+$/i, '');
}

/**
 * Dynamically inspects a safetensors JSON header (or merged multi-shard tensor map):
 * - Identifies packed 4-bit uint8 weight tensors via matching *_weight_scale / *_weight_scale_2 companions or FP4 config
 * - Counts logical params = 2 * prod(shape) for packed FP4x2 uint8 weight tensors
 * - Excludes scale/metadata tensors from logical parameter count
 * - Sums exact byte sizes across ALL tensors (including all scale tensors) for exact native VRAM sizing
 * - Classifies every tensor dynamically into 4 buckets:
 *     1. sparseLookupTables (engram / ngram / per_layer_emb / ple OR any 2D embedding table > 1.5B excl. embed_tokens/lm_head)
 *     2. nonLayer (embed_tokens, lm_head, visual/vision_tower, audio_tower, mtp/nextn)
 *     3. transformerLayers (remaining tensors grouped by /layers.(\d+)./ for exact per-layer weights)
 *     4. other (final norms / misc scalars)
 */
export function analyzeSafetensorsHeader(
  header: Readonly<Record<string, SafetensorsTensorMeta>>,
  isFp4Config = false,
): SafetensorsHeaderAnalysis {
  const entries = Object.entries(header).filter(([k]) => k !== '__metadata__');
  const nameSet = new Set(entries.map(([k]) => k));
  const hasWeightScale2 = entries.some(([k]) => /(?:^|[._])weight_scale_2$/i.test(k));
  const hasInputScale = entries.some(([k]) => /(?:^|[._])input_scale$/i.test(k));
  const hasFp8WeightScale = entries.some(
    ([k, v]) => /(?:^|[._])weight_scale$/i.test(k) && v.dtype.toUpperCase().startsWith('F8'),
  );
  const hasU8Weight = entries.some(
    ([k, v]) =>
      !isScaleTensorName(k) && (v.dtype.toUpperCase() === 'U8' || v.dtype.toUpperCase() === 'UINT8'),
  );
  const hasNvfp4ScalePattern = hasU8Weight && (hasWeightScale2 || (hasFp8WeightScale && hasInputScale));

  // Pre-pass: detect any large (> 1.5B params) 2D sparse embedding table that isn't embed_tokens / lm_head,
  // so both the table weight and any companion scale tensors route into sparseLookupTables together.
  const large2DSparseBases = new Set<string>();
  for (const [name, meta] of entries) {
    if (!meta || !Array.isArray(meta.shape) || typeof meta.dtype !== 'string') continue;
    if (isScaleTensorName(name) || meta.shape.length !== 2) continue;
    if (WORD_EMBED_OR_HEAD_RE.test(name) && !SPARSE_TABLE_TENSOR_RE.test(name)) continue;
    const elems = meta.shape.reduce(
      (prod, dim) => prod * (typeof dim === 'number' && Number.isFinite(dim) && dim > 0 ? dim : 1),
      1,
    );
    const dtypeKey = meta.dtype.toUpperCase();
    const isU8 = dtypeKey === 'U8' || dtypeKey === 'UINT8';
    const base = tensorBaseName(name);
    const hasFp4ScaleCompanion =
      nameSet.has(`${base}.weight_scale`) ||
      nameSet.has(`${base}.weight_scale_2`) ||
      nameSet.has(`${base}_weight_scale`) ||
      nameSet.has(`${base}_weight_scale_2`) ||
      nameSet.has(`${base}_scales`);
    const isPacked4Bit = isU8 && (hasFp4ScaleCompanion || isFp4Config || hasNvfp4ScalePattern);
    const logicalElems = isPacked4Bit ? elems * 2 : elems;
    if (logicalElems > SPARSE_LARGE_2D_THRESHOLD) {
      large2DSparseBases.add(base);
    }
  }

  let logicalParams = 0;
  let totalBytes = 0;
  let packedFp4LogicalParams = 0;
  const logicalByDtype: Record<string, number> = {};

  let sparseParams = 0;
  let sparseBytes = 0;
  const sparseLayerIds = new Set<number>();
  let sawEngram = false;
  let sawNgram = false;
  let sawPle = false;

  let nonLayerParams = 0;
  let nonLayerBytes = 0;

  let transformerLayersParams = 0;
  let transformerLayersBytes = 0;
  const perLayerBytes: Record<number, number> = {};

  let routedExpertsParams = 0;
  let routedExpertsBytes = 0;

  let otherParams = 0;
  let otherBytes = 0;

  let mtpParams = 0;
  let mtpBytes = 0;
  const mtpHeadIndices = new Set<number>();
  const MTP_TENSOR_RE = /(?:^|\.)(mtp|nextn)(?:\.|$)/i;
  const MTP_INDEX_RE = /(?:^|\.)(?:mtp|nextn)\.(?:layers\.)?(\d+)\./i;

  for (const [name, meta] of entries) {
    if (!meta || !Array.isArray(meta.shape) || typeof meta.dtype !== 'string') continue;
    const elems = meta.shape.reduce(
      (prod, dim) => prod * (typeof dim === 'number' && Number.isFinite(dim) && dim > 0 ? dim : 1),
      1,
    );
    const dtypeKey = meta.dtype.toUpperCase();
    const bytes =
      Array.isArray(meta.data_offsets) &&
      typeof meta.data_offsets[0] === 'number' &&
      typeof meta.data_offsets[1] === 'number'
        ? Math.max(0, meta.data_offsets[1] - meta.data_offsets[0])
        : Math.round(elems * dtypeByteSize(dtypeKey));
    totalBytes += bytes;

    const isScale = isScaleTensorName(name);
    const base = tensorBaseName(name);
    let addedLogical = 0;

    if (!isScale) {
      const isU8 = dtypeKey === 'U8' || dtypeKey === 'UINT8';
      const hasFp4ScaleCompanion =
        nameSet.has(`${base}.weight_scale`) ||
        nameSet.has(`${base}.weight_scale_2`) ||
        nameSet.has(`${base}_weight_scale`) ||
        nameSet.has(`${base}_weight_scale_2`) ||
        nameSet.has(`${base}_scales`);

      const isPacked4Bit = isU8 && (hasFp4ScaleCompanion || isFp4Config || hasNvfp4ScalePattern);
      addedLogical = isPacked4Bit ? elems * 2 : elems;
      logicalParams += addedLogical;
      if (isPacked4Bit) packedFp4LogicalParams += addedLogical;
      logicalByDtype[dtypeKey] = (logicalByDtype[dtypeKey] ?? 0) + addedLogical;
    }

    // 4-bucket classification (assigns scale bytes to the same bucket as their parent weight tensor)
    const isSparseByName = SPARSE_TABLE_TENSOR_RE.test(name);
    const isSparseBySize = large2DSparseBases.has(base);
    if (isSparseByName || isSparseBySize) {
      sparseParams += addedLogical;
      sparseBytes += bytes;
      if (/engram/i.test(name)) sawEngram = true;
      else if (/ngram/i.test(name)) sawNgram = true;
      else if (/embed_tokens_per_layer|per_layer.*emb|(?:^|[._])ple(?:[._]|$)/i.test(name)) {
        sawPle = true;
      }
      const lm = name.match(TRANSFORMER_LAYER_INDEX_RE);
      if (lm) sparseLayerIds.add(Number(lm[1]));
    } else if (NON_LAYER_TENSOR_RE.test(name)) {
      nonLayerParams += addedLogical;
      nonLayerBytes += bytes;
      if (MTP_TENSOR_RE.test(name)) {
        mtpParams += addedLogical;
        mtpBytes += bytes;
        const mm = name.match(MTP_INDEX_RE);
        mtpHeadIndices.add(mm ? Number(mm[1]) : 0);
      }
    } else {
      const lm = name.match(TRANSFORMER_LAYER_INDEX_RE);
      if (lm) {
        const layerIdx = Number(lm[1]);
        transformerLayersParams += addedLogical;
        transformerLayersBytes += bytes;
        perLayerBytes[layerIdx] = (perLayerBytes[layerIdx] ?? 0) + bytes;
        if (
          ROUTED_EXPERT_TENSOR_RE.test(name) &&
          !SHARED_EXPERT_TENSOR_RE.test(name) &&
          !EXPERT_ROUTER_EXCLUDE_RE.test(name)
        ) {
          routedExpertsParams += addedLogical;
          routedExpertsBytes += bytes;
        }
      } else {
        otherParams += addedLogical;
        otherBytes += bytes;
      }
    }
  }

  const sortedSparseLayerIds = Array.from(sparseLayerIds).sort((a, b) => a - b);
  const sparseLabelKind: 'engram' | 'ngram' | 'ple' | 'sparse' | undefined =
    sparseParams > 0
      ? sawEngram
        ? 'engram'
        : sawNgram
          ? 'ngram'
          : sawPle
            ? 'ple'
            : 'sparse'
      : undefined;
  const sparseCliPattern =
    sparseLabelKind === 'engram'
      ? '.*engram.*'
      : sparseLabelKind === 'ngram' || sparseLabelKind === 'ple' || sparseLabelKind === 'sparse'
        ? 'per_layer_token_embd'
        : undefined;
  const sparseNativeBpw =
    sparseParams > 1e7 && sparseBytes > 1e7
      ? round2((sparseBytes * 8) / sparseParams)
      : undefined;

  const layerCount = Object.keys(perLayerBytes).length;
  const avgLayerBytes = layerCount > 0 ? transformerLayersBytes / layerCount : 0;

  return {
    logicalParams,
    totalBytes,
    logicalByDtype,
    hasNvfp4ScalePattern,
    packedFp4LogicalParams,
    buckets: {
      sparseLookupTables: {
        params: sparseParams,
        bytes: sparseBytes,
        layerIds: sortedSparseLayerIds,
        cliPattern: sparseCliPattern,
        labelKind: sparseLabelKind,
        nativeBpw: sparseNativeBpw,
      },
      nonLayer: {
        params: nonLayerParams,
        bytes: nonLayerBytes,
      },
      transformerLayers: {
        params: transformerLayersParams,
        bytes: transformerLayersBytes,
        layerCount,
        avgLayerBytes,
        perLayerBytes,
      },
      routedExperts: {
        params: routedExpertsParams,
        bytes: routedExpertsBytes,
      },
      other: {
        params: otherParams,
        bytes: otherBytes,
      },
    },
    ...(mtpParams > 0 || mtpBytes > 0
      ? {
          mtp: {
            params: mtpParams,
            bytes: mtpBytes,
            detectedHeads: Math.max(1, mtpHeadIndices.size),
          },
        }
      : {}),
  };
}

interface QuantInspection {
  readonly qMethod: string;
  readonly expertDtype: string;
  readonly block32: boolean;
  readonly isNvfp4: boolean;
  readonly isMxfp4: boolean;
  readonly isPackedFp4: boolean;
  readonly isGptq: boolean;
  readonly isAwq: boolean;
  readonly isFp8: boolean;
  readonly isExl3: boolean;
  readonly exl3Bpw?: number;
  readonly isMlxQuant: boolean;
  readonly mlxBits?: number;
  readonly mlxGroupSize?: number;
  readonly fp4GroupSize: number;
}

function inspectQuantizationSignals(
  root: Record<string, unknown>,
  cfg: Record<string, unknown>,
  hubMeta?: HfHubMetadata,
  headerAnalysis?: SafetensorsHeaderAnalysis,
): QuantInspection {
  const qCfg = asObj(cfg.quantization_config) ?? asObj(root.quantization_config);
  const mlxQuantCfg = asObj(root.quantization) ?? asObj(cfg.quantization);
  const exl3Cfg = asObj(root.exl3_config) ?? asObj(qCfg?.exl3);
  const hfQuantRoot = asObj(hubMeta?.hfQuantConfig);
  const hfQuantInner = asObj(hfQuantRoot?.quantization) ?? hfQuantRoot;

  const qMethod = typeof qCfg?.quant_method === 'string' ? qCfg.quant_method.toLowerCase() : '';
  const expertDtype = typeof qCfg?.expert_dtype === 'string' ? qCfg.expert_dtype.toLowerCase() : '';
  const scaleFmt = typeof qCfg?.scale_fmt === 'string' ? qCfg.scale_fmt.toLowerCase() : '';
  const topFormat = typeof qCfg?.format === 'string' ? qCfg.format.toLowerCase() : '';
  const quantAlgo = String(qCfg?.quant_algo ?? hfQuantInner?.quant_algo ?? '').toLowerCase();
  const mlxMode = typeof mlxQuantCfg?.mode === 'string' ? mlxQuantCfg.mode.toLowerCase() : '';
  const mlxBits = posNum(mlxQuantCfg?.bits);
  const mlxGroupSize = posNum(mlxQuantCfg?.group_size);
  const isMlxMxfp4 = Boolean(mlxQuantCfg && mlxMode.includes('mxfp4'));
  const isMlxQuant = Boolean(mlxQuantCfg && mlxBits && !isMlxMxfp4);
  const isExl3 = Boolean(qMethod.includes('exl3') || topFormat.includes('exl3') || exl3Cfg);
  const exl3Bpw =
    posNum(qCfg?.bpw) ??
    posNum(exl3Cfg?.bpw) ??
    posNum(qCfg?.bits) ??
    posNum(exl3Cfg?.bits);

  let groupFormatNvfp4 = false;
  let groupFormatMxfp4 = false;
  let groupFloat4 = false;
  let groupFloat8 = false;
  let groupSize: number | undefined = posNum(hfQuantInner?.group_size) ?? posNum(qCfg?.group_size);

  const configGroups = asObj(qCfg?.config_groups);
  if (configGroups) {
    for (const grpRaw of Object.values(configGroups)) {
      const grp = asObj(grpRaw);
      if (!grp) continue;
      const gFmt = typeof grp.format === 'string' ? grp.format.toLowerCase() : '';
      if (gFmt.includes('nvfp4')) groupFormatNvfp4 = true;
      if (gFmt.includes('mxfp4')) groupFormatMxfp4 = true;
      const w = asObj(grp.weights);
      if (w) {
        const wType = typeof w.type === 'string' ? w.type.toLowerCase() : '';
        const wBits = posNum(w.num_bits);
        const wGroup = posNum(w.group_size);
        const wScaleDtype = typeof w.scale_dtype === 'string' ? w.scale_dtype.toLowerCase() : '';
        if (wType === 'float' && wBits === 4) {
          groupFloat4 = true;
          if (wGroup) groupSize = wGroup;
          if (wGroup === 16 || wScaleDtype.includes('float8')) groupFormatNvfp4 = true;
          else if (wGroup === 32) groupFormatMxfp4 = true;
        } else if (wType === 'float' && wBits === 8) {
          groupFloat8 = true;
        }
      }
    }
  }

  // ModelOpt MIXED_PRECISION quantized_layers scan (breaks immediately on first NVFP4/MXFP4 hit)
  let quantizedLayerNvfp4 = false;
  let quantizedLayerMxfp4 = false;
  const qLayers = asObj(qCfg?.quantized_layers) ?? asObj(hfQuantInner?.quantized_layers);
  if (qLayers && !groupFormatNvfp4 && !groupFormatMxfp4) {
    let checked = 0;
    for (const layerVal of Object.values(qLayers)) {
      const lo = asObj(layerVal);
      const algo = typeof lo?.quant_algo === 'string' ? lo.quant_algo.toLowerCase() : '';
      if (algo.includes('nvfp4')) {
        quantizedLayerNvfp4 = true;
        if (posNum(lo?.group_size)) groupSize = posNum(lo?.group_size);
        break;
      }
      if (algo.includes('mxfp4')) {
        quantizedLayerMxfp4 = true;
        if (posNum(lo?.group_size)) groupSize = posNum(lo?.group_size);
        break;
      }
      checked++;
      if (checked > 2500) break;
    }
  }

  // Safetensors tensor-name pattern detection (*_weight_scale_2 / *_input_scale)
  const tensorNames = hubMeta?.safetensorsTensorNames;
  const hasTensorNameNvfp4 = Boolean(
    headerAnalysis?.hasNvfp4ScalePattern ||
      (tensorNames &&
        tensorNames.some((n) => /(?:^|[._])weight_scale_2$/i.test(n))),
  );

  const block32 =
    scaleFmt === 'ue8m0' ||
    groupSize === 32 ||
    (Array.isArray(qCfg?.weight_block_size) && qCfg.weight_block_size[0] === 32);

  const isNvfp4 =
    qMethod.includes('nvfp4') ||
    quantAlgo === 'nvfp4' ||
    topFormat.includes('nvfp4') ||
    groupFormatNvfp4 ||
    quantizedLayerNvfp4 ||
    hasTensorNameNvfp4 ||
    (groupFloat4 && !block32 && !groupFormatMxfp4 && qMethod === 'modelopt');

  const isMxfp4 =
    !isNvfp4 &&
    (qMethod.includes('mxfp4') ||
      quantAlgo === 'mxfp4' ||
      topFormat.includes('mxfp4') ||
      groupFormatMxfp4 ||
      quantizedLayerMxfp4 ||
      isMlxMxfp4 ||
      (groupFloat4 && block32));

  const isPackedFp4 =
    isNvfp4 || isMxfp4 || expertDtype.includes('fp4') || qMethod.includes('fp4') || groupFloat4;

  const isGptq = qMethod.includes('gptq');
  const isAwq = !isGptq && qMethod.includes('awq');
  const isFp8 =
    qMethod === 'fp8' ||
    qMethod.includes('fbgemm_fp8') ||
    quantAlgo === 'fp8' ||
    (!isPackedFp4 && groupFloat8);

  const fp4GroupSize = groupSize ?? (isMxfp4 || block32 ? 32 : 16);

  return {
    qMethod,
    expertDtype,
    block32,
    isNvfp4,
    isMxfp4,
    isPackedFp4,
    isGptq,
    isAwq,
    isFp8,
    isExl3,
    exl3Bpw,
    isMlxQuant,
    mlxBits,
    mlxGroupSize,
    fp4GroupSize,
  };
}

function detectNativeQuant(
  qSignals: QuantInspection,
  logicalTotalParams: number,
  logicalDtypes?: Readonly<Record<string, number>>,
  exactTotalBytes?: number,
): {
  quantId?: QuantId;
  labQuantId?: LabQuantId;
  nativeQuantLabel?: string;
  nativeWeightsBpw?: number;
  expertBpw?: number;
  nonExpertBpw?: number;
  note?: string;
} {
  const {
    qMethod,
    expertDtype,
    block32,
    isNvfp4,
    isMxfp4,
    isPackedFp4,
    isGptq,
    isAwq,
    isFp8,
    isExl3,
    exl3Bpw,
    isMlxQuant,
    mlxBits,
    mlxGroupSize,
  } = qSignals;

  // Exact effective bits-per-weight from summed safetensors byte sizes (including all scale tensors)
  let exactAvgBpw: number | undefined;
  let exactGiB: number | undefined;
  if (exactTotalBytes && exactTotalBytes > 1e7 && logicalTotalParams > 1e7) {
    const rawBpw = (exactTotalBytes * 8) / logicalTotalParams;
    if (rawBpw >= 2.0 && rawBpw <= 36.0) {
      exactAvgBpw = round2(rawBpw);
      exactGiB = round1(exactTotalBytes / 1024 ** 3);
    }
  }

  const dt = logicalDtypes;
  const total = dt ? Object.values(dt).reduce((s, c) => s + (Number.isFinite(c) && c > 0 ? c : 0), 0) : 0;
  const bf16Count = dt ? (dt['BF16'] ?? 0) + (dt['F16'] ?? 0) : 0;
  const f32Count = dt ? dt['F32'] ?? 0 : 0;
  const fp8Count = dt ? (dt['F8_E4M3'] ?? 0) + (dt['F8_E5M2'] ?? 0) : 0;
  const packedIntCount = dt ? (dt['I8'] ?? 0) + (dt['U8'] ?? 0) + (dt['FP4'] ?? 0) + (dt['F4'] ?? 0) : 0;

  // 0. Explicit MLX affine quantization (config.json top-level "quantization": { bits, group_size }) & EXL3
  if (isMlxQuant && mlxBits) {
    const gSize = mlxGroupSize ?? 64;
    const estMlxBpw = exactAvgBpw ?? round2(mlxBits + 32 / Math.max(16, gSize));
    const labQuantId: LabQuantId =
      mlxBits >= 8 ? 'mlx_8bit' : mlxBits >= 6 ? 'mlx_6bit' : 'mlx_4bit';
    return {
      quantId: 'native',
      labQuantId,
      nativeQuantLabel: `MLX ${mlxBits}-bit`,
      nativeWeightsBpw: estMlxBpw,
      expertBpw: estMlxBpw,
      nonExpertBpw: estMlxBpw,
      note:
        exactAvgBpw && exactGiB
          ? `Native MLX ${mlxBits}-bit (g=${gSize}, ${exactGiB} GiB exact safetensors · ${exactAvgBpw} bpw)`
          : `Native MLX ${mlxBits}-bit (g=${gSize}, ~${estMlxBpw} bpw)`,
    };
  }
  if (isExl3) {
    const resolvedBpw = round2(exl3Bpw ?? exactAvgBpw ?? 4.0);
    const labQuantId: LabQuantId =
      resolvedBpw >= 5.2 ? 'exl3_6bpw' : resolvedBpw >= 3.5 ? 'exl3_4bpw' : 'exl3_3bpw';
    return {
      quantId: 'native',
      labQuantId,
      nativeQuantLabel: `EXL3 ${round1(resolvedBpw)}bpw`,
      nativeWeightsBpw: resolvedBpw,
      expertBpw: resolvedBpw,
      nonExpertBpw: Math.max(resolvedBpw, 6.0),
      note:
        exactAvgBpw && exactGiB
          ? `Native EXL3 (${exactGiB} GiB exact safetensors · ${resolvedBpw} bpw)`
          : `Native EXL3 QTIP trellis weights (~${resolvedBpw} bpw)`,
    };
  }

  // 1. Explicit NVFP4 checkpoints (ModelOpt NVFP4 / MIXED_PRECISION NVFP4, compressed-tensors nvfp4-pack-quantized, or *_weight_scale_2 pattern)
  if (isNvfp4) {
    const nonExpertBpw = total > 0 && fp8Count >= bf16Count ? 8.06 : 16;
    return {
      quantId: 'nvfp4',
      nativeWeightsBpw: exactAvgBpw,
      expertBpw: 4.5,
      nonExpertBpw,
      note:
        exactAvgBpw && exactGiB
          ? `Native NVFP4 (${exactGiB} GiB exact safetensors · ${exactAvgBpw} bpw avg)`
          : 'Native NVFP4 weights (~4.5 bpw)',
    };
  }

  // 2. Explicit GPTQ vs AWQ distinction (never label GPTQ repos as AWQ)
  if (isGptq) {
    return {
      quantId: 'gptq',
      nativeWeightsBpw: exactAvgBpw,
      expertBpw: 4.5,
      nonExpertBpw: 16,
      note:
        exactAvgBpw && exactGiB
          ? `Native GPTQ-Int4 (${exactGiB} GiB exact safetensors · ${exactAvgBpw} bpw avg)`
          : 'Native GPTQ-Int4 weights (~4.5 bpw)',
    };
  }
  if (isAwq) {
    return {
      quantId: 'awq',
      nativeWeightsBpw: exactAvgBpw,
      expertBpw: 4.5,
      nonExpertBpw: 16,
      note:
        exactAvgBpw && exactGiB
          ? `Native AWQ 4-bit (${exactGiB} GiB exact safetensors · ${exactAvgBpw} bpw avg)`
          : 'Native AWQ 4-bit weights (~4.5 bpw)',
    };
  }

  // 3. Mixed-precision native safetensors calculation (e.g. DeepSeek-V4.1-Flash MXFP4 experts + MXFP8 Engram/attn + BF16 embeds)
  if (dt && total > 0) {
    const fp8Bpw = block32 ? 8.25 : 8.06;
    const packedBpw = isPackedFp4 ? 4.25 : 8.25;

    const isMixedQuant =
      (expertDtype.includes('fp4') && (qMethod === 'fp8' || fp8Count / total >= 0.1)) ||
      (packedIntCount / total >= 0.15 && fp8Count / total >= 0.15) ||
      (packedIntCount / total >= 0.15 && bf16Count / total >= 0.15 && !isMxfp4);

    if (isMixedQuant) {
      const totalBits =
        bf16Count * 16 + f32Count * 32 + fp8Count * fp8Bpw + packedIntCount * packedBpw;
      const fallbackAvgBpw = round2(totalBits / total);
      const avgBpw = exactAvgBpw ?? fallbackAvgBpw;
      const dispGiB = exactGiB ?? round1(totalBits / 8 / 1024 ** 3);
      const label =
        isPackedFp4 && fp8Count / total >= 0.1
          ? 'MXFP4 + FP8'
          : isPackedFp4
            ? 'MXFP4 + BF16'
            : 'Mixed Native';
      return {
        quantId: 'native',
        nativeQuantLabel: label,
        nativeWeightsBpw: avgBpw,
        expertBpw: packedBpw,
        nonExpertBpw: fp8Count >= bf16Count ? fp8Bpw : 16,
        note: `Native ${label} (${avgBpw} bpw avg, ~${dispGiB} GiB)`,
      };
    }

    if (fp8Count / total >= 0.6) {
      return {
        quantId: 'fp8',
        nativeWeightsBpw: exactAvgBpw,
        note:
          exactAvgBpw && exactGiB
            ? `Native FP8 safetensors (${exactGiB} GiB · ${exactAvgBpw} bpw)`
            : 'Native FP8 safetensors',
      };
    }
    if (packedIntCount / total >= 0.6 && isPackedFp4) {
      return {
        quantId: 'mxfp4',
        nativeWeightsBpw: exactAvgBpw,
        expertBpw: 4.25,
        nonExpertBpw: 16,
        note:
          exactAvgBpw && exactGiB
            ? `Native MXFP4 (${exactGiB} GiB exact safetensors · ${exactAvgBpw} bpw avg)`
            : 'Native MXFP4 safetensors',
      };
    }
    if (f32Count / total >= 0.8) {
      return { quantId: 'fp32', note: 'Native FP32 safetensors' };
    }
  }

  if (isMxfp4) {
    return {
      quantId: 'mxfp4',
      nativeWeightsBpw: exactAvgBpw,
      expertBpw: 4.25,
      nonExpertBpw: 16,
      note:
        exactAvgBpw && exactGiB
          ? `Native MXFP4 (${exactGiB} GiB · ${exactAvgBpw} bpw)`
          : 'Native MXFP4 weights (4.25 bpw)',
    };
  }
  if (qMethod.includes('fp4') || isPackedFp4) {
    const id: QuantId = block32 ? 'mxfp4' : 'nvfp4';
    return {
      quantId: id,
      nativeWeightsBpw: exactAvgBpw,
      expertBpw: block32 ? 4.25 : 4.5,
      nonExpertBpw: 16,
      note: `Native ${block32 ? 'MXFP4' : 'NVFP4'} weights`,
    };
  }
  if (isFp8) {
    if (expertDtype.includes('fp4')) {
      return {
        quantId: 'native',
        nativeQuantLabel: 'MXFP4 + FP8',
        nativeWeightsBpw: exactAvgBpw ?? 5.35,
        expertBpw: 4.25,
        nonExpertBpw: 8.25,
        note: 'Native MXFP4 experts + FP8 dense/tables',
      };
    }
    return {
      quantId: 'fp8',
      nativeWeightsBpw: exactAvgBpw,
      note: 'Native FP8 weights',
    };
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
    total = vLayers * (4 * vHidden * vHidden + 3 * vHidden * vInter);
  }
  return total;
}

function estimateAudioEncoderParams(root: Record<string, unknown>): number {
  const aCfg = asObj(root.audio_config);
  if (!aCfg) return 0;
  const aLayers = posNum(aCfg.num_hidden_layers) ?? posNum(aCfg.layers) ?? 12;
  const aHidden = posNum(aCfg.hidden_size) ?? posNum(aCfg.d_model);
  if (!aHidden) return 0;
  const aInter = posNum(aCfg.intermediate_size) ?? aHidden * 4;
  // Conformer audio blocks use Macaron dual-FFN + self-attention + conv subsampling (~2x FFN + attn)
  return aLayers * (4 * aHidden * aHidden + 6 * aHidden * aInter);
}

export function parseHuggingFaceConfigJson(
  rawJson: unknown,
  repoLabel?: string,
  hubMeta?: HfHubMetadata,
): HfParseResult {
  if (!rawJson || typeof rawJson !== 'object') {
    throw new Error('Invalid JSON object: expected a Hugging Face config.json payload.');
  }

  const input = rawJson as Record<string, unknown>;
  const mistral =
    input.dim != null && input.n_layers != null && !input.num_hidden_layers && !input.text_config
      ? mistralConfig(input, repoLabel)
      : undefined;
  const root = mistral?.config ?? input;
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

  const notes: string[] = mistral ? ['Mistral params.json'] : [];

  // Detect MLA (DeepSeek V2/V3/V4/R1, Kimi K2/K3, GLM-5, Motif) & CSA2 Cross-Layer Sparse KV (DeepSeek-V4.1)
  const kvLoraRank = posNum(cfg.kv_lora_rank) ?? posNum(root.kv_lora_rank);
  const explicitQkRope = num(cfg.qk_rope_head_dim) ?? num(root.qk_rope_head_dim);
  const isNoPeMla =
    cfg.mla_use_nope === true || root.mla_use_nope === true || explicitQkRope === 0;
  const qkRopeHeadDim = isNoPeMla
    ? 0
    : (posNum(cfg.qk_rope_head_dim) ?? posNum(root.qk_rope_head_dim) ?? 64);
  const kvSourceIds = Array.isArray(cfg.kv_source_layer_ids)
    ? cfg.kv_source_layer_ids.filter((x): x is number => typeof x === 'number')
    : null;
  const compressRatios = Array.isArray(cfg.compress_ratios)
    ? cfg.compress_ratios.filter((x): x is number => typeof x === 'number')
    : null;
  const numKvSharedLayers = posNum(cfg.num_kv_shared_layers) ?? posNum(root.num_kv_shared_layers);
  const isCsa2 = Boolean(kvSourceIds && kvSourceIds.length > 0 && rawKvHeads === 1 && headDim >= 256);

  // Detect Sparse Attention / Indexer (DeepSeek DSA: index_topk/index_kpool; Qwen4 QSA: indexer_budget/indexer_compress_ratio)
  const sparseAttnTopK =
    posNum(cfg.index_topk) ??
    posNum(cfg.indexer_budget) ??
    posNum(root.index_topk) ??
    posNum(root.indexer_budget);
  const sparseAttnIndexerPool =
    posNum(cfg.index_kpool) ??
    posNum(cfg.indexer_compress_ratio) ??
    posNum(root.index_kpool) ??
    posNum(root.indexer_compress_ratio);
  const sparseAttnIndexerDim =
    posNum(cfg.index_head_dim) ??
    posNum(cfg.indexer_head_dim) ??
    posNum(root.index_head_dim) ??
    posNum(root.indexer_head_dim);
  const sparseAttnIndexerHeads =
    posNum(cfg.index_n_heads) ??
    posNum(cfg.indexer_n_heads) ??
    posNum(root.index_n_heads) ??
    posNum(root.indexer_n_heads);

  let attentionType: AttentionType = 'gqa';
  let mlaLatentDim: number | undefined;
  let kvEffectiveLayers: number | undefined = mistral?.attentionCount;
  let kvNativeBytesPerElem: number | undefined;

  if (isCsa2 && kvSourceIds) {
    attentionType = 'mla';
    mlaLatentDim = headDim + qkRopeHeadDim;
    // Sum 1 / compress_ratio for each global KV source layer (e.g. [2, 8, 14] at 2x pooling + [20] at 1x = 2.5 effective layers)
    let effLayers = 0;
    for (const id of kvSourceIds) {
      const ratio = compressRatios && compressRatios[id] && compressRatios[id] > 0 ? compressRatios[id] : 1;
      effLayers += 1 / ratio;
    }
    kvEffectiveLayers = round2(Math.max(0.5, effLayers));
    // CSA2 global cache quantizes 512-dim latent in MXFP4 + 64-dim RoPE/index -> ~0.618 B/elem (~890 B/tok)
    kvNativeBytesPerElem = 0.618;
    notes.push(
      `CSA2 Sparse KV (${kvSourceIds.length}/${layers} global sources, ${kvEffectiveLayers} eff. layers, MXFP4 cache)`,
    );
  } else if (kvLoraRank) {
    attentionType = 'mla';
    mlaLatentDim = kvLoraRank + qkRopeHeadDim;
    notes.push(
      qkRopeHeadDim === 0
        ? `MLA NoPE (${mlaLatentDim}-dim latent)`
        : `MLA (${kvLoraRank} + ${qkRopeHeadDim} = ${mlaLatentDim}-dim latent)`,
    );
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

  if (sparseAttnTopK) {
    const poolTag =
      sparseAttnIndexerPool && sparseAttnIndexerPool > 1
        ? `, ${sparseAttnIndexerPool}x pooled indexer`
        : '';
    notes.push(`Sparse Attention (top-${sparseAttnTopK} decode${poolTag})`);
  }

  // Detect Cross-Layer KV Sharing + Global Attention overrides (Gemma 4 E2B/E4B/26B/31B)
  const rawGlobalHeadDim = posNum(cfg.global_head_dim) ?? posNum(root.global_head_dim);
  const globalHeadDim = rawGlobalHeadDim && rawGlobalHeadDim !== headDim ? rawGlobalHeadDim : undefined;
  const rawGlobalKvHeads =
    posNum(cfg.num_global_key_value_heads) ?? posNum(root.num_global_key_value_heads);
  const globalKvHeads =
    rawGlobalKvHeads && rawGlobalKvHeads !== rawKvHeads ? rawGlobalKvHeads : undefined;

  let kvGlobalLayers: number | undefined;
  let kvLocalLayers: number | undefined;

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

  // Detect Sliding Window Attention (Gemma 3/4, Mistral) & Llama-4 iRoPE Chunked Attention
  let swaLocalRatio: number | undefined;
  let swaWindow: number | undefined;
  const attentionChunkSize =
    posNum(cfg.attention_chunk_size) ?? posNum(root.attention_chunk_size);
  const slidingWindow =
    posNum(cfg.sliding_window) ?? attentionChunkSize ?? posNum(root.sliding_window);
  const swaPattern =
    posNum(cfg.sliding_window_pattern) ??
    posNum(cfg.no_rope_layer_interval) ??
    posNum(root.sliding_window_pattern);
  const rawNoRopeLayers = Array.isArray(cfg.no_rope_layers)
    ? cfg.no_rope_layers
    : Array.isArray(root.no_rope_layers)
      ? root.no_rope_layers
      : null;

  if (rawLayerTypes && rawLayerTypes.length > 0 && slidingWindow) {
    const strTypes = rawLayerTypes.map((t) => String(t).toLowerCase());
    // When num_kv_shared_layers is set (e.g. Gemma 4 E2B/E4B), only the first (layers - num_kv_shared_layers) own a KV cache!
    const ownedCount =
      numKvSharedLayers && numKvSharedLayers < strTypes.length
        ? Math.max(1, strTypes.length - numKvSharedLayers)
        : strTypes.length;
    const ownedTypes = strTypes.slice(0, ownedCount);
    const localCount = ownedTypes.filter((t) => t === 'sliding_attention' || t === 'local').length;
    const attnPool = ownedTypes.filter(
      (t) => (t.includes('attention') && !t.includes('linear')) || t === 'local' || t === 'global',
    ).length;
    const globalCount = Math.max(0, (attnPool || ownedTypes.length) - localCount);
    if (localCount > 0) {
      swaLocalRatio = round3(localCount / Math.max(localCount, attnPool || ownedTypes.length));
      swaWindow = slidingWindow;
      if (!isCsa2) {
        kvGlobalLayers = globalCount;
        kvLocalLayers = localCount;
      }
      const globalDimTag = globalHeadDim ? ` (d=${globalHeadDim}${globalKvHeads ? `, ${globalKvHeads}KV` : ''})` : '';
      const sharedTag =
        numKvSharedLayers && numKvSharedLayers > 0 ? ` · ${numKvSharedLayers} shared KV` : '';
      notes.push(
        `KV: ${globalCount} global${globalDimTag} + ${localCount} SWA@${slidingWindow}${sharedTag}`,
      );
    }
  } else if (rawNoRopeLayers && rawNoRopeLayers.length > 0 && attentionChunkSize) {
    // Llama-4 iRoPE chunked attention: 1/true = RoPE chunked local layer (capped at attention_chunk_size),
    // 0/false = NoPE global attention layer (grows linearly past chunk size).
    const localCount = rawNoRopeLayers.filter((v) => v === 1 || v === true).length;
    const globalCount = rawNoRopeLayers.filter((v) => v === 0 || v === false).length;
    if (localCount > 0 && localCount + globalCount === rawNoRopeLayers.length) {
      swaLocalRatio = round3(localCount / rawNoRopeLayers.length);
      swaWindow = attentionChunkSize;
      if (!isCsa2) {
        kvGlobalLayers = globalCount;
        kvLocalLayers = localCount;
      }
      notes.push(
        `Chunked iRoPE KV: ${globalCount} global NoPE + ${localCount} chunked@${attentionChunkSize}`,
      );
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

  // Fallback for Cross-Layer KV sharing without layer_types SWA breakdown
  if (!kvEffectiveLayers && kvGlobalLayers === undefined && numKvSharedLayers && numKvSharedLayers < layers) {
    kvEffectiveLayers = Math.max(1, layers - numKvSharedLayers);
    notes.push(`Cross-layer KV sharing (${kvEffectiveLayers}/${layers} unique KV layers)`);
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
    posNum(cfg.top_k_experts) ??
    posNum(cfg.moe_k) ??
    posNum(cfg.top_k) ??
    posNum(cfg.experts_per_token) ??
    posNum(root.num_experts_per_tok) ??
    posNum(root.num_experts_per_token) ??
    posNum(root.top_k_experts) ??
    posNum(root.moe_k) ??
    1;
  const hasExplicitMoeLayersArray = Array.isArray(cfg.moe_layers) && cfg.moe_layers.length > 0;
  // Note: Llama-4 uses intermediate_size for MoE experts and intermediate_size_mlp for dense layers
  const moeIntermediate =
    posNum(cfg.moe_intermediate_size) ??
    (hasExplicitMoeLayersArray ? posNum(cfg.intermediate_size) : undefined) ??
    posNum(cfg.intermediate_size_mlp) ??
    posNum(root.moe_intermediate_size) ??
    intermediateSize;
  const denseIntermediateSize =
    (hasExplicitMoeLayersArray ? posNum(cfg.intermediate_size_mlp) : undefined) ?? intermediateSize;
  const moeLatentSize = posNum(cfg.moe_latent_size) ?? posNum(root.moe_latent_size);
  const sharedExperts =
    num(cfg.n_shared_experts) ??
    num(cfg.num_shared_experts) ??
    num(cfg.moe_num_shared_experts) ??
    num(root.n_shared_experts) ??
    num(root.num_shared_experts) ??
    num(root.moe_num_shared_experts) ??
    0;
  const sharedIntermediate =
    posNum(cfg.shared_expert_intermediate_size) ??
    posNum(cfg.shared_intermediate_size) ??
    posNum(cfg.moe_shared_expert_intermediate_size) ??
    posNum(root.shared_expert_intermediate_size) ??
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

  // Accurate per-layer attention parameters (distinguishes MLA / CSA2 low-rank projections from standard MHA/GQA!)
  const qRank = posNum(cfg.q_lora_rank) ?? posNum(root.q_lora_rank);
  const oRank = posNum(cfg.o_lora_rank) ?? posNum(root.o_lora_rank);
  let attnParamsPerLayer = 0;
  if (kvLoraRank) {
    const qHead = (qkNope ?? headDim) + (qkRope ?? 64);
    const vHead = posNum(cfg.v_head_dim) ?? posNum(root.v_head_dim) ?? headDim;
    const qParams = qRank
      ? hiddenDim * qRank + qRank * numHeads * qHead
      : hiddenDim * numHeads * qHead;
    const kvParams =
      hiddenDim * (kvLoraRank + (qkRope ?? 64)) +
      kvLoraRank * numHeads * ((qkNope ?? headDim) + vHead);
    const oParams = oRank
      ? numHeads * vHead * oRank + oRank * hiddenDim
      : numHeads * vHead * hiddenDim;
    attnParamsPerLayer = qParams + kvParams + oParams;
  } else if (isCsa2 || qRank || oRank) {
    // Low-rank Q/O attention (e.g. DeepSeek-V4.1 CSA2: q_lora_rank=1280, o_lora_rank=1024, 1 KV head)
    const qHead = headDim + (qkRope ?? 0);
    const qParams = qRank
      ? hiddenDim * qRank + qRank * numHeads * qHead
      : hiddenDim * numHeads * qHead;
    const kvParams = 2 * hiddenDim * (rawKvHeads * (headDim + (qkRope ?? 0)));
    const oParams = oRank
      ? numHeads * headDim * oRank + oRank * hiddenDim
      : numHeads * headDim * hiddenDim;
    attnParamsPerLayer = qParams + kvParams + oParams;
  } else {
    const hasOutputGate = cfg.attn_output_gate === true || root.attn_output_gate === true;
    attnParamsPerLayer =
      (hasOutputGate ? 2 : 1) * hiddenDim * (numHeads * headDim) +
      2 * hiddenDim * (rawKvHeads * headDim) +
      numHeads * headDim * hiddenDim;
  }

  // Engram n-gram external hash tables (non-uniform, host-RAM offloadable, O(1) lookup)
  let engramParams = 0;
  let engramGateActiveParams = 0;
  const engramLayerIds = Array.isArray(cfg.engram_layer_ids)
    ? cfg.engram_layer_ids.filter((x): x is number => typeof x === 'number' && Number.isFinite(x))
    : [];
  let offloadableTableGB: number | undefined;
  let offloadableTableLabel: string | undefined;
  if (Array.isArray(cfg.engram_num_embeddings) && cfg.engram_num_embeddings.length > 0) {
    const engramDim = posNum(cfg.engram_head_dim) ?? 256;
    const engramHeads = posNum(cfg.engram_n_heads) ?? 8;
    const totalRows = cfg.engram_num_embeddings.reduce(
      (sum: number, n: unknown) => sum + (typeof n === 'number' && Number.isFinite(n) ? n : 0),
      0,
    );
    if (totalRows > 0) {
      engramParams = totalRows * engramDim;
      // Per-layer Engram key/value gate projections active during forward pass
      engramGateActiveParams =
        cfg.engram_num_embeddings.length * 3 * (engramHeads * engramDim) * hiddenDim;
      // Engram tables are stored in FP8 (1 B/param; ~183.1 GiB for 196.6B)
      offloadableTableGB = round1(engramParams / 1024 ** 3);
      const layerIdsStr = engramLayerIds.join(', ');
      offloadableTableLabel = layerIdsStr
        ? `Engram n-gram tables (layers ${layerIdsStr})`
        : 'Engram n-gram tables';
    }
  }

  // N-gram / PLE sparse conditional-memory tables (e.g. ngram_vocab_size_base * ple_embed_dim * ple_layer_ids.length)
  const ngramVocabBase =
    posNum(cfg.ngram_vocab_size_base) ??
    posNum(root.ngram_vocab_size_base) ??
    posNum(cfg.ngram_vocab_size) ??
    posNum(root.ngram_vocab_size);
  const ngramEmbedDim =
    posNum(cfg.ple_embed_dim) ??
    posNum(cfg.ngram_embed_dim) ??
    posNum(root.ple_embed_dim) ??
    posNum(root.ngram_embed_dim) ??
    hiddenDim;
  const rawNgramLayerIds = Array.isArray(cfg.ple_layer_ids)
    ? cfg.ple_layer_ids.filter((x): x is number => typeof x === 'number' && Number.isFinite(x))
    : Array.isArray(cfg.ngram_layer_ids)
      ? cfg.ngram_layer_ids.filter((x): x is number => typeof x === 'number' && Number.isFinite(x))
      : Array.isArray(root.ple_layer_ids)
        ? root.ple_layer_ids.filter((x): x is number => typeof x === 'number' && Number.isFinite(x))
        : [];
  let ngramParams = 0;
  if (ngramVocabBase && ngramVocabBase >= 500_000) {
    ngramParams = ngramVocabBase * ngramEmbedDim * Math.max(1, rawNgramLayerIds.length);
  }

  // Per-Layer Embeddings (PLE, e.g. Gemma 4 E2B/E4B: vocab_size_per_layer_input * hidden_size_per_layer_input * layers)
  // O(1) lookup per token (not streamed during text decode), unquantized BF16 nn.Embedding in QLoRA, CPU/RAM offloadable!
  const pleVocab = posNum(cfg.vocab_size_per_layer_input) ?? posNum(root.vocab_size_per_layer_input);
  const pleDim = posNum(cfg.hidden_size_per_layer_input) ?? posNum(root.hidden_size_per_layer_input);
  let pleParams = 0;
  let pleParamsB: number | undefined;
  if (pleVocab && pleDim) {
    pleParams = pleVocab * pleDim * layers;
    pleParamsB = round2(pleParams / 1e9);
    if (!offloadableTableGB) {
      offloadableTableGB = round2((pleParams * 2) / 1024 ** 3);
      offloadableTableLabel = `Per-Layer Embeddings (PLE, ${pleParamsB}B)`;
    }
  }

  // DSpark speculative / auxiliary routed expert layers
  const dsparkLayers = Array.isArray(cfg.dspark_target_layer_ids)
    ? cfg.dspark_target_layer_ids.length
    : 0;
  const dsparkExperts = posNum(cfg.dspark_n_routed_experts) ?? 0;
  const dsparkActive = posNum(cfg.dspark_num_experts_per_tok) ?? 0;
  const dsparkTotalParams =
    dsparkLayers * dsparkExperts * mlpMatrices * hiddenDim * moeIntermediate;
  const dsparkActiveParams =
    dsparkLayers * dsparkActive * mlpMatrices * hiddenDim * moeIntermediate;

  // Mamba-2 / Gated DeltaNet / KDA / SSM projection params per recurrent layer (in_proj + out_proj)
  const linearKeyHeads = posNum(cfg.linear_num_key_heads) ?? posNum(root.linear_num_key_heads);
  const linearKeyDim = posNum(cfg.linear_key_head_dim) ?? posNum(root.linear_key_head_dim);
  const linearValHeads = posNum(cfg.linear_num_value_heads) ?? posNum(root.linear_num_value_heads);
  const linearValDim = posNum(cfg.linear_value_head_dim) ?? posNum(root.linear_value_head_dim);
  const kdaHeads = posNum(linearAttnCfg?.num_heads);
  const kdaHeadDim = posNum(linearAttnCfg?.head_dim);
  const mambaHeads = posNum(cfg.mamba_n_heads) ?? posNum(cfg.mamba_num_heads);
  const mambaHeadDim = posNum(cfg.mamba_d_head) ?? posNum(cfg.mamba_head_dim);
  const mambaSsmState = posNum(cfg.ssm_state_size) ?? posNum(cfg.mamba_d_state) ?? 128;
  const mambaGroups = posNum(cfg.n_groups) ?? posNum(cfg.mamba_n_groups) ?? 1;
  let mambaParamsPerLayer = 0;
  if (linearKeyHeads && linearKeyDim && linearValHeads && linearValDim) {
    // Gated DeltaNet: in_proj_qkv (2*kDim + vDim) + in_proj_z (vDim) + out_proj (vDim)
    const kDim = linearKeyHeads * linearKeyDim;
    const vDim = linearValHeads * linearValDim;
    mambaParamsPerLayer = hiddenDim * (2 * kDim + 3 * vDim);
  } else if (kdaHeads && kdaHeadDim) {
    // Kimi Delta Attention (KDA): Q, K, V, O projections + low-rank decay/gate projections (~4.2 * H * d_inner)
    const kdaInner = kdaHeads * kdaHeadDim;
    mambaParamsPerLayer = Math.round(4.2 * hiddenDim * kdaInner);
  } else if (mambaHeads && mambaHeadDim) {
    const mambaInnerDim = mambaHeads * mambaHeadDim;
    // Mamba-2: in_proj (2*d_inner + 2*n_groups*d_state + n_heads) + out_proj (d_inner)
    mambaParamsPerLayer =
      hiddenDim * (2 * mambaInnerDim + 2 * mambaGroups * mambaSsmState + mambaHeads) +
      mambaInnerDim * hiddenDim;
  } else {
    const mambaInnerDim = hiddenDim * 2;
    mambaParamsPerLayer = 3 * hiddenDim * mambaInnerDim;
  }

  const isMoE = numExperts > 1;
  const attnLayersCount = attentionLayerRatio ? Math.max(1, Math.round(layers * attentionLayerRatio)) : layers;
  const moeLayers = isMoE
    ? hybridMoeBlockCount > 0
      ? hybridMoeBlockCount
      : hasExplicitMoeLayersArray
        ? (cfg.moe_layers as unknown[]).length
        : Math.max(0, Math.ceil((layers - firstKDense) / moeLayerFreq))
    : 0;
  const denseLayers =
    hybridMoeBlockCount > 0
      ? (mistral && hybridPattern ? hybridPattern.split('-').length - 1 : 0)
      : isMoE
        ? Math.max(0, layers - moeLayers)
        : hybridMambaCount > 0 && hybridPattern
          ? Math.max(0, layers - hybridMambaCount - attnLayersCount)
          : layers;

  const denseMlpPerLayer = mlpMatrices * hiddenDim * denseIntermediateSize;
  // Parallel dense / shared expert MLP per MoE layer:
  // - Explicit shared_expert_intermediate_size / moe_shared_expert_intermediate_size / n_shared_experts
  // - Gemma-4 MoE (enable_moe_block: true): runs dense intermediate_size MLP in parallel with routed experts
  // - Llama-4 MoE (moe_layers array + no explicit n_shared_experts): runs 1 shared expert of size moeIntermediate
  const hasParallelDenseSharedMlp =
    isMoE &&
    !sharedIntermediate &&
    sharedExperts === 0 &&
    cfg.enable_moe_block === true &&
    posNum(cfg.intermediate_size) !== undefined;
  const implicitSharedExperts =
    isMoE && !sharedIntermediate && sharedExperts === 0 && hasExplicitMoeLayersArray && modelTypeStr.includes('llama4')
      ? 1
      : sharedExperts;
  const sharedMlpPerLayer = sharedIntermediate
    ? mlpMatrices * hiddenDim * sharedIntermediate * Math.max(1, sharedExperts)
    : hasParallelDenseSharedMlp
      ? mlpMatrices * hiddenDim * intermediateSize
      : implicitSharedExperts * mlpMatrices * hiddenDim * moeIntermediate;

  // LatentMoE (e.g. Nemotron-3-Super moe_latent_size=1024 vs hidden_size=4096):
  // Routed experts project in latent space (moe_latent_size) + shared latent down/up projections (2 * hidden * moe_latent_size)
  const routedHiddenDim = moeLatentSize ?? hiddenDim;
  const latentProjPerLayer = moeLatentSize ? 2 * hiddenDim * moeLatentSize : 0;
  const routerPerLayer = isMoE ? hiddenDim * numExperts : 0;
  const routedExpertsOnlyPerLayer = isMoE
    ? numExperts * mlpMatrices * routedHiddenDim * moeIntermediate
    : 0;
  const activeRoutedOnlyPerLayer = isMoE
    ? expertsPerTok * mlpMatrices * routedHiddenDim * moeIntermediate
    : 0;
  const moeTotalMlpPerLayer =
    routedExpertsOnlyPerLayer +
    latentProjPerLayer +
    sharedMlpPerLayer +
    routerPerLayer;
  const moeActiveMlpPerLayer =
    activeRoutedOnlyPerLayer +
    latentProjPerLayer +
    sharedMlpPerLayer +
    routerPerLayer;
  const estRoutedExpertsParams = moeLayers * routedExpertsOnlyPerLayer + dsparkTotalParams;
  const estActiveRoutedParams = moeLayers * activeRoutedOnlyPerLayer + dsparkActiveParams;

  const totalEmbedParams = vocabSize * hiddenDim * (tieEmbeddings ? 1 : 2);
  // Autoregressive decode computes the output lm_head matmul (1x vocab * hidden); input lookup is O(1)
  const activeEmbedParams = vocabSize * hiddenDim;
  const visionParams = estimateVisionEncoderParams(root);
  const audioParams = estimateAudioEncoderParams(root);

  // Account for global_head_dim / global_kv_heads differences on global layers when known (e.g. Gemma 4)
  let totalAttnParams = attnLayersCount * attnParamsPerLayer;
  if (
    !kvLoraRank &&
    !isCsa2 &&
    kvGlobalLayers !== undefined &&
    kvLocalLayers !== undefined &&
    (globalHeadDim || globalKvHeads)
  ) {
    const gHead = globalHeadDim ?? headDim;
    const gKv = globalKvHeads ?? rawKvHeads;
    const kEqV = cfg.attention_k_eq_v === true;
    const globalAttnPerLayer =
      hiddenDim * (numHeads * gHead) +
      (kEqV ? 1 : 2) * hiddenDim * (gKv * gHead) +
      numHeads * gHead * hiddenDim;
    const ownedLocal = Math.min(attnLayersCount, kvLocalLayers);
    const ownedGlobal = Math.min(Math.max(0, attnLayersCount - ownedLocal), kvGlobalLayers);
    const remAttn = Math.max(0, attnLayersCount - ownedLocal - ownedGlobal);
    totalAttnParams =
      (ownedLocal + remAttn) * attnParamsPerLayer + ownedGlobal * globalAttnPerLayer;
  }

  const totalAttnAndSsm = totalAttnParams + hybridMambaCount * mambaParamsPerLayer;
  const estTransformerLayerParams =
    totalAttnAndSsm +
    denseLayers * denseMlpPerLayer +
    moeLayers * moeTotalMlpPerLayer +
    dsparkTotalParams;

  // Auxiliary Multi-Token Prediction (MTP) / NextN draft layers belong to nonLayer, not the L main transformer layers
  const configMtpLayersCount = Math.max(
    0,
    Math.round(
      num(cfg.mtp_num_hidden_layers) ??
        num(cfg.num_nextn_predict_layers) ??
        num(cfg.num_mtp_layers) ??
        num(root.mtp_num_hidden_layers) ??
        num(root.num_nextn_predict_layers) ??
        num(root.num_mtp_layers) ??
        0,
    ),
  );
  const mtpParams =
    configMtpLayersCount > 0
      ? configMtpLayersCount * (estTransformerLayerParams / Math.max(1, layers))
      : 0;

  const rawEstTotal =
    totalEmbedParams +
    engramParams +
    ngramParams +
    pleParams +
    visionParams +
    audioParams +
    mtpParams +
    estTransformerLayerParams;

  const activeExpertParams = moeLayers * moeActiveMlpPerLayer + dsparkActiveParams;
  // On dual-encoder/CSA2 decode (e.g. DeepSeek-V4.1), include untied input+output embeddings & Engram projections
  const rawEstActive =
    (isCsa2 ? totalEmbedParams : activeEmbedParams) +
    engramGateActiveParams +
    totalAttnAndSsm +
    denseLayers * denseMlpPerLayer +
    activeExpertParams;

  let finalTotalParamsB = round2(Math.max(0.1, rawEstTotal / 1e9));
  let finalActiveParamsB = round2(
    Math.max(0.1, Math.min(finalTotalParamsB, rawEstActive / 1e9)),
  );

  // Inspect quantization signals (config.json, hf_quant_config.json, safetensors headers/tensor patterns)
  const prelimSignals = inspectQuantizationSignals(root, cfg, hubMeta);
  const headerAnalysis = hubMeta?.safetensorsHeader
    ? analyzeSafetensorsHeader(hubMeta.safetensorsHeader, prelimSignals.isPackedFp4)
    : undefined;
  const qSignals = headerAnalysis
    ? inspectQuantizationSignals(root, cfg, hubMeta, headerAnalysis)
    : prelimSignals;

  // Ground-truth logical parameter count & exact safetensors byte sum
  // Fixes ModelOpt / compressed-tensors packed uint8 FP4x2 where metadata.total_parameters undercounts by ~2x!
  const exactTotalBytes = headerAnalysis?.totalBytes ?? hubMeta?.safetensorsTotalBytes;
  let logicalDtypes: Readonly<Record<string, number>> | undefined =
    headerAnalysis?.logicalByDtype ?? hubMeta?.safetensorsDtypes;
  let exactLogicalTotal = 0;

  if (headerAnalysis && headerAnalysis.logicalParams > 1e7) {
    exactLogicalTotal = headerAnalysis.logicalParams;
  } else if (hubMeta?.safetensorsDtypes) {
    const dt = hubMeta.safetensorsDtypes;
    const sumDtypes = Object.values(dt).reduce(
      (s, c) => s + (typeof c === 'number' && Number.isFinite(c) && c > 0 ? c : 0),
      0,
    );
    const u8Count = dt['U8'] ?? 0;

    if (qSignals.isPackedFp4 && u8Count > 0) {
      if (hubMeta.safetensorsTotal && sumDtypes > hubMeta.safetensorsTotal * 1.15) {
        // HF API parameters.U8 is already unpacked 2x to logical FP4 params while safetensors.total was raw half-counted
        exactLogicalTotal = sumDtypes;
      } else if (exactTotalBytes && exactTotalBytes > 1e7) {
        // Compare exact summed bytes against logical (0.5 + 1/group) vs raw packed (1.0 + 2/group) uint8 models
        const nonU8Bytes =
          ((dt['BF16'] ?? 0) + (dt['F16'] ?? 0)) * 2 +
          ((dt['F32'] ?? 0) + (dt['I32'] ?? 0) + (dt['U32'] ?? 0)) * 4 +
          ((dt['F8_E4M3'] ?? 0) + (dt['F8_E5M2'] ?? 0) + (dt['I8'] ?? 0)) * 1;
        const bytesIfLogical = nonU8Bytes + u8Count * (0.5 + 1 / qSignals.fp4GroupSize);
        const bytesIfRaw = nonU8Bytes + u8Count * (1.0 + 2 / qSignals.fp4GroupSize);
        if (Math.abs(bytesIfRaw - exactTotalBytes) < Math.abs(bytesIfLogical - exactTotalBytes)) {
          exactLogicalTotal = sumDtypes + u8Count;
          logicalDtypes = { ...dt, U8: u8Count * 2 };
        } else {
          exactLogicalTotal = sumDtypes;
        }
      } else if (
        rawEstTotal > 0 &&
        sumDtypes < rawEstTotal * 0.72 &&
        Math.abs(sumDtypes + u8Count - rawEstTotal) < Math.abs(sumDtypes - rawEstTotal)
      ) {
        exactLogicalTotal = sumDtypes + u8Count;
        logicalDtypes = { ...dt, U8: u8Count * 2 };
      } else {
        exactLogicalTotal = sumDtypes;
      }
    } else {
      exactLogicalTotal = Math.max(sumDtypes, hubMeta.safetensorsTotal ?? 0);
    }
  } else if (hubMeta?.safetensorsTotal && hubMeta.safetensorsTotal > 1e7) {
    if (
      qSignals.isPackedFp4 &&
      rawEstTotal > 0 &&
      hubMeta.safetensorsTotal < rawEstTotal * 0.72
    ) {
      exactLogicalTotal = rawEstTotal;
    } else {
      exactLogicalTotal = hubMeta.safetensorsTotal;
    }
  }

  const detectedSparseHeader = headerAnalysis?.buckets.sparseLookupTables;
  const effectiveSparseParamsFromConfig = engramParams + ngramParams + pleParams;
  const effectiveSparseParams =
    detectedSparseHeader && detectedSparseHeader.params >= 1e8
      ? detectedSparseHeader.params
      : effectiveSparseParamsFromConfig;

  if (mistral?.published) {
    finalTotalParamsB = mistral.published.total;
    finalActiveParamsB = mistral.published.active;
    notes.push('Parameter counts from the Mistral model card');
  } else if (exactLogicalTotal > 1e7) {
    const exactTotalB = round2(Math.max(0.1, exactLogicalTotal / 1e9));
    if (isMoE) {
      const estActiveB = rawEstActive / 1e9;
      const activeRatio = Math.max(0.03, Math.min(0.95, rawEstActive / Math.max(1, rawEstTotal)));
      finalActiveParamsB = round2(
        Math.max(0.1, Math.min(exactTotalB, estActiveB > 0.15 ? estActiveB : exactTotalB * activeRatio)),
      );
    } else if (effectiveSparseParams > 0) {
      // Dense conditional-memory models (e.g. Gemma 4 PLE or sparse N-gram): text decode streams ONLY the text backbone,
      // NOT O(1) sparse lookup tables or dormant vision/audio/MTP encoders!
      const nonTextStreamB =
        (effectiveSparseParams + visionParams + audioParams + mtpParams) / 1e9;
      finalActiveParamsB = round2(Math.max(0.3, exactTotalB - nonTextStreamB));
    } else {
      finalActiveParamsB = exactTotalB;
    }
    finalTotalParamsB = exactTotalB;
    notes.unshift(`Exact ${exactTotalB}B logical params from HF safetensors`);
  }

  if (isMoE) {
    const latentTag = moeLatentSize ? `LatentMoE d=${moeLatentSize}, ` : '';
    notes.push(
      `MoE (${latentTag}${numExperts} experts, ${expertsPerTok} active/tok -> ~${finalActiveParamsB}B decode active)`,
    );
  }
  if (visionParams > 0 || asObj(root.vision_config) || audioParams > 0 || asObj(root.audio_config)) {
    const hasAudio = audioParams > 0 || Boolean(asObj(root.audio_config));
    const hasVision = visionParams > 0 || Boolean(asObj(root.vision_config));
    notes.push(
      hasVision && hasAudio
        ? 'Multimodal (Vision + Audio encoders included)'
        : hasAudio
          ? 'Multimodal (Audio encoder included)'
          : 'Multimodal (Vision encoder included)',
    );
  }

  const nativeQuant: ReturnType<typeof detectNativeQuant> = mistral?.mixed
    ? {
        quantId: 'native',
        nativeQuantLabel: 'MXFP4 + FP8',
        nativeWeightsBpw: exactTotalBytes
          ? (8 * exactTotalBytes) / (finalTotalParamsB * 1e9)
          : 5.35,
        expertBpw: 4.25,
        nonExpertBpw: 8.25,
        note: 'MXFP4 routed experts and FP8 projections',
      }
    : detectNativeQuant(
        qSignals,
        exactLogicalTotal > 1e7 ? exactLogicalTotal : finalTotalParamsB * 1e9,
        logicalDtypes,
        exactTotalBytes,
      );
  if (nativeQuant.note) {
    notes.push(nativeQuant.note);
  }

  // Reconcile 4-bucket weight classification (sparseLookupTables, nonLayer, transformerLayers, other)
  // Prefers exact safetensors header measurements when all shard headers were inspected, with accurate config.json fallback.
  let sparseTableParamsB: number | undefined;
  let sparseTableNativeBpw: number | undefined;
  let sparseTableLayerIds: readonly number[] | undefined;
  let sparseTableCliPattern: string | undefined;

  if (detectedSparseHeader && detectedSparseHeader.params >= 1e8) {
    sparseTableParamsB = round2(detectedSparseHeader.params / 1e9);
    sparseTableNativeBpw = detectedSparseHeader.nativeBpw;
    sparseTableCliPattern = detectedSparseHeader.cliPattern;
    const displayLayerIds =
      rawNgramLayerIds.length > 0
        ? rawNgramLayerIds
        : engramLayerIds.length > 0
          ? engramLayerIds
          : detectedSparseHeader.layerIds;
    sparseTableLayerIds =
      detectedSparseHeader.layerIds.length > 0
        ? detectedSparseHeader.layerIds
        : displayLayerIds.length > 0
          ? displayLayerIds
          : undefined;
    offloadableTableGB = round2(detectedSparseHeader.bytes / 1024 ** 3);
    const layerTag =
      displayLayerIds.length > 0
        ? `layer${displayLayerIds.length > 1 ? 's' : ''} ${displayLayerIds.join(', ')}`
        : '';
    if (detectedSparseHeader.labelKind === 'engram') {
      offloadableTableLabel = layerTag
        ? `Engram n-gram tables (${layerTag})`
        : `Engram n-gram tables (${round1(sparseTableParamsB)}B)`;
    } else if (detectedSparseHeader.labelKind === 'ngram') {
      offloadableTableLabel = layerTag
        ? `N-gram lookup table (${layerTag}, ${round1(sparseTableParamsB)}B)`
        : `N-gram lookup table (${round1(sparseTableParamsB)}B)`;
    } else if (detectedSparseHeader.labelKind === 'ple') {
      if (!pleParamsB) pleParamsB = sparseTableParamsB;
      offloadableTableLabel = `Per-Layer Embeddings (PLE, ${sparseTableParamsB}B)`;
    } else {
      offloadableTableLabel = layerTag
        ? `Sparse lookup table (${layerTag}, ${round1(sparseTableParamsB)}B)`
        : `Sparse lookup table (${round1(sparseTableParamsB)}B)`;
    }
    const bpwTag =
      sparseTableNativeBpw && sparseTableNativeBpw <= 9
        ? 'FP8'
        : sparseTableNativeBpw && sparseTableNativeBpw >= 15
          ? 'BF16'
          : `${sparseTableNativeBpw ?? 16} bpw`;
    notes.push(
      `Sparse table: ${round1(sparseTableParamsB)}B params (${round1(offloadableTableGB)} GiB ${bpwTag}, O(1) lookup & host-RAM offloadable)`,
    );
  } else if (engramParams > 0) {
    sparseTableParamsB = round2(engramParams / 1e9);
    sparseTableNativeBpw = 8;
    sparseTableLayerIds = engramLayerIds.length > 0 ? engramLayerIds : undefined;
    sparseTableCliPattern = '.*engram.*';
    offloadableTableGB = round1(engramParams / 1024 ** 3);
    notes.push(
      `Engram tables: ${round1(engramParams / 1e9)}B params (~${offloadableTableGB} GiB FP8, host-RAM offloadable)`,
    );
  } else if (ngramParams > 0) {
    sparseTableParamsB = round2(ngramParams / 1e9);
    // Dynamically infer native sparse table dtype from HF safetensors parameter breakdown (e.g. FP8 N-gram table in NVFP4 checkpoints)
    const fp8Params =
      (logicalDtypes?.['F8_E4M3'] ?? 0) + (logicalDtypes?.['F8_E5M2'] ?? 0);
    const matchesFp8Table =
      fp8Params > 0 && Math.abs(fp8Params - ngramParams) / Math.max(1, ngramParams) <= 0.18;
    sparseTableNativeBpw =
      matchesFp8Table || nativeQuant.quantId === 'fp8' ? 8 : 16;
    sparseTableLayerIds = rawNgramLayerIds.length > 0 ? rawNgramLayerIds : undefined;
    sparseTableCliPattern = 'per_layer_token_embd';
    offloadableTableGB = round2((ngramParams * (sparseTableNativeBpw / 8)) / 1024 ** 3);
    const layerTag =
      rawNgramLayerIds.length > 0
        ? `layer${rawNgramLayerIds.length > 1 ? 's' : ''} ${rawNgramLayerIds.join(', ')}, `
        : '';
    offloadableTableLabel = `N-gram lookup table (${layerTag}${round1(sparseTableParamsB)}B)`;
    notes.push(
      `N-gram table: ${round1(sparseTableParamsB)}B params (~${round1(offloadableTableGB)} GiB ${sparseTableNativeBpw === 8 ? 'FP8' : 'BF16'}, O(1) lookup & host-RAM offloadable)`,
    );
  } else if (pleParams > 0) {
    sparseTableParamsB = pleParamsB;
    sparseTableNativeBpw = 16;
    sparseTableCliPattern = 'per_layer_token_embd';
    offloadableTableGB = round2((pleParams * 2) / 1024 ** 3);
    notes.push(
      `PLE tables: ${pleParamsB}B params (~${round1(offloadableTableGB)} GiB BF16, O(1) lookup & CPU-offloadable)`,
    );
  }

  let transformerLayersParamsB: number | undefined;
  let transformerLayersNativeGB: number | undefined;
  let nonLayerParamsB: number | undefined;
  let routedExpertsParamsB: number | undefined;
  let routedExpertsNativeGB: number | undefined;
  let activeRoutedParamsB: number | undefined;

  const headerLayers = headerAnalysis?.buckets.transformerLayers;
  if (
    headerLayers &&
    headerLayers.params > 1e7 &&
    headerLayers.layerCount >= Math.max(1, Math.floor(layers * 0.5))
  ) {
    transformerLayersParamsB = round2(headerLayers.params / 1e9);
    transformerLayersNativeGB = round2(headerLayers.bytes / 1024 ** 3);
    nonLayerParamsB = round2(
      (headerAnalysis.buckets.nonLayer.params + headerAnalysis.buckets.other.params) / 1e9,
    );
  } else {
    const estNonLayer = totalEmbedParams + visionParams + audioParams + mtpParams;
    const estBodyTotal = estTransformerLayerParams + estNonLayer;
    const targetNonTableB = Math.max(0.05, finalTotalParamsB - (sparseTableParamsB ?? 0));
    if (estBodyTotal > 0) {
      const layerFrac = Math.min(0.998, Math.max(0.25, estTransformerLayerParams / estBodyTotal));
      transformerLayersParamsB = round2(targetNonTableB * layerFrac);
      nonLayerParamsB = round2(Math.max(0, targetNonTableB - transformerLayersParamsB));
    }
  }

  const headerRouted = headerAnalysis?.buckets.routedExperts;
  if (isMoE) {
    if (headerRouted && headerRouted.params > 1e7) {
      routedExpertsParamsB = round2(headerRouted.params / 1e9);
      routedExpertsNativeGB = round2(headerRouted.bytes / 1024 ** 3);
      if (dsparkTotalParams > 0 && estRoutedExpertsParams > 0) {
        const scale = headerRouted.params / estRoutedExpertsParams;
        activeRoutedParamsB = round2(
          Math.min(finalActiveParamsB * 0.96, (estActiveRoutedParams * scale) / 1e9),
        );
      } else {
        activeRoutedParamsB = round2(
          Math.min(
            finalActiveParamsB * 0.96,
            routedExpertsParamsB * (expertsPerTok / Math.max(1, numExperts)),
          ),
        );
      }
    } else if (estRoutedExpertsParams > 1e7) {
      const layerCapB =
        transformerLayersParamsB ?? Math.max(0.1, finalTotalParamsB - (sparseTableParamsB ?? 0));
      const estRoutedShare =
        estTransformerLayerParams > 0
          ? Math.min(0.985, Math.max(0.15, estRoutedExpertsParams / estTransformerLayerParams))
          : 0.85;
      routedExpertsParamsB = round2(Math.min(layerCapB * 0.985, layerCapB * estRoutedShare));
      activeRoutedParamsB = round2(
        Math.min(
          finalActiveParamsB * 0.96,
          estActiveRoutedParams > 0
            ? estActiveRoutedParams / 1e9
            : routedExpertsParamsB * (expertsPerTok / Math.max(1, numExperts)),
        ),
      );
    }
  }

  // Compute effective bpw of ACTIVE decode weights for mixed-precision models (e.g. MXFP4 experts + FP8 attn + BF16 lm_head)
  let nativeActiveBpw: number | undefined;
  if (nativeQuant.nativeWeightsBpw && nativeQuant.expertBpw && rawEstActive > 0) {
    const nonExpertActive = Math.max(0, rawEstActive - activeExpertParams - activeEmbedParams);
    const activeBits =
      activeExpertParams * nativeQuant.expertBpw +
      nonExpertActive * (nativeQuant.nonExpertBpw ?? 8.25) +
      activeEmbedParams * 16;
    nativeActiveBpw = round2(activeBits / rawEstActive);
  }

  // For CSA2 cross-layer sparse KV, set attentionLayerRatio so badges & hybrid savings trigger cleanly
  if (isCsa2 && kvSourceIds && !attentionLayerRatio) {
    attentionLayerRatio = round3(kvSourceIds.length / layers);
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
  const rawArchName =
    Array.isArray(root.architectures) && typeof root.architectures[0] === 'string'
      ? root.architectures[0]
      : '';

  // Detect MTP heads from config keys or safetensors headers (including extra layers idx >= layers like DeepSeek V3 layer 61)
  const extraLayerMtpCount = headerLayers
    ? Object.keys(headerLayers.perLayerBytes).filter((k) => Number(k) >= layers).length
    : 0;
  const detectedMtpHeads = Math.max(
    configMtpLayersCount,
    headerAnalysis?.mtp?.detectedHeads ?? 0,
    extraLayerMtpCount,
  );
  const detectedMtpParamsB =
    detectedMtpHeads > 0
      ? round2(
          headerAnalysis?.mtp && headerAnalysis.mtp.params > 1e7
            ? headerAnalysis.mtp.params / 1e9
            : mtpParams > 1e7
              ? mtpParams / 1e9
              : (detectedMtpHeads * (estTransformerLayerParams / Math.max(1, layers))) / 1e9,
        )
      : undefined;
  if (detectedMtpHeads > 0) {
    notes.push(
      `Native MTP (${detectedMtpHeads} draft head${detectedMtpHeads > 1 ? 's' : ''}${detectedMtpParamsB ? `, ~${detectedMtpParamsB}B` : ''})`,
    );
  }

  const isVision = Boolean(
    asObj(root.vision_config) ||
      asObj(thinkerCfg?.vision_config) ||
      visionParams > 0 ||
      /ForConditionalGeneration|VL|Vision/i.test(rawArchName),
  );
  const isAudio = Boolean(
    asObj(root.audio_config) || asObj(thinkerCfg?.audio_config) || audioParams > 0,
  );

  const cleanRepo = repoLabel ? normalizeHfRepoId(repoLabel) : undefined;
  const shortRepo = cleanRepo ? cleanRepo.split('/').pop() ?? cleanRepo : undefined;
  const displayName = shortRepo || archName || `HF ${round2(finalTotalParamsB)}B`;

  return {
    spec: {
      name: displayName,
      hfRepoId: cleanRepo || undefined,
      ...(!cleanRepo ? { sourceKind: 'pasted-config' as const, localOnly: true } : {}),
      totalParamsB: finalTotalParamsB,
      activeParamsB: finalActiveParamsB,
      isMoE,
      ...(isVision ? { isVision: true } : {}),
      ...(isAudio ? { isAudio: true } : {}),
      ...(detectedMtpHeads > 0 ? { mtpHeads: detectedMtpHeads, mtpParamsB: detectedMtpParamsB } : {}),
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
      ...(mistral?.recurrentLayers != null ? { recurrentLayers: mistral.recurrentLayers } : {}),
      kvEffectiveLayers,
      kvGlobalLayers,
      kvLocalLayers,
      globalHeadDim,
      globalKvHeads,
      pleParamsB,
      kvNativeBytesPerElem,
      swaLocalRatio,
      swaWindow,
      sparseAttnTopK,
      sparseAttnIndexerPool,
      sparseAttnIndexerDim,
      sparseAttnIndexerHeads,
      nativeQuantId: nativeQuant.quantId ?? 'fp16',
      nativeQuantLabel: nativeQuant.nativeQuantLabel,
      nativeWeightsBpw: nativeQuant.nativeWeightsBpw,
      nativeActiveBpw,
      offloadableTableGB,
      offloadableTableLabel,
      sparseTableParamsB,
      sparseTableNativeBpw,
      sparseTableLayerIds,
      sparseTableCliPattern,
      transformerLayersParamsB,
      transformerLayersNativeGB,
      nonLayerParamsB,
      ...(isMoE ? { numExperts, expertsPerTok } : {}),
      routedExpertsParamsB,
      routedExpertsNativeGB,
      activeRoutedParamsB,
    },
    maxContext,
    detectedQuantId: nativeQuant.quantId,
    detectedLabQuantId: nativeQuant.labQuantId ?? nativeQuant.quantId,
    detectedNotes: notes,
  };
}

async function runBatched<T, R>(
  items: readonly T[],
  batchSize: number,
  fn: (item: T) => Promise<R>,
): Promise<R[]> {
  const results: R[] = [];
  for (let i = 0; i < items.length; i += batchSize) {
    const chunk = items.slice(i, i + batchSize);
    const chunkResults = await Promise.all(chunk.map(fn));
    results.push(...chunkResults);
  }
  return results;
}

function isTensorMetadata(value: unknown): value is SafetensorsTensorMeta {
  const tensor = asObj(value);
  if (typeof tensor?.dtype !== 'string' || !Array.isArray(tensor.shape)) return false;
  if (!tensor.shape.every((dim) => Number.isSafeInteger(dim) && dim >= 0)) return false;
  const offsets = tensor.data_offsets;
  return offsets === undefined || (
    Array.isArray(offsets) && offsets.length === 2 && offsets.every(Number.isSafeInteger) &&
    offsets[0] >= 0 && offsets[1] >= offsets[0]
  );
}

// At most four concurrent requests and 50 shards. Read every length prefix
// before requesting any header so we can enforce the aggregate budget.
async function fetchAllSafetensorsHeaders(
  baseUrl: string,
  shardFilenames: readonly string[],
  importSignal: AbortSignal,
  onHeader?: (count: number) => void,
): Promise<Record<string, SafetensorsTensorMeta> | undefined> {
  if (importSignal.aborted || shardFilenames.length === 0 || shardFilenames.length > 50) return undefined;
  const group = new AbortController();
  const stop = () => group.abort();
  importSignal.addEventListener('abort', stop, { once: true });
  const signal = group.signal;
  try {
    const shards = await runBatched(shardFilenames, 4, async (filename) => {
      const url = baseUrl + filename.split('/').map(encodeURIComponent).join('/');
      const { bytes, total } = await fetchRange(url, signal, 0, 8);
      const size = Number(new DataView(bytes.buffer).getBigUint64(0, true));
      if (size <= 0 || size > 1_500_000 || (total !== undefined && size + 8 > total)) {
        throw new Error('Invalid header length');
      }
      return { url, size, total };
    });
    if (shards.reduce((sum, shard) => sum + shard.size, 0) > 2_500_000) return undefined;

    let count = 0;
    const headers = await runBatched(shards, 4, async ({ url, size, total }) => {
      const body = await fetchRange(url, signal, 8, size, total);
      const header = decodeObject(body.bytes);
      onHeader?.(++count);
      return header;
    });
    const merged: Record<string, SafetensorsTensorMeta> = Object.create(null);
    for (const shard of headers) {
      for (const [name, value] of Object.entries(shard)) {
        if (name === '__metadata__') continue;
        if (name in merged || !isTensorMetadata(value)) return undefined;
        merged[name] = value;
      }
    }
    return Object.keys(merged).length > 0 ? merged : undefined;
  } catch {
    return undefined;
  } finally {
    // Promise.all rejects on the first failure. Cancel the remaining readers
    // before an optional index lookup, without cancelling the whole import.
    importSignal.removeEventListener('abort', stop);
    stop();
  }
}

export interface HfImportProgress {
  stage: 'repository' | 'configuration' | 'metadata' | 'analysis';
  detail?: string;
  completed?: number;
  total?: number;
}

export async function fetchHuggingFaceConfig(
  repoInput: string,
  options: { signal?: AbortSignal; onProgress?: (progress: HfImportProgress) => void } = {},
): Promise<HfParseResult> {
  const checked = validateHfRepoInput(repoInput);
  if (!checked.ok) {
    throw new Error(checked.error);
  }
  // Ordinary GGUF imports have 24 seconds including source resolution.
  // Only large tokenizer directories or pinned splits may use the full
  // minute. Every request still has a 12-second stall timeout.
  return withDeadline(
    60_000,
    (signal, beginRange) =>
      loadConfig(checked.repoId, repoInput, signal, beginRange, options.onProgress),
    12_000,
    options.signal,
    24_000,
  );
}

async function loadConfig(
  repoId: string,
  input: string,
  signal: AbortSignal,
  beginRange: (largeDirectory: boolean) => void,
  report: (progress: HfImportProgress) => void = () => {},
): Promise<HfParseResult> {
  report({ stage: 'repository' });
  const { parseHfLink, fetchHfGguf, missingArchitecture } = await import('./hfGguf');
  const selection = parseHfLink(input, repoId);
  const { apiJson, revision, rawUrl, response } = await resolveHfSource(
    repoId,
    selection,
    signal,
    (name) => report({ stage: 'configuration', detail: name }),
  );
  const siblings = Array.isArray(apiJson?.siblings)
    ? apiJson.siblings.filter((file): file is Record<string, unknown> => Boolean(asObj(file)))
    : [];

  const filename = selection?.filename;
  if (!response && (filename ? /\.basalt$/i.test(filename) : isBasaltRepo(repoId))) {
    report({ stage: 'configuration', detail: 'Basalt model pack' });
    if (
      !isBasaltRepo(repoId) ||
      apiJson?.id !== BASALT_REPO ||
      apiJson.library_name !== 'basalt' ||
      asObj(apiJson.cardData)?.base_model !== 'Qwen/Qwen4-35B-A3B'
    )
      throw new Error(unsupportedBasalt);

    report({ stage: 'metadata', detail: 'Checking file sizes and SHA-256 checksums' });
    const packs = verifiedBasaltPacks(siblings)
      .map((id) => basaltSpec(id, revision))
      .filter((spec) => !filename || spec.basalt.filename === filename);
    if (!packs.length)
      throw new Error(
        'Could not match this Basalt file to a supported version. Check its filename, size and checksum on Hugging Face.',
      );
    if (packs.length > 1) {
      const choices = packs.map(({ basalt: { filename, fileSize } }) => ({
        filename,
        fileSize,
        url: `https://huggingface.co/${BASALT_REPO}/resolve/${revision}/${filename}`,
      }));
      throw Object.assign(new Error('Choose the Basalt file to simulate.'), { choices });
    }

    report({ stage: 'analysis' });
    const [spec] = packs;
    const { basalt } = spec;
    return {
      spec,
      maxContext: spec.maxContext,
      detectedQuantId: 'native',
      detectedLabQuantId: 'native',
      detectedNotes: [
        `${basalt.filename} at ${revision.slice(0, 8)}`,
        'Hub file size and SHA-256 match the Basalt profile.',
        'Text decode includes the selected drafter and excludes the vision encoder.',
      ],
      estimateNotice:
        `The ${(basalt.fileSize / 2 ** 30).toFixed(2)} GiB file includes vision weights and two drafters. ` +
        'Simulation Lab estimates text generation with Basalt and at most one drafter.',
    };
  }

  async function importGguf(): Promise<HfParseResult> {
    const { modelFromGguf } = await import('../inference/ggufModel');
    report({ stage: 'configuration', detail: 'GGUF directory' });
    const file = await fetchHfGguf(
      repoId,
      revision,
      siblings,
      selection?.filename,
      signal,
      (part, count, largeDirectory) => {
        beginRange(largeDirectory);
        report({
          stage: 'metadata',
          detail: count > 1 ? `GGUF shard ${part} of ${count}` : 'GGUF header',
        });
      },
      (bytes) =>
        report({ stage: 'metadata', detail: Math.ceil(bytes / 1024) + ' KiB of header read' }),
    ).catch((error: unknown) => {
      if (signal.aborted) throw new Error('The GGUF header read timed out. Retry the import.');
      throw error;
    });
    report({ stage: 'analysis' });
    const spec = modelFromGguf(repoId, revision, file);
    const { filename, quantId, tensorCount, shardCount } = spec.gguf;
    const estimateNotice = (spec.gguf.skippedDraftBytes ?? 0) > 0
      ? 'Base model only. Speculation is off, so the bundled MTP draft layer is excluded.'
      : spec.gguf.architecture === 'glm4'
        ? 'Text inference only. Image input and the vision projector are excluded.'
        : undefined;
    return {
      ...(estimateNotice && { estimateNotice }),
      spec: { ...spec, sourceKind: 'gguf', hfRevision: revision },
      detectedQuantId: quantId,
      detectedLabQuantId: quantId,
      maxContext: spec.maxContext,
      detectedNotes: [
        `GGUF ${filename} at ${revision.slice(0, 8)}`,
        shardCount && shardCount > 1
          ? `${tensorCount} stored tensors across ${shardCount} verified shard directories`
          : `${tensorCount} stored tensors`,
        ...(estimateNotice ? [estimateNotice] : []),
        'Workspace and device overhead remain estimates.',
      ],
    };
  }
  // A pasted file identifies a specific artifact even in a mixed repository.
  if (!response) return importGguf();
  if (response.status === 401 || response.status === 403) {
    if (apiJson) {
      throw new Error(
        `Repo "${repoId}" is gated on Hugging Face. Open its Files and versions tab, copy config.json, and choose "Paste JSON instead".`,
      );
    }
    throw new Error(
      `Model "${repoId}" was not found on Hugging Face (or is private). Double-check the Repo ID using the copy icon next to the model title on Hugging Face.`,
    );
  }
  if (selection?.params && !response.data)
    throw new Error(
      'Could not read params.json at this revision. Check the file URL or paste its contents.',
    );
  const useParams =
    selection?.params ||
    (response.status === 404 &&
      siblings.some((s) => s.rfilename === 'params.json') &&
      !siblings.some((s) => typeof s.rfilename === 'string' && /\.gguf$/i.test(s.rfilename)));
  if (useParams) {
    if (revision === 'main')
      throw new Error('Could not verify the revision. Retry or paste params.json.');
    if (!selection?.params) report({ stage: 'configuration', detail: 'params.json' });
    const params = selection?.params
      ? response
      : await fetchImportJson(rawUrl + 'params.json', signal, 2_000_000).catch(() => {
          throw new Error('Could not read params.json. Retry or paste the file contents.');
        });
    if (
      !params.data ||
      params.data.dim == null ||
      params.data.n_layers == null ||
      params.data.num_hidden_layers != null ||
      params.data.text_config
    )
      throw new Error(
        'Missing Mistral model dimensions in params.json. Check the file or choose a complete GGUF.',
      );
    report({ stage: 'metadata', detail: 'Checkpoint sizes' });
    const bytes = mistralArchiveBytes(siblings);
    report({ stage: 'analysis' });
    const parsed = parseHuggingFaceConfigJson(params.data, repoId, {
      safetensorsTotalBytes: bytes,
    });
    const estimateNotice = bytes
      ? 'Checkpoint size is ' +
        round2(bytes / 2 ** 30) +
        ' GiB. Runtime memory is estimated from params.json.'
      : 'Using params.json only. The size of the complete checkpoint could not be verified.';
    return {
      ...parsed,
      estimateNotice,
      spec: { ...parsed.spec, sourceKind: 'hub-config', hfRevision: revision },
      detectedNotes: [estimateNotice, ...parsed.detectedNotes],
    };
  }
  if (response.status === 404) {
    if (siblings.some((s) => typeof s.rfilename === 'string' && /\.gguf$/i.test(s.rfilename)))
      return importGguf();
    // A declared parent is only a hint. Merges and other derivatives can
    // change the number of layers, vocabulary or tensor representations.
    const base = asObj(apiJson?.cardData)?.base_model;
    const parent = Array.isArray(base) && base.length === 1 ? base[0] : base;
    const hint =
      typeof parent === 'string' &&
      parent.length <= 200 &&
      parent !== repoId &&
      parent.split('/').length === 2 &&
      parent.split('/').every((part) => HF_SLUG_SEGMENT_RE.test(part))
        ? ` The model card names ${parent} as a base. Its architecture may differ.`
        : '';
    const paths = siblings
      .map((s) => s.rfilename)
      .filter((p): p is string => typeof p === 'string');
    throw new Error(missingArchitecture(paths) + hint);
  }
  // GGUF publishers often include the upstream config.json. Show their
  // pinned files for repository links but honor explicit config links and
  // the usual architecture import for mixed checkpoint repositories.
  if (
    response.data &&
    /[-_.]gguf$/i.test(repoId) &&
    (!selection || /\/tree\//i.test(input.split(/[?#]/, 1)[0])) &&
    siblings.some((s) => s.rfilename === 'config.json') &&
    siblings.some((s) => typeof s.rfilename === 'string' && /\.gguf$/i.test(s.rfilename)) &&
    !siblings.some(
      (s) =>
        typeof s.rfilename === 'string' &&
        /\.(?:safetensors|bin|pth|pt|basalt)$/i.test(s.rfilename),
    )
  )
    return importGguf();
  if (!response.data) {
    throw new Error(
      `Hugging Face returned HTTP ${response.status} for "${repoId}". Paste config.json below.`,
    );
  }

  report({ stage: 'metadata' });
  const json = response.data;
  const rootObj = asObj(json);
  const nestedCfg =
    asObj(rootObj?.language_config) ?? asObj(rootObj?.text_config) ?? asObj(rootObj?.llm_config);
  const hasInlineQuantConfig = Boolean(
    asObj(rootObj?.quantization_config) ?? asObj(nestedCfg?.quantization_config),
  );

  let hubMeta: HfHubMetadata | undefined;
  if (apiJson) {
    try {
      const st = asObj(apiJson.safetensors);
      const stTotal = posNum(st?.total);
      const stParams = asObj(st?.parameters) as Record<string, number> | null;

      // Exact summed safetensors byte size from HF Hub blobs metadata (prefers root shards over /original duplicates)
      const allStFiles = siblings.filter(
        (s) => typeof s.rfilename === 'string' && s.rfilename.endsWith('.safetensors'),
      );
      const rootStFiles = allStFiles.filter(
        (s) => typeof s.rfilename === 'string' && !s.rfilename.includes('/'),
      );
      const targetStFiles = rootStFiles.length > 0 ? rootStFiles : allStFiles;
      let safetensorsTotalBytes = 0;
      for (const f of targetStFiles) {
        const lfs = asObj(f.lfs);
        const sz = posNum(f.size) ?? posNum(lfs?.size) ?? 0;
        safetensorsTotalBytes += sz;
      }

      // Fetch hf_quant_config.json when present and config.json lacks quantization_config
      let hfQuantConfig: Record<string, unknown> | undefined;
      const quantFile = siblings.find((s) => s.rfilename === 'hf_quant_config.json');
      if (quantFile && !hasInlineQuantConfig) {
        const qSize = posNum(quantFile.size) ?? posNum(asObj(quantFile.lfs)?.size) ?? 0;
        if (qSize <= 8_000_000) {
          try {
            hfQuantConfig = (
              await fetchImportJson(rawUrl + 'hf_quant_config.json', signal, 8_000_000)
            ).data;
          } catch {
            // Optional fallback metadata
          }
        }
      }

      const shardFilenames = targetStFiles
        .map((f) => (typeof f.rfilename === 'string' ? f.rfilename : ''))
        .filter(Boolean);
      const safetensorsHeader = await fetchAllSafetensorsHeaders(
        `https://huggingface.co/${repoId}/resolve/${revision}/`,
        shardFilenames,
        signal,
        (completed) => report({ stage: 'metadata', completed, total: shardFilenames.length }),
      );

      // If headers were skipped (e.g. > 2.5 MB giant NVFP4 headers) and still no quant config while U8 exists,
      // inspect small model.safetensors.index.json for *_weight_scale_2 patterns.
      let safetensorsTensorNames: string[] | undefined;
      const hasU8 = Boolean(stParams && (stParams['U8'] ?? 0) > 0);
      if (!safetensorsHeader && !hasInlineQuantConfig && !hfQuantConfig && hasU8) {
        const idxFile = siblings.find((s) => s.rfilename === 'model.safetensors.index.json');
        const idxSize = idxFile
          ? (posNum(idxFile.size) ?? posNum(asObj(idxFile.lfs)?.size) ?? 0)
          : 0;
        if (idxFile && !idxFile.lfs && idxSize > 0 && idxSize <= 5_000_000) {
          try {
            const idxJson = (
              await fetchImportJson(rawUrl + 'model.safetensors.index.json', signal, 5_000_000)
            ).data;
            if (idxJson) {
              const wm = asObj(idxJson?.weight_map);
              if (wm) safetensorsTensorNames = Object.keys(wm);
              const idxMeta = asObj(idxJson?.metadata);
              const idxBytes = posNum(idxMeta?.total_size);
              if (idxBytes && !safetensorsTotalBytes) safetensorsTotalBytes = idxBytes;
            }
          } catch {
            // Optional index pattern check
          }
        }
      }

      if (
        stTotal ||
        stParams ||
        safetensorsTotalBytes > 0 ||
        hfQuantConfig ||
        safetensorsTensorNames ||
        safetensorsHeader
      ) {
        hubMeta = {
          safetensorsTotal: stTotal,
          safetensorsDtypes: stParams ?? undefined,
          safetensorsTotalBytes: safetensorsTotalBytes > 0 ? safetensorsTotalBytes : undefined,
          hfQuantConfig,
          safetensorsTensorNames,
          safetensorsHeader,
        };
      }
    } catch {
      // Optional metadata enhancement; ignore API JSON parse errors
    }
  }

  report({ stage: 'analysis' });
  const source = parseHuggingFaceConfigJson(json, repoId, hubMeta);
  const parsed: HfParseResult = {
    ...source,
    spec: {
      ...source.spec,
      sourceKind: 'hub-config',
      hfRevision: revision === 'main' ? undefined : revision,
    },
  };
  if (hubMeta?.safetensorsHeader) return parsed;
  const estimateNotice = hubMeta
    ? 'Tensor headers unavailable. Estimates use config.json and Hub metadata.'
    : 'Tensor headers unavailable. Estimates use config.json only.';
  return { ...parsed, estimateNotice, detectedNotes: [estimateNotice, ...parsed.detectedNotes] };
}
