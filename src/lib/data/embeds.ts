import { GPU_PRESETS } from './hardwareCatalog';
import { MODEL_PRESETS } from './llmModels';
import { INFERENCE_ENGINE_CATALOG } from './inferenceEngines';
import { VPS_PROVIDERS } from './vpsCatalog';

const GPU_PRESET_COUNT = GPU_PRESETS.length;
const MODEL_COUNT_LABEL = `${MODEL_PRESETS.length}+`;
const ENGINE_COUNT = INFERENCE_ENGINE_CATALOG.length;
const VPS_PROVIDER_COUNT = VPS_PROVIDERS.length;

export type EmbedId =
  | 'llm-vram-calculator'
  | 'llm-rig-lab'
  | 'confusion-matrix-calculator'
  | 'vector-db-3d'
  | 'gradient-descent-3d'
  | 'prompt-caching-lab';

export interface EmbedDefinition {
  readonly id: EmbedId;
  readonly title: string;
  readonly parentTitle: string;
  readonly parentPath: string;
  readonly canonicalUrl: string;
  readonly description: string;
  readonly heights: {
    readonly compact: number;
    readonly standard: number;
    readonly tall: number;
  };
}

export const EMBEDS: readonly EmbedDefinition[] = [
  {
    id: 'llm-vram-calculator',
    title: 'LLM VRAM Calculator, KV Cache & GPU Planner',
    parentTitle: 'LLM VRAM Calculator',
    parentPath: '/tools/llm-vram-calculator/',
    canonicalUrl: 'https://seeingml.com/tools/llm-vram-calculator/',
    description: `Interactive LLM VRAM, KV cache, MoE streaming, and GPU cluster planner for ${MODEL_COUNT_LABEL} models plus live Hugging Face safetensors import across ${GPU_PRESET_COUNT} GPUs, Macs, and CPUs.`,
    heights: {
      compact: 640,
      standard: 780,
      tall: 940,
    },
  },
  {
    id: 'llm-rig-lab',
    title: 'LLM Simulation Lab: Rig Builder, Optimizer & Cost Planner',
    parentTitle: 'LLM Simulation Lab',
    parentPath: '/tools/llm-rig-lab/',
    canonicalUrl: 'https://seeingml.com/tools/llm-rig-lab/',
    description: `Simulate any GPU, multi-GPU, Mac, CPU, or mixed rig across ${GPU_PRESET_COUNT} hardware presets, ${ENGINE_COUNT} inference engines, ${MODEL_COUNT_LABEL} local LLMs, and ${VPS_PROVIDER_COUNT} verified monthly VPS providers.`,
    heights: {
      compact: 720,
      standard: 880,
      tall: 1060,
    },
  },
  {
    id: 'confusion-matrix-calculator',
    title: 'Confusion Matrix Calculator: Precision, Recall, F1 & ROC-AUC',
    parentTitle: 'Confusion Matrix Calculator',
    parentPath: '/tools/confusion-matrix-calculator/',
    canonicalUrl: 'https://seeingml.com/tools/confusion-matrix-calculator/',
    description:
      'Interactive confusion matrix, F1 score, sensitivity, specificity, Wilson 95% CI, and real ROC-AUC / Precision-Recall calculator with 2x2/3x3/4x4 and y_true/y_score support.',
    heights: {
      compact: 760,
      standard: 940,
      tall: 1120,
    },
  },
  {
    id: 'vector-db-3d',
    title: '3D Vector Databases & HNSW Explorer',
    parentTitle: 'Vector Databases & HNSW',
    parentPath: '/learn/vector-databases/',
    canonicalUrl: 'https://seeingml.com/learn/vector-databases/',
    description:
      'Interactive 3D WebGL HNSW skip-graph explorer comparing Flat Scan, IVF Voronoi zones, and multi-layer HNSW search.',
    heights: {
      compact: 660,
      standard: 800,
      tall: 960,
    },
  },
  {
    id: 'gradient-descent-3d',
    title: '3D Topographic Gradient Descent Mountain',
    parentTitle: 'Gradient Descent & Adam Optimizer',
    parentPath: '/learn/gradient-descent/',
    canonicalUrl: 'https://seeingml.com/learn/gradient-descent/',
    description:
      'Interactive 3D WebGL loss mountain racing Vanilla SGD, Momentum, Adam, and AdamW across bowls, narrow canyons, local minima, saddle passes, and Rosenbrock ridges.',
    heights: {
      compact: 720,
      standard: 880,
      tall: 1020,
    },
  },
  {
    id: 'prompt-caching-lab',
    title: 'Prompt Caching Prefix Domino Wall',
    parentTitle: 'Prompt Caching Explained Visually',
    parentPath: '/learn/prompt-caching/',
    canonicalUrl: 'https://seeingml.com/learn/prompt-caching/',
    description:
      'Interactive LLM prompt caching lab: drag prompt blocks to trigger and fix prefix cache misses, toggle explicit breakpoints, and compare Claude, OpenAI, Gemini, and AWS Bedrock savings.',
    heights: {
      compact: 740,
      standard: 880,
      tall: 1040,
    },
  },
] as const;

export function getEmbedById(id: string): EmbedDefinition | undefined {
  return EMBEDS.find((item) => item.id === id);
}
