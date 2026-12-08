export type EmbedId =
  | 'llm-vram-calculator'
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
    description:
      'Interactive LLM VRAM, KV cache, MoE streaming, and GPU cluster planner for 145+ models plus live Hugging Face safetensors import across 74 GPUs, Macs, and CPUs.',
    heights: {
      compact: 640,
      standard: 780,
      tall: 940,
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
