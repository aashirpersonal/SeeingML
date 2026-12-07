import type { EmbedId } from './embeds';

export interface ToolFaqItem {
  readonly question: string;
  readonly answer: string;
}

export interface ToolRelatedGuide {
  readonly slug: string;
  readonly title: string;
  readonly reason: string;
}

export interface InteractiveTool {
  readonly slug: string;
  readonly title: string;
  readonly shortTitle: string;
  readonly tagline: string;
  readonly description: string;
  readonly category: string;
  readonly badge: string;
  readonly status: 'live' | 'planned';
  readonly accent: string;
  readonly embedId?: EmbedId;
  readonly highlights: readonly string[];
  readonly relatedGuides: readonly ToolRelatedGuide[];
  readonly seo: {
    readonly title: string;
    readonly description: string;
    readonly keywords: readonly string[];
    readonly ogImage: string;
    readonly ogImageAlt: string;
  };
  readonly faq: readonly ToolFaqItem[];
  readonly publishedAt: string;
  readonly updatedAt: string;
}

export const INTERACTIVE_TOOLS: readonly InteractiveTool[] = [
  {
    slug: 'llm-vram-calculator',
    title: 'LLM VRAM, KV Cache & GPU Planner',
    shortTitle: 'LLM VRAM Calculator',
    tagline:
      'See exact model weights, growing KV cache cliffs, and estimated tokens/sec across RTX GPUs, Apple Silicon Macs, and H100 clusters.',
    description:
      'Interactive LLM VRAM calculator and KV cache memory planner for local inference (llama.cpp GGUF, vLLM FP8/FP16) and LoRA or QLoRA fine-tuning.',
    category: 'LLM Systems & Hardware',
    badge: 'Live Tool · Embeddable',
    status: 'live',
    accent: 'var(--color-domain-7)',
    embedId: 'llm-vram-calculator',
    highlights: [
      'Live GPU VRAM cutaway tank with 1-click Make It Fit fixes',
      'Interactive Context Cliff curve comparing MHA vs GQA vs MLA',
      'Bandwidth-bound tok/s speed estimates for dense and MoE models',
      'Inference, LoRA, and QLoRA modes + shareable URLs and PNG spec cards',
    ],
    relatedGuides: [
      {
        slug: 'transformers',
        title: 'Transformer Architecture & KV Cache',
        reason: 'See visually how attention blocks reuse cached Key and Value vectors instead of recomputing past tokens.',
      },
      {
        slug: 'prompt-caching',
        title: 'Prompt Caching Explained Visually',
        reason: 'See how API providers reuse precomputed KV cache prefixes across turns to cut LLM bills up to 90% and avoid TTL cliffs.',
      },
      {
        slug: 'self-attention',
        title: 'Self-Attention & the Attention Mechanism',
        reason: 'Understand why Queries, Keys, and Values scale with sequence length and head count.',
      },
      {
        slug: 'fine-tuning-lora-rlhf',
        title: 'LoRA Fine-Tuning, RLHF & DPO',
        reason: 'See how low-rank adapter matrices shrink trainable weights and AdamW optimizer memory by over 95%.',
      },
    ],
    seo: {
      title: 'LLM VRAM Calculator: KV Cache & GPU Planner | SeeingML',
      description:
        'Calculate LLM VRAM, KV cache, and tokens/sec for Llama, Qwen, DeepSeek, and llama.cpp GGUF models. Visualize memory cliffs across RTX, Mac, and H100 GPUs.',
      keywords: [
        'llm vram calculator',
        'llama.cpp calculate vram',
        'kv cache calculator',
        'how much vram do i need for llms',
        '8gb vram llm',
        'llm training calculator',
        'Q4_K_M vram',
        'FP8 vs FP16 vram',
        'GQA vs MHA kv cache',
        'QLoRA vram calculator',
      ],
      ogImage: 'https://seeingml.com/og/llm-vram-calculator.png',
      ogImageAlt: 'LLM VRAM Calculator: live GPU memory cutaway tank and KV cache cliff chart on SeeingML',
    },
    faq: [
      {
        question: 'How much VRAM do I need to run an LLM locally?',
        answer:
          'Start with model weights: divide total parameters (in billions) by 2 for 4-bit GGUF quantization (roughly 0.6 GB per billion parameters including block overhead), or multiply by 2 for FP16/BF16. Then add KV cache for your context length plus 0.5 to 1.5 GB for CUDA or Metal runtime buffers. A 7B to 8B model in Q4_K_M needs roughly 6 to 7 GB of VRAM at 8K context, while a 70B model in Q4_K_M needs around 42 to 46 GB.',
      },
      {
        question: 'How does llama.cpp calculate VRAM for GGUF formats like Q4_K_M?',
        answer:
          'GGUF formats pack weights into small quantized blocks alongside scale constants, so effective bits per weight (bpw) are slightly higher than the nominal bit count. For example, Q4_K_M averages about 4.85 bpw, Q5_K_M about 5.7 bpw, Q6_K about 6.6 bpw, and Q8_0 about 8.5 bpw. Total VRAM equals loaded GPU layer weights plus KV cache (FP16, Q8_0, or Q4_0) plus compute scratch buffers.',
      },
      {
        question: 'Why does the KV cache explode at long context lengths, and how do GQA and MLA help?',
        answer:
          'Every token in your conversation stores Key and Value tensors across every Transformer layer so the model avoids recomputing past tokens. Classic Multi-Head Attention (MHA) stores full K and V heads for every query head. Grouped-Query Attention (GQA) shares one KV head across 4 to 8 query heads (cutting KV cache 4x to 8x), and DeepSeek Multi-head Latent Attention (MLA) compresses K and V into a tiny shared 576-element latent vector, cutting 128K context cache by over 50x.',
      },
      {
        question: 'Can I run a capable LLM on an 8 GB VRAM GPU?',
        answer:
          'Yes. On an 8 GB GPU such as an RTX 4060, 7B to 8B models like Llama 3.1 8B or Qwen 2.5 7B fit comfortably in GGUF Q4_K_M (~4.5 GB weights) with room for 8K to 16K context. Switching KV cache quantization to FP8 or Q8_0 pushes safe context even further without noticeable quality loss.',
      },
      {
        question: 'Why do MoE models like Qwen 3 30B-A3B and DeepSeek R1 generate tokens faster than dense models?',
        answer:
          'Single-user LLM decoding is memory-bandwidth bound: generating one token requires reading the active weights from VRAM. Mixture-of-Experts (MoE) models must hold all total parameters in memory, yet each token activates only a small subset of experts (for example 3.3B active out of 30.5B total in Qwen 3 30B-A3B). Reading 8x fewer bytes per token produces dramatically higher tokens per second on the exact same GPU.',
      },
      {
        question: 'How much extra VRAM do LoRA and QLoRA fine-tuning need compared to inference?',
        answer:
          'Fine-tuning adds trainable adapter weights, gradients, AdamW optimizer states, and forward activations saved for backpropagation. Standard LoRA keeps the base model in 16-bit BF16, while QLoRA quantizes the frozen base weights to 4-bit NF4 and uses 8-bit paged AdamW, cutting base weight memory by nearly 4x. Turning on gradient checkpointing shrinks activation memory by roughly 5x to 8x so an 8B model can be QLoRA fine-tuned on a single 12 GB or 16 GB consumer GPU.',
      },
    ],
    publishedAt: '2026-12-06T00:00:00Z',
    updatedAt: '2026-12-06T00:00:00Z',
  },
  {
    slug: 'confusion-matrix-calculator',
    title: 'Confusion Matrix, F1 & ROC-AUC Playground',
    shortTitle: 'Confusion Matrix Calculator',
    tagline:
      'Drag live decision thresholds across real-world scenarios, spotlight exact Precision, Recall, and F1 cells on hover, and analyze 2x2, 3x3, or 4x4 matrices.',
    description:
      'Visual confusion matrix, F1 score, precision, recall, MCC, and ROC-AUC / Precision-Recall curve calculator with interactive threshold control, Python sklearn export, and slide-ready PNGs.',
    category: 'Evaluation & Metrics',
    badge: 'Live Tool · Embeddable',
    status: 'live',
    accent: 'var(--color-domain-4)',
    embedId: 'confusion-matrix-calculator',
    highlights: [
      'Draggable Threshold Theatre with Fraud, Cancer, and Spam presets',
      'Hover-to-Spotlight 2x2, 3x3, and 4x4 numerator/denominator cells',
      'Synced ROC-AUC and Precision-Recall curves exposing the Accuracy Paradox',
      '1-click Python sklearn export, paste NumPy/CSV, and PNG slide cards',
    ],
    relatedGuides: [
      {
        slug: 'imbalanced-data',
        title: 'Precision, Recall, F1 Score & Imbalanced Data',
        reason: 'Explore the 99% accuracy trap visually and see how thresholds reshape Precision, Recall, F1, and PR curves.',
      },
      {
        slug: 'logistic-regression',
        title: 'Logistic Regression & Classification Thresholds',
        reason: 'See how a sigmoid curve turns raw feature scores into probabilities before your decision gate splits them.',
      },
      {
        slug: 'decision-trees',
        title: 'Decision Trees & Split Impurity',
        reason: 'Understand how tree leaves output class proportions that feed straight into a confusion matrix.',
      },
      {
        slug: 'cross-validation',
        title: 'Cross-Validation & K-Fold Evaluation',
        reason: 'Learn why averaging F1 and ROC-AUC across stratified folds prevents lucky test-split illusions.',
      },
    ],
    seo: {
      title: 'Confusion Matrix & F1 Score Calculator | SeeingML',
      description:
        'Free visual confusion matrix, F1 score, precision, recall & ROC-AUC calculator. Drag live thresholds, test 2x2 and 3x3 matrices, and export slide-ready PNGs.',
      keywords: [
        'confusion matrix calculator',
        'f1 score calculator',
        'f1 score calculation',
        'precision calculator',
        'recall calculator',
        'accuracy calculator',
        '3x3 confusion matrix',
        'roc auc calculator',
        'precision recall calculator',
        'accuracy precision recall f1 score formula',
        'how to read a roc curve',
      ],
      ogImage: 'https://seeingml.com/og/confusion-matrix-calculator.png',
      ogImageAlt: 'Confusion Matrix, F1 & ROC-AUC Playground: interactive 2x2 matrix and ROC curve on SeeingML',
    },
    faq: [
      {
        question: 'What is a confusion matrix and how do you read it?',
        answer:
          'A confusion matrix is a table that compares what a classifier predicted (columns) against what actually happened in ground truth (rows). In a binary 2x2 matrix, correct calls sit on the main diagonal (True Positives and True Negatives), while mistakes sit off the diagonal (False Positives are false alarms, and False Negatives are missed detections).',
      },
      {
        question: 'What is the difference between Precision and Recall?',
        answer:
          'Precision asks: out of every item the model flagged as positive, what fraction was genuinely positive (TP / (TP + FP))? Recall (Sensitivity or True Positive Rate) asks: out of every real positive case in the dataset, what fraction did the model catch (TP / (TP + FN))? Raising the decision threshold usually increases Precision while lowering Recall.',
      },
      {
        question: 'Why does F1 score use the harmonic mean instead of a simple average?',
        answer:
          'A simple arithmetic average lets a broken classifier cheat: predicting every item positive gives 100% Recall and 1% Precision on rare fraud, averaging 50.5%. The harmonic mean 2 * P * R / (P + R) heavily penalizes lopsided scores, collapsing that same classifier down to an F1 of 0.02 so both Precision and Recall must stay strong.',
      },
      {
        question: 'When should I use ROC-AUC vs a Precision-Recall curve on imbalanced data?',
        answer:
          'Use ROC-AUC when classes are roughly balanced or when both False Positive Rate and True Positive Rate matter equally. When positives are rare (such as 1% bank fraud), huge True Negative counts keep FPR artificially tiny, making ROC-AUC look overly optimistic (~0.95). A Precision-Recall curve ignores True Negatives and immediately exposes true alert quality against the class prevalence baseline.',
      },
      {
        question: 'How do Macro, Micro, and Weighted F1 differ on a 3x3 or 4x4 confusion matrix?',
        answer:
          'Macro F1 averages each class F1 equally regardless of class size, so rare classes have full voice. Weighted F1 weights each class by its actual support, so majority classes dominate the number. Micro F1 pools all True Positives, False Positives, and False Negatives globally before dividing, which equals overall Accuracy for single-label multi-class classification.',
      },
      {
        question: 'What does Matthews Correlation Coefficient (MCC) measure?',
        answer:
          'MCC produces a single correlation score between -1 (total disagreement), 0 (random guessing), and +1 (perfect predictions) using all four quadrants of the confusion matrix (TP, FP, FN, TN). Unlike Accuracy or even F1, MCC only scores high when the classifier performs well on both positive and negative classes simultaneously, making it one of the most reliable summaries for imbalanced datasets.',
      },
    ],
    publishedAt: '2026-12-06T00:00:00Z',
    updatedAt: '2026-12-06T00:00:00Z',
  },
  {
    slug: 'token-context-budgeter',
    title: 'Token & Context Window Budgeter',
    shortTitle: 'Token Budgeter',
    tagline: 'Compare BPE tokenization cost, system prompt overhead, and RAG context budgets side by side.',
    description: 'Interactive token counter and API context window cost visualizer.',
    category: 'LLM Systems & Hardware',
    badge: 'Coming Next',
    status: 'planned',
    accent: 'var(--color-domain-3)',
    highlights: ['Live prompt vs RAG vs output token slices', 'Multi-model cost and latency breakdown'],
    relatedGuides: [],
    seo: {
      title: 'Token & Context Window Budgeter | SeeingML',
      description: 'Compare tokenization and context budgets visually.',
      keywords: ['token budgeter'],
      ogImage: 'https://seeingml.com/og/tools.png',
      ogImageAlt: 'SeeingML Interactive Tools',
    },
    faq: [],
    publishedAt: '2026-12-06T00:00:00Z',
    updatedAt: '2026-12-06T00:00:00Z',
  },
  {
    slug: 'vector-ram-estimator',
    title: 'Vector Database RAM & Index Planner',
    shortTitle: 'Vector RAM Planner',
    tagline: 'Size HNSW, IVF-Flat, SQ8, and Product Quantization memory budgets from 100K to 100M embeddings.',
    description: 'Interactive memory sizing calculator for Qdrant, pgvector, Milvus, and FAISS.',
    category: 'RAG & Search Infrastructure',
    badge: 'Coming Next',
    status: 'planned',
    accent: 'var(--color-domain-4)',
    highlights: ['Exact HNSW graph edge overhead sizing', 'SQ8 vs PQ vs Binary quantization savings'],
    relatedGuides: [],
    seo: {
      title: 'Vector Database RAM & Index Planner | SeeingML',
      description: 'Estimate vector database RAM across HNSW, IVF, and PQ.',
      keywords: ['vector database ram calculator'],
      ogImage: 'https://seeingml.com/og/tools.png',
      ogImageAlt: 'SeeingML Interactive Tools',
    },
    faq: [],
    publishedAt: '2026-12-06T00:00:00Z',
    updatedAt: '2026-12-06T00:00:00Z',
  },
] as const;

export const LIVE_TOOLS = INTERACTIVE_TOOLS.filter((t) => t.status === 'live');
export const PLANNED_TOOLS = INTERACTIVE_TOOLS.filter((t) => t.status === 'planned');

export function getToolBySlug(slug: string): InteractiveTool | undefined {
  return INTERACTIVE_TOOLS.find((t) => t.slug === slug);
}
