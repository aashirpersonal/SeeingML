import type { Domain, SEOMetadata } from '@lib/types';

function makeSeo(title: string, description: string, slug: string): SEOMetadata {
  const fullTitle = `${title} | SeeingML`;
  const canonicalUrl = `https://seeingml.com/learn/#${slug}`;
  return {
    title: fullTitle,
    description,
    keywords: [],
    canonicalUrl,
    ogTitle: fullTitle,
    ogDescription: description,
    ogImage: 'https://seeingml.com/og/default.png',
    twitterCard: 'summary_large_image',
    twitterTitle: fullTitle,
    twitterDescription: description,
    twitterImage: 'https://seeingml.com/og/default.png',
    jsonLdTypes: ['Course'] as ReadonlyArray<'Course' | 'LearningResource' | 'TechArticle' | 'BreadcrumbList' | 'FAQPage'>,
    noIndex: false,
  };
}

// Beginner-first learning paths (5 core paths + 1 optional Visual Math Toolkit).
// Order is intentional: beginners interact with a real ML model in Path 01 before
// touching abstract linear algebra or calculus.
export const DOMAINS: readonly Domain[] = [
  {
    id: 'how-machines-learn',
    slug: 'how-machines-learn',
    title: 'How Machines Learn',
    shortTitle: 'How ML Learns',
    tagline: 'Start here. See how a computer learns patterns from real examples, with no math degree needed.',
    description:
      'Skip the intimidating textbook intro. Start by drawing prediction lines on real homes, classifying fraud alerts, watching models shrink mistakes step by step, and discovering how to tell real learning apart from memorization.',
    outcome:
      'Explain how a model predicts numbers and yes/no outcomes, measures mistakes, improves on its own, and proves it can handle unseen data.',
    category: 'path',
    flagshipHref: '/learn/linear-regression/',
    overviewMdx: '',
    icon: '',
    color: 'var(--color-domain-1)',
    order: 1,
    topics: ['predicting-from-examples', 'data-splits-evaluation'],
    prerequisiteDomains: [],
    seo: makeSeo(
      'How Machines Learn',
      'Start learning machine learning visually: drag prediction lines, classify yes/no outcomes, and test whether models truly generalize.',
      'how-machines-learn',
    ),
    status: 'published',
    publishedAt: '2026-11-29T00:00:00Z',
    updatedAt: '2026-11-29T00:00:00Z',
  },
  {
    id: 'working-with-data',
    slug: 'working-with-data',
    title: 'Working With Data',
    shortTitle: 'Data',
    tagline: 'Turn messy real-world records like homes, songs, and weather into signal a model can actually use.',
    description:
      'Real data is noisy, skewed, and mixed between numbers and categories. Explore how everyday measurements become clean features, how machines measure similarity, and why too many columns can backfire.',
    outcome:
      'Spot skewed or broken data, turn categories into numbers safely, measure similarity, and simplify dozens of noisy features.',
    category: 'path',
    overviewMdx: '',
    icon: '',
    color: 'var(--color-domain-2)',
    order: 2,
    topics: ['understanding-data', 'features-representations', 'dimensionality'],
    prerequisiteDomains: ['how-machines-learn'],
    seo: makeSeo(
      'Working With Data',
      'From raw real-world records to useful ML features: distributions, encoding, scaling, similarity, and simplifying high-dimensional data visually.',
      'working-with-data',
    ),
    status: 'published',
    publishedAt: '2026-03-22T00:00:00Z',
    updatedAt: '2026-11-29T00:00:00Z',
  },
  {
    id: 'core-ml-models',
    slug: 'core-ml-models',
    title: 'Core ML Models',
    shortTitle: 'Core Models',
    tagline: 'The everyday workhorses: nearest neighbors, decision trees, random forests, gradient boosting, SVMs, and clustering.',
    description:
      'See how classic models carve up real-world problems, from flowchart-like decision trees, ensembles, and maximum-margin streets to grouping unlabeled customers with K-Means.',
    outcome:
      'Understand how KNN, decision trees, random forests, gradient boosting, SVMs, and K-Means work visually, and know when to pick each.',
    category: 'path',
    flagshipHref: '/learn/k-nearest-neighbors/',
    overviewMdx: '',
    icon: '',
    color: 'var(--color-domain-3)',
    order: 3,
    topics: ['core-ml-algorithms'],
    prerequisiteDomains: ['how-machines-learn'],
    seo: makeSeo(
      'Core ML Models',
      'KNN, decision trees, random forests, gradient boosting, SVMs, and K-Means clustering explained through direct visual manipulation.',
      'core-ml-models',
    ),
    status: 'published',
    publishedAt: '2026-11-29T00:00:00Z',
    updatedAt: '2026-11-29T00:00:00Z',
  },
  {
    id: 'neural-networks-deep-learning',
    slug: 'neural-networks-deep-learning',
    title: 'Neural Networks & Deep Learning',
    shortTitle: 'Neural Nets',
    tagline: 'How layers of simple switches learn to bend space, pass blame backward, optimize with Adam, and recognize images.',
    description:
      'Build up from a single weighted neuron and activation functions to backpropagation, gradient descent with Adam, dropout, batch normalization, and convolutional vision filters, seeing every number flow instead of treating networks like black boxes.',
    outcome:
      'Explain perceptrons, ReLU/GELU activations, backpropagation, SGD vs. Adam, dropout and batch norm, and convolutional neural networks visually.',
    category: 'path',
    flagshipHref: '/learn/neural-networks/',
    overviewMdx: '',
    icon: '',
    color: 'var(--color-domain-5)',
    order: 4,
    topics: ['deep-learning-foundations'],
    prerequisiteDomains: ['how-machines-learn'],
    seo: makeSeo(
      'Neural Networks & Deep Learning',
      'From a single neuron and ReLU activations to backpropagation, Adam optimization, dropout, and CNNs: understand deep learning visually.',
      'neural-networks-deep-learning',
    ),
    status: 'published',
    publishedAt: '2026-03-22T00:00:00Z',
    updatedAt: '2026-11-29T00:00:00Z',
  },
  {
    id: 'modern-ai-llms',
    slug: 'modern-ai-llms',
    title: 'Modern AI & LLMs',
    shortTitle: 'Modern AI',
    tagline: 'Tokenization, embeddings, self-attention, Transformers, text generation, LoRA/RLHF, 3D vector databases & HNSW, RAG + AI agents, and prompt caching.',
    description:
      'Demystify modern AI systems visually: how text becomes subword tokens and meaning coordinates, how self-attention links context inside Transformers, how temperature shapes generation, how HNSW vector databases retrieve millions of embeddings in 3D, and how LoRA, RLHF, RAG, AI agents, and prompt caching work in production.',
    outcome:
      'Explain BPE tokenization, embeddings, Q/K/V self-attention, Transformer blocks, temperature/top-p sampling, LoRA, RLHF/DPO, HNSW vector databases, RAG, tool-using AI agents, and prompt caching visually.',
    category: 'path',
    flagshipHref: '/learn/tokenization-embeddings/',
    overviewMdx: '',
    icon: '',
    color: 'var(--color-domain-7)',
    order: 5,
    topics: ['modern-ai-transformers'],
    prerequisiteDomains: ['neural-networks-deep-learning'],
    seo: makeSeo(
      'Modern AI & LLMs',
      'Embeddings, self-attention, Transformers, LLM generation, LoRA, RLHF, 3D vector databases & HNSW, RAG, AI agents, and prompt caching explained visually through 31 interactive labs.',
      'modern-ai-llms',
    ),
    status: 'published',
    publishedAt: '2026-12-01T00:00:00Z',
    updatedAt: '2026-12-06T00:00:00Z',
  },
  {
    id: 'local-llm-systems',
    slug: 'local-llm-systems',
    title: 'Local LLMs & AI Hardware',
    shortTitle: 'Local LLMs',
    tagline: 'Run open AI models on your own GPU, Mac, or server: VRAM, every quantization format, KV cache cliffs, MoE streaming, offloading, and all 12 inference engines.',
    description:
      'Demystify every term you see when running LLMs locally without intimidating jargon: parameters and memory bandwidth, all 20+ quantization formats (GGUF Q4_K_M, IQ4_XS, AWQ, GPTQ, NVFP4, MXFP4, EXL3, MLX), KV cache cliffs and GQA/MLA, prefill vs. decode and speculative decoding, Mixture of Experts streaming, GPU offloading and TP vs. PP clusters, plus Ollama, llama.cpp, LM Studio, MLX, Strata, Basalt, vLLM, SGLang, and TensorRT-LLM.',
    outcome:
      'Size VRAM and KV cache confidently, pick the right quantization format, diagnose slow decode or OOM crashes, and choose the best local runner or production serving engine for any hardware.',
    category: 'path',
    flagshipHref: '/learn/local-llm-hardware/',
    overviewMdx: '',
    icon: '',
    color: 'var(--color-domain-8)',
    order: 6,
    topics: ['local-llm-systems'],
    prerequisiteDomains: [],
    seo: makeSeo(
      'Local LLMs & AI Hardware',
      'Learn how local LLMs run on real hardware visually: VRAM, GGUF and NVFP4 quantization, KV cache, MoE streaming, GPU offloading, Ollama, llama.cpp, vLLM, and SGLang.',
      'local-llm-systems',
    ),
    status: 'published',
    publishedAt: '2026-12-13T00:00:00Z',
    updatedAt: '2026-12-13T00:00:00Z',
  },
  {
    id: 'math-toolkit',
    slug: 'math-toolkit',
    title: 'Visual Math Toolkit',
    shortTitle: 'Math Toolkit',
    tagline: 'Optional visual refreshers on vectors, span, matrices, eigenvectors, gradients, and the chain rule.',
    description:
      'No need to finish this before learning ML. Dip into any of these 6 visual guides whenever you want geometric intuition for vectors, matrix transformations, eigenvectors, gradients, or the chain rule.',
    outcome:
      'Picture vectors as arrows, matrices as space stretchers, eigenvectors as invariant axes, and gradients as uphill compasses, visually first and formulas second.',
    category: 'toolkit',
    flagshipHref: '/learn/vectors-dot-products/',
    overviewMdx: '',
    icon: '',
    color: 'var(--color-domain-4)',
    order: 7,
    topics: ['vectors', 'matrices', 'derivatives'],
    prerequisiteDomains: [],
    seo: makeSeo(
      'Visual Math Toolkit',
      'Optional visual refreshers on vectors, matrices, eigenvectors, gradients, and the chain rule: geometric intuition for the math behind ML.',
      'math-toolkit',
    ),
    status: 'published',
    publishedAt: '2026-03-22T00:00:00Z',
    updatedAt: '2026-12-01T00:00:00Z',
  },
];

export const LEARNING_PATHS = DOMAINS.filter((d) => d.category !== 'toolkit');
export const TOOLKIT_DOMAINS = DOMAINS.filter((d) => d.category === 'toolkit');

export function getDomain(slug: string): Domain | undefined {
  return DOMAINS.find((d) => d.slug === slug);
}
