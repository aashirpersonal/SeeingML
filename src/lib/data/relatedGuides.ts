// Semantic cross-guide links keyed by chapter.id so every guide connects
// contextually to closely related guides across paths (hub-and-spoke SEO).
export const RELATED_GUIDE_IDS: Record<string, readonly string[]> = {
  // Path 01: How Machines Learn
  'linear-regression': ['gradient-descent', 'overfitting-underfitting', 'feature-engineering'],
  'logistic-regression': ['imbalanced-data', 'activation-functions', 'support-vector-machines'],
  'train-validation-test-splits': ['cross-validation', 'overfitting-underfitting', 'normalisation-scaling'],
  'overfitting-underfitting': ['dropout-batch-normalisation', 'cross-validation', 'random-forests'],
  'cross-validation': ['train-validation-test-splits', 'imbalanced-data', 'gradient-boosting'],
  'imbalanced-data': ['logistic-regression', 'cross-validation', 'decision-trees'],

  // Path 02: Working With Data
  'descriptive-statistics': ['probability-distributions', 'data-quality-outliers', 'normalisation-scaling'],
  'probability-distributions': ['descriptive-statistics', 'data-quality-outliers', 'llm-text-generation'],
  'data-quality-outliers': ['linear-regression', 'normalisation-scaling', 'descriptive-statistics'],
  'categorical-encoding': ['feature-engineering', 'decision-trees', 'gradient-boosting'],
  'normalisation-scaling': ['k-nearest-neighbours', 'gradient-descent', 'principal-component-analysis'],
  'similarity-distance': ['k-nearest-neighbours', 'vector-databases', 'vectors-dot-products'],
  'feature-engineering': ['categorical-encoding', 'principal-component-analysis', 'gradient-boosting'],
  'principal-component-analysis': ['eigenvectors', 'vector-spaces-basis', 'normalisation-scaling'],

  // Path 03: Core ML Models
  'k-nearest-neighbours': ['similarity-distance', 'vector-databases', 'normalisation-scaling'],
  'decision-trees': ['random-forests', 'gradient-boosting', 'categorical-encoding'],
  'random-forests': ['decision-trees', 'gradient-boosting', 'overfitting-underfitting'],
  'gradient-boosting': ['decision-trees', 'random-forests', 'imbalanced-data'],
  'support-vector-machines': ['logistic-regression', 'normalisation-scaling', 'neural-networks'],
  'k-means-clustering': ['similarity-distance', 'principal-component-analysis', 'k-nearest-neighbours'],

  // Path 04: Neural Networks & Deep Learning
  'neural-networks': ['activation-functions', 'backpropagation', 'matrix-multiplication'],
  'activation-functions': ['neural-networks', 'backpropagation', 'dropout-batch-normalisation'],
  'backpropagation': ['the-chain-rule', 'gradient-descent', 'neural-networks'],
  'gradient-descent': ['derivatives-gradients', 'backpropagation', 'normalisation-scaling'],
  'dropout-batch-normalisation': ['overfitting-underfitting', 'neural-networks', 'transformers', 'normalisation-scaling'],
  'convolutional-neural-networks': ['neural-networks', 'dropout-batch-normalisation', 'transformers'],

  // Path 05: Modern AI & LLMs
  'tokenisation-embeddings': ['self-attention', 'vector-databases', 'similarity-distance'],
  'self-attention': ['transformers', 'kv-cache-context-window', 'prompt-caching', 'tokenisation-embeddings'],
  'transformers': ['self-attention', 'kv-cache-context-window', 'mixture-of-experts-moe', 'llm-text-generation'],
  'llm-text-generation': ['transformers', 'llm-inference-prefill-decode', 'prompt-caching', 'fine-tuning-lora-rlhf'],
  'fine-tuning-lora-rlhf': ['llm-quantization', 'local-llm-hardware', 'vector-spaces-basis', 'rag-and-ai-agents'],
  'vector-databases': ['tokenisation-embeddings', 'similarity-distance', 'k-nearest-neighbours', 'rag-and-ai-agents'],
  'rag-and-ai-agents': ['prompt-caching', 'llm-serving-engines', 'vector-databases', 'tokenisation-embeddings'],
  'prompt-caching': ['kv-cache-context-window', 'llm-serving-engines', 'rag-and-ai-agents', 'transformers'],

  // Path 06: Local LLMs & AI Hardware
  'local-llm-hardware': ['llm-quantization', 'kv-cache-context-window', 'gpu-offloading-parallelism', 'local-llm-engines', 'llm-text-generation', 'transformers'],
  'llm-quantization': ['local-llm-hardware', 'kv-cache-context-window', 'local-llm-engines', 'fine-tuning-lora-rlhf', 'transformers'],
  'kv-cache-context-window': ['prompt-caching', 'llm-inference-prefill-decode', 'llm-serving-engines', 'self-attention'],
  'llm-inference-prefill-decode': ['kv-cache-context-window', 'mixture-of-experts-moe', 'llm-serving-engines', 'llm-text-generation', 'prompt-caching'],
  'mixture-of-experts-moe': ['gpu-offloading-parallelism', 'local-llm-engines', 'llm-quantization', 'transformers'],
  'gpu-offloading-parallelism': ['mixture-of-experts-moe', 'local-llm-hardware', 'local-llm-engines', 'llm-serving-engines'],
  'local-llm-engines': ['llm-serving-engines', 'llm-quantization', 'mixture-of-experts-moe', 'gpu-offloading-parallelism'],
  'llm-serving-engines': ['local-llm-engines', 'kv-cache-context-window', 'llm-inference-prefill-decode', 'prompt-caching', 'rag-and-ai-agents'],

  // Visual Math Toolkit
  'vectors-dot-products': ['similarity-distance', 'self-attention', 'vector-spaces-basis'],
  'vector-spaces-basis': ['matrix-multiplication', 'principal-component-analysis', 'fine-tuning-lora-rlhf'],
  'matrix-multiplication': ['neural-networks', 'eigenvectors', 'convolutional-neural-networks'],
  'eigenvectors': ['principal-component-analysis', 'matrix-multiplication', 'vector-spaces-basis', 'backpropagation'],
  'derivatives-gradients': ['gradient-descent', 'the-chain-rule', 'linear-regression'],
  'the-chain-rule': ['backpropagation', 'derivatives-gradients', 'neural-networks'],
};
