// Semantic cross-guide links keyed by chapter.id so every guide connects
// contextually to 3-4 closely related guides across paths (hub-and-spoke SEO).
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
  'dropout-batch-normalisation': ['overfitting-underfitting', 'neural-networks', 'transformers'],
  'convolutional-neural-networks': ['neural-networks', 'dropout-batch-normalisation', 'transformers'],

  // Path 05: Modern AI & LLMs
  'tokenisation-embeddings': ['self-attention', 'vector-databases', 'similarity-distance'],
  'self-attention': ['transformers', 'prompt-caching', 'tokenisation-embeddings', 'vectors-dot-products'],
  'transformers': ['self-attention', 'prompt-caching', 'llm-text-generation', 'convolutional-neural-networks'],
  'llm-text-generation': ['transformers', 'prompt-caching', 'probability-distributions', 'fine-tuning-lora-rlhf'],
  'fine-tuning-lora-rlhf': ['vector-spaces-basis', 'vector-databases', 'rag-and-ai-agents'],
  'vector-databases': ['tokenisation-embeddings', 'similarity-distance', 'k-nearest-neighbours', 'rag-and-ai-agents'],
  'rag-and-ai-agents': ['prompt-caching', 'vector-databases', 'tokenisation-embeddings', 'fine-tuning-lora-rlhf'],
  'prompt-caching': ['rag-and-ai-agents', 'transformers', 'self-attention', 'llm-text-generation'],

  // Visual Math Toolkit
  'vectors-dot-products': ['similarity-distance', 'self-attention', 'vector-spaces-basis'],
  'vector-spaces-basis': ['matrix-multiplication', 'principal-component-analysis', 'fine-tuning-lora-rlhf'],
  'matrix-multiplication': ['neural-networks', 'eigenvectors', 'convolutional-neural-networks'],
  'eigenvectors': ['principal-component-analysis', 'matrix-multiplication', 'vector-spaces-basis'],
  'derivatives-gradients': ['gradient-descent', 'the-chain-rule', 'linear-regression'],
  'the-chain-rule': ['backpropagation', 'derivatives-gradients', 'neural-networks'],
};
