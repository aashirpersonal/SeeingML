import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import ts from 'typescript';
import { guideOutline } from '../../data/guideOutline';
import { lessons } from '../../../scripts/guide-index';

// Review signals, never writing targets. When revising an entry, check the
// reader questions, examples, sources and table fields in the old and new
// versions side by side. Do not refresh this list during a normal build.
type Review = {
  words: number;
  topics: string[];
  tables?: [number, number][]; // [data rows, columns], including the row label
};

const reviewed: Record<string, Review> = {
  'linear-regression': {
    words: 1354,
    topics: ['MAE', 'RMSE', 'R²', 'coefficient'],
    tables: [[2, 4]],
  },
  'logistic-regression': {
    words: 1285,
    topics: ['log loss', 'threshold', 'odds', 'logistic regression coefficients'],
  },
  'train-validation-test-splits': {
    words: 1290,
    topics: ['stratified', 'leakage', 'validation'],
    tables: [[4, 3]],
  },
  'overfitting-underfitting': {
    words: 1341,
    topics: ['Ridge', 'Lasso', 'learning curve', 'bias'],
    tables: [[3, 4]],
  },
  'cross-validation': { words: 1385, topics: ['fold', 'group', 'nested'], tables: [[4, 3]] },
  'imbalanced-data': {
    words: 1283,
    topics: ['accuracy', 'precision', 'recall', 'F1'],
    tables: [[7, 3]],
  },
  'vectors-dot-products': { words: 1112, topics: ['dot product', 'projection', 'cosine'] },
  'vector-spaces-basis': { words: 1186, topics: ['basis', 'coordinates', 'span'] },
  'descriptive-statistics': { words: 954, topics: ['mean', 'median', 'skew'], tables: [[2, 4]] },
  'probability-distributions': { words: 1082, topics: ['binomial', 'normal', 'Poisson'] },
  'data-quality-outliers': { words: 1101, topics: ['outlier', 'missing', 'median'] },
  'one-hot-encoding': {
    words: 1177,
    topics: ['dummy variable trap', 'label encoding', 'one-hot', 'unknown'],
    tables: [
      [4, 4],
      [4, 3],
    ],
  },
  'feature-scaling-normalization': {
    words: 1010,
    topics: ['normalization', 'standardization', 'outlier'],
    tables: [
      [3, 4],
      [5, 3],
    ],
  },
  'similarity-distance': {
    words: 1038,
    topics: ['Manhattan', 'Euclidean', 'cosine'],
    tables: [
      [3, 4],
      [3, 4],
    ],
  },
  'feature-engineering': {
    words: 1303,
    topics: ['interaction', 'polynomial', 'leakage'],
    tables: [[3, 3]],
  },
  'principal-component-analysis': {
    words: 1334,
    topics: ['principal component', 'variance', 'standardize'],
    tables: [[3, 4]],
  },
  'k-nearest-neighbors': { words: 1048, topics: ['inverse-distance', 'KD tree', 'ball tree'] },
  'decision-trees': {
    words: 1073,
    topics: ['Gini', 'entropy', 'regression tree'],
    tables: [[2, 5]],
  },
  'random-forests': {
    words: 1128,
    topics: ['out-of-bag', 'permutation importance', 'bagging'],
    tables: [[5, 4]],
  },
  'gradient-boosting': {
    words: 1063,
    topics: ['XGBoost', 'LightGBM', 'CatBoost', 'random forest', 'early stopping'],
    tables: [[4, 4]],
  },
  'support-vector-machines': {
    words: 1033,
    topics: ['gamma', 'kernel', 'margin'],
    tables: [[3, 4]],
  },
  'k-means-clustering': {
    words: 1301,
    topics: ['silhouette', 'K-Means++', 'DBSCAN', 'greedy variant'],
  },
  'matrix-multiplication': {
    words: 1164,
    topics: ['transpose', 'PyTorch', 'determinant', 'shape error'],
  },
  'eigenvalues-and-eigenvectors': {
    words: 1120,
    topics: ['power iteration', 'determinant', 'PC1'],
  },
  'neural-networks': { words: 1246, topics: ['XOR', 'hidden layer', 'weight'] },
  'activation-functions': {
    words: 1215,
    topics: ['ReLU vs GELU', 'ReLU vs Leaky ReLU', 'softmax', 'CrossEntropyLoss'],
    tables: [[5, 5]],
  },
  backpropagation: { words: 1339, topics: ['chain rule', 'gradient', 'weight'], tables: [[5, 3]] },
  'gradient-descent': {
    words: 1150,
    topics: ['learning rate', 'Adam', 'momentum'],
    tables: [[5, 5]],
  },
  'dropout-batch-normalization': {
    words: 1354,
    topics: ['BatchNorm', 'LayerNorm', 'RMSNorm', 'dropout'],
    tables: [[3, 3]],
  },
  'convolutional-neural-networks': {
    words: 1183,
    topics: ['padding', 'stride', 'pooling'],
    tables: [
      [3, 3],
      [5, 3],
    ],
  },
  'derivatives-gradients': {
    words: 994,
    topics: ['partial derivative', 'gradient'],
    tables: [[3, 4]],
  },
  'the-chain-rule': { words: 1133, topics: ['chain rule', 'branch', 'reverse'], tables: [[3, 5]] },
  'tokenization-embeddings': { words: 1052, topics: ['BPE', 'embedding', 'token'] },
  'self-attention': { words: 1365, topics: ['softmax', 'query', 'attention'], tables: [[4, 4]] },
  transformers: { words: 1374, topics: ['RoPE', 'KV cache', 'attention'] },
  'llm-text-generation': {
    words: 1154,
    topics: ['temperature', 'top-p', 'top-k'],
    tables: [[3, 3]],
  },
  'fine-tuning-lora-rlhf': { words: 1560, topics: ['QLoRA', 'DPO', 'GRPO', 'PPO', 'RLHF'] },
  'vector-databases': { words: 1876, topics: ['HNSW', 'IVF', 'recall', 'PQ'], tables: [[5, 5]] },
  'rag-and-ai-agents': {
    words: 1485,
    topics: ['hybrid search', 'rerank', 'chunk', 'fine-tuning', 'INV-402'],
  },
  'prompt-caching': { words: 1438, topics: ['cache hit', 'prefix', 'cost'], tables: [[4, 3]] },
  'local-llm-hardware': {
    words: 2002,
    topics: ['unified memory', 'bandwidth', '70B', 'KV cache'],
    tables: [
      [6, 5],
      [5, 4],
      [8, 7],
    ],
  },
  'llm-quantization': {
    words: 2544,
    topics: ['Q4_K_M', 'IQ4_XS', 'Q8_0', 'AWQ', 'GPTQ', 'MXFP4', 'NVFP4', 'Safetensors'],
    tables: [
      [4, 4],
      [21, 5],
      [5, 4],
      [4, 5],
    ],
  },
  'kv-cache-context-window': {
    words: 2422,
    topics: ['GQA', 'quantization', '128K', 'bytes'],
    tables: [
      [4, 4],
      [5, 5],
      [6, 5],
      [4, 3],
      [4, 5],
    ],
  },
  'llm-inference-prefill-decode': {
    words: 2718,
    topics: ['prefill', 'decode', 'time to first token', 'speculative'],
    tables: [
      [6, 3],
      [7, 3],
      [2, 5],
      [5, 3],
      [7, 3],
    ],
  },
  'mixture-of-experts-moe': {
    words: 2139,
    topics: ['dense', 'active', 'Qwen4', 'DeepSeek', 'expert'],
    tables: [
      [4, 4],
      [4, 3],
      [8, 6],
    ],
  },
  'gpu-offloading-parallelism': {
    words: 2242,
    topics: ['tensor parallelism', 'pipeline parallelism', '--n-cpu-moe', 'Thunderbolt'],
    tables: [
      [2, 5],
      [8, 5],
      [5, 5],
    ],
  },
  'local-llm-engines': {
    words: 4736,
    topics: [
      'chat template',
      'tokenizer',
      'prefill',
      'sampler',
      'decode',
      'backend',
      'CPU experts',
      'Ollama vs LM Studio',
      'Ollama vs llama.cpp',
      'Basalt vs Strata',
      'MLX',
      'ExLlamaV3',
      'ik_llama.cpp',
      'KTransformers',
      '--device none',
    ],
    tables: [
      [3, 3],
      [9, 7],
      [6, 3],
      [6, 3],
    ],
  },
  'llm-serving-engines': {
    words: 3849,
    topics: [
      'scheduler',
      'chunked prefill',
      'prefix cache',
      'fingerprint',
      'radix tree',
      'kernel',
      'vLLM vs SGLang',
      'TensorRT-LLM',
      'Ollama',
      'PagedAttention',
      'RadixAttention',
      '--gpu-memory-utilization',
    ],
    tables: [
      [2, 4],
      [10, 5],
    ],
  },
};

// Parse the literal JSX props without executing any lesson code. Only the
// visible strings count, so attributes or a hidden legacy ID can't pass a topic.
function inspect(story: string) {
  const tables: [number, number][] = [];
  const text = story
    .replace(/^---\r?\n[\s\S]*?\r?\n---/, '')
    .replace(/^import .+$/gm, '')
    .replace(/<CodeBlock\b[^>]*>[\s\S]*?<\/CodeBlock>|\x60\x60\x60[\s\S]*?\x60\x60\x60/g, '')
    .replace(/<ComparisonTable\b[\s\S]*?\/>/g, (jsx) => {
      const source = ts.createSourceFile(
        'table.tsx',
        jsx,
        ts.ScriptTarget.Latest,
        false,
        ts.ScriptKind.TSX,
      );
      const node = source.statements[0];
      assert.ok(ts.isExpressionStatement(node) && ts.isJsxSelfClosingElement(node.expression));
      const props = node.expression.attributes.properties;
      function items(name: string) {
        const prop = props.find((p) => ts.isJsxAttribute(p) && p.name.getText(source) === name);
        assert.ok(
          prop &&
            ts.isJsxAttribute(prop) &&
            prop.initializer &&
            ts.isJsxExpression(prop.initializer),
        );
        const value = prop.initializer.expression;
        assert.ok(
          value && ts.isArrayLiteralExpression(value),
          'Check the ' + name + ' array in ' + jsx.slice(0, 90),
        );
        return value.elements;
      }
      const columns = items('columns');
      const rows = items('rows');
      const cells = rows.flatMap((row) => {
        assert.ok(ts.isArrayLiteralExpression(row));
        assert.equal(row.elements.length, columns.length);
        return [...row.elements];
      });
      tables.push([rows.length, columns.length]);
      return [...columns, ...cells]
        .map((cell) => {
          assert.ok(ts.isStringLiteralLike(cell));
          return cell.text;
        })
        .join(' ');
    })
    .replace(/<\/?[a-zA-Z][^>]*>/g, ' ')
    .replace(/\]\((?:[^()\s]|\([^()]*\))*\)/g, ' ')
    .replace(/[\x60*[\]]/g, '')
    .replace(/\s+/g, ' ')
    .toLowerCase();
  const words = text.match(/\p{L}+(?:[-'’]\p{L}+)*/gu)?.length ?? 0;
  return { text, tables, words };
}

test('every reviewed lesson keeps its key answers and comparison depth', () => {
  const current = lessons();
  assert.deepEqual(current.map((l) => l.chapter.slug).sort(), Object.keys(reviewed).sort());
  for (const { chapter, dir } of current) {
    const { slug } = chapter;
    const baseline = reviewed[slug];
    const story = readFileSync(join(dir, 'sections/01-story.mdx'), 'utf8');
    // Public jump targets come from literal MDX ids or simple English headings.
    const targets = new Set([...story.matchAll(/\bid="([^"]+)"/g)].map((m) => '#' + m[1]));
    for (const [, title] of story.matchAll(/^#{2,3} (.+)$/gm)) {
      targets.add(
        '#' +
          title
            .toLowerCase()
            .replace(/[^a-z0-9_ -]/g, '')
            .replace(/ /g, '-'),
      );
    }
    for (const { href } of guideOutline[slug]) {
      assert.ok(targets.has(href), slug + ' has a missing jump target ' + href);
    }

    const { text, words, tables } = inspect(story);
    assert.ok(
      words >= 0.8 * baseline.words,
      slug +
        ' dropped from ' +
        baseline.words +
        ' to ' +
        words +
        ' words. Review lost answers before updating the baseline.',
    );
    for (const topic of baseline.topics) {
      assert.ok(text.includes(topic.toLowerCase()), slug + ' needs a review of ' + topic);
    }
    // Match each table separately so adding rows elsewhere cannot mask a
    // missing comparison or a column cut. Check the largest tables first.
    const required = [...(baseline.tables ?? [])].sort(([a, b], [c, d]) => c * d - a * b);
    for (const [rows, cols] of required) {
      const match = tables.findIndex(([r, c]) => r >= rows && c >= cols);
      assert.ok(
        match >= 0,
        slug + ' lost a comparison with ' + rows + ' rows and ' + cols + ' fields',
      );
      tables.splice(match, 1);
    }
    assert.equal(
      chapter.sections.reduce((total, section) => total + section.estimatedMinutes, 0),
      chapter.estimatedMinutes,
      slug,
    );
    assert.equal(chapter.seo.ogTitle, chapter.seo.title, slug);
    assert.equal(chapter.seo.twitterTitle, chapter.seo.title, slug);
  }
});
