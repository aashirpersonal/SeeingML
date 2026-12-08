<p align="center">
  <a href="https://seeingml.com">
    <img src="./public/og/default.png" alt="SeeingML: Machine Learning, Explained Visually across 40 interactive guides, 160 hands-on labs, and flagship ML tools" width="100%" />
  </a>
</p>

<h1 align="center">SeeingML</h1>

<p align="center">
  <strong>Machine learning explained visually through real-world stories, direct manipulation, and engineering calculators.</strong>
</p>

<p align="center">
  <a href="https://seeingml.com"><img src="https://img.shields.io/badge/Live-seeingml.com-7c6fcd?style=flat-square" alt="Live at seeingml.com" /></a>
  <a href="https://seeingml.com/learn/"><img src="https://img.shields.io/badge/Guides-40%20Interactive-4aadbd?style=flat-square" alt="40 Interactive Guides" /></a>
  <a href="https://seeingml.com/learn/"><img src="https://img.shields.io/badge/Labs-160%20Hands--On-d4904a?style=flat-square" alt="160 Hands-On Labs" /></a>
  <a href="https://seeingml.com/tools/"><img src="https://img.shields.io/badge/Tools-2%20Flagship%20Calculators-c45c99?style=flat-square" alt="2 Flagship ML Calculators" /></a>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/Platform%20Code-MIT-4aaa80?style=flat-square" alt="Platform Code License: MIT" /></a>
  <a href="./LICENSE-CONTENT"><img src="https://img.shields.io/badge/Guides%20%26%20Artwork-CC%20BY--NC--SA%204.0-7c6fcd?style=flat-square" alt="Content License: CC BY-NC-SA 4.0" /></a>
  <a href="./LICENSE-TOOLS"><img src="https://img.shields.io/badge/Tools%20%26%20Math%20Engines-All%20Rights%20Reserved-c45c5c?style=flat-square" alt="Tools & Math Engines License: All Rights Reserved" /></a>
</p>

<p align="center">
  <a href="https://seeingml.com"><strong>Explore Live Site →</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://seeingml.com/tools/"><strong>Interactive ML Tools</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://seeingml.com/learn/">Browse All 40 Guides</a>
  &nbsp;&middot;&nbsp;
  <a href="https://seeingml.com/changelog/">Changelog</a>
  &nbsp;&middot;&nbsp;
  <a href="./CONTRIBUTING.md">Contribute</a>
</p>

---

## Flagship Interactive ML Tools

Alongside the 40 visual guides, SeeingML ships free, 100% browser-based engineering calculators built for real local/cloud deployment sizing and classification evaluation. Every tool supports shareable URL state, warm-dark/warm-light slide PNG exports, and zero-cookie iframe embeds (`/embed/*`).

> **Licensing Notice:** SeeingML's Interactive Tools, calculation/math engines, Hugging Face safetensors parser, and curated model/hardware catalogs are **Proprietary (All Rights Reserved)** and are **expressly excluded from the MIT License**. See [LICENSE-TOOLS](./LICENSE-TOOLS) for full terms.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://seeingml.com/tools/llm-vram-calculator/">
        <img src="./public/og/llm-vram-calculator.png" alt="LLM VRAM Calculator, KV Cache & GPU Planner on SeeingML" />
      </a>
      <p>
        <strong><a href="https://seeingml.com/tools/llm-vram-calculator/">LLM VRAM Calculator, KV Cache &amp; GPU Planner</a></strong><br />
        Plan exact GPU VRAM, CPU System RAM, context cliffs (up to 1M tokens), and bandwidth-bound tokens/sec across <strong>145+ curated 2026 models</strong> (11 families) or <strong>any Hugging Face repo</strong> via live <code>config.json</code> &amp; multi-shard <code>safetensors</code> header inspection.
      </p>
      <ul>
        <li><strong>74 hardware presets + clusters:</strong> Consumer desktop/laptop RTX &amp; AMD GPUs, Apple Silicon Mac Studio &amp; up to 64x Mac mini clusters (Exo/MLX), NVIDIA DGX Spark (up to 4x 200G ConnectX-7), AMD Strix Halo, CPU-only DDR5 &amp; N150 mini-PC clusters, and H100/H200/B200/B300/MI355X racks with real OS unified-memory limits.</li>
        <li><strong>14 quantizations &amp; 6 runtimes:</strong> FP32, FP16/BF16, FP8, Blackwell NVFP4, OCP MXFP4, AWQ, GPTQ, GGUF Q8_0 down to IQ2_S + 1-click CLI run commands for <code>llama.cpp</code>, Ollama, Strata, vLLM, SGLang, and TensorRT-LLM.</li>
        <li><strong>Modern 2026 architectures:</strong> MHA vs GQA vs SWA vs Hybrid SSM/DeltaNet vs DeepSeek MLA, Strata &amp; <code>llama.cpp</code> ClassLRU (<code>--moe-cache-mib</code> / <code>--n-cpu-moe</code>) MoE expert streaming, sparse lookup tables (Engram / Gemma 4 PLE), plus LoRA, QLoRA &amp; Full Fine-Tuning with ZeRO-2 / ZeRO-3 sharding.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <a href="https://seeingml.com/tools/confusion-matrix-calculator/">
        <img src="./public/og/confusion-matrix-calculator.png" alt="Confusion Matrix Calculator: Precision, Recall, F1 & ROC-AUC on SeeingML" />
      </a>
      <p>
        <strong><a href="https://seeingml.com/tools/confusion-matrix-calculator/">Confusion Matrix Calculator: Precision, Recall, F1 &amp; ROC-AUC</a></strong><br />
        Audit binary and multi-class classifiers visually with direct matrix counts, raw prediction arrays, empirical score curves, and an interactive threshold sandbox.
      </p>
      <ul>
        <li><strong>3 input modes:</strong> Editable 2x2, 3x3 &amp; 4x4 matrices (with Swap Rows/Cols for ML vs clinical conventions), raw <code>y_true + y_pred</code> matrix builder, and raw <code>y_true + y_score</code> empirical ROC-AUC &amp; PR-AUC curve engine with Max F1 and Max Youden's J cutoffs.</li>
        <li><strong>Complete metrics &amp; diagnostics:</strong> Precision (PPV), Recall / Sensitivity (TPR), Specificity (TNR), NPV, F1 &amp; F-beta, Accuracy, LR+/LR-, Gorodkin multi-class MCC, Macro/Weighted/Micro F1, Prevalence, and bounded 95% Wilson confidence intervals.</li>
        <li><strong>Visual learning &amp; exports:</strong> Hover-to-spotlight cell formulas (NUM/DEN highlighting), 99% Accuracy Trap threshold sandbox, and 1-click Markdown table, CSV, Python <code>scikit-learn</code>, and slide PNG exports.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Why SeeingML?

Most machine learning resources sit at one of two extremes: dense academic walls of notation that assume you already know the intuition, or shallow tutorials that stop at calling `model.fit()`.

**SeeingML** takes a different approach, inspired by [Seeing Theory](https://seeing-theory.brown.edu) and [MLU-Explain](https://mlu-explain.github.io):

- **Direct manipulation within seconds.** Every guide drops you straight into live, interactive visuals: drag data points to bend an OLS regression line, orbit a 3D topographic gradient descent loss mountain, drag prompt blocks to fix prefix cache misses, fly through 3D HNSW vector graphs, and hover live Transformer self-attention beams.
- **Grounded in real-world stories.** Instead of abstract `x` and `y`, every guide follows a concrete scenario (London flat prices, bank fraud alerts, coffee bean tasting, credit scoring, pronoun disambiguation).
- **Intuition upfront, thesis-grade rigor optional.** Beginners are never blocked by formulas. Collapsible **Deep Dive** drawers unpack exact derivations, runnable Python / NumPy / PyTorch code, and 1-click BibTeX & APA citations whenever you want to go deeper.
- **Zero friction.** Free, static, fast, warm dark and warm light themes, keyboard accessible, with zero accounts, zero paywalls, and zero LMS bloat.

---

## Inside the Visual Library

<table>
  <tr>
    <td width="50%">
      <a href="https://seeingml.com/learn/gradient-descent/">
        <img src="./public/og/gradient-descent.png" alt="3D Topographic Gradient Descent Mountain interactive guide" />
      </a>
    </td>
    <td width="50%">
      <a href="https://seeingml.com/learn/prompt-caching/">
        <img src="./public/og/prompt-caching.png" alt="Prompt Caching Explained Visually interactive guide" />
      </a>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <a href="https://seeingml.com/learn/vector-databases/">
        <img src="./public/og/vector-databases.png" alt="Vector Databases & HNSW 3D interactive guide" />
      </a>
    </td>
    <td width="50%">
      <a href="https://seeingml.com/learn/linear-regression/">
        <img src="./public/og/linear-regression.png" alt="Linear Regression interactive guide" />
      </a>
    </td>
  </tr>
</table>

---

## Curriculum Overview (40 Guides · 160 Interactive Labs)

Every guide lives at a clean canonical URL (`/learn/<slug>/`) browsable in one click from [seeingml.com/learn/](https://seeingml.com/learn/):

| Path | Guides | Labs | What You Explore |
|---|---:|---:|---|
| **[01 · How Machines Learn](https://seeingml.com/learn/#how-machines-learn)** | 6 | 26 | Regression, classification, train/val/test splits, overfitting, cross-validation, imbalanced data |
| **[02 · Working With Data](https://seeingml.com/learn/#working-with-data)** | 8 | 32 | Descriptive stats, distributions, missing data & outliers, encoding, scaling, distance metrics, feature engineering, PCA |
| **[03 · Core ML Models](https://seeingml.com/learn/#core-ml-models)** | 6 | 24 | KNN, Decision Trees, Random Forests, Gradient Boosting (XGBoost/LightGBM), SVMs, K-Means Clustering |
| **[04 · Neural Networks & Deep Learning](https://seeingml.com/learn/#neural-networks-deep-learning)** | 6 | 23 | Perceptrons & XOR, ReLU/Sigmoid/GELU activations, Backpropagation, 3D Gradient Descent & Adam, Dropout & Batch Norm, CNNs |
| **[05 · Modern AI & LLMs](https://seeingml.com/learn/#modern-ai-llms)** | 8 | 31 | BPE tokenization & embeddings, Self-Attention, Transformers, Temperature/Top-P decoding, LoRA & RLHF, 3D Vector Databases & HNSW, RAG & AI Agents, Prompt Caching |
| **[Visual Math Toolkit](https://seeingml.com/learn/#math-toolkit)** *(Optional)* | 6 | 24 | Vectors & dot products, span & basis, matrix transformations, eigenvectors, gradients, the chain rule |

<details>
<summary><strong>Browse all 40 direct guide links</strong></summary>

#### Path 01: How Machines Learn (6 guides, 26 labs)
- [Linear Regression](https://seeingml.com/learn/linear-regression/) (5 labs)
- [Logistic Regression](https://seeingml.com/learn/logistic-regression/) (5 labs)
- [Train Test Split (Train, Validation & Test)](https://seeingml.com/learn/train-validation-test-splits/) (4 labs)
- [Overfitting vs Underfitting & Bias-Variance](https://seeingml.com/learn/overfitting-underfitting/) (4 labs)
- [Cross-Validation & K-Fold Cross-Validation](https://seeingml.com/learn/cross-validation/) (4 labs)
- [Precision, Recall, F1 Score & Imbalanced Data](https://seeingml.com/learn/imbalanced-data/) (4 labs)

#### Path 02: Working With Data (8 guides, 32 labs)
- [Descriptive Statistics](https://seeingml.com/learn/descriptive-statistics/) (4 labs)
- [Probability Distributions (Normal, Binomial & CLT)](https://seeingml.com/learn/probability-distributions/) (4 labs)
- [Missing Data and Outliers](https://seeingml.com/learn/data-quality-outliers/) (4 labs)
- [One-Hot Encoding & Categorical Encoding](https://seeingml.com/learn/one-hot-encoding/) (4 labs)
- [Feature Scaling: Normalization vs Standardization](https://seeingml.com/learn/feature-scaling-normalization/) (4 labs)
- [Euclidean Distance & Cosine Similarity](https://seeingml.com/learn/similarity-distance/) (4 labs)
- [Feature Engineering and Selection](https://seeingml.com/learn/feature-engineering/) (4 labs)
- [Principal Component Analysis (PCA)](https://seeingml.com/learn/principal-component-analysis/) (4 labs)

#### Path 03: Core ML Models (6 guides, 24 labs)
- [K-Nearest Neighbors (KNN Algorithm)](https://seeingml.com/learn/k-nearest-neighbors/) (4 labs)
- [Decision Trees & Split Impurity](https://seeingml.com/learn/decision-trees/) (4 labs)
- [Random Forests](https://seeingml.com/learn/random-forests/) (4 labs)
- [Gradient Boosting (XGBoost & LightGBM)](https://seeingml.com/learn/gradient-boosting/) (4 labs)
- [Support Vector Machines (SVM)](https://seeingml.com/learn/support-vector-machines/) (4 labs)
- [K-Means Clustering](https://seeingml.com/learn/k-means-clustering/) (4 labs)

#### Path 04: Neural Networks & Deep Learning (6 guides, 23 labs)
- [Neural Networks & the Perceptron](https://seeingml.com/learn/neural-networks/) (4 labs)
- [Activation Functions (ReLU, Sigmoid & GELU)](https://seeingml.com/learn/activation-functions/) (4 labs)
- [Backpropagation](https://seeingml.com/learn/backpropagation/) (4 labs)
- [Gradient Descent, Learning Rate & Adam Optimizer (3D WebGL)](https://seeingml.com/learn/gradient-descent/) (3 labs)
- [Batch Normalization, Dropout & Weight Decay](https://seeingml.com/learn/dropout-batch-normalization/) (4 labs)
- [Convolutional Neural Networks (CNNs)](https://seeingml.com/learn/convolutional-neural-networks/) (4 labs)

#### Path 05: Modern AI & LLMs (8 guides, 31 labs)
- [Tokenization & Word Embeddings](https://seeingml.com/learn/tokenization-embeddings/) (4 labs)
- [Self-Attention & the Attention Mechanism](https://seeingml.com/learn/self-attention/) (4 labs)
- [Transformer Architecture & KV Cache](https://seeingml.com/learn/transformers/) (4 labs)
- [LLM Temperature, Top-K & Top-P Sampling](https://seeingml.com/learn/llm-text-generation/) (4 labs)
- [LoRA Fine-Tuning, RLHF & DPO (Post-Training)](https://seeingml.com/learn/fine-tuning-lora-rlhf/) (4 labs)
- [Vector Databases & HNSW (3D WebGL)](https://seeingml.com/learn/vector-databases/) (4 labs)
- [RAG & AI Agents](https://seeingml.com/learn/rag-and-ai-agents/) (4 labs)
- [Prompt Caching Explained Visually](https://seeingml.com/learn/prompt-caching/) (3 labs)

#### Optional Reference: Visual Math Toolkit (6 guides, 24 labs)
- [Vectors, Norms & Dot Products](https://seeingml.com/learn/vectors-dot-products/) (4 labs)
- [Vector Spaces, Span & Basis](https://seeingml.com/learn/vector-spaces-basis/) (4 labs)
- [Matrices & Matrix Multiplication](https://seeingml.com/learn/matrix-multiplication/) (4 labs)
- [Eigenvalues and Eigenvectors](https://seeingml.com/learn/eigenvalues-and-eigenvectors/) (4 labs)
- [Derivatives, Slopes & the Gradient](https://seeingml.com/learn/derivatives-gradients/) (4 labs)
- [The Chain Rule](https://seeingml.com/learn/the-chain-rule/) (4 labs)

</details>

---

## Architecture & Tech Stack

SeeingML builds into pure static HTML, CSS, and selective React islands (`53` static pages built in ~5 seconds) deployed on Cloudflare Workers Static Assets.

| Layer | Technology | Role |
|---|---|---|
| Framework | [Astro 5](https://astro.build) (`output: 'static'`) | Static site generation, MDX content layer, XML sitemap |
| Language | TypeScript (`strict: true`) | End-to-end typed content schemas, lab simulations, and proprietary tool math engines |
| Interactivity | React 19 Islands | 160 focused direct-manipulation labs + 2 flagship calculators hydrated only where needed |
| Visualization | Declarative React SVG, D3 & lazy-loaded Three.js WebGL | Theme-aware CSS custom properties (`var(--color-*)`) with instant warm-dark/warm-light switching and 0 KB 3D overhead on standard guides |
| Styling | [Tailwind CSS v4](https://tailwindcss.com) | `@theme` design tokens in `src/styles/global.css` |
| Math Rendering | KaTeX (`htmlAndMathml`) | Server-rendered equations with accessible MathML and bundled CSS |
| Embeds | Zero-cookie `/embed/*` routes | CSP `frame-ancestors *` responsive iframes for flagship tools and 3D labs |
| Social Cards | `@resvg/resvg-js` | Build-time script generating 47 bespoke `1200x630` PNG social cards directly from the site's rendered SVGs |
| Hosting | Cloudflare Workers Static Assets | Global edge delivery (`wrangler.jsonc`), custom 301 redirects (`public/_redirects`) |

### Project Structure

```text
SeeingML/
├── public/
│   ├── og/                  # 47 generated 1200x630 Open Graph PNG cards
│   ├── _headers             # Security, CSP frame-ancestors (/embed/*) & cache headers
│   ├── _redirects           # Legacy URL 301 redirects
│   ├── llms.txt             # Structured site map for AI search retrieval
│   └── robots.txt
├── scripts/
│   └── generate-og-png.mjs  # Renders 1200x630 OG PNG cards from built SVGs
├── src/
│   ├── components/
│   │   ├── labs/            # 160 bespoke interactive lab components by guide
│   │   ├── tools/           # Proprietary flagship ML calculators (All Rights Reserved)
│   │   ├── sections/        # Interactive checkpoints and editorial containers
│   │   └── ui/              # Hero sandboxes, PathVisual & ToolVisual SVGs, EmbedButton
│   ├── content/topics/      # 40 visual-story MDX guides, metadata, FAQs, checkpoints
│   ├── layouts/             # BaseLayout (SEO, JSON-LD, Scholar citation meta), SidebarLayout, EmbedLayout
│   ├── lib/
│   │   ├── data/            # Learning paths, embeds, proprietary LLM catalog & tool registry
│   │   ├── seo/             # @graph JSON-LD (WebApplication, LearningResource, TechArticle, FAQPage)
│   │   └── utils/           # Guide simulations + proprietary tool calculation engines
│   ├── pages/               # /, /learn, /learn/[slug], /tools/*, /embed/[id], /about, /changelog, /404
│   └── styles/global.css    # Warm-dark and warm-light theme tokens
├── LICENSE                  # Scoped MIT License (platform & guide code only)
├── LICENSE-CONTENT          # CC BY-NC-SA 4.0 (educational guides & artwork)
├── LICENSE-TOOLS            # Proprietary All Rights Reserved (interactive tools & math engines)
└── wrangler.jsonc           # Cloudflare Workers Static Assets config
```

---

## Running Locally

**Prerequisites:** Node.js 20+ and npm.

```bash
git clone https://github.com/aashirpersonal/SeeingML.git
cd SeeingML
npm ci
npm run dev
```

Open `http://localhost:4321` in your browser.

### Available Scripts

```bash
npm run dev                 # Start local Astro dev server
npm run validate:all        # Verify figure registry & client:load hydration directives
npm run typecheck           # Strict TypeScript check (tsc --noEmit)
npm run build               # Production static build -> dist/
npm run generate:og         # Regenerate all 47 OG PNG social cards from dist/ SVGs
npm run preview             # Preview production dist/ build locally
```

---

## Citing SeeingML

Every guide on SeeingML includes a built-in **Cite this guide** drawer with 1-click BibTeX & APA citations, as well as Google Scholar / Zotero metadata. To cite the platform as a whole:

```bibtex
@misc{irshad2026seeingml,
  author       = {Irshad, Muhammad Aashir},
  title        = {SeeingML: Interactive Visual Guides & Engineering Tools for Machine Learning},
  howpublished = {SeeingML},
  year         = {2026},
  url          = {https://seeingml.com}
}
```

---

## Contributing

Bug reports, typo fixes, accessibility improvements, and guide suggestions are warmly welcome. Read [CONTRIBUTING.md](./CONTRIBUTING.md) or open an issue using the repository templates.

---

## License

SeeingML uses a **three-tier license** to keep the educational platform open for developers while protecting original learning prose and keeping SeeingML's interactive tools and calculation engines proprietary:

| Scope | License | Summary |
|---|---|---|
| **Platform & Guide Source Code** (`src/layouts/`, `src/styles/`, `scripts/`, `src/components/labs/`, `src/components/sections/`, and non-tool files under `src/pages/`, `src/components/ui/`, `src/lib/`) | **[MIT License](./LICENSE)** | Free to use, modify, and distribute with attribution. Expressly excludes the tools, math engines, and content scopes below. |
| **Educational Content & Original Artwork** (`src/content/`, `src/components/ui/PathVisual.astro`, `public/og/`) | **[CC BY-NC-SA 4.0](./LICENSE-CONTENT)** | Free to share, cite, and adapt for non-commercial use (lectures, study notes, blogs, research) with attribution and ShareAlike. Commercial repackaging requires written permission. |
| **Interactive Tools, Calculation Engines & Model Catalogs** (`src/components/tools/`, `src/pages/tools/`, `src/components/ui/ToolVisual.astro`, `src/lib/utils/llmVramEngine.ts`, `src/lib/utils/hfConfigParser.ts`, `src/lib/utils/confusionMatrixEngine.ts`, `src/lib/data/llmModels.ts`, `src/lib/data/tools.ts`) | **[Proprietary: All Rights Reserved](./LICENSE-TOOLS)** | Viewable for transparency and free to use/embed via `seeingml.com/embed/*`. Copying, redistributing, hosting mirrors, extracting formulas/catalogs, or building derivative tools is strictly prohibited without prior written permission. |

For commercial licensing, enterprise tool access, translations, or educator inquiries, reach out at [hello@seeingml.com](mailto:hello@seeingml.com).
