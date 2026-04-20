# SeeingML — Project Status

**Last updated:** March 2026
**Add this file to:** /docs/PROJECT_STATUS.md

---

## What SeeingML Is

Interactive visual learning platform for machine learning.
Reference: Seeing Theory (seeing-theory.brown.edu) — but for all of ML.

**Core philosophy:** Static data + dynamic computation. Pre-compute heavy things offline. Browser does all math live. Zero API calls during interaction.

**What it is NOT:** LMS, course platform, video site. No accounts. No scores. No tracking. No certificates. Open a chapter, interact, understand, leave.

---

## Tech Stack (Locked — Do Not Change)

```
Framework:     Astro 5 (static output only)
Language:      TypeScript (strict mode)
Styling:       Tailwind CSS v4 via @tailwindcss/vite (NOT @astrojs/tailwind)
UI:            React islands for playgrounds only
State:         Zustand (createPlaygroundStore factory per playground)
Visualisation: D3 (2D SVG), Three.js/R3F (3D) — not yet implemented
Math:          KaTeX via katex npm package (NOT remark plugin)
Content:       MDX for narrative prose, JSON for playground/checkpoint config
Hosting:       Static, CDN, zero backend
```

**Critical Tailwind note:** v4 uses `@import "tailwindcss"` in CSS and `@tailwindcss/vite` plugin in astro.config.mjs. No tailwind.config file. Design tokens defined in `@theme {}` block in global.css.

**Critical KaTeX note:** MathBlock and InlineMath use `latex` prop (NOT children):

```mdx
<MathBlock latex="w_{t+1} = w_t - \eta \cdot \nabla_w L(w_t)" />
<InlineMath latex="\mathbf{v}" />
```

---

## Layout Rules (Non-Negotiable)

**DRY layout:** `PlaygroundSection.tsx` owns the 3-column responsive layout. Playground components render canvas only — no layout wrappers, no flex columns inside the component. This comment is at the top of PlaygroundSection.tsx — read it before touching anything.

**Responsive:** All section layouts stack on mobile. Use `flex flex-col lg:flex-row` in section wrappers. Never hardcode column structure inside a leaf component.

**SVGs:** Must use CSS vars (`var(--color-bg-elevated)`, `var(--color-text)`, etc.), never hardcoded hex. Must be inlined into the DOM — not served via `<img src>` — so CSS vars inherit correctly in both themes.

**Sticky sidebar:** `NarrativeSection.tsx` right column is sticky. The outer right column div must NOT have `lg:self-start` — it must stretch to full height. The inner sticky div has `lg:sticky lg:top-24 lg:self-start`. Any `overflow: hidden` on ancestor elements breaks sticky — use `overflow: clip` instead if needed.

**Figure rule:** Every chapter narrative must have at least 2 figures.
All new figures use FigureCanvas (React SVG + D3 + Zustand system).
Static SVG via `<Figure>` is legacy only — do not add new static SVGs.

**No placeholders anywhere.** Every insight trigger/observation/explanation, every FAQ answer, every checkpoint explanation, every keyPoints entry must be real content. No "manual", "TODO", or empty strings.

---

## Design System

**Two themes:** warm-dark (default) and warm-light
**Toggle:** ThemeSwitcher component, persists to localStorage key "seeingml-theme"
**Anti-FOUC:** ThemeScript.astro runs before paint in BaseLayout <head>

**Key CSS vars (warm-dark defaults):**

```css
--color-bg:
  #1a1614 --color-bg-subtle: #211d1a --color-bg-elevated: #2a2420 --color-border: #3d3530
    --color-text: #f5f0e8 --color-text-muted: #c4b8aa --color-text-subtle: #8a7d72
    --color-accent: #7c6fcd --font-display: 'Inter',
  system-ui, sans-serif --font-mono: 'JetBrains Mono', monospace --max-w-prose: 68ch;
```

**SVG theming rule:** All SVGs must use CSS vars, never hardcoded hex. Must be inlined into DOM so vars resolve.

**D3 canvas theming rule:** Read CSS vars via `getComputedStyle(document.documentElement)` inside the draw function. Add MutationObserver on `<html>` class attribute to redraw on theme change.

---

## Page Routes (Currently Working)

```
/                                                    ← homepage (with particle flow field animation)
/domains                                             ← all 9 domains
/domains/[slug]                                      ← single domain with topic cards
/topics/[domain]/[topic]                             ← topic page with chapter timeline
/topics/[domain]/[topic]/[chapter]                   ← chapter page
```

**Working content routes:**

```
/domains/mathematical-foundations
/topics/mathematical-foundations/vectors
/topics/mathematical-foundations/vectors/what-is-a-vector
/topics/mathematical-foundations/vectors/vector-operations
/topics/mathematical-foundations/vectors/vector-spaces-basis
/topics/mathematical-foundations/matrices
/topics/mathematical-foundations/matrices/what-does-a-matrix-do
/topics/mathematical-foundations/matrices/matrix-multiplication
/topics/mathematical-foundations/matrices/eigenvectors
/topics/mathematical-foundations/derivatives
/topics/mathematical-foundations/derivatives/the-derivative
/topics/mathematical-foundations/derivatives/the-gradient
/topics/mathematical-foundations/derivatives/the-chain-rule
/domains/data-features
/topics/data-features/understanding-data
/topics/data-features/understanding-data/what-is-a-dataset
/topics/data-features/understanding-data/types-of-data
/topics/data-features/understanding-data/probability-distributions
/topics/data-features/understanding-data/descriptive-statistics
/topics/data-features/understanding-data/data-quality-outliers
/topics/data-features/features-representations
/topics/data-features/features-representations/feature-vectors
/topics/data-features/features-representations/categorical-encoding
/topics/data-features/features-representations/normalisation-scaling
/topics/data-features/features-representations/similarity-distance
/topics/data-features/features-representations/feature-engineering
/topics/data-features/features-representations/feature-selection
/topics/data-features/dimensionality
/topics/data-features/dimensionality/curse-of-dimensionality
/topics/data-features/dimensionality/correlation-redundancy
/topics/data-features/dimensionality/principal-component-analysis
/topics/data-features/dimensionality/other-reduction-techniques
/topics/data-features/data-splits-evaluation
/topics/data-features/data-splits-evaluation/train-validation-test-splits
/topics/data-features/data-splits-evaluation/cross-validation
```

---

## UI Features Built

- **Hero animation:** `HeroCanvas.tsx` — pure canvas particle flow field (~300 particles, sine-based vector field, no external libs). `client:load` React island. `pointer-events: none`. Respects `prefers-reduced-motion`.
- **Hero text shimmer:** CSS `background-clip: text` animation on `.hero-heading` in global.css. 5s sweep, `prefers-reduced-motion` safe.
- **Domain topic cards:** Left accent strip using domain colour, chapter preview list, hover states. Built in `domains/[slug].astro`.
- **Chapter timeline:** Vertical connector line with numbered nodes on topic overview page.
- **Sidebar chapter list:** When inside a chapter, sidebar shows all chapters in current topic with current chapter highlighted in accent colour.
- **Prev/next chapter navigation:** Bottom of chapter page + compact links in sidebar. Driven by `previousChapterId`/`nextChapterId` on chapter schema.
- **Playground sandbox demarcation:** `PlaygroundSection.tsx` wraps playground in `var(--color-bg-subtle)` container with `PLAYGROUND` zone label and `2px solid var(--color-accent)` top border.
- **Glossary pills:** In `NarrativeSection.tsx` right column — term pills from `glossaryTerms` frontmatter. Hover shows definition via `GlossaryPopover`. `<KeyTerm>` inline in MDX also triggers popover with dotted accent underline.
- **Sticky narrative right column:** FAQ items and glossary pills stick while scrolling through narrative prose. `lg:sticky lg:top-24` on inner div, outer div stretches full height.
- **Ordering:** Topics and chapters sorted by `order` field. All topic.json and chapter.json files have `order` field.
- **Dynamic topic stats:** Total minutes, chapter count, playground count computed at build time from chapter collections.
- **Prerequisites rendering:** Fixed — renders as proper list with topic title resolved from collection, not [object Object].
- **Accessibility fixes:** All slider/select/input controls have associated `<label>` elements. Breadcrumb contrast upgraded to `--color-text-muted`.
- **Figure system (React SVG + D3 + Zustand):**
  - `FigureCanvas.tsx`: universal wrapper, `figureId` string registry pattern (Astro-safe — no function serialization)
  - `figureStore.ts`: `createFigureStore()` factory — rAF animation, ease-out cubic, Zustand state. One store per figure component module.
  - `figureUtils.tsx`: `HaloText` (paintOrder stroke — zero background rects needed), `RoundedRect`, `ease` functions, `localProgress()` for sequencing animation phases
  - `registry.ts`: `figureId` string → React component mapping
  - D3 used for scales and math only — never touches the DOM
  - React renders all SVG elements declaratively
  - All colours via `FigureColors` props — zero hardcoded hex
  - Text overlap solved by `paintOrder="stroke"` halo — no background rects for text
  - IntersectionObserver triggers animation once on scroll-in; MutationObserver redraws on theme change; ResizeObserver reflows on container resize
  - Located: `src/components/figures/`
  - **Adding a new figure:** create `MyFigure.tsx` → add key to `registry.ts` → use `figureId="my-key"` in MDX
  - p5.js fully removed — packages uninstalled, all sketches deleted

**FORWARD RULE:** All new chapter figures use `<FigureCanvas client:load figureId="your-key" />`. No static SVG figures.

---

## Content Collections (content.config.ts)

Four collections:

- `domains` — pattern: `domains/*/domain.json`
- `topics` — pattern: `topics/*/topic.json` (includes `order: z.number()`)
- `chapters` — pattern: `topics/*/chapters/*/chapter.json` (includes `order: z.number()`)
- `mdxSections` — pattern: `topics/*/chapters/*/sections/*.mdx`

---

## Playground System

**Universal ParameterPanel:**

- `CONTROL_MAP` in `parameter-controls/index.ts`
- All controls have associated `<label>` elements (accessibility fix applied)
- Validation via `validateParameter()`, debounce via `useDebounce`
- `scenarioLabel` overrides `label` when present (v3.3+): resolved in ParameterPanel/ParameterGroup before passing to controls
- `showWhen` conditions filter controls via `evaluateConditions()` (v3.3+)
- `tooltip` renders `<ParameterTooltip>` ⓘ button inline with each control label (v3.3+)
- `unit` displayed after value in SliderControl; in label in NumberInputControl (v3.3+)

**v3.3 Scenario & Interpretation system:**

- `ContextPanel.tsx` — renders `context.scenario`, `defaultStateDescription`, and `whatToNotice` above controls. Only rendered when `config.context` is present.
- `InterpretationPanel.tsx` — reactive panel that matches the current parameter state against `config.interpretations` (AND-logic, priority order). Falls back to the default interpretation (empty conditions array). Only rendered when `config.interpretations` is present.
- `evaluateConditions.ts` in `src/lib/utils/` — shared utility for both `showWhen` and `interpretations` condition matching.

**Playground state:** `createPlaygroundStore(config)` factory, one Zustand store per instance.

**Responsive canvas:** `useContainerSize<T>(ref)` hook, ResizeObserver. No fixed pixel dimensions ever.

**PlaygroundSection.tsx owns all layout** — see comment at top of file.

---

## Playground Types: Build Status

| Type                    | Component                     | Status                                                                                    |
| ----------------------- | ----------------------------- | ----------------------------------------------------------------------------------------- |
| `function-2d`           | FunctionPlayground            | ✅ Built (vector ops mode, derivative mode, chain rule mode, distance-concentration mode) |
| `scatter-boundary`      | ScatterBoundaryPlayground     | ✅ Built (randomClassificationDataset generator, D3 scatter, nearest-centroid boundary, feature selection mode with importance bar chart panel)  |
| `gradient-descent`      | GradientDescentPlayground     | ✅ Built (loss surface + gradient mode)                                                   |
| `network-forward`       | NetworkForwardPlayground      | Not built                                                                                 |
| `backpropagation`       | BackpropPlayground            | Not built                                                                                 |
| `attention-heatmap`     | AttentionHeatmapPlayground    | Not built                                                                                 |
| `vector-space-3d`       | VectorSpace3DPlayground       | Not built                                                                                 |
| `conv-filter`           | ConvFilterPlayground          | Not built                                                                                 |
| `algorithm-stepper`     | AlgorithmStepperPlayground    | Not built                                                                                 |
| `probability-sampler`   | ProbabilitySamplerPlayground  | ✅ Built (8 distributions: Normal, Uniform, Exponential, Bimodal, Binomial, Poisson, Categorical Uniform, Categorical Weighted — animated falling dots, live histogram, PDF/PMF overlay, play/pause, statistics overlay with mean/median lines and SD shading) |
| `rl-environment`        | RLEnvironmentPlayground       | Not built                                                                                 |
| `matrix-transform`      | MatrixTransformPlayground     | ✅ Built (vector mode, basis mode, matrix-entry mode, composition mode, eigenvector mode) |
| `sequence-generator`    | SequenceGeneratorPlayground   | Not built                                                                                 |
| `node-graph-pipeline`   | NodeGraphPipelinePlayground   | Not built                                                                                 |
| `dendrogram-explorer`   | DendrogramExplorerPlayground  | Not built                                                                                 |
| `residual-network-flow` | ResidualNetworkFlowPlayground | Not built                                                                                 |

---

## Content Written

### Domain 1 — Mathematical Foundations (COMPLETE)

#### Vectors (3/3 chapters)
1. What Is a Vector? ✅ (revised March 2026: ML-grounding sentence, 4 new animated figures, show_comparison playground feature, intuition rewrite to questions-only, fallback MDX, checkpoint Q4 added)
2. Vector Operations ✅ (revised March 2026: 4 new animated figures, scalar multiplication playground mode, dual readout panel in ocean chart, reflection rewritten as prose, checkpoint Q4 added + Q3 fix)
3. Vector Spaces and Basis ✅ (revised March 2026: worked numeric example + ML hook + CodeBlock in narrative, 3 new animated figures, BasisGridCollapseFigure/LinearCombinationDialsFigure/BasisChangeCoordinatesFigure, intuition rewritten as standalone city-streets thought experiment, 2 new playground parameters + 4 interpretations, reflection trimmed + self-contained, checkpoint Q4 added, vsb-obj-1 bloom updated to understand, MatrixTransformPlayground target point + independence score features)

#### Matrices and Transformations (3/3 chapters)
1. What Does a Matrix Do? ✅ (revised March 2026: numeric multiplication example + ML hook, 3 new animated figures, determinant section taught in narrative, four-transforms developed with intuition, test-vector playground feature, determinant on-canvas readout, intuition rewritten to prediction questions, checkpoint Q3 scrambled + Q4 added)
2. Matrix Multiplication as Composition ✅ (revised March 2026: framing sentence + transformer/ResNet/batch-norm ML hooks, 3 new animated figures — CompositionStepsFigure/CompositionOrderFigure/LinearCollapseFigure — show_intermediate playground toggle + dual AB/BA display mode, matrix groups collapsed by default, Q3 distractor C replaced, Q4 computation question added, reflection arithmetic trimmed)
3. Eigenvectors — Directions That Don't Rotate ✅ (revised March 2026: numeric Av=λv worked example with two MathBlocks, 3 new animated figures — EigenvectorComparisonFigure/PCADataCloudFigure/EigenvalueEffectsFigure, e^(iθ) notation replaced with plain English throughout, "spectral theorem" → "fundamental property of symmetric matrices", stress-tensor playground vocabulary rewritten to data/covariance vocabulary, eigenvalue readout box added to canvas, intuition eigenvalue primer paragraph added, Q2 complex notation fixed, Q3 Σ formula removed from explanation, Q4 testing ev-obj-1 added, tip callout removed, trailing KeyTerm tags removed, Python code snippet added, fenced markdown code block converted to CodeBlock component with JSX template literal)

#### Derivatives and Gradients (3/3 chapters)
1. The Derivative — Rate of Change ✅ (revised March 2026: ML-first narrative, 3 new animated figures, GD step overlay)
2. The Gradient — Derivative in Multiple Dimensions ✅ (revised March 2026: ML variable names throughout, concrete gradient step, 3 new animated figures, walk animation + partial arrows in playground, Hessian callout removed)
3. The Chain Rule — How Backpropagation Works ✅ (revised March 2026: ML-first σ(wx) worked example, 3 new animated figures, composition depth playground, broken linkedObjective IDs fixed)

---

### Domain 2 — Data & Features (IN PROGRESS)

#### Topic 1 — Understanding Data (5/5 chapters COMPLETE)
1. What Is a Dataset? ✅ *(revised v0.16.3 — animated figures, high-dim bridge, checkpoint Q4, show_table toggle)*
2. Types of Data ✅ *(revised v0.16.4 — 3 animated figures, dtype CodeBlock, count heading, embeddings thread, fixed leadsTo, Q4 simplified)*
3. Probability Distributions ✅ *(revised v0.16.6 — 3 animated figures, PDF formula removed, ML hooks, fixed leadsTo, bimodal params, show_wrong_fit toggle, Q3+Q4 clarified)*
4. Descriptive Statistics ✅
5. Data Quality & Outliers ✅

#### Topic 2 — Features & Representations (6/6 chapters COMPLETE)
1. Feature Vectors ✅
2. Categorical Encoding ✅
3. Normalisation & Scaling ✅
4. Similarity & Distance ✅
5. Feature Engineering ✅
6. Feature Selection ✅

#### Topic 3 — Dimensionality (4/4 chapters COMPLETE)
1. The Curse of Dimensionality ✅ *(April 2026, Week 5 rebuild — 3 new animated figures dim-volume-collapse, dim-shell-concentration, dim-sparsity-grid; playground uses existing FunctionPlayground distance-concentration mode with hand-tuned inline data across Euclidean/Manhattan metrics and catalogue sizes; full v3.3 fields)*
2. Correlation & Redundancy ✅ *(April 2026, Week 5 rebuild — 3 new animated figures correlation-ellipse (4-panel r = 0/0.5/0.85/0.99 with covariance ellipses), correlation-matrix (10×10 housing heatmap with strong-cell highlight), redundancy-twin (side-by-side r=0.91 vs r=0.08 with shared/unique variance bars); playground uses ScatterBoundaryPlayground classification mode with interpretations mapping cluster geometry to coefficient-stability behaviour)*
3. Principal Component Analysis ✅ *(April 2026, Week 5 rebuild — 3 new animated figures pca-variance-direction (original vs rotated with PC1/PC2 arrows and demo-point projection), pca-scree-plot (bars + cumulative curve with k=3 elbow), pca-houses (5-house before/after projection with price-class colouring); playground uses existing MatrixTransformPlayground eigenvector mode with symmetric/rotation/reflection/shear presets)*
4. Other Reduction Techniques ✅ *(April 2026, Week 5 rebuild — 3 new animated figures methods-comparison (PCA vs t-SNE vs UMAP on same genre data), tsne-perplexity (p=5/30/80 with recommended-default highlight), lda-supervised (unsupervised vs supervised three-class projection); playground uses ScatterBoundaryPlayground classification mode with interpretations covering the PCA-vs-LDA-vs-UMAP decision)*

#### Topic 4 — Data Splits & Evaluation Foundations (4/4 chapters COMPLETE)
1. Train / Validation / Test Splits ✅ *(Week 4 — 3 figures split-pipeline/leakage-diagram/learning-curve, scatter-boundary splits mode with per-point colouring and train-only boundary, full v3.3 fields)*
2. Cross-Validation ✅ *(March 2026 — 3 figures kfold-diagram/stratified-fold/cv-comparison, cv-error mode in FunctionPlayground, full v3.3 fields)*
3. Overfitting & Underfitting ✅ *(Week 6 — 3 figures poly-fit-gallery/train-val-error-curve/regularization-effect, new polynomial-fit mode in FunctionPlayground backed by polyfit() in browser-math.ts, live refit as user drags degree/noise/λ sliders, full v3.3 fields)*
4. Imbalanced Data ✅ *(Week 6 — 3 figures accuracy-paradox/confusion-matrix-interactive/pr-roc-curve, first hover-driven INTERACTIVE figure in the codebase (confusion-matrix cells respond to mouse/touch and reveal per-quadrant tooltips), new confusion-threshold mode in FunctionPlayground that rebuilds confusion matrix + PR curve + F1 + cost on 200 pre-predicted loan applicants, full v3.3 fields)*

> **Historical note (April 2026):** The Dimensionality topic was originally authored in v0.16.14–0.16.17 but fully reverted when figure assets were lost. All four chapters have now been rebuilt from scratch (v0.21.0, Week 5) with new figures, new playgrounds, and refreshed narratives. The Train/Validation/Test Splits chapter was rebuilt in v0.20.0 (Week 4). Both rollback gaps are now closed.

---

### Domain 5 — Neural Networks (scaffold only)

#### Topic — Gradient Descent (1 chapter, scaffold from launch)
1. Learning Rate ✅ *(original scaffold chapter — still present at `/topics/neural-networks/gradient-descent/learning-rate`)*

Prerequisites now explicit: derivatives + vectors (added in Week 3 content pass).

---

### Domains 3–9 (other than the scaffolds above) — Not started
- Classical ML
- Unsupervised Learning
- Deep Learning
- Modern AI
- Applied Systems
- Reinforcement Learning

---

## Content Quality Rules (Non-Negotiable)

These rules apply to every chapter section before it can be declared done. Self-review against this list before running tsc + build.

**SVG rules:**
- All SVGs must use CSS vars (`var(--color-bg)`, `var(--color-bg-elevated)`, `var(--color-bg-subtle)`, `var(--color-border)`, `var(--color-text)`, `var(--color-text-muted)`, `var(--color-text-subtle)`) for all structural/neutral colors — never hardcoded hex
- Data visualization colors (chart series, specific genres, named categories) may stay as hardcoded hex since no CSS vars exist for them
- Every text label in an SVG must have a `<rect>` background behind it using `fill="var(--color-bg-elevated)"` so it remains legible in both themes
- SVGs must be inlined into the DOM (via `<Figure>` component), never referenced via `<img src>` — CSS vars only resolve when the SVG is part of the document tree

**Figure boundary rule (non-negotiable, added Week 6 after multiple overflow bugs):**
- **Every drawn element must stay inside the figure's viewBox — no geometry, text, or dot may be cut off at the edges.** Cutoffs passed validators and tsc silently; the only way to catch them is by looking at the rendered figure.
- For projections (oblique 3D, rotations, scale transforms), compute the projected range explicitly and normalise to the drawing area rather than assuming input domain = output domain.
- For rotated text labels (column headers rotated at -45° in heatmaps), reserve enough top margin so the bounding box of the rotated text sits inside the viewBox. Rule of thumb: allocate `textLengthPx * sin(angle)` of extra margin in the direction the rotation sends the text.
- For Gaussian-generated scatter points, either clamp rendered coordinates to the data window or pick cluster centres and standard deviations so 3σ tails stay inside the window. Clamping at render-time is the safest default.
- **Before declaring a figure done, open the chapter page (or `/figure-test`) in dev and visually verify no element crosses the figure's outer border — at minimum at default viewport widths.**

**Playground control rules (non-negotiable, added Week 6 after unused-control bugs):**
- **Every parameter, preset option, and toggle must have a verified visible effect.** Drag every slider end-to-end, click every select option, toggle every boolean — confirm the canvas changes for each. If a control only changes the interpretation text, that counts, but note it explicitly in the tooltip.
- **Controls must be labelled in domain-friendly language.** A new learner should understand what a slider does from its `label` and `scenarioLabel` alone. Math symbols (a, b, x, y) are only acceptable when the math IS the subject of the chapter, and even then the `scenarioLabel` should carry a real-world name (e.g. "a — Feature 1 variance" not just "a"). The `tooltip` carries the domain-grounded explanation.
- Playground `ev_preset`, `preset`, `combo_preset` and similar select parameters must match a key in the playground component's preset map. Mismatched keys silently produce no effect. Check `src/components/playgrounds/<Component>.tsx` for the canonical list of keys before picking your JSON option values.
- When the playground reads an inline-data `dataSource`, the data structure must provide a variant for every combination of user-selectable parameters that the playground code branches on. A `numSongs` slider with only one size of data behind it is a dead slider.

**Code snippet rules:**
- `import numpy as np` style is the correct idiomatic Python — always use it
- To prevent MDX's acorn parser from treating `import x` as an ESM statement, wrap `<CodeBlock>` children in a JSX template literal: `<CodeBlock language="python">{\`...\`}</CodeBlock>`
- Lines starting with `import` inside CodeBlock children will fail the build if not wrapped in a template literal
- Never use `from numpy import sqrt, array` as a workaround — use the template literal instead

**Checkpoint rules:**
- Only test concepts that are explicitly taught in the chapter — never include a metric, technique, or term that does not appear in the narrative
- Ordering questions must have a `correctOrder` array matching the `items` array index positions
- Every question must have a `linkedObjective` matching a real objective id in `chapter.json`
- Every option in ordering/multi-choice questions must have a real `explanation` (no placeholder text)

**Narrative rules:**
- Lead each concept with plain-English intuition before any formula
- The reflection section (`04-reflection.mdx`) must be self-contained — no references to "the playground above" or "adjust the slider"
- `keyPoints` entries must be complete sentences that a reader could understand without having read the chapter
- No jargon that hasn't been defined in the chapter: never use "dimensionality concentration", "manifold hypothesis", or similar without defining them first

**Time-aggregation rule (non-negotiable, added Week 6):**
- Topic time displayed on the domain page is **computed dynamically** from `sum(chapter.estimatedMinutes)` across a topic's chapters, never read from `topic.json`'s `estimatedMinutes` field.
- The `topic.json` `estimatedMinutes` is a fallback for topics without any published chapters yet.
- Three pages aggregate time — keep them consistent:
  - `/domains` (index) — dynamic from chapters ✅
  - `/domains/[domain]` — dynamic from chapters (fixed Week 6) ✅
  - `/topics/[domain]/[topic]` — dynamic from chapters ✅
- If you add a new page that shows topic time, compute it from the `chapters` collection rather than reading `topic.estimatedMinutes`.

**Pre-release manual test checklist (run before declaring any chapter done):**
1. Open the chapter page in `npm run dev` at desktop viewport width.
2. Scroll past each figure once, then again after animation completes — confirm no blanking, no element cut off at the figure border.
3. Open the playground and drag **every** slider end-to-end. Confirm a visual change on the canvas for each (interpretation-text-only changes must be stated in the tooltip).
4. Click **every** option in every select dropdown. Confirm a visual change for each. Select values must match the component's preset map keys.
5. Toggle **every** boolean control. Confirm a visual change for each.
6. If the chapter uses an inline `dataSource`, cover every (parameter × value) combination the playground branches on — missing variants silently kill sliders.
7. Switch the theme (dark ↔ light) and re-skim the chapter — confirm no hardcoded hex hex escapes theme changes.
8. Resize the browser to mobile width and confirm figures still render without overflow.

---

## Figure System Quality Gate

**Root cause (March 2026):** Figures rendered as empty containers on multiple chapters because `<FigureCanvas>` calls in MDX were missing the `client:load` Astro directive. Without it, Astro renders FigureCanvas as static HTML — React hooks (`useState`, `useEffect`) never execute in the browser. `dimensions.width` stays `0`, `colors` stays `null`, and the guard `{dimensions.width > 0 && colors && (...)}` never passes. The figure area is blank with no visible error. The only signal was a `console.error` in the browser console.

**Affected chapters found:** vector-spaces-basis (3 figures), eigenvectors (3 figures), potentially others when figures are added.

**Root pattern:** This failure recurs every time new `<FigureCanvas>` calls are written. `validate:figures`, `tsc`, and `build` all pass because the registry entry exists and the component TypeScript is valid — the only failure is a missing Astro hydration directive that no static tool can detect. The fix is always the same: add `client:load`.

**Mandatory checklist before declaring any figure work done:**

1. Every `<FigureCanvas>` call in MDX must have `client:load` on its own line — never single-line self-closing:
   ```mdx
   <FigureCanvas
     client:load
     figureId="your-key"
     caption="Caption text"
   />
   ```
2. Run `npm run validate:all` — runs both `validate:figures` (registry entries) and `validate:client-load` (hydration directives). Both must exit 0.
3. **After creating each new figure file, open `/figure-test` in the dev server immediately to confirm the figure renders before integrating it into the chapter page.** Do not wait until all figures are complete — test each one as it is written.
4. Run `npx tsc --noEmit` — zero errors.
5. Run `npm run build` — zero errors. Open the chapter page in the built output and visually confirm all figures appear.

**Shortcut:** `npm run validate:all && npx tsc --noEmit && npm run build`

**Validation scripts:**

`src/scripts/validate-figures.ts`
- Walks all `.mdx` files under `src/content/`
- Extracts every `figureId="..."` value
- Checks each against `src/components/figures/registry.ts`
- Exits 1 with a report of missing entries; exits 0 if all pass

`src/scripts/validate-client-load.ts`
- Walks all `.mdx` files under `src/content/`
- Finds every `<FigureCanvas>` opening tag that contains a `figureId` but is missing `client:load`
- Exits 1 with a per-file violation report; exits 0 if all pass
- This catches the blank-figure failure mode that passes `tsc` and `build`

**Run:** `npm run validate:all`

---

## Known Issues / Todos

- MatrixTransformPlayground: `marker` IDs (`arr`, `fwd`, `bwd`) are not namespaced — if two SVGs with the same marker IDs appear on the same page they will conflict. Namespace them per-instance.
- `playground-test.astro` test page still exists — excluded from sitemap (Week 1) but remains in the source tree; delete if not needed for dev
- ~~No OG image generation for social cards~~ — **Fixed (Week 1)**: `/public/og/default.png` (1200×630) now exists. Per-chapter branded OG images still a future enhancement. Generator at `scripts/generate-og-png.mjs`.
- ~~GlossaryPopover opens on click but has no keyboard trigger~~ — **Fixed (Week 1)**: KeyTerm and glossary pills now focusable via `tabindex="0"`, open popover via CSS `group-focus-within`, fully keyboard-accessible.
- ~~ParameterTooltip opens on click; no Escape key dismiss~~ — **Fixed (Week 1)**: Escape now closes and returns focus to the trigger button; focus-visible outline added.
- `didYouKnow` schema field deferred — revisit after more domains are written
- **ScatterBoundaryPlayground still has 6 modes in one 1660-line file.** Week 2 partial refactor extracted pure helpers + constants to `src/lib/utils/scatterBoundary.ts`. The full per-mode sub-component split is still pending — not urgent, but needed before Classical ML chapters try to reuse the classification mode.

---

## What To Do Next

**Current task:** DOMAIN 2 COMPLETE (19/19 chapters). Next up is **Domain 3 — Classical ML**, the first domain where learners meet actual algorithms.

**State of Domain 2 as of Week 6 (April 2026) — 19 of 19 chapters complete:**
- Topic 1 (Understanding Data): 5/5 ✅
- Topic 2 (Features & Representations): 6/6 ✅
- Topic 3 (Dimensionality): 4/4 ✅
- Topic 4 (Data Splits & Evaluation): 4/4 ✅

**Recommended Week 7 launch:** Domain 3, Classical ML — the biggest remaining syllabus gap per the original audit. Proposed first topic (Regression, 5 chapters): Linear Regression → Cost Functions (MSE / MAE / Huber) → Gradient Descent for Regression → Regularised Regression (Ridge + Lasso) → Polynomial Features & Feature Expansion. Second topic (Classification, 5 chapters): Logistic Regression → Decision Trees → k-NN → Random Forests → Gradient Boosting.

Domain 3 builds directly on Domains 1 and 2: Linear Regression uses vectors + derivatives + gradient descent (Domain 1) plus feature scaling, train/val/test splits, and bias-variance diagnosis (Domain 2). Each algorithm chapter can reuse an existing playground mode (ScatterBoundaryPlayground classification, FunctionPlayground polynomial-fit or derivative, MatrixTransformPlayground eigenvector) rather than introducing new playground types — the Week-6 pattern of adding a new FunctionPlayground mode for fresh algorithms is also available if needed.

**Non-content improvements completed in Weeks 1–6 (do not redo):**
- Week 1 SEO + accessibility: OG image, focus-visible, keyboard glossary, text-subtle contrast bump, hiker CSS vars, sitemap filter, Person/Organization JSON-LD, 3 short meta descriptions, mobile chapter nav.
- Week 2 architecture: `drawArrow` in figureUtils, `src/lib/utils/distributions.ts` (ProbabilitySampler helpers), `src/lib/utils/scatterBoundary.ts` (helpers + constants).
- Week 3 content: Chain Rule reorder (intuition-before-notation), σ/λ primers in Probability Distributions, Gradient Descent prerequisites added, Eigenvectors targeted clarifications.
- Week 4 content: Train / Validation / Test Splits rebuilt from scratch — 3 new figures, full chapter, ScatterBoundaryPlayground splits-aware rendering. Registry grew to 51 figureIds.
- Week 5 content: Topic 3 Dimensionality rebuilt (4 chapters). 12 new figures, 3 reused playground modes — no new playground code. Registry grew to 63 figureIds.
- Week 5 fix pass: figure boundary overflows fixed (3D cube, heatmap labels, LDA points), Curse playground Manhattan variants wired, PCA labels made domain-friendly, MatrixTransformPlayground EV_PRESETS extended with rotation/reflection, domain-page topic time computed dynamically from chapters. Added 4 new rule blocks + pre-release test checklist to this doc.
- Week 6 content: Topic 4 completed (Overfitting + Imbalanced). Two new FunctionPlayground modes (`polynomial-fit` with live polyfit, `confusion-threshold` with live confusion-matrix recompute). New browser-math helpers: polyfit/polyval/mse. 6 new figures including the first hover-driven INTERACTIVE figure (`ConfusionMatrixInteractiveFigure`). Registry at 69 figureIds, build at 52 pages. Domain 2 closed.

**Rules on every new chapter — non-negotiable:**
1. Read both docs files at start of every session
2. Every chapter must have minimum 2 figures using FigureCanvas
   — no new static SVGs
3. Every playground JSON must include full v3.3 fields: context,
   interpretations, scenarioLabel/tooltip on every parameter
4. No placeholder text anywhere — all FAQs, insights, checkpoints,
   keyPoints must be real authored content
5. Reflection must be fully self-contained — no references to
   "the playground", "the slider", or "above"
6. Run content quality gate before declaring any section done
7. Run npx tsc --noEmit then npm run build before declaring chapter done
8. Update BOTH doc files and the frontend changelog at end of every
   session before committing — this is non-negotiable

**Rule added March 2026:** Every prompt that adds content, builds
components, or changes platform behaviour must end with updates to
PROJECT_STATUS.md, SeeingML-Content-Data-Model-v3_2.md, and
/src/pages/changelog.astro. Never commit without updating all three.

---

## Claude Code Notes

- CLAUDE.md is at project root — read automatically every session
- Run `npx tsc --noEmit` after every component change
- Run `npm run build` before declaring any prompt complete
- Context compacts automatically — this is expected
- Do NOT use Opus — Sonnet handles everything in this project
