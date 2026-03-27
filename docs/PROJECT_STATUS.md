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
1. The Curse of Dimensionality ✅ *(March 2026 — 4 animated figures, distance-concentration FunctionPlayground mode, full v3.3 playground fields)*
2. Correlation & Redundancy ✅ *(March 2026 — 3 animated figures, correlation mode in ScatterBoundaryPlayground, housingDataset.ts generator, full v3.3 playground fields)*
3. Principal Component Analysis ✅ *(March 2026 — 3 animated figures, scatter-boundary PCA mode in ScatterBoundaryPlayground, full v3.3 fields)*
4. Other Reduction Techniques ✅ *(March 2026 — 3 animated figures, ORT mode in ScatterBoundaryPlayground, reductionMethodsDataset.ts generator, full v3.3 fields)*

#### Topic 4 — Data Splits & Evaluation Foundations (2/4 chapters)
1. Train / Validation / Test Splits ✅ *(March 2026 — 3 animated figures, scatter-boundary playground with split modes, full v3.3 fields)*
2. Cross-Validation ✅ *(March 2026 — 3 animated figures, cv-error mode in FunctionPlayground, full v3.3 fields)*
3. Overfitting & Underfitting ⬜
4. Imbalanced Data ⬜

---

### Domains 3–9 — Not started
- Classical ML
- Unsupervised Learning
- Neural Networks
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
- `playground-test.astro` test page still exists — can be deleted (noindex added so not indexed)
- No OG image generation for social cards
- GlossaryPopover opens on click but has no keyboard trigger (Tab + Enter) — accessibility gap
- ParameterTooltip opens on click; no Escape key dismiss or focus-trap — accessibility gap
- `didYouKnow` schema field deferred — revisit after more domains are written

---

## What To Do Next

**Current task:** Domain 2, Topic 4 — Data Splits & Evaluation Foundations, Chapter 3 — Overfitting & Underfitting.

Topic 3 (Dimensionality) is now complete (4/4 chapters).
Topic 4, Chapter 2 (Cross-Validation) is now complete.
Next: Topic 4, Chapter 3 (Overfitting & Underfitting). Builds on CV by teaching how to diagnose whether a model's CV error is limited by complexity (overfitting) or simplicity (underfitting).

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
