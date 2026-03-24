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

**Minimum 2 SVGs per chapter.** Every chapter narrative must have at least two `<Figure>` components using inlined SVGs.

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
- **P5Figure component (v4.2 — registry pattern):** Universal p5.js wrapper for all narrative figures. Instance mode only — never global mode. All colours via `getColors()` reading CSS vars at draw time. `IntersectionObserver`: sketches pause when scrolled out of view. `MutationObserver`: redraws on theme change. Lazy-loads p5 via dynamic import — no page-load cost. Located: `src/components/mdx/P5Figure.tsx`. Sketch files: `src/components/mdx/sketches/`. Rules: `src/components/mdx/sketches/SKETCH_RULES.md`.
  - **Sketch registry pattern:** `sketchId` string prop (serializable) looks up the sketch function in `registry.ts` on the client — functions never cross the Astro island serialization boundary. Astro cannot serialize functions as props; strings are safe.
  - **Adding new sketches:** create file in `sketches/` → add key to `registry.ts` → use `sketchId="your-key"` in MDX. Never import sketch files in MDX.

**FORWARD RULE:** All new chapter figures use `<P5Figure client:load sketchId="your-key" />`. No new static SVG figures. Existing SVGs are left as-is.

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
| `function-2d`           | FunctionPlayground            | ✅ Built (vector ops mode, derivative mode, chain rule mode)                              |
| `scatter-boundary`      | ScatterBoundaryPlayground     | ✅ Built (randomClassificationDataset generator, D3 scatter, nearest-centroid boundary)  |
| `gradient-descent`      | GradientDescentPlayground     | ✅ Built (loss surface + gradient mode)                                                   |
| `network-forward`       | NetworkForwardPlayground      | Not built                                                                                 |
| `backpropagation`       | BackpropPlayground            | Not built                                                                                 |
| `attention-heatmap`     | AttentionHeatmapPlayground    | Not built                                                                                 |
| `vector-space-3d`       | VectorSpace3DPlayground       | Not built                                                                                 |
| `conv-filter`           | ConvFilterPlayground          | Not built                                                                                 |
| `algorithm-stepper`     | AlgorithmStepperPlayground    | Not built                                                                                 |
| `probability-sampler`   | ProbabilitySamplerPlayground  | Not built                                                                                 |
| `rl-environment`        | RLEnvironmentPlayground       | Not built                                                                                 |
| `matrix-transform`      | MatrixTransformPlayground     | ✅ Built (vector mode, basis mode, matrix-entry mode, composition mode, eigenvector mode) |
| `sequence-generator`    | SequenceGeneratorPlayground   | Not built                                                                                 |
| `node-graph-pipeline`   | NodeGraphPipelinePlayground   | Not built                                                                                 |
| `dendrogram-explorer`   | DendrogramExplorerPlayground  | Not built                                                                                 |
| `residual-network-flow` | ResidualNetworkFlowPlayground | Not built                                                                                 |

---

## Content Written: Mathematical Foundations (COMPLETE)

### Vectors (3/3 chapters)

1. "What Is a Vector?" ✅
2. "Vector Operations" ✅
3. "Vector Spaces and Basis" ✅

### Matrices and Transformations (3/3 chapters)

1. "What Does a Matrix Do?" ✅
2. "Matrix Multiplication as Composition" ✅
3. "Eigenvectors — Directions That Don't Rotate" ✅

### Derivatives and Gradients (3/3 chapters)

1. "The Derivative — Rate of Change" ✅
2. "The Gradient — Derivative in Multiple Dimensions" ✅
3. "The Chain Rule — How Backpropagation Works" ✅

---

## Content Written: Data & Features (Domain 2, In Progress)

### Understanding Data (1/5 chapters)

1. "What Is a Dataset?" ✅ (v3.3 — context, interpretations, scenarioLabel, tooltip on all params)

---

## Content To Write (Remaining)

### Data & Features (chapters 2–5 per topic)

- Features & Representations, Dimensionality, Data Splits & Evaluation

### Classical ML

- Linear Regression, Logistic Regression, Decision Trees, SVMs, KNN

### Unsupervised Learning

- K-Means, Hierarchical Clustering, PCA (deep dive), Autoencoders

### Neural Networks

- Perceptron, Activation Functions, Gradient Descent (deep dive), Backpropagation

### Deep Learning

- CNNs, RNNs, Attention, Transformers

### Modern AI

- Large Language Models, Embeddings, Vector Search, RAG

### Applied Systems

- ML Pipelines, Evaluation, Deployment

### Reinforcement Learning

- MDPs, Q-Learning, Policy Gradients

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

## Known Issues / Todos

- MatrixTransformPlayground: `marker` IDs (`arr`, `fwd`, `bwd`) are not namespaced — if two SVGs with the same marker IDs appear on the same page they will conflict. Namespace them per-instance.
- No mobile navigation (hamburger stub exists in Header, no functionality)
- `/about` page not built (404)
- `playground-test.astro` test page still exists — can be deleted
- No OG image generation for social cards
- GlossaryPopover opens on click but has no keyboard trigger (Tab + Enter) — accessibility gap
- ParameterTooltip opens on click; no Escape key dismiss or focus-trap — accessibility gap
- `didYouKnow` schema field deferred — revisit after more domains are written

---

## What To Do Next

**Continue Domain 2: Data & Features — Topic 1, Chapter 2.**

v3.3 platform upgrade is complete. All new chapters must include v3.3 fields:

- `context` object with real-world scenario, elementMeaning, axes, defaultStateDescription, whatToNotice
- `interpretations` array: minimum 3, one with empty conditions (the default), others with specific conditions
- `scenarioLabel`, `tooltip` on every parameter
- `unit` on numeric parameters where applicable

Follow these rules on every new chapter:

1. Read both docs files at start of every session
2. Minimum 2 inlined SVGs per chapter narrative
3. No placeholder text anywhere — all insights, FAQs, checkpoints, keyPoints must be real
4. `PlaygroundSection.tsx` owns layout — playground components render canvas only
5. Reflection body must be self-contained — no references to the playground or its controls
6. Narrative must have at least one `<Callout>` and a sentence bridging to the playground scenario
7. `npx tsc --noEmit` then `npm run build` before declaring done

---

## Claude Code Notes

- CLAUDE.md is at project root — read automatically every session
- Run `npx tsc --noEmit` after every component change
- Run `npm run build` before declaring any prompt complete
- Context compacts automatically — this is expected
- Do NOT use Opus — Sonnet handles everything in this project
