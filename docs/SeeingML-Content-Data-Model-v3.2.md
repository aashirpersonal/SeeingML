# SeeingML — Content & Data Model Specification
**Version 3.3 | CURRENT**
*Schema additions require a clear pedagogical reason and must be
documented in the What Changed table.*

---

## The One Thing This Platform Does

Open a chapter. Read a short explanation. Interact with a playground. Understand something. Leave.

No accounts. No scores. No tracking. No certificates.

Reference: **Seeing Theory** (seeing-theory.brown.edu).

---

## What Changed

| Version | Added | Why |
|---|---|---|
| v3.2 | `fallbackAssetPath` / `fallbackMdxPath` on PlaygroundContent | `fallbackMode` was declared but pointed nowhere |
| v3.2 | `divisibleBy` on ParameterCondition | ML constraints like `hiddenDim % numHeads === 0` can't be expressed with comparison operators alone |
| v3.2 | `expectedShape` on DataSource | Prevents silent wrong-intuition bugs when embedding dims drift |
| v3.2 | `noscriptFallback` (required) on PlaygroundContent | Canvas is invisible to crawlers |
| v3.2 | `faq` on Chapter | Generates FAQPage JSON-LD |
| v3.2 | `dendrogram-explorer` playground type | Hierarchical clustering can't fit `algorithm-stepper` |
| v3.2 | `residual-network-flow` playground type | Skip connections break `network-forward`'s linear layer assumption |
| v3.2 | Reflection authoring rule | Reflection sections must be self-contained |
| v3.3 | `context` (required) on PlaygroundContent | Grounds the learner in the real-world scenario before any interaction |
| v3.3 | `interpretations` (required, min 3) on PlaygroundContent | Always-visible reactive panel explaining current parameter state in plain English |
| v3.3 | `revealSequence` (optional) on PlaygroundContent | Staged revelation for concepts requiring sequential unfolding |
| v3.3 | `comparisonMode` (optional) on PlaygroundContent | Side-by-side before/after for normalisation, regularisation, skip connections |
| v3.3 | `glossaryBridge` (optional) on PlaygroundContent | Surfaces glossary terms introduced by playground interaction |
| v3.3 | `showWhen` on Parameter | Conditional visibility — controls hide until relevant |
| v3.3 | `scenarioLabel` (required) on Parameter | Human-readable label in the chapter's real-world scenario |
| v3.3 | `tooltip` (required) on Parameter | 2–3 sentences rendered on ⓘ hover — what it is, what increasing/decreasing does |
| v3.3 | `unit` (optional) on Parameter | Display unit shown after value |
| v3.3 | Figure system replaced | React SVG + D3 + Zustand replaces static SVGs and p5.js. FigureCanvas + registry pattern. |

---

## 1. Content Hierarchy

```
Platform
└── Domain
    └── Topic
        └── Chapter
            └── Section (narrative | intuition | playground | reflection | checkpoint)
```

```
Narrative, Intuition, Reflection  →  MDX files
Playground, Checkpoint             →  JSON files
Domain / Topic / Chapter index     →  JSON files
Platform glossary                  →  /content/glossary.json
```

---

## 2. Domain Schema

```typescript
interface Domain {
  id: string
  slug: string
  title: string
  shortTitle: string
  tagline: string
  description: string
  overviewMdx: string
  icon: string
  color: string
  order: number
  topics: string[]
  prerequisiteDomains: string[]
  seo: SEOMetadata
  status: ContentStatus
  publishedAt: string
  updatedAt: string
}
```

---

## 3. Topic Schema

```typescript
interface Topic {
  id: string
  domainId: string
  slug: string
  title: string
  shortTitle: string
  tagline: string
  description: string
  overviewMdx: string
  glossaryTerms: string[]       // Term IDs from /content/glossary.json
  chapters: string[]
  estimatedMinutes: number
  difficulty: Difficulty
  prerequisites: Prerequisite[]
  relatedTopics: string[]
  furtherReading: Resource[]
  seo: SEOMetadata
  status: ContentStatus
  publishedAt: string
  updatedAt: string
}

interface Prerequisite {
  topicId: string
  reason: string
  essential: boolean
}

interface Resource {
  title: string
  type: 'article' | 'paper' | 'video' | 'book' | 'course'
  url: string
  description: string
  free: boolean
}
```

---

## 4. Chapter Schema

```typescript
interface Chapter {
  id: string
  topicId: string
  domainId: string
  slug: string
  title: string
  shortTitle: string

  // Shown before any sections begin
  tagline: string
  overview: string        // 2-4 sentences. What is this and why does it matter?
  realWorldHook: string   // One concrete sentence grounding the chapter in reality

  learningObjectives: LearningObjective[]

  // NEW v3.2 — generates FAQPage JSON-LD
  // AI search engines (Perplexity, ChatGPT Search, Google AI Overviews) favour this format
  // Each question must be answerable without interacting with the playground
  faq: FAQItem[]

  sections: ChapterSection[]
  estimatedMinutes: number
  difficulty: Difficulty

  previousChapterId: string | null
  nextChapterId: string | null

  seo: SEOMetadata
  status: ContentStatus
  publishedAt: string
  updatedAt: string
}

interface LearningObjective {
  id: string
  bloom: BloomLevel
  text: string
}

// NEW v3.2
interface FAQItem {
  question: string   // "What happens if the learning rate is too large?"
  answer: string     // Plain text, 1-3 sentences. Self-contained.
                     // "A large learning rate causes the optimisation path to overshoot
                     //  the minimum. Each step jumps past the optimal point, causing
                     //  oscillation or divergence rather than convergence."
}

interface ChapterSection {
  id: string
  type: SectionType
  order: number
  estimatedMinutes: number
  contentPath: string
  title: string
}

type SectionType =
  | 'narrative'
  | 'intuition'
  | 'playground'
  | 'reflection'
  | 'checkpoint'

type BloomLevel =
  | 'remember'
  | 'understand'
  | 'apply'
  | 'analyse'
  | 'evaluate'
  | 'create'

type Difficulty = 'foundational' | 'intermediate' | 'advanced'
type ContentStatus = 'draft' | 'review' | 'published' | 'archived'
```

**Section rhythm:** `narrative → intuition → playground → reflection → checkpoint`
Middle loop repeats for multi-concept chapters. CI lint script flags deviations.

---

## 5. Narrative Section (MDX)

**Frontmatter:**
```yaml
---
id: "gd-narrative-learning-rate"
chapterId: "learning-rate"
type: "narrative"
order: 1
title: "What Is the Learning Rate?"
estimatedMinutes: 4
glossaryTerms: ["learning-rate", "gradient"]
mathIntensity: "light"
hasCode: false
---
```

**MDX Component Library:**

| Component | Purpose |
|---|---|
| `<KeyTerm id="...">` | Links to glossary popover |
| `<MathBlock>` | KaTeX block equation |
| `<InlineMath>` | KaTeX inline equation |
| `<Callout type="...">` | `insight` / `warning` / `tip` / `history` |
| `<Figure>` | Static diagram — legacy only, do not use for new chapters |
| `<FigureCanvas figureId="key" caption="..." alt="...">` | Animated React SVG figure. All new chapters use this. Register component in `src/components/figures/registry.ts`. Always add `client:load`. Never import figure files in MDX — use the string key only. No static SVGs for new content. |
| `<CodeBlock>` | Syntax-highlighted code |
| `<ComparisonTable>` | Side-by-side comparison |
| `<RealWorldNote>` | Concrete application |
| `<HistoricalNote>` | When/why this concept was developed |
| `<CommonMistake>` | Frequently misunderstood point |
| `<QuickRecap>` | Bullet summary at end of long sections |

**Figure authoring rule:** All figures in new chapters use `<FigureCanvas client:load figureId="registry-key" alt="..." caption="...">`. To add a figure: (1) create `src/components/figures/MyFigure.tsx` with props `{ width, height, colors, animate }`, (2) add key to `src/components/figures/registry.ts`, (3) use `figureId="your-key"` in MDX. Never import figure files in MDX — functions cannot cross the Astro island serialization boundary. Rules: zero hardcoded hex (all colours from `colors` prop), all positions as fractions of `width`/`height` — never hardcoded pixel values, text overlap prevented by `HaloText` (paintOrder="stroke") — never use background rects for text. Each figure creates its own Zustand store via `createFigureStore()` at module level. D3 used for scales only — never touches the DOM.

**Authoring Quality Gate — check all 6 before declaring a narrative done:**

1. Every concept section leads with plain-English intuition before any formula or equation
2. Every SVG uses only CSS vars for structural/neutral colors (`var(--color-bg)`, `var(--color-bg-elevated)`, `var(--color-border)`, `var(--color-text)`, etc.) — no hardcoded hex for UI colors
3. Every SVG text label near a line or shape uses `<HaloText>` (paintOrder="stroke") — never a `<rect>` background behind text
4. Every `<CodeBlock>` that contains `import x` statements wraps its children in a JSX template literal: `<CodeBlock language="python">{\`import numpy as np\n...\`}</CodeBlock>` — this prevents MDX's acorn parser from treating the import as an ESM statement and failing the build
5. The reflection body (`04-reflection.mdx`) contains no references to "the playground", "the slider", or "above" — it must be self-contained prose
6. `keyPoints` entries are complete sentences a reader can understand without having read the chapter — no bullet fragments, no undefined jargon

---

## 6. Intuition Section (MDX)

**Frontmatter:**
```yaml
---
id: "gd-intuition-learning-rate"
chapterId: "learning-rate"
type: "intuition"
order: 2
estimatedMinutes: 1
highlightTarget: "loss-surface-minimum"
---
```

**Body:** One short paragraph. A single directed question. Nothing more.

---

## 7. Playground Section (JSON)

```typescript
interface PlaygroundContent {
  playgroundSchemaVersion: number    // Start at 1. Increment on structural changes.

  id: string
  chapterId: string
  type: 'playground'
  order: number
  estimatedMinutes: number

  playgroundType: PlaygroundType
  title: string
  subtitle: string

  computationEngine: ComputationEngine

  parameters: Parameter[]
  parameterGroups: ParameterGroup[]

  dataSource: DataSource

  dataBudgetKB?: number
  randomSeed?: number

  visualizationLayers: VisualizationLayer[]
  insights: Insight[]

  initialState: Record<string, unknown>
  resetBehavior: 'full-reset' | 'keep-parameters'

  // Graceful degradation when engine fails or canvas crashes
  fallbackMode: 'static-image' | 'reduced-sim' | 'text-only'
  fallbackAssetPath?: string   // Required when fallbackMode is 'static-image'
                                // Path to pre-rendered .webp or .png
  fallbackMdxPath?: string     // Required when fallbackMode is 'text-only'
                                // Path to MDX file describing the concept without interaction

  // NEW v3.2 — Required. Not optional.
  // Canvas is invisible to search engines. This is what gets indexed.
  // Must describe what the playground demonstrates in full, readable sentences.
  // Must NOT say "interact with the playground above" — must be self-contained.
  noscriptFallback: string

  // Screen reader description
  a11yDescription: string

  // NEW v3.3 — Required. Grounds the learner before any interaction.
  context: PlaygroundContext

  // NEW v3.3 — Required. Minimum 3 interpretations.
  // One must have empty conditions array (the default/fallback).
  interpretations: Interpretation[]

  // NEW v3.3 — Optional. For concepts requiring staged revelation.
  revealSequence?: RevealStep[]

  // NEW v3.3 — Optional. Side-by-side before/after comparison.
  comparisonMode?: ComparisonMode

  // NEW v3.3 — Optional. Glossary terms introduced by playground interaction.
  glossaryBridge?: string[]
}
```

---

## 7a. v3.3 Interfaces

```typescript
// NEW v3.3
interface PlaygroundContext {
  scenario: string
  // Real-world story. "120 loan applicants from a bank's records."

  elementMeaning: string
  // What each visual element IS. "Each dot is one applicant."

  axes?: {
    x: string    // "Annual income (normalised 0–1)"
    y?: string   // "Years of credit history (normalised 0–1)"
    z?: string   // For 3D playgrounds
  }

  defaultStateDescription: string
  // What the default configuration represents before any interaction.

  whatToNotice: string
  // One priming observation before touching anything.
}

// NEW v3.3
interface Interpretation {
  id: string
  conditions: InterpretationCondition[]
  // Empty array = default interpretation shown on load.
  // Every playground must have one default interpretation.

  headline: string
  // Short state label. "Clean Separation", "Heavy Overlap"

  body: string
  // 2–4 sentences. Plain English. Scenario language throughout.
  // Never says "you can see" or "notice how".
  // Never uses jargon without plain-English definition.

  implication?: string
  // What this state means for any algorithm learning from this data.

  leadsTo?: string
  // Forward thread to a later concept.
}

interface InterpretationCondition {
  param: string
  operator: '>' | '<' | '>=' | '<=' | '==' | '!='
  value: number | string | boolean
}

// NEW v3.3
interface RevealStep {
  id: string
  order: number
  label: string
  narration: string
  visibleLayers: string[]
}

// NEW v3.3
interface ComparisonMode {
  leftLabel: string
  rightLabel: string
  syncParameters: boolean
}
```

---

## 8. PlaygroundType — 16 Types (Final Closed Set)

```typescript
type PlaygroundType =
  | 'function-2d'            // f(x) curves — activations, loss curves, distributions
  | 'scatter-boundary'       // 2D scatter + decision boundary — classification, SVMs, KNN
  | 'gradient-descent'       // Loss landscape + optimisation path
  | 'network-forward'        // Neural network with flowing activations (linear layers)
  | 'backpropagation'        // Network with reverse gradient flow
  | 'attention-heatmap'      // Token grid with attention weights
  | 'vector-space-3d'        // 3D point cloud — embeddings, clustering, UMAP
  | 'conv-filter'            // Image + sliding convolution filter
  | 'algorithm-stepper'      // Step-through algorithm — KNN, K-means, decision tree
  | 'probability-sampler'    // Distribution sampler with live histogram
  | 'rl-environment'         // Agent in grid/continuous environment
  | 'matrix-transform'       // 2D vectors transformed by a matrix
  | 'sequence-generator'     // Token-by-token generation, temperature, beam search
  | 'node-graph-pipeline'    // System flows — RAG, agents, vector search pipelines
  // NEW v3.2
  | 'dendrogram-explorer'    // Hierarchical clustering — branching tree with interactive cut threshold
  | 'residual-network-flow'  // Neural networks with skip connections — ResNet, highway networks
```

**Coverage across all 9 domains:**

| Domain | Primary Types |
|---|---|
| Mathematical Foundations | `matrix-transform`, `function-2d`, `probability-sampler` |
| Data & Features | `scatter-boundary`, `probability-sampler`, `function-2d` |
| Classical ML | `scatter-boundary`, `algorithm-stepper`, `function-2d` |
| Unsupervised Learning | `algorithm-stepper`, `vector-space-3d`, `dendrogram-explorer` |
| Neural Networks | `network-forward`, `backpropagation`, `gradient-descent`, `function-2d` |
| Deep Learning | `conv-filter`, `attention-heatmap`, `residual-network-flow` |
| Modern AI | `attention-heatmap`, `vector-space-3d`, `sequence-generator` |
| Applied Systems | `node-graph-pipeline`, `vector-space-3d`, `algorithm-stepper` |
| Reinforcement Learning | `rl-environment`, `function-2d` |

**Rule:** Adding a 17th type requires implementing a new React component AND demonstrating that the concept cannot be expressed by any existing type. The friction is intentional.

---

## 9. Parameter Schema

```typescript
interface Parameter {
  id: string
  label: string
  description: string
  type: ParameterType
  default: number | string | boolean | object
  group: string

  min?: number
  max?: number
  step?: number
  displayFormat?: string      // "η = {{value}}"

  options?: {
    value: string
    label: string
    description?: string
  }[]

  affects: string
  pedagogicalWeight: 'core' | 'secondary'

  validWhen?: ParameterCondition[]

  // NEW v3.3 — Conditional visibility.
  // Control hidden until conditions are met.
  // Uses same ParameterCondition structure as validWhen.
  // showWhen controls render; validWhen controls validity.
  showWhen?: ParameterCondition[]

  // NEW v3.3 — Required.
  // Human-readable label in the chapter's real-world scenario.
  // This is the primary visible label on the control — not the technical name.
  // Bad:  "Noise σ"    Good: "Measurement error in each applicant's record"
  scenarioLabel: string

  // NEW v3.3 — Required.
  // Shown in ⓘ tooltip popover next to the control.
  // 2–3 sentences: what it is, what increasing does, what decreasing does.
  // Self-contained. No jargon without definition.
  tooltip: string

  // NEW v3.3 — Optional. Display unit after the value.
  unit?: string
}

type ParameterType =
  | 'slider'
  | 'toggle'
  | 'select'
  | 'text-input'
  | 'point-drag'
  | 'number-input'

interface ParameterCondition {
  param: string
  operator: '>' | '<' | '>=' | '<=' | '==' | '!='
  value?: number | string | boolean    // Compare against a static value
  paramRef?: string                    // Compare against another parameter's current value
  divisibleBy?: number                 // NEW v3.2 — for hiddenDim % numHeads === 0 constraints
  message: string
}

interface ParameterGroup {
  id: string
  label: string
  collapsible: boolean
  defaultExpanded: boolean
}
```

---

## 10. DataSource Schema

```typescript
interface DataSource {
  type: DataSourceType
  path?: string
  inlineData?: unknown
  generatorKey?: GeneratorKey
  inputPrompt?: string

  // NEW v3.2 — declare expected data shape
  // Validated at build time. Prevents silent wrong-intuition bugs
  // when embedding dims change or coordinate ranges drift.
  expectedShape?: {
    embeddingDim?: number           // e.g. 384 — fails build if actual differs
    pointCount?: number             // e.g. 200
    coordinateRange?: [number, number]  // e.g. [-1, 1]
  }
}

type DataSourceType =
  | 'static-json'
  | 'inline'
  | 'generated'
  | 'user-input'

// Typed registry. Adding a generator = add here + implement the function.
// TypeScript catches broken references at build time.
type GeneratorKey =
  | 'lossSurface'
  | 'randomClassificationDataset'
  | 'spiralDataset'
  | 'sinusoidalDataset'
  | 'randomNeuralWeights'
  | 'gridEnvironment'
  | 'tokenSequence'
  | 'embeddingCluster'
  | 'hierarchicalClusterData'
  | 'residualNetworkWeights'
  | 'musicFeatureDataset'    // NEW — 120 songs across 4 genres with audio features
  | 'patientDataset'         // NEW — 200 patients with age/BP, noise/outlier injection
```

---

## 11. VisualizationLayer Schema

```typescript
interface VisualizationLayer {
  id: string
  layerType: LayerType
  config: Record<string, unknown>
  zIndex: number
  visible: boolean
  toggleable: boolean
  label?: string

  coordinateSpace?: {
    xMin: number
    xMax: number
    yMin?: number
    yMax?: number
  }

  a11yDescription: string
}

type LayerType =
  | 'scatter'
  | 'line'
  | 'heatmap'
  | 'surface-3d'
  | 'point-cloud-3d'
  | 'network-graph'
  | 'grid-tiles'
  | 'vector-arrows'
  | 'contour'
  | 'annotation-pins'
```

---

## 12. Insight Schema

```typescript
interface Insight {
  id: string
  trigger: string       // "Try setting the learning rate above 0.7"
  observation: string   // "The path starts overshooting the minimum"
  explanation: string   // Why this happens
}
```

---

## 13. Reflection Section (MDX)

**Frontmatter:**
```yaml
---
id: "gd-reflection-learning-rate"
chapterId: "learning-rate"
type: "reflection"
order: 4
estimatedMinutes: 2
keyPoints:
  - "Gradient gives direction. Learning rate gives magnitude."
  - "Too small means slow convergence. Too large means divergence."
---
```

**Authoring rule (enforced by review, not by schema):**

Reflection sections must be **self-contained**. They must describe what the playground demonstrates explicitly — not reference it implicitly. A person who never touched the playground must find the reflection useful.

**Banned:** "As you saw above...", "In the playground...", "Notice how..."
**Required:** State the outcome directly. Name the parameter. Name the effect.

**Bad:**
> "The learning rate has a big impact on how training goes."

**Good:**
> "A learning rate above 0.5 on a convex loss surface causes the optimisation path to overshoot the minimum on every step. The parameters jump past the optimal point rather than toward it — a phenomenon called divergence. Adaptive optimisers like Adam were designed specifically to reduce sensitivity to this number."

This matters for SEO and for learners who read without interacting.

---

## 14. Checkpoint Section (JSON)

No scores. No gating. User picks an answer, clicks reveal, explanation appears.

```typescript
interface CheckpointContent {
  id: string
  chapterId: string
  type: 'checkpoint'
  order: number
  estimatedMinutes: number
  title: string
  instructions: string
  questions: CheckpointQuestion[]
}

type CheckpointQuestion =
  | MultipleChoiceQuestion
  | TrueOrFalseQuestion
  | OrderingQuestion

interface MultipleChoiceQuestion {
  id: string
  type: 'multiple-choice'
  question: string           // Supports $...$ inline KaTeX
  options: string[]
  correct: number
  explanation: string        // Deepens understanding, does not grade
  linkedObjective: string
}

interface TrueOrFalseQuestion {
  id: string
  type: 'true-or-false'
  statement: string
  correct: boolean
  explanation: string
  linkedObjective: string
}

interface OrderingQuestion {
  id: string
  type: 'ordering'
  question: string
  items: string[]
  correctOrder: number[]
  explanation: string
  linkedObjective: string
}
```

---

## 15. Platform Glossary

```typescript
// /content/glossary.json
interface GlossaryTerm {
  id: string               // "learning-rate"
  term: string             // "Learning Rate"
  definition: string       // Plain English, 2-3 sentences
  formalDefinition?: string
  primaryDomain: string
  relatedTerms: string[]
  introducedIn: string     // Chapter ID
}
```

---

## 16. SEO Schema

```typescript
interface SEOMetadata {
  title: string
  description: string
  keywords: string[]
  canonicalUrl: string

  ogTitle: string
  ogDescription: string
  ogImage: string

  twitterCard: 'summary' | 'summary_large_image'
  twitterTitle: string
  twitterDescription: string
  twitterImage: string

  jsonLdTypes: Array<
    | 'Course'
    | 'LearningResource'
    | 'BreadcrumbList'
    | 'FAQPage'           // Auto-generated from chapter.faq array
  >

  noIndex: boolean
}
```

---

## 17. Computation Engines

```typescript
type ComputationEngine =
  | 'browser-math'      // Pure JS — ~80% of all playgrounds. No load time.
  | 'transformers-js'   // Transformers.js v4 + WebGPU. Lazy-load on first interaction.
  | 'umap-wasm'         // Rust/WASM, runs in Web Worker. Never blocks main thread.
  | 'simulation'        // requestAnimationFrame loop. For RL environments.
```

**Mobile rules:**
- `transformers-js` must always declare `fallbackMode` and `fallbackAssetPath`
- Never load models on page load — only on explicit user interaction
- Detect `deviceMemory < 4` or absence of WebGPU and auto-trigger fallback

---

## 18. File Structure

```
/content
  /domains
    /neural-networks
      domain.json
      overview.mdx
  /topics
    /gradient-descent
      topic.json
      overview.mdx
      /chapters
        /learning-rate
          chapter.json
          /sections
            01-narrative.mdx
            02-intuition.mdx
            03-playground.json
            04-reflection.mdx
            05-checkpoint.json
  glossary.json

/public
  /data
    /gradient-descent
      loss-surfaces.json
    /embeddings
      word-vectors-umap.json
  /fallbacks              ← Pre-rendered static images for fallbackMode
    /learning-rate
      playground-01.webp

/lib
  figureStore.ts     ← createFigureStore() factory, rAF animation, Zustand state
  /generators
    registry.ts           ← GeneratorKey enum → function. TS-enforced.
    lossSurface.ts
    randomDataset.ts
    embeddingCluster.ts
    hierarchicalCluster.ts
  /engines
    browser-math.ts
    transformers-engine.ts
    umap-engine.ts
    simulation-engine.ts

/components
  /playgrounds            ← 16 components. One per PlaygroundType.
    FunctionPlayground.tsx
    ScatterBoundaryPlayground.tsx
    GradientDescentPlayground.tsx
    NetworkForwardPlayground.tsx
    BackpropPlayground.tsx
    AttentionHeatmapPlayground.tsx
    VectorSpace3DPlayground.tsx
    ConvFilterPlayground.tsx
    AlgorithmStepperPlayground.tsx
    ProbabilitySamplerPlayground.tsx
    RLEnvironmentPlayground.tsx
    MatrixTransformPlayground.tsx
    SequenceGeneratorPlayground.tsx
    NodeGraphPipelinePlayground.tsx
    DendrogramExplorerPlayground.tsx     ← NEW v3.2
    ResidualNetworkFlowPlayground.tsx    ← NEW v3.2
  /sections
    NarrativeSection.tsx
    IntuitionSection.tsx
    PlaygroundSection.tsx
    ReflectionSection.tsx
    CheckpointSection.tsx
  /figures
    FigureCanvas.tsx     ← universal wrapper (figureId string → registry)
    registry.ts          ← figureId string → React component mapping
    types.ts             ← FigureColors, FigureComponentProps
    figureUtils.tsx      ← HaloText, RoundedRect, ease, localProgress
    EuclideanDistanceFigure.tsx
    ManhattanDistanceFigure.tsx
    CosineSimilarityFigure.tsx
    LogTransformFigure.tsx
    PropertyEraBinningFigure.tsx
    InteractionTermFigure.tsx
  /mdx
    KeyTerm.tsx
    MathBlock.tsx
    InlineMath.tsx
    Callout.tsx
    Figure.tsx
    CodeBlock.tsx
    ComparisonTable.tsx
    RealWorldNote.tsx
    HistoricalNote.tsx
    CommonMistake.tsx
    QuickRecap.tsx
  /ui
    ParameterPanel.tsx
    InsightPanel.tsx
    CheckpointCard.tsx
    BreadcrumbBar.tsx
    GlossaryPopover.tsx

/scripts
  validate-content.ts     ← CI script: validates rhythm, budget, shape
  scaffold-chapter.ts     ← CLI: generates all 5 section files for a new chapter
```

---

## 19. Permanently Out of Scope

- User accounts
- Progress tracking
- Certificates or badges
- Scoring or gating
- Shareable playground URLs
- Comments or community
- Gamification
- Internationalisation

---

## 20. Current Status and What Comes Next

The platform is live at seeingml.com. Domain 1 is complete.
Domain 2 is in progress.

**Immediate next:** Domain 2, Topic 2, Chapter 6 — Feature Selection.
Then Topic 3 (Dimensionality) and Topic 4 (Data Splits & Evaluation).

**Figure system:** React SVG + D3 + Zustand via FigureCanvas.
p5.js has been fully removed. All new figures use FigureCanvas.

**Playground standard:** All playgrounds must include v3.3 fields —
context, interpretations, scenarioLabel/tooltip on every parameter.
Domain 1 playgrounds do not have these fields and are legacy.
All Domain 2 onwards must be fully v3.3 compliant.

**Documentation rule (added March 2026):**
Every prompt that adds content, builds components, or changes
platform behaviour must end with updates to:
- PROJECT_STATUS.md (content status, known issues, routes)
- SeeingML-Content-Data-Model-v3_2.md (schema changes, new interfaces)
- /src/pages/changelog.astro (user-facing changelog entry)
Never commit without updating all three.
