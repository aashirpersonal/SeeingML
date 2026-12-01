// Derived from SeeingML-Content-Data-Model-v3.2.md
// All fields are readonly. All types are exported.

// ─── Primitive unions ────────────────────────────────────────────────────────

export type ContentStatus = 'draft' | 'review' | 'published' | 'archived';
export type Difficulty = 'foundational' | 'intermediate' | 'advanced';
export type BloomLevel = 'remember' | 'understand' | 'apply' | 'analyse' | 'evaluate' | 'create';
export type SectionType = 'narrative' | 'intuition' | 'playground' | 'reflection' | 'checkpoint';

// Section 8 — all 16 playground types (closed set)
export type PlaygroundType =
  | 'function-2d'
  | 'scatter-boundary'
  | 'gradient-descent'
  | 'network-forward'
  | 'backpropagation'
  | 'attention-heatmap'
  | 'vector-space-3d'
  | 'conv-filter'
  | 'algorithm-stepper'
  | 'probability-sampler'
  | 'rl-environment'
  | 'matrix-transform'
  | 'sequence-generator'
  | 'node-graph-pipeline'
  | 'dendrogram-explorer'
  | 'residual-network-flow';

// Section 17 — computation engines
export type ComputationEngine =
  | 'browser-math'
  | 'transformers-js'
  | 'umap-wasm'
  | 'simulation';

// Section 10 — generator keys (typed registry, shared with lib/generators/registry.ts)
export type GeneratorKey =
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
  | 'musicFeatureDataset'
  | 'patientDataset';

// Section 11 — layer types
export type LayerType =
  | 'scatter'
  | 'line'
  | 'heatmap'
  | 'surface-3d'
  | 'point-cloud-3d'
  | 'network-graph'
  | 'grid-tiles'
  | 'vector-arrows'
  | 'contour'
  | 'annotation-pins';

// Section 9 — parameter types
export type ParameterType =
  | 'slider'
  | 'toggle'
  | 'select'
  | 'text-input'
  | 'point-drag'
  | 'number-input';

// Section 10 — data source types
export type DataSourceType = 'static-json' | 'inline' | 'generated' | 'user-input';

// ─── SEO (section 16) ────────────────────────────────────────────────────────

export interface SEOMetadata {
  readonly title: string;
  readonly description: string;
  readonly keywords: readonly string[];
  readonly canonicalUrl: string;
  readonly ogTitle: string;
  readonly ogDescription: string;
  readonly ogImage: string;
  readonly twitterCard: 'summary' | 'summary_large_image';
  readonly twitterTitle: string;
  readonly twitterDescription: string;
  readonly twitterImage: string;
  readonly jsonLdTypes: ReadonlyArray<'Course' | 'LearningResource' | 'TechArticle' | 'BreadcrumbList' | 'FAQPage'>;
  readonly noIndex: boolean;
}

// ─── Section 2 — Domain ──────────────────────────────────────────────────────

export interface Domain {
  readonly id: string;
  readonly slug: string;
  readonly title: string;
  readonly shortTitle: string;
  readonly tagline: string;
  readonly description: string;
  readonly outcome?: string;
  readonly category?: 'path' | 'toolkit';
  readonly flagshipHref?: string;
  readonly overviewMdx: string;
  readonly icon: string;
  readonly color: string;
  readonly order: number;
  readonly topics: readonly string[];
  readonly prerequisiteDomains: readonly string[];
  readonly seo: SEOMetadata;
  readonly status: ContentStatus;
  readonly publishedAt: string;
  readonly updatedAt: string;
}

// ─── Section 3 — Topic ───────────────────────────────────────────────────────

export interface Prerequisite {
  readonly topicId: string;
  readonly reason: string;
  readonly essential: boolean;
}

export interface Resource {
  readonly title: string;
  readonly type: 'article' | 'paper' | 'video' | 'book' | 'course';
  readonly url: string;
  readonly description: string;
  readonly free: boolean;
}

export interface Topic {
  readonly id: string;
  readonly domainId: string;
  readonly slug: string;
  readonly title: string;
  readonly shortTitle: string;
  readonly tagline: string;
  readonly description: string;
  readonly overviewMdx: string;
  readonly glossaryTerms: readonly string[];
  readonly chapters: readonly string[];
  readonly order: number;
  readonly estimatedMinutes: number;
  readonly difficulty: Difficulty;
  readonly prerequisites: readonly Prerequisite[];
  readonly relatedTopics: readonly string[];
  readonly furtherReading: readonly Resource[];
  readonly seo: SEOMetadata;
  readonly status: ContentStatus;
  readonly publishedAt: string;
  readonly updatedAt: string;
}

// ─── Section 4 — Chapter ─────────────────────────────────────────────────────

export interface LearningObjective {
  readonly id: string;
  readonly bloom: BloomLevel;
  readonly text: string;
}

export interface FAQItem {
  readonly question: string;
  readonly answer: string;
}

export interface ChapterSection {
  readonly id: string;
  readonly type: SectionType;
  readonly order: number;
  readonly estimatedMinutes: number;
  readonly contentPath: string;
  readonly title: string;
}

export interface Chapter {
  readonly id: string;
  readonly topicId: string;
  readonly domainId: string;
  readonly slug: string;
  readonly title: string;
  readonly shortTitle: string;
  readonly tagline: string;
  readonly overview: string;
  readonly realWorldHook: string;
  readonly layout?: 'classic' | 'visual-story';
  readonly isFlagship?: boolean;
  readonly is3D?: boolean;
  readonly wideStage?: boolean;
  readonly interactiveCount?: number;
  readonly learningObjectives: readonly LearningObjective[];
  readonly faq: readonly FAQItem[];
  readonly sections: readonly ChapterSection[];
  readonly order: number;
  readonly estimatedMinutes: number;
  readonly difficulty: Difficulty;
  readonly previousChapterId: string | null;
  readonly nextChapterId: string | null;
  readonly seo: SEOMetadata;
  readonly status: ContentStatus;
  readonly publishedAt: string;
  readonly updatedAt: string;
}

// ─── Section 9 — Parameters ──────────────────────────────────────────────────

export interface ParameterCondition {
  readonly param: string;
  readonly operator: '>' | '<' | '>=' | '<=' | '==' | '!=';
  readonly value?: number | string | boolean;
  readonly paramRef?: string;
  readonly divisibleBy?: number;
  readonly message: string;
}

export interface ParameterOption {
  readonly value: string;
  readonly label: string;
  readonly description?: string;
}

export interface Parameter {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly type: ParameterType;
  readonly default: number | string | boolean | object;
  readonly group: string;
  readonly min?: number;
  readonly max?: number;
  readonly step?: number;
  readonly displayFormat?: string;
  readonly options?: readonly ParameterOption[];
  readonly affects: string;
  readonly pedagogicalWeight: 'core' | 'secondary';
  readonly validWhen?: readonly ParameterCondition[];

  // NEW v3.3 — Conditional visibility (AND logic). Control not rendered until all conditions met.
  // Uses ParameterCondition structure. Different from validWhen: controls render, not validity.
  readonly showWhen?: readonly ParameterCondition[];

  // NEW v3.3 — Optional for Domain 1 backwards compatibility; required in v3.3+ content.
  // What this parameter means in this chapter's real-world scenario.
  // This is the primary visible label on the control.
  readonly scenarioLabel?: string;

  // NEW v3.3 — Optional for Domain 1 backwards compatibility; required in v3.3+ content.
  // 2–3 sentences: (1) what it is, (2) what increasing does, (3) what decreasing does.
  readonly tooltip?: string;

  // NEW v3.3 — Display unit shown after value. e.g. "applicants" or "%"
  readonly unit?: string;
}

export interface ParameterGroup {
  readonly id: string;
  readonly label: string;
  readonly collapsible: boolean;
  readonly defaultExpanded: boolean;
}

// ─── Section 10 — DataSource ─────────────────────────────────────────────────

export interface DataSource {
  readonly type: DataSourceType;
  readonly path?: string;
  readonly inlineData?: unknown;
  readonly generatorKey?: GeneratorKey;
  readonly inputPrompt?: string;
  readonly expectedShape?: {
    readonly embeddingDim?: number;
    readonly pointCount?: number;
    readonly coordinateRange?: readonly [number, number];
  };
}

// ─── Section 11 — VisualizationLayer ─────────────────────────────────────────

export interface VisualizationLayer {
  readonly id: string;
  readonly layerType: LayerType;
  readonly config: Readonly<Record<string, unknown>>;
  readonly zIndex: number;
  readonly visible: boolean;
  readonly toggleable: boolean;
  readonly label?: string;
  readonly coordinateSpace?: {
    readonly xMin: number;
    readonly xMax: number;
    readonly yMin?: number;
    readonly yMax?: number;
  };
  readonly a11yDescription: string;
}

// ─── Section 12 — Insight ────────────────────────────────────────────────────

export interface Insight {
  readonly id: string;
  readonly trigger: string;
  readonly observation: string;
  readonly explanation: string;
}

// ─── NEW v3.3 — PlaygroundContext ────────────────────────────────────────────

export interface PlaygroundContext {
  // The real-world story this playground is set in.
  readonly scenario: string;
  // What each visual element represents in plain English.
  readonly elementMeaning: string;
  readonly axes?: {
    readonly x: string;
    readonly y?: string;
    readonly z?: string;
  };
  // What the default configuration represents — shown before any interaction.
  readonly defaultStateDescription: string;
  // One priming observation to make before touching anything.
  readonly whatToNotice: string;
}

// ─── NEW v3.3 — Interpretation ───────────────────────────────────────────────

export interface InterpretationCondition {
  readonly param: string;
  readonly operator: '>' | '<' | '>=' | '<=' | '==' | '!=';
  readonly value: number | string | boolean;
}

export interface Interpretation {
  readonly id: string;
  // Empty array = default interpretation, shown on load and when no conditions match.
  // Every playground must have exactly one interpretation with an empty conditions array.
  readonly conditions: readonly InterpretationCondition[];
  readonly headline: string;
  // 2–4 sentences. Plain English. States what this parameter state means directly.
  readonly body: string;
  // What this state means for any algorithm that will learn from this data.
  readonly implication?: string;
  // Forward thread to a later concept.
  readonly leadsTo?: string;
}

// ─── NEW v3.3 — RevealStep, ComparisonMode ───────────────────────────────────

export interface RevealStep {
  readonly id: string;
  readonly order: number;
  readonly label: string;
  readonly narration: string;
  readonly visibleLayers: readonly string[];
}

export interface ComparisonMode {
  readonly leftLabel: string;
  readonly rightLabel: string;
  readonly syncParameters: boolean;
}

// ─── Section 7 — PlaygroundContent ───────────────────────────────────────────

export interface PlaygroundContent {
  readonly playgroundSchemaVersion: number;
  readonly id: string;
  readonly chapterId: string;
  readonly type: 'playground';
  readonly order: number;
  readonly estimatedMinutes: number;
  readonly playgroundType: PlaygroundType;
  readonly title: string;
  readonly subtitle: string;
  readonly computationEngine: ComputationEngine;
  readonly parameters: readonly Parameter[];
  readonly parameterGroups: readonly ParameterGroup[];
  readonly dataSource: DataSource;
  readonly dataBudgetKB?: number;
  readonly randomSeed?: number;
  readonly visualizationLayers: readonly VisualizationLayer[];
  readonly insights: readonly Insight[];
  readonly initialState: Readonly<Record<string, unknown>>;
  readonly resetBehavior: 'full-reset' | 'keep-parameters';
  readonly fallbackMode: 'static-image' | 'reduced-sim' | 'text-only';
  readonly fallbackAssetPath?: string;
  readonly fallbackMdxPath?: string;
  readonly noscriptFallback: string;
  readonly a11yDescription: string;

  // NEW v3.3 — Optional for Domain 1 backwards compat; required in v3.3+ content.
  // Grounds the learner in the real-world scenario before any interaction.
  readonly context?: PlaygroundContext;

  // NEW v3.3 — Optional for Domain 1 backwards compat; required in v3.3+ content (min 3).
  // Always-visible reactive panel. One interpretation with empty conditions = default/fallback.
  readonly interpretations?: readonly Interpretation[];

  // NEW v3.3 — Optional. Staged revelation for concepts requiring sequential disclosure.
  readonly revealSequence?: readonly RevealStep[];

  // NEW v3.3 — Optional. Side-by-side before/after comparison.
  readonly comparisonMode?: ComparisonMode;

  // NEW v3.3 — Optional. Glossary terms surfaced by playground interaction itself.
  readonly glossaryBridge?: readonly string[];

  // Optional. When true, ProbabilitySamplerPlayground renders live mean, median,
  // and ±1 SD overlay lines on the canvas.
  readonly showStatisticsOverlay?: boolean;
}

// ─── Section 14 — Checkpoint ─────────────────────────────────────────────────

export interface MultipleChoiceQuestion {
  readonly id: string;
  readonly type: 'multiple-choice';
  readonly question: string;
  readonly options: readonly string[];
  readonly correct: number;
  readonly explanation: string;
  readonly linkedObjective: string;
}

export interface TrueOrFalseQuestion {
  readonly id: string;
  readonly type: 'true-or-false';
  readonly statement: string;
  readonly correct: boolean;
  readonly explanation: string;
  readonly linkedObjective: string;
}

export interface OrderingQuestion {
  readonly id: string;
  readonly type: 'ordering';
  readonly question: string;
  readonly items: readonly string[];
  readonly correctOrder: readonly number[];
  readonly explanation: string;
  readonly linkedObjective: string;
}

export type CheckpointQuestion =
  | MultipleChoiceQuestion
  | TrueOrFalseQuestion
  | OrderingQuestion;

export interface CheckpointContent {
  readonly id: string;
  readonly chapterId: string;
  readonly type: 'checkpoint';
  readonly order: number;
  readonly estimatedMinutes: number;
  readonly title: string;
  readonly instructions: string;
  readonly questions: readonly CheckpointQuestion[];
}

// ─── Section 15 — Glossary ───────────────────────────────────────────────────

export interface GlossaryTerm {
  readonly id: string;
  readonly term: string;
  readonly definition: string;
  readonly formalDefinition?: string;
  readonly primaryDomain: string;
  readonly relatedTerms: readonly string[];
  readonly introducedIn: string;
}
