/**
 * Pure TypeScript Prompt Caching Simulation Engine.
 * Zero React/DOM imports; deterministic rounded math for exact SSR/hydration parity.
 *
 * Models 2026 LLM API prefix-caching mechanics across Anthropic Claude (5-min & 1-hr TTL),
 * OpenAI Automatic Prefix Caching, Google Gemini Context Caching, and AWS Bedrock Claude.
 */

export type PromptBlockKind =
  | 'system'
  | 'tools'
  | 'context-docs'
  | 'dynamic-meta'
  | 'history'
  | 'user-query';

export type ProviderId =
  | 'anthropic-5m'
  | 'anthropic-1h'
  | 'openai-auto'
  | 'gemini-implicit'
  | 'bedrock-claude';

export type CachePresetId =
  | 'timestamp-top'
  | 'edit-system'
  | 'add-tool'
  | 'optimal-static-first';

export type TtlStrategyId = 'anthropic-5m' | 'anthropic-1h' | 'openai-auto' | 'no-cache';

export type TtlPresetId =
  | 'coding-agent'
  | 'active-chat'
  | 'slow-review'
  | 'one-shot-batch';

export interface PromptBlock {
  readonly id: string;
  readonly kind: PromptBlockKind;
  readonly label: string;
  readonly shortLabel: string;
  readonly sampleText: string;
  readonly tokens: number;
  readonly isDynamic: boolean;
  readonly dynamicReason?: string;
  readonly hasBreakpoint?: boolean;
}

export interface ProviderProfile {
  readonly id: ProviderId;
  readonly name: string;
  readonly shortName: string;
  readonly modelExample: string;
  readonly baseInputPerMTok: number;
  readonly outputPerMTok: number;
  readonly cacheWriteMultiplier: number;
  readonly cacheReadMultiplier: number;
  readonly readDiscountPct: number;
  readonly ttlMinutes: number;
  readonly ttlLabel: string;
  readonly minCacheTokens: number;
  readonly explicitBreakpoints: boolean;
  readonly maxBreakpoints: number;
  readonly summary: string;
}

export type BlockCacheStatus =
  | 'hit'
  | 'unmarked-static'
  | 'below-threshold'
  | 'poison-breaker'
  | 'miss-cascade'
  | 'dynamic-tail';

export interface EvaluatedPromptBlock {
  readonly block: PromptBlock;
  readonly index: number;
  readonly status: BlockCacheStatus;
  readonly startToken: number;
  readonly endToken: number;
  readonly statusLabel: string;
}

export interface PrefixCacheEvaluation {
  readonly provider: ProviderProfile;
  readonly evaluatedBlocks: readonly EvaluatedPromptBlock[];
  readonly totalInputTokens: number;
  readonly totalStaticTokens: number;
  readonly cachedReadTokens: number;
  readonly cacheWriteTokens: number;
  readonly uncachedInputTokens: number;
  readonly wastedStaticTokens: number;
  readonly outputTokens: number;
  readonly turns: number;
  readonly sessionsPerDay: number;
  readonly breakIndex: number;
  readonly poisonCulprit: PromptBlock | null;
  readonly isPoisonedLayout: boolean;
  readonly activeBreakpointCount: number;
  readonly missingBreakpoint: boolean;
  readonly belowMinThreshold: boolean;
  readonly cachedPrefixPct: number;
  /** Per-warm-hit-turn input cost comparison (shows the raw hit discount clearly). */
  readonly hitTurnBaselineInputUsd: number;
  readonly hitTurnCachedInputUsd: number;
  readonly hitTurnInputSavingsPct: number;
  /** Full multi-turn session input cost comparison (includes Turn 1 write surcharge). */
  readonly baselineInputCostUsd: number;
  readonly cachedInputCostUsd: number;
  readonly inputSavingsPct: number;
  /** Full multi-turn session total cost (input + output). */
  readonly baselineCostUsd: number;
  readonly cachedCostUsd: number;
  readonly savingsPct: number;
  /** Monthly input cost projection at sessionsPerDay * 30. */
  readonly monthlyBaselineInputUsd: number;
  readonly monthlyCachedInputUsd: number;
  readonly monthlyInputSavingsUsd: number;
  /** Time-To-First-Token (TTFT) latency model on warm hit turns. */
  readonly baselineTtftSec: number;
  readonly cachedTtftSec: number;
  readonly speedupFactor: number;
  readonly coachMessage: string;
}

export interface CachePresetDefinition {
  readonly id: CachePresetId;
  readonly label: string;
  readonly shortLabel: string;
  readonly description: string;
  readonly blocks: readonly PromptBlock[];
}

export interface TtlTurnPoint {
  readonly turn: number;
  readonly elapsedMin: number;
  readonly status: 'WRITE' | 'HIT' | 'EXPIRED_REWRITE' | 'UNCACHED';
  readonly turnCostUsd: number;
  readonly baselineTurnCostUsd: number;
  readonly cumulativeCostUsd: number;
  readonly cumulativeBaselineUsd: number;
  readonly ttlRemainingBeforeTurnMin: number;
}

export interface TtlSimulationResult {
  readonly strategy: TtlStrategyId;
  readonly strategyLabel: string;
  readonly ttlMinutes: number;
  readonly turns: number;
  readonly gapMinutesBetweenTurns: number;
  readonly cachedPrefixTokens: number;
  readonly uncachedTailTokens: number;
  readonly sessionsPerDay: number;
  readonly points: readonly TtlTurnPoint[];
  readonly totalCostUsd: number;
  readonly baselineTotalCostUsd: number;
  readonly netSavingsUsd: number;
  readonly savingsPct: number;
  readonly isLosingMoney: boolean;
  readonly breakEvenTurn: number | null;
  readonly writeCount: number;
  readonly hitCount: number;
  readonly expiredCount: number;
  readonly monthlyCachedUsd: number;
  readonly monthlyBaselineUsd: number;
  readonly monthlyDeltaUsd: number;
  readonly verdict: string;
}

export interface TtlPresetDefinition {
  readonly id: TtlPresetId;
  readonly label: string;
  readonly badge: string;
  readonly description: string;
  readonly turns: number;
  readonly gapMinutes: number;
  readonly strategy: TtlStrategyId;
}

export interface CausalTokenSpec {
  readonly index: number;
  readonly tokenNumber: number;
  readonly chip: string;
  readonly role: string;
  readonly snippet: string;
}

export type CausalCellState =
  | 'masked'
  | 'frozen'
  | 'mutated-origin'
  | 'direct-dependency'
  | 'cascade-invalidated';

export interface CausalMatrixCell {
  readonly row: number;
  readonly col: number;
  readonly state: CausalCellState;
}

export interface CausalDependencyResult {
  readonly mutatedIndex: number;
  readonly mutatedToken: CausalTokenSpec;
  readonly tokens: readonly CausalTokenSpec[];
  readonly cells: readonly CausalMatrixCell[];
  readonly reusedTokens: number;
  readonly invalidatedTokens: number;
  readonly reusedTokenPct: number;
  readonly reusedCausalCells: number;
  readonly totalCausalCells: number;
  readonly reusedAttentionPct: number;
  readonly explanation: string;
}

export interface PromptCacheUrlState {
  readonly provider?: ProviderId;
  readonly poison?: CachePresetId;
  readonly order?: readonly string[];
  readonly turns?: number;
}

// ─── Rounding helpers (exact SSR / browser parity) ────────────────────────────

function r1(n: number): number {
  return Number(n.toFixed(1));
}

function r2(n: number): number {
  return Number(n.toFixed(2));
}

function r4(n: number): number {
  return Number(n.toFixed(4));
}

function r5(n: number): number {
  return Number(n.toFixed(5));
}

// ─── Provider Profiles (Illustrative 2026 API pricing ratios) ─────────────────

export const PROVIDER_PROFILES: Record<ProviderId, ProviderProfile> = {
  'anthropic-5m': {
    id: 'anthropic-5m',
    name: 'Anthropic Claude (5-min TTL)',
    shortName: 'Claude 5m',
    modelExample: 'Claude Sonnet-class ($3 / 1M input)',
    baseInputPerMTok: 3.0,
    outputPerMTok: 15.0,
    cacheWriteMultiplier: 1.25,
    cacheReadMultiplier: 0.1,
    readDiscountPct: 90,
    ttlMinutes: 5,
    ttlLabel: '5 min (sliding)',
    minCacheTokens: 1024,
    explicitBreakpoints: true,
    maxBreakpoints: 4,
    summary:
      '1.25x cache write, 0.10x cache read (90% off), 5-min ephemeral TTL refreshed on every hit, up to 4 explicit cache_control breakpoints, 1,024-token min.',
  },
  'anthropic-1h': {
    id: 'anthropic-1h',
    name: 'Anthropic Claude (1-hr TTL)',
    shortName: 'Claude 1h',
    modelExample: 'Claude Sonnet-class ($3 / 1M input)',
    baseInputPerMTok: 3.0,
    outputPerMTok: 15.0,
    cacheWriteMultiplier: 2.0,
    cacheReadMultiplier: 0.1,
    readDiscountPct: 90,
    ttlMinutes: 60,
    ttlLabel: '1 hour (sliding)',
    minCacheTokens: 1024,
    explicitBreakpoints: true,
    maxBreakpoints: 4,
    summary:
      '2.0x extended write surcharge, 0.10x cache read (90% off), 1-hour TTL ideal for slow human review loops or agents waiting on long tool calls.',
  },
  'openai-auto': {
    id: 'openai-auto',
    name: 'OpenAI Automatic Prefix',
    shortName: 'OpenAI Auto',
    modelExample: 'GPT-4.1 / GPT-4o-class ($2.50 / 1M input)',
    baseInputPerMTok: 2.5,
    outputPerMTok: 10.0,
    cacheWriteMultiplier: 1.0,
    cacheReadMultiplier: 0.25,
    readDiscountPct: 75,
    ttlMinutes: 8,
    ttlLabel: '~5 to 10 min',
    minCacheTokens: 1024,
    explicitBreakpoints: false,
    maxBreakpoints: 0,
    summary:
      'Zero write surcharge (1.0x), 50% to 75% off cached reads (0.25x shown), automatic prefix matching above 1,024 tokens with ~5 to 10 min sliding inactivity TTL.',
  },
  'gemini-implicit': {
    id: 'gemini-implicit',
    name: 'Google Gemini Context Cache',
    shortName: 'Gemini Cache',
    modelExample: 'Gemini Pro-class ($1.25 / 1M input)',
    baseInputPerMTok: 1.25,
    outputPerMTok: 10.0,
    cacheWriteMultiplier: 1.0,
    cacheReadMultiplier: 0.25,
    readDiscountPct: 75,
    ttlMinutes: 10,
    ttlLabel: 'Auto or explicit TTL',
    minCacheTokens: 2048,
    explicitBreakpoints: false,
    maxBreakpoints: 0,
    summary:
      'Automatic implicit caching with zero write surcharge (or explicit storage TTL), 0.25x cached reads (75% off), 1,024 to 2,048 token min prefix.',
  },
  'bedrock-claude': {
    id: 'bedrock-claude',
    name: 'AWS Bedrock (Claude Cache)',
    shortName: 'AWS Bedrock',
    modelExample: 'Claude on Bedrock ($3 / 1M input)',
    baseInputPerMTok: 3.0,
    outputPerMTok: 15.0,
    cacheWriteMultiplier: 1.25,
    cacheReadMultiplier: 0.1,
    readDiscountPct: 90,
    ttlMinutes: 5,
    ttlLabel: '5 min (sliding)',
    minCacheTokens: 1024,
    explicitBreakpoints: true,
    maxBreakpoints: 4,
    summary:
      'Explicit cachePoint checkpoints on AWS Bedrock using the same 1.25x write, 0.10x read (90% off), and 5-min TTL prefix model.',
  },
};

export const PROVIDER_LIST: readonly ProviderProfile[] = [
  PROVIDER_PROFILES['anthropic-5m'],
  PROVIDER_PROFILES['anthropic-1h'],
  PROVIDER_PROFILES['openai-auto'],
  PROVIDER_PROFILES['gemini-implicit'],
  PROVIDER_PROFILES['bedrock-claude'],
];

// ─── Base Prompt Blocks (~19,290 tokens total; 17.6K core static + 1.4K prior history) ──

const BASE_BLOCKS: Record<string, PromptBlock> = {
  'dynamic-meta': {
    id: 'dynamic-meta',
    kind: 'dynamic-meta',
    label: 'Dynamic: Current Time 14:22:09',
    shortLabel: 'Time 14:22:09',
    sampleText: 'timestamp="2026-12-06T14:22:09Z" req_id="8f2a"',
    tokens: 40,
    isDynamic: true,
    dynamicReason: 'Changes every single second on every request',
    hasBreakpoint: false,
  },
  system: {
    id: 'system',
    kind: 'system',
    label: 'System Rules',
    shortLabel: 'System Rules',
    sampleText: 'You are a Senior Code Review Agent. Follow security & style rules...',
    tokens: 3200,
    isDynamic: false,
    hasBreakpoint: false,
  },
  tools: {
    id: 'tools',
    kind: 'tools',
    label: 'Tool Schemas',
    shortLabel: 'Tool Schemas',
    sampleText: '14 JSON schemas: search_repo, read_file, run_tests, git_diff...',
    tokens: 2400,
    isDynamic: false,
    hasBreakpoint: false,
  },
  'context-docs': {
    id: 'context-docs',
    kind: 'context-docs',
    label: 'Codebase Docs',
    shortLabel: 'Codebase Docs',
    sampleText: 'Architecture guide, API specs, database schema, style conventions...',
    tokens: 12000,
    isDynamic: false,
    hasBreakpoint: true,
  },
  history: {
    id: 'history',
    kind: 'history',
    label: 'Prior Chat History',
    shortLabel: 'Chat History',
    sampleText: 'Turns 1 to 5 frozen prefix (append-only previous turns)',
    tokens: 1400,
    isDynamic: false,
    hasBreakpoint: true,
  },
  'user-query': {
    id: 'user-query',
    kind: 'user-query',
    label: 'User Question',
    shortLabel: 'User Question',
    sampleText: '"Why does the payment retry worker fail on timeout?"',
    tokens: 250,
    isDynamic: true,
    dynamicReason: 'Brand-new user prompt on the current turn',
    hasBreakpoint: false,
  },
};

export const VALID_BLOCK_IDS: readonly string[] = Object.keys(BASE_BLOCKS);

export function createPresetBlocks(preset: CachePresetId): PromptBlock[] {
  switch (preset) {
    case 'timestamp-top':
      return [
        { ...BASE_BLOCKS['dynamic-meta'] },
        { ...BASE_BLOCKS.system },
        { ...BASE_BLOCKS.tools },
        { ...BASE_BLOCKS['context-docs'] },
        { ...BASE_BLOCKS.history },
        { ...BASE_BLOCKS['user-query'] },
      ];

    case 'edit-system':
      return [
        {
          ...BASE_BLOCKS.system,
          label: 'System Rules (1 Word Edited)',
          shortLabel: 'System (Edited)',
          sampleText: 'You are a Senior Code Review Agent. Be extra concise... [changed!]',
          isDynamic: true,
          dynamicReason: '1 word changed in System Rules breaks every block below it',
        },
        { ...BASE_BLOCKS.tools },
        { ...BASE_BLOCKS['context-docs'] },
        { ...BASE_BLOCKS.history },
        { ...BASE_BLOCKS['user-query'] },
        { ...BASE_BLOCKS['dynamic-meta'] },
      ];

    case 'add-tool':
      return [
        { ...BASE_BLOCKS.system, hasBreakpoint: true },
        {
          ...BASE_BLOCKS.tools,
          label: 'Tool Schemas (+1 New Tool)',
          shortLabel: 'Tools (+1 New)',
          sampleText: '15 JSON schemas: added deploy_preview mid-session! [changed!]',
          tokens: 2580,
          isDynamic: true,
          dynamicReason: 'Adding or sorting 1 tool mid-session breaks Docs & History below',
        },
        { ...BASE_BLOCKS['context-docs'] },
        { ...BASE_BLOCKS.history },
        { ...BASE_BLOCKS['user-query'] },
        { ...BASE_BLOCKS['dynamic-meta'] },
      ];

    case 'optimal-static-first':
      return [
        { ...BASE_BLOCKS.system },
        { ...BASE_BLOCKS.tools },
        { ...BASE_BLOCKS['context-docs'] },
        { ...BASE_BLOCKS.history },
        { ...BASE_BLOCKS['user-query'] },
        { ...BASE_BLOCKS['dynamic-meta'] },
      ];
  }
}

export const CACHE_PRESETS: readonly CachePresetDefinition[] = [
  {
    id: 'timestamp-top',
    label: 'Timestamp at Top (Classic Bug)',
    shortLabel: 'Timestamp at Top',
    description: 'A tiny 40-token clock sits at Block 1 and poisons all 19K static tokens beneath it.',
    blocks: createPresetBlocks('timestamp-top'),
  },
  {
    id: 'edit-system',
    label: 'Edit 1 Word in System Prompt',
    shortLabel: 'Edit 1 Word in System',
    description: 'Injecting a user name or A/B flag into Block 1 invalidates the entire stack.',
    blocks: createPresetBlocks('edit-system'),
  },
  {
    id: 'add-tool',
    label: 'Add 1 Tool Mid-Session',
    shortLabel: 'Add 1 Tool Mid-Session',
    description: 'System Rules survive, yet adding 1 dynamic tool wipes out 13.4K of Docs and History below.',
    blocks: createPresetBlocks('add-tool'),
  },
  {
    id: 'optimal-static-first',
    label: 'Clean Static-First Layout (Optimal)',
    shortLabel: 'Static-First (Optimal)',
    description: 'Every unchanging block sits at the top; dynamic time and user query stay safely at the bottom.',
    blocks: createPresetBlocks('optimal-static-first'),
  },
];

// ─── Core Prefix Scanner & Cost / TTFT Evaluator ──────────────────────────────

const BASE_NETWORK_LATENCY_SEC = 0.16;
const UNCACHED_PREFILL_TOK_PER_SEC = 5200;
const CACHED_KV_LOAD_TOK_PER_SEC = 72000;

export function evaluatePrefixCache(
  blocks: readonly PromptBlock[],
  providerId: ProviderId,
  turns = 8,
  sessionsPerDay = 500,
  outputTokensPerTurn = 350,
): PrefixCacheEvaluation {
  const provider = PROVIDER_PROFILES[providerId];
  const clampedTurns = Math.max(1, Math.min(20, Math.round(turns)));
  const clampedSessions = Math.max(10, Math.min(50000, Math.round(sessionsPerDay)));

  const totalInputTokens = blocks.reduce((acc, b) => acc + b.tokens, 0);
  const totalStaticTokens = blocks.reduce((acc, b) => acc + (b.isDynamic ? 0 : b.tokens), 0);

  // 1. Find the very first dynamic/mutated block scanning from Token 0.
  const breakIndex = blocks.findIndex((b) => b.isDynamic);
  const matchingPrefixEnd = breakIndex === -1 ? blocks.length : breakIndex;

  // Check if any static blocks exist AFTER the first dynamic block (a poisoned prefix layout!).
  let wastedStaticTokens = 0;
  if (breakIndex !== -1) {
    for (let i = breakIndex + 1; i < blocks.length; i++) {
      if (!blocks[i].isDynamic) {
        wastedStaticTokens += blocks[i].tokens;
      }
    }
  }
  const isPoisonedLayout = wastedStaticTokens > 0;
  const poisonCulprit = isPoisonedLayout && breakIndex !== -1 ? blocks[breakIndex] : null;

  // 2. Determine which static prefix blocks actually get cached under this provider's rules.
  let activeBreakpointCount = 0;
  for (const b of blocks) {
    if (b.hasBreakpoint) activeBreakpointCount++;
  }

  let effectiveCacheEnd = 0; // exclusive index of cached blocks
  let missingBreakpoint = false;
  let belowMinThreshold = false;

  if (matchingPrefixEnd > 0) {
    if (provider.explicitBreakpoints) {
      let lastBp = -1;
      for (let i = 0; i < matchingPrefixEnd; i++) {
        if (blocks[i].hasBreakpoint) lastBp = i;
      }
      if (lastBp === -1) {
        missingBreakpoint = true;
        effectiveCacheEnd = 0;
      } else {
        let candidateTokens = 0;
        for (let i = 0; i <= lastBp; i++) candidateTokens += blocks[i].tokens;
        if (candidateTokens < provider.minCacheTokens) {
          belowMinThreshold = true;
          effectiveCacheEnd = 0;
        } else {
          effectiveCacheEnd = lastBp + 1;
        }
      }
    } else {
      // Automatic prefix caching (OpenAI / Gemini)
      let candidateTokens = 0;
      for (let i = 0; i < matchingPrefixEnd; i++) candidateTokens += blocks[i].tokens;
      if (candidateTokens < provider.minCacheTokens) {
        belowMinThreshold = true;
        effectiveCacheEnd = 0;
      } else {
        effectiveCacheEnd = matchingPrefixEnd;
      }
    }
  }

  // 3. Label every block with its exact token range and visual status.
  let cursor = 0;
  let cachedReadTokens = 0;
  const evaluatedBlocks: EvaluatedPromptBlock[] = blocks.map((block, index) => {
    const startToken = cursor;
    const endToken = cursor + block.tokens;
    cursor = endToken;

    let status: BlockCacheStatus;
    let statusLabel: string;

    if (index < effectiveCacheEnd) {
      status = 'hit';
      statusLabel = `CACHE HIT · ${provider.readDiscountPct}% OFF`;
      cachedReadTokens += block.tokens;
    } else if (index < matchingPrefixEnd) {
      if (belowMinThreshold) {
        status = 'below-threshold';
        statusLabel = `< ${provider.minCacheTokens.toLocaleString()} TOK MIN`;
      } else {
        status = 'unmarked-static';
        statusLabel = provider.explicitBreakpoints
          ? 'STATIC · ADD BREAKPOINT'
          : 'UNCACHED STATIC';
      }
    } else if (isPoisonedLayout && index === breakIndex) {
      status = 'poison-breaker';
      statusLabel = `PREFIX BROKEN AT BLOCK ${index + 1}`;
    } else if (isPoisonedLayout && !block.isDynamic) {
      status = 'miss-cascade';
      statusLabel = 'CACHE MISS · RECOMPUTED';
    } else {
      status = 'dynamic-tail';
      statusLabel = 'DYNAMIC TAIL · NORMAL RATE';
    }

    return {
      block,
      index,
      status,
      startToken,
      endToken,
      statusLabel,
    };
  });

  const cacheWriteTokens = cachedReadTokens;
  const uncachedInputTokens = Math.max(0, totalInputTokens - cachedReadTokens);
  const cachedPrefixPct =
    totalInputTokens > 0 ? r1((cachedReadTokens / totalInputTokens) * 100) : 0;

  // 4. Exact USD cost math (per hit turn, full session, and monthly at scale)
  const perTokUsd = provider.baseInputPerMTok / 1_000_000;
  const outputPerTurnUsd = (outputTokensPerTurn * provider.outputPerMTok) / 1_000_000;

  const hitTurnBaselineInputUsd = r5(totalInputTokens * perTokUsd);
  const hitTurnCachedInputUsd = r5(
    (cachedReadTokens * provider.cacheReadMultiplier + uncachedInputTokens) * perTokUsd,
  );
  const hitTurnInputSavingsPct =
    hitTurnBaselineInputUsd > 0
      ? r1(((hitTurnBaselineInputUsd - hitTurnCachedInputUsd) / hitTurnBaselineInputUsd) * 100)
      : 0;

  const turn1WriteInputUsd =
    (cacheWriteTokens * provider.cacheWriteMultiplier + uncachedInputTokens) * perTokUsd;
  const warmTurnsInputUsd =
    Math.max(0, clampedTurns - 1) *
    (cachedReadTokens * provider.cacheReadMultiplier + uncachedInputTokens) *
    perTokUsd;

  const baselineInputCostUsd = r4(clampedTurns * totalInputTokens * perTokUsd);
  const cachedInputCostUsd = r4(turn1WriteInputUsd + warmTurnsInputUsd);
  const inputSavingsPct =
    baselineInputCostUsd > 0
      ? r1(((baselineInputCostUsd - cachedInputCostUsd) / baselineInputCostUsd) * 100)
      : 0;

  const baselineCostUsd = r4(baselineInputCostUsd + clampedTurns * outputPerTurnUsd);
  const cachedCostUsd = r4(cachedInputCostUsd + clampedTurns * outputPerTurnUsd);
  const savingsPct =
    baselineCostUsd > 0 ? r1(((baselineCostUsd - cachedCostUsd) / baselineCostUsd) * 100) : 0;

  const monthlyBaselineInputUsd = r2(baselineInputCostUsd * clampedSessions * 30);
  const monthlyCachedInputUsd = r2(cachedInputCostUsd * clampedSessions * 30);
  const monthlyInputSavingsUsd = r2(monthlyBaselineInputUsd - monthlyCachedInputUsd);

  // 5. Realistic Time-To-First-Token (TTFT) latency model on warm hit turns
  const baselineTtftSec = r2(
    BASE_NETWORK_LATENCY_SEC + totalInputTokens / UNCACHED_PREFILL_TOK_PER_SEC,
  );
  const cachedTtftSec = r2(
    BASE_NETWORK_LATENCY_SEC +
      cachedReadTokens / CACHED_KV_LOAD_TOK_PER_SEC +
      uncachedInputTokens / UNCACHED_PREFILL_TOK_PER_SEC,
  );
  const speedupFactor = cachedTtftSec > 0 ? r1(baselineTtftSec / cachedTtftSec) : 1.0;

  // 6. Plain-English coach verdict (zero em dashes)
  const coachMessage = buildCoachMessage({
    provider,
    cachedReadTokens,
    wastedStaticTokens,
    isPoisonedLayout,
    poisonCulprit,
    breakIndex,
    missingBreakpoint,
    belowMinThreshold,
    hitTurnInputSavingsPct,
    inputSavingsPct,
    clampedTurns,
    speedupFactor,
    monthlyInputSavingsUsd,
  });

  return {
    provider,
    evaluatedBlocks,
    totalInputTokens,
    totalStaticTokens,
    cachedReadTokens,
    cacheWriteTokens,
    uncachedInputTokens,
    wastedStaticTokens,
    outputTokens: outputTokensPerTurn * clampedTurns,
    turns: clampedTurns,
    sessionsPerDay: clampedSessions,
    breakIndex,
    poisonCulprit,
    isPoisonedLayout,
    activeBreakpointCount,
    missingBreakpoint,
    belowMinThreshold,
    cachedPrefixPct,
    hitTurnBaselineInputUsd,
    hitTurnCachedInputUsd,
    hitTurnInputSavingsPct,
    baselineInputCostUsd,
    cachedInputCostUsd,
    inputSavingsPct,
    baselineCostUsd,
    cachedCostUsd,
    savingsPct,
    monthlyBaselineInputUsd,
    monthlyCachedInputUsd,
    monthlyInputSavingsUsd,
    baselineTtftSec,
    cachedTtftSec,
    speedupFactor,
    coachMessage,
  };
}

function buildCoachMessage(ctx: {
  provider: ProviderProfile;
  cachedReadTokens: number;
  wastedStaticTokens: number;
  isPoisonedLayout: boolean;
  poisonCulprit: PromptBlock | null;
  breakIndex: number;
  missingBreakpoint: boolean;
  belowMinThreshold: boolean;
  hitTurnInputSavingsPct: number;
  inputSavingsPct: number;
  clampedTurns: number;
  speedupFactor: number;
  monthlyInputSavingsUsd: number;
}): string {
  const {
    provider,
    cachedReadTokens,
    wastedStaticTokens,
    isPoisonedLayout,
    poisonCulprit,
    breakIndex,
    missingBreakpoint,
    belowMinThreshold,
    hitTurnInputSavingsPct,
    inputSavingsPct,
    clampedTurns,
    speedupFactor,
    monthlyInputSavingsUsd,
  } = ctx;

  if (isPoisonedLayout && poisonCulprit) {
    if (cachedReadTokens === 0) {
      return `Prefix broken at Block ${breakIndex + 1} (${poisonCulprit.shortLabel}): all ${(wastedStaticTokens / 1000).toFixed(1)}K static tokens below it miss the cache and recompute at 100% price. Move dynamic data to the bottom!`;
    }
    return `Partial hit (${(cachedReadTokens / 1000).toFixed(1)}K cached), yet Block ${breakIndex + 1} (${poisonCulprit.shortLabel}) still poisons ${(wastedStaticTokens / 1000).toFixed(1)}K static tokens beneath it. Push dynamic blocks below static context to unlock full savings.`;
  }

  if (missingBreakpoint && provider.explicitBreakpoints) {
    return `Clean static-first order, yet ${provider.shortName} requires at least one explicit cache_control breakpoint. Toggle a breakpoint on Codebase Docs or Chat History to activate the ${provider.readDiscountPct}% discount.`;
  }

  if (belowMinThreshold) {
    return `Static prefix is shorter than ${provider.shortName}'s ${provider.minCacheTokens.toLocaleString()}-token minimum cache threshold, so all tokens bill at normal input rates.`;
  }

  if (clampedTurns === 1 && provider.cacheWriteMultiplier > 1) {
    return `Single-turn warning: ${provider.shortName} charges a ${provider.cacheWriteMultiplier}x cache write fee on Turn 1 with zero follow-up reads, costing ${Math.abs(inputSavingsPct).toFixed(1)}% MORE than uncached.`;
  }

  if (cachedReadTokens > 0) {
    const monthlyText =
      monthlyInputSavingsUsd >= 1
        ? `saving $${Math.round(monthlyInputSavingsUsd).toLocaleString()}/mo at scale`
        : 'cutting session spend immediately';
    return `Cache Hit locked in! ${(cachedReadTokens / 1000).toFixed(1)}K static tokens read at ${provider.readDiscountPct}% off (${hitTurnInputSavingsPct.toFixed(0)}% cheaper warm turns, ${speedupFactor.toFixed(1)}x faster TTFT, ${monthlyText}).`;
  }

  return 'Place unchanging blocks (System Rules, Tool Schemas, Codebase Docs) at the top to create a reusable cached prefix.';
}

// ─── Multi-Turn TTL Timeline Simulator (Lab 3) ────────────────────────────────

export const TTL_PRESETS: readonly TtlPresetDefinition[] = [
  {
    id: 'coding-agent',
    label: 'Coding Agent (20s gaps)',
    badge: 'Huge Win',
    description: 'Rapid tool calls keep the 5-min cache hot on every turn.',
    turns: 10,
    gapMinutes: 0.33,
    strategy: 'anthropic-5m',
  },
  {
    id: 'active-chat',
    label: 'Active Chat (2m gaps)',
    badge: 'Strong Win',
    description: 'Steady back-and-forth refreshes the 5-min sliding TTL.',
    turns: 8,
    gapMinutes: 2.0,
    strategy: 'anthropic-5m',
  },
  {
    id: 'slow-review',
    label: 'Slow Human Review (7m gaps)',
    badge: '5m Cliff Trap!',
    description: '7-minute pauses expire a 5-min TTL on EVERY turn, forcing repeated 1.25x re-writes!',
    turns: 8,
    gapMinutes: 7.0,
    strategy: 'anthropic-5m',
  },
  {
    id: 'one-shot-batch',
    label: 'One-Shot Batch (1 turn)',
    badge: 'Loses Money!',
    description: 'Paying a 1.25x write surcharge for a single turn with zero follow-up reads.',
    turns: 1,
    gapMinutes: 1.0,
    strategy: 'anthropic-5m',
  },
];

export function simulateTtlTimeline(params: {
  strategy: TtlStrategyId;
  turns: number;
  gapMinutesBetweenTurns: number;
  cachedPrefixTokens?: number;
  uncachedTailTokens?: number;
  sessionsPerDay?: number;
}): TtlSimulationResult {
  const {
    strategy,
    turns,
    gapMinutesBetweenTurns,
    cachedPrefixTokens = 18000,
    uncachedTailTokens = 600,
    sessionsPerDay = 500,
  } = params;

  const clampedTurns = Math.max(1, Math.min(15, Math.round(turns)));
  const clampedGap = Math.max(0.25, Math.min(20, Number(gapMinutesBetweenTurns.toFixed(2))));
  const totalTok = cachedPrefixTokens + uncachedTailTokens;

  // Compare every strategy against the same Claude-class $3/1M baseline when no-cache or Anthropic,
  // or OpenAI's $2.50/1M baseline when OpenAI Auto is selected.
  const isNoCache = strategy === 'no-cache';
  const profile = isNoCache ? PROVIDER_PROFILES['anthropic-5m'] : PROVIDER_PROFILES[strategy];
  const strategyLabel = isNoCache ? 'No Caching Baseline' : profile.name;
  const ttlMinutes = isNoCache ? 0 : profile.ttlMinutes;
  const perTokUsd = profile.baseInputPerMTok / 1_000_000;
  const baselineTurnCostUsd = totalTok * perTokUsd;

  const points: TtlTurnPoint[] = [];
  let cumulativeCost = 0;
  let cumulativeBaseline = 0;
  let writeCount = 0;
  let hitCount = 0;
  let expiredCount = 0;
  let breakEvenTurn: number | null = null;

  for (let turn = 1; turn <= clampedTurns; turn++) {
    const elapsedMin = r2((turn - 1) * clampedGap);
    let status: TtlTurnPoint['status'];
    let turnCost = baselineTurnCostUsd;
    let ttlRemainingBeforeTurnMin = 0;

    if (isNoCache) {
      status = 'UNCACHED';
      turnCost = baselineTurnCostUsd;
    } else if (turn === 1) {
      status = 'WRITE';
      writeCount++;
      turnCost =
        (cachedPrefixTokens * profile.cacheWriteMultiplier + uncachedTailTokens) * perTokUsd;
      ttlRemainingBeforeTurnMin = ttlMinutes;
    } else {
      ttlRemainingBeforeTurnMin = r2(ttlMinutes - clampedGap);
      if (clampedGap <= ttlMinutes) {
        status = 'HIT';
        hitCount++;
        turnCost =
          (cachedPrefixTokens * profile.cacheReadMultiplier + uncachedTailTokens) * perTokUsd;
      } else {
        status = 'EXPIRED_REWRITE';
        expiredCount++;
        turnCost =
          (cachedPrefixTokens * profile.cacheWriteMultiplier + uncachedTailTokens) * perTokUsd;
      }
    }

    cumulativeCost += turnCost;
    cumulativeBaseline += baselineTurnCostUsd;

    if (!isNoCache && breakEvenTurn === null && cumulativeCost <= cumulativeBaseline + 1e-9) {
      // Only count as breaking even if caching is actually cheaper (or equal on 1.0x write after Turn 2)
      if (turn > 1 || profile.cacheWriteMultiplier <= 1.0) {
        if (cumulativeCost < cumulativeBaseline - 1e-9) {
          breakEvenTurn = turn;
        }
      }
    }

    points.push({
      turn,
      elapsedMin,
      status,
      turnCostUsd: r5(turnCost),
      baselineTurnCostUsd: r5(baselineTurnCostUsd),
      cumulativeCostUsd: r5(cumulativeCost),
      cumulativeBaselineUsd: r5(cumulativeBaseline),
      ttlRemainingBeforeTurnMin,
    });
  }

  const totalCostUsd = r4(cumulativeCost);
  const baselineTotalCostUsd = r4(cumulativeBaseline);
  const netSavingsUsd = r4(baselineTotalCostUsd - totalCostUsd);
  const savingsPct =
    baselineTotalCostUsd > 0 ? r1((netSavingsUsd / baselineTotalCostUsd) * 100) : 0;
  const isLosingMoney = !isNoCache && totalCostUsd > baselineTotalCostUsd + 1e-6;

  const monthlyCachedUsd = r2(totalCostUsd * sessionsPerDay * 30);
  const monthlyBaselineUsd = r2(baselineTotalCostUsd * sessionsPerDay * 30);
  const monthlyDeltaUsd = r2(monthlyBaselineUsd - monthlyCachedUsd);

  let verdict: string;
  if (isNoCache) {
    verdict = `Uncached baseline: every turn pays 100% full prefill ($${monthlyBaselineUsd.toLocaleString()}/mo across ${sessionsPerDay} daily sessions). Switch on a cache strategy to compare.`;
  } else if (clampedTurns === 1 && isLosingMoney) {
    verdict = `Caching loses money here (+${Math.abs(savingsPct).toFixed(1)}% cost): a 1-turn request pays the ${profile.cacheWriteMultiplier}x write surcharge with zero follow-up reads to earn it back.`;
  } else if (expiredCount > 0 && isLosingMoney) {
    verdict = `TTL cliff triggered! Every ${clampedGap}-minute pause outlasts the ${ttlMinutes}-min TTL, causing ${expiredCount} expired re-writes and costing ${Math.abs(savingsPct).toFixed(1)}% MORE than uncached. Switch to 1-hour TTL!`;
  } else if (isLosingMoney) {
    verdict = `Not enough follow-up turns yet: ${profile.shortName}'s ${profile.cacheWriteMultiplier}x write fee needs more warm hits to break even (currently +${Math.abs(savingsPct).toFixed(1)}% above uncached).`;
  } else {
    const beText = breakEvenTurn ? `Breaks even by Turn ${breakEvenTurn}` : 'Profitable across session';
    verdict = `${beText}! ${hitCount} warm cache hit${hitCount === 1 ? '' : 's'} keep the ${ttlMinutes}-min sliding TTL alive, cutting session input cost by ${savingsPct.toFixed(1)}% (saving $${Math.round(monthlyDeltaUsd).toLocaleString()}/mo).`;
  }

  return {
    strategy,
    strategyLabel,
    ttlMinutes,
    turns: clampedTurns,
    gapMinutesBetweenTurns: clampedGap,
    cachedPrefixTokens,
    uncachedTailTokens,
    sessionsPerDay,
    points,
    totalCostUsd,
    baselineTotalCostUsd,
    netSavingsUsd,
    savingsPct,
    isLosingMoney,
    breakEvenTurn,
    writeCount,
    hitCount,
    expiredCount,
    monthlyCachedUsd,
    monthlyBaselineUsd,
    monthlyDeltaUsd,
    verdict,
  };
}

// ─── 7-Token Causal Attention Dependency Matrix (Lab 2) ───────────────────────

export const CAUSAL_TOKENS: readonly CausalTokenSpec[] = [
  { index: 0, tokenNumber: 1, chip: 'Sys', role: 'System role', snippet: 'You are a helpful agent' },
  { index: 1, tokenNumber: 2, chip: 'Time', role: 'Clock / metadata', snippet: 'now=14:22:09Z' },
  { index: 2, tokenNumber: 3, chip: 'Rules', role: 'Policy block', snippet: 'Never leak secrets' },
  { index: 3, tokenNumber: 4, chip: 'Tools', role: 'Tool schemas', snippet: 'search_docs(q)' },
  { index: 4, tokenNumber: 5, chip: 'Docs', role: 'Reference manual', snippet: 'API v4 guide...' },
  { index: 5, tokenNumber: 6, chip: 'Chat', role: 'Prior history', snippet: 'Turn 1..4 summary' },
  { index: 6, tokenNumber: 7, chip: 'Ask', role: 'New user query', snippet: 'Fix timeout bug' },
];

export function buildCausalDependencyMatrix(mutatedIndex: number): CausalDependencyResult {
  const k = Math.max(0, Math.min(CAUSAL_TOKENS.length - 1, Math.round(mutatedIndex)));
  const n = CAUSAL_TOKENS.length;
  const cells: CausalMatrixCell[] = [];

  for (let row = 0; row < n; row++) {
    for (let col = 0; col < n; col++) {
      let state: CausalCellState;
      if (col > row) {
        state = 'masked';
      } else if (row < k) {
        state = 'frozen';
      } else if (row === k && col === k) {
        state = 'mutated-origin';
      } else if (col === k) {
        state = 'direct-dependency';
      } else {
        state = 'cascade-invalidated';
      }
      cells.push({ row, col, state });
    }
  }

  const totalCausalCells = (n * (n + 1)) / 2; // 28
  const reusedCausalCells = (k * (k + 1)) / 2;
  const reusedTokens = k;
  const invalidatedTokens = n - k;
  const reusedTokenPct = Math.round((reusedTokens / n) * 100);
  const reusedAttentionPct = Math.round((reusedCausalCells / totalCausalCells) * 100);
  const mutatedToken = CAUSAL_TOKENS[k];

  let explanation: string;
  if (k === 0) {
    explanation = `Editing Token 1 [${mutatedToken.chip}] invalidates 100% of the prompt (0% reused): every single token from 1 to 7 attends back to Token 1, so all 28 attention cells and KV states must recompute.`;
  } else if (k === n - 1) {
    explanation = `Editing Token 7 [${mutatedToken.chip}] at the very end preserves 86% of tokens (6 of 7) and 75% of attention cells (21 of 28): only the final row needs fresh attention math!`;
  } else {
    explanation = `Editing Token ${k + 1} [${mutatedToken.chip}] freezes only the ${reusedTokens} earlier token${reusedTokens === 1 ? '' : 's'} (${reusedTokenPct}% prefix reused, ${reusedCausalCells}/${totalCausalCells} attention cells). Every downstream token (${k + 1} to ${n}) attends back to [${mutatedToken.chip}], invalidating its K and V vectors.`;
  }

  return {
    mutatedIndex: k,
    mutatedToken,
    tokens: CAUSAL_TOKENS,
    cells,
    reusedTokens,
    invalidatedTokens,
    reusedTokenPct,
    reusedCausalCells,
    totalCausalCells,
    reusedAttentionPct,
    explanation,
  };
}

// ─── URL Query Parameter Sync (Shareable Lab 1 Setups) ────────────────────────

const PROVIDER_SET = new Set<string>(Object.keys(PROVIDER_PROFILES));
const PRESET_SET = new Set<string>(CACHE_PRESETS.map((p) => p.id));
const BLOCK_ID_SET = new Set<string>(VALID_BLOCK_IDS);

export function parsePromptCacheParams(search: string): PromptCacheUrlState {
  const params = new URLSearchParams(search);
  const result: {
    provider?: ProviderId;
    poison?: CachePresetId;
    order?: readonly string[];
    turns?: number;
  } = {};

  const provider = params.get('provider');
  if (provider && PROVIDER_SET.has(provider)) {
    result.provider = provider as ProviderId;
  }

  const poison = params.get('poison');
  if (poison && PRESET_SET.has(poison)) {
    result.poison = poison as CachePresetId;
  }

  const orderRaw = params.get('order');
  if (orderRaw) {
    const ids = orderRaw
      .split(',')
      .map((s) => s.trim())
      .filter((s) => BLOCK_ID_SET.has(s));
    const unique = Array.from(new Set(ids));
    if (unique.length === VALID_BLOCK_IDS.length) {
      result.order = unique;
    }
  }

  const turnsRaw = params.get('turns');
  if (turnsRaw) {
    const parsed = Number.parseInt(turnsRaw, 10);
    if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 12) {
      result.turns = parsed;
    }
  }

  return result;
}

export function serializePromptCacheParams(state: {
  provider: ProviderId;
  poison: CachePresetId;
  order: readonly string[];
  turns: number;
}): string {
  const params = new URLSearchParams();
  params.set('provider', state.provider);
  params.set('poison', state.poison);
  params.set('order', state.order.join(','));
  params.set('turns', String(Math.max(1, Math.min(12, Math.round(state.turns)))));
  return params.toString();
}
