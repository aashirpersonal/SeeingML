// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useDeferredValue, useId, useMemo, useRef, useState } from 'react';
import type { HfGgufChoice } from '@lib/utils/hfGguf';
import {
  MODEL_PRESETS,
  formatContextLabel,
  resolveModel,
  round1,
  type CapabilityTier,
  type CustomModelSpec,
  type ModelPreset,
  type ModelUseCase,
} from '../../../lib/utils/llmVramEngine';
import type { ResolvedRigTopology, RigSpec } from '../../../lib/utils/rigPhysicsEngine';
import { rankModelsForRig, type RankedModelEntry } from '../../../lib/utils/rigSolver';

export interface Mode2CatalogRankerViewProps {
  readonly rig: RigSpec;
  readonly topology: ResolvedRigTopology;
  readonly targetContext: number;
  readonly promptTokens: number;
  readonly batchSize: number;
  readonly speculativePreference: 'auto' | 'off';
  readonly speculativeWorkload: 'code' | 'prose';
  readonly onGgufImport: () => void;
  readonly onSelectModelForMode1: (model: ModelPreset, customSpec?: CustomModelSpec) => void;
  readonly onEditRigOnWorkbench: () => void;
}

type ActiveBucketTab = 'vram' | 'streaming';
type SortKey = 'utility' | 'speed' | 'context' | 'size';

interface ExternalHfRecord {
  readonly id: string;
  readonly model: ModelPreset;
  readonly customSpec: CustomModelSpec;
  readonly repoLabel: string;
  readonly detectedNotes: readonly string[];
}

const USE_CASE_CHIPS: readonly { readonly id: ModelUseCase | 'all'; readonly label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'coding', label: 'Coding' },
  { id: 'reasoning', label: 'Reasoning' },
  { id: 'general', label: 'General' },
  { id: 'vision', label: 'Vision' },
  { id: 'agentic', label: 'Agentic' },
  { id: 'edge', label: 'Edge' },
  { id: 'multilingual', label: 'Multilingual' },
  { id: 'math', label: 'Math' },
];

const MIN_SPEED_CHIPS: readonly { readonly value: number; readonly label: string }[] = [
  { value: 0, label: 'All' },
  { value: 10, label: '>= 10 tok/s' },
  { value: 25, label: '>= 25 tok/s' },
  { value: 60, label: '>= 60 tok/s' },
];

const MIN_CONTEXT_CHIPS: readonly { readonly value: number; readonly label: string }[] = [
  { value: 0, label: 'Lab Default' },
  { value: 8192, label: '8K' },
  { value: 32768, label: '32K' },
  { value: 131072, label: '128K' },
];

const HF_EXAMPLE_REPOS = [
  'Qwen/Qwen3.5-35B-A3B',
  'nvidia/Gemma-4-26B-A4B-NVFP4',
  'nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4',
] as const;

const PAGE_STEP = 30;

function formatTierMeta(tier: CapabilityTier): { label: string; className: string } {
  switch (tier) {
    case 'frontier':
      return {
        label: 'Frontier',
        className:
          'border-[var(--color-domain-7)]/40 bg-[var(--color-domain-7)]/15 text-[var(--color-domain-7)]',
      };
    case 'flagship':
      return {
        label: 'Flagship',
        className:
          'border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]',
      };
    case 'strong':
      return {
        label: 'Strong',
        className:
          'border-[var(--color-domain-3)]/40 bg-[var(--color-domain-3)]/15 text-[var(--color-domain-3)]',
      };
    case 'capable':
      return {
        label: 'Capable',
        className:
          'border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]',
      };
    case 'compact':
      return {
        label: 'Compact',
        className:
          'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]',
      };
  }
}

function formatUseCaseLabel(uc: ModelUseCase): string {
  switch (uc) {
    case 'coding':
      return 'Coding';
    case 'reasoning':
      return 'Reasoning';
    case 'general':
      return 'General';
    case 'vision':
      return 'Vision';
    case 'audio':
      return 'Audio';
    case 'agentic':
      return 'Agentic';
    case 'edge':
      return 'Edge';
    case 'multilingual':
      return 'Multilingual';
    case 'math':
      return 'Math';
  }
}

function formatTokPerSec(val: number): string {
  if (val >= 100) return `${Math.round(val)}`;
  if (val >= 10) return `${val.toFixed(1)}`;
  return `${val.toFixed(1)}`;
}

function formatTtft(seconds: number): string {
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 10) return `${seconds.toFixed(2)} s`;
  return `${seconds.toFixed(1)} s`;
}

function formatParamsBadge(model: ModelPreset): string {
  const total =
    model.totalParamsB >= 10
      ? `${round1(model.totalParamsB)}B`
      : `${model.totalParamsB.toFixed(1)}B`;
  if (model.isMoE) {
    const active =
      model.activeParamsB >= 10
        ? `${round1(model.activeParamsB)}B`
        : `${model.activeParamsB.toFixed(1)}B`;
    return `${total} (A${active} MoE)`;
  }
  return `${total} Dense`;
}

function formatSpecBadge(entry: RankedModelEntry): string | null {
  const spec = entry.bestRecipe.simulation.speculative;
  if (spec.effectiveMode === 'off') return null;
  const tag =
    spec.effectiveMode === 'dflash'
      ? entry.bestRecipe.simulation.engine.speculative.supportsDflash2
        ? 'DFlash2'
        : 'DFlash'
      : 'MTP';
  return `${tag} ${spec.netMultiplier}x`;
}

function speedColorClass(tokPerSec: number): string {
  if (tokPerSec >= 40) return 'text-[var(--color-domain-4)]';
  if (tokPerSec >= 15) return 'text-[var(--color-text)]';
  if (tokPerSec >= 6) return 'text-[var(--color-domain-5)]';
  return 'text-[var(--color-domain-6)]';
}

function utilityBarColor(score: number): string {
  if (score >= 78) return 'bg-[var(--color-domain-4)]';
  if (score >= 58) return 'bg-[var(--color-accent)]';
  if (score >= 40) return 'bg-[var(--color-domain-5)]';
  return 'bg-[var(--color-domain-6)]';
}

export function Mode2CatalogRankerView({
  rig,
  topology,
  targetContext,
  promptTokens,
  batchSize,
  speculativePreference,
  speculativeWorkload,
  onGgufImport,
  onSelectModelForMode1,
  onEditRigOnWorkbench,
}: Mode2CatalogRankerViewProps) {
  const [activeTab, setActiveTab] = useState<ActiveBucketTab>('vram');
  const [useCaseFilter, setUseCaseFilter] = useState<ModelUseCase | 'all'>('all');
  const [minSpeed, setMinSpeed] = useState<number>(0);
  const [minContext, setMinContext] = useState<number>(0);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [sortKey, setSortKey] = useState<SortKey>('utility');
  const [visibleLimit, setVisibleLimit] = useState<number>(PAGE_STEP);

  // External Hugging Face repo testing state (lazy-loads hfConfigParser ONLY on submit)
  const hfRequest = useRef(0);
  const [hfInput, setHfInput] = useState<string>('');
  const [showPasteJson, setShowPasteJson] = useState<boolean>(false);
  const [pasteJson, setPasteJson] = useState<string>('');
  const [hfChoices, setHfChoices] = useState<readonly HfGgufChoice[]>([]);
  const [hfLoading, setHfLoading] = useState<boolean>(false);
  const [hfError, setHfError] = useState<string>('');
  const [externalRecords, setExternalRecords] = useState<readonly ExternalHfRecord[]>([]);
  const [highlightedExternalId, setHighlightedExternalId] = useState<string | null>(null);

  const searchId = useId();
  const hfInputId = useId();
  const pasteJsonId = useId();
  const sortSelectId = useId();
  const vramTabId = useId();
  const streamTabId = useId();
  const panelId = useId();

  const deferredSearch = useDeferredValue(searchQuery);
  const deferredUseCase = useDeferredValue(useCaseFilter);
  const deferredMinSpeed = useDeferredValue(minSpeed);
  const deferredMinContext = useDeferredValue(minContext);

  const evalContext = useMemo(
    () => (deferredMinContext > 0 ? Math.max(targetContext, deferredMinContext) : targetContext),
    [targetContext, deferredMinContext],
  );

  const extraModels = useMemo(() => externalRecords.map((rec) => rec.model), [externalRecords]);

  const recordsById = useMemo(() => {
    const map = new Map<string, ExternalHfRecord>();
    for (const rec of externalRecords) {
      map.set(rec.id, rec);
    }
    return map;
  }, [externalRecords]);

  // Run full rig ranking once per rig/context/workload/extraModels change;
  // search, use-case, and min-speed filters then run in < 1 ms over ranked arrays.
  const rankResult = useMemo(
    () =>
      rankModelsForRig(rig, MODEL_PRESETS, {
        targetContext: evalContext,
        promptTokens: Math.min(promptTokens, evalContext),
        batchSize,
        minTokPerSec: 0,
        useCaseFilter: 'all',
        speculativePreference,
        speculativeWorkload,
        extraModels,
      }),
    [
      rig,
      evalContext,
      promptTokens,
      batchSize,
      speculativePreference,
      speculativeWorkload,
      extraModels,
    ],
  );

  const isFiltering =
    deferredUseCase !== 'all' ||
    deferredMinSpeed > 0 ||
    deferredMinContext > 0 ||
    deferredSearch.trim().length > 0;

  const filterAndSortEntries = useMemo(() => {
    const tokens = deferredSearch
      .trim()
      .toLowerCase()
      .split(/[\s/_,-]+/)
      .filter(Boolean);

    const apply = (entries: readonly RankedModelEntry[]): RankedModelEntry[] => {
      const filtered = entries.filter((entry) => {
        if (deferredUseCase !== 'all' && !entry.model.useCases.includes(deferredUseCase)) {
          return false;
        }
        if (
          deferredMinSpeed > 0 &&
          entry.bestRecipe.simulation.estimatedTokPerSec < deferredMinSpeed
        ) {
          return false;
        }
        if (
          deferredMinContext > 0 &&
          entry.bestRecipe.simulation.maxSafeContextTokens < deferredMinContext
        ) {
          return false;
        }
        if (tokens.length > 0) {
          const sim = entry.bestRecipe.simulation;
          const haystack = [
            entry.model.name,
            entry.model.shortName,
            entry.model.family,
            entry.model.aliases ?? '',
            entry.model.hfRepoId ?? '',
            recordsById.get(entry.model.id)?.repoLabel ?? '',
            entry.model.architectureNote,
            entry.model.capabilityTier,
            entry.model.useCases.join(' '),
            sim.engine.label,
            sim.engine.shortLabel,
            sim.effectiveQuantLabel,
            entry.streamingMethodLabel ?? '',
          ]
            .join(' ')
            .toLowerCase();
          if (!tokens.every((t) => haystack.includes(t))) {
            return false;
          }
        }
        return true;
      });

      if (sortKey === 'utility') return filtered;

      return [...filtered].sort((a, b) => {
        if (sortKey === 'speed') {
          const diff =
            b.bestRecipe.simulation.estimatedTokPerSec - a.bestRecipe.simulation.estimatedTokPerSec;
          return diff !== 0 ? diff : b.utilityScore - a.utilityScore;
        }
        if (sortKey === 'context') {
          const diff =
            b.bestRecipe.simulation.maxSafeContextTokens -
            a.bestRecipe.simulation.maxSafeContextTokens;
          return diff !== 0 ? diff : b.utilityScore - a.utilityScore;
        }
        const diff = b.model.totalParamsB - a.model.totalParamsB;
        return diff !== 0 ? diff : b.utilityScore - a.utilityScore;
      });
    };

    return {
      vram: apply(rankResult.fitsInVram),
      streaming: apply(rankResult.unlockedByStreaming),
    };
  }, [
    rankResult,
    recordsById,
    deferredUseCase,
    deferredMinSpeed,
    deferredMinContext,
    deferredSearch,
    sortKey,
  ]);

  const activeEntries =
    activeTab === 'vram' ? filterAndSortEntries.vram : filterAndSortEntries.streaming;
  const visibleEntries = isFiltering ? activeEntries : activeEntries.slice(0, visibleLimit);
  const remainingCount = Math.max(0, activeEntries.length - visibleEntries.length);

  // Resolve highlighted external HF repo outcome across both buckets (or unrunnable)
  const highlightedExternal = useMemo(() => {
    if (!highlightedExternalId) return null;
    const record = externalRecords.find((r) => r.id === highlightedExternalId);
    if (!record) return null;

    const vramIdx = rankResult.fitsInVram.findIndex((e) => e.model.id === record.id);
    if (vramIdx >= 0) {
      return {
        record,
        entry: rankResult.fitsInVram[vramIdx],
        rankInBucket: vramIdx + 1,
        outcome: 'vram' as const,
      };
    }

    const streamIdx = rankResult.unlockedByStreaming.findIndex((e) => e.model.id === record.id);
    if (streamIdx >= 0) {
      return {
        record,
        entry: rankResult.unlockedByStreaming[streamIdx],
        rankInBucket: streamIdx + 1,
        outcome: 'streaming' as const,
      };
    }

    return {
      record,
      entry: null,
      rankInBucket: null,
      outcome: 'unrunnable' as const,
    };
  }, [highlightedExternalId, externalRecords, rankResult]);

  function beginHfRequest(fieldId: string) {
    const request = ++hfRequest.current;
    const field = document.getElementById(fieldId);
    setHfLoading(true);
    return {
      current: () =>
        request === hfRequest.current && field?.isConnected && field.closest('details')?.open,
      finish: () => {
        if (request === hfRequest.current) setHfLoading(false);
      },
    };
  }

  async function handleTestHfRepo(overrideRepo?: string) {
    const raw = (overrideRepo ?? hfInput).trim();
    setHfError('');

    if (overrideRepo !== undefined) {
      setHfInput(overrideRepo);
    }

    setHfChoices([]);
    // A closed or replaced import panel must not apply its pending response.
    const request = beginHfRequest(hfInputId);
    try {
      // Dynamic import ONLY on submit so Mode 2 keeps zero static parser bundle weight
      const parser = await import('../../../lib/utils/hfConfigParser');
      if (!request.current()) return;
      const checked = parser.validateHfRepoInput(raw);
      if (!checked.ok) {
        setHfError(checked.error);
        return;
      }

      const parsed = await parser.fetchHuggingFaceConfig(raw);
      if (!request.current()) return;
      const resolvedBase = resolveModel('custom', parsed.spec);
      const { gguf } = parsed.spec;
      const revision = gguf?.revision ?? parsed.spec.hfRevision ?? 'main';
      const repoKey = `hf-custom:${checked.repoId.toLowerCase()}@${encodeURIComponent(revision)}`;
      const uniqueId = gguf ? `${repoKey}/${gguf.filename}` : repoKey;
      const taggedModel: ModelPreset = {
        ...resolvedBase,
        id: uniqueId,
        hfRepoId: checked.repoId,
      };

      const nextRecord: ExternalHfRecord = {
        id: uniqueId,
        model: taggedModel,
        customSpec: parsed.spec,
        repoLabel: `${checked.repoId}@${revision}${gguf ? ' / ' + gguf.filename : ''}`,
        detectedNotes: parsed.detectedNotes,
      };

      if (gguf) onGgufImport();
      setExternalRecords((prev) => [nextRecord, ...prev.filter((r) => r.id !== uniqueId)]);
      setHighlightedExternalId(uniqueId);
    } catch (err) {
      if (!request.current()) return;
      if (err instanceof Error && 'choices' in err && Array.isArray(err.choices)) {
        setHfChoices(err.choices);
        return;
      }
      setHfError(
        err instanceof Error
          ? err.message
          : 'Could not load that Hugging Face repository. Check the org/model ID or paste config.json directly.',
      );
    } finally {
      request.finish();
    }
  }

  async function handleParsePastedJson() {
    setHfChoices([]);
    setHfError('');
    if (!pasteJson.trim()) {
      setHfError('Paste the contents of config.json first.');
      return;
    }
    const request = beginHfRequest(pasteJsonId);
    try {
      const parser = await import('../../../lib/utils/hfConfigParser');
      if (!request.current()) return;
      const jsonObj = JSON.parse(pasteJson) as Record<string, unknown>;
      const parsed = parser.parseHuggingFaceConfigJson(jsonObj);
      const resolvedBase = resolveModel('custom', parsed.spec);
      const signature = JSON.stringify(parsed.spec);
      const existing = externalRecords.find(
        (r) =>
          r.customSpec.sourceKind === 'pasted-config' && JSON.stringify(r.customSpec) === signature,
      );
      const uniqueId = existing?.id ?? `hf-custom:paste-${externalRecords.length + 1}`;
      const taggedModel: ModelPreset = {
        ...resolvedBase,
        id: uniqueId,
      };

      const nextRecord: ExternalHfRecord = {
        id: uniqueId,
        model: taggedModel,
        customSpec: parsed.spec,
        repoLabel: existing?.repoLabel ?? `Pasted config.json #${externalRecords.length + 1}`,
        detectedNotes: parsed.detectedNotes,
      };

      setExternalRecords((prev) => [nextRecord, ...prev.filter((r) => r.id !== uniqueId)]);
      setHighlightedExternalId(uniqueId);
      setShowPasteJson(false);
      setPasteJson('');
    } catch (err) {
      if (!request.current()) return;
      setHfError(err instanceof Error ? err.message : 'Invalid JSON syntax in pasted config.json.');
    } finally {
      request.finish();
    }
  }

  function clearAllFilters() {
    setUseCaseFilter('all');
    setMinSpeed(0);
    setMinContext(0);
    setSearchQuery('');
    setVisibleLimit(PAGE_STEP);
  }

  const vramTabLabel = rankResult.topology.isCpuOnlyRig
    ? 'Fits in RAM'
    : rankResult.topology.isUnifiedRig
      ? 'Fits in unified memory'
      : 'Fits in VRAM';

  const rigSummaryText = rankResult.topology.isCpuOnlyRig
    ? `${round1(rankResult.topology.usableHostRamGB)} GB usable host RAM (${round1(rankResult.topology.effectiveHostRamBwGBs)} GB/s)`
    : `${round1(rankResult.topology.totalUsableVramGB)} GB usable ${rankResult.topology.isUnifiedRig ? 'unified memory' : 'VRAM'} + ${round1(rankResult.topology.usableHostRamGB)} GB usable RAM`;

  const activeRigHeadline =
    rig.label ??
    (topology.isCpuOnlyRig
      ? `${topology.cpuFamily.shortLabel} (${Math.round(rig.hostRamGB)} GB RAM)`
      : topology.activeGpuSlots.length > 0
        ? `${topology.activeGpuSlots.map((s) => s.gpu.shortName).join(' + ')}`
        : topology.cpuFamily.shortLabel);

  return (
    <section className="flex flex-col gap-4" aria-label="Visual Model Compatibility Bench">
      <div className="tw-between tw-rank-title">
        <div>
          <h2>{activeRigHeadline}</h2>
          <p className="tw-note">
            {rigSummaryText} · {topology.storageSpec.shortLabel} · {formatContextLabel(evalContext)}{' '}
            context
          </p>
        </div>
        <button type="button" className="tw-action tw-bordered" onClick={onEditRigOnWorkbench}>
          Edit hardware
        </button>
      </div>
      <details
        className="tw-filter"
        onToggle={(e) => {
          if (!e.currentTarget.open) {
            hfRequest.current++;
            setHfLoading(false);
          }
        }}
      >
        <summary>Test a Hugging Face model or GGUF file</summary>
        {/* Inline External Hugging Face Repo Tester */}
        <div className="rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_86%,transparent)] p-3.5 shadow-xs backdrop-blur-xl sm:p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[var(--color-text)]">
                Test a Hugging Face Model on This Rig
              </h3>
              <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                Paste a public repo ID or a specific GGUF file URL. GGUF imports compare one
                sequence with speculative decoding off.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setShowPasteJson((v) => !v);
                setHfError('');
              }}
              aria-expanded={showPasteJson}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {showPasteJson ? 'Hide JSON Paste' : 'Paste config.json instead'}
            </button>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleTestHfRepo();
            }}
            className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-stretch"
          >
            <label htmlFor={hfInputId} className="sr-only">
              Hugging Face Repo ID or URL
            </label>
            <input
              id={hfInputId}
              type="text"
              value={hfInput}
              disabled={hfLoading}
              onChange={(e) => {
                setHfChoices([]);
                setHfInput(e.target.value);
                if (hfError) setHfError('');
              }}
              placeholder="org/model or huggingface.co URL (e.g. Qwen/Qwen3.5-35B-A3B)"
              aria-invalid={Boolean(hfError)}
              className="min-h-[40px] min-w-0 flex-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 font-mono text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)]"
            />
            <button
              type="submit"
              disabled={hfLoading}
              className="min-h-[40px] shrink-0 cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)] disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {hfLoading ? 'Fetching Repo...' : 'Test Repo on Rig'}
            </button>
          </form>

          {hfChoices.length > 0 && (
            <select
              aria-label="Choose a GGUF file"
              className="my-1 w-full min-w-0 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] p-2 text-xs"
              value=""
              disabled={hfLoading}
              onChange={(e) => {
                void handleTestHfRepo(e.target.value);
              }}
            >
              <option value="" disabled>
                Choose a GGUF file
              </option>
              {hfChoices.map((file) => (
                <option key={file.url} value={file.url}>
                  {file.filename} ({(file.fileSize / 2 ** 30).toFixed(2)} GiB)
                </option>
              ))}
            </select>
          )}
          <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--color-text-subtle)]">
            <span>Try:</span>
            {HF_EXAMPLE_REPOS.map((repo) => (
              <button
                key={repo}
                type="button"
                disabled={hfLoading}
                onClick={() => void handleTestHfRepo(repo)}
                className="min-h-[26px] cursor-pointer rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-0.5 font-mono text-[11px] text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)] disabled:opacity-50 focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)]"
              >
                {repo}
              </button>
            ))}
          </div>

          {showPasteJson && (
            <div className="mt-3 flex flex-col gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
              <label
                htmlFor={pasteJsonId}
                className="text-xs font-medium text-[var(--color-text-muted)]"
              >
                Paste raw config.json (for gated or local models)
              </label>
              <textarea
                id={pasteJsonId}
                rows={4}
                value={pasteJson}
                disabled={hfLoading}
                onChange={(e) => setPasteJson(e.target.value)}
                placeholder='{"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 36, ...}'
                className="w-full rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-2.5 font-mono text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none"
              />
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowPasteJson(false)}
                  className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={hfLoading}
                  onClick={() => void handleParsePastedJson()}
                  className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)] disabled:opacity-60"
                >
                  {hfLoading ? 'Parsing...' : 'Parse and Rank'}
                </button>
              </div>
            </div>
          )}

          {hfError && (
            <div
              role="alert"
              className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/10 px-3 py-2 text-xs text-[var(--color-domain-6)]"
            >
              {hfError}
            </div>
          )}

          {/* Highlighted External HF Repo Result Banner */}
          {highlightedExternal && (
            <div
              aria-live="polite"
              className={`mt-3 rounded-[var(--radius-md)] border p-3.5 ${
                highlightedExternal.outcome === 'vram'
                  ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-tip-subtle)]'
                  : highlightedExternal.outcome === 'streaming'
                    ? 'border-[var(--color-domain-5)]/50 bg-[var(--color-warning-subtle)]'
                    : 'border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/10'
              }`}
            >
              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                      {highlightedExternal.record.customSpec.localOnly
                        ? 'Local config'
                        : 'HF Tested'}
                    </span>
                    <span className="truncate text-sm font-semibold text-[var(--color-text)]">
                      {highlightedExternal.record.model.name}
                    </span>
                    <span className="font-mono text-xs text-[var(--color-text-muted)]">
                      {formatParamsBadge(highlightedExternal.record.model)}
                    </span>
                  </div>

                  <p className="mt-1 break-all font-mono text-xs">
                    {highlightedExternal.record.repoLabel}
                  </p>
                  {highlightedExternal.entry ? (
                    <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
                      <span className="font-semibold text-[var(--color-text)]">
                        {highlightedExternal.outcome === 'vram'
                          ? `Bucket: ${vramTabLabel} (#${highlightedExternal.rankInBucket})`
                          : `Bucket: Needs RAM or SSD streaming (#${highlightedExternal.rankInBucket})`}
                      </span>
                      <span className="font-mono font-bold text-[var(--color-domain-4)]">
                        {formatTokPerSec(
                          highlightedExternal.entry.bestRecipe.simulation.estimatedTokPerSec,
                        )}{' '}
                        tok/s
                      </span>
                      <span className="font-mono text-[var(--color-text-muted)]">
                        TTFT{' '}
                        {formatTtft(highlightedExternal.entry.bestRecipe.simulation.ttftSeconds)}
                      </span>
                      <span className="font-mono text-[var(--color-text-muted)]">
                        {highlightedExternal.entry.bestRecipe.simulation.engine.shortLabel} (
                        {highlightedExternal.entry.bestRecipe.simulation.effectiveQuantLabel})
                      </span>
                      <span className="font-mono text-[var(--color-text-muted)]">
                        VRAM{' '}
                        {round1(highlightedExternal.entry.bestRecipe.simulation.totalVramUsedGB)} GB
                        {highlightedExternal.entry.hostUsedGB > 0.05
                          ? ` / RAM ${round1(highlightedExternal.entry.hostUsedGB)} GB`
                          : ''}
                        {highlightedExternal.entry.ssdSpillGB > 0.05
                          ? ` / SSD ${round1(highlightedExternal.entry.ssdSpillGB)} GB`
                          : ''}
                      </span>
                    </div>
                  ) : (
                    <p className="mt-1.5 text-xs text-[var(--color-text)]">
                      {highlightedExternal.record.model.gguf
                        ? 'No eligible llama.cpp setup was found for this GGUF. Load it onto the bench to check the hardware and context.'
                        : `Cannot fit this rig (${rigSummaryText}) even with compact quantization and RAM/SSD streaming at ${formatContextLabel(evalContext)} context. Open in Mode 1 for exact OOM breakdown and upgrade suggestions.`}
                    </p>
                  )}

                  {highlightedExternal.record.model.gguf && (
                    <p className="mt-1.5 break-words text-xs text-[var(--color-text-muted)]">
                      Runtime memory is estimated.
                    </p>
                  )}
                  {highlightedExternal.record.detectedNotes.length > 0 && (
                    <p className="mt-1.5 truncate font-mono text-[11px] text-[var(--color-text-muted)]">
                      {highlightedExternal.record.detectedNotes.slice(0, 3).join(' | ')}
                    </p>
                  )}
                </div>

                <div className="flex shrink-0 flex-wrap items-center gap-2">
                  {highlightedExternal.outcome !== 'unrunnable' && (
                    <button
                      type="button"
                      onClick={() => setActiveTab(highlightedExternal.outcome)}
                      className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      View results
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() =>
                      onSelectModelForMode1(
                        highlightedExternal.record.model,
                        highlightedExternal.record.customSpec,
                      )
                    }
                    className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  >
                    Open in Lab -&gt;
                  </button>
                  <button
                    type="button"
                    aria-label="Dismiss Hugging Face result banner"
                    onClick={() => setHighlightedExternalId(null)}
                    className="min-h-[34px] min-w-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                  >
                    x
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </details>
      {/* Disjoint 2-Tab Partition Header + Excluded Count */}
      <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
        <div
          role="tablist"
          aria-label="Model fit categories"
          onKeyDown={(e) => {
            if (!['ArrowLeft', 'ArrowRight', 'End', 'Home'].includes(e.key)) return;
            e.preventDefault();
            const first = e.key === 'Home' || (e.key !== 'End' && activeTab !== 'vram');
            const target = document.getElementById(first ? vramTabId : streamTabId);
            target?.click();
            target?.focus();
          }}
          className="grid grid-cols-1 gap-2 sm:inline-flex sm:flex-wrap"
        >
          <button
            id={vramTabId}
            type="button"
            role="tab"
            tabIndex={activeTab === 'vram' ? 0 : -1}
            aria-selected={activeTab === 'vram'}
            aria-controls={panelId}
            onClick={() => {
              setActiveTab('vram');
              setVisibleLimit(PAGE_STEP);
            }}
            className={`flex min-h-[42px] cursor-pointer items-center justify-between gap-2.5 rounded-[var(--radius-md)] border px-3.5 py-2 text-left text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] sm:justify-start ${
              activeTab === 'vram'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
            }`}
          >
            <span>{vramTabLabel}</span>
            <span
              className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-bold tabular-nums ${
                activeTab === 'vram'
                  ? 'bg-white/20 text-white'
                  : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
              }`}
            >
              {isFiltering
                ? `${filterAndSortEntries.vram.length}/${rankResult.fitsInVram.length}`
                : rankResult.fitsInVram.length}
            </span>
          </button>

          <button
            id={streamTabId}
            type="button"
            role="tab"
            tabIndex={activeTab === 'streaming' ? 0 : -1}
            aria-selected={activeTab === 'streaming'}
            aria-controls={panelId}
            onClick={() => {
              setActiveTab('streaming');
              setVisibleLimit(PAGE_STEP);
            }}
            className={`flex min-h-[42px] cursor-pointer items-center justify-between gap-2.5 rounded-[var(--radius-md)] border px-3.5 py-2 text-left text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] sm:justify-start ${
              activeTab === 'streaming'
                ? 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)] hover:border-[var(--color-domain-5)]'
            }`}
          >
            <span>Needs RAM or SSD streaming</span>
            <span
              className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-bold tabular-nums ${
                activeTab === 'streaming'
                  ? 'bg-white/20 text-white'
                  : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
              }`}
            >
              {isFiltering
                ? `${filterAndSortEntries.streaming.length}/${rankResult.unlockedByStreaming.length}`
                : rankResult.unlockedByStreaming.length}
            </span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 font-mono text-[11px] text-[var(--color-text-muted)] tabular-nums">
            <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
            {rankResult.unrunnableCount} excluded (cannot fit rig)
          </span>
          <span className="font-mono text-[11px] text-[var(--color-text-subtle)] tabular-nums">
            {rankResult.totalEvaluated} evaluated at {formatContextLabel(evalContext)}
          </span>
        </div>
      </div>

      {/* Crisp Filter & Search Bar */}
      <div className="flex flex-col gap-3 rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_86%,transparent)] p-3.5 shadow-xs backdrop-blur-xl">
        {/* Search + Sort Row */}
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
          <div className="relative min-w-0 flex-1">
            <label htmlFor={searchId} className="sr-only">
              Search ranked models by name, family, or engine
            </label>
            <input
              id={searchId}
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder={`Filter ${rankResult.totalEvaluated} models (e.g. Qwen, Gemma 4, DeepSeek, Llama, MLX, NVFP4)...`}
              className="min-h-[38px] w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1.5 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)]"
            />
          </div>

          <div className="flex items-center gap-2">
            <label
              htmlFor={sortSelectId}
              className="shrink-0 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]"
            >
              Sort
            </label>
            <select
              id={sortSelectId}
              value={sortKey}
              onChange={(e) => setSortKey(e.target.value as SortKey)}
              className="min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1.5 text-xs font-medium text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)]"
            >
              <option value="utility">Utility Score</option>
              <option value="speed">Decode Speed (tok/s)</option>
              <option value="context">Max Context</option>
              <option value="size">Total Parameters</option>
            </select>

            {isFiltering && (
              <button
                type="button"
                onClick={clearAllFilters}
                className="min-h-[38px] shrink-0 cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1.5 text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                Reset
              </button>
            )}
          </div>
        </div>

        <details className="tw-filter">
          <summary>
            Filter by use, speed or context
            {useCaseFilter !== 'all' && ' · ' + useCaseFilter}
            {minSpeed > 0 && ' · ' + minSpeed + '+ tok/s'}
            {minContext > 0 && ' · ' + formatContextLabel(minContext) + '+'}
          </summary>
          <div
            className="flex flex-wrap items-center gap-1.5"
            role="group"
            aria-label="Filter by use case"
          >
            <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Use Case
            </span>
            {USE_CASE_CHIPS.map((chip) => {
              const active = useCaseFilter === chip.id;
              return (
                <button
                  key={chip.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setUseCaseFilter(chip.id)}
                  className={`min-h-[30px] cursor-pointer rounded-full border px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                    active
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {chip.label}
                </button>
              );
            })}
          </div>

          {/* Min Speed & Min Context Chips */}
          <div className="flex flex-col gap-2.5 border-t border-[var(--color-border-subtle)] pt-2.5 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
            <div
              className="flex flex-wrap items-center gap-1.5"
              role="group"
              aria-label="Minimum decode speed"
            >
              <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Min Speed
              </span>
              {MIN_SPEED_CHIPS.map((chip) => {
                const active = minSpeed === chip.value;
                return (
                  <button
                    key={chip.value}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setMinSpeed(chip.value)}
                    className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 font-mono text-[11px] font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {chip.label}
                  </button>
                );
              })}
            </div>

            <div
              className="flex flex-wrap items-center gap-1.5"
              role="group"
              aria-label="Minimum safe context length"
            >
              <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Min Context
              </span>
              {MIN_CONTEXT_CHIPS.map((chip) => {
                const active = minContext === chip.value;
                const label =
                  chip.value === 0 ? `Lab (${formatContextLabel(targetContext)})` : chip.label;
                return (
                  <button
                    key={chip.value}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setMinContext(chip.value)}
                    className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 font-mono text-[11px] font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>
        </details>
      </div>

      {/* Live Status Strip */}
      <div
        aria-live="polite"
        className="flex flex-wrap items-center justify-between gap-2 px-0.5 text-xs text-[var(--color-text-muted)]"
      >
        <span>
          Showing{' '}
          <strong className="font-mono text-[var(--color-text)]">{visibleEntries.length}</strong> of{' '}
          <strong className="font-mono text-[var(--color-text)]">{activeEntries.length}</strong>{' '}
          {activeTab === 'vram' ? 'resident models' : 'RAM / SSD streamed models'} on{' '}
          <span className="font-mono text-[var(--color-text)]">{rigSummaryText}</span>.
        </span>
        {activeTab === 'streaming' && (
          <span className="text-[11px] text-[var(--color-text-subtle)]">
            These setups move some weights to RAM or storage.
          </span>
        )}
      </div>

      {/* Results Tabpanel */}
      <div
        id={panelId}
        role="tabpanel"
        aria-labelledby={activeTab === 'vram' ? vramTabId : streamTabId}
      >
        {activeEntries.length === 0 ? (
          <div className="rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_86%,transparent)] p-6 text-center shadow-xs backdrop-blur-xl">
            <p className="text-sm font-semibold text-[var(--color-text)]">
              No models match the current filters in this bucket.
            </p>
            <p className="mx-auto mt-1 max-w-lg text-xs text-[var(--color-text-muted)]">
              {activeTab === 'vram' && filterAndSortEntries.streaming.length > 0
                ? `${filterAndSortEntries.streaming.length} matching model${filterAndSortEntries.streaming.length === 1 ? '' : 's'} can run via RAM / SSD streaming on this rig.`
                : activeTab === 'streaming' && filterAndSortEntries.vram.length > 0
                  ? `${filterAndSortEntries.vram.length} matching model${filterAndSortEntries.vram.length === 1 ? '' : 's'} already fit directly inside GPU VRAM / unified memory.`
                  : 'Try relaxing the Min Speed, Min Context, or Use-Case filters above.'}
            </p>
            <div className="mt-4 flex flex-wrap justify-center gap-2">
              {activeTab === 'vram' && filterAndSortEntries.streaming.length > 0 && (
                <button
                  type="button"
                  onClick={() => setActiveTab('streaming')}
                  className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-domain-5)] px-3.5 py-1.5 text-xs font-semibold text-white hover:opacity-90"
                >
                  View {filterAndSortEntries.streaming.length} Streamed Models
                </button>
              )}
              {activeTab === 'streaming' && filterAndSortEntries.vram.length > 0 && (
                <button
                  type="button"
                  onClick={() => setActiveTab('vram')}
                  className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
                >
                  View {filterAndSortEntries.vram.length} Resident Models
                </button>
              )}
              {isFiltering && (
                <button
                  type="button"
                  onClick={clearAllFilters}
                  className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)]"
                >
                  Clear All Filters
                </button>
              )}
            </div>
          </div>
        ) : (
          <>
            {/* Desktop Sleek Tabular View (lg and up) */}
            <div className="hidden overflow-x-auto rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_88%,transparent)] shadow-xs backdrop-blur-xl lg:block">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    <th scope="col" className="w-10 py-2.5 pl-3.5 pr-2">
                      #
                    </th>
                    <th scope="col" className="py-2.5 px-2.5">
                      Model &amp; Capabilities
                    </th>
                    <th scope="col" className="py-2.5 px-2.5">
                      Best Engine &amp; Quant
                    </th>
                    <th scope="col" className="py-2.5 px-2.5 text-right">
                      Speed / TTFT
                    </th>
                    <th scope="col" className="py-2.5 px-2.5 text-right">
                      VRAM / RAM / SSD
                    </th>
                    <th scope="col" className="py-2.5 px-2.5 text-right">
                      Max Ctx
                    </th>
                    <th scope="col" className="w-32 py-2.5 px-2.5">
                      Utility
                    </th>
                    <th scope="col" className="py-2.5 pl-2.5 pr-3.5 text-right">
                      Action
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--color-border-subtle)] text-xs">
                  {visibleEntries.map((entry, idx) => {
                    const sim = entry.bestRecipe.simulation;
                    const tier = formatTierMeta(entry.model.capabilityTier);
                    const specTag = formatSpecBadge(entry);
                    const record = recordsById.get(entry.model.id);
                    const isHighlighted = entry.model.id === highlightedExternalId;

                    return (
                      <tr
                        key={entry.model.id}
                        className={`transition-colors hover:bg-[var(--color-bg-elevated)]/60 ${
                          isHighlighted ? 'bg-[var(--color-accent-subtle)]/35' : ''
                        }`}
                      >
                        <td className="py-3 pl-3.5 pr-2 align-top font-mono text-[11px] text-[var(--color-text-subtle)] tabular-nums">
                          {idx + 1}
                        </td>
                        <td className="max-w-[270px] py-3 px-2.5 align-top">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {record && (
                              <span className="rounded bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                                {record.customSpec.localOnly ? 'Local' : 'HF'}
                              </span>
                            )}
                            <span className="font-semibold text-[var(--color-text)]">
                              {entry.model.name}
                            </span>
                            {record && (
                              <bdi className="w-full break-all font-mono text-[11px]">
                                {record.repoLabel}
                              </bdi>
                            )}
                            <span
                              className={`rounded-full border px-1.5 py-0.5 text-[10px] font-semibold ${tier.className}`}
                            >
                              {tier.label}
                            </span>
                          </div>
                          <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--color-text-muted)]">
                            <span className="font-mono">{formatParamsBadge(entry.model)}</span>
                            <span aria-hidden="true">|</span>
                            <span>{entry.model.family}</span>
                          </div>
                          <div className="mt-1.5 flex flex-wrap gap-1">
                            {entry.model.useCases.slice(0, 4).map((uc) => (
                              <span
                                key={uc}
                                className="rounded bg-[var(--color-bg)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--color-text-subtle)]"
                              >
                                {formatUseCaseLabel(uc)}
                              </span>
                            ))}
                          </div>
                        </td>
                        <td className="py-3 px-2.5 align-top">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold text-[var(--color-text)]">
                              {sim.engine.shortLabel}
                            </span>
                            <span className="rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--color-text)]">
                              {sim.effectiveQuantLabel}
                            </span>
                            <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                              KV {sim.config.kvPrecisionId.toUpperCase()}
                            </span>
                          </div>
                          {specTag && (
                            <div className="mt-1">
                              <span className="inline-block rounded bg-[var(--color-domain-4)]/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-4)]">
                                +{specTag}
                              </span>
                            </div>
                          )}
                          {entry.streamingMethodLabel && (
                            <p className="mt-1 text-[11px] leading-snug text-[var(--color-domain-5)]">
                              {entry.streamingMethodLabel}
                            </p>
                          )}
                        </td>
                        <td className="py-3 px-2.5 text-right align-top font-mono tabular-nums">
                          <div
                            className={`text-sm font-bold ${speedColorClass(sim.estimatedTokPerSec)}`}
                          >
                            {formatTokPerSec(sim.estimatedTokPerSec)}{' '}
                            <span className="text-[10px] font-normal text-[var(--color-text-subtle)]">
                              tok/s
                            </span>
                          </div>
                          <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
                            TTFT {formatTtft(sim.ttftSeconds)}
                          </div>
                        </td>
                        <td className="py-3 px-2.5 text-right align-top font-mono text-[11px] tabular-nums">
                          <div className="text-[var(--color-text)]">
                            {sim.topology.isCpuOnlyRig ? 'RAM' : 'VRAM'}{' '}
                            {round1(sim.totalVramUsedGB)} GB
                          </div>
                          {!sim.topology.isCpuOnlyRig && (
                            <div className="mt-0.5 text-[var(--color-text-muted)]">
                              RAM{' '}
                              {entry.hostUsedGB > 0.05 ? `${round1(entry.hostUsedGB)} GB` : '0 GB'}
                            </div>
                          )}
                          {entry.ssdSpillGB > 0.05 && (
                            <div className="mt-0.5 text-[var(--color-domain-5)]">
                              SSD {round1(entry.ssdSpillGB)} GB
                            </div>
                          )}
                        </td>
                        <td className="py-3 px-2.5 text-right align-top font-mono text-xs font-semibold text-[var(--color-text)] tabular-nums">
                          {formatContextLabel(sim.maxSafeContextTokens)}
                        </td>
                        <td className="py-3 px-2.5 align-top">
                          <div className="flex items-center justify-between font-mono text-xs tabular-nums">
                            <span className="font-bold text-[var(--color-text)]">
                              {entry.utilityScore.toFixed(1)}
                            </span>
                            <span className="text-[10px] text-[var(--color-text-subtle)]">
                              /100
                            </span>
                          </div>
                          <div
                            className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-overlay)]"
                            aria-hidden="true"
                          >
                            <div
                              className={`h-full rounded-full ${utilityBarColor(entry.utilityScore)}`}
                              style={{
                                width: `${Math.max(4, Math.min(100, entry.utilityScore))}%`,
                              }}
                            />
                          </div>
                        </td>
                        <td className="py-3 pl-2.5 pr-3.5 text-right align-top">
                          <button
                            type="button"
                            onClick={() => onSelectModelForMode1(entry.model, record?.customSpec)}
                            className="min-h-[34px] cursor-pointer whitespace-nowrap rounded-[var(--radius-md)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-2.5 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                          >
                            Open in Lab -&gt;
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Mobile & Tablet Clean Stacked Cards (< lg, zero horizontal overflow at 390px) */}
            <div className="flex flex-col gap-3 lg:hidden">
              {visibleEntries.map((entry, idx) => {
                const sim = entry.bestRecipe.simulation;
                const tier = formatTierMeta(entry.model.capabilityTier);
                const specTag = formatSpecBadge(entry);
                const record = recordsById.get(entry.model.id);
                const isHighlighted = entry.model.id === highlightedExternalId;

                return (
                  <article
                    key={entry.model.id}
                    className={`flex flex-col gap-3 rounded-[var(--radius-lg)] border p-3.5 ${
                      isHighlighted
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]/30'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)]'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-mono text-[11px] font-bold text-[var(--color-text-subtle)] tabular-nums">
                            #{idx + 1}
                          </span>
                          {record && (
                            <span className="rounded bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                              {record.customSpec.localOnly ? 'Local' : 'HF'}
                            </span>
                          )}
                          <h4 className="break-words text-sm font-semibold text-[var(--color-text)]">
                            {entry.model.name}
                          </h4>
                          {record && (
                            <bdi className="w-full break-all font-mono text-[11px]">
                              {record.repoLabel}
                            </bdi>
                          )}
                        </div>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5">
                          <span
                            className={`rounded-full border px-1.5 py-0.5 text-[10px] font-semibold ${tier.className}`}
                          >
                            {tier.label}
                          </span>
                          <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                            {formatParamsBadge(entry.model)}
                          </span>
                          {entry.model.useCases.slice(0, 3).map((uc) => (
                            <span
                              key={uc}
                              className="rounded bg-[var(--color-bg)] px-1.5 py-0.5 text-[10px] text-[var(--color-text-subtle)]"
                            >
                              {formatUseCaseLabel(uc)}
                            </span>
                          ))}
                        </div>
                      </div>

                      <div className="shrink-0 text-right">
                        <div className="font-mono text-xs font-bold text-[var(--color-text)] tabular-nums">
                          {entry.utilityScore.toFixed(1)}
                          <span className="text-[10px] font-normal text-[var(--color-text-subtle)]">
                            /100
                          </span>
                        </div>
                        <div
                          className="mt-1 h-1.5 w-14 overflow-hidden rounded-full bg-[var(--color-bg-overlay)]"
                          aria-hidden="true"
                        >
                          <div
                            className={`h-full rounded-full ${utilityBarColor(entry.utilityScore)}`}
                            style={{ width: `${Math.max(4, Math.min(100, entry.utilityScore))}%` }}
                          />
                        </div>
                      </div>
                    </div>

                    {/* 2x2 Monospace Metrics Grid */}
                    <div className="grid grid-cols-2 gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5 font-mono text-xs tabular-nums">
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Speed / TTFT
                        </span>
                        <span className={`font-bold ${speedColorClass(sim.estimatedTokPerSec)}`}>
                          {formatTokPerSec(sim.estimatedTokPerSec)} tok/s
                        </span>
                        <span className="block text-[11px] text-[var(--color-text-subtle)]">
                          TTFT {formatTtft(sim.ttftSeconds)}
                        </span>
                      </div>

                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Engine &amp; Quant
                        </span>
                        <span className="block truncate font-semibold text-[var(--color-text)]">
                          {sim.engine.shortLabel}
                        </span>
                        <span className="block text-[11px] text-[var(--color-text-muted)]">
                          {sim.effectiveQuantLabel} | KV {sim.config.kvPrecisionId.toUpperCase()}
                        </span>
                      </div>

                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Memory Split
                        </span>
                        <span className="block text-[11px] text-[var(--color-text)]">
                          {sim.topology.isCpuOnlyRig ? 'RAM' : 'VRAM'} {round1(sim.totalVramUsedGB)}{' '}
                          GB
                        </span>
                        {!sim.topology.isCpuOnlyRig && (
                          <span className="block text-[11px] text-[var(--color-text-muted)]">
                            RAM {round1(entry.hostUsedGB)} GB
                            {entry.ssdSpillGB > 0.05 ? ` | SSD ${round1(entry.ssdSpillGB)} GB` : ''}
                          </span>
                        )}
                      </div>

                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Max Context
                        </span>
                        <span className="block font-semibold text-[var(--color-text)]">
                          {formatContextLabel(sim.maxSafeContextTokens)}
                        </span>
                        {specTag && (
                          <span className="mt-0.5 inline-block text-[10px] font-semibold text-[var(--color-domain-4)]">
                            +{specTag}
                          </span>
                        )}
                      </div>
                    </div>

                    {entry.streamingMethodLabel && (
                      <p className="text-[11px] text-[var(--color-domain-5)]">
                        Streaming path: {entry.streamingMethodLabel}
                      </p>
                    )}

                    <button
                      type="button"
                      onClick={() => onSelectModelForMode1(entry.model, record?.customSpec)}
                      className="min-h-[40px] w-full cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-3 py-2 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Open in Lab -&gt;
                    </button>
                  </article>
                );
              })}
            </div>

            {/* Progressive Pagination Footer */}
            {remainingCount > 0 && (
              <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={() => setVisibleLimit((prev) => prev + PAGE_STEP)}
                  className="min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-4 py-1.5 text-xs font-semibold text-[var(--color-text)] hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  Show {Math.min(PAGE_STEP, remainingCount)} More ({remainingCount} remaining)
                </button>
                <button
                  type="button"
                  onClick={() => setVisibleLimit(activeEntries.length)}
                  className="min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  Show All ({activeEntries.length})
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}

export default Mode2CatalogRankerView;
