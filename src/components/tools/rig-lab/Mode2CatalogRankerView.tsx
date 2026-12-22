// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useDeferredValue, useId, useMemo, useState } from 'react';
import type { ImportSession, ImportAction } from './labImports';
import { labMemoryTier, type LabMemoryPreference } from '@lib/utils/labMemory';
import { ToolIcon } from '../ToolControls';
import { contextName } from './labWorkflow';
import {
  canShowSpeed,
  catalogPicks,
  compareEntries,
  groupRankedModels,
  matchesThresholds,
  useMatch,
  type CatalogIssue,
  type CatalogSort,
  type CatalogUse,
} from './rankedCatalog';
import { LabImportButton, importFormatNote } from './LabImportButton';
import {
  MODEL_PRESETS,
  formatContextLabel,
  round1,
  type CustomModelSpec,
  type ModelPreset,
  type ModelUseCase,
} from '../../../lib/utils/llmVramEngine';
import type {
  ResolvedRigTopology,
  RigSimulationResult,
  RigSpec,
} from '../../../lib/utils/rigPhysicsEngine';
import {
  rankModelsForRig,
  type RecipeRole,
  type RankedModelEntry,
} from '../../../lib/utils/rigSolver';
import './RigComparison.css';
import './RankedCatalog.css';

export interface Mode2CatalogRankerViewProps {
  readonly rig: RigSpec;
  readonly topology: ResolvedRigTopology;
  readonly targetContext: number;
  readonly promptTokens: number;
  readonly batchSize: number;
  readonly speculativePreference: 'auto' | 'off';
  readonly speculativeWorkload: 'code' | 'prose';
  readonly imports: ImportSession;
  readonly onImportChange: (action: ImportAction) => void;
  readonly goal: RecipeRole | 'balanced';
  readonly memoryPreference: LabMemoryPreference;
  readonly useCase: CatalogUse;
  readonly capacityOnly: boolean;
  readonly onEditWorkload: () => void;
  readonly onSelectModelForMode1: (
    model: ModelPreset,
    customSpec?: CustomModelSpec,
    evaluation?: { context: number; simulation: RigSimulationResult },
  ) => void;
}

type FitGroup = LabMemoryPreference | 'unavailable';

const USE_CASE_CHIPS: readonly { readonly id: ModelUseCase | 'all'; readonly label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'coding', label: 'Coding' },
  { id: 'reasoning', label: 'Reasoning' },
  { id: 'general', label: 'General' },
  { id: 'vision', label: 'Vision' },
  { id: 'audio', label: 'Audio' },
  { id: 'agentic', label: 'Agentic' },
  { id: 'edge', label: 'Edge' },
  { id: 'multilingual', label: 'Multilingual' },
  { id: 'math', label: 'Math' },
];

const PAGE_STEP = 12;

function memoryPool(topology: ResolvedRigTopology) {
  return topology.isCpuOnlyRig ? 'RAM' : topology.isUnifiedRig ? 'Unified' : 'VRAM';
}

function formatTokPerSec(val: number): string {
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
  if (model.sparseTableParamsB) {
    return `${model.totalParamsB}B stored incl. ${model.sparseTableParamsB}B lookup table · ${model.activeParamsB}B active`;
  }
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

export function Mode2CatalogRankerView({
  rig,
  topology,
  targetContext,
  promptTokens,
  batchSize,
  speculativePreference,
  speculativeWorkload,
  goal,
  memoryPreference,
  useCase,
  capacityOnly,
  imports,
  onImportChange,
  onEditWorkload,
  onSelectModelForMode1,
}: Mode2CatalogRankerViewProps) {
  const [preferredTab, setPreferredTab] = useState<FitGroup | null>(null);
  const [useCaseFilter, setUseCaseFilter] = useState<ModelUseCase | 'all'>('all');
  const [minSpeed, setMinSpeed] = useState<number>(0);
  const [minContext, setMinContext] = useState<number>(0);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [sortKey, setSortKey] = useState<CatalogSort>('recommended');
  const [visibleLimit, setVisibleLimit] = useState<number>(PAGE_STEP);

  const { records: externalRecords, highlight: highlightedExternalId } = imports;
  const setHighlightedExternalId = (id: string | null) => onImportChange({ kind: 'highlight', id });

  const searchId = useId();
  const sortSelectId = useId();
  const panelId = useId();

  const deferredSearch = useDeferredValue(searchQuery);
  const extraModels = useMemo(() => externalRecords.map((rec) => rec.model), [externalRecords]);

  const recordsById = useMemo(() => {
    const map = new Map<string, ImportSession['records'][number]>();
    for (const rec of externalRecords) {
      map.set(rec.id, rec);
    }
    return map;
  }, [externalRecords]);

  function clearAllFilters() {
    setUseCaseFilter('all');
    setMinSpeed(0);
    setMinContext(0);
    setSearchQuery('');
    setPreferredTab(null);
    setVisibleLimit(PAGE_STEP);
  }

  // The Lab defaults to speed for an individual model. Keep the catalog's
  // balanced default across models and show the outright fastest run separately.
  const rankGoal = goal === 'balanced' ? undefined : goal;
  const result = useMemo(
    () =>
      rankModelsForRig(rig, MODEL_PRESETS, {
        targetContext,
        promptTokens,
        batchSize,
        memoryPreference,
        goal: rankGoal,
        speculativePreference,
        speculativeWorkload,
        extraModels,
      }),
    [
      rig,
      targetContext,
      promptTokens,
      batchSize,
      memoryPreference,
      rankGoal,
      speculativePreference,
      speculativeWorkload,
      extraModels,
    ],
  );

  const groups = useMemo(() => groupRankedModels(result), [result]);
  const speedFilter = capacityOnly ? 0 : minSpeed;
  const sort = capacityOnly && sortKey === 'speed' ? 'recommended' : sortKey;
  const isFiltering = !!(
    deferredSearch.trim() ||
    useCaseFilter !== 'all' ||
    minContext ||
    speedFilter
  );
  const { filtered, picks } = useMemo(() => {
    const prefs = { goal, useCase, capacityOnly, minContext, minSpeed: speedFilter };
    const tokens = deferredSearch
      .toLowerCase()
      .split(/[\s/_,-]+/)
      .filter(Boolean);
    function matches(model: ModelPreset, details = '') {
      if (useCaseFilter !== 'all' && !model.useCases.includes(useCaseFilter)) return false;
      if (!tokens.length) return true;
      const haystack = [
        model.name,
        model.shortName,
        model.family,
        model.aliases,
        model.hfRepoId,
        recordsById.get(model.id)?.repoLabel,
        model.architectureNote,
        model.capabilityTier,
        model.useCases.join(' '),
        details,
      ]
        .join(' ')
        .toLowerCase();
      return tokens.every((t) => haystack.includes(t));
    }
    const apply = (entries: RankedModelEntry[]) =>
      entries
        .filter((entry) => {
          const sim = entry.bestRecipe.simulation;
          return (
            matchesThresholds(sim, prefs) &&
            matches(
              entry.model,
              [
                sim.engine.label,
                sim.engine.shortLabel,
                sim.effectiveQuantLabel,
                entry.streamingMethodLabel,
              ].join(' '),
            )
          );
        })
        .sort((a, b) => compareEntries(a, b, prefs, sort));

    const filtered = {
      device: apply(groups.device),
      ram: apply(groups.ram),
      ssd: apply(groups.ssd),
      unavailable: groups.unavailable.filter((issue) => matches(issue.model, issue.reason)),
    };
    const picks = catalogPicks([...filtered.device, ...filtered.ram, ...filtered.ssd], prefs);
    return { filtered, picks };
  }, [
    groups,
    recordsById,
    deferredSearch,
    useCaseFilter,
    useCase,
    goal,
    capacityOnly,
    speedFilter,
    minContext,
    sort,
  ]);

  const singlePool = topology.isCpuOnlyRig || topology.isUnifiedRig;
  const labels = {
    device: topology.isCpuOnlyRig
      ? 'Fits in RAM'
      : topology.isUnifiedRig
        ? 'Fits in unified memory'
        : 'Fits in VRAM',
    ram: 'Needs RAM',
    ssd: 'Needs SSD',
    unavailable: 'Unavailable',
  };
  const tabs: FitGroup[] = ['device'];
  if (!singlePool && memoryPreference !== 'device') tabs.push('ram');
  if (memoryPreference === 'ssd') tabs.push('ssd');
  tabs.push('unavailable');
  const activeTab =
    preferredTab && tabs.includes(preferredTab)
      ? preferredTab
      : (tabs.find(
          (tab) => filtered[tab].length && (tab !== 'unavailable' || !(speedFilter || minContext)),
        ) ?? 'device');
  const activeCount = filtered[activeTab].length;
  const remainingCount = Math.max(0, activeCount - visibleLimit);
  const visibleEntries =
    activeTab === 'unavailable' ? [] : filtered[activeTab].slice(0, visibleLimit);
  const highlights = highlightedExternalId ? recordsById.get(highlightedExternalId) : null;
  const imported =
    highlights &&
    [...groups.device, ...groups.ram, ...groups.ssd].find(
      (entry) => entry.model.id === highlights.id,
    );
  const importedIssue =
    highlights && groups.unavailable.find((issue) => issue.model.id === highlights.id);
  const tested = contextName(result.options.targetContext);
  const highlightedTab = imported ? labMemoryTier(imported.bestRecipe.simulation) : 'unavailable';
  const highlightedIndex = filtered[highlightedTab].findIndex(
    (entry) => entry.model.id === highlightedExternalId,
  );

  function switchTab(tab: FitGroup | null) {
    setPreferredTab(tab);
    setVisibleLimit(PAGE_STEP);
  }

  function openModel(model: ModelPreset, simulation?: RigSimulationResult) {
    onSelectModelForMode1(
      model,
      recordsById.get(model.id)?.customSpec,
      simulation && {
        context: simulation.config.contextLength,
        simulation,
      },
    );
  }

  function openButton(sim: RigSimulationResult, label = 'Open in Lab', description = '') {
    return (
      <button
        type="button"
        className="rc-open"
        aria-label={`${label}, ${sim.model.name}, ${sim.config.contextLength.toLocaleString('en-US')} tokens${description}`}
        onClick={() => openModel(sim.model, sim)}
      >
        {label} <ToolIcon name="arrow" />
      </button>
    );
  }

  function issueButton(issue: CatalogIssue) {
    if (issue.blockedBy === 'context') {
      return openButton(
        issue.simulation,
        `Try ${contextName(issue.simulation.config.contextLength)} in Lab`,
      );
    }
    if (
      issue.blockedBy === 'ram' ||
      issue.blockedBy === 'ssd' ||
      issue.blockedBy === 'speed' ||
      issue.blockedBy === 'workload'
    ) {
      return (
        <button className="rc-open" type="button" onClick={onEditWorkload}>
          Edit workload <ToolIcon name="arrow" />
        </button>
      );
    }
    return (
      <button
        className="rc-open"
        type="button"
        aria-label={`Check limits in Lab, ${issue.model.name}`}
        onClick={() => openModel(issue.model)}
      >
        Check limits <ToolIcon name="arrow" />
      </button>
    );
  }

  return (
    <section className="tw-catalog" aria-label="Visual Model Compatibility Bench">
      <div className="rc-heading">
        <span>
          <strong>
            {result.totalEvaluated - groups.unavailable.length} of {result.totalEvaluated} models
            fit
          </strong>{' '}
          at {tested} context
          {capacityOnly && ' · Capacity estimate only'}
          {isFiltering && picks.length > 0 && ' · Picks reflect your filters'}
        </span>
        {picks.length > 0 && (
          <details className="rc-method">
            <summary>How picks are ranked</summary>
            <p>
              Task matches come first. Quality estimates use the model’s capability tier and weight
              precision.{' '}
              {!capacityOnly &&
                'Best overall also weighs speed, response delay and room for more context.'}
            </p>
          </details>
        )}
        {externalRecords.length > 0 && (
          <select
            aria-label="View a model imported this session"
            value={highlightedExternalId ?? ''}
            onChange={(e) => setHighlightedExternalId(e.target.value || null)}
          >
            <option value="">Session imports ({externalRecords.length})</option>
            {externalRecords.map((record) => (
              <option value={record.id} key={record.id}>
                {record.repoLabel}
              </option>
            ))}
          </select>
        )}
        <LabImportButton
          query={searchQuery}
          apply={({ spec, detectedNotes }) => onImportChange({ kind: 'add', spec, detectedNotes })}
        />
      </div>
      {highlights && (
        <div className="rc-import" aria-live="polite">
          <div>
            <strong>
              {highlights.model.basalt
                ? 'Basalt'
                : highlights.customSpec.localOnly
                  ? 'Local config'
                  : highlights.model.gguf
                    ? 'GGUF'
                    : 'Hugging Face'}{' '}
              · <bdi>{highlights.model.name}</bdi>
            </strong>
            <p>
              <bdi>{highlights.repoLabel}</bdi> · {formatParamsBadge(highlights.model)}
            </p>
            {imported && (
              <p>
                <b>{labels[labMemoryTier(imported.bestRecipe.simulation)]}</b> ·{' '}
                <RecipeSummary
                  simulation={imported.bestRecipe.simulation}
                  capacityOnly={capacityOnly}
                />
                {' · '}
                <MemorySummary entry={imported} />
              </p>
            )}
            {importedIssue && <p>{importedIssue.reason}</p>}
            {imported && (
              <p>
                {highlights.model.gguf || highlights.model.basalt
                  ? 'Runtime memory is estimated.'
                  : importFormatNote(imported.bestRecipe.simulation)}
              </p>
            )}
            {!!highlights.detectedNotes.length && (
              <details>
                <summary>Import details</summary>
                <ul>
                  {highlights.detectedNotes.map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
              </details>
            )}
          </div>
          <div>
            {highlightedIndex >= 0 && (
              <button
                type="button"
                className="rc-open"
                onClick={() => {
                  setPreferredTab(highlightedTab);
                  setVisibleLimit(Math.max(PAGE_STEP, highlightedIndex + 1));
                  requestAnimationFrame(() => {
                    const panel = document.getElementById(panelId);
                    // Desktop and mobile rows share the highlight. Focus the visible action.
                    const action = Array.from(
                      panel?.querySelectorAll<HTMLButtonElement>(
                        '[data-highlighted="true"] button',
                      ) ?? [],
                    ).find((button) => button.getClientRects().length);
                    action?.focus({ preventScroll: true });
                    action?.scrollIntoView({ block: 'center' });
                  });
                }}
              >
                View results
              </button>
            )}
            {imported
              ? openButton(imported.bestRecipe.simulation)
              : importedIssue && issueButton(importedIssue)}
            <button
              type="button"
              aria-label="Dismiss Hugging Face result banner"
              onClick={() => setHighlightedExternalId(null)}
            >
              ×
            </button>
          </div>
        </div>
      )}
      {!picks.length && !isFiltering && (
        <div className="rc-empty">
          <strong>No model fits this workload.</strong>
          <span>Try a shorter context or review the limits below.</span>
          <button type="button" className="rc-open" onClick={onEditWorkload}>
            Edit workload <ToolIcon name="arrow" />
          </button>
        </div>
      )}
      {picks.length > 0 && (
        <div
          className="rc-picks"
          role="group"
          aria-label="Recommended setups across all matching models"
        >
          {picks.map(({ labels: why, simulation: sim }) => (
            <article key={why.join()}>
              <div className="rc-pick-heading">
                <span>{why.join(' · ')}</span>
                {openButton(
                  sim,
                  'Open in Lab',
                  ', ' + why.join(' and ') + ', ' + sim.effectiveQuantLabel,
                )}
              </div>
              <h3>
                <bdi>{sim.model.name}</bdi>
              </h3>
              <p>
                <RecipeSummary simulation={sim} capacityOnly={capacityOnly} />
              </p>
              <p className="rc-reason">
                {useMatch(sim, useCase) && <>{USE_LABELS[useCase]} · </>}
                {why.includes('Most context')
                  ? `${contextName(sim.maxSafeContextTokens)} max context`
                  : why.includes('Highest quality')
                    ? `${capitalize(sim.model.capabilityTier)} tier · ${sim.config.kvPrecisionId.toUpperCase()} KV`
                    : why.includes('Fastest')
                      ? `${formatTtft(sim.ttftSeconds)} to first token`
                      : `${capitalize(sim.model.capabilityTier)} tier · ${formatContextLabel(sim.maxSafeContextTokens)} max`}
                {' · '}
                <span data-placement={labMemoryTier(sim)}>{labels[labMemoryTier(sim)]}</span>
              </p>
            </article>
          ))}
        </div>
      )}

      <div className="tw-catalog-filter">
        <div className="tw-catalog-sort">
          <label htmlFor={searchId} className="sr-only">
            Search ranked models by name, family, or engine
          </label>
          <input
            id={searchId}
            type="search"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              switchTab(null);
            }}
            placeholder="Search models"
          />
          <label htmlFor={sortSelectId}>Sort</label>
          <select
            id={sortSelectId}
            value={sort}
            disabled={activeTab === 'unavailable'}
            onChange={(e) => {
              setSortKey(e.target.value as CatalogSort);
              setVisibleLimit(PAGE_STEP);
            }}
          >
            <option value="recommended">Recommended</option>
            {!capacityOnly && <option value="speed">Speed</option>}
            <option value="context">Max context</option>
            <option value="size">Parameters</option>
          </select>
        </div>
        <details className="tw-filter">
          <summary>
            Filter by model tags{!capacityOnly && ', speed'} or context
            {useCaseFilter !== 'all' && ' · ' + capitalize(useCaseFilter)}
            {speedFilter > 0 && ' · ' + speedFilter + '+ tok/s'}
            {minContext > 0 && ' · ' + formatContextLabel(minContext) + '+'}
          </summary>
          <div className="rc-filter" role="group" aria-label="Filter by use case">
            <span>Model tag</span>
            {USE_CASE_CHIPS.map((chip) => (
              <button
                key={chip.id}
                type="button"
                aria-pressed={useCaseFilter === chip.id}
                onClick={() => {
                  setUseCaseFilter(chip.id);
                  switchTab(null);
                }}
              >
                {chip.label}
              </button>
            ))}
          </div>
          {!capacityOnly && (
            <div className="rc-filter" role="group" aria-label="Minimum decode speed">
              <span>Min speed{batchSize > 1 && ' per user'}</span>
              {[0, 10, 25, 60].map((speed) => (
                <button
                  key={speed}
                  type="button"
                  aria-pressed={minSpeed === speed}
                  onClick={() => {
                    setMinSpeed(speed);
                    switchTab(null);
                  }}
                >
                  {speed ? `${speed}+ tok/s` : 'Any'}
                </button>
              ))}
            </div>
          )}
          <div className="rc-filter" role="group" aria-label="Minimum safe context length">
            <span>Min supported context</span>
            {[0, 8192, 32768, 131072].map((length) => (
              <button
                key={length}
                type="button"
                aria-pressed={minContext === length}
                aria-label={
                  length
                    ? `${formatContextLabel(length)}, ${length.toLocaleString('en-US')} tokens`
                    : 'Any supported context'
                }
                onClick={() => {
                  setMinContext(length);
                  switchTab(null);
                }}
              >
                {length ? formatContextLabel(length) : 'Any'}
              </button>
            ))}
            <span>Filters the maximum safe context. Runs stay at {tested}.</span>
          </div>
        </details>
      </div>
      <div
        className="tw-catalog-tabs"
        role="tablist"
        aria-label="Model fit categories"
        onKeyDown={(e) => {
          const index = tabs.indexOf(activeTab);
          const next =
            e.key === 'ArrowLeft'
              ? (index + tabs.length - 1) % tabs.length
              : e.key === 'ArrowRight'
                ? (index + 1) % tabs.length
                : e.key === 'Home'
                  ? 0
                  : e.key === 'End'
                    ? tabs.length - 1
                    : -1;
          if (next < 0) return;
          e.preventDefault();
          switchTab(tabs[next]);
          document.getElementById(panelId + '-' + tabs[next])?.focus();
        }}
      >
        {tabs.map((tab) => (
          <button
            type="button"
            role="tab"
            key={tab}
            id={panelId + '-' + tab}
            tabIndex={activeTab === tab ? 0 : -1}
            aria-selected={activeTab === tab}
            aria-controls={panelId}
            onClick={() => switchTab(tab)}
          >
            <span>{labels[tab]}</span>
            <span>
              {filtered[tab].length}
              {isFiltering &&
                filtered[tab].length !== groups[tab].length &&
                `/${groups[tab].length}`}
            </span>
          </button>
        ))}
      </div>
      <div className="tw-catalog-status">
        <span role="status">
          {Math.min(activeCount, visibleLimit)} of {activeCount} models
          {activeTab === 'unavailable' ? (
            minContext || speedFilter ? (
              ' · Minimums only apply to setups that fit.'
            ) : (
              ' · Includes limits set by your workload.'
            )
          ) : (
            <>
              {!capacityOnly && <> · Estimated speed{batchSize > 1 && ' per user'}</>}
              {sort === 'recommended' &&
                useCase !== 'general' &&
                (visibleEntries.some((entry) => useMatch(entry.bestRecipe.simulation, useCase)) ? (
                  <> · {USE_LABELS[useCase]} first</>
                ) : (
                  <> · No {USE_LABELS[useCase].toLowerCase()} matches here</>
                ))}
              {activeTab === 'ssd' && ' · SSD access can slow generation.'}
            </>
          )}
        </span>
        {isFiltering && (
          <button type="button" onClick={clearAllFilters}>
            Reset filters
          </button>
        )}
      </div>
      <div role="tabpanel" id={panelId} aria-labelledby={panelId + '-' + activeTab}>
        {activeCount === 0 ? (
          <div className="rc-empty">
            <strong>
              {isFiltering ? 'No matching models in this group.' : 'No models in this group.'}
            </strong>
            {tabs
              .filter((tab) => tab !== activeTab && filtered[tab].length)
              .map((tab) => (
                <button type="button" className="rc-open" key={tab} onClick={() => switchTab(tab)}>
                  {labels[tab]} ({filtered[tab].length}) <ToolIcon name="arrow" />
                </button>
              ))}
            {isFiltering ? (
              <button className="rc-open" type="button" onClick={clearAllFilters}>
                Clear filters
              </button>
            ) : (
              <button className="rc-open" type="button" onClick={onEditWorkload}>
                Edit workload
              </button>
            )}
          </div>
        ) : activeTab === 'unavailable' ? (
          <ol className="rc-issues" aria-label="Unavailable models">
            {filtered.unavailable.slice(0, visibleLimit).map((issue) => (
              <li key={issue.model.id} data-highlighted={highlightedExternalId === issue.model.id}>
                <div>
                  <strong>
                    <bdi>{issue.model.name}</bdi>
                  </strong>
                  {recordsById.has(issue.model.id) && (
                    <p>
                      <bdi>{recordsById.get(issue.model.id)?.repoLabel}</bdi>
                    </p>
                  )}
                  <p>{issue.reason}</p>
                </div>
                {issueButton(issue)}
              </li>
            ))}
          </ol>
        ) : (
          <>
            <table className="rc-table hidden lg:table">
              <thead>
                <tr>
                  <th scope="col">#</th>
                  <th scope="col">Model</th>
                  <th scope="col">Serving engine &amp; format</th>
                  {!capacityOnly && <th scope="col">Speed / first token</th>}
                  <th scope="col">Memory</th>
                  <th scope="col">Tested / max context</th>
                  <th scope="col">
                    <span className="sr-only">Action</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {visibleEntries.map((entry, idx) => {
                  const sim = entry.bestRecipe.simulation;
                  const { model } = entry;
                  const showSpeed = canShowSpeed(model, capacityOnly);
                  const record = recordsById.get(model.id);
                  const specTag = showSpeed && formatSpecBadge(entry);
                  return (
                    <tr key={model.id} data-highlighted={model.id === highlightedExternalId}>
                      <td>{idx + 1}</td>
                      <th scope="row">
                        <strong>
                          <bdi>{model.name}</bdi>
                        </strong>
                        {record && (
                          <p>
                            <bdi>{record.repoLabel}</bdi>
                          </p>
                        )}
                        <p>
                          {capitalize(model.capabilityTier)} · {formatParamsBadge(model)}
                        </p>
                        <p>{model.useCases.map(capitalize).join(' · ')}</p>
                      </th>
                      <td>
                        <strong>
                          {sim.engine.shortLabel} · {sim.effectiveQuantLabel}
                        </strong>
                        <p>
                          KV {sim.config.kvPrecisionId.toUpperCase()}
                          {specTag && ' · ' + specTag}
                        </p>
                        {entry.streamingMethodLabel && <p>{entry.streamingMethodLabel}</p>}
                      </td>
                      {!capacityOnly && (
                        <td>
                          {showSpeed ? (
                            <>
                              <strong>{formatTokPerSec(sim.estimatedTokPerSec)} tok/s</strong>
                              <p>{formatTtft(sim.ttftSeconds)}</p>
                            </>
                          ) : (
                            'Architecture only'
                          )}
                        </td>
                      )}
                      <td>
                        <MemorySummary entry={entry} />
                      </td>
                      <td>
                        <strong
                          title={sim.config.contextLength.toLocaleString('en-US') + ' tokens'}
                        >
                          {contextName(sim.config.contextLength)}
                        </strong>
                        <p>{formatContextLabel(sim.maxSafeContextTokens)} max</p>
                      </td>
                      <td>{openButton(sim)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <ol className="tw-catalog-rows lg:hidden" aria-label="Ranked models">
              {visibleEntries.map((entry, idx) => {
                const sim = entry.bestRecipe.simulation;
                const { model } = entry;
                const record = recordsById.get(model.id);
                const showSpeed = canShowSpeed(model, capacityOnly);
                const specTag = showSpeed && formatSpecBadge(entry);
                return (
                  <li key={model.id} data-highlighted={model.id === highlightedExternalId}>
                    <div className="tw-catalog-model">
                      <h3>
                        <span>{idx + 1}.</span> <bdi>{model.name}</bdi>
                      </h3>
                      {showSpeed && (
                        <strong>{formatTokPerSec(sim.estimatedTokPerSec)} tok/s</strong>
                      )}
                    </div>
                    <p>
                      {sim.engine.shortLabel} · {sim.effectiveQuantLabel} ·{' '}
                      {sim.config.kvPrecisionId.toUpperCase()} KV ·{' '}
                      {contextName(sim.config.contextLength)} context
                    </p>
                    <div className="tw-catalog-row-actions">
                      <details>
                        <summary>
                          Details <span className="sr-only">for {model.name}</span>
                        </summary>
                        {record && (
                          <p>
                            <bdi>{record.repoLabel}</bdi>
                          </p>
                        )}
                        <dl>
                          <div>
                            <dt>Memory</dt>
                            <dd>
                              <MemorySummary entry={entry} />
                            </dd>
                          </div>
                          {entry.streamingMethodLabel && (
                            <div>
                              <dt>Streaming</dt>
                              <dd>{entry.streamingMethodLabel}</dd>
                            </div>
                          )}
                          {showSpeed && (
                            <div>
                              <dt>First token</dt>
                              <dd>{formatTtft(sim.ttftSeconds)}</dd>
                            </div>
                          )}
                          <div>
                            <dt>Max context</dt>
                            <dd>{formatContextLabel(sim.maxSafeContextTokens)}</dd>
                          </div>
                          {specTag && (
                            <div>
                              <dt>Speculation</dt>
                              <dd>{specTag}</dd>
                            </div>
                          )}
                          <div>
                            <dt>Capability</dt>
                            <dd>{capitalize(model.capabilityTier)}</dd>
                          </div>
                          <div>
                            <dt>Parameters</dt>
                            <dd>{formatParamsBadge(model)}</dd>
                          </div>
                          {model.useCases.length > 0 && (
                            <div>
                              <dt>Use cases</dt>
                              <dd>{model.useCases.map(capitalize).join(', ')}</dd>
                            </div>
                          )}
                        </dl>
                      </details>
                      {openButton(sim)}
                    </div>
                  </li>
                );
              })}
            </ol>
          </>
        )}
        {remainingCount > 0 && (
          <div className="rc-pagination">
            <button
              type="button"
              className="tw-action tw-bordered"
              onClick={() => setVisibleLimit((prev) => prev + PAGE_STEP)}
            >
              Show {Math.min(PAGE_STEP, remainingCount)} more ({remainingCount} remaining)
            </button>
            {remainingCount > PAGE_STEP && (
              <button
                type="button"
                className="tw-action"
                onClick={() => setVisibleLimit(activeCount)}
              >
                Show all ({activeCount})
              </button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

const USE_LABELS: Record<CatalogUse, string> = {
  general: 'General',
  documents: 'Long context',
  coding: 'Coding',
  reasoning: 'Reasoning',
  chat: 'General chat',
};

function capitalize(value: string) {
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function RecipeSummary({
  simulation: sim,
  capacityOnly,
}: {
  simulation: RigSimulationResult;
  capacityOnly: boolean;
}) {
  return (
    <>
      {sim.engine.shortLabel} · {sim.effectiveQuantLabel}
      {canShowSpeed(sim.model, capacityOnly) ? (
        <>
          {' '}
          ·{' '}
          <strong>
            ~{formatTokPerSec(sim.estimatedTokPerSec)} tok/s
            {(sim.config.batchSize ?? 1) > 1 && ' per user'}
          </strong>
        </>
      ) : (
        <> · {contextName(sim.config.contextLength)} context</>
      )}
    </>
  );
}

function MemorySummary({ entry }: { entry: RankedModelEntry }) {
  const sim = entry.bestRecipe.simulation;
  const { topology } = sim;
  const device = topology.isCpuOnlyRig ? sim.requiredHostRamGB : sim.totalVramUsedGB;
  return (
    <span className="rc-memory">
      <span>
        {memoryPool(topology)} {round1(device)} GiB
      </span>
      {!topology.isCpuOnlyRig && !topology.isUnifiedRig && entry.hostUsedGB > 0.05 && (
        <span>RAM {round1(entry.hostUsedGB)} GiB</span>
      )}
      {entry.ssdSpillGB > 0.05 && <span>SSD {round1(entry.ssdSpillGB)} GiB</span>}
    </span>
  );
}

export default Mode2CatalogRankerView;
