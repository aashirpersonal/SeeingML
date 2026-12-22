// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useDeferredValue, useEffect, useId, useMemo, useRef, useState } from 'react';
import { AMAZON_REGIONS, type AmazonRegionId } from '../../../lib/data/affiliateConfig';
import {
  MODEL_FAMILY_TABS,
  MODEL_PRESETS,
  formatContextLabel,
  round1,
  type ModelPreset,
} from '../../../lib/utils/llmVramEngine';
import type { LabMemoryPreference } from '@lib/utils/labMemory';
import type {
  RigSimulationResult,
  RigSpec,
  SpeculativeWorkload,
} from '../../../lib/utils/rigPhysicsEngine';
import type { RigCostSettings } from '@lib/utils/rigLabQuery';
import {
  findCostCandidates,
  priceCostCandidates,
  type QualifyingRetailOption,
  type QualifyingVpsOption,
} from '../../../lib/utils/rigCostSolver';
import { RigMiniSchematic } from './RigMiniSchematic';
import './RigComparison.css';

export interface Mode3CostComparisonViewProps {
  readonly selectedModel: ModelPreset;
  readonly onSelectModel: (modelId: string) => void;
  readonly targetContext: number;
  readonly promptTokens: number;
  readonly batchSize: number;
  readonly electricityUsdPerKwh: number;
  readonly onChangeElectricityUsdPerKwh: (val: number) => void;
  readonly speculativePreference: 'auto' | 'off';
  readonly memoryPreference: LabMemoryPreference;
  readonly speculativeWorkload: SpeculativeWorkload;
  readonly costSettings: RigCostSettings;
  readonly onChangeCostSettings: (patch: Partial<RigCostSettings>) => void;
  readonly onLoadRigOntoBench: (
    nextRig: RigSpec,
    model: ModelPreset,
    simulation: RigSimulationResult,
  ) => void;
}

type ComparisonTableTab = 'vps' | 'retail';

const SPEED_TARGETS: readonly number[] = [10, 15, 30, 60];
const CHART_MONTH_PRESETS: readonly number[] = [6, 12, 24, 36];

const SVG_W = 640;
const SVG_H = 240;
const PAD_L = 66;
const PAD_R = 24;
const PAD_T = 26;
const PAD_B = 36;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;

function r1(v: number): number {
  return Number(v.toFixed(1));
}

function formatUsd(val: number, decimals = 0): string {
  return `$${val.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`;
}

function formatAxisUsd(val: number): string {
  if (val >= 10000) return `$${(val / 1000).toFixed(0)}k`;
  if (val >= 1000) {
    const k = val / 1000;
    return Number.isInteger(k) ? `$${k}k` : `$${k.toFixed(1)}k`;
  }
  return `$${Math.round(val)}`;
}

function formatTok(val: number): string {
  return val >= 100 ? `${Math.round(val)}` : `${val.toFixed(1)}`;
}

function formatTtft(seconds: number): string {
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 10) return `${seconds.toFixed(2)} s`;
  return `${seconds.toFixed(1)} s`;
}

function shortFamilyLabel(fam: string): string {
  switch (fam) {
    case 'All':
      return `All (${MODEL_PRESETS.length})`;
    case 'Meta Llama':
      return 'Llama';
    case 'Alibaba Qwen':
      return 'Qwen';
    case 'Google Gemma':
      return 'Gemma';
    case 'NVIDIA Nemotron':
      return 'Nemotron';
    case 'Mistral AI':
      return 'Mistral';
    case 'Kimi & Frontier CN':
      return 'Kimi / CN';
    case 'Frontier MoE':
      return 'Frontier';
    case 'OpenAI & Phi':
      return 'OpenAI / Phi';
    case 'Edge & Hybrid SSM':
      return 'Edge / SSM';
    case 'Global Open-Weight':
      return 'Global';
    default:
      return fam;
  }
}

function detectAmazonRegionFromLanguage(lang: string): AmazonRegionId {
  const lower = lang.toLowerCase();
  if (lower.startsWith('en-gb') || lower.startsWith('cy') || lower.startsWith('gd')) {
    return 'uk';
  }
  if (lower.startsWith('en-ca') || lower.startsWith('fr-ca')) {
    return 'ca';
  }
  const euPrefixes = [
    'de',
    'fr',
    'es',
    'it',
    'nl',
    'pl',
    'sv',
    'da',
    'fi',
    'pt',
    'cs',
    'ro',
    'hu',
    'el',
    'bg',
    'sk',
    'hr',
    'lt',
    'lv',
    'et',
    'sl',
  ];
  if (euPrefixes.some((p) => lower === p || lower.startsWith(`${p}-`))) {
    return 'de';
  }
  return 'us';
}

function formatBuildCategoryLabel(cat: QualifyingRetailOption['build']['category']): string {
  switch (cat) {
    case 'budget_gpu':
      return 'Budget GPU';
    case 'midrange_gpu':
      return 'Mid-Range GPU';
    case 'enthusiast_gpu':
      return 'Enthusiast GPU';
    case 'workstation_gpu':
      return 'Workstation GPU';
    case 'apple_unified':
      return 'Apple Unified';
    case 'unified_ai_desktop':
      return 'AI Desktop';
    case 'cpu_ddr5':
      return 'CPU DDR5';
  }
}

function formatPlanHardwareLine(opt: QualifyingVpsOption): string {
  const { plan, winningRecipe } = opt;
  const gpus = winningRecipe.simulation.topology.activeGpuSlots;
  if (gpus.length > 0) {
    const countPrefix = gpus.length > 1 ? `${gpus.length}x ` : '';
    return `${countPrefix}${gpus[0].gpu.shortName} (${Math.round(winningRecipe.simulation.topology.totalRawVramGB)} GiB VRAM) + ${plan.ramGB} GB RAM`;
  }
  return `${plan.vcpuCount} ${plan.isDedicatedCpu ? 'Dedicated' : 'Shared'} vCPU + ${plan.ramGB} GB RAM`;
}

function hasPcie3Caveat(opt: QualifyingVpsOption): boolean {
  const overrides = opt.plan.rig.cpuOverrides;
  if (overrides?.hostPcieGen === 3) return true;
  return opt.plan.rig.gpus.some((g) => g.linkType?.startsWith('pcie3'));
}

function hasRenewalJump(opt: QualifyingVpsOption): boolean {
  return opt.billing.prepaidMonths > 0 && opt.billing.laterRate > opt.billing.firstRate;
}

export function Mode3CostComparisonView({
  selectedModel,
  onSelectModel,
  targetContext,
  promptTokens,
  batchSize,
  electricityUsdPerKwh,
  onChangeElectricityUsdPerKwh,
  speculativePreference,
  memoryPreference,
  speculativeWorkload,
  costSettings,
  onChangeCostSettings,
  onLoadRigOntoBench,
}: Mode3CostComparisonViewProps) {
  const { minTokPerSec, pricingMode, includeElectricity, dutyCyclePct, horizonMonths } =
    costSettings;
  const amazonRegion = costSettings.amazonRegion ?? 'us';
  const [activeTableTab, setActiveTableTab] = useState<ComparisonTableTab>('vps');
  const [inspectedMonth, setInspectedMonth] = useState(horizonMonths);
  // Back/Forward can restore another decision horizon without remounting this view.
  useEffect(() => setInspectedMonth(horizonMonths), [horizonMonths]);

  // Searchable model picker local UI state
  const [pickerOpen, setPickerOpen] = useState<boolean>(false);
  const [pickerQuery, setPickerQuery] = useState<string>('');
  const [pickerFamily, setPickerFamily] = useState<string>('Popular');
  const pickerWrapRef = useRef<HTMLDivElement | null>(null);
  const pickerSearchRef = useRef<HTMLInputElement | null>(null);

  const pickerSearchId = useId();
  const regionNoteId = useId();
  const kwhSliderId = useId();
  const dutySliderId = useId();
  const chartMonthSliderId = useId();
  const chartClipId = useId();
  const vpsTabId = useId();
  const retailTabId = useId();
  const tablePanelId = useId();

  // SSR-safe automatic region detection on client mount unless manually overridden
  useEffect(() => {
    if (costSettings.amazonRegion !== null) return;
    if (typeof navigator !== 'undefined' && navigator.language) {
      const detected = detectAmazonRegionFromLanguage(navigator.language);
      onChangeCostSettings({ amazonRegion: detected });
    }
  }, [costSettings.amazonRegion, onChangeCostSettings]);

  // Close searchable model dropdown on Escape or outside pointer click
  useEffect(() => {
    if (!pickerOpen) return;
    pickerSearchRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPickerOpen(false);
    };
    const onPointer = (e: PointerEvent) => {
      if (pickerWrapRef.current && !pickerWrapRef.current.contains(e.target as Node)) {
        setPickerOpen(false);
      }
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onPointer);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onPointer);
    };
  }, [pickerOpen]);

  const deferredMinSpeed = useDeferredValue(minTokPerSec);
  const deferredPickerQuery = useDeferredValue(pickerQuery);

  const filteredPickerModels = useMemo(() => {
    const q = deferredPickerQuery.trim().toLowerCase();
    const tokens = q ? q.split(/[\s/_,-]+/).filter(Boolean) : [];
    return MODEL_PRESETS.filter((m) => {
      if (tokens.length > 0) {
        const hay =
          `${m.name} ${m.shortName} ${m.aliases ?? ''} ${m.family} ${m.architectureNote} ${m.hfRepoId ?? ''} ${m.id}`.toLowerCase();
        return tokens.every((t) => hay.includes(t));
      }
      if (pickerFamily === 'Popular') return Boolean(m.isFeatured) || m.id === selectedModel.id;
      if (pickerFamily === 'All') return true;
      return m.family === pickerFamily;
    });
  }, [deferredPickerQuery, pickerFamily, selectedModel.id]);

  const candidates = useMemo(
    () =>
      findCostCandidates(selectedModel, {
        targetContext,
        minTokPerSec: deferredMinSpeed,
        promptTokens,
        batchSize,
        speculativePreference,
        memoryPreference,
        speculativeWorkload,
      }),
    [
      selectedModel,
      targetContext,
      deferredMinSpeed,
      promptTokens,
      batchSize,
      speculativePreference,
      memoryPreference,
      speculativeWorkload,
    ],
  );

  const comparison = useMemo(
    () =>
      priceCostCandidates(candidates, {
        electricityUsdPerKwh,
        dutyCycleFraction: dutyCyclePct / 100,
        includeElectricity,
        pricingMode,
        horizonMonths,
        amazonRegion,
      }),
    [
      candidates,
      electricityUsdPerKwh,
      dutyCyclePct,
      includeElectricity,
      pricingMode,
      horizonMonths,
      amazonRegion,
    ],
  );

  const activeRegionSpec = useMemo(
    () => AMAZON_REGIONS.find((r) => r.id === amazonRegion) ?? AMAZON_REGIONS[0],
    [amazonRegion],
  );

  // TCO SVG chart math (deterministic rounded coordinates for 0 hydration mismatch)
  const chartGeometry = useMemo(() => {
    const curve = comparison.tcoCurve;
    if (curve.length === 0) return null;

    let maxUsd = 100;
    for (const pt of curve) {
      if (pt.vpsCumulativeUsd > maxUsd) maxUsd = pt.vpsCumulativeUsd;
      if (pt.retailCumulativeUsd > maxUsd) maxUsd = pt.retailCumulativeUsd;
    }

    // Round chart Y ceiling to a clean tick multiple
    const roughStep = maxUsd / 4;
    const magnitude = Math.pow(10, Math.floor(Math.log10(Math.max(1, roughStep))));
    const niceMult =
      roughStep / magnitude <= 1
        ? 1
        : roughStep / magnitude <= 2
          ? 2
          : roughStep / magnitude <= 5
            ? 5
            : 10;
    const yStep = niceMult * magnitude;
    const yMax = Math.ceil((maxUsd * 1.08) / yStep) * yStep;

    const yTicks: number[] = [];
    for (let v = 0; v <= yMax + 0.001; v += yStep) {
      yTicks.push(Math.round(v));
      if (yTicks.length >= 6) break;
    }

    const xOf = (month: number): number => r1(PAD_L + (month / 36) * PLOT_W);
    const yOf = (usd: number): number => r1(PAD_T + PLOT_H - (usd / Math.max(1, yMax)) * PLOT_H);

    const vpsPath = curve
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${xOf(pt.month)},${yOf(pt.vpsCumulativeUsd)}`)
      .join(' ');
    const retailPath = curve
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${xOf(pt.month)},${yOf(pt.retailCumulativeUsd)}`)
      .join(' ');

    return {
      yMax,
      yTicks,
      xOf,
      yOf,
      vpsPath,
      retailPath,
      crossover: comparison.crossover,
    };
  }, [comparison.tcoCurve, comparison.crossover]);

  const kwhCents = Math.round(electricityUsdPerKwh * 100);
  const inspectedPoint = comparison.tcoCurve[Math.max(0, Math.min(36, inspectedMonth))] ?? null;

  const { bestVps, fastestVps, bestRetail, breakEvenMonths } = comparison;

  function handleChartPointerMove(e: React.PointerEvent<SVGRectElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    setInspectedMonth(Math.round(frac * 36));
  }

  return (
    <section
      className="tw-cost-planner flex flex-col gap-5"
      aria-label="24/7 Monthly VPS vs Buy New Retail Hardware Planner"
    >
      <div className="tw-cost-result">
        <h2>
          {horizonMonths} months · {selectedModel.shortName} · USD
        </h2>
        <p role="status">{comparison.verdictSummary}</p>
      </div>
      {/* Top Control Panel: Model Picker + Speed, Billing, Electricity & Amazon Region */}
      <div className="flex flex-col gap-4 rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_86%,transparent)] p-4 shadow-xs backdrop-blur-xl">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Searchable Model Picker */}
          <div ref={pickerWrapRef} className="relative flex flex-col gap-1.5 lg:col-span-6">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Model
            </span>
            <button
              type="button"
              aria-expanded={pickerOpen}
              aria-haspopup="listbox"
              onClick={() => setPickerOpen((v) => !v)}
              className="flex min-h-[44px] w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-left transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="truncate text-sm font-semibold text-[var(--color-text)]">
                    {selectedModel.name}
                  </span>
                  {selectedModel.isMoE && (
                    <span className="rounded bg-[var(--color-domain-7)]/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--color-domain-7)]">
                      MoE
                    </span>
                  )}
                  <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                    {round1(selectedModel.totalParamsB)}B
                    {selectedModel.isMoE ? ` (A${round1(selectedModel.activeParamsB)}B)` : ''}
                  </span>
                </div>
                <span className="block truncate font-mono text-[11px] text-[var(--color-text-subtle)]">
                  Target context: {formatContextLabel(comparison.options.targetContext)} | Prompt:{' '}
                  {formatContextLabel(comparison.options.promptTokens)} | Batch{' '}
                  {comparison.options.batchSize}
                </span>
              </div>
              <svg
                width="16"
                height="16"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
                className={`shrink-0 text-[var(--color-text-muted)] transition-transform ${pickerOpen ? 'rotate-180' : ''}`}
              >
                <path
                  d="M4 6l4 4 4-4"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </button>

            {pickerOpen && (
              <div className="absolute left-0 right-0 top-[70px] z-40 flex max-h-[360px] flex-col overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] shadow-2xl">
                <div className="border-b border-[var(--color-border-subtle)] p-2.5">
                  <label htmlFor={pickerSearchId} className="sr-only">
                    Search models for cost comparison
                  </label>
                  <input
                    ref={pickerSearchRef}
                    id={pickerSearchId}
                    type="search"
                    value={pickerQuery}
                    onChange={(e) => setPickerQuery(e.target.value)}
                    placeholder={`Search all ${MODEL_PRESETS.length} models (e.g. Llama 3.3 70B, Qwen 4, DeepSeek, Gemma 4)...`}
                    className="min-h-[36px] w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1.5 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none"
                  />
                  <div className="mt-2 flex flex-wrap gap-1">
                    {MODEL_FAMILY_TABS.map((fam) => {
                      const active = !pickerQuery.trim() && pickerFamily === fam;
                      return (
                        <button
                          key={fam}
                          type="button"
                          onClick={() => {
                            setPickerFamily(fam);
                            setPickerQuery('');
                          }}
                          className={`min-h-[24px] cursor-pointer rounded-full px-2 py-0.5 text-[11px] font-medium transition-colors ${
                            active
                              ? 'bg-[var(--tw-accent)] text-[var(--tw-control)]'
                              : 'bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                          }`}
                        >
                          {shortFamilyLabel(fam)}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div role="listbox" aria-label="Models" className="overflow-y-auto p-1.5">
                  {filteredPickerModels.length === 0 ? (
                    <p className="p-3 text-center text-xs text-[var(--color-text-muted)]">
                      No models match "{pickerQuery}".
                    </p>
                  ) : (
                    filteredPickerModels.map((preset) => {
                      const isSelected = preset.id === selectedModel.id;
                      return (
                        <button
                          key={preset.id}
                          type="button"
                          role="option"
                          aria-selected={isSelected}
                          onClick={() => {
                            onSelectModel(preset.id);
                            setPickerOpen(false);
                            setPickerQuery('');
                          }}
                          className={`flex min-h-[38px] w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] px-2.5 py-1.5 text-left transition-colors ${
                            isSelected
                              ? 'bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                              : 'text-[var(--color-text)] hover:bg-[var(--color-bg)]'
                          }`}
                        >
                          <div className="min-w-0 flex-1">
                            <div className="truncate text-xs font-semibold">{preset.name}</div>
                            <div className="truncate font-mono text-[10px] text-[var(--color-text-subtle)]">
                              {preset.architectureNote}
                            </div>
                          </div>
                          <span className="shrink-0 font-mono text-[11px] text-[var(--color-text-muted)]">
                            {round1(preset.totalParamsB)}B
                          </span>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Minimum speed */}
          <div className="flex flex-col gap-1.5 lg:col-span-3">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Minimum speed
            </span>
            <div
              className="grid grid-cols-4 gap-1.5"
              role="group"
              aria-label="Minimum target speed"
            >
              {SPEED_TARGETS.map((spd) => {
                const active = minTokPerSec === spd;
                return (
                  <button
                    key={spd}
                    type="button"
                    aria-pressed={active}
                    onClick={() => onChangeCostSettings({ minTokPerSec: spd })}
                    className={`min-h-[44px] cursor-pointer rounded-[var(--radius-md)] border px-2 py-1.5 font-mono text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--tw-accent)] text-[var(--tw-control)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {spd}+
                  </button>
                );
              })}
            </div>
            <span className="text-[11px] text-[var(--color-text-subtle)]">
              Minimum tok/s at {formatContextLabel(comparison.options.targetContext)} (4-bit+
              quality)
            </span>
          </div>

          {/* Amazon Region Switcher */}
          <div className="flex flex-col gap-1.5 lg:col-span-3">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Amazon store links
            </span>
            <div
              className="grid grid-cols-4 gap-1.5"
              role="group"
              aria-label="Amazon store region"
              aria-describedby={regionNoteId}
            >
              {AMAZON_REGIONS.map((reg) => {
                const active = amazonRegion === reg.id;
                const shortBtn = reg.id === 'de' ? 'DE' : reg.label;
                return (
                  <button
                    key={reg.id}
                    type="button"
                    aria-pressed={active}
                    aria-label={`${shortBtn}, ${reg.domain}`}
                    onClick={() => onChangeCostSettings({ amazonRegion: reg.id })}
                    className={`min-h-[44px] cursor-pointer rounded-[var(--radius-md)] border px-2 py-1.5 font-mono text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {shortBtn}
                  </button>
                );
              })}
            </div>
            <p
              id={regionNoteId}
              className="text-xs leading-relaxed text-[var(--color-text-muted)]"
              role="status"
            >
              Region changes only the links to {activeRegionSpec.domain}. All estimates stay in USD.
            </p>
          </div>
        </div>

        {/* Row 2: Billing Mode Toggle + 24/7 Electricity Controls */}
        <div className="grid grid-cols-1 gap-4 border-t border-[var(--color-border-subtle)] pt-3.5 lg:grid-cols-12">
          {/* VPS Billing Mode Toggle */}
          <div className="flex flex-col gap-2 lg:col-span-5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Rental billing
            </span>
            <div
              className="grid grid-cols-1 gap-1.5 sm:grid-cols-2"
              role="group"
              aria-label="VPS billing term"
            >
              <button
                type="button"
                aria-pressed={pricingMode === 'standard'}
                onClick={() => onChangeCostSettings({ pricingMode: 'standard' })}
                className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-left text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                  pricingMode === 'standard'
                    ? 'border-[var(--color-accent)] bg-[var(--tw-accent)] text-[var(--tw-control)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                1-Month No-Commit (Standard)
              </button>
              <button
                type="button"
                aria-pressed={pricingMode === 'promo'}
                onClick={() => onChangeCostSettings({ pricingMode: 'promo' })}
                className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-left text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                  pricingMode === 'promo'
                    ? 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)] text-[var(--tw-control)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-5)] hover:text-[var(--color-text)]'
                }`}
              >
                Multi-Month Promo (12-24 mo)
              </button>
            </div>
            {pricingMode === 'promo' && (
              <p className="rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/45 bg-[var(--color-warning-subtle)] px-2.5 py-1.5 text-[11px] leading-snug text-[var(--color-text)]">
                Promos require 12 or 24 months upfront, then renew at the listed rate. Standard
                rates apply when the promo term exceeds your comparison period.
              </p>
            )}
            <span className="mt-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Rank rentals and new purchases by total cost over
            </span>
            <div role="group" aria-label="Comparison period" className="grid grid-cols-4 gap-1.5">
              {CHART_MONTH_PRESETS.map((months) => (
                <button
                  key={months}
                  type="button"
                  aria-pressed={horizonMonths === months}
                  onClick={() => {
                    onChangeCostSettings({ horizonMonths: months });
                  }}
                  className="min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-1 text-xs font-semibold aria-pressed:border-[var(--color-accent)] aria-pressed:bg-[var(--color-accent-subtle)] aria-pressed:text-[var(--color-accent-text)]"
                >
                  {months} mo
                </button>
              ))}
            </div>
          </div>

          {/* 24/7 Electricity Controls */}
          <div className="flex flex-col gap-2 lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Electricity for local hardware
              </span>
              <button
                type="button"
                role="switch"
                aria-checked={includeElectricity}
                onClick={() => onChangeCostSettings({ includeElectricity: !includeElectricity })}
                className={`inline-flex min-h-[30px] cursor-pointer items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                  includeElectricity
                    ? 'border-[var(--color-domain-4)]/60 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    includeElectricity
                      ? 'bg-[var(--color-domain-4)]'
                      : 'bg-[var(--color-text-subtle)]'
                  }`}
                  aria-hidden="true"
                />
                {includeElectricity ? 'Electricity Included' : 'Electricity Excluded ($0/mo)'}
              </button>
            </div>

            <div
              className={`grid grid-cols-1 gap-3 sm:grid-cols-2 ${includeElectricity ? '' : 'opacity-50'}`}
            >
              <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
                <div className="flex items-center justify-between text-xs">
                  <label
                    htmlFor={kwhSliderId}
                    className="font-medium text-[var(--color-text-muted)]"
                  >
                    Electricity rate (USD)
                  </label>
                  <span className="font-mono font-semibold text-[var(--color-text)] tabular-nums">
                    ${(kwhCents / 100).toFixed(2)}/kWh
                  </span>
                </div>
                <input
                  id={kwhSliderId}
                  type="range"
                  min={1}
                  max={100}
                  step={1}
                  disabled={!includeElectricity}
                  value={kwhCents}
                  aria-valuetext={`${(kwhCents / 100).toFixed(2)} USD per kilowatt-hour`}
                  onChange={(e) => onChangeElectricityUsdPerKwh(Number(e.target.value) / 100)}
                  className="vdb-range mt-2 w-full"
                />
                <div className="mt-0.5 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
                  <span>$0.01</span>
                  <span>$1.00</span>
                </div>
              </div>

              <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
                <div className="flex items-center justify-between text-xs">
                  <label
                    htmlFor={dutySliderId}
                    className="font-medium text-[var(--color-text-muted)]"
                  >
                    Time at active load
                  </label>
                  <span className="font-mono font-semibold text-[var(--color-text)] tabular-nums">
                    {dutyCyclePct}% load / {100 - dutyCyclePct}% idle
                  </span>
                </div>
                <input
                  id={dutySliderId}
                  type="range"
                  min={10}
                  max={100}
                  step={5}
                  disabled={!includeElectricity}
                  value={dutyCyclePct}
                  onChange={(e) => onChangeCostSettings({ dutyCyclePct: Number(e.target.value) })}
                  className="vdb-range mt-2 w-full"
                />
                <div className="mt-0.5 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
                  <span>10% (bursty personal)</span>
                  <span>100% (saturated 24/7)</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Honest Empty State when NEITHER side qualifies */}
      {!bestVps && !bestRetail ? (
        <div className="rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_86%,transparent)] p-6 text-center shadow-xs backdrop-blur-xl">
          <h3 className="text-base font-semibold text-[var(--color-text)]">
            No single-node VPS plan or new retail build reached {minTokPerSec} tok/s
          </h3>
          <p className="mx-auto mt-2 max-w-xl text-xs leading-relaxed text-[var(--color-text-muted)]">
            {selectedModel.name} at {formatContextLabel(comparison.options.targetContext)} context
            with 4-bit+ quality exceeds single-node bandwidth or VRAM limits at {minTokPerSec}{' '}
            tok/s. Lower the minimum speed target or reduce the Lab target context to see qualifying
            setups.
          </p>
          {minTokPerSec > 10 && (
            <div className="mt-4 flex flex-wrap justify-center gap-2">
              <button
                type="button"
                onClick={() => onChangeCostSettings({ minTokPerSec: 10 })}
                className="min-h-[38px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--tw-accent)] px-4 py-2 text-xs font-semibold text-[var(--tw-control)] hover:underline focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                Try Min Speed: 10 tok/s
              </button>
            </div>
          )}
        </div>
      ) : (
        <>
          {/* Outcome-First Side-by-Side Verdict Cards */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Lowest-cost qualifying rental */}
            <article className="flex flex-col justify-between gap-4 rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_88%,transparent)] p-4 shadow-xs backdrop-blur-xl sm:p-5">
              <div className="flex flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-domain-5)]/50 bg-[var(--color-warning-subtle)] px-2.5 py-0.5 font-mono text-[11px] font-bold uppercase tracking-wider text-[var(--color-domain-5)]">
                    Lowest {horizonMonths}-month rental cost (USD)
                  </span>
                  {bestVps && (
                    <span
                      className={`rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                        bestVps.isDedicatedCpu
                          ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                          : 'border-[var(--color-domain-5)]/50 bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
                      }`}
                    >
                      {bestVps.isDedicatedCpu
                        ? 'Dedicated CPU'
                        : `Shared vCPU (${Math.round(bestVps.plan.vcpuShareDerating * 100)}% sustained)`}
                    </span>
                  )}
                </div>

                {bestVps ? (
                  <>
                    <div>
                      <h3 className="text-lg font-bold leading-snug text-[var(--color-text)]">
                        Get ~{formatTok(bestVps.winningRecipe.simulation.estimatedTokPerSec)} tok/s
                        24/7 for{' '}
                        <span className="font-mono text-[var(--color-domain-5)]">
                          {formatUsd(bestVps.effectiveMonthlyUsd, 2)}/mo on average
                        </span>
                      </h3>
                      <p className="mt-1 text-xs font-semibold text-[var(--color-text-muted)]">
                        {bestVps.provider.shortName}: {bestVps.plan.planName}
                      </p>
                      <p className="mt-1 text-xs text-[var(--color-text-muted)]">
                        {bestVps.prepaidUsd !== null
                          ? `${formatUsd(bestVps.prepaidUsd, 2)} upfront for ${bestVps.billing.prepaidMonths} months. Then ${formatUsd(bestVps.plan.renewalMonthlyUsd, 2)}/mo.`
                          : 'Standard monthly billing.'}{' '}
                        Catalog prices from {bestVps.plan.verifiedDate}.
                      </p>
                    </div>

                    {/* Side-by-Side 2D Hardware Schematic of Winning VPS Server */}
                    <RigMiniSchematic
                      rig={bestVps.plan.rig}
                      topology={bestVps.winningRecipe.simulation.topology}
                      simulation={bestVps.winningRecipe.simulation}
                      badgeLabel={`${bestVps.provider.shortName.toUpperCase()} VPS`}
                      accentTone="amber"
                    />

                    {/* Key Metrics Grid */}
                    <div className="grid grid-cols-2 gap-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 font-mono text-xs tabular-nums">
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Standard 1-Mo Rate
                        </span>
                        <span className="font-bold text-[var(--color-text)]">
                          {formatUsd(bestVps.standardMonthlyUsd, 2)}/mo
                        </span>
                      </div>
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Renewal Rate
                        </span>
                        <span
                          className={`font-bold ${
                            hasRenewalJump(bestVps)
                              ? 'text-[var(--color-domain-5)]'
                              : 'text-[var(--color-text)]'
                          }`}
                        >
                          {formatUsd(bestVps.plan.renewalMonthlyUsd, 2)}/mo
                        </span>
                      </div>
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Suggested setup
                        </span>
                        <span className="font-semibold text-[var(--color-text)]">
                          {bestVps.winningRecipe.simulation.engine.shortLabel} (
                          {bestVps.winningRecipe.simulation.effectiveQuantLabel})
                        </span>
                        <span className="block text-[10px] text-[var(--color-text-subtle)]">
                          TTFT {formatTtft(bestVps.winningRecipe.simulation.ttftSeconds)} | KV{' '}
                          {bestVps.winningRecipe.simulation.config.kvPrecisionId.toUpperCase()}
                        </span>
                      </div>
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Term &amp; Promo
                        </span>
                        <span className="font-semibold text-[var(--color-text)]">
                          Min {bestVps.billing.prepaidMonths || bestVps.minTermMonths} mo
                        </span>
                        <span className="block text-[10px] text-[var(--color-text-subtle)]">
                          {bestVps.promoMonthlyUsd !== null && bestVps.promoTermMonths !== null
                            ? `Promo: ${formatUsd(bestVps.promoMonthlyUsd, 2)}/mo (${bestVps.promoTermMonths}m)`
                            : 'Flat monthly pricing'}
                        </span>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-[var(--color-text-muted)]">
                      <span>{formatPlanHardwareLine(bestVps)}</span>
                      <span aria-hidden="true">|</span>
                      <span>{bestVps.plan.storageLabel}</span>
                    </div>

                    {/* Honest Caveat Box */}
                    <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
                      <span className="font-semibold text-[var(--color-text)]">
                        Hardware &amp; billing caveat:{' '}
                      </span>
                      {bestVps.caveat}
                      {bestVps.plan.stockNote && (
                        <span className="mt-1 block text-[var(--color-domain-5)]">
                          Stock note: {bestVps.plan.stockNote}
                        </span>
                      )}
                    </div>

                    {fastestVps &&
                      fastestVps.winningRecipe.simulation.estimatedTokPerSec >
                        bestVps.winningRecipe.simulation.estimatedTokPerSec * 1.15 && (
                        <p className="text-[11px] text-[var(--color-text-subtle)]">
                          Fastest qualifying VPS:{' '}
                          <strong className="text-[var(--color-text-muted)]">
                            {fastestVps.provider.shortName}: {fastestVps.plan.planName}
                          </strong>{' '}
                          (~
                          {formatTok(fastestVps.winningRecipe.simulation.estimatedTokPerSec)} tok/s
                          at {formatUsd(fastestVps.effectiveMonthlyUsd, 2)}/mo).
                        </p>
                      )}
                  </>
                ) : (
                  <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
                    <h3 className="text-sm font-semibold text-[var(--color-text)]">
                      No monthly VPS plan met {minTokPerSec} tok/s
                    </h3>
                    <p className="mt-1 text-xs text-[var(--color-text-muted)]">
                      None of the audited monthly plans across the 5 curated providers reached{' '}
                      {minTokPerSec} tok/s at {formatContextLabel(comparison.options.targetContext)}{' '}
                      for {selectedModel.shortName}. Try lowering Minimum speed below.
                    </p>
                  </div>
                )}
              </div>

              {bestVps && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-3">
                  <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                    Audited {bestVps.plan.verifiedDate} | 5-provider policy
                  </span>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        onLoadRigOntoBench(
                          {
                            ...bestVps.plan.rig,
                            label: `${bestVps.provider.shortName}: ${bestVps.plan.planName}`,
                          },
                          selectedModel,
                          bestVps.winningRecipe.simulation,
                        )
                      }
                      className="inline-flex min-h-[38px] cursor-pointer items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-3 py-1.5 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--tw-accent)] hover:text-[var(--tw-control)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Open in Lab →
                    </button>
                    <a
                      href={bestVps.providerUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex min-h-[38px] items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/70 bg-[var(--color-warning-subtle)] px-3.5 py-1.5 text-xs font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-domain-5)] hover:bg-[var(--color-domain-5)] hover:text-[var(--tw-control)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Visit {bestVps.provider.shortName} -&gt;
                    </a>
                  </div>
                </div>
              )}
            </article>

            {/* Lowest-cost qualifying purchase */}
            <article className="flex flex-col justify-between gap-4 rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_88%,transparent)] p-4 shadow-xs backdrop-blur-xl sm:p-5">
              <div className="flex flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-domain-4)]/50 bg-[var(--color-tip-subtle)] px-2.5 py-0.5 font-mono text-[11px] font-bold uppercase tracking-wider text-[var(--color-domain-4)]">
                    Lowest {horizonMonths}-month new purchase cost (USD)
                  </span>
                  {bestRetail && (
                    <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-text-muted)]">
                      {formatBuildCategoryLabel(bestRetail.build.category)} | New Retail Only
                    </span>
                  )}
                </div>

                {bestRetail ? (
                  <>
                    <div>
                      <h3 className="text-lg font-bold leading-snug text-[var(--color-text)]">
                        Get ~{formatTok(bestRetail.winningRecipe.simulation.estimatedTokPerSec)}{' '}
                        tok/s locally, buy new for{' '}
                        <span className="font-mono text-[var(--color-domain-4)]">
                          ~{formatUsd(bestRetail.totalUpfrontUsd)}
                        </span>{' '}
                        <span className="text-sm font-semibold text-[var(--color-text-muted)]">
                          {bestVps
                            ? breakEvenMonths !== null
                              ? `(breaks even in ${breakEvenMonths} months)`
                              : '(no break-even through month 36)'
                            : ''}
                        </span>
                      </h3>
                      <p className="mt-1 text-xs font-semibold text-[var(--color-text-muted)]">
                        {bestRetail.build.name}
                      </p>
                    </div>

                    {/* Side-by-Side 2D Hardware Schematic of Winning Local Retail Build */}
                    <RigMiniSchematic
                      rig={bestRetail.build.rig}
                      topology={bestRetail.winningRecipe.simulation.topology}
                      simulation={bestRetail.winningRecipe.simulation}
                      badgeLabel="NEW RETAIL"
                      accentTone="teal"
                    />

                    {/* Key Metrics Grid */}
                    <div className="grid grid-cols-2 gap-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 font-mono text-xs tabular-nums">
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Upfront Retail Cost
                        </span>
                        <span className="font-bold text-[var(--color-text)]">
                          {formatUsd(bestRetail.totalUpfrontUsd)}
                        </span>
                      </div>
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          24/7 Monthly Power
                        </span>
                        <span className="font-bold text-[var(--color-text)]">
                          {formatUsd(bestRetail.monthlyElectricityUsd, 2)}/mo
                        </span>
                        <span className="block text-[10px] text-[var(--color-text-subtle)]">
                          {bestRetail.build.idleWatts}W idle / {bestRetail.build.loadWatts}W load
                        </span>
                      </div>
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          Suggested setup
                        </span>
                        <span className="font-semibold text-[var(--color-text)]">
                          {bestRetail.winningRecipe.simulation.engine.shortLabel} (
                          {bestRetail.winningRecipe.simulation.effectiveQuantLabel})
                        </span>
                        <span className="block text-[10px] text-[var(--color-text-subtle)]">
                          TTFT {formatTtft(bestRetail.winningRecipe.simulation.ttftSeconds)} | KV{' '}
                          {bestRetail.winningRecipe.simulation.config.kvPrecisionId.toUpperCase()}
                        </span>
                      </div>
                      <div>
                        <span className="block font-sans text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                          {horizonMonths}-month total
                        </span>
                        <span className="font-semibold text-[var(--color-text)]">
                          {formatUsd(bestRetail.horizonCostUsd, 2)}
                        </span>
                        <span className="block text-[10px] text-[var(--color-text-subtle)]">
                          Hardware +{' '}
                          {includeElectricity ? `${dutyCyclePct}% duty power` : '$0 power'}
                        </span>
                      </div>
                    </div>

                    <ul className="flex flex-col gap-1 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
                      {bestRetail.build.highlights.slice(0, 2).map((hl) => (
                        <li key={hl} className="flex items-start gap-1.5">
                          <span
                            className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--color-domain-4)]"
                            aria-hidden="true"
                          />
                          <span>{hl}</span>
                        </li>
                      ))}
                    </ul>
                  </>
                ) : (
                  <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
                    <h3 className="text-sm font-semibold text-[var(--color-text)]">
                      No single new retail build met {minTokPerSec} tok/s
                    </h3>
                    <p className="mt-1 text-xs text-[var(--color-text-muted)]">
                      Single-node new retail desktop builds did not reach {minTokPerSec} tok/s at{' '}
                      {formatContextLabel(comparison.options.targetContext)} for{' '}
                      {selectedModel.shortName}. Lower the speed target or check multi-node
                      clustering in Mode 1.
                    </p>
                  </div>
                )}
              </div>

              {bestRetail && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-3">
                  <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                    Base {formatUsd(bestRetail.build.baseSystemUsd)}
                    {bestRetail.build.gpuRetailUsd > 0
                      ? ` + GPU ${formatUsd(bestRetail.build.gpuRetailUsd)}`
                      : ' all-in-one / system'}
                  </span>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        onLoadRigOntoBench(
                          {
                            ...bestRetail.build.rig,
                            label: bestRetail.build.name,
                          },
                          selectedModel,
                          bestRetail.winningRecipe.simulation,
                        )
                      }
                      className="inline-flex min-h-[38px] cursor-pointer items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/60 bg-[var(--color-tip-subtle)] px-3 py-1.5 text-xs font-semibold text-[var(--color-domain-4)] transition-colors hover:bg-[var(--color-domain-4)] hover:text-[var(--tw-control)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Open in Lab →
                    </button>
                    <a
                      href={bestRetail.amazonUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex min-h-[38px] items-center justify-center rounded-[var(--radius-md)] bg-[var(--tw-accent)] px-3.5 py-1.5 text-xs font-semibold text-[var(--tw-control)] transition-colors hover:underline focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                    >
                      Search {activeRegionSpec.domain}
                    </a>
                  </div>
                </div>
              )}
            </article>
          </div>

          {/* Interactive 0-36 Month Cumulative TCO Crossover SVG Chart */}
          {chartGeometry && bestVps && bestRetail && (
            <div className="flex flex-col gap-3 rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_86%,transparent)] p-4 shadow-xs backdrop-blur-xl sm:p-5">
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-[var(--color-text)]">
                    New purchase vs rental over 36 months (USD)
                  </h3>
                  <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                    Compare {bestVps.provider.shortName} {bestVps.plan.planName} with{' '}
                    {bestRetail.build.shortName}. The chart holds the {horizonMonths}-month choices
                    fixed.{' '}
                    {bestVps.prepaidUsd !== null &&
                      'It spreads upfront rental payments across the prepaid months.'}
                  </p>
                </div>

                {/* Inline Legend */}
                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                    <span
                      className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-5)]"
                      aria-hidden="true"
                    />
                    Monthly VPS
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
                    <span
                      className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]"
                      aria-hidden="true"
                    />
                    {includeElectricity ? 'Buy new + power' : 'Buy new'}
                  </span>
                  {chartGeometry.crossover && (
                    <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">
                      <span
                        className="h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]"
                        aria-hidden="true"
                      />
                      Break-even: {breakEvenMonths} mo
                    </span>
                  )}
                </div>
              </div>

              {/* Fixed aspect ratio container guarantees CLS = 0.00 */}
              <div className="w-full overflow-hidden rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
                <div className="relative aspect-[640/240] w-full">
                  <svg
                    viewBox={`0 0 ${SVG_W} ${SVG_H}`}
                    className="h-full w-full select-none"
                    aria-hidden="true"
                  >
                    <defs>
                      <clipPath id={chartClipId}>
                        <rect x={PAD_L} y={PAD_T - 4} width={PLOT_W} height={PLOT_H + 8} />
                      </clipPath>
                    </defs>

                    {/* Horizontal Gridlines + Y-axis labels */}
                    {chartGeometry.yTicks.map((tick) => {
                      const y = chartGeometry.yOf(tick);
                      return (
                        <g key={tick}>
                          <line
                            x1={PAD_L}
                            y1={y}
                            x2={SVG_W - PAD_R}
                            y2={y}
                            stroke="var(--color-border-subtle)"
                            strokeWidth="1"
                            strokeDasharray={tick === 0 ? undefined : '3 3'}
                          />
                          <text
                            x={PAD_L - 8}
                            y={r1(y + 3.5)}
                            textAnchor="end"
                            fill="var(--color-text-subtle)"
                            fontSize="10.5"
                            fontFamily="var(--font-mono)"
                          >
                            {formatAxisUsd(tick)}
                          </text>
                        </g>
                      );
                    })}

                    {/* X-axis ticks (0, 6, 12, 18, 24, 30, 36) */}
                    {[0, 6, 12, 18, 24, 30, 36].map((mo) => {
                      const x = chartGeometry.xOf(mo);
                      return (
                        <g key={mo}>
                          <line
                            x1={x}
                            y1={PAD_T + PLOT_H}
                            x2={x}
                            y2={PAD_T + PLOT_H + 4}
                            stroke="var(--color-border)"
                            strokeWidth="1"
                          />
                          <text
                            x={x}
                            y={SVG_H - 12}
                            textAnchor="middle"
                            fill="var(--color-text-subtle)"
                            fontSize="10.5"
                            fontFamily="var(--font-mono)"
                          >
                            {mo}m
                          </text>
                        </g>
                      );
                    })}

                    {/* Promo renewal kink marker if applicable */}
                    {pricingMode === 'promo' &&
                      bestVps.promoTermMonths !== null &&
                      bestVps.promoTermMonths > 0 &&
                      bestVps.promoTermMonths < 36 &&
                      hasRenewalJump(bestVps) && (
                        <g>
                          <line
                            x1={chartGeometry.xOf(bestVps.promoTermMonths)}
                            y1={PAD_T}
                            x2={chartGeometry.xOf(bestVps.promoTermMonths)}
                            y2={PAD_T + PLOT_H}
                            stroke="var(--color-domain-5)"
                            strokeWidth="1"
                            strokeDasharray="4 4"
                            opacity="0.55"
                          />
                          <text
                            x={r1(
                              Math.min(
                                SVG_W - PAD_R - 4,
                                Math.max(PAD_L + 4, chartGeometry.xOf(bestVps.promoTermMonths)),
                              ),
                            )}
                            y={PAD_T - 8}
                            textAnchor="middle"
                            fill="var(--color-domain-5)"
                            fontSize="9.5"
                            fontFamily="var(--font-mono)"
                          >
                            Promo ends ({bestVps.promoTermMonths}m)
                          </text>
                        </g>
                      )}

                    {/* Clipped Data Curves */}
                    <g clipPath={`url(#${chartClipId})`}>
                      <path
                        d={chartGeometry.vpsPath}
                        fill="none"
                        stroke="var(--color-domain-5)"
                        strokeWidth="2.5"
                        strokeLinejoin="round"
                        strokeLinecap="round"
                      />
                      <path
                        d={chartGeometry.retailPath}
                        fill="none"
                        stroke="var(--color-domain-4)"
                        strokeWidth="2.5"
                        strokeLinejoin="round"
                        strokeLinecap="round"
                      />
                    </g>

                    {/* Break-Even Crossover Dot & Clamped Callout */}
                    {chartGeometry.crossover &&
                      (() => {
                        const cx = chartGeometry.xOf(chartGeometry.crossover.month);
                        const cy = chartGeometry.yOf(chartGeometry.crossover.usd);
                        const labelText = `Break-even ${breakEvenMonths}m`;
                        const boxW = 104;
                        const boxH = 20;
                        const boxX = r1(
                          Math.max(PAD_L + 4, Math.min(SVG_W - PAD_R - boxW - 4, cx - boxW / 2)),
                        );
                        const boxY = r1(cy > PAD_T + 30 ? cy - 30 : cy + 12);
                        return (
                          <g>
                            <line
                              x1={cx}
                              y1={cy}
                              x2={cx}
                              y2={PAD_T + PLOT_H}
                              stroke="var(--color-accent)"
                              strokeWidth="1.25"
                              strokeDasharray="3 3"
                              opacity="0.8"
                            />
                            <circle
                              cx={cx}
                              cy={cy}
                              r="5"
                              fill="var(--color-accent)"
                              stroke="var(--color-bg)"
                              strokeWidth="2"
                            />
                            <rect
                              x={boxX}
                              y={boxY}
                              width={boxW}
                              height={boxH}
                              rx="5"
                              fill="var(--color-bg-elevated)"
                              stroke="var(--color-accent)"
                              strokeWidth="1"
                            />
                            <text
                              x={r1(boxX + boxW / 2)}
                              y={r1(boxY + 13.5)}
                              textAnchor="middle"
                              fill="var(--color-accent-text)"
                              fontSize="10"
                              fontWeight="600"
                              fontFamily="var(--font-mono)"
                            >
                              {labelText}
                            </text>
                          </g>
                        );
                      })()}

                    {/* Active Inspected Month Hairline & Dots */}
                    {inspectedPoint && (
                      <g>
                        <line
                          x1={chartGeometry.xOf(inspectedPoint.month)}
                          y1={PAD_T}
                          x2={chartGeometry.xOf(inspectedPoint.month)}
                          y2={PAD_T + PLOT_H}
                          stroke="var(--color-text-subtle)"
                          strokeWidth="1"
                          opacity="0.6"
                        />
                        <circle
                          cx={chartGeometry.xOf(inspectedPoint.month)}
                          cy={chartGeometry.yOf(inspectedPoint.vpsCumulativeUsd)}
                          r="4"
                          fill="var(--color-domain-5)"
                          stroke="var(--color-bg)"
                          strokeWidth="1.5"
                        />
                        <circle
                          cx={chartGeometry.xOf(inspectedPoint.month)}
                          cy={chartGeometry.yOf(inspectedPoint.retailCumulativeUsd)}
                          r="4"
                          fill="var(--color-domain-4)"
                          stroke="var(--color-bg)"
                          strokeWidth="1.5"
                        />
                      </g>
                    )}

                    {/* Pointer Scrub Overlay */}
                    <rect
                      x={PAD_L}
                      y={PAD_T}
                      width={PLOT_W}
                      height={PLOT_H}
                      fill="transparent"
                      className="cursor-crosshair"
                      onPointerMove={handleChartPointerMove}
                      onPointerDown={handleChartPointerMove}
                    />
                  </svg>
                </div>
              </div>

              {/* Accessible Month Scrubber & Exact Readout */}
              {inspectedPoint && (
                <div className="flex flex-col gap-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 sm:flex-row sm:items-center sm:justify-between">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs tabular-nums">
                    <span className="font-bold text-[var(--color-text)]">
                      Month {inspectedPoint.month}:
                    </span>
                    <span className="text-[var(--color-domain-5)]">
                      VPS {formatUsd(inspectedPoint.vpsCumulativeUsd, 2)}
                    </span>
                    <span className="text-[var(--color-domain-4)]">
                      Buy New {formatUsd(inspectedPoint.retailCumulativeUsd, 2)}
                    </span>
                    <span className="font-semibold text-[var(--color-text)]">
                      {inspectedPoint.savingsFromBuyingUsd === 0
                        ? 'Equal costs'
                        : `${inspectedPoint.savingsFromBuyingUsd > 0 ? 'Buy' : 'Rent'} saves ${formatUsd(Math.abs(inspectedPoint.savingsFromBuyingUsd), 2)}`}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <label htmlFor={chartMonthSliderId} className="sr-only">
                      Inspect TCO at month 0 to 36
                    </label>
                    <input
                      id={chartMonthSliderId}
                      type="range"
                      min={0}
                      max={36}
                      step={1}
                      value={inspectedMonth}
                      onChange={(e) => setInspectedMonth(Number(e.target.value))}
                      className="vdb-range w-28 sm:w-32"
                    />
                    <div className="flex items-center gap-1">
                      {CHART_MONTH_PRESETS.map((mo) => (
                        <button
                          key={mo}
                          type="button"
                          onClick={() => setInspectedMonth(mo)}
                          className={`min-h-[26px] cursor-pointer rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                            inspectedMonth === mo
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                              : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                          }`}
                        >
                          {mo}m
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Full Qualifying Options Comparison Tables */}
          <div className="flex flex-col gap-3">
            {/* Explicit Scope & Audit Policy Note */}
            <div className="rounded-xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_82%,transparent)] px-3.5 py-2.5 text-xs text-[var(--color-text-muted)] backdrop-blur-xl">
              <strong className="text-[var(--color-text)]">Audit Policy: </strong>
              Monthly 24/7 plans from 5 audited providers only (Database Mart, Contabo, Hostinger,
              Cherry Servers, AlphaVPS; no hourly spot GPUs) vs. new retail hardware only (no
              used/eBay parts).
            </div>

            {/* Table Switcher Tabs */}
            <div
              role="tablist"
              aria-label="Qualifying cost comparison tables"
              className="grid grid-cols-1 gap-2 sm:inline-flex sm:flex-wrap"
            >
              <button
                id={vpsTabId}
                type="button"
                role="tab"
                aria-selected={activeTableTab === 'vps'}
                aria-controls={tablePanelId}
                onClick={() => setActiveTableTab('vps')}
                className={`flex min-h-[40px] cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border px-3.5 py-2 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] sm:justify-start ${
                  activeTableTab === 'vps'
                    ? 'border-[var(--color-accent)] bg-[var(--tw-accent)] text-[var(--tw-control)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                }`}
              >
                <span>All Qualifying Monthly VPS Plans (5 Curated Providers)</span>
                <span
                  className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-bold tabular-nums ${
                    activeTableTab === 'vps'
                      ? 'bg-transparent text-inherit'
                      : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {comparison.qualifyingVpsOptions.length}
                </span>
              </button>

              <button
                id={retailTabId}
                type="button"
                role="tab"
                aria-selected={activeTableTab === 'retail'}
                aria-controls={tablePanelId}
                onClick={() => setActiveTableTab('retail')}
                className={`flex min-h-[40px] cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border px-3.5 py-2 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] sm:justify-start ${
                  activeTableTab === 'retail'
                    ? 'border-[var(--color-accent)] bg-[var(--tw-accent)] text-[var(--tw-control)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                }`}
              >
                <span>All Qualifying New Retail Builds</span>
                <span
                  className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-bold tabular-nums ${
                    activeTableTab === 'retail'
                      ? 'bg-transparent text-inherit'
                      : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {comparison.qualifyingRetailOptions.length}
                </span>
              </button>
            </div>

            <div
              id={tablePanelId}
              role="tabpanel"
              aria-labelledby={activeTableTab === 'vps' ? vpsTabId : retailTabId}
            >
              {activeTableTab === 'vps' ? (
                comparison.qualifyingVpsOptions.length === 0 ? (
                  <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-5 text-center text-xs text-[var(--color-text-muted)]">
                    No monthly VPS plans in the 5-provider catalog reached {minTokPerSec} tok/s at{' '}
                    {formatContextLabel(comparison.options.targetContext)}.
                  </div>
                ) : (
                  <>
                    {/* Desktop VPS Table */}
                    <div className="hidden overflow-x-auto rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_88%,transparent)] shadow-xs backdrop-blur-xl lg:block">
                      <table className="w-full border-collapse text-left">
                        <thead>
                          <tr className="border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                            <th scope="col" className="py-2.5 pl-3.5 pr-2.5">
                              Provider &amp; Plan
                            </th>
                            <th scope="col" className="py-2.5 px-2.5">
                              Hardware &amp; Caveat Flags
                            </th>
                            <th scope="col" className="py-2.5 px-2.5">
                              Suggested setup
                            </th>
                            <th scope="col" className="py-2.5 px-2.5 text-right">
                              Speed / TTFT
                            </th>
                            <th scope="col" className="py-2.5 px-2.5 text-right">
                              {horizonMonths}m avg. / Renewal
                            </th>
                            <th scope="col" className="py-2.5 pl-2.5 pr-3.5 text-right">
                              Actions
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--color-border-subtle)] text-xs">
                          {comparison.qualifyingVpsOptions.map((opt) => {
                            const sim = opt.winningRecipe.simulation;
                            const isBest = bestVps?.plan.id === opt.plan.id;
                            const pcie3 = hasPcie3Caveat(opt);
                            const renewalJump = hasRenewalJump(opt);

                            return (
                              <tr
                                key={opt.plan.id}
                                className={`hover:bg-[var(--color-bg-elevated)]/60 ${
                                  isBest ? 'bg-[var(--color-warning-subtle)]/35' : ''
                                }`}
                              >
                                <td className="max-w-[240px] py-3 pl-3.5 pr-2.5 align-top">
                                  <div className="flex flex-wrap items-center gap-1.5">
                                    <span className="font-semibold text-[var(--color-text)]">
                                      {opt.provider.shortName}: {opt.plan.planName}
                                    </span>
                                    {isBest && (
                                      <span className="rounded bg-[var(--color-domain-5)] px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--tw-control)]">
                                        Best Value
                                      </span>
                                    )}
                                  </div>
                                  <div className="mt-1 font-mono text-[10px] text-[var(--color-text-subtle)]">
                                    {opt.plan.regions.slice(0, 3).join(', ')}
                                    {opt.plan.regions.length > 3
                                      ? ` +${opt.plan.regions.length - 3}`
                                      : ''}
                                  </div>
                                </td>
                                <td className="max-w-[300px] py-3 px-2.5 align-top">
                                  <div className="font-mono text-[11px] text-[var(--color-text)]">
                                    {formatPlanHardwareLine(opt)}
                                  </div>
                                  <div className="mt-1.5 flex flex-wrap gap-1">
                                    <span
                                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                                        opt.isDedicatedCpu
                                          ? 'border-[var(--color-domain-4)]/40 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                                          : 'border-[var(--color-domain-5)]/40 bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
                                      }`}
                                    >
                                      {opt.isDedicatedCpu ? 'Dedicated CPU' : 'Shared vCPU'}
                                    </span>
                                    {pcie3 && (
                                      <span className="rounded border border-[var(--color-domain-5)]/40 bg-[var(--color-warning-subtle)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-5)]">
                                        PCIe 3.0 Host
                                      </span>
                                    )}
                                    {renewalJump && (
                                      <span className="rounded border border-[var(--color-domain-6)]/40 bg-[var(--color-domain-6)]/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-6)]">
                                        Renewal Jump
                                      </span>
                                    )}
                                    {opt.plan.stockNote && (
                                      <span className="rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-text-muted)]">
                                        Check Stock
                                      </span>
                                    )}
                                  </div>
                                  <p className="mt-1.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                                    {opt.caveat}
                                  </p>
                                </td>
                                <td className="py-3 px-2.5 align-top">
                                  <div className="font-semibold text-[var(--color-text)]">
                                    {sim.engine.shortLabel}
                                  </div>
                                  <div className="mt-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
                                    {sim.effectiveQuantLabel} | KV{' '}
                                    {sim.config.kvPrecisionId.toUpperCase()}
                                  </div>
                                </td>
                                <td className="py-3 px-2.5 text-right align-top font-mono tabular-nums">
                                  <div className="text-sm font-bold text-[var(--color-text)]">
                                    {formatTok(sim.estimatedTokPerSec)}{' '}
                                    <span className="text-[10px] font-normal text-[var(--color-text-subtle)]">
                                      tok/s
                                    </span>
                                  </div>
                                  <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
                                    TTFT {formatTtft(sim.ttftSeconds)}
                                  </div>
                                </td>
                                <td className="py-3 px-2.5 text-right align-top font-mono tabular-nums">
                                  <div className="text-sm font-bold text-[var(--color-domain-5)]">
                                    {formatUsd(opt.effectiveMonthlyUsd, 2)}/mo avg.
                                  </div>
                                  <div className="mt-0.5 text-[10px] text-[var(--color-text-subtle)]">
                                    Renews {formatUsd(opt.plan.renewalMonthlyUsd, 2)}/mo
                                  </div>
                                  {opt.promoMonthlyUsd !== null && opt.promoTermMonths !== null && (
                                    <div className="text-[10px] text-[var(--color-text-subtle)]">
                                      Promo {formatUsd(opt.promoMonthlyUsd, 2)} (
                                      {opt.promoTermMonths}m)
                                    </div>
                                  )}
                                </td>
                                <td className="py-3 pl-2.5 pr-3.5 text-right align-top">
                                  <div className="flex flex-col items-end gap-1.5">
                                    <button
                                      type="button"
                                      onClick={() =>
                                        onLoadRigOntoBench(
                                          {
                                            ...opt.plan.rig,
                                            label: `${opt.provider.shortName}: ${opt.plan.planName}`,
                                          },
                                          selectedModel,
                                          opt.winningRecipe.simulation,
                                        )
                                      }
                                      className="inline-flex min-h-[32px] cursor-pointer items-center whitespace-nowrap rounded-[var(--radius-md)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-2.5 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--tw-accent)] hover:text-[var(--tw-control)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                                    >
                                      Open in Lab →
                                    </button>
                                    <a
                                      href={opt.providerUrl}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="inline-flex min-h-[30px] items-center whitespace-nowrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                                    >
                                      View Plan -&gt;
                                    </a>
                                  </div>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>

                    {/* Mobile VPS Cards */}
                    <div className="flex flex-col gap-3 lg:hidden">
                      {comparison.qualifyingVpsOptions.map((opt) => {
                        const sim = opt.winningRecipe.simulation;
                        const isBest = bestVps?.plan.id === opt.plan.id;
                        const pcie3 = hasPcie3Caveat(opt);
                        const renewalJump = hasRenewalJump(opt);

                        return (
                          <article
                            key={opt.plan.id}
                            className={`flex flex-col gap-2.5 rounded-[var(--radius-lg)] border p-3.5 ${
                              isBest
                                ? 'border-[var(--color-domain-5)]/60 bg-[var(--color-warning-subtle)]/30'
                                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)]'
                            }`}
                          >
                            <div className="flex items-start justify-between gap-2">
                              <div className="min-w-0 flex-1">
                                <h4 className="break-words text-sm font-semibold text-[var(--color-text)]">
                                  {opt.provider.shortName}: {opt.plan.planName}
                                </h4>
                                <p className="mt-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
                                  {formatPlanHardwareLine(opt)}
                                </p>
                              </div>
                              <div className="shrink-0 text-right font-mono tabular-nums">
                                <div className="text-sm font-bold text-[var(--color-domain-5)]">
                                  {formatUsd(opt.effectiveMonthlyUsd, 2)}/mo avg.
                                </div>
                                <div className="text-[10px] text-[var(--color-text-subtle)]">
                                  Renews {formatUsd(opt.plan.renewalMonthlyUsd, 2)}
                                </div>
                              </div>
                            </div>

                            <div className="flex flex-wrap gap-1">
                              <span
                                className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                                  opt.isDedicatedCpu
                                    ? 'border-[var(--color-domain-4)]/40 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                                    : 'border-[var(--color-domain-5)]/40 bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
                                }`}
                              >
                                {opt.isDedicatedCpu ? 'Dedicated CPU' : 'Shared vCPU'}
                              </span>
                              {pcie3 && (
                                <span className="rounded border border-[var(--color-domain-5)]/40 bg-[var(--color-warning-subtle)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-5)]">
                                  PCIe 3.0 Host
                                </span>
                              )}
                              {renewalJump && (
                                <span className="rounded border border-[var(--color-domain-6)]/40 bg-[var(--color-domain-6)]/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-6)]">
                                  Renewal Jump
                                </span>
                              )}
                              {opt.plan.stockNote && (
                                <span className="rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-text-muted)]">
                                  Check Stock
                                </span>
                              )}
                            </div>

                            <div className="grid grid-cols-2 gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5 font-mono text-xs tabular-nums">
                              <div>
                                <span className="block font-sans text-[10px] uppercase text-[var(--color-text-subtle)]">
                                  Speed / TTFT
                                </span>
                                <span className="font-bold text-[var(--color-text)]">
                                  {formatTok(sim.estimatedTokPerSec)} tok/s
                                </span>
                                <span className="block text-[10px] text-[var(--color-text-subtle)]">
                                  TTFT {formatTtft(sim.ttftSeconds)}
                                </span>
                              </div>
                              <div>
                                <span className="block font-sans text-[10px] uppercase text-[var(--color-text-subtle)]">
                                  Engine / Quant
                                </span>
                                <span className="block truncate font-semibold text-[var(--color-text)]">
                                  {sim.engine.shortLabel}
                                </span>
                                <span className="block text-[10px] text-[var(--color-text-muted)]">
                                  {sim.effectiveQuantLabel} | KV{' '}
                                  {sim.config.kvPrecisionId.toUpperCase()}
                                </span>
                              </div>
                            </div>

                            <p className="text-[11px] leading-snug text-[var(--color-text-muted)]">
                              {opt.caveat}
                            </p>

                            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                              <button
                                type="button"
                                onClick={() =>
                                  onLoadRigOntoBench(
                                    {
                                      ...opt.plan.rig,
                                      label: `${opt.provider.shortName}: ${opt.plan.planName}`,
                                    },
                                    selectedModel,
                                    opt.winningRecipe.simulation,
                                  )
                                }
                                className="inline-flex min-h-[38px] w-full cursor-pointer items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-3 py-1.5 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--tw-accent)] hover:text-[var(--tw-control)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                              >
                                Open in Lab →
                              </button>
                              <a
                                href={opt.providerUrl}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex min-h-[38px] w-full items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1.5 text-xs font-semibold text-[var(--color-text)] hover:border-[var(--color-accent)]"
                              >
                                View {opt.provider.shortName} Plan -&gt;
                              </a>
                            </div>
                          </article>
                        );
                      })}
                    </div>
                  </>
                )
              ) : comparison.qualifyingRetailOptions.length === 0 ? (
                <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-5 text-center text-xs text-[var(--color-text-muted)]">
                  No new retail builds reached {minTokPerSec} tok/s at{' '}
                  {formatContextLabel(comparison.options.targetContext)}.
                </div>
              ) : (
                <>
                  {/* Desktop New Retail Builds Table */}
                  <div className="hidden overflow-x-auto rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_88%,transparent)] shadow-xs backdrop-blur-xl lg:block">
                    <table className="w-full border-collapse text-left">
                      <thead>
                        <tr className="border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                          <th scope="col" className="py-2.5 pl-3.5 pr-2.5">
                            New Retail Build
                          </th>
                          <th scope="col" className="py-2.5 px-2.5">
                            Suggested setup
                          </th>
                          <th scope="col" className="py-2.5 px-2.5 text-right">
                            Speed / TTFT
                          </th>
                          <th scope="col" className="py-2.5 px-2.5 text-right">
                            Upfront Cost
                          </th>
                          <th scope="col" className="py-2.5 px-2.5 text-right">
                            Power / mo
                          </th>
                          <th scope="col" className="py-2.5 px-2.5 text-right">
                            {horizonMonths}m TCO
                          </th>
                          <th scope="col" className="py-2.5 pl-2.5 pr-3.5 text-right">
                            Actions ({activeRegionSpec.label})
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--color-border-subtle)] text-xs">
                        {comparison.qualifyingRetailOptions.map((opt) => {
                          const sim = opt.winningRecipe.simulation;
                          const isBest = bestRetail?.build.id === opt.build.id;

                          return (
                            <tr
                              key={opt.build.id}
                              className={`hover:bg-[var(--color-bg-elevated)]/60 ${
                                isBest ? 'bg-[var(--color-tip-subtle)]/40' : ''
                              }`}
                            >
                              <td className="max-w-[270px] py-3 pl-3.5 pr-2.5 align-top">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="font-semibold text-[var(--color-text)]">
                                    {opt.build.name}
                                  </span>
                                  {isBest && (
                                    <span className="rounded bg-[var(--color-domain-4)] px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--tw-control)]">
                                      Best {horizonMonths}m TCO
                                    </span>
                                  )}
                                </div>
                                <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--color-text-muted)]">
                                  <span className="rounded bg-[var(--color-bg)] px-1.5 py-0.5 font-mono text-[10px]">
                                    {formatBuildCategoryLabel(opt.build.category)}
                                  </span>
                                  <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                                    {opt.build.idleWatts}W idle / {opt.build.loadWatts}W load
                                  </span>
                                </div>
                              </td>
                              <td className="py-3 px-2.5 align-top">
                                <div className="font-semibold text-[var(--color-text)]">
                                  {sim.engine.shortLabel}
                                </div>
                                <div className="mt-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
                                  {sim.effectiveQuantLabel} | KV{' '}
                                  {sim.config.kvPrecisionId.toUpperCase()}
                                </div>
                              </td>
                              <td className="py-3 px-2.5 text-right align-top font-mono tabular-nums">
                                <div className="text-sm font-bold text-[var(--color-domain-4)]">
                                  {formatTok(sim.estimatedTokPerSec)}{' '}
                                  <span className="text-[10px] font-normal text-[var(--color-text-subtle)]">
                                    tok/s
                                  </span>
                                </div>
                                <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
                                  TTFT {formatTtft(sim.ttftSeconds)}
                                </div>
                              </td>
                              <td className="py-3 px-2.5 text-right align-top font-mono tabular-nums">
                                <div className="font-bold text-[var(--color-text)]">
                                  {formatUsd(opt.totalUpfrontUsd)}
                                </div>
                                {opt.build.gpuRetailUsd > 0 && (
                                  <div className="mt-0.5 text-[10px] text-[var(--color-text-subtle)]">
                                    GPU {formatUsd(opt.build.gpuRetailUsd)}
                                  </div>
                                )}
                              </td>
                              <td className="py-3 px-2.5 text-right align-top font-mono text-xs text-[var(--color-text-muted)] tabular-nums">
                                {formatUsd(opt.monthlyElectricityUsd, 2)}
                              </td>
                              <td className="py-3 px-2.5 text-right align-top font-mono tabular-nums">
                                <div className="font-semibold text-[var(--color-text)]">
                                  {formatUsd(opt.horizonCostUsd, 2)}
                                </div>
                              </td>
                              <td className="py-3 pl-2.5 pr-3.5 text-right align-top">
                                <div className="flex flex-col items-end gap-1.5">
                                  <button
                                    type="button"
                                    onClick={() =>
                                      onLoadRigOntoBench(
                                        {
                                          ...opt.build.rig,
                                          label: opt.build.name,
                                        },
                                        selectedModel,
                                        opt.winningRecipe.simulation,
                                      )
                                    }
                                    className="inline-flex min-h-[32px] cursor-pointer items-center whitespace-nowrap rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/60 bg-[var(--color-tip-subtle)] px-2.5 py-1 text-xs font-semibold text-[var(--color-domain-4)] transition-colors hover:bg-[var(--color-domain-4)] hover:text-[var(--tw-control)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                                  >
                                    Open in Lab →
                                  </button>
                                  <a
                                    href={opt.amazonUrl}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="inline-flex min-h-[30px] items-center whitespace-nowrap rounded-[var(--radius-md)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--tw-accent)] hover:text-[var(--tw-control)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                                  >
                                    Search Amazon -&gt;
                                  </a>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  {/* Mobile New Retail Cards */}
                  <div className="flex flex-col gap-3 lg:hidden">
                    {comparison.qualifyingRetailOptions.map((opt) => {
                      const sim = opt.winningRecipe.simulation;
                      const isBest = bestRetail?.build.id === opt.build.id;

                      return (
                        <article
                          key={opt.build.id}
                          className={`flex flex-col gap-2.5 rounded-[var(--radius-lg)] border p-3.5 ${
                            isBest
                              ? 'border-[var(--color-domain-4)]/60 bg-[var(--color-tip-subtle)]/35'
                              : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)]'
                          }`}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <div className="min-w-0 flex-1">
                              <h4 className="break-words text-sm font-semibold text-[var(--color-text)]">
                                {opt.build.name}
                              </h4>
                              <span className="mt-0.5 inline-block rounded bg-[var(--color-bg)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--color-text-muted)]">
                                {formatBuildCategoryLabel(opt.build.category)} |{' '}
                                {opt.build.idleWatts}W / {opt.build.loadWatts}W
                              </span>
                            </div>
                            <div className="shrink-0 text-right font-mono tabular-nums">
                              <div className="text-sm font-bold text-[var(--color-domain-4)]">
                                {formatUsd(opt.totalUpfrontUsd)}
                              </div>
                              <div className="text-[10px] text-[var(--color-text-subtle)]">
                                +{formatUsd(opt.monthlyElectricityUsd, 2)}/mo power
                              </div>
                            </div>
                          </div>

                          <div className="grid grid-cols-2 gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5 font-mono text-xs tabular-nums">
                            <div>
                              <span className="block font-sans text-[10px] uppercase text-[var(--color-text-subtle)]">
                                Speed / TTFT
                              </span>
                              <span className="font-bold text-[var(--color-text)]">
                                {formatTok(sim.estimatedTokPerSec)} tok/s
                              </span>
                              <span className="block text-[10px] text-[var(--color-text-subtle)]">
                                TTFT {formatTtft(sim.ttftSeconds)}
                              </span>
                            </div>
                            <div>
                              <span className="block font-sans text-[10px] uppercase text-[var(--color-text-subtle)]">
                                {horizonMonths}m TCO
                              </span>
                              <span className="font-bold text-[var(--color-text)]">
                                {formatUsd(opt.horizonCostUsd, 2)}
                              </span>
                            </div>
                          </div>

                          <div className="font-mono text-[11px] text-[var(--color-text-muted)]">
                            {sim.engine.shortLabel} ({sim.effectiveQuantLabel} | KV{' '}
                            {sim.config.kvPrecisionId.toUpperCase()})
                          </div>

                          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                            <button
                              type="button"
                              onClick={() =>
                                onLoadRigOntoBench(
                                  {
                                    ...opt.build.rig,
                                    label: opt.build.name,
                                  },
                                  selectedModel,
                                  opt.winningRecipe.simulation,
                                )
                              }
                              className="inline-flex min-h-[38px] w-full cursor-pointer items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/60 bg-[var(--color-tip-subtle)] px-3 py-1.5 text-xs font-semibold text-[var(--color-domain-4)] transition-colors hover:bg-[var(--color-domain-4)] hover:text-[var(--tw-control)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                            >
                              Open in Lab →
                            </button>
                            <a
                              href={opt.amazonUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex min-h-[38px] w-full items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-3 py-1.5 text-xs font-semibold text-[var(--color-accent-text)] hover:bg-[var(--tw-accent)] hover:text-[var(--tw-control)]"
                            >
                              Search {activeRegionSpec.domain}
                            </a>
                          </div>
                        </article>
                      );
                    })}
                  </div>
                </>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}

export default Mode3CostComparisonView;
