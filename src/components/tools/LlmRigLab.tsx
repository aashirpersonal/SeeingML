// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { ToolIcon } from './ToolControls';
import './tool-workspace.css';
import {
  Component,
  type ReactNode,
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  formatContextLabel,
  getLabQuantFormat,
  resolveModel,
  round1,
  type ClusterInterconnectId,
  type CustomModelSpec,
  type KvPrecisionId,
  type LabQuantId,
  type ModelPreset,
} from '@lib/utils/llmVramEngine';
import {
  classifyRigPlacement,
  resolveRigTopology,
  simulateRigRun,
  type RigSimulationResult,
  type RigSpec,
  type SpeculativeMode,
  type SpeculativeWorkload,
} from '@lib/utils/rigPhysicsEngine';
import type {
  Mode1SolveResult,
  OptimalRecipe,
  RecipeRole,
  RuntimeComparisonRow,
  SpeculativePreference,
} from '@lib/utils/rigSolver';
import { buildRigCalculatorLink } from '@lib/utils/rigCalculatorLink';
import {
  DEFAULT_LAB_SETUP,
  EXAMPLE_PRESET_ID,
  MAX_GPU_SLOTS,
  labPresetId,
  parseLabQuery,
  recipeConfigKey,
  serializeLabQuery,
  type LabMode,
  type LabSetup,
  type RigCostSettings,
} from '@lib/utils/rigLabQuery';
import { EmbedButton } from '@components/ui/EmbedButton';
import {
  RigWorkbenchCanvas,
  type InspectorTarget,
  type SnappedPartsState,
} from './rig-lab/RigWorkbenchCanvas';
import { RigSetupWizard, type SetupStep } from './rig-lab/RigSetupWizard';
import type { InspectorTab } from './rig-lab/ComponentInspector';

// Strict code splitting: inspector, Mode 2, and Mode 3 stay in lazy chunks
const ComponentInspector = lazy(() => import('./rig-lab/ComponentInspector'));
const Mode2CatalogRankerView = lazy(() => import('./rig-lab/Mode2CatalogRankerView'));
const Mode3CostComparisonView = lazy(() => import('./rig-lab/Mode3CostComparisonView'));

// Keep navigation and setup usable when a lazy view is unavailable.
class LabPanel extends Component<{ children: ReactNode; fallback: ReactNode }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) {
      return (
        <p role="alert" className="p-4 text-sm">
          This panel could not load. Reload to try again.
        </p>
      );
    }
    return <Suspense fallback={this.props.fallback}>{this.props.children}</Suspense>;
  }
}

export interface LlmRigLabProps {
  readonly embedMode?: boolean;
}

type RigSolverModule = typeof import('@lib/utils/rigSolver');

const {
  rig: BLANK_RIG,
  selectedModelId: DEFAULT_MODEL_ID,
  targetContext: DEFAULT_CONTEXT,
  promptTokens: DEFAULT_PROMPT_TOKENS,
  batchSize: DEFAULT_BATCH_SIZE,
  minQualitySpeed: DEFAULT_MIN_SPEED,
  speculativePreference: DEFAULT_SPEC_PREF,
  speculativeWorkload: DEFAULT_SPEC_WORKLOAD,
} = DEFAULT_LAB_SETUP;

const EXAMPLE_RIG: RigSpec = {
  label: 'Gaming PC (RTX 4090 24 GB + Ryzen 7000)',
  osEnv: 'windows_wddm',
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'rtx-4090-24', linkType: 'pcie4_x16', isDisplayPrimary: true }],
  electricityUsdPerKwh: 0.16,
};

const NONE_SNAPPED: SnappedPartsState = {
  cpu: false,
  gpus: false,
  ramAndStorage: false,
  model: false,
};

const ALL_SNAPPED: SnappedPartsState = {
  cpu: true,
  gpus: true,
  ramAndStorage: true,
  model: true,
};

function canLaunch(sim: RigSimulationResult) {
  return (
    sim.engineCompatible &&
    sim.status !== 'oom' &&
    sim.runCommand.split('\n').some((line) => line.trim() && !line.trimStart().startsWith('#'))
  );
}

const DOCK_CONTEXT_STEPS: readonly number[] = [
  2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144,
];
const DOCK_BATCH_STEPS: readonly number[] = [1, 2, 4, 8];

const LAB_MODES: readonly { readonly id: LabMode; readonly label: string }[] = [
  { id: 'optimize', label: 'Build a rig' },
  { id: 'rank', label: 'Find models' },
  { id: 'cost', label: 'Rent vs. buy' },
];

function goalShortLabel(role: RecipeRole): string {
  switch (role) {
    case 'max_speed':
      return 'Fastest';
    case 'best_quality':
      return 'Best Quality';
    case 'max_context':
      return 'Max Context';
  }
}

function legacyCopy(text: string): boolean {
  const prev = document.activeElement as HTMLElement | null;
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.cssText = 'position:fixed;inset-block-start:0;opacity:0;pointer-events:none';
  document.body.append(ta);
  ta.select();
  try {
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    ta.remove();
    prev?.focus?.({ preventScroll: true });
  }
}

function InspectorLoadingSkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex h-full min-h-[260px] w-full flex-col gap-3 rounded-2xl border border-[var(--color-border)] bg-[var(--color-bg-elevated)] p-4"
    >
      <div className="h-9 animate-pulse rounded-xl bg-[var(--color-bg-subtle)]" />
      <div className="h-24 animate-pulse rounded-xl bg-[var(--color-bg-subtle)]" />
      <div className="flex-1 animate-pulse rounded-xl bg-[var(--color-bg-subtle)]" />
    </div>
  );
}

function ModeLoadingSkeleton({ label }: { readonly label: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex min-h-[480px] flex-col gap-4 rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_86%,transparent)] p-5 backdrop-blur-xl"
    >
      <div className="flex items-center justify-between gap-3">
        <div className="h-5 w-44 animate-pulse rounded-md bg-[var(--color-bg-elevated)]" />
        <span className="font-mono text-xs text-[var(--color-text-muted)]">Loading {label}...</span>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="h-32 animate-pulse rounded-xl bg-[var(--color-bg-elevated)]" />
        <div className="h-32 animate-pulse rounded-xl bg-[var(--color-bg-elevated)]" />
      </div>
      <div className="h-60 flex-1 animate-pulse rounded-xl bg-[var(--color-bg-elevated)]" />
    </div>
  );
}

export function LlmRigLab({ embedMode = false }: LlmRigLabProps) {
  const [activeMode, setActiveMode] = useState<LabMode>('optimize');

  // Step-by-step hardware onboarding state
  const [setupComplete, setSetupComplete] = useState<boolean>(false);
  const [solverFailed, setSolverFailed] = useState(false);
  const [setupStep, setSetupStep] = useState<SetupStep>(1);
  const [snapped, setSnapped] = useState<SnappedPartsState>(NONE_SNAPPED);

  const [rig, setRig] = useState<RigSpec>(BLANK_RIG);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [matchedCpuChipLabel, setMatchedCpuChipLabel] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>(DEFAULT_MODEL_ID);
  const [customModel, setCustomModel] = useState<CustomModelSpec>(
    DEFAULT_CALCULATOR_STATE.customModel,
  );
  const [targetContext, setTargetContext] = useState<number>(DEFAULT_CONTEXT);
  const [promptTokens, setPromptTokens] = useState<number>(DEFAULT_PROMPT_TOKENS);
  const [batchSize, setBatchSize] = useState<number>(DEFAULT_BATCH_SIZE);
  const [minQualitySpeed, setMinQualitySpeed] = useState<number>(DEFAULT_MIN_SPEED);
  const [speculativePreference, setSpeculativePreference] =
    useState<SpeculativePreference>(DEFAULT_SPEC_PREF);
  const [speculativeWorkload, setSpeculativeWorkload] =
    useState<SpeculativeWorkload>(DEFAULT_SPEC_WORKLOAD);

  // Permanent Right Inspector Rail state: 3 permanent tabs + strict 1:1 contextual editor overlay
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('overview');
  const [editorTarget, setEditorTarget] = useState<InspectorTarget>(null);
  const [selectedRecipeRole, setSelectedRecipeRole] = useState<RecipeRole>('max_speed');
  const [selectedCandidateKey, setSelectedCandidateKey] = useState<string | null>(null);
  const [overrideSimulation, setOverrideSimulation] = useState<RigSimulationResult | null>(null);
  const [pinnedQuantId, setPinnedQuantId] = useState<LabQuantId | null>(null);
  const [pinnedKvPrecisionId, setPinnedKvPrecisionId] = useState<KvPrecisionId | null>(null);

  const [costSettings, setCostSettings] = useState(DEFAULT_LAB_SETUP.costSettings);
  const handleChangeCostSettings = useCallback((patch: Partial<RigCostSettings>) => {
    setCostSettings((prev) => ({ ...prev, ...patch }));
  }, []);
  const [setupNotice, setSetupNotice] = useState('');
  const [restoring, setRestoring] = useState(false);
  const [shareState, setShareState] = useState<'idle' | 'copied'>('idle');
  const [cliCopyState, setCliCopyState] = useState<'idle' | 'copied'>('idle');
  const [solverMod, setSolverMod] = useState<RigSolverModule | null>(null);
  const shareTimerRef = useRef<number | null>(null);
  const cliCopyTimerRef = useRef<number | null>(null);
  const inspectorRef = useRef<HTMLDivElement>(null);
  const [previewCommand, setPreviewCommand] = useState(false);
  const revealInspector = useCallback(() => {
    if (!window.matchMedia('(max-width: 979px)').matches) return;
    window.requestAnimationFrame(() => {
      inspectorRef.current?.focus({ preventScroll: true });
      inspectorRef.current?.scrollIntoView({ block: 'start' });
    });
  }, []);
  const [zoom, setZoom] = useState(false);
  const [wizardVersion, setWizardVersion] = useState(0);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const tablistId = useId();

  const lastSearch = useRef('');

  // Restore the whole setup together. Older imports must not overwrite a Back navigation.
  useEffect(() => {
    let revision = 0;
    lastSearch.current = window.location.search;
    function apply(s: LabSetup) {
      setActiveMode(s.mode);
      setSelectedModelId(s.selectedModelId);
      setCustomModel(DEFAULT_CALCULATOR_STATE.customModel);
      setRig(s.rig);
      setActivePresetId(s.activePresetId);
      setTargetContext(s.targetContext);
      setPromptTokens(s.promptTokens);
      setBatchSize(s.batchSize);
      setMinQualitySpeed(s.minQualitySpeed);
      setSpeculativePreference(s.speculativePreference);
      setSpeculativeWorkload(s.speculativeWorkload);
      setSelectedRecipeRole(s.selectedRecipeRole);
      setSelectedCandidateKey(s.selectedCandidateKey);
      setOverrideSimulation(null);
      setPinnedQuantId(s.pinnedQuantId);
      setPinnedKvPrecisionId(s.pinnedKvPrecisionId);
      setCostSettings(s.costSettings);
      setSetupComplete(s.setupComplete);
      setSnapped(s.setupComplete ? ALL_SNAPPED : NONE_SNAPPED);
      setMatchedCpuChipLabel(null);
      setSetupStep(1);
      setEditorTarget(null);
      setInspectorTab('overview');
      setShareState('idle');
    }
    async function restore() {
      const request = ++revision;
      const params = new URLSearchParams(window.location.search);
      const preset = labPresetId(params);
      setRestoring(preset !== null);
      setSetupNotice('');
      try {
        const mod = preset === null ? null : await import('@lib/utils/rigSolver');
        if (request !== revision) return;
        if (mod) setSolverMod(mod);
        apply(parseLabQuery(params, mod?.RIG_ARCHETYPE_PRESETS));
        if (preset && !params.has('preset') && !params.has('rig')) {
          setSetupNotice('This older model link uses the example RTX 4090 PC.');
        }
      } catch (error) {
        if (request !== revision) return;
        apply(DEFAULT_LAB_SETUP);
        setSetupNotice(
          error instanceof Error && error.message.startsWith('Cannot restore')
            ? error.message
            : 'The shared hardware could not load. Reload to try again.',
        );
      } finally {
        if (request === revision) setRestoring(false);
      }
    }
    function onBack() {
      if (window.location.search === lastSearch.current) return;
      lastSearch.current = window.location.search;
      void restore();
    }
    if (lastSearch.current) void restore();
    window.addEventListener('popstate', onBack);
    return () => {
      revision++;
      window.removeEventListener('popstate', onBack);
    };
  }, []);

  useEffect(() => {
    return () => {
      if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
      if (cliCopyTimerRef.current !== null) window.clearTimeout(cliCopyTimerRef.current);
    };
  }, []);

  // Load rigSolver chunk dynamically on demand (prefetch once user enters Step 2+ or finishes setup)
  useEffect(() => {
    if (solverMod) return;
    if (setupStep < 2 && !setupComplete) return;
    let cancelled = false;
    void import('@lib/utils/rigSolver')
      .then((mod) => {
        if (!cancelled) setSolverMod(mod);
      })
      .catch(() => {
        if (!cancelled) setSolverFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [solverMod, setupStep, setupComplete]);

  // Prefetch the inspector while the visitor finishes setup.
  useEffect(() => {
    if (setupStep >= 3 || setupComplete) {
      // Prefetch is optional. If it fails the panel boundary handles the actual load.
      void import('./rig-lab/ComponentInspector').catch(() => undefined);
    }
  }, [setupStep, setupComplete]);

  const topology = useMemo(() => resolveRigTopology(rig), [rig]);
  const resolvedModel = useMemo(
    () => resolveModel(selectedModelId, customModel),
    [selectedModelId, customModel],
  );

  // Solve optimal recipes once setup completes
  const solveResult: Mode1SolveResult | null = useMemo(() => {
    if (activeMode !== 'optimize' || !solverMod || !setupComplete) return null;
    return solverMod.solveOptimalRecipes(rig, resolvedModel, {
      targetContext,
      promptTokens,
      batchSize,
      minUsableTokPerSec: minQualitySpeed,
      speculativePreference,
      speculativeWorkload,
      includeAllCandidates: true,
    });
  }, [
    activeMode,
    solverMod,
    setupComplete,
    rig,
    resolvedModel,
    targetContext,
    promptTokens,
    batchSize,
    minQualitySpeed,
    speculativePreference,
    speculativeWorkload,
  ]);

  // Compare all 11 audited runtimes on current hardware + model
  const runtimeComparisonRows: readonly RuntimeComparisonRow[] = useMemo(() => {
    if (activeMode !== 'optimize' || !setupComplete || !solveResult || !solverMod) return [];
    return solverMod.compareAllRuntimesForRig(
      rig,
      resolvedModel,
      {
        targetContext,
        promptTokens,
        batchSize,
        minUsableTokPerSec: minQualitySpeed,
        speculativePreference,
        speculativeWorkload,
        includeAllCandidates: true,
      },
      solveResult,
    );
  }, [
    activeMode,
    setupComplete,
    solveResult,
    solverMod,
    rig,
    resolvedModel,
    targetContext,
    promptTokens,
    batchSize,
    minQualitySpeed,
    speculativePreference,
    speculativeWorkload,
  ]);

  // Resolve base recipe (solver pick OR user-selected runtime from Tab 2)
  const baseRecipe: OptimalRecipe | null = useMemo(() => {
    if (!solveResult || solveResult.recipes.length === 0) return null;
    const tierLabelFor = (sim: RigSimulationResult) =>
      solverMod
        ? solverMod.getQualityTierLabel(sim.config.quantId, resolvedModel)
        : sim.effectiveQuantLabel;

    if (selectedCandidateKey) {
      const matchedRecipe = solveResult.recipes.find(
        (r) => recipeConfigKey(r.simulation) === selectedCandidateKey,
      );
      if (matchedRecipe) return matchedRecipe;

      const matchedCompRow = runtimeComparisonRows.find(
        (row) => row.bestSimulation && recipeConfigKey(row.bestSimulation) === selectedCandidateKey,
      );
      if (matchedCompRow?.bestSimulation) {
        const sim = matchedCompRow.bestSimulation;
        const specNote =
          sim.speculative.effectiveMode !== 'off' ? ` + ${sim.speculative.label}` : '';
        return {
          role: selectedRecipeRole,
          title: `${sim.engine.shortLabel} ${sim.effectiveQuantLabel}`,
          qualityTierLabel: tierLabelFor(sim),
          whyItWon: `${sim.engine.shortLabel} (${sim.effectiveQuantLabel}, ${sim.config.kvPrecisionId.toUpperCase()} KV${specNote}) delivers ${sim.estimatedTokPerSec} tok/s with ${sim.ttftSeconds}s TTFT and up to ${formatContextLabel(sim.maxSafeContextTokens)} safe context.`,
          qualityFloorRelaxed: false,
          speedFloorRelaxed: false,
          simulation: sim,
        };
      }

      if (overrideSimulation && recipeConfigKey(overrideSimulation) === selectedCandidateKey) {
        return {
          role: selectedRecipeRole,
          title: `${overrideSimulation.engine.shortLabel} ${overrideSimulation.effectiveQuantLabel}`,
          qualityTierLabel: tierLabelFor(overrideSimulation),
          whyItWon: `Manually selected ${overrideSimulation.engine.shortLabel} runtime.`,
          qualityFloorRelaxed: false,
          speedFloorRelaxed: false,
          simulation: overrideSimulation,
        };
      }
    }
    return solveResult.recipes.find((r) => r.role === selectedRecipeRole) ?? solveResult.recipes[0];
  }, [
    solveResult,
    solverMod,
    runtimeComparisonRows,
    selectedCandidateKey,
    selectedRecipeRole,
    overrideSimulation,
    resolvedModel,
  ]);

  // Apply optional Tune Tab Quant / KV overrides live via simulateRigRun
  const activeRecipe: OptimalRecipe | null = useMemo(() => {
    if (!baseRecipe) return null;
    if (!pinnedQuantId && !pinnedKvPrecisionId) return baseRecipe;

    const baseSim = baseRecipe.simulation;
    const effContext = Math.min(targetContext, resolvedModel.maxContext);
    const effPrompt = Math.min(promptTokens, effContext);
    const nextSpecMode: SpeculativeMode =
      speculativePreference === 'off'
        ? 'off'
        : speculativePreference === 'mtp'
          ? 'mtp'
          : speculativePreference === 'dflash'
            ? 'dflash'
            : baseSim.speculative.effectiveMode;

    const tunedSim = simulateRigRun(rig, resolvedModel, {
      ...baseSim.config,
      quantId: pinnedQuantId ?? baseSim.config.quantId,
      kvPrecisionId: pinnedKvPrecisionId ?? baseSim.config.kvPrecisionId,
      contextLength: effContext,
      promptTokens: effPrompt,
      batchSize,
      offloadMode: 'auto',
      speculativeMode: nextSpecMode,
      speculativeWorkload,
    });

    const quantLabel = pinnedQuantId
      ? getLabQuantFormat(pinnedQuantId).shortLabel
      : tunedSim.effectiveQuantLabel;
    const placement = classifyRigPlacement(tunedSim);
    return {
      ...baseRecipe,
      title: `${tunedSim.engine.shortLabel} ${quantLabel} (Tuned)`,
      qualityTierLabel: solverMod
        ? solverMod.getQualityTierLabel(tunedSim.config.quantId, resolvedModel)
        : quantLabel,
      whyItWon:
        tunedSim.unsupportedReason ??
        (tunedSim.status === 'oom'
          ? `Pinned ${quantLabel} with ${tunedSim.config.kvPrecisionId.toUpperCase()} KV overflows available memory by ${round1(tunedSim.overflowGB)} GB. Switch to a smaller quant or click Reset.`
          : `Custom tuned ${tunedSim.engine.shortLabel} (${quantLabel}, ${tunedSim.config.kvPrecisionId.toUpperCase()} KV) running at ${tunedSim.estimatedTokPerSec} tok/s. ${placement.shortSummary}`),
      simulation: tunedSim,
    };
  }, [
    baseRecipe,
    pinnedQuantId,
    pinnedKvPrecisionId,
    rig,
    resolvedModel,
    targetContext,
    promptTokens,
    batchSize,
    speculativePreference,
    speculativeWorkload,
    solverMod,
  ]);

  const activeSim = activeRecipe?.simulation ?? null;
  const activePlacement = useMemo(
    () => (activeSim ? classifyRigPlacement(activeSim) : null),
    [activeSim],
  );

  // Exact deterministic speedouts matching internal engine & inspector 1:1 (zero artificial jitter)
  const displayTokPerSec =
    activeSim?.engineCompatible && activeSim.status !== 'oom' ? activeSim.estimatedTokPerSec : 0;
  const displayTotalTokPerSec =
    activeSim?.engineCompatible && activeSim.status !== 'oom' ? activeSim.batchedTokPerSec : 0;

  const handleChangeRig = useCallback((nextRig: RigSpec) => {
    setRig(nextRig);
    setActivePresetId(null);
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
    setEditorTarget((prev) => {
      if (
        prev &&
        (prev.kind === 'gpu' || prev.kind === 'cable') &&
        prev.slotIndex >= nextRig.gpus.length
      ) {
        return null;
      }
      return prev;
    });
  }, []);

  const handleCompleteSetup = useCallback(() => {
    setSnapped(ALL_SNAPPED);
    setSetupComplete(true);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const handleQuickExample = useCallback(() => {
    setRig(EXAMPLE_RIG);
    setActivePresetId(EXAMPLE_PRESET_ID);
    setMatchedCpuChipLabel(null);
    setSelectedModelId(DEFAULT_MODEL_ID);
    setBatchSize(DEFAULT_BATCH_SIZE);
    setPromptTokens(DEFAULT_PROMPT_TOKENS);
    setTargetContext(DEFAULT_CONTEXT);
    setSnapped(ALL_SNAPPED);
    setSetupComplete(true);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const handleStartOver = useCallback(() => {
    setActiveMode('optimize');
    setSetupNotice('');
    setCostSettings(DEFAULT_LAB_SETUP.costSettings);
    setSetupComplete(false);
    setWizardVersion((v) => v + 1);
    setZoom(false);
    setPreviewCommand(false);
    setSetupStep(1);
    setSnapped(NONE_SNAPPED);
    setRig(BLANK_RIG);
    setActivePresetId(null);
    setMatchedCpuChipLabel(null);
    setSelectedModelId(DEFAULT_MODEL_ID);
    setCustomModel(DEFAULT_CALCULATOR_STATE.customModel);
    setTargetContext(DEFAULT_CONTEXT);
    setPromptTokens(DEFAULT_PROMPT_TOKENS);
    setBatchSize(DEFAULT_BATCH_SIZE);
    setMinQualitySpeed(DEFAULT_MIN_SPEED);
    setSpeculativePreference(DEFAULT_SPEC_PREF);
    setSpeculativeWorkload(DEFAULT_SPEC_WORKLOAD);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSelectedRecipeRole('max_speed');
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
    if (typeof window !== 'undefined' && window.location.search) {
      try {
        window.history.replaceState(
          window.history.state,
          '',
          window.location.pathname + window.location.hash,
        );
        lastSearch.current = window.location.search;
      } catch {
        // Ignore sandboxed iframe history restrictions
      }
    }
  }, []);

  // Strict 1:1 Click-Target Mapping from 2D Canvas
  const handleSelectCanvasTarget = useCallback(
    (target: InspectorTarget) => {
      if (!setupComplete) {
        if (!target) return;
        if (target.kind === 'cpu') setSetupStep(1);
        else if (
          target.kind === 'gpu' ||
          target.kind === 'add_gpu' ||
          target.kind === 'cable' ||
          target.kind === 'cluster_link'
        ) {
          setSetupStep(topology.isUnifiedRig ? 1 : 2);
        } else if (target.kind === 'ram' || target.kind === 'storage') {
          setSetupStep(topology.isUnifiedRig ? 1 : 3);
        } else if (target.kind === 'model' && activeMode !== 'rank') {
          setSetupStep(4);
        }
        return;
      }
      setEditorTarget(target);
      if (target) revealInspector();
    },
    [setupComplete, topology.isUnifiedRig, revealInspector, activeMode],
  );

  // Instant + Connect Box / Mac action directly from the 2D unified canvas
  const handleQuickConnectUnifiedBox = useCallback(() => {
    const first = topology.activeGpuSlots[0];
    if (!first || !first.isUnified || rig.gpus.length >= MAX_GPU_SLOTS) return;
    const nextQty = rig.gpus.length + 1;
    const defaultLink: ClusterInterconnectId =
      first.gpu.defaultInterconnect ?? (first.gpu.isAppleSilicon ? 'tb5_120g' : 'nic_200g');
    const nextRig: RigSpec = {
      ...rig,
      hostRamGB: first.gpu.vramGB * nextQty,
      clusterInterconnect:
        rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
          ? rig.clusterInterconnect
          : defaultLink,
      gpus: Array.from({ length: nextQty }, (_, idx) => ({
        gpuId: first.gpu.id,
        linkType: 'unified_soc' as const,
        isDisplayPrimary: idx === 0,
      })),
    };
    setRig(nextRig);
    setActivePresetId(null);
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setEditorTarget({ kind: 'gpu', slotIndex: 0 });
  }, [rig, topology.activeGpuSlots]);

  // Quick-Control Dock Quant & KV pill ALWAYS opens the Tune tab (NEVER Replace Model!)
  const handleOpenTuneTab = useCallback(() => {
    setEditorTarget(null);
    setInspectorTab('tune');
    revealInspector();
  }, [revealInspector]);

  const handleSelectModelById = useCallback((modelId: string) => {
    const found = MODEL_PRESETS.find((m) => m.id === modelId);
    if (!found) return;
    setSelectedModelId(found.id);
    setPreviewCommand(false);
    setSpeculativePreference((pref) =>
      (pref === 'mtp' && !found.mtpHeads) || (pref === 'dflash' && !found.supportsDflash)
        ? 'auto'
        : pref,
    );
    setPromptTokens((prev) => Math.min(prev, found.maxContext));
    setTargetContext((prev) => Math.min(prev, found.maxContext));
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const resetGgufWorkload = useCallback(() => {
    setBatchSize(1);
    setSpeculativePreference('off');
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setSetupNotice('');
  }, []);

  const handleImportCustomModel = useCallback(
    (spec: CustomModelSpec, recommendedCtx?: number) => {
      // The solver restricts the file to its runtime and quant. Clear manual
      // overrides from the old model before selecting a new recipe.
      if (spec.gguf) resetGgufWorkload();
      setCustomModel(spec);
      setSelectedModelId('custom');
      setSelectedCandidateKey(null);
      setOverrideSimulation(null);
      setPinnedQuantId(null);
      setPinnedKvPrecisionId(null);
      if (recommendedCtx && recommendedCtx >= 256) {
        setPromptTokens((prev) => Math.min(prev, recommendedCtx));
        setTargetContext((prev) => Math.min(prev, recommendedCtx));
      }
    },
    [resetGgufWorkload],
  );

  const handleSelectRuntimeSimulation = useCallback((sim: RigSimulationResult) => {
    setSelectedCandidateKey(recipeConfigKey(sim));
    setOverrideSimulation(sim);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const handleSelectModelForMode1 = useCallback(
    (model: ModelPreset, customSpec?: CustomModelSpec) => {
      if (customSpec) {
        handleImportCustomModel(customSpec, model.maxContext);
      } else {
        handleSelectModelById(model.id);
      }
      setEditorTarget(null);
      setInspectorTab('overview');
      setSnapped(ALL_SNAPPED);
      setSetupComplete(true);
      setActiveMode('optimize');
    },
    [handleImportCustomModel, handleSelectModelById],
  );

  const handleLoadRigOntoBench = useCallback((nextRig: RigSpec, model: ModelPreset) => {
    setRig((prev) => ({
      ...nextRig,
      electricityUsdPerKwh: prev.electricityUsdPerKwh ?? nextRig.electricityUsdPerKwh ?? 0.16,
    }));
    setActivePresetId(null);
    setMatchedCpuChipLabel(null);
    if (MODEL_PRESETS.some((m) => m.id === model.id)) {
      setSelectedModelId(model.id);
    }
    setTargetContext((prev) => Math.min(prev, model.maxContext));
    setPromptTokens((prev) => Math.min(prev, model.maxContext));
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSnapped(ALL_SNAPPED);
    setSetupComplete(true);
    setActiveMode('optimize');
  }, []);

  const handleChangeElectricity = useCallback((val: number) => {
    const clamped = Math.max(0.01, Math.min(1.0, Number(val.toFixed(2))));
    setRig((prev) => ({ ...prev, electricityUsdPerKwh: clamped }));
  }, []);

  const handleChangeTargetContext = useCallback((ctx: number) => {
    setTargetContext(ctx);
    setPromptTokens((prev) => Math.min(prev, ctx));
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
  }, []);

  const handleCopyShareLink = useCallback(async () => {
    if (typeof window === 'undefined') return;
    let qs: string;
    try {
      qs = serializeLabQuery({
        mode: activeMode,
        setupComplete,
        rig,
        activePresetId,
        selectedModelId,
        targetContext,
        promptTokens,
        batchSize,
        minQualitySpeed,
        speculativePreference,
        speculativeWorkload,
        selectedRecipeRole,
        selectedCandidateKey,
        pinnedQuantId,
        pinnedKvPrecisionId,
        costSettings,
      });
    } catch (error) {
      setSetupNotice(error instanceof Error ? error.message : 'Unable to share this setup.');
      return;
    }
    const path = window.location.pathname + '?' + qs + window.location.hash;
    const url = window.location.origin + path;
    try {
      if (window.location.search !== '?' + qs) {
        window.history.pushState(window.history.state, '', path);
        lastSearch.current = window.location.search;
      }
    } catch {
      // The link can still be copied from an embed without history access.
    }
    let ok = false;
    try {
      await navigator.clipboard.writeText(url);
      ok = true;
    } catch {
      ok = legacyCopy(url);
    }
    if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
    setSetupNotice(ok ? '' : 'Copy failed. Copy the setup URL from the address bar.');
    if (ok) {
      setShareState('copied');
      shareTimerRef.current = window.setTimeout(() => setShareState('idle'), 2200);
    }
  }, [
    activeMode,
    setupComplete,
    rig,
    activePresetId,
    selectedModelId,
    targetContext,
    promptTokens,
    batchSize,
    minQualitySpeed,
    speculativePreference,
    speculativeWorkload,
    selectedRecipeRole,
    selectedCandidateKey,
    pinnedQuantId,
    pinnedKvPrecisionId,
    costSettings,
  ]);

  const handleCopyLaunchCommand = useCallback(async () => {
    if (!activeSim || !canLaunch(activeSim)) return;
    let ok = false;
    try {
      await navigator.clipboard.writeText(activeSim.runCommand);
      ok = true;
    } catch {
      ok = legacyCopy(activeSim.runCommand);
    }
    if (cliCopyTimerRef.current !== null) window.clearTimeout(cliCopyTimerRef.current);
    if (ok) {
      setCliCopyState('copied');
      cliCopyTimerRef.current = window.setTimeout(() => setCliCopyState('idle'), 2200);
    } else {
      setSetupNotice('Copy failed. Open the command and select its text to copy it.');
      setPreviewCommand(true);
    }
  }, [activeSim]);

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx: number | null = null;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % LAB_MODES.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + LAB_MODES.length) % LAB_MODES.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = LAB_MODES.length - 1;
    if (nextIdx !== null) {
      e.preventDefault();
      setActiveMode(LAB_MODES[nextIdx].id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  const mode2And3SpecPref: 'auto' | 'off' = speculativePreference === 'off' ? 'off' : 'auto';
  const electricityUsdPerKwh = rig.electricityUsdPerKwh ?? 0.16;

  const calculatorLink = useMemo(
    () => buildRigCalculatorLink(activeSim, rig, selectedModelId),
    [activeSim, rig, selectedModelId],
  );

  const compactRigLabel = useMemo(() => {
    if (topology.isCpuOnlyRig) {
      return `${matchedCpuChipLabel ?? topology.cpuFamily.shortLabel} · ${Math.round(rig.hostRamGB)}G`;
    }
    if (topology.activeGpuSlots.length === 1) {
      return topology.activeGpuSlots[0].gpu.shortName;
    }
    if (topology.activeGpuSlots.length > 1) {
      const first = topology.activeGpuSlots[0].gpu.shortName;
      const allSame = topology.activeGpuSlots.every(
        (s) => s.gpu.id === topology.activeGpuSlots[0].gpu.id,
      );
      return allSame
        ? `${topology.activeGpuSlots.length}x ${first}`
        : `${first} +${topology.activeGpuSlots.length - 1}`;
    }
    return topology.cpuFamily.shortLabel;
  }, [topology, matchedCpuChipLabel, rig.hostRamGB]);

  const dotGridStyle = {
    backgroundColor: 'var(--color-bg)',
    backgroundImage:
      'radial-gradient(circle, color-mix(in srgb, var(--color-text-subtle) 18%, transparent) 1px, transparent 1px)',
    backgroundSize: '24px 24px',
    backgroundPosition: '12px 12px',
  } as const;

  const effectiveDockContexts = useMemo(() => {
    const base = DOCK_CONTEXT_STEPS.filter((c) => c <= Math.min(2097152, resolvedModel.maxContext));
    const eff = Math.min(targetContext, resolvedModel.maxContext);
    const list = base.length > 0 ? [...base] : [resolvedModel.maxContext];
    if (!list.includes(eff)) {
      list.push(eff);
      list.sort((a, b) => a - b);
    }
    return list;
  }, [resolvedModel.maxContext, targetContext]);

  const activeSpecModeForDock: 'off' | 'prose' | 'code' =
    speculativePreference === 'off' ? 'off' : speculativeWorkload;

  const handleDockSpecToggle = (mode: 'off' | 'prose' | 'code') => {
    if (mode === 'off') {
      setSpeculativePreference('off');
    } else {
      if (speculativePreference === 'off') setSpeculativePreference('auto');
      setSpeculativeWorkload(mode);
    }
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
  };

  const activeSetupPillText = useMemo(() => {
    if (!activeSim) return '';
    const parts = [
      activeSim.engine.shortLabel,
      activeSim.effectiveQuantLabel,
      `${activeSim.config.kvPrecisionId.toUpperCase()} KV`,
    ];
    if (activeSim.speculative.effectiveMode !== 'off') {
      const specTag =
        activeSim.speculative.effectiveMode === 'dflash'
          ? activeSim.engine.speculative.supportsDflash2
            ? 'DFlash2'
            : 'DFlash'
          : 'MTP';
      parts.push(specTag);
    }
    return parts.join(' · ');
  }, [activeSim]);

  useEffect(() => {
    setCliCopyState('idle');
  }, [activeSim?.runCommand]);
  const isCustomOrAlternateSetup = Boolean(
    selectedCandidateKey ||
    pinnedQuantId ||
    pinnedKvPrecisionId ||
    selectedRecipeRole !== 'max_speed',
  );

  const missingCandidate =
    selectedCandidateKey &&
    solveResult &&
    (!baseRecipe || recipeConfigKey(baseRecipe.simulation) !== selectedCandidateKey);
  const gguf = activeMode === 'optimize' && resolvedModel.gguf;

  if (restoring)
    return (
      <p role="status" className="p-4">
        Loading shared hardware…
      </p>
    );

  const fits = activeSim && activeSim.engineCompatible && activeSim.status !== 'oom';
  const needsArtifact = selectedModelId === 'custom' && !gguf;
  const canRun = !needsArtifact && activeSim && canLaunch(activeSim);
  const incomplete = !setupComplete && activeMode !== 'cost';
  const statusText =
    activeSim?.unsupportedReason ??
    solveResult?.cannotFitDiagnostic?.headline ??
    (activeSim?.engineCompatible ? 'Exceeds available memory' : 'No supported setup found.');
  const tone = !fits
    ? 'oom'
    : activeSim.status === 'tight' || activePlacement?.hasWeightOrExpertSsdSpill
      ? 'tight'
      : 'fit';
  const canSpeculate =
    !gguf &&
    activeSim !== null &&
    ((resolvedModel.mtpHeads > 0 && activeSim.engine.speculative.supportsMtp) ||
      (resolvedModel.supportsDflash &&
        activeSim.engine.speculative.supportsDflash &&
        !(activeSim.engine.id === 'llamacpp' && topology.osSpec.id === 'macos_metal')));
  const diagramZoom = (
    <button
      type="button"
      className="tw-zoom"
      aria-pressed={zoom}
      onClick={() => setZoom((value) => !value)}
    >
      <ToolIcon name="zoom" />
      {zoom ? 'Fit diagram to screen' : 'Enlarge diagram'}
    </button>
  );
  const panelMode = incomplete ? activeMode : 'optimize';
  return (
    <div className="tw-workspace tw-lab" ref={rootRef}>
      <div className="tw-toolbar">
        <div role="tablist" aria-label="LLM Simulation Lab Views" className="tw-segments">
          {LAB_MODES.map((m, idx) => {
            const selected = activeMode === m.id;
            return (
              <button
                key={m.id}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                id={`${tablistId}-tab-${m.id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={`${tablistId}-panel-${m.id}`}
                tabIndex={selected ? 0 : -1}
                onClick={() => setActiveMode(m.id)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
              >
                {m.label}
              </button>
            );
          })}
        </div>

        <div className="tw-actions">
          {(setupComplete || setupStep > 1 || activeMode === 'cost') && (
            <button type="button" onClick={handleStartOver} className="tw-action">
              <ToolIcon name="reset" />
              Reset
            </button>
          )}
          {!embedMode && (
            <EmbedButton
              embedId="llm-rig-lab"
              title="LLM Simulation Lab: 2D Hardware Workbench, Optimizer & Cost Planner"
              canonicalUrl="https://seeingml.com/tools/llm-rig-lab/"
              compactHeight={700}
              standardHeight={840}
              tallHeight={1020}
            />
          )}
          {!incomplete && (
            <button
              type="button"
              data-tool-action="share"
              onClick={() => void handleCopyShareLink()}
              className="tw-action tw-bordered"
              title="Copy a link to this setup"
            >
              <ToolIcon name={shareState === 'copied' ? 'check' : 'share'} />
              {shareState === 'copied' ? 'Copied' : 'Share setup'}
            </button>
          )}
        </div>
      </div>
      {(setupNotice || missingCandidate || gguf || (activeMode === 'rank' && setupComplete)) && (
        <p role="status" className="mb-2 break-words text-xs text-[var(--color-text-muted)]">
          {setupNotice ||
            (missingCandidate ? (
              'The saved runtime is unavailable. Showing the current recommendation.'
            ) : gguf ? (
              <>
                GGUF weights from <bdi>{gguf.filename}</bdi> · revision {gguf.revision.slice(0, 8)}.
                Runtime memory is estimated.
              </>
            ) : (
              'Setup links include hardware and workload. Filters and imported models stay local.'
            ))}
        </p>
      )}

      {(activeMode === 'optimize' || incomplete) && (
        <div
          role="tabpanel"
          id={tablistId + '-panel-' + panelMode}
          aria-labelledby={tablistId + '-tab-' + panelMode}
        >
          {incomplete && (
            <div className="tw-surface tw-setup">
              <div className="tw-wizard">
                <RigSetupWizard
                  key={wizardVersion}
                  hardwareOnly={activeMode === 'rank'}
                  step={setupStep}
                  onStepChange={setSetupStep}
                  rig={rig}
                  onChangeRig={handleChangeRig}
                  snapped={snapped}
                  onChangeSnapped={setSnapped}
                  matchedCpuChipLabel={matchedCpuChipLabel}
                  onChangeMatchedCpuChipLabel={setMatchedCpuChipLabel}
                  modelId={selectedModelId}
                  onSelectModelId={handleSelectModelById}
                  onImportCustomModel={handleImportCustomModel}
                  onComplete={handleCompleteSetup}
                  onQuickExample={handleQuickExample}
                />
              </div>
              <div className="tw-blueprint" style={dotGridStyle}>
                <div className="tw-between">
                  <h2>
                    <ToolIcon name="chip" />
                    Hardware preview
                  </h2>
                  {(snapped.cpu || snapped.gpus || snapped.ramAndStorage) && (
                    <span>{compactRigLabel}</span>
                  )}
                </div>
                <div className="tw-diagram" data-zoom={zoom}>
                  <RigWorkbenchCanvas
                    rig={rig}
                    topology={topology}
                    model={resolvedModel}
                    activeRecipe={null}
                    snapped={snapped}
                    setupComplete={false}
                    activeOnboardingStep={setupStep}
                    isAssessing={false}
                    selectedTarget={null}
                    onSelectTarget={handleSelectCanvasTarget}
                    matchedCpuChipLabel={matchedCpuChipLabel}
                  />
                </div>
                {diagramZoom}
                <p>
                  {activeMode === 'rank'
                    ? 'Finish setup to see which models fit this machine.'
                    : 'Select a component in the diagram to edit it.'}
                </p>
              </div>
            </div>
          )}
          {setupComplete && !solverMod && (
            <p role={solverFailed ? 'alert' : 'status'} className="p-4 text-sm">
              {solverFailed
                ? 'The simulation could not load. Reload this page to try again.'
                : 'Loading the simulation…'}
            </p>
          )}
          {setupComplete && solverMod && (
            <>
              <section
                aria-label="Estimated performance and memory"
                data-tone={tone}
                data-tool-result={
                  fits ? activeSim.status : activeSim?.engineCompatible ? 'oom' : 'unsupported'
                }
                className="tw-rig-result tw-surface"
              >
                <div className="tw-setup-info">
                  <button
                    type="button"
                    className="tw-model"
                    onClick={() => handleSelectCanvasTarget({ kind: 'model' })}
                  >
                    {resolvedModel.shortName} <span>Change</span>
                  </button>
                  {fits ? (
                    <button
                      type="button"
                      onClick={handleOpenTuneTab}
                      className="tw-recipe"
                      title="Tune weight format, KV cache and speculative decoding"
                    >
                      <ToolIcon name="settings" />
                      {activeSetupPillText}
                    </button>
                  ) : (
                    <p className="tw-note" role="status">
                      {statusText}
                    </p>
                  )}
                </div>
                {fits && (
                  <>
                    <dl className="tw-rig-metrics" role="status">
                      <div>
                        <dt>{batchSize > 1 ? 'Est. per user' : 'Est. speed'}</dt>
                        <dd>
                          {needsArtifact ? (
                            'N/A'
                          ) : (
                            <>
                              {displayTokPerSec.toFixed(1)} <small>tok/s</small>
                            </>
                          )}
                        </dd>
                        {!needsArtifact && batchSize > 1 && (
                          <dd className="tw-all-users">
                            {round1(displayTotalTokPerSec)} tok/s total
                          </dd>
                        )}
                      </div>
                      <div>
                        <dt>First token</dt>
                        <dd>
                          {needsArtifact ? (
                            'N/A'
                          ) : (
                            <>
                              {activeSim.ttftSeconds} <small>s</small>
                            </>
                          )}
                        </dd>
                      </div>
                      <div>
                        <dt>
                          {topology.isUnifiedRig
                            ? 'Unified'
                            : topology.isCpuOnlyRig
                              ? 'RAM'
                              : 'VRAM'}{' '}
                          used
                        </dt>
                        <dd>
                          {round1(activeSim.totalVramUsedGB)}
                          <small> / {round1(activeSim.usableVramPoolGB)} GiB</small>
                        </dd>
                      </div>
                    </dl>
                  </>
                )}
                <div className="tw-run">
                  {canRun ? (
                    <>
                      <button
                        type="button"
                        className="tw-primary"
                        data-tool-action="copy"
                        onClick={() => void handleCopyLaunchCommand()}
                      >
                        <ToolIcon name={cliCopyState === 'copied' ? 'check' : 'copy'} />
                        {cliCopyState === 'copied' ? 'Copied' : 'Copy command'}
                      </button>
                      <button
                        className="tw-action tw-bordered"
                        type="button"
                        onClick={() => setPreviewCommand((v) => !v)}
                        aria-label="Show launch command"
                        title="Show launch command"
                        aria-expanded={previewCommand}
                      >
                        <ToolIcon name="terminal" />
                      </button>
                    </>
                  ) : fits && needsArtifact ? (
                    <p className="tw-note">Architecture estimate only</p>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setActiveMode('rank')}
                      className="tw-primary"
                    >
                      Find models <ToolIcon name="arrow" />
                    </button>
                  )}
                </div>
              </section>
              {canRun && previewCommand && (
                <pre className="tw-cli" tabIndex={0}>
                  <code>{activeSim.runCommand}</code>
                </pre>
              )}
              <div className="tw-bench">
                <div className="tw-surface tw-machine">
                  <div className="tw-between tw-machine-top">
                    <h2>
                      <ToolIcon name="chip" />
                      {compactRigLabel}
                    </h2>
                    {fits && activePlacement && (
                      <span
                        className="tw-status"
                        data-tone={tone}
                        title={activePlacement.shortSummary}
                      >
                        <ToolIcon name={tone === 'fit' ? 'check' : 'warn'} />
                        {activePlacement.badgeLabel}
                      </span>
                    )}
                  </div>
                  <div className="tw-diagram" data-zoom={zoom} style={dotGridStyle}>
                    <RigWorkbenchCanvas
                      rig={rig}
                      topology={topology}
                      model={resolvedModel}
                      activeRecipe={activeRecipe}
                      snapped={snapped}
                      setupComplete={true}
                      isAssessing={solveResult === null}
                      selectedTarget={editorTarget}
                      onSelectTarget={handleSelectCanvasTarget}
                      onQuickConnectBox={handleQuickConnectUnifiedBox}
                      matchedCpuChipLabel={matchedCpuChipLabel}
                    />
                  </div>
                  {diagramZoom}
                  <div className="tw-dock">
                    <div className="tw-between">
                      <span>{isCustomOrAlternateSetup ? 'Current goal' : 'Optimize for'}</span>
                      {solveResult && solveResult.recipes.length > 0 && (
                        <div role="group" aria-label="Optimization presets" className="tw-segments">
                          {solveResult.recipes.map((recipe) => {
                            const isActive =
                              !selectedCandidateKey &&
                              !pinnedQuantId &&
                              !pinnedKvPrecisionId &&
                              activeRecipe?.role === recipe.role;
                            return (
                              <button
                                key={recipe.role}
                                type="button"
                                aria-pressed={isActive}
                                onClick={() => {
                                  setSelectedRecipeRole(recipe.role);
                                  setSelectedCandidateKey(null);
                                  setOverrideSimulation(null);
                                  setPinnedQuantId(null);
                                  setPinnedKvPrecisionId(null);
                                }}
                              >
                                {goalShortLabel(recipe.role)}
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                    <div className="tw-fields" data-simple={!canSpeculate}>
                      <label>
                        {batchSize > 1 ? 'Context per user' : 'Context'}
                        <select
                          value={Math.min(targetContext, resolvedModel.maxContext)}
                          onChange={(e) => handleChangeTargetContext(Number(e.target.value))}
                        >
                          {effectiveDockContexts.map((n) => (
                            <option key={n} value={n}>
                              {formatContextLabel(n)}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label>
                        Users
                        <select
                          value={batchSize}
                          disabled={Boolean(gguf) && batchSize === 1}
                          onChange={(e) => {
                            setBatchSize(Number(e.target.value));
                            setSelectedCandidateKey(null);
                            setOverrideSimulation(null);
                          }}
                        >
                          {Array.from(new Set([...DOCK_BATCH_STEPS, batchSize]))
                            .filter((n) => !gguf || n === 1 || batchSize === n)
                            .map((n) => (
                              <option value={n} key={n} disabled={!!gguf && n > 1}>
                                {n}
                              </option>
                            ))}
                        </select>
                      </label>
                      {canSpeculate && (
                        <label>
                          Speculation
                          <select
                            value={activeSpecModeForDock}
                            onChange={(e) =>
                              handleDockSpecToggle(e.target.value as typeof activeSpecModeForDock)
                            }
                          >
                            <option value="off">Off</option>
                            <option value="prose">Auto · prose</option>
                            <option value="code">Auto · code</option>
                          </select>
                        </label>
                      )}
                      <button
                        type="button"
                        className="tw-action tw-bordered"
                        aria-pressed={!editorTarget && inspectorTab === 'tune'}
                        onClick={handleOpenTuneTab}
                      >
                        <ToolIcon name="settings" />
                        Tune
                      </button>
                    </div>
                  </div>
                </div>
                <div className="tw-inspector" tabIndex={-1} ref={inspectorRef}>
                  <LabPanel fallback={<InspectorLoadingSkeleton />}>
                    <ComponentInspector
                      activeTab={inspectorTab}
                      onChangeTab={(tab) => {
                        setEditorTarget(null);
                        setInspectorTab(tab);
                      }}
                      editorTarget={editorTarget}
                      onCloseEditor={() => setEditorTarget(null)}
                      onSelectEditorTarget={(next) => setEditorTarget(next)}
                      rig={rig}
                      topology={topology}
                      onChangeRig={handleChangeRig}
                      matchedCpuChipLabel={matchedCpuChipLabel}
                      onChangeMatchedCpuChipLabel={setMatchedCpuChipLabel}
                      model={resolvedModel}
                      modelId={selectedModelId}
                      onSelectModelId={handleSelectModelById}
                      onImportCustomModel={handleImportCustomModel}
                      solveResult={solveResult}
                      activeRecipe={activeRecipe}
                      runtimeComparisonRows={runtimeComparisonRows}
                      onSelectRuntimeSimulation={handleSelectRuntimeSimulation}
                      pinnedQuantId={pinnedQuantId}
                      onChangePinnedQuantId={setPinnedQuantId}
                      pinnedKvPrecisionId={pinnedKvPrecisionId}
                      onChangePinnedKvPrecisionId={setPinnedKvPrecisionId}
                      targetContext={targetContext}
                      onChangeTargetContext={handleChangeTargetContext}
                      promptTokens={promptTokens}
                      onChangePromptTokens={(val) => {
                        setPromptTokens(val);
                        setSelectedCandidateKey(null);
                        setOverrideSimulation(null);
                      }}
                      batchSize={batchSize}
                      onChangeBatchSize={(val) => {
                        setBatchSize(val);
                        setSelectedCandidateKey(null);
                        setOverrideSimulation(null);
                      }}
                      minUsableTokPerSec={minQualitySpeed}
                      onChangeMinUsableTokPerSec={(val) => {
                        setMinQualitySpeed(val);
                        setSelectedCandidateKey(null);
                        setOverrideSimulation(null);
                      }}
                      speculativePreference={speculativePreference}
                      onChangeSpeculativePreference={(val) => {
                        setSpeculativePreference(val);
                        setSelectedCandidateKey(null);
                        setOverrideSimulation(null);
                      }}
                      speculativeWorkload={speculativeWorkload}
                      onChangeSpeculativeWorkload={(val) => {
                        setSpeculativeWorkload(val);
                        setSelectedCandidateKey(null);
                        setOverrideSimulation(null);
                      }}
                      calculatorLink={calculatorLink}
                      onOpenModelsTab={() => setActiveMode('rank')}
                    />
                  </LabPanel>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {activeMode === 'rank' && setupComplete && (
        <div
          id={`${tablistId}-panel-rank`}
          role="tabpanel"
          aria-labelledby={`${tablistId}-tab-rank`}
          className="flex w-full flex-1 flex-col pt-2"
        >
          <LabPanel fallback={<ModeLoadingSkeleton label="Model Compatibility" />}>
            <Mode2CatalogRankerView
              rig={rig}
              topology={topology}
              targetContext={targetContext}
              promptTokens={promptTokens}
              batchSize={batchSize}
              speculativePreference={mode2And3SpecPref}
              speculativeWorkload={speculativeWorkload}
              onGgufImport={resetGgufWorkload}
              onSelectModelForMode1={handleSelectModelForMode1}
              onEditRigOnWorkbench={() => setActiveMode('optimize')}
            />
          </LabPanel>
        </div>
      )}

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* MODE 3: VPS VS. BUY (Full 1520px Widescreen)                       */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      {activeMode === 'cost' && (
        <div
          id={`${tablistId}-panel-cost`}
          role="tabpanel"
          aria-labelledby={`${tablistId}-tab-cost`}
          className="w-full flex-1 pt-2"
        >
          <LabPanel fallback={<ModeLoadingSkeleton label="VPS vs. Buy Planner" />}>
            <Mode3CostComparisonView
              selectedModel={resolvedModel}
              onSelectModel={handleSelectModelById}
              targetContext={targetContext}
              promptTokens={promptTokens}
              batchSize={batchSize}
              electricityUsdPerKwh={electricityUsdPerKwh}
              onChangeElectricityUsdPerKwh={handleChangeElectricity}
              speculativePreference={mode2And3SpecPref}
              speculativeWorkload={speculativeWorkload}
              costSettings={costSettings}
              onChangeCostSettings={handleChangeCostSettings}
              onLoadRigOntoBench={handleLoadRigOntoBench}
            />
          </LabPanel>
        </div>
      )}
    </div>
  );
}

export default LlmRigLab;
