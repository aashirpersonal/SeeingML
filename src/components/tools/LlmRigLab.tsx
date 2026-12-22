// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { ToolIcon } from './ToolControls';
import './tool-workspace.css';
import './rig-lab/lab-selection.css';
import { contextOptions, userOptions, memoryMargin, simulateTunedRun } from './rig-lab/tuneFormats';
import { manualRuntime, fasterAlternative } from '@lib/utils/rigSelection';
import { rigPlatformIssue } from '@lib/utils/rigPlatform';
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
  type RigRunConfig,
  type RigSimulationResult,
  type RigSpec,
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

interface TuningSnapshot {
  key: string | null;
  config: RigRunConfig | null;
  quant: LabQuantId | null;
  kv: KvPrecisionId | null;
  goal: RecipeRole;
  context: number;
  prompt: number;
  users: number;
  preference: SpeculativePreference;
  workload: SpeculativeWorkload;
}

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
  const [manualConfig, setManualConfig] = useState<RigRunConfig | null>(null);
  const [previousSetup, setPreviousSetup] = useState<TuningSnapshot | null>(null);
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
  const resultRef = useRef<HTMLElement>(null);
  const revealInspector = useCallback(() => {
    window.requestAnimationFrame(() => {
      const panel = inspectorRef.current;
      if (!panel) return;
      panel.focus({ preventScroll: true });
      if (window.matchMedia('(max-width: 979px)').matches) {
        panel.scrollIntoView({ block: 'start' });
        return;
      }
      // Keep the estimate and inspector tabs together when opening Tune from the dock.
      panel.scrollTop = 0;
      const result = resultRef.current;
      if (
        result &&
        (result.getBoundingClientRect().top < 56 ||
          panel.getBoundingClientRect().bottom > window.innerHeight)
      ) {
        result.scrollIntoView({ block: 'start' });
      }
    });
  }, []);
  const [zoom, setZoom] = useState(false);
  function revealResult() {
    window.requestAnimationFrame(() => {
      const panel = resultRef.current;
      if (!panel) return;
      panel.focus({ preventScroll: true });
      panel.scrollIntoView({ block: 'start' });
    });
  }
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
      setPreviousSetup(null);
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
      setManualConfig(null);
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

  const platformIssue = setupComplete ? rigPlatformIssue(rig) : null;
  const manual = useMemo(() => {
    if (!solveResult || !selectedCandidateKey) return null;
    return manualRuntime(solveResult, runtimeComparisonRows, selectedCandidateKey, manualConfig);
  }, [solveResult, runtimeComparisonRows, selectedCandidateKey, manualConfig]);

  const baseRecipe: OptimalRecipe | null = useMemo(() => {
    if (!solveResult || !solverMod || platformIssue) return null;
    if (manual) {
      return {
        role: selectedRecipeRole,
        title: manual.engine.shortLabel + ' · ' + manual.effectiveQuantLabel,
        qualityTierLabel: solverMod.getQualityTierLabel(manual.config.quantId, resolvedModel),
        whyItWon:
          manual.unsupportedReason ??
          (manual.status === 'oom'
            ? memoryMargin(manual)
            : 'You selected ' +
              manual.engine.shortLabel +
              '. ' +
              classifyRigPlacement(manual).shortSummary),
        qualityFloorRelaxed: false,
        speedFloorRelaxed: false,
        simulation: manual,
      };
    }
    return (
      solveResult.recipes.find((r) => r.role === selectedRecipeRole) ??
      solveResult.recipes[0] ??
      null
    );
  }, [solveResult, solverMod, manual, selectedRecipeRole, resolvedModel, platformIssue]);

  const activeRecipe: OptimalRecipe | null = useMemo(() => {
    if (!baseRecipe) return null;
    if (!pinnedQuantId && !pinnedKvPrecisionId) return baseRecipe;
    const tunedSim = simulateTunedRun(rig, resolvedModel, baseRecipe.simulation, {
      pinnedQuantId,
      pinnedKvPrecisionId,
      targetContext,
      promptTokens,
      batchSize,
      speculativePreference,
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
          ? memoryMargin(tunedSim) + '. Choose another format or restore Auto.'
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

  const handleChangeRig = useCallback(
    (nextRig: RigSpec) => {
      if (setupComplete) {
        const issue = rigPlatformIssue(nextRig);
        if (issue) {
          setSetupNotice(issue);
          return;
        }
      }
      setSetupNotice('');
      setPreviousSetup(null);
      setRig(nextRig);
      setActivePresetId(null);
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
    },
    [setupComplete],
  );

  const handleCompleteSetup = useCallback(() => {
    setSnapped(ALL_SNAPPED);
    setSetupComplete(true);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSelectedCandidateKey(null);
    setManualConfig(null);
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
    setManualConfig(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const handleStartOver = useCallback(() => {
    setPreviousSetup(null);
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
    setManualConfig(null);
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
    setPreviousSetup(null);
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
    setPreviousSetup(null);
    setSelectedModelId(found.id);
    setPreviewCommand(false);
    setSpeculativePreference((pref) =>
      (pref === 'mtp' && !found.mtpHeads) || (pref === 'dflash' && !found.supportsDflash)
        ? 'auto'
        : pref,
    );
    setPromptTokens((prev) => Math.min(prev, found.maxContext));
    setTargetContext((prev) => Math.min(prev, found.maxContext));
    // Preserve intentional runtime and format selections on catalogue edits.
    // Incompatible combinations stay visible with their recovery action.
  }, []);

  const resetGgufWorkload = useCallback(() => {
    setBatchSize(1);
    setSpeculativePreference('off');
    setSelectedCandidateKey(null);
    setManualConfig(null);
    setSetupNotice('');
  }, []);

  const handleImportCustomModel = useCallback(
    (spec: CustomModelSpec, recommendedCtx?: number) => {
      // The solver restricts the file to its runtime and quant. Clear manual
      // overrides from the old model before selecting a new recipe.
      if (spec.gguf) resetGgufWorkload();
      setPreviousSetup(null);
      setCustomModel(spec);
      setSelectedModelId('custom');
      setSelectedCandidateKey(null);
      setManualConfig(null);
      setPinnedQuantId(null);
      setPinnedKvPrecisionId(null);
      if (recommendedCtx && recommendedCtx >= 256) {
        setPromptTokens((prev) => Math.min(prev, recommendedCtx));
        setTargetContext((prev) => Math.min(prev, recommendedCtx));
      }
    },
    [resetGgufWorkload],
  );

  function rememberTuning() {
    setPreviousSetup({
      key: selectedCandidateKey,
      config: manualConfig,
      quant: pinnedQuantId,
      kv: pinnedKvPrecisionId,
      goal: selectedRecipeRole,
      context: targetContext,
      prompt: promptTokens,
      users: batchSize,
      preference: speculativePreference,
      workload: speculativeWorkload,
    });
  }

  function undoTuning() {
    if (!previousSetup) return;
    setSelectedCandidateKey(previousSetup.key);
    setManualConfig(previousSetup.config);
    setPinnedQuantId(previousSetup.quant);
    setPinnedKvPrecisionId(previousSetup.kv);
    setSelectedRecipeRole(previousSetup.goal);
    setTargetContext(previousSetup.context);
    setPromptTokens(previousSetup.prompt);
    setBatchSize(previousSetup.users);
    setSpeculativePreference(previousSetup.preference);
    setSpeculativeWorkload(previousSetup.workload);
    setPreviousSetup(null);
  }

  function restoreFormats() {
    rememberTuning();
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }

  function restoreAuto(goal: RecipeRole = 'max_speed') {
    rememberTuning();
    setSelectedCandidateKey(null);
    setManualConfig(null);
    setSelectedRecipeRole(goal);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }

  function handleSelectRuntimeSimulation(sim: RigSimulationResult) {
    rememberTuning();
    setSelectedCandidateKey(recipeConfigKey(sim));
    setManualConfig(sim.config);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }

  function keepCurrentEngine() {
    rememberTuning();
    if (!selectedCandidateKey && baseRecipe) {
      setSelectedCandidateKey(recipeConfigKey(baseRecipe.simulation));
      setManualConfig(baseRecipe.simulation.config);
    }
  }

  const handleSelectModelForMode1 = useCallback(
    (
      model: ModelPreset,
      customSpec?: CustomModelSpec,
      evaluation?: { context: number; simulation: RigSimulationResult },
    ) => {
      if (customSpec) {
        handleImportCustomModel(customSpec, model.maxContext);
      } else {
        handleSelectModelById(model.id);
      }
      setPinnedQuantId(null);
      setPinnedKvPrecisionId(null);
      setSelectedCandidateKey(null);
      setManualConfig(null);
      if (evaluation) {
        const { simulation, context } = evaluation;
        const { config } = simulation;
        setTargetContext(context);
        setPromptTokens(Math.min(context, config.promptTokens ?? 2048));
        setBatchSize(config.batchSize ?? 1);
        setSpeculativePreference(
          customSpec?.gguf ? 'off' : speculativePreference === 'off' ? 'off' : 'auto',
        );
        setSelectedCandidateKey(recipeConfigKey(simulation));
        setManualConfig(config);
      }
      setPreviousSetup(null);
      setPreviewCommand(false);
      setEditorTarget(null);
      setInspectorTab('overview');
      setSnapped(ALL_SNAPPED);
      setSetupComplete(true);
      setActiveMode('optimize');
      revealResult();
    },
    [handleImportCustomModel, handleSelectModelById, speculativePreference],
  );

  const handleLoadRigOntoBench = useCallback((nextRig: RigSpec, model: ModelPreset) => {
    setPreviousSetup(null);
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
    setManualConfig(null);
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

  function handleChangeTargetContext(ctx: number) {
    rememberTuning();
    setTargetContext(ctx);
    setPromptTokens((prev) => Math.min(prev, ctx));
  }

  function handleChangeUsers(users: number) {
    rememberTuning();
    setBatchSize(users);
  }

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
        selectedCandidateKey: manual ? recipeConfigKey(manual) : selectedCandidateKey,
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
    manual,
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
      return `${matchedCpuChipLabel ?? topology.cpuFamily.shortLabel} · ${Math.round(rig.hostRamGB)} GiB`;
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

  const effectiveDockContexts = contextOptions(resolvedModel.maxContext, targetContext);

  const activeSpecModeForDock: 'off' | 'prose' | 'code' =
    speculativePreference === 'off' ? 'off' : speculativeWorkload;

  const handleDockSpecToggle = (mode: 'off' | 'prose' | 'code') => {
    rememberTuning();
    if (mode === 'off') {
      setSpeculativePreference('off');
    } else {
      if (speculativePreference === 'off') setSpeculativePreference('auto');
      setSpeculativeWorkload(mode);
    }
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

  const missingCandidate = !!selectedCandidateKey && !!solveResult && !manual;
  const faster =
    selectedCandidateKey && activeSim && (selectedModelId !== 'custom' || resolvedModel.gguf)
      ? fasterAlternative(activeSim, runtimeComparisonRows)
      : null;

  const recoveryPlan = useMemo(() => {
    if (
      !solverMod ||
      !solveResult ||
      platformIssue ||
      (activeSim?.engineCompatible && activeSim.status !== 'oom')
    )
      return;
    const preset = baseRecipe?.simulation;
    if (preset?.engineCompatible && preset.status !== 'oom') {
      return { label: 'Restore Auto', context: targetContext, users: batchSize, formatsOnly: true };
    }
    if (solveResult.recipes.length)
      return {
        label: 'Use ' + solveResult.recipes[0].simulation.engine.shortLabel + ' preset',
        context: targetContext,
        users: batchSize,
      };
    // Run at most two small searches, and only when the current workload fails.
    const short = Math.min(resolvedModel.maxContext, targetContext, 4096);
    for (const [context, users] of [
      [short, batchSize],
      [short, 1],
    ]) {
      if (context === targetContext && users === batchSize) continue;
      const trial = solverMod.solveOptimalRecipes(rig, resolvedModel, {
        targetContext: context,
        batchSize: users,
        promptTokens: Math.min(promptTokens, context),
        minUsableTokPerSec: minQualitySpeed,
        speculativePreference,
        speculativeWorkload,
      });
      if (
        trial.recipes.some((r) => r.simulation.engineCompatible && r.simulation.status !== 'oom')
      ) {
        return {
          context,
          users,
          label:
            'Try Auto at ' + formatContextLabel(context) + (users !== batchSize ? ' · 1 user' : ''),
        };
      }
      if (batchSize === 1) break;
    }
  }, [
    solverMod,
    solveResult,
    platformIssue,
    baseRecipe,
    activeSim,
    rig,
    resolvedModel,
    targetContext,
    promptTokens,
    batchSize,
    minQualitySpeed,
    speculativePreference,
    speculativeWorkload,
  ]);
  const workloadRecovery = recoveryPlan && {
    label: recoveryPlan.label,
    apply: () => {
      if (recoveryPlan.formatsOnly) return restoreFormats();
      restoreAuto();
      setBatchSize(recoveryPlan.users);
      setTargetContext(recoveryPlan.context);
      setPromptTokens((prev) => Math.min(prev, recoveryPlan.context));
    },
  };

  const gguf = activeMode === 'optimize' && resolvedModel.gguf;

  if (restoring)
    return (
      <p role="status" className="p-4">
        Loading shared hardware…
      </p>
    );

  const fits = activeSim && activeSim.engineCompatible && activeSim.status !== 'oom';
  const needsArtifact = selectedModelId === 'custom' && !gguf;
  const canRun = !needsArtifact && !platformIssue && activeSim && canLaunch(activeSim);
  const incomplete = !setupComplete && activeMode !== 'cost';
  const statusText =
    platformIssue ??
    activeSim?.unsupportedReason ??
    (activeSim?.status === 'oom'
      ? activeSim.effectiveQuantLabel + ' · ' + memoryMargin(activeSim)
      : null) ??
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
      <span className={setupComplete ? 'rl-full-zoom' : undefined}>
        {zoom ? 'Fit diagram to screen' : 'Enlarge diagram'}
      </span>
      {setupComplete && (
        <span className="rl-small-zoom">{zoom ? 'Hide diagram' : 'Show hardware diagram'}</span>
      )}
    </button>
  );
  const panelMode = incomplete ? activeMode : 'optimize';
  const isLocal = selectedModelId === 'custom';
  const deviceTargets: { name: string; value: string; target: NonNullable<InspectorTarget> }[] = [
    ...topology.activeGpuSlots.map((slot) => ({
      name: topology.isUnifiedRig
        ? 'System'
        : 'GPU' + (topology.activeGpuSlots.length > 1 ? ' ' + (slot.slotIndex + 1) : ''),
      value: slot.gpu.shortName,
      target: { kind: 'gpu' as const, slotIndex: slot.slotIndex },
    })),
    {
      name: 'CPU',
      value: matchedCpuChipLabel ?? topology.cpuFamily.shortLabel,
      target: { kind: 'cpu' },
    },
    {
      name: topology.isUnifiedRig ? 'Unified memory' : 'RAM',
      value: rig.hostRamGB + ' GiB',
      target: { kind: 'ram' },
    },
    { name: 'Storage', value: topology.storageSpec.shortLabel, target: { kind: 'storage' } },
  ];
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
              disabled={isLocal || !!platformIssue}
              aria-describedby={isLocal ? tablistId + '-local' : undefined}
              onClick={() => void handleCopyShareLink()}
              className="tw-action tw-bordered"
              title={isLocal ? 'Imported models stay local' : 'Copy a link to this setup'}
            >
              <ToolIcon name={shareState === 'copied' ? 'check' : 'share'} />
              {shareState === 'copied' ? 'Copied' : 'Share setup'}
            </button>
          )}
        </div>
      </div>
      {isLocal && !incomplete && (
        <p className="tw-note" id={tablistId + '-local'}>
          Imported models stay on this device. Select a catalog model to share a setup.
        </p>
      )}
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
              'Shared links omit filters and imports.'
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
                ref={resultRef}
                tabIndex={-1}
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
                  ) : platformIssue ? (
                    <button
                      type="button"
                      className="tw-primary"
                      onClick={() => handleSelectCanvasTarget({ kind: 'cpu' })}
                    >
                      Edit system
                    </button>
                  ) : workloadRecovery ? (
                    <button type="button" className="tw-primary" onClick={workloadRecovery.apply}>
                      {workloadRecovery.label}
                    </button>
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
                <div className="rl-summary-tools">
                  {selectedCandidateKey && activeSim ? (
                    <span className="rl-manual">{activeSim.engine.shortLabel} selected</span>
                  ) : (
                    <span>
                      {formatContextLabel(Math.min(targetContext, resolvedModel.maxContext))}{' '}
                      {batchSize > 1 ? 'per user' : 'context'} · {batchSize}{' '}
                      {batchSize > 1 ? 'users' : 'user'}
                    </span>
                  )}
                  {faster && (
                    <span className="rl-alternative">
                      <span>
                        Faster estimate · <b>{faster.engine.shortLabel}</b> ·{' '}
                        {faster.effectiveQuantLabel} · {faster.config.kvPrecisionId.toUpperCase()}{' '}
                        KV · {faster.estimatedTokPerSec.toFixed(1)} tok/s
                        {batchSize > 1 ? ' per user' : ''}
                      </span>
                      <button type="button" onClick={() => handleSelectRuntimeSimulation(faster)}>
                        Switch to {faster.engine.shortLabel}
                      </button>
                    </span>
                  )}
                  {previousSetup && (
                    <button type="button" onClick={undoTuning} title="Undo the last tuning change">
                      <ToolIcon name="reset" />
                      Undo
                    </button>
                  )}
                  {calculatorLink.url && (
                    <div className="rl-check">
                      {calculatorLink.differences.length > 0 ? (
                        <details>
                          <summary>
                            Check in Calculator <span>with changes</span>
                            <ToolIcon name="down" />
                          </summary>
                          <ul>
                            {calculatorLink.differences.map((note) => (
                              <li key={note}>{note}</li>
                            ))}
                          </ul>
                          <a href={calculatorLink.url}>
                            Open adjusted setup <ToolIcon name="arrow" />
                          </a>
                        </details>
                      ) : (
                        <a href={calculatorLink.url}>
                          Check in Calculator <ToolIcon name="arrow" />
                        </a>
                      )}
                    </div>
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
                  <div className="rl-components" role="group" aria-label="Edit components">
                    {deviceTargets.map(({ name, value, target }) => (
                      <button
                        type="button"
                        key={name}
                        onClick={() => handleSelectCanvasTarget(target)}
                      >
                        <span>{name}</span>
                        <strong>{value}</strong>
                      </button>
                    ))}
                  </div>
                  {diagramZoom}
                  <div className="tw-dock">
                    {!!solveResult?.recipes.length && (
                      <div className="tw-between">
                        <span>{isCustomOrAlternateSetup ? 'Re-optimize' : 'Optimize for'}</span>
                        {solveResult && solveResult.recipes.length > 0 && (
                          <div
                            role="group"
                            aria-label="Optimization presets"
                            className="tw-segments"
                          >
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
                                    restoreAuto(recipe.role);
                                  }}
                                >
                                  {goalShortLabel(recipe.role)}
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    )}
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
                          onChange={(e) => handleChangeUsers(Number(e.target.value))}
                        >
                          {userOptions(batchSize, !!gguf).map((n) => (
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
                      onChangePinnedQuantId={(value) => {
                        keepCurrentEngine();
                        setPinnedQuantId(value);
                      }}
                      pinnedKvPrecisionId={pinnedKvPrecisionId}
                      onChangePinnedKvPrecisionId={(value) => {
                        keepCurrentEngine();
                        setPinnedKvPrecisionId(value);
                      }}
                      targetContext={targetContext}
                      onChangeTargetContext={handleChangeTargetContext}
                      promptTokens={promptTokens}
                      onChangePromptTokens={(val) => {
                        rememberTuning();
                        setPromptTokens(val);
                      }}
                      batchSize={batchSize}
                      onChangeBatchSize={handleChangeUsers}
                      minUsableTokPerSec={minQualitySpeed}
                      onChangeMinUsableTokPerSec={setMinQualitySpeed}
                      speculativePreference={speculativePreference}
                      onChangeSpeculativePreference={(val) => {
                        rememberTuning();
                        setSpeculativePreference(val);
                      }}
                      speculativeWorkload={speculativeWorkload}
                      onChangeSpeculativeWorkload={(val) => {
                        rememberTuning();
                        setSpeculativeWorkload(val);
                      }}
                      autoSim={baseRecipe?.simulation ?? null}
                      onChangeElectricity={handleChangeElectricity}
                      onRestoreAuto={restoreFormats}
                      onChangeFile={() => handleSelectCanvasTarget({ kind: 'model' })}
                      workloadRecovery={workloadRecovery}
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
