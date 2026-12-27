// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { emptyImports, updateImports } from './rig-lab/labImports';
import { ModelPicker } from './SearchablePickers';
import { EditHardware, EditWorkload } from './rig-lab/LabSetup';
import { capacityOnly, contextName, type Workload } from './rig-lab/labWorkflow';
import { ResultMetrics } from './rig-lab/ResultMetrics';
import { DeskBoard } from './rig-lab/DeskBoard';
import { DeskModels } from './rig-lab/DeskModels';
import { DeskIcon, type DeskGlyph } from './rig-lab/DeskIcon';
import {
  Examples,
  HardwareList,
  SystemPicker,
  TrialComparison,
  type Trial,
} from './rig-lab/DeskExtras';
import { PartsPicker } from './rig-lab/PartsPicker';
import {
  defaultRig,
  emptySlots,
  fullSlots,
  partLabels,
  missingParts,
  withInstalled,
  withoutPart,
  type SlotKind,
  type SlotFlags,
} from './rig-lab/deskState';
import { useDeskHistory } from './rig-lab/useDeskHistory';
import './rig-lab/Desktop.css';
import { allowsLabMemory, labMemoryTier, type LabMemoryPreference } from '@lib/utils/labMemory';
import { ToolIcon } from './ToolControls';
import './tool-workspace.css';
import './rig-lab/lab-selection.css';
import { contextOptions, userOptions, memoryMargin, simulateTunedRun } from './rig-lab/tuneFormats';
import { manualRuntime, fasterAlternative, restoreManualConfig } from '@lib/utils/rigSelection';
import { rigPlatformIssue, supportsArcBuild } from '@lib/utils/rigPlatform';
import {
  Component,
  cloneElement,
  type ReactElement,
  useLayoutEffect,
  type ReactNode,
  Suspense,
  lazy,
  memo,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useReducer,
  useState,
} from 'react';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  getLabQuantFormat,
  resolveModel,
  type CustomModelSpec,
  type KvPrecisionId,
  type LabQuantId,
  type ModelPreset,
} from '@lib/utils/llmVramEngine';
import { importFormatNote } from './rig-lab/LabImportButton';
import {
  classifyRigPlacement,
  llamaBackendChoice,
  supportsCpuExperts,
  supportsLegacySycl,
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
  labPresetId,
  parseLabQuery,
  recipeConfigKey,
  serializeLabQuery,
  type LabMode,
  type LabUseCase,
  type LabSetup,
  type RigCostSettings,
} from '@lib/utils/rigLabQuery';
import { EmbedButton } from '@components/ui/EmbedButton';
import type { InspectorTarget } from './rig-lab/RigWorkbenchCanvas';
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

// Keep the catalog mounted to retain local imports, filters and pagination.
// While it is hidden, tuning a single model should never rerank the entire catalog.
const CatalogCache = memo(
  ({ children }: { visible: boolean; children: ReactNode }) => <>{children}</>,
  (_, next) => !next.visible,
);

export interface LlmRigLabProps {
  readonly embedMode?: boolean;
}

type RigSolverModule = typeof import('@lib/utils/rigSolver');

const {
  selectedModelId: DEFAULT_MODEL_ID,
  targetContext: DEFAULT_CONTEXT,
  promptTokens: DEFAULT_PROMPT_TOKENS,
  batchSize: DEFAULT_BATCH_SIZE,
  minQualitySpeed: DEFAULT_MIN_SPEED,
  speculativePreference: DEFAULT_SPEC_PREF,
  speculativeWorkload: DEFAULT_SPEC_WORKLOAD,
} = DEFAULT_LAB_SETUP;

function canLaunch(sim: RigSimulationResult) {
  return (
    sim.engineCompatible &&
    sim.status !== 'oom' &&
    sim.runCommand.split('\n').some((line) => line.trim() && !line.trimStart().startsWith('#'))
  );
}

const LAB_MODES: readonly { id: LabMode; label: string; icon: DeskGlyph }[] = [
  { id: 'optimize', label: 'Build', icon: 'build' },
  { id: 'rank', label: 'Models that fit', icon: 'search' },
  { id: 'cost', label: 'Rent vs. buy', icon: 'cost' },
];
const panels = {
  hardware: 'Hardware',
  os: 'Operating system',
  compute: 'Choose compute',
  models: 'Models',
  examples: 'Example rigs',
  compare: 'Compare runs',
  help: 'Lab guide',
  results: 'Simulation',
  ...partLabels,
};
type Panel = keyof typeof panels;
const tools: readonly { id: Panel; icon: DeskGlyph; label: string }[] = [
  { id: 'hardware', icon: 'chip', label: 'Hardware' },
  { id: 'models', icon: 'layers', label: 'Models' },
  { id: 'examples', icon: 'cube', label: 'Examples' },
  { id: 'compare', icon: 'compare', label: 'Compare' },
];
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
  const [useCase, setUseCase] = useState<LabUseCase>('general');
  const [memoryPreference, setMemoryPreference] = useState<LabMemoryPreference>('ram');
  const [edit, setEdit] = useState<'hardware' | 'workload' | null>(null);

  const [panel, setPanel] = useState<Panel | null>(null);
  const [partIndex, setPartIndex] = useState(0);
  const [slots, setSlots] = useState<SlotFlags>(emptySlots);
  const [baseline, setBaseline] = useState<Trial | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const [motionPaused, setMotionPaused] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [sheetHeight, setSheetHeight] = useState(63);
  const missing = missingParts(slots, memoryPreference);
  const setupComplete = missing.length === 0;
  const [solverFailed, setSolverFailed] = useState(false);
  const [rankVisited, setRankVisited] = useState(false);
  const [imports, dispatchImport] = useReducer(updateImports, emptyImports);
  const [modelChosen, setModelChosen] = useState(false);
  const [rig, setRig] = useState<RigSpec>(defaultRig);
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
  const [priority, setSelectedRecipeRole] = useState<LabSetup['selectedRecipeRole']>('balanced');
  const [selectedCandidateKey, setSelectedCandidateKey] = useState<string | null>(null);
  const [manualConfig, setManualConfig] = useState<RigRunConfig | null>(null);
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
  const inspectorRef = useRef<HTMLElement>(null);
  const resultsRef = useRef<HTMLElement>(null);
  const [previewCommand, setPreviewCommand] = useState(false);

  const revealSummary = useCallback(() => {
    setPanel(null);
    setExpanded(false);
    setCollapsed(false);
  }, []);
  const panelTrigger = useRef<HTMLElement | null>(null);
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
      setBaseline(null);
      setActiveMode(s.mode);
      setRankVisited(false);
      setCollapsed(false);
      setModelChosen(
        (s.mode === 'cost' || s.setupComplete) &&
          new URLSearchParams(window.location.search).get('emptyModel') !== '1',
      );
      setWizardVersion((v) => v + 1);
      setEdit(null);
      setPanel(null);
      setUseCase(s.useCase);
      setMemoryPreference(s.memoryPreference);
      setSelectedModelId(s.selectedModelId);
      dispatchImport({ kind: 'clear' });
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
      setManualConfig(restoreManualConfig(s));
      setPinnedQuantId(s.pinnedQuantId);
      setPinnedKvPrecisionId(s.pinnedKvPrecisionId);
      setCostSettings(s.costSettings);

      setSlots(
        s.setupComplete
          ? {
              ...fullSlots,
              storage:
                s.memoryPreference === 'ssd' ||
                new URLSearchParams(window.location.search).get('emptyDrive') !== '1',
            }
          : emptySlots,
      );
      setMatchedCpuChipLabel(null);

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
        const state = parseLabQuery(params, mod?.RIG_ARCHETYPE_PRESETS);
        apply(
          !params.has('mode') && !params.has('model') && !state.setupComplete
            ? {
                ...state,
                mode: 'optimize',
                memoryPreference: params.has('memory') ? state.memoryPreference : 'ram',
              }
            : state,
        );
        if (preset && !params.has('preset') && !params.has('rig')) {
          setSetupNotice('This older model link uses the example RTX 4090 PC.');
        }
      } catch (error) {
        if (request !== revision) return;
        apply({ ...DEFAULT_LAB_SETUP, mode: 'optimize', memoryPreference: 'ram' });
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

  // The grid remains usable while the solver loads.
  useEffect(() => {
    if (solverMod) return;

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
  }, [solverMod]);

  // Prefetch the inspector while the visitor finishes setup.
  useEffect(() => {
    if (setupComplete) {
      // Prefetch is optional. If it fails the panel boundary handles the actual load.
      void import('./rig-lab/ComponentInspector').catch(() => undefined);
    }
  }, [setupComplete]);

  const topology = useMemo(() => resolveRigTopology(rig), [rig]);
  // An expert count belongs to the selected model, not to every model in the catalog.
  const catalogRig = useMemo(() => rig.cpuExpertLayers === undefined
    ? rig : { ...rig, cpuExpertLayers: undefined }, [rig]);
  const catalogTopology = useMemo(() => catalogRig === rig ? topology : resolveRigTopology(catalogRig),
    [catalogRig, rig, topology]);
  const resolvedModel = useMemo(
    () => resolveModel(selectedModelId, customModel),
    [selectedModelId, customModel],
  );

  const capacity = capacityOnly(rig);
  const memoryOnly =
    capacity || (selectedModelId === 'custom' && !resolvedModel.gguf && !resolvedModel.basalt);
  const selectedRecipeRole: RecipeRole =
    (capacity || (activeMode === 'optimize' && memoryOnly)) && priority !== 'max_context'
      ? 'best_quality'
      : priority === 'balanced'
        ? 'max_speed'
        : priority;
  const workloadConflict =
    activeMode !== 'rank' &&
    (modelChosen || activeMode === 'cost') &&
    (targetContext > resolvedModel.maxContext || (!!resolvedModel.gguf && batchSize > 1));
  const approvedContext = Math.min(targetContext, resolvedModel.maxContext);
  const approvedBatch = resolvedModel.gguf ? 1 : batchSize;
  const choosingModel = activeMode === 'optimize' && setupComplete && !modelChosen;
  useEffect(() => {
    if (activeMode === 'rank' && setupComplete) setRankVisited(true);
  }, [activeMode, setupComplete]);

  // Solve optimal recipes once setup completes
  const solveResult: Mode1SolveResult | null = useMemo(() => {
    if (
      activeMode !== 'optimize' ||
      choosingModel ||
      workloadConflict ||
      !solverMod ||
      !setupComplete
    )
      return null;
    return solverMod.solveOptimalRecipes(rig, resolvedModel, {
      memoryPreference,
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
    choosingModel,
    workloadConflict,
    memoryPreference,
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
        memoryPreference,
        includeAllCandidates: true,
      },
      solveResult,
    );
  }, [
    activeMode,
    memoryPreference,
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
  const blockedPlacement =
    activeSim &&
    activeSim.engineCompatible &&
    activeSim.status !== 'oom' &&
    !allowsLabMemory(activeSim, memoryPreference)
      ? 'This selection needs ' +
        (labMemoryTier(activeSim) === 'ssd' ? 'SSD storage' : 'system RAM') +
        '. Edit the workload or choose Auto.'
      : null;
  const displayedRecipe =
    activeRecipe && blockedPlacement
      ? {
          ...activeRecipe,
          simulation: {
            ...activeRecipe.simulation,
            engineCompatible: false,
            unsupportedReason: blockedPlacement,
          },
        }
      : activeRecipe;
  const activePlacement = useMemo(
    () => (activeSim ? classifyRigPlacement(activeSim) : null),
    [activeSim],
  );

  // Exact deterministic speedouts matching internal engine & inspector 1:1 (zero artificial jitter)
  const displayTokPerSec =
    activeSim?.engineCompatible && activeSim.status !== 'oom' ? activeSim.estimatedTokPerSec : 0;

  const handleChangeRig = useCallback(
    (nextRig: RigSpec) => {
      if (setupComplete) {
        const issue = rigPlatformIssue(nextRig);
        if (issue) {
          setSetupNotice(issue);
          return;
        }
      }
      if (nextRig.cpuExpertLayers !== undefined && !supportsCpuExperts(nextRig)) {
        nextRig = { ...nextRig, cpuExpertLayers: undefined };
      }
      const clearBuild = nextRig.arcBuild !== undefined && !supportsArcBuild(nextRig);
      if (clearBuild) nextRig = { ...nextRig, arcBuild: undefined };
      if (nextRig.llamaBackend && (!llamaBackendChoice(nextRig) ||
          (nextRig.llamaBackend === 'sycl_legacy' && !supportsLegacySycl(nextRig)))) {
        nextRig = { ...nextRig, llamaBackend: undefined };
        setSetupNotice('This setup uses its default GPU backend. The previous backend override was cleared.');
      } else {
        setSetupNotice(clearBuild ? 'The Arc build setting was cleared for this hardware.' : '');
      }

      setRig(nextRig.label ? { ...nextRig, label: undefined } : nextRig);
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

  const handleStartOver = useCallback(() => {
    setActiveMode('optimize');
    setPanel(null);
    setBaseline(null);
    setEdit(null);
    setRankVisited(false);
    setModelChosen(false);
    setUseCase('general');
    setMemoryPreference('ram');
    setSetupNotice('');
    setCostSettings(DEFAULT_LAB_SETUP.costSettings);

    setWizardVersion((v) => v + 1);

    setPreviewCommand(false);

    setSlots(emptySlots);
    setRig(defaultRig);
    setActivePresetId(null);
    setMatchedCpuChipLabel(null);
    setSelectedModelId(DEFAULT_MODEL_ID);
    dispatchImport({ kind: 'clear' });
    setCustomModel(DEFAULT_CALCULATOR_STATE.customModel);
    setTargetContext(DEFAULT_CONTEXT);
    setPromptTokens(DEFAULT_PROMPT_TOKENS);
    setBatchSize(DEFAULT_BATCH_SIZE);
    setMinQualitySpeed(DEFAULT_MIN_SPEED);
    setSpeculativePreference(DEFAULT_SPEC_PREF);
    setSpeculativeWorkload(DEFAULT_SPEC_WORKLOAD);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSelectedRecipeRole('balanced');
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

  const handleSelectModelById = useCallback((modelId: string) => {
    const found = MODEL_PRESETS.find((m) => m.id === modelId);
    if (!found) return;

    setSelectedModelId(found.id);
    setRig(prev => prev.cpuExpertLayers === undefined ? prev : { ...prev, cpuExpertLayers: undefined });
    setModelChosen(true);
    setSetupNotice('');

    setPreviewCommand(false);
    setSpeculativePreference((pref) =>
      (pref === 'mtp' && !found.mtpHeads) || (pref === 'dflash' && !found.supportsDflash)
        ? 'auto'
        : pref,
    );
    // Keep the requested workload and manual runtime. Surface incompatible combinations.
  }, []);

  const handleImportCustomModel = useCallback(
    (spec: CustomModelSpec, detectedNotes?: readonly string[]) => {
      // The solver restricts the file to its runtime and quant. Clear manual
      // overrides from the old model before selecting a new recipe.
      if (spec.gguf) setSpeculativePreference('off');
      setSetupNotice('');

      dispatchImport({ kind: 'add', spec, detectedNotes });
      setCustomModel(spec);
      setSelectedModelId('custom');
      setRig(prev => prev.cpuExpertLayers === undefined ? prev : { ...prev, cpuExpertLayers: undefined });
      setModelChosen(true);
      setPreviewCommand(false);
      setSelectedCandidateKey(null);
      setManualConfig(null);
      setPinnedQuantId(null);
      setPinnedKvPrecisionId(null);
    },
    [],
  );

  function restoreFormats() {
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }

  function restoreAuto(goal: RecipeRole = 'max_speed') {
    setSelectedCandidateKey(null);
    setManualConfig(null);
    setSelectedRecipeRole(goal);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }

  function handleSelectRuntimeSimulation(sim: RigSimulationResult) {
    if (resultsRef.current) resultsRef.current.scrollTop = 0;
    setSelectedCandidateKey(recipeConfigKey(sim));
    setManualConfig(sim.config);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }

  function keepCurrentEngine() {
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
        handleImportCustomModel(customSpec);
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

      setPreviewCommand(false);
      setEditorTarget(null);
      setInspectorTab('overview');

      setActiveMode('optimize');
      revealSummary();
    },
    [handleImportCustomModel, handleSelectModelById, speculativePreference, revealSummary],
  );

  const handleLoadRigOntoBench = useCallback(
    (nextRig: RigSpec, model: ModelPreset, simulation: RigSimulationResult) => {
      setSlots(fullSlots);
      setRig((prev) => ({
        ...nextRig,
        electricityUsdPerKwh: prev.electricityUsdPerKwh ?? nextRig.electricityUsdPerKwh ?? 0.16,
      }));
      setActivePresetId(null);
      setMatchedCpuChipLabel(null);
      handleSelectModelForMode1(model, model.id === 'custom' ? customModel : undefined, {
        context: simulation.config.contextLength,
        simulation,
      });
    },
    [handleSelectModelForMode1, customModel],
  );

  const handleChangeElectricity = useCallback((val: number) => {
    const clamped = Math.max(0.01, Math.min(1.0, Number(val.toFixed(2))));
    setRig((prev) => ({ ...prev, electricityUsdPerKwh: clamped }));
  }, []);

  function handleChangeTargetContext(ctx: number) {
    setTargetContext(ctx);
    setPromptTokens((prev) => Math.min(prev, ctx));
  }

  function handleChangeUsers(users: number) {
    setBatchSize(users);
  }

  const handleCopyShareLink = useCallback(async () => {
    if (typeof window === 'undefined') return;
    let qs: string;
    try {
      qs = serializeLabQuery({
        mode: activeMode,
        useCase,
        memoryPreference,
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
        selectedRecipeRole: priority,
        candidatePlacement: manual?.config ?? manualConfig ?? undefined,
        selectedCandidateKey: manual ? recipeConfigKey(manual) : selectedCandidateKey,
        pinnedQuantId,
        pinnedKvPrecisionId,
        costSettings,
      });
    } catch (error) {
      setSetupNotice(error instanceof Error ? error.message : 'Unable to share this setup.');
      return;
    }
    if (setupComplete && !slots.storage) qs += '&emptyDrive=1';
    if (!modelChosen && activeMode !== 'optimize') qs += '&emptyModel=1';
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
    useCase,
    memoryPreference,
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
    priority,
    selectedCandidateKey,
    manual,
    manualConfig,
    pinnedQuantId,
    pinnedKvPrecisionId,
    costSettings,
    slots.storage,
    modelChosen,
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
      switchView(LAB_MODES[nextIdx].id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  const mode2And3SpecPref: 'auto' | 'off' = speculativePreference === 'off' ? 'off' : 'auto';
  const electricityUsdPerKwh = rig.electricityUsdPerKwh ?? 0.16;

  const calculatorLink = useMemo(
    () => buildRigCalculatorLink(activeSim, rig, selectedModelId),
    [activeSim, rig, selectedModelId],
  );

  useEffect(() => {
    setCliCopyState('idle');
  }, [activeSim?.runCommand]);
  const missingCandidate = !!selectedCandidateKey && !!solveResult && !manual;
  const faster =
    !memoryOnly && !blockedPlacement && activeSim
      ? fasterAlternative(activeSim, runtimeComparisonRows, true)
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
        memoryPreference,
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
          label: 'Try Auto at ' + contextName(context) + (users !== batchSize ? ' · 1 user' : ''),
        };
      }
      if (batchSize === 1) break;
    }
  }, [
    solverMod,
    memoryPreference,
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

  const fits =
    !blockedPlacement && activeSim && activeSim.engineCompatible && activeSim.status !== 'oom';
  const needsArtifact = memoryOnly;
  const canRun =
    !blockedPlacement && !needsArtifact && !platformIssue && activeSim && canLaunch(activeSim);

  const statusText =
    blockedPlacement ??
    platformIssue ??
    activeSim?.unsupportedReason ??
    solveResult?.cannotFitDiagnostic?.unsupportedReason ??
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
  const isLocal = selectedModelId === 'custom';
  const workload: Workload = {
    useCase,
    targetContext,
    batchSize,
    memoryPreference,
    selectedRecipeRole: activeMode === 'rank' && !capacity ? priority : selectedRecipeRole,
  };
  const cost = activeMode === 'cost';
  const test = activeMode === 'optimize';
  const mainMemory = !cost && slots.gpu && (topology.isCpuOnlyRig || topology.isUnifiedRig);
  const workloadOptions = {
    rank: activeMode === 'rank',
    maxContext:
      cost || (test && modelChosen) ? Math.min(resolvedModel.maxContext, 2097152) : undefined,
    file: (cost || test) && !!resolvedModel.gguf,
    capacity: capacity && !cost,
    architectureOnly: test && memoryOnly && !capacity,
    manualRuntime: test && selectedCandidateKey ? activeSim?.engine.shortLabel : undefined,
    mainMemory,
    cost,
  };
  function changeWorkload(next: Workload) {
    if (next.useCase !== useCase) {
      setUseCase(next.useCase);
      setSpeculativeWorkload(
        next.useCase === 'coding' || next.useCase === 'general' ? 'code' : 'prose',
      );
    }
    if (next.selectedRecipeRole !== workload.selectedRecipeRole) {
      setSelectedRecipeRole(next.selectedRecipeRole);
      if (test) {
        setSelectedCandidateKey(null);
        setManualConfig(null);
        setPinnedKvPrecisionId(null);
        setPinnedQuantId(null);
      }
    }
    setMemoryPreference(next.memoryPreference);
    setTargetContext(next.targetContext);
    setPromptTokens((prev) => Math.min(prev, next.targetContext));
    setBatchSize(next.batchSize);
  }
  const modelPicker = (
    <ModelPicker
      selectedModelId={selectedModelId}
      resolvedModel={resolvedModel}
      showFileSource
      onSelectPreset={(m) => {
        handleSelectModelById(m.id);
        if (setupComplete) revealSummary();
      }}
      onImportHfModel={(spec) => handleImportCustomModel(spec)}
    />
  );
  const [resetting, setResetting] = useState(false);
  const closePanel = () => {
    setPanel(null);
    setExpanded(false);
    setEditorTarget(null);
    const from = panelTrigger.current;
    if (from?.isConnected) from.focus({ preventScroll: true });
  };
  const showResults = test && setupComplete && modelChosen;
  const page = panel ?? (showResults && !collapsed ? 'results' : null);
  const part =
    panel === 'compute'
      ? 'gpu'
      : panel && Object.hasOwn(partLabels, panel)
        ? (panel as SlotKind)
        : null;
  const ranked = activeMode === 'rank' && setupComplete;
  const openWorkload = () => setEdit('workload');
  function openPanel(next: Panel) {
    if (panel === next && !Object.hasOwn(partLabels, next)) {
      closePanel();
      return;
    }
    panelTrigger.current = document.activeElement as HTMLElement | null;
    setPanel(next);
    setSetupNotice('');
    setExpanded(false);
    if (next === 'results') setCollapsed(false);
  }
  function chooseCompute() {
    setPartIndex(0);
    openPanel('compute');
  }
  function pick(part: SlotKind, index = 0) {
    if (part === 'gpu' && (!slots.gpu || topology.isCpuOnlyRig)) return chooseCompute();
    setPartIndex(index);
    openPanel(topology.isUnifiedRig && part !== 'storage' ? 'unified' : part);
  }
  function chooseOS(osEnv: RigSpec['osEnv']) {
    const next = { ...rig, osEnv };
    if (rigPlatformIssue(next)) return;
    if (!slots.os || slots.autoOS) setSlots({ ...slots, os: true, autoOS: false });
    if (osEnv !== rig.osEnv) handleChangeRig(next);
    setCollapsed(false);
    closePanel();
  }
  function switchView(mode: LabMode) {
    setActiveMode(mode);
    setPanel(null);
    setExpanded(false);
    setCollapsed(false);
    setSetupNotice('');
    setEditorTarget(null);
  }
  function showCatalog() {
    switchView('rank');
  }
  function showTune() {
    if (!modelChosen) return openPanel('models');
    if (!setupComplete) return openPanel('hardware');
    setInspectorTab('tune');
    setEditorTarget(null);
    setCollapsed(false);
    setPanel(null);
    setExpanded(true);
  }
  function install(next: RigSpec, label?: string | null) {
    if (!part) return;
    const installed = withInstalled(slots, part, next, rig);
    const issue = rigPlatformIssue(installed.rig);
    if (issue) {
      setSetupNotice(issue);
      return;
    }
    setSlots(installed.slots);
    handleChangeRig(installed.rig);
    if (label !== undefined) setMatchedCpuChipLabel(label);
    setCollapsed(false);
    closePanel();
  }
  function removePart() {
    if (!part) return;
    const next = withoutPart(rig, slots, part, partIndex, topology.hostPcieGen);
    handleChangeRig(next.rig);
    setSlots(next.slots);
    if (part === 'cpu' || part === 'unified') setMatchedCpuChipLabel(null);
    closePanel();
  }
  function chooseExample(p: NonNullable<typeof solverMod>['RIG_ARCHETYPE_PRESETS'][number]) {
    setRig({ ...p.rig, electricityUsdPerKwh });
    setSlots(fullSlots);
    setActivePresetId(p.id);
    setMatchedCpuChipLabel(null);
    if (!modelChosen) handleSelectModelById('llama-3.1-8b');
    setPanel(null);
    setCollapsed(false);
    setInspectorTab('overview');
    setEditorTarget(null);
    setSetupNotice('');
  }
  function chooseModel(id: string) {
    setInspectorTab('overview');
    const local = imports.records.find((r) => r.id === id);
    if (local) handleImportCustomModel(local.customSpec, local.detectedNotes);
    else handleSelectModelById(id);
    switchView('optimize');
  }
  function deselect() {
    setRig(prev => prev.cpuExpertLayers === undefined ? prev : { ...prev, cpuExpertLayers: undefined });
    setModelChosen(false);
    setSelectedModelId(DEFAULT_MODEL_ID);
    setSelectedCandidateKey(null);
    setManualConfig(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
    setPanel(null);
  }
  const currentImport = imports.records.find((r) => r.customSpec === customModel);
  const { undo, redo, canUndo, canRedo } = useDeskHistory(
    {
      rig,
      slots,
      modelChosen,
      selectedModelId,
      customModel,
      activePresetId,
      matchedCpuChipLabel,
      targetContext,
      promptTokens,
      batchSize,
      minQualitySpeed,
      speculativePreference,
      speculativeWorkload,
      priority,
      selectedCandidateKey,
      manualConfig,
      pinnedQuantId,
      pinnedKvPrecisionId,
      memoryPreference,
      useCase,
      costSettings,
    },
    (s) => {
      setRig(s.rig);
      setSlots(s.slots);
      setModelChosen(s.modelChosen);
      setSelectedModelId(s.selectedModelId);
      setCustomModel(s.customModel);
      setActivePresetId(s.activePresetId);
      setMatchedCpuChipLabel(s.matchedCpuChipLabel);
      setTargetContext(s.targetContext);
      setPromptTokens(s.promptTokens);
      setBatchSize(s.batchSize);
      setMinQualitySpeed(s.minQualitySpeed);
      setSpeculativePreference(s.speculativePreference);
      setSpeculativeWorkload(s.speculativeWorkload);
      setSelectedRecipeRole(s.priority);
      setSelectedCandidateKey(s.selectedCandidateKey);
      setManualConfig(s.manualConfig);
      setPinnedQuantId(s.pinnedQuantId);
      setPinnedKvPrecisionId(s.pinnedKvPrecisionId);
      setMemoryPreference(s.memoryPreference);
      setUseCase(s.useCase);
      setCostSettings(s.costSettings);
      setPanel(null);
      setEditorTarget(null);
      setSetupNotice('');
      setPreviewCommand(false);
      if (cost && !s.modelChosen) setActiveMode('optimize');
    },
    wizardVersion,
  );
  useEffect(() => {
    const keyboard = (event: KeyboardEvent) => {
      if (edit || document.querySelector('dialog[open]') || event.defaultPrevented) return;
      if (event.key === 'Escape') {
        if (resetting) setResetting(false);
        else if (panel) closePanel();
        else if (!test) switchView('optimize');
        else setCollapsed(true);
        return;
      }
      if (
        event.target instanceof HTMLElement &&
        event.target.closest('input,select,textarea,[contenteditable]')
      )
        return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') {
        event.preventDefault();
        if (event.shiftKey) redo();
        else undo();
      }
    };
    window.addEventListener('keydown', keyboard);
    return () => window.removeEventListener('keydown', keyboard);
  });
  useEffect(() => {
    if (!panel) return;
    const el = inspectorRef.current;
    if (el && !el.contains(document.activeElement))
      (el.querySelector<HTMLElement>('input[type=search],input[placeholder]') ?? el).focus({
        preventScroll: true,
      });
  }, [panel, partIndex]);
  const busy = restoring || !solverMod;
  const haveParts = Object.values(slots).some(Boolean);
  const nextPart = missing[0] ?? null;
  const goNext = () => {
    if (nextPart === 'os') openPanel('os');
    else if (nextPart) pick(nextPart);
  };
  const isReady = !!(activeSim && !blockedPlacement && activeSim.engineCompatible);
  const canShare =
    !restoring &&
    (setupComplete || cost) &&
    !isLocal &&
    !platformIssue &&
    !choosingModel &&
    !workloadConflict;
  const shareHint = isLocal
    ? 'Imported models stay local'
    : !canShare
      ? 'Finish the setup to share it'
      : 'Copy a link to this setup';
  const hint = nextPart
    ? {
        gpu: 'Choose compute',
        os: 'Choose your OS',
        cpu: 'Add your CPU',
        ram: 'Add system RAM',
        storage: 'Add storage for SSD use',
      }[nextPart]
    : '';
  const stepCount = memoryPreference === 'ssd' ? 5 : 4;
  const info =
    setupNotice ||
    (restoring
      ? 'Loading shared hardware…'
      : solverFailed
        ? 'The simulation could not load. Reload this page to try again.'
        : missingCandidate
          ? 'Requested serving engine unavailable. Showing the current recommendation.'
          : '');
  const lastTab = tablistId + '-tab-' + activeMode;
  const viewId = tablistId + '-panel-' + activeMode;
  const onResize = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    setSheetHeight(Math.min(86, Math.max(32, 100 - (e.clientY / window.innerHeight) * 100)));
  };
  const drawerTitle =
    page === 'unified'
      ? topology.activeGpuSlots[0]?.gpu.isAppleSilicon
        ? 'Mac'
        : 'AI box'
      : page === 'gpu' && rig.gpus.length > 1
        ? 'GPU ' + (partIndex + 1)
        : page
          ? panels[page]
          : '';
  const readyLabel = busy
    ? 'Loading simulation…'
    : workloadConflict
      ? 'Check context'
      : fits
        ? activePlacement?.badgeLabel
        : blockedPlacement
          ? 'Check placement'
          : platformIssue || activeSim?.unsupportedReason || activeSim?.engineCompatible === false ||
              solveResult?.cannotFitDiagnostic?.unsupportedReason
            ? 'Unsupported'
            : 'Doesn’t fit';
  const conflict = workloadConflict && (
    <div className="ds-stack ds-warning" role="status">
      <strong>Check the workload for {resolvedModel.shortName}</strong>
      <span>
        {targetContext > approvedContext
          ? 'This model supports up to ' + approvedContext.toLocaleString('en-US') + ' tokens. '
          : ''}
        {batchSize > approvedBatch ? 'GGUF estimates support one user.' : ''}
      </span>
      <button
        className="ds-primary"
        onClick={() =>
          changeWorkload({ ...workload, targetContext: approvedContext, batchSize: approvedBatch })
        }
      >
        Use {contextName(approvedContext)} · {approvedBatch}{' '}
        {approvedBatch === 1 ? 'user' : 'users'}
      </button>
      <button className="ds-link" onClick={openWorkload}>
        Edit workload
      </button>
    </div>
  );
  const inspector = (
    <div className="tw-inspector ds-inspect">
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
          onChangeRig={(next) => {
            if (next.llamaBackend !== rig.llamaBackend || next.arcBuild !== rig.arcBuild ||
                next.cpuExpertLayers !== rig.cpuExpertLayers)
              keepCurrentEngine();
            handleChangeRig(next);
          }}
          matchedCpuChipLabel={matchedCpuChipLabel}
          onChangeMatchedCpuChipLabel={setMatchedCpuChipLabel}
          model={resolvedModel}
          modelId={selectedModelId}
          onSelectModelId={handleSelectModelById}
          onImportCustomModel={(spec) => handleImportCustomModel(spec)}
          solveResult={solveResult}
          activeRecipe={displayedRecipe}
          memoryPreference={memoryPreference}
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
            setPromptTokens(val);
          }}
          batchSize={batchSize}
          onChangeBatchSize={handleChangeUsers}
          minUsableTokPerSec={minQualitySpeed}
          onChangeMinUsableTokPerSec={setMinQualitySpeed}
          speculativePreference={speculativePreference}
          onChangeSpeculativePreference={(val) => {
            setSpeculativePreference(val);
          }}
          speculativeWorkload={speculativeWorkload}
          onChangeSpeculativeWorkload={(val) => {
            setSpeculativeWorkload(val);
          }}
          autoSim={baseRecipe?.simulation ?? null}
          onChangeElectricity={handleChangeElectricity}
          onRestoreAuto={restoreFormats}
          workloadRecovery={workloadRecovery}
          onOpenModelsTab={showCatalog}
        />
      </LabPanel>
    </div>
  );
  const result = showResults && (
    <section
      ref={resultsRef}
      className="ds-result ds-scroll"
      data-view={inspectorTab}
      aria-label="Estimated performance and memory"
      data-tone={tone}
      data-tool-result={
        busy || workloadConflict
          ? undefined
          : fits
            ? activeSim.status
            : activeSim?.engineCompatible
              ? 'oom'
              : 'unsupported'
      }
    >
      {busy ? (
        <p role="status" className="ds-tip">
          {solverFailed ? 'Simulation unavailable' : 'Loading the simulation…'}
        </p>
      ) : workloadConflict ? (
        conflict
      ) : (
        <>
          <div className="ds-result-main">
            <div className="ds-line">
              <button className="ds-model-title" onClick={() => openPanel('models')}>
                {resolvedModel.shortName}
              </button>
              <span className="ds-fit">
                {fits && <DeskIcon name="check" size={13} />}
                {readyLabel}
              </span>
            </div>
            {fits ? (
              <ResultMetrics
                hasComparison={runtimeComparisonRows.some(
                  (row) => row.fits && row.bestSimulation && row.engine.id !== activeSim.engine.id,
                )}
                sim={activeSim}
                memoryOnly={memoryOnly}
                capacity={capacity}
                faster={faster}
                select={handleSelectRuntimeSimulation}
                tune={showTune}
                manual={!!manual}
              />
            ) : (
              <p className="ds-warning" role="status">
                {statusText}
              </p>
            )}
            {isLocal && (
              <p className="ds-note">
                {resolvedModel.basalt && (
                  <>
                    <bdi>{resolvedModel.basalt.filename}</bdi> ·{' '}
                  </>
                )}
                {gguf && (
                  <>
                    GGUF{gguf.shardCount ? ' · ' + gguf.shardCount + ' parts' : ''} ·{' '}
                    <bdi>{gguf.filename}</bdi> ·{' '}
                  </>
                )}
                {!gguf && !resolvedModel.basalt && activeSim && <>{importFormatNote(activeSim)} </>}
                Imported models stay local. Sharing is off.
              </p>
            )}
            <div className="ds-actions">
              {canRun && activeSim ? (
                <>
                  <button
                    className="ds-primary"
                    data-tool-action="copy"
                    onClick={handleCopyLaunchCommand}
                  >
                    <ToolIcon name={cliCopyState === 'copied' ? 'check' : 'copy'} />
                    {cliCopyState === 'copied' ? 'Copied' : 'Copy command'}
                  </button>
                  <button
                    className="ds-link"
                    aria-label="Show launch command"
                    title="Show launch command"
                    aria-expanded={previewCommand}
                    onClick={() => setPreviewCommand((v) => !v)}
                  >
                    <ToolIcon name="terminal" />
                  </button>
                </>
              ) : blockedPlacement ? (
                <button className="ds-primary" onClick={() => restoreAuto(selectedRecipeRole)}>
                  Restore Auto
                </button>
              ) : workloadRecovery ? (
                <button className="ds-primary" onClick={workloadRecovery.apply}>
                  {workloadRecovery.label}
                </button>
              ) : (
                <button className="ds-link" onClick={showCatalog}>
                  Models that fit <DeskIcon name="arrow" size={15} />
                </button>
              )}
              {selectedCandidateKey && (
                <button className="ds-text" onClick={() => restoreAuto(selectedRecipeRole)}>
                  Auto
                </button>
              )}
            </div>
            {previewCommand && canRun && activeSim && (
              <pre tabIndex={0}>
                <code>{activeSim.runCommand}</code>
              </pre>
            )}
            <div className="rl-summary-tools">
              {selectedCandidateKey && activeSim ? (
                <span className="rl-manual">{activeSim.engine.shortLabel} selected</span>
              ) : (
                <span>
                  {contextName(Math.min(targetContext, resolvedModel.maxContext))}{' '}
                  {batchSize > 1 ? 'per user' : 'context'} · {batchSize}{' '}
                  {batchSize > 1 ? 'users' : 'user'}
                </span>
              )}
              {!blockedPlacement && !capacity && calculatorLink.url && (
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
          </div>
          {inspector}
        </>
      )}
    </section>
  );
  return (
    <div className="tw-workspace tw-lab lab-desktop" ref={rootRef} data-embed={embedMode}>
      <div className="ds-bar">
        <div className="ds-brand">
          <a href="/" target={embedMode ? '_blank' : undefined} aria-label="SeeingML home">
            <svg width="31" height="28" viewBox="0 0 44 36" aria-hidden="true" fill="currentColor">
              <path d="M2 19C6 10 12 4 22 4c5 0 9 2 12 5C22 4 14 19 2 19Zm40-2c-4 9-10 15-20 15-5 0-9-2-12-5 12 5 20-10 32-10Z" />
              <circle cx="22" cy="18" r="8.8" stroke="var(--desk-panel)" strokeWidth="2.4" />
              <circle cx="22" cy="18" r="4.1" fill="var(--desk-panel)" />
              <circle cx="25" cy="15" r="1.95" fill="#ffb45f" />
              <circle cx="37.6" cy="12" r="2.15" />
              <circle cx="6.4" cy="24" r="2.15" />
            </svg>
            <span>
              Seeing<span>ML</span>
            </span>
          </a>
          <h1>LLM Simulation Lab<span className="sr-only">: Rig Builder, Optimizer &amp; Cost Planner</span></h1>
        </div>
        <nav role="tablist" aria-label="LLM Simulation Lab Views" className="ds-modes">
          {LAB_MODES.map((m, idx) => (
            <button
              key={m.id}
              ref={(el) => {
                tabRefs.current[idx] = el;
              }}
              id={tablistId + '-tab-' + m.id}
              role="tab"
              aria-controls={tablistId + '-panel-' + m.id}
              aria-selected={activeMode === m.id}
              tabIndex={activeMode === m.id ? 0 : -1}
              onClick={() => switchView(m.id)}
              onKeyDown={(e) => handleTabKeyDown(e, idx)}
            >
              <DeskIcon name={m.icon} size={15} />
              {m.label}
            </button>
          ))}
        </nav>
        <div className="ds-bar-tools">
          <button aria-label="Undo" title="Undo (⌘/Ctrl Z)" disabled={!canUndo} onClick={undo}>
            <DeskIcon name="undo" />
          </button>
          <button aria-label="Redo" title="Redo (⇧ ⌘/Ctrl Z)" disabled={!canRedo} onClick={redo}>
            <DeskIcon name="redo" />
          </button>
          <i />
          {!embedMode && (
            <button
              className="ds-theme"
              aria-label="Switch theme"
              title="Switch theme"
              onClick={() => document.getElementById('theme-mode')?.click()}
            >
              <DeskIcon name="sun" />
              <DeskIcon name="moon" />
            </button>
          )}
          <button
            aria-label="Lab guide and tools"
            title="Lab guide and tools"
            onClick={() => openPanel('help')}
            aria-pressed={panel === 'help'}
          >
            <DeskIcon name="help" />
          </button>
          <button
            className="ds-share"
            data-tool-action="share"
            aria-label={shareState === 'copied' ? 'Copied' : 'Share setup'}
            title={shareHint}
            onClick={handleCopyShareLink}
            disabled={!canShare}
          >
            <ToolIcon name={shareState === 'copied' ? 'check' : 'share'} />
            <span>{shareState === 'copied' ? 'Copied' : 'Share'}</span>
          </button>
        </div>
      </div>
      {edit === 'hardware' && (
        <EditHardware
          initial={rig}
          chip={matchedCpuChipLabel}
          ssd={memoryPreference === 'ssd'}
          close={() => setEdit(null)}
          apply={(next, label) => {
            handleChangeRig(next);
            setSlots(fullSlots);
            setMatchedCpuChipLabel(label);
            setEditorTarget(null);
            setEdit(null);
            revealSummary();
          }}
        />
      )}
      {edit === 'workload' && (
        <EditWorkload
          {...workloadOptions}
          initial={{
            ...workload,
            ...(workloadConflict
              ? { targetContext: approvedContext, batchSize: approvedBatch }
              : {}),
          }}
          close={() => setEdit(null)}
          apply={(next) => {
            changeWorkload(next);
            setEdit(null);
            revealSummary();
          }}
        />
      )}

      <div
        className="ds-space"
        data-drawer={!!page}
        data-mode={activeMode}
        role="tabpanel"
        id={viewId}
        aria-labelledby={lastTab}
      >
        <div className="ds-stage" hidden={cost}>
          {showResults ? (
            <div className="ds-signal desk-float" data-tone={tone}>
              <button
                type="button"
                className="ds-live"
                aria-label="Show simulation results"
                onClick={() => {
                  setCollapsed(false);
                  setPanel(null);
                  setExpanded(false);
                  setInspectorTab('overview');
                  if (resultsRef.current) resultsRef.current.scrollTop = 0;
                }}
              >
                <DeskIcon name="pulse" size={21} />
                <span role="status">
                  <strong>
                    {fits && !needsArtifact
                      ? displayTokPerSec.toFixed(1) + ' tok/s' + (batchSize > 1 ? ' per user' : '')
                      : readyLabel}
                  </strong>
                  <small>
                    {fits && !needsArtifact
                      ? activeSim.engine.shortLabel + ' · estimated'
                      : needsArtifact
                        ? 'Memory estimate'
                        : 'Simulation results'}
                  </small>
                </span>
                {page !== 'results' && <DeskIcon name="panel" size={16} />}
              </button>
              {fits && !needsArtifact && (
                <button
                  className="ds-motion"
                  onClick={() => setMotionPaused((v) => !v)}
                  title={motionPaused ? 'Play data flow' : 'Pause data flow'}
                  aria-label={motionPaused ? 'Play data flow' : 'Pause data flow'}
                >
                  <DeskIcon name={motionPaused ? 'play' : 'pause'} size={15} />
                </button>
              )}
            </div>
          ) : (
            <div className="ds-status" role="status">
              {nextPart ? (
                <button className="ds-next" type="button" onClick={goNext}>
                  <span className="ds-steps" aria-hidden="true">
                    {Array.from({ length: stepCount }, (_, i) => (
                      <i
                        key={i}
                        data-done={i < stepCount - missing.length}
                        data-next={i === stepCount - missing.length}
                      />
                    ))}
                  </span>
                  <span>
                    <small>{test ? 'Build your rig' : 'Finish your rig to see matches'}</small>
                    <strong>
                      {hint} <DeskIcon name="arrow" size={13} />
                    </strong>
                  </span>
                </button>
              ) : ranked ? (
                <span className="ds-prompt">Matching models for this rig</span>
              ) : (
                <span className="ds-prompt">
                  <DeskIcon name="check" size={16} /> Rig ready{' '}
                  <span>· Load a model or see what fits</span>
                </span>
              )}
            </div>
          )}
          <button className="ds-example-link" onClick={() => openPanel('examples')}>
            <DeskIcon name="cube" size={16} />
            Example rigs
            <DeskIcon name="down" size={13} />
          </button>
          <DeskBoard
            key={wizardVersion}
            topology={topology}
            slots={slots}
            chip={matchedCpuChipLabel}
            sim={isReady ? activeSim : null}
            selected={part}
            selectedIndex={partIndex}
            osSelected={slots.os}
            nextPart={nextPart}
            storageRequired={memoryPreference === 'ssd'}
            running={Boolean(fits && !needsArtifact && !motionPaused)}
            onOpenOS={() => openPanel('os')}
            select={pick}
            baseline={baseline?.sim.totalVramUsedGB}
          />
          <div className="ds-rail desk-float" aria-label="Workspace tools" role="group">
            {tools.map((tool) => (
              <button
                key={tool.id}
                onClick={() => openPanel(tool.id)}
                aria-pressed={panel === tool.id}
                title={tool.label}
                aria-label={tool.label}
              >
                <DeskIcon name={tool.icon} size={19} />
                <span>{tool.label}</span>
              </button>
            ))}
            <i />
            <button
              onClick={() => setResetting(true)}
              disabled={!haveParts && !modelChosen && !canUndo}
              className="ds-danger"
              title="Reset workspace"
              aria-label="Reset"
            >
              <DeskIcon name="trash" />
              <span>Reset</span>
            </button>
          </div>
          <div className="ds-dock desk-float" data-choose={choosingModel}>
            <button
              className="ds-load"
              data-model={modelChosen}
              onClick={() => openPanel('models')}
              title={modelChosen ? resolvedModel.shortName : 'Load model'}
            >
              <DeskIcon name="layers" size={18} />
              <span>{modelChosen ? resolvedModel.shortName : 'Load model'}</span>
              <DeskIcon name={modelChosen ? 'down' : 'plus'} size={15} />
            </button>
            {choosingModel && (
              <button
                className="ds-discover"
                onClick={showCatalog}
                title="Rank models that fit this rig and workload"
              >
                <DeskIcon name="search" size={16} /> Models that fit
              </button>
            )}
            <label className="ds-unit">
              <span>Context</span>
              <strong>
                {contextName(targetContext)}
                <DeskIcon name="down" size={12} />
              </strong>
              <select
                aria-label="Context length"
                value={targetContext}
                onChange={(e) =>
                  e.target.value === 'custom'
                    ? openWorkload()
                    : handleChangeTargetContext(Number(e.target.value))
                }
              >
                {[
                  ...new Set([
                    ...contextOptions(
                      modelChosen && test ? resolvedModel.maxContext : 2097152,
                      targetContext,
                    ),
                    targetContext,
                  ]),
                ]
                  .sort((a, b) => a - b)
                  .map((n) => (
                    <option key={n} value={n}>
                      {contextName(n)}
                    </option>
                  ))}
                <option value="custom">Custom…</option>
              </select>
            </label>
            <label className="ds-unit">
              <span>Users</span>
              <strong>
                {batchSize}
                <DeskIcon name="down" size={12} />
              </strong>
              <select
                aria-label="Concurrent users"
                value={batchSize}
                onChange={(e) =>
                  e.target.value === 'custom'
                    ? openWorkload()
                    : handleChangeUsers(Number(e.target.value))
                }
              >
                {userOptions(batchSize, !!gguf).map((n) => (
                  <option key={n}>{n}</option>
                ))}
                <option value="custom">Custom…</option>
              </select>
            </label>
            <button
              className="ds-settings"
              title="Edit workload"
              aria-label="Edit workload"
              onClick={openWorkload}
            >
              <DeskIcon name="tune" />
            </button>
            {test && showResults && (
              <button className="ds-tune" onClick={showTune}>
                Tune
              </button>
            )}
          </div>
        </div>
        {(ranked || rankVisited) && setupComplete && (
          <section hidden={!ranked} className="ds-ranks" key={wizardVersion}>
            <div className="ds-pane-head">
              <strong>Models that fit</strong>
              <button aria-label="Edit hardware" onClick={() => setEdit('hardware')}>
                <DeskIcon name="chip" size={16} />
                Hardware
              </button>
              <button onClick={openWorkload}>
                <DeskIcon name="tune" size={16} />
                Workload
              </button>
              <button
                className="ds-x"
                onClick={() => switchView('optimize')}
                aria-label="Back to build"
              >
                <DeskIcon name="close" />
              </button>
            </div>
            <div className="ds-ranks-body ds-scroll">
              <CatalogCache visible={ranked}>
                <LabPanel fallback={<ModeLoadingSkeleton label="model compatibility" />}>
                  <Mode2CatalogRankerView
                    imports={imports}
                    onImportChange={dispatchImport}
                    rig={catalogRig}
                    topology={catalogTopology}
                    targetContext={targetContext}
                    promptTokens={promptTokens}
                    batchSize={batchSize}
                    speculativePreference={mode2And3SpecPref}
                    speculativeWorkload={speculativeWorkload}
                    useCase={useCase}
                    memoryPreference={memoryPreference}
                    goal={capacity ? selectedRecipeRole : priority}
                    capacityOnly={capacity}
                    onEditWorkload={openWorkload}
                    onSelectModelForMode1={handleSelectModelForMode1}
                  />
                </LabPanel>
              </CatalogCache>
            </div>
          </section>
        )}
        {cost && (
          <div className="ds-cost ds-scroll">
            <div className="ds-cost-inner">
              <div className="ds-cost-title">
                <h2>Rent vs. buy</h2>
                <button className="ds-link" aria-label="Edit workload" onClick={openWorkload}>
                  <DeskIcon name="tune" size={16} />
                  {contextName(targetContext)} · {batchSize} {batchSize === 1 ? 'user' : 'users'} ·
                  Edit workload
                </button>
              </div>
              {conflict}
              <LabPanel fallback={<ModeLoadingSkeleton label="cost comparison" />}>
                {workloadConflict ? null : isLocal && !resolvedModel.gguf ? (
                  <div className="tw-surface lw-choose lw-content">
                    <h2>Choose a model with speed estimates</h2>
                    <p className="tw-note">
                      Rent vs. buy needs a catalog model or specific GGUF file to check your speed
                      requirement.
                    </p>
                    {modelPicker}
                  </div>
                ) : (
                  <Mode3CostComparisonView
                    memoryPreference={memoryPreference}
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
                )}
              </LabPanel>
            </div>
          </div>
        )}
        {page && (
          <button
            type="button"
            aria-label="Dismiss inspector"
            tabIndex={-1}
            className="ds-mask"
            onClick={() => {
              if (page === 'results') setCollapsed(true);
              closePanel();
            }}
          />
        )}
        <SlidingPanel key={wizardVersion}>
          {page ? (
            <aside
              key={page}
              className="ds-pane"
              aria-label={drawerTitle}
              tabIndex={-1}
              ref={inspectorRef}
              data-panel={page}
              data-overlay={ranked || cost}
              style={
                { '--sheet-size': (expanded ? 86 : sheetHeight) + 'dvh' } as React.CSSProperties
              }
            >
              <button
                className="ds-grip"
                aria-label="Resize inspector"
                onPointerDown={(e) => {
                  setExpanded(false);
                  e.currentTarget.setPointerCapture(e.pointerId);
                }}
                onPointerMove={onResize}
                onClick={(e) => {
                  if (e.detail === 0) setExpanded((v) => !v);
                }}
              >
                <i />
              </button>
              <div className="ds-pane-head">
                <strong>{drawerTitle}</strong>
                {page === 'results' && (
                  <button onClick={() => openPanel('compare')}>
                    <DeskIcon name="compare" size={15} /> Compare
                  </button>
                )}
                <button
                  className="ds-x"
                  aria-label="Close inspector"
                  onClick={() => {
                    if (page === 'results') setCollapsed(true);
                    closePanel();
                  }}
                >
                  <DeskIcon name="close" />
                </button>
              </div>
              {part && (
                <PartsPicker
                  part={part}
                  index={partIndex}
                  rig={rig}
                  chipLabel={matchedCpuChipLabel}
                  chooseCompute={page === 'compute'}
                  computeInstalled={slots.gpu}
                  ramInstalled={slots.ram}
                  installed={
                    page !== 'compute' &&
                    (part === 'unified'
                      ? topology.isUnifiedRig
                      : part === 'gpu'
                        ? slots.gpu && (partIndex < rig.gpus.length || topology.isCpuOnlyRig)
                        : slots[part])
                  }
                  cpuInstalled={slots.cpu}
                  onInstall={install}
                  onRemove={removePart}
                />
              )}
              {page === 'os' && (
                <SystemPicker topology={topology} slots={slots} choose={chooseOS} />
              )}
              {page === 'hardware' && (
                <HardwareList
                  topology={topology}
                  chip={matchedCpuChipLabel}
                  slots={slots}
                  select={pick}
                  changeCompute={chooseCompute}
                  openOS={() => openPanel('os')}
                  advanced={setupComplete ? () => setEdit('hardware') : undefined}
                />
              )}
              {page === 'examples' &&
                (solverMod ? (
                  <Examples
                    presets={solverMod.RIG_ARCHETYPE_PRESETS}
                    model={modelChosen ? resolvedModel.shortName : 'Llama 3.1 8B'}
                    load={chooseExample}
                  />
                ) : (
                  <p className="ds-tip">
                    {solverFailed ? 'Reload the Lab to try again.' : 'Loading examples…'}
                  </p>
                ))}
              {page === 'models' && (
                <DeskModels
                  selectedModelId={
                    modelChosen ? (isLocal ? (currentImport?.id ?? null) : selectedModelId) : null
                  }
                  imported={imports.records.map((r) => r.model)}
                  onClear={deselect}
                  onSelect={chooseModel}
                  onImport={(spec, notes) => {
                    setInspectorTab('overview');
                    handleImportCustomModel(spec, notes);
                    switchView('optimize');
                  }}
                />
              )}
              {page === 'results' && result}
              {page === 'compare' && (
                <TrialComparison
                  current={isReady && activeSim ? { sim: activeSim, memoryOnly } : null}
                  base={baseline}
                  save={setBaseline}
                />
              )}
              {page === 'help' && (
                <div className="ds-scroll ds-stack">
                  <h2>Build a rig</h2>
                  <p>
                    Start with Choose compute. Pick a GPU, a Mac, an AI box or CPU only. Follow the
                    highlighted slots to finish your rig. Select the monitor to change the operating
                    system or use Hardware to change the compute type.
                  </p>
                  <p>
                    Load a specific model or use Models that fit to compare compatible options.
                    Storage is optional unless you allow SSD use. All performance figures are
                    estimates.
                  </p>
                  <p>
                    Drag the grid to pan. Use the zoom controls to fit the rig. Press Escape to
                    dismiss a panel.
                  </p>
                  <button className="ds-link" onClick={() => openPanel('examples')}>
                    Example rigs <DeskIcon name="arrow" />
                  </button>
                  {!embedMode && (
                    <button
                      className="ds-link"
                      onClick={() => {
                        closePanel();
                        const ref = document.querySelector<HTMLDetailsElement>('#lab-reference');
                        if (ref) {
                          ref.open = true;
                          ref.querySelector('summary')?.focus();
                        }
                      }}
                    >
                      How the simulation works <DeskIcon name="arrow" />
                    </button>
                  )}
                  <a
                    className="ds-link"
                    href="/tools/llm-vram-calculator/"
                    target={embedMode ? '_blank' : undefined}
                  >
                    VRAM Calculator <DeskIcon name="arrow" />
                  </a>
                  <a className="ds-link" href="/tools/" target={embedMode ? '_blank' : undefined}>
                    All SeeingML tools <DeskIcon name="arrow" />
                  </a>
                  {!embedMode && (
                    <EmbedButton
                      embedId="llm-rig-lab"
                      title="LLM Simulation Lab"
                      canonicalUrl="https://seeingml.com/tools/llm-rig-lab/"
                      compactHeight={700}
                      standardHeight={840}
                      tallHeight={1020}
                    />
                  )}
                  <button className="ds-link ds-danger" onClick={() => setResetting(true)}>
                    Reset workspace
                  </button>
                </div>
              )}
            </aside>
          ) : null}
        </SlidingPanel>
        {info && (
          <div className="ds-info desk-float" role="status">
            {info}
            {setupNotice && (
              <button aria-label="Dismiss message" onClick={() => setSetupNotice('')}>
                <DeskIcon name="close" size={15} />
              </button>
            )}
          </div>
        )}
        {resetting && (
          <ResetPrompt
            cancel={() => setResetting(false)}
            reset={() => {
              setResetting(false);
              setCollapsed(false);
              handleStartOver();
            }}
          />
        )}
      </div>
    </div>
  );
}

// Keep the closing panel inert and outside the layout while the grid refits.
type InspectorPane = ReactElement<React.HTMLAttributes<HTMLElement>>;

function SlidingPanel({ children }: { children: InspectorPane | null }) {
  const [previous, setPrevious] = useState<InspectorPane | null>(null);
  useLayoutEffect(() => {
    if (children) {
      setPrevious(children);
      return;
    }
    if (!previous) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setPrevious(null);
      return;
    }
    const timer = window.setTimeout(() => setPrevious(null), 180);
    return () => window.clearTimeout(timer);
  }, [children, previous]);
  return (
    children ??
    (previous &&
      cloneElement(previous, {
        inert: true,
        'aria-hidden': true,
        className: 'ds-pane ds-depart',
      }))
  );
}

function ResetPrompt({ cancel, reset }: { cancel: () => void; reset: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog className="ds-reset" ref={ref} onCancel={cancel} aria-labelledby="ds-reset-title">
      <h2 id="ds-reset-title">Reset this workspace?</h2>
      <p>This clears the rig, imported models, baseline and edit history.</p>
      <div className="ds-actions">
        <button className="ds-link" onClick={cancel}>
          Cancel
        </button>
        <button className="ds-primary ds-danger" onClick={reset}>
          Reset workspace
        </button>
      </div>
    </dialog>
  );
}
export default LlmRigLab;
