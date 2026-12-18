import styles from './GradientMountain3DLab.module.css';
import { useSceneStatus } from '../SceneStatus';
import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ALL_OPTIMIZERS,
  DEFAULT_MAX_STEPS,
  DOMAIN_MAX,
  DOMAIN_MIN,
  OPTIMIZER_META,
  SURFACES,
  SURFACE_LIST,
  clampCoord,
  getSurfaceContours,
  parseMountainParams,
  serializeMountainParams,
  simulateRace,
  type OptimizerId,
  type OptimizerTrajectory,
  type SurfaceId,
} from '@lib/utils/gradientMountainEngine';
import { EmbedButton } from '@components/ui/EmbedButton';
import type {
  CameraPresetId,
  GradientMountainThreeScene,
  MountainProjectedLabel,
  TerrainHoverPayload,
} from './GradientMountainThreeScene';
import { GradientMountainFallbackSvg } from './GradientMountainFallbackSvg';

export interface GradientMountain3DLabProps {
  embedMode?: boolean;
}

type ExperienceMode = 'guided' | 'sandbox';
type PlaybackSpeed = 0.5 | 1 | 2;

interface GuidedChapterSpec {
  readonly id: number;
  readonly pill: string;
  readonly badge: string;
  readonly title: string;
  readonly summary: string;
  readonly watchFor: string;
  readonly surfaceId: SurfaceId;
  readonly optimizers: readonly OptimizerId[];
  readonly lr: number;
  readonly noise: number;
  readonly schedule: boolean;
  readonly showVectors: boolean;
  readonly camera: CameraPresetId;
}

const GUIDED_CHAPTERS: readonly GuidedChapterSpec[] = [
  {
    id: 0,
    pill: '1. Step Size',
    badge: 'Step 1 of 5 · Alpine Bowl',
    title: 'How big a stride should you take downhill?',
    summary:
      'Vanilla SGD moves against the gradient. The learning rate scales that move. Try the four presets from the same starting point.',
    watchFor:
      'Compare 1.18 with 0.25. Which path crosses the bottom? Does crossing it bring the next point closer to the goal?',
    surfaceId: 'alpine-bowl',
    optimizers: ['sgd'],
    lr: 0.25,
    noise: 0,
    schedule: false,
    showVectors: true,
    camera: 'ridge',
  },
  {
    id: 1,
    pill: '2. Canyon Trap',
    badge: 'Step 2 of 5 · Narrow Canyon',
    title: 'Why plain SGD zig-zags inside steep canyons',
    summary:
      'In this example, curvature across the canyon is 25 times greater than along its floor. A step that barely advances along the floor can carry SGD across the canyon.',
    watchFor:
      'Follow the trail on the contour map. Compare its side-to-side motion with its progress down the valley.',
    surfaceId: 'narrow-canyon',
    optimizers: ['sgd'],
    lr: 0.19,
    noise: 0,
    schedule: false,
    showVectors: true,
    camera: 'ridge',
  },
  {
    id: 2,
    pill: '3. Optimizer Race',
    badge: 'Step 3 of 5 · SGD vs. Momentum vs. Adam',
    title: 'Race Vanilla SGD against Momentum and Adam',
    summary:
      'Start all three in the same spot. Momentum carries some of the previous motion into each update. Adam uses recent gradients and squared gradients to adjust the step on each axis.',
    watchFor:
      'Pause after a few steps. Which path has the lowest loss now? Is it still ahead at the end?',
    surfaceId: 'narrow-canyon',
    optimizers: ['sgd', 'momentum', 'adam'],
    lr: 0.19,
    noise: 0,
    schedule: false,
    showVectors: false,
    camera: 'canyon',
  },
  {
    id: 3,
    pill: '4. Saddle & Traps',
    badge: 'Step 4 of 5 · Non-Convex Hazards',
    title: 'Escape flat saddle passes and decoy valleys',
    summary:
      'A saddle slopes up in one direction and down in another. A shallow local minimum slopes up in every direction nearby. Compare what happens to a small downhill step in each case.',
    watchFor:
      'Switch between Saddle Pass and Twin Valleys. Add mini-batch noise, then replay. Does it help the path escape or push it away from the goal?',
    surfaceId: 'saddle-pass',
    optimizers: ['sgd', 'momentum', 'adam'],
    lr: 0.16,
    noise: 0,
    schedule: false,
    showVectors: false,
    camera: 'ridge',
  },
  {
    id: 4,
    pill: '5. Sandbox',
    badge: 'Step 5 of 5 · Full Mountain Lab',
    title: 'Can the racers follow a bend in the valley?',
    summary:
      'All four optimizers start on Rosenbrock Ridge. AdamW adds weight decay to Adam. Try a different starting point on the mountain or the contour map.',
    watchFor:
      'Does the same optimizer win from both starting points? Open the sandbox to tune the learning rate, add noise or change terrain.',
    surfaceId: 'rosenbrock-ridge',
    optimizers: ['sgd', 'momentum', 'adam', 'adamw'],
    lr: 0.12,
    noise: 0,
    schedule: false,
    showVectors: false,
    camera: 'ridge',
  },
];

const BOWL_LR_PRESETS = [
  { id: 'tiny', label: 'Too Tiny', lr: 0.04 },
  { id: 'sweet', label: 'Sweet Spot', lr: 0.25 },
  { id: 'bounce', label: 'Bounce', lr: 0.88 },
  { id: 'explode', label: 'Overshoot', lr: 1.18 },
] as const;

let lastCopiedAnnouncement = '';

function legacyCopyText(text: string): boolean {
  const prev = document.activeElement as HTMLElement | null;
  const field = document.createElement('textarea');
  field.value = text;
  field.setAttribute('readonly', '');
  field.style.cssText = 'position:fixed;inset-block-start:0;opacity:0;pointer-events:none';
  try {
    document.body.append(field);
    field.focus({ preventScroll: true });
    field.select();
    field.setSelectionRange(0, text.length);
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    field.remove();
    prev?.focus?.({ preventScroll: true });
  }
}

function domToMapCoord(coord: number): number {
  return Number((((clampCoord(coord) - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * 220).toFixed(2));
}

const RACER_CUES: Record<OptimizerId, string> = {
  sgd: 'Follows the negative gradient.',
  momentum: 'Carries past motion.',
  adam: 'Adapts each axis.',
  adamw: 'Adds weight decay to Adam.',
};

const SURFACE_CUES: Record<SurfaceId, string> = {
  'alpine-bowl': 'After crossing the bottom, does the next point land closer to the center?',
  'narrow-canyon': 'Compare motion across the canyon with progress along the floor.',
  'local-minima': 'Which valley does the path enter? A small slope can hide a deeper valley.',
  'saddle-pass': 'Where does the path slow down? Look for a downhill route near the saddle.',
  'rosenbrock-ridge': 'Does the path follow the bend or cross to the other wall?',
};

function buildCoachMessage(params: {
  surfaceId: SurfaceId;
  step: number;
  atEnd: boolean;
  playing: boolean;
  enabledOptimizers: readonly OptimizerId[];
  trajectories: Record<OptimizerId, OptimizerTrajectory>;
}): string {
  const { surfaceId, step, atEnd, playing, enabledOptimizers, trajectories } = params;
  const cue = SURFACE_CUES[surfaceId];
  if (step === 0) return cue;

  const visible = enabledOptimizers.map((opt) => {
    const { steps } = trajectories[opt];
    const current = steps[Math.min(step, steps.length - 1)];
    return { name: OPTIMIZER_META[opt].shortName, current, opt };
  });
  const outside = visible.filter(({ current }) => current.exploded);
  const inside = visible.filter(({ current }) => !current.exploded);
  const stopped = outside.length === 1
    ? `${outside[0].name} left the simulation range at step ${outside[0].current.step}.`
    : outside.length ? `${outside.length} racers left the simulation range.` : '';
  if (!inside.length) return `${stopped} Try a smaller learning rate from the same starting point.`;
  if (playing && !atEnd) return stopped ? `${stopped} ${cue}` : cue;

  const lowest = Math.min(...inside.map(({ current }) => current.loss));
  const leaders = inside.filter(({ current }) => current.loss === lowest);
  const names = leaders.map(({ name }) => name).join(' and ');
  const result = inside.length === 1
    ? `${names} went from loss ${trajectories[leaders[0].opt].steps[0].loss.toFixed(4)} to ${lowest.toFixed(4)} in ${step} ${step === 1 ? 'step' : 'steps'}.`
    : `At step ${step}, ${names} ${leaders.length === 1 ? 'has' : 'share'} the lowest loss (${lowest.toFixed(4)}).`;
  if (stopped) return `${stopped} ${result}`;
  if (!atEnd) return `${result} ${cue}`;

  const trapped = inside.filter(({ opt }) => trajectories[opt].status === 'trapped');
  const ending = trapped.length
    ? `${trapped.map(({ name }) => name).join(' and ')} finished near the ${surfaceId === 'local-minima' ? 'shallower minimum' : 'saddle'}.`
    : 'Change one setting. Replay from the same point and compare final losses.';
  return `${result} ${ending}`;
}

export function GradientMountain3DLab({ embedMode = false }: GradientMountain3DLabProps) {
  const uid = useId();
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const labelOverlayRef = useRef<HTMLDivElement | null>(null);
  const toolbarRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<GradientMountainThreeScene | null>(null);
  const labelNodesRef = useRef<Map<string, HTMLDivElement>>(new Map());
  const copyTimerRef = useRef<number | null>(null);

  // Experience & Guided Chapter State
  const [experience, setExperience] = useState<ExperienceMode>('guided');
  const [chapterId, setChapterId] = useState<number>(0);

  // Core simulation parameters
  const [surfaceId, setSurfaceId] = useState<SurfaceId>('alpine-bowl');
  const [dropX, setDropX] = useState<number>(SURFACES['alpine-bowl'].defaultDrop[0]);
  const [dropZ, setDropZ] = useState<number>(SURFACES['alpine-bowl'].defaultDrop[1]);
  const [enabledOptimizers, setEnabledOptimizers] = useState<readonly OptimizerId[]>(['sgd']);
  const [lr, setLr] = useState<number>(0.25);
  const [beta1, setBeta1] = useState<number>(0.85);
  const [noise, setNoise] = useState<number>(0);
  const [schedule, setSchedule] = useState<boolean>(false);
  const [showVectors, setShowVectors] = useState<boolean>(true);

  // Playback & View Controls
  const [playStep, setPlayStep] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(true);
  const [speed, setSpeed] = useState<PlaybackSpeed>(1);
  const [replayNonce, setReplayNonce] = useState<number>(0);
  const [cameraPreset, setCameraPreset] = useState<CameraPresetId>('ridge');
  const [autoOrbit, setAutoOrbit] = useState<boolean>(false);
  const [theaterMode, setTheaterMode] = useState<boolean>(false);
  const [mobileControlsOpen, setMobileControlsOpen] = useState<boolean>(false);

  // Environment & UI Feedback
  const [isLight, setIsLight] = useState<boolean>(false);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);
  const sceneStatus = useSceneStatus(canvasHostRef);
  const { ready: webglReady, failure: webglFailed, attempt } = sceneStatus;
  const [hoverPayload, setHoverPayload] = useState<TerrainHoverPayload | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [copyFeedback, setCopyFeedback] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [copyStatusText, setCopyStatusText] = useState<string>('');

  const surface = SURFACES[surfaceId];
  const nextChapter = GUIDED_CHAPTERS[chapterId + 1];
  const maxSteps = DEFAULT_MAX_STEPS;

  // Deterministic precomputed contours & optimizer trajectories
  const contours = useMemo(() => getSurfaceContours(surfaceId), [surfaceId]);
  const trajectories = useMemo(
    () =>
      simulateRace({
        surfaceId,
        startX: dropX,
        startZ: dropZ,
        lr,
        beta1,
        noise,
        schedule,
        maxSteps,
      }),
    [surfaceId, dropX, dropZ, lr, beta1, noise, schedule, maxSteps],
  );

  // Longest active trajectory step count so playback stops cleanly when finished
  const activeMaxStep = useMemo(() => {
    let m = 1;
    for (const opt of enabledOptimizers) {
      const len = (trajectories[opt]?.steps.length ?? 1) - 1;
      if (len > m) m = len;
    }
    return m;
  }, [enabledOptimizers, trajectories]);

  // The charts, status and explanation all describe the last completed update.
  const displayedStepInt = Math.max(0, Math.min(activeMaxStep, Math.floor(playStep)));
  const coachMessage = useMemo(
    () =>
      buildCoachMessage({
        surfaceId,
        step: displayedStepInt,
        atEnd: displayedStepInt === activeMaxStep,
        playing,
        enabledOptimizers,
        trajectories,
      }),
    [surfaceId, displayedStepInt, activeMaxStep, playing, enabledOptimizers, trajectories],
  );

  // Restore shareable URL query state on client mount (keeps SSR + hydration 100% identical)
  useEffect(() => {
    const parsed = parseMountainParams(window.location.search);
    if (!parsed) return;
    const nextSurface = parsed.surface ?? 'narrow-canyon';
    const sDef = SURFACES[nextSurface];
    setExperience('sandbox');
    setChapterId(4);
    setSurfaceId(nextSurface);
    setDropX(parsed.x ?? sDef.defaultDrop[0]);
    setDropZ(parsed.z ?? sDef.defaultDrop[1]);
    setLr(parsed.lr ?? sDef.defaultLr);
    setEnabledOptimizers(parsed.opt ?? ['sgd', 'momentum', 'adam']);
    setNoise(parsed.noise ?? 0);
    setSchedule(parsed.sched ?? false);
    setPlayStep(0);
    setPlaying(true);
    setReplayNonce((n) => n + 1);
  }, []);

  // Sync SeeingML warm-dark / warm-light theme & prefers-reduced-motion
  useEffect(() => {
    const syncTheme = () => {
      setIsLight(document.documentElement.classList.contains('light-theme'));
    };
    syncTheme();
    const observer = new MutationObserver(syncTheme);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['class'],
    });

    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const syncMotion = () => {
      setReducedMotion(mq.matches);
      if (mq.matches) {
        setAutoOrbit(false);
      }
    };
    syncMotion();
    mq.addEventListener('change', syncMotion);

    return () => {
      observer.disconnect();
      mq.removeEventListener('change', syncMotion);
    };
  }, []);

  // Accessible roving tabindex fallback for role="toolbar" when native focusgroup is unsupported
  useEffect(() => {
    const bar = toolbarRef.current;
    if (!bar || 'focusGroup' in HTMLElement.prototype) return;

    const getItems = () =>
      Array.from(bar.querySelectorAll<HTMLButtonElement>('button:not([disabled])'));

    getItems().forEach((b, idx) => {
      b.tabIndex = idx === 0 ? 0 : -1;
    });

    const onFocusIn = (e: FocusEvent) => {
      const items = getItems();
      const target = e.target as HTMLButtonElement | null;
      if (target && items.includes(target)) {
        items.forEach((b) => {
          b.tabIndex = b === target ? 0 : -1;
        });
      }
    };

    const onKeyDown = (e: KeyboardEvent) => {
      const items = getItems();
      if (items.length === 0) return;
      const current = items.indexOf(document.activeElement as HTMLButtonElement);
      if (current === -1) return;
      const rtl = getComputedStyle(bar).direction === 'rtl';
      let next = -1;
      if (e.key === 'ArrowRight') next = (current + (rtl ? -1 : 1) + items.length) % items.length;
      else if (e.key === 'ArrowLeft') next = (current + (rtl ? 1 : -1) + items.length) % items.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = items.length - 1;
      if (next >= 0) {
        e.preventDefault();
        items.forEach((b, idx) => {
          b.tabIndex = idx === next ? 0 : -1;
        });
        items[next].focus();
      }
    };

    bar.addEventListener('focusin', onFocusIn);
    bar.addEventListener('keydown', onKeyDown);
    return () => {
      bar.removeEventListener('focusin', onFocusIn);
      bar.removeEventListener('keydown', onKeyDown);
    };
  }, [experience, theaterMode]);

  // Zero-re-render DOM update for projected 3D mountain badges
  const updateProjectedLabels = useCallback((labels: MountainProjectedLabel[]) => {
    const overlay = labelOverlayRef.current;
    if (!overlay) return;

    const seen = new Set<string>();
    for (const lbl of labels) {
      seen.add(lbl.id);
      let el = labelNodesRef.current.get(lbl.id);
      if (!el) {
        el = document.createElement('div');
        el.style.position = 'absolute';
        el.style.left = '0px';
        el.style.top = '0px';
        el.style.pointerEvents = 'none';
        el.style.willChange = 'transform';
        overlay.appendChild(el);
        labelNodesRef.current.set(lbl.id, el);
      }

      if (!lbl.visible) {
        el.style.display = 'none';
        continue;
      }

      el.style.display = 'block';
      const padX = lbl.tone === 'explode' ? 76 : 56;
      const clampedX = Math.max(padX, Math.min(overlay.clientWidth - padX, Math.round(lbl.x)));
      const clampedY = Math.max(22, Math.min(overlay.clientHeight - 24, Math.round(lbl.y)));
      el.style.transform = `translate3d(${clampedX}px, ${clampedY}px, 0) translate(-50%, -50%)`;

      if (lbl.tone === 'global') {
        el.className =
          'rounded-full bg-[#4aaa80] px-2 py-0.5 font-mono text-[9px] font-bold tracking-wider text-[#14110f] shadow-sm whitespace-nowrap';
      } else if (lbl.tone === 'decoy') {
        el.className =
          'rounded-full border border-[#e06c6c]/75 bg-[var(--color-bg)]/92 px-2 py-0.5 font-mono text-[9px] font-bold tracking-wider text-[#e06c6c] shadow-sm whitespace-nowrap';
      } else if (lbl.tone === 'saddle') {
        el.className =
          'rounded-full border border-[#4aadbd]/75 bg-[var(--color-bg)]/92 px-2 py-0.5 font-mono text-[9px] font-bold tracking-wider text-[#4aadbd] shadow-sm whitespace-nowrap';
      } else if (lbl.tone === 'explode') {
        el.className =
          'rounded-full bg-[#d94d43] px-2.5 py-0.5 font-mono text-[10px] font-bold tracking-wide text-white shadow-md whitespace-nowrap';
      }
      el.textContent = lbl.text;
    }

    for (const [id, node] of labelNodesRef.current.entries()) {
      if (!seen.has(id)) {
        node.remove();
        labelNodesRef.current.delete(id);
      }
    }
  }, []);

  const handleDropPoint = useCallback((x: number, z: number) => {
    setDropX(x);
    setDropZ(z);
    setPlayStep(0);
    setPlaying(true);
    setReplayNonce((n) => n + 1);
    setStatusMessage(`Dropped optimizers at (${x.toFixed(2)}, ${z.toFixed(2)})`);
  }, []);

  // Dynamically load Three.js WebGL scene on client only
  useEffect(() => {
    let cancelled = false;
    let instance: GradientMountainThreeScene | null = null;

    import('./GradientMountainThreeScene')
      .then(({ GradientMountainThreeScene: SceneClass }) => {
        if (cancelled || !canvasHostRef.current) return;
        try {
          instance = new SceneClass(
            canvasHostRef.current,
            {
              surfaceId,
              dropX,
              dropZ,
              enabledOptimizers,
              trajectories,
              playStep,
              showVectors,
              autoOrbit,
              isLight,
              reducedMotion,
              paused: !playing,
            },
            {
              onDropPoint: handleDropPoint,
              onHoverChange: (p) => setHoverPayload(p),
              onProjectLabels: updateProjectedLabels,
              onUserOrbitStart: () => setAutoOrbit(false),
              onContextLost: sceneStatus.lost,
            },
          );
          sceneRef.current = instance;
          sceneStatus.mounted();
        } catch (error) {
          sceneStatus.failed('init', error);
        }
      })
      .catch((error) => {
        if (!cancelled) sceneStatus.failed('load', error);
      });

    return () => {
      cancelled = true;
      if (instance) {
        instance.destroy();
        sceneRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [attempt]);

  // Push reactive state into Three.js scene
  useEffect(() => {
    if (!sceneRef.current) return;
    sceneRef.current.updateState({
      surfaceId,
      dropX,
      dropZ,
      enabledOptimizers,
      trajectories,
      playStep,
      showVectors,
      autoOrbit,
      isLight,
      reducedMotion,
      paused: !playing,
    });
  }, [
    webglReady,
    surfaceId,
    dropX,
    dropZ,
    enabledOptimizers,
    trajectories,
    playStep,
    showVectors,
    autoOrbit,
    isLight,
    reducedMotion,
    playing,
  ]);

  // Smooth continuous race playback animation (respects prefers-reduced-motion)
  useEffect(() => {
    if (reducedMotion) {
      setPlayStep(activeMaxStep);
      setPlaying(false);
      return;
    }
    if (!playing) return;

    let rafId = 0;
    let lastTs: number | null = null;
    // Base rate: ~9.5 steps/sec at 1x speed (slower on short exploded runs so every bounce reads!)
    const stepsPerSecond = (activeMaxStep <= 8 ? 3.2 : 9.5) * speed;

    const tick = (now: number) => {
      const dt = lastTs === null ? 0 : Math.max(0, Math.min(0.05, (now - lastTs) / 1000));
      lastTs = now;
      let done = false;
      setPlayStep((prev) => {
        const safePrev = Math.max(0, prev);
        const next = safePrev + dt * stepsPerSecond;
        if (next >= activeMaxStep) {
          done = true;
          return activeMaxStep;
        }
        return next;
      });
      if (done) {
        setPlaying(false);
      } else {
        rafId = requestAnimationFrame(tick);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, speed, activeMaxStep, reducedMotion, replayNonce]);

  // Fullscreen Escape handling & scroll lock
  useEffect(() => {
    if (!theaterMode) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setTheaterMode(false);
        setStatusMessage('Exited fullscreen 3D mountain view');
        window.setTimeout(() => sceneRef.current?.handleResize(), 60);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [theaterMode]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  // ─── Actions ────────────────────────────────────────────────────────────────

  const applySurfaceDefaults = (nextId: SurfaceId, keepOpts = false) => {
    const sDef = SURFACES[nextId];
    setSurfaceId(nextId);
    setDropX(sDef.defaultDrop[0]);
    setDropZ(sDef.defaultDrop[1]);
    setLr(sDef.defaultLr);
    if (!keepOpts) {
      setEnabledOptimizers(['sgd', 'momentum', 'adam']);
    }
    setPlayStep(0);
    setPlaying(true);
    setReplayNonce((n) => n + 1);
  };

  const goToChapter = (nextId: number) => {
    const clamped = Math.max(0, Math.min(GUIDED_CHAPTERS.length - 1, nextId));
    const ch = GUIDED_CHAPTERS[clamped];
    const sDef = SURFACES[ch.surfaceId];
    setExperience('guided');
    setChapterId(clamped);
    setSurfaceId(ch.surfaceId);
    setDropX(sDef.defaultDrop[0]);
    setDropZ(sDef.defaultDrop[1]);
    setEnabledOptimizers(ch.optimizers);
    setLr(ch.lr);
    setNoise(ch.noise);
    setSchedule(ch.schedule);
    setShowVectors(ch.showVectors);
    setCameraPreset(ch.camera);
    sceneRef.current?.flyToPreset(ch.camera);
    setPlayStep(0);
    setPlaying(true);
    setReplayNonce((n) => n + 1);
    setStatusMessage(`${ch.badge}: ${ch.title}`);
  };

  const enterSandbox = () => {
    setExperience('sandbox');
    setMobileControlsOpen(true);
    if (enabledOptimizers.length < 2) {
      setEnabledOptimizers(['sgd', 'momentum', 'adam']);
    }
    setStatusMessage('Opened Free 3D Mountain Sandbox');
  };

  const triggerReplay = () => {
    setPlayStep(0);
    setPlaying(true);
    setReplayNonce((n) => n + 1);
    setStatusMessage('Replaying optimizer race from step 0');
  };

  const togglePlayPause = () => {
    if (!playing && playStep >= activeMaxStep - 0.05) {
      setPlayStep(0);
      setPlaying(true);
      setReplayNonce((n) => n + 1);
    } else {
      setPlaying((p) => !p);
    }
  };

  const toggleOptimizer = (opt: OptimizerId) => {
    setEnabledOptimizers((prev) => {
      if (prev.includes(opt)) {
        if (prev.length === 1) return prev; // Keep at least 1 active racer
        return prev.filter((o) => o !== opt);
      }
      return ALL_OPTIMIZERS.filter((o) => o === opt || prev.includes(o));
    });
    setPlayStep(0);
    setPlaying(true);
    setReplayNonce((n) => n + 1);
  };

  const selectCameraPreset = (preset: CameraPresetId) => {
    setCameraPreset(preset);
    setAutoOrbit(false);
    sceneRef.current?.flyToPreset(preset);
    setStatusMessage(
      preset === 'ridge'
        ? 'Camera set to 3D Ridge view'
        : preset === 'canyon'
          ? 'Camera set to Canyon Eye view'
          : 'Camera set to Top-Down Map view',
    );
  };

  const handleCopyShareLink = async () => {
    const query = serializeMountainParams({
      surface: surfaceId,
      lr,
      x: dropX,
      z: dropZ,
      opt: enabledOptimizers,
      noise,
      sched: schedule,
    });
    const baseUrl = embedMode
      ? 'https://seeingml.com/learn/gradient-descent/'
      : `${window.location.origin}${window.location.pathname}`;
    const fullUrl = `${baseUrl}?${query}#loss-mountain-3d`;

    if (!embedMode) {
      try {
        window.history.replaceState(null, '', `?${query}#loss-mountain-3d`);
      } catch {
        // Ignore history restrictions in sandboxed environments
      }
    }

    let ok = false;
    try {
      await navigator.clipboard.writeText(fullUrl);
      ok = true;
    } catch {
      ok = legacyCopyText(fullUrl);
    }

    if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    let msg = ok ? 'Copied race link' : 'Copy failed';
    if (msg === lastCopiedAnnouncement) msg += '\u00A0';
    lastCopiedAnnouncement = msg;
    setCopyFeedback(ok ? 'copied' : 'failed');
    setCopyStatusText(msg);

    copyTimerRef.current = window.setTimeout(() => {
      setCopyFeedback('idle');
      setCopyStatusText('');
    }, 2200);
  };

  const handleMinimapClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const normX = (e.clientX - rect.left) / rect.width;
    const normZ = (e.clientY - rect.top) / rect.height;
    const x = Number(clampCoord(DOMAIN_MIN + normX * (DOMAIN_MAX - DOMAIN_MIN)).toFixed(2));
    const z = Number(clampCoord(DOMAIN_MIN + normZ * (DOMAIN_MAX - DOMAIN_MIN)).toFixed(2));
    handleDropPoint(x, z);
  };

  // Compute Loss-vs-Step SVG sparkline curves cleanly
  const lossChartData = useMemo(() => {
    const W = 280;
    const H = 132;
    const padL = 30;
    const padR = 10;
    const padT = 12;
    const padB = 22;
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;

    let maxLogLoss = 0.5;
    for (const opt of enabledOptimizers) {
      const traj = trajectories[opt];
      for (const st of traj.steps) {
        if (Number.isFinite(st.loss)) {
          const v = Math.log1p(Math.min(40, st.loss));
          if (v > maxLogLoss) maxLogLoss = v;
        }
      }
    }
    const maxStepAxis = Math.max(8, activeMaxStep);
    const xAt = (s: number) => Number((padL + (Math.min(s, maxStepAxis) / maxStepAxis) * innerW).toFixed(1));
    const yAt = (lossVal: number) => {
      const clamped = Number.isFinite(lossVal) ? Math.min(40, Math.max(0, lossVal)) : 40;
      const frac = Math.log1p(clamped) / Math.max(0.25, maxLogLoss);
      return Number((padT + (1 - Math.min(1, frac)) * innerH).toFixed(1));
    };

    const lines = enabledOptimizers.map((opt) => {
      const traj = trajectories[opt];
      const maxIdx = Math.max(0, Math.min(traj.steps.length - 1, Math.floor(playStep)));
      const pts: string[] = [];
      for (let i = 0; i <= maxIdx; i++) {
        const st = traj.steps[i];
        pts.push(`${xAt(st.step)},${st.exploded ? padT : yAt(st.loss)}`);
      }
      const cur = traj.steps[maxIdx] ?? traj.steps[0];
      return {
        opt,
        color: isLight ? OPTIMIZER_META[opt].lightColor : OPTIMIZER_META[opt].darkColor,
        points: pts.join(' '),
        curX: xAt(cur.step),
        curY: cur.exploded ? padT : yAt(cur.loss),
        exploded: cur.exploded,
        curLoss: cur.loss,
        explodeStep: traj.explodeStep,
      };
    });

    const cursorX = xAt(Math.max(0, Math.min(playStep, maxStepAxis)));
    return { W, H, padL, padR, padT, padB, maxStepAxis, cursorX, lines };
  }, [enabledOptimizers, trajectories, activeMaxStep, playStep, isLight]);

  // Unique IDs for form controls & SVG clipPaths
  const scrubberId = `${uid}-step-scrubber`;
  const lrSliderId = `${uid}-lr-slider`;
  const betaSliderId = `${uid}-beta-slider`;
  const noiseSliderId = `${uid}-noise-slider`;
  const minimapClipId = `${uid}-minimap-clip`;
  const sparkClipId = `${uid}-spark-clip`;

  return (
    <div
      role="region"
      aria-label="Interactive 3D Gradient Descent Topographic Mountain Lab"
      className={`flex flex-col overflow-x-hidden border border-[var(--color-border)] bg-[var(--color-bg-subtle)] ${
        theaterMode
          ? 'fixed inset-0 z-[100] m-0 h-[100dvh] w-screen overflow-y-auto overscroll-contain rounded-none border-0'
          : embedMode
            ? 'my-0 overflow-y-hidden rounded-[var(--radius-xl)] shadow-md'
            : `${styles.inline} my-8 overflow-y-hidden rounded-[var(--radius-xl)] shadow-lg`
      }`}
    >
      {/* ── Top Header Bar ── */}
      <div className={`${styles.bar} flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5`}>
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            3D Loss Mountain: Gradient Descent &amp; Optimizers
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            ref={toolbarRef}
            role="toolbar"
            {...({ focusgroup: 'toolbar wrap' } as Record<string, string>)}
            aria-label="3D Loss Mountain mode and view controls"
            className="vdb-toolbar flex flex-wrap items-center gap-1.5"
          >
            <div role="group" aria-label="Experience mode" className="inline-flex items-center gap-1">
              <button
                type="button"
                aria-pressed={experience === 'guided'}
                onClick={() => goToChapter(chapterId)}
                className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                Guided Story
              </button>
              <button
                type="button"
                aria-pressed={experience === 'sandbox'}
                onClick={enterSandbox}
                className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                Free Sandbox
              </button>
            </div>

            <span role="separator" aria-orientation="vertical" />

            <div role="group" aria-label="Share and screen controls" className="inline-flex items-center gap-1">
              <button
                type="button"
                onClick={handleCopyShareLink}
                className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {copyFeedback === 'copied' ? 'Link Copied!' : 'Copy Share Link'}
              </button>

              <button
                type="button"
                onClick={() => {
                  const next = !theaterMode;
                  setTheaterMode(next);
                  setStatusMessage(
                    next ? 'Entered fullscreen 3D mountain view' : 'Exited fullscreen 3D mountain view',
                  );
                  window.setTimeout(() => sceneRef.current?.handleResize(), 60);
                }}
                className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {theaterMode ? 'Exit Fullscreen' : 'Fullscreen 3D'}
              </button>
            </div>
          </div>

          {!embedMode && !theaterMode && (
            <EmbedButton
              embedId="gradient-descent-3d"
              title="3D Topographic Gradient Descent Mountain"
              canonicalUrl="https://seeingml.com/learn/gradient-descent/"
              compactHeight={720}
              standardHeight={880}
              tallHeight={1020}
              size="sm"
            />
          )}
        </div>
      </div>

      {/* Screen-reader status regions outside toolbar */}
      <p role="status" className="sr-only">
        {statusMessage}
      </p>
      <p role="status" className="sr-only">
        {copyStatusText}
      </p>

      {/* ── Secondary Strip: 5-Chapter Guided Progress Rail OR 5-Terrain Switcher ── */}
      {experience === 'guided' ? (
        <div className={`${styles.bar} flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2`}>
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Guided story steps">
            {GUIDED_CHAPTERS.map((ch) => {
              const active = ch.id === chapterId;
              const visited = ch.id < chapterId;
              return (
                <button
                  key={ch.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => goToChapter(ch.id)}
                  className={`min-h-[30px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    active
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : visited
                        ? 'border-[var(--color-domain-4)]/45 bg-[var(--color-domain-4)]/10 text-[var(--color-text)] hover:border-[var(--color-accent)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {ch.pill}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={chapterId === 0}
              onClick={() => goToChapter(chapterId - 1)}
              className="min-h-[30px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              ← Back
            </button>
            {chapterId < GUIDED_CHAPTERS.length - 1 ? (
              <button
                type="button"
                onClick={() => goToChapter(chapterId + 1)}
                className="min-h-[30px] min-w-28 cursor-pointer rounded bg-[var(--color-accent)] px-3 py-0.5 text-[11px] font-semibold text-white hover:bg-[var(--color-accent-hover)]"
              >
                Next Step →
              </button>
            ) : (
              <button
                type="button"
                onClick={enterSandbox}
                className="min-h-[30px] min-w-28 cursor-pointer rounded bg-[var(--color-domain-4)] px-3 py-0.5 text-[11px] font-semibold text-[#14110f] hover:opacity-90"
              >
                Open Sandbox →
              </button>
            )}
          </div>
        </div>
      ) : (
        <div className={`${styles.bar} flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2`}>
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="3D loss landscapes">
            {SURFACE_LIST.map((s) => {
              const active = s.id === surfaceId;
              return (
                <button
                  key={s.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => applySurfaceDefaults(s.id, true)}
                  className={`min-h-[30px] cursor-pointer rounded-full border px-3 py-0.5 text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    active
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {s.shortName}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => goToChapter(0)}
            className="min-h-[30px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
          >
            ← Back to Guided Story
          </button>
        </div>
      )}

      {/* ── Main Split Stage: 3D Mountain + Synced 2D HUD (Left 8) | Story / Controls (Right 4) ── */}
      <div className={`${styles.stage} grid grid-cols-1 [overflow-anchor:none] lg:grid-cols-12 ${theaterMode ? 'flex-auto' : ''}`}>
        {/* Left Column: 3D Viewport + Playback + Dual Synced HUD */}
        <div className="flex flex-col bg-[var(--color-bg)] lg:col-span-8">
          {/* Compact Non-Overlapping Viewport Sub-Bar: Active Terrain + 3D Camera Presets */}
          <div className={`${styles.camera} flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-1.5`}>
            <div className="flex min-w-0 basis-[17rem] flex-wrap items-baseline gap-x-2 gap-y-0.5">
              <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-domain-5)]">
                {surfaceId === 'local-minima' ? 'Twin Valleys' : surface.name}
              </span>
              <span className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                LR η {lr.toFixed(2)}
                {noise > 0 ? ` · Noise ${noise.toFixed(2)}` : ''}
                {schedule ? ' · Cosine' : ''}
              </span>
            </div>

            {!webglFailed && (
              <div
                className="flex flex-wrap items-center gap-1"
                role="group"
                aria-label="3D camera views"
              >
                {(
                  [
                    { id: 'ridge', label: '3D Ridge' },
                    { id: 'canyon', label: 'Canyon Eye' },
                    { id: 'topdown', label: 'Top-Down' },
                  ] as const
                ).map((cam) => (
                  <button
                    key={cam.id}
                    type="button"
                    aria-pressed={cameraPreset === cam.id}
                    onClick={() => selectCameraPreset(cam.id)}
                    className={`min-h-[26px] cursor-pointer rounded-[var(--radius-sm)] border px-2 py-0.5 text-[10px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                      cameraPreset === cam.id
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {cam.label}
                  </button>
                ))}
                {!reducedMotion && (
                  <button
                    type="button"
                    aria-pressed={autoOrbit}
                    onClick={() => setAutoOrbit((v) => !v)}
                    className={`min-h-[26px] cursor-pointer rounded-[var(--radius-sm)] border px-2 py-0.5 text-[10px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                      autoOrbit
                        ? 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)]/25 text-[var(--color-text)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    Gentle Orbit
                  </button>
                )}
              </div>
            )}
          </div>

          {/* 3D Topographic Mountain Canvas */}
          <div
            className={`${styles.viewport} relative overflow-hidden bg-[var(--color-bg)] ${
              theaterMode
                ? 'min-h-[300px] flex-1'
                : 'h-[320px] sm:h-[420px] lg:h-[448px]'
            }`}
          >
            <div ref={canvasHostRef} className="absolute inset-0" style={{visibility: webglFailed ? 'hidden' : 'visible'}} />
            <div ref={labelOverlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true" hidden={Boolean(webglFailed)} />
            {webglFailed && (
              <GradientMountainFallbackSvg
                failure={webglFailed}
                retry={sceneStatus.retry}
                surfaceId={surfaceId}
                dropX={dropX}
                dropZ={dropZ}
                enabledOptimizers={enabledOptimizers}
                trajectories={trajectories}
                playStep={playStep}
                isLight={isLight}
                onDropPoint={handleDropPoint}
              />
            )}
            {!webglReady && !webglFailed && (
              <div className="absolute inset-0 flex items-center justify-center bg-[var(--color-bg)]/90">
                <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-4 py-2 font-mono text-xs text-[var(--color-text-muted)]">
                  Sculpting 3D Loss Mountain...
                </span>
              </div>
            )}

            {/* Floating Pointer Hover Slope Readout (Desktop pointer hover only) */}
            {hoverPayload && !webglFailed && (
              <div className={`${styles.readout} pointer-events-none absolute bottom-2.5 left-3 rounded-[var(--radius-md)] border border-[var(--color-accent)]/55 bg-[var(--color-bg)]/90 px-2.5 py-1 font-mono text-[10px] text-[var(--color-text-muted)] backdrop-blur-sm`}>
                Click to drop at ({hoverPayload.x.toFixed(1)}, {hoverPayload.z.toFixed(1)}) · Loss{' '}
                <strong className="text-[var(--color-text)]">{hoverPayload.loss.toFixed(2)}</strong> · Slope{' '}
                <strong className="text-[var(--color-accent-text)]">{hoverPayload.gradMag.toFixed(1)}</strong>
              </div>
            )}

            {/* Bottom-Right Interaction Hint */}
            {!webglFailed && (
              <div className={`${styles.hint} pointer-events-none absolute bottom-2.5 right-3 hidden rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg)]/82 px-2.5 py-1 text-[10px] text-[var(--color-text-subtle)] backdrop-blur-xs sm:block`}>
                Click anywhere on mountain to drop · Drag to rotate · Scroll to zoom
              </div>
            )}
          </div>

          {/* ── Playback & Step Scrubber Strip ── */}
          <div className={`${styles.playback} flex flex-wrap items-center gap-2.5 border-y border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]/80 px-4 py-2`}>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={togglePlayPause}
                className="min-h-[30px] min-w-[5.5rem] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-[11px] font-semibold text-white hover:bg-[var(--color-accent-hover)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {playing ? 'Pause' : playStep >= activeMaxStep - 0.05 ? 'Play Again' : 'Play'}
              </button>
              <button
                type="button"
                onClick={triggerReplay}
                className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                ↻ Replay
              </button>
            </div>

            <div className="flex min-w-[140px] flex-1 items-center gap-2">
              <label
                htmlFor={scrubberId}
                className="w-[10ch] shrink-0 font-mono text-[10px] font-semibold text-[var(--color-text-subtle)]"
              >
                Step {displayedStepInt}/{activeMaxStep}
              </label>
              <input
                id={scrubberId}
                type="range"
                min={0}
                max={activeMaxStep}
                step={1}
                value={displayedStepInt}
                onChange={(e) => {
                  setPlaying(false);
                  setPlayStep(Number(e.target.value));
                }}
                className="vdb-range h-1.5 w-full"
              />
            </div>

            <div className="inline-flex items-center rounded border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-[10px]" role="group" aria-label="Playback speed">
              {([0.5, 1, 2] as const).map((sp) => (
                <button
                  key={sp}
                  type="button"
                  aria-pressed={speed === sp}
                  onClick={() => setSpeed(sp)}
                  className={`min-h-[24px] cursor-pointer rounded px-2 py-0.5 font-mono font-semibold ${
                    speed === sp
                      ? 'bg-[var(--color-accent)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {sp}x
                </button>
              ))}
            </div>
          </div>

          {/* ── Synced Live HUD: 2D Topographic Contour Minimap + Live Loss-vs-Step Race Chart ── */}
          <div className={`${styles.charts} grid grid-cols-1 gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 sm:grid-cols-12`}>
            {/* Synced 2D Topographic Contour Minimap (Clickable!) */}
            <div className="flex flex-col rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 sm:col-span-5">
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text)]">
                  <span className={styles.mapPrefix}>Synced </span>2D Contour Map
                </span>
                <span className="text-[10px] text-[var(--color-text-subtle)]">Click to drop</span>
              </div>

              <div className="flex flex-1 items-center justify-center">
                <svg
                  viewBox="0 0 220 220"
                  className={`${styles.contour} aspect-square max-h-[172px] w-full max-w-[172px] cursor-crosshair rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)]`}
                  aria-label={`2D bird's-eye contour map of ${surface.name}. Click anywhere to drop optimizers.`}
                  onClick={handleMinimapClick}
                >
                  <defs>
                    <clipPath id={minimapClipId}>
                      <rect x="0" y="0" width="220" height="220" rx="4" />
                    </clipPath>
                  </defs>
                  <g clipPath={`url(#${minimapClipId})`}>
                    <rect x="0" y="0" width="220" height="220" fill="var(--color-bg)" />

                    {contours.levels.map((lvl, idx) => (
                      <path
                        key={idx}
                        d={lvl.pathD}
                        fill="none"
                        stroke={lvl.major ? 'var(--color-domain-5)' : 'var(--color-border)'}
                        strokeOpacity={lvl.major ? 0.68 : 0.45}
                        strokeWidth={lvl.major ? 1.15 : 0.65}
                      />
                    ))}

                    {surface.markers.map((m) => {
                      const cx = domToMapCoord(m.x);
                      const cy = domToMapCoord(m.z);
                      const col =
                        m.kind === 'global-min'
                          ? 'var(--color-domain-4)'
                          : m.kind === 'decoy-min'
                            ? 'var(--color-domain-6)'
                            : 'var(--color-domain-3)';
                      return (
                        <g key={m.kind}>
                          <circle
                            cx={cx}
                            cy={cy}
                            r={m.kind === 'global-min' ? 5.8 : 4.6}
                            fill="none"
                            stroke={col}
                            strokeWidth="1.4"
                            strokeDasharray={m.kind === 'global-min' ? undefined : '2.2 1.8'}
                          />
                          <circle cx={cx} cy={cy} r={2} fill={col} />
                        </g>
                      );
                    })}

                    <circle
                      cx={domToMapCoord(dropX)}
                      cy={domToMapCoord(dropZ)}
                      r={4}
                      fill="none"
                      stroke="var(--color-accent-text)"
                      strokeWidth="1.2"
                    />

                    {enabledOptimizers.map((opt) => {
                      const traj = trajectories[opt];
                      if (!traj || traj.steps.length === 0) return null;
                      const maxIdx = Math.max(0, Math.min(traj.steps.length - 1, Math.floor(playStep)));
                      const color = isLight
                        ? OPTIMIZER_META[opt].lightColor
                        : OPTIMIZER_META[opt].darkColor;
                      const pts = traj.steps
                        .slice(0, maxIdx + 1)
                        .map((st) => `${domToMapCoord(st.x)},${domToMapCoord(st.z)}`)
                        .join(' ');
                      const cur = traj.steps[maxIdx] ?? traj.steps[0];
                      return (
                        <g key={opt}>
                          {maxIdx > 0 && (
                            <polyline
                              points={pts}
                              fill="none"
                              stroke={color}
                              strokeWidth="2"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            />
                          )}
                          <circle
                            cx={domToMapCoord(cur.x)}
                            cy={domToMapCoord(cur.z)}
                            r={cur.exploded ? 4.8 : 3.6}
                            fill={color}
                            stroke="var(--color-bg)"
                            strokeWidth="1.2"
                          />
                        </g>
                      );
                    })}
                  </g>
                </svg>
              </div>
            </div>

            {/* Live Loss-vs-Step Race Sparkline */}
            <div className={`${styles.race} @container flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 sm:col-span-7`}>
              <div className="mb-1 flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text)]">
                  Live Loss vs. Step Race
                </span>
                <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                  Lower = deeper valley
                </span>
              </div>

              <svg
                viewBox={`0 0 ${lossChartData.W} ${lossChartData.H}`}
                className="h-[126px] w-full"
                aria-hidden="true"
              >
                <defs>
                  <clipPath id={sparkClipId}>
                    <rect
                      x={lossChartData.padL}
                      y={lossChartData.padT - 4}
                      width={lossChartData.W - lossChartData.padL - lossChartData.padR + 4}
                      height={lossChartData.H - lossChartData.padT - lossChartData.padB + 8}
                    />
                  </clipPath>
                </defs>

                {/* Horizontal guide grid */}
                {[0, 0.5, 1].map((frac) => {
                  const y =
                    lossChartData.padT +
                    frac * (lossChartData.H - lossChartData.padT - lossChartData.padB);
                  return (
                    <line
                      key={frac}
                      x1={lossChartData.padL}
                      y1={y}
                      x2={lossChartData.W - lossChartData.padR}
                      y2={y}
                      stroke="var(--color-border-subtle)"
                      strokeDasharray={frac === 1 ? undefined : '3 3'}
                    />
                  );
                })}

                <text
                  x={lossChartData.padL - 5}
                  y={lossChartData.padT + 4}
                  textAnchor="end"
                  fontSize="8.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  High
                </text>
                <text
                  x={lossChartData.padL - 5}
                  y={lossChartData.H - lossChartData.padB + 3}
                  textAnchor="end"
                  fontSize="8.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-domain-4)"
                >
                  0.0
                </text>
                <text
                  x={lossChartData.padL}
                  y={lossChartData.H - 6}
                  fontSize="8.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  Step 0
                </text>
                <text
                  x={lossChartData.W - lossChartData.padR}
                  y={lossChartData.H - 6}
                  textAnchor="end"
                  fontSize="8.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  Step {lossChartData.maxStepAxis}
                </text>

                {/* Live vertical playhead */}
                <line
                  x1={lossChartData.cursorX}
                  y1={lossChartData.padT}
                  x2={lossChartData.cursorX}
                  y2={lossChartData.H - lossChartData.padB}
                  stroke="var(--color-border)"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                />

                <g clipPath={`url(#${sparkClipId})`}>
                  {lossChartData.lines.map((ln) => (
                    <g key={ln.opt}>
                      {ln.points.includes(' ') && (
                        <polyline
                          points={ln.points}
                          fill="none"
                          stroke={ln.color}
                          strokeWidth="2.1"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      )}
                      <circle
                        cx={ln.curX}
                        cy={ln.curY}
                        r={ln.exploded ? 4.2 : 3.2}
                        fill={ln.color}
                        stroke="var(--color-bg)"
                        strokeWidth="1.2"
                      />
                    </g>
                  ))}
                </g>
              </svg>

              {/* Keep two result rows even when the first lesson has a single racer. */}
              <div className={`${styles.results} mt-1.5 grid min-h-[4.875rem] grid-cols-2 grid-rows-2 gap-1.5 @min-[18rem]:min-h-12`}>
                {lossChartData.lines.map((ln) => (
                  <div
                    key={ln.opt}
                    className="flex flex-col items-center justify-center rounded border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-1 py-0.5 text-[10px] only:col-span-full only:row-span-full @min-[18rem]:flex-row @min-[18rem]:gap-1.5"
                  >
                    <span className="inline-flex items-center gap-1 font-semibold text-[var(--color-text)]">
                      <span className="h-2 w-2 rounded-full" style={{ backgroundColor: ln.color }} aria-hidden="true" />
                      {OPTIMIZER_META[ln.opt].shortName}
                    </span>
                    {ln.exploded ? (
                      <span className="font-mono font-bold text-[var(--color-domain-6)]">Out at {ln.explodeStep}</span>
                    ) : (
                      <span className="font-mono text-[var(--color-text-muted)]">{ln.curLoss.toFixed(4)}</span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* ── Plain-English Coach Reaction Bar ── */}
          <div
            aria-live={playing ? 'off' : 'polite'}
            className={`${styles.coach} @container flex items-start gap-2.5 bg-[var(--color-bg-elevated)]/55 px-4 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]`}
          >
            <span
              className="mt-0.5 shrink-0 rounded bg-[var(--color-accent-subtle)] px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-[var(--color-accent-text)]"
            >
              Coach
            </span>
            <p className="m-0 min-h-[6lh] text-xs leading-relaxed text-[var(--color-text)] @min-[17rem]:min-h-[5lh] @min-[19rem]:min-h-[4lh] @min-[24rem]:min-h-[3lh] @min-[32rem]:min-h-[2lh]">
              {coachMessage}
            </p>
          </div>
        </div>

        {/* ── Right Column: Guided Story Narrator OR Full Mountain Sandbox Controls ── */}
        <div className="flex flex-col border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] lg:col-span-4 lg:border-l lg:border-t-0">
          {experience === 'guided' ? (
            <div className={`${styles.story} @container flex flex-1 flex-col p-4 sm:p-5`}>
              {/* Let the longest chapter size the shared rows at the current font and width.
                  Only the active panel is visible or available to focus and assistive tech. */}
              <div className={`${styles.chapters} grid flex-1 grid-cols-1 grid-rows-[auto_auto_auto] content-around gap-3.5`}>
                {GUIDED_CHAPTERS.map((chapter) => (
                  <div
                    key={chapter.id}
                    inert={chapter.id !== chapterId}
                    className={`col-start-1 row-span-3 row-start-1 grid grid-cols-1 grid-rows-subgrid items-center ${
                      chapter.id === chapterId ? '' : 'invisible'
                    }`}
                  >
                    <div>
                      <span className="inline-block rounded-full border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-accent-text)]">
                        {chapter.badge}
                      </span>
                      <h3 className="mt-2 text-base font-bold leading-snug text-[var(--color-text)]">
                        {chapter.title}
                      </h3>
                      <p className="mt-2 text-[13px] leading-relaxed lg:text-sm text-[var(--color-text-muted)]">
                        {chapter.summary}
                      </p>
                    </div>

                    {/* Chapter 1: 4 Tactile Learning Rate Presets + Dial */}
                    {chapter.id === 0 && (
                      <div className="rounded-[var(--radius-md)] border border-[var(--color-accent)]/45 bg-[var(--color-bg)] p-3">
                        <span className="block text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
                          Tap a Step Size Preset
                        </span>
                        <div className={`${styles.presets} mt-2 grid grid-cols-2 gap-1.5`} role="group" aria-label="Learning rate presets">
                          {BOWL_LR_PRESETS.map((p) => {
                            const active = Math.abs(lr - p.lr) < 0.015;
                            return (
                              <button
                                key={p.id}
                                type="button"
                                aria-pressed={active}
                                onClick={() => {
                                  setLr(p.lr);
                                  setPlayStep(0);
                                  setPlaying(true);
                                  setReplayNonce((n) => n + 1);
                                }}
                                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-sm)] border px-2 py-1.5 text-left text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                                  active
                                    ? p.id === 'explode'
                                      ? 'border-[#d94d43] bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                                      : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                                }`}
                              >
                                <span className="block leading-tight">{p.label}</span>
                                <span className={`font-mono text-[10px] ${active ? 'opacity-90' : 'text-[var(--color-text-subtle)]'}`}>
                                  η = {p.lr.toFixed(2)}
                                </span>
                              </button>
                            );
                          })}
                        </div>

                        <div className="mt-3">
                          <div className="flex items-center justify-between text-xs">
                            <label htmlFor={lrSliderId} className="font-medium text-[var(--color-text)]">
                              Learning Rate (<code className="font-mono text-[var(--color-accent-text)]">η</code>)
                            </label>
                            <span className="font-mono text-xs font-bold text-[var(--color-text)]">
                              {lr.toFixed(2)}
                            </span>
                          </div>
                          <input
                            id={lrSliderId}
                            type="range"
                            min={2}
                            max={130}
                            step={1}
                            value={Math.round(lr * 100)}
                            onChange={(e) => {
                              setLr(Number(e.target.value) / 100);
                              setPlayStep(0);
                              setPlaying(true);
                              setReplayNonce((n) => n + 1);
                            }}
                            className="vdb-range mt-1.5 w-full"
                          />
                        </div>
                      </div>
                    )}

                    {/* Chapter 2: Canyon Steepness Comparison Card */}
                    {chapter.id === 1 && (
                      <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 text-xs">
                        <span className="block text-[10px] font-semibold uppercase tracking-widest text-[var(--color-domain-5)]">
                          One step at η = 0.19
                        </span>
                        <div className="mt-2 flex flex-col gap-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
                          <div>
                            <strong className="text-[var(--color-text)]">Across the canyon</strong> each step multiplies z by 1 − 0.19 × 10 = −0.90. The sign flips.
                          </div>
                          <div>
                            <strong className="text-[var(--color-text)]">Along the floor</strong> each step multiplies x by 1 − 0.19 × 0.4 = 0.924. Only 7.6% of that distance closes.
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Chapter 3: Optimizer Legend & Quick Toggle Pills */}
                    {chapter.id === 2 && (
                      <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
                        <span className="block text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
                          Active Racers (Toggle to Compare)
                        </span>
                        <div className={`${styles.racers} mt-2 flex flex-col gap-1.5`}>
                          {ALL_OPTIMIZERS.map((opt) => {
                            const active = enabledOptimizers.includes(opt);
                            const meta = OPTIMIZER_META[opt];
                            const color = isLight ? meta.lightColor : meta.darkColor;
                            return (
                              <button
                                key={opt}
                                type="button"
                                aria-pressed={active}
                                onClick={() => toggleOptimizer(opt)}
                                className={`flex min-h-[34px] cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-sm)] border px-2.5 py-1.5 text-left transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                                  active
                                    ? 'border-[var(--color-accent)]/60 bg-[var(--color-bg-subtle)]'
                                    : 'border-[var(--color-border-subtle)] bg-transparent'
                                }`}
                              >
                                <div className="flex min-w-0 items-center gap-2">
                                  <span
                                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                                    style={{ backgroundColor: color }}
                                    aria-hidden="true"
                                  />
                                  <div className="min-w-0">
                                    <span className="block text-[11px] font-semibold text-[var(--color-text)]">
                                      {meta.name}
                                    </span>
                                    <span className={`${styles.racerCue} block text-[10px] text-[var(--color-text-subtle)]`}>
                                      {RACER_CUES[opt]}
                                    </span>
                                  </div>
                                </div>
                                <span className="shrink-0 font-mono text-[10px] font-semibold text-[var(--color-text-muted)]">
                                  {active ? 'ON' : 'OFF'}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* Chapter 4: Saddle Pass vs. Local Minima Switcher + Noise Boost */}
                    {chapter.id === 3 && (
                      <div className="flex flex-col gap-2.5 rounded-[var(--radius-md)] border border-[var(--color-domain-3)]/50 bg-[var(--color-bg)] p-3">
                        <span className="block text-[10px] font-semibold uppercase tracking-widest text-[var(--color-domain-3)]">
                          Switch Non-Convex Trap
                        </span>
                        <div className="grid grid-cols-2 gap-1.5" role="group" aria-label="Hazard landscape">
                          {(
                            [
                              { id: 'saddle-pass', label: 'Saddle Pass' },
                              { id: 'local-minima', label: 'Twin Valleys' },
                            ] as const
                          ).map((opt) => {
                            const active = surfaceId === opt.id;
                            return (
                              <button
                                key={opt.id}
                                type="button"
                                aria-pressed={active}
                                onClick={() => applySurfaceDefaults(opt.id, true)}
                                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-sm)] border px-2 py-1 text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                                  active
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                                }`}
                              >
                                {opt.label}
                              </button>
                            );
                          })}
                        </div>

                        <button
                          type="button"
                          aria-pressed={noise > 0}
                          onClick={() => {
                            setNoise((n) => (n > 0 ? 0 : 0.35));
                            setPlayStep(0);
                            setPlaying(true);
                            setReplayNonce((n) => n + 1);
                          }}
                          className={`min-h-[34px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1.5 text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                            noise > 0
                              ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/20 text-[var(--color-text)]'
                              : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                          }`}
                        >
                          {noise > 0 ? 'Mini-Batch Noise: ON (0.35)' : 'Add Mini-Batch Noise (0.35)'}
                        </button>
                      </div>
                    )}

                    {/* Chapter 5: vary only the starting point before unlocking all settings. */}
                    {chapter.id === 4 && (
                      <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
                        <span className="block text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
                          Compare starting points
                        </span>
                        <div className="mt-2 grid gap-2" role="group" aria-label="Rosenbrock starting points">
                          {([SURFACES['rosenbrock-ridge'].defaultDrop, [1.42, 0.92]] as const).map(([x, z]) => (
                            <button
                              key={x}
                              type="button"
                              aria-pressed={dropX === x && dropZ === z}
                              onClick={() => handleDropPoint(x, z)}
                              className="min-h-10 cursor-pointer rounded border border-[var(--color-border)] px-2 py-2 text-xs font-semibold text-[var(--color-text)] hover:border-[var(--color-accent)] aria-pressed:border-[var(--color-accent)] aria-pressed:bg-[var(--color-accent-subtle)]"
                            >
                              {x < 0 ? 'Left' : 'Right'} slope ({x}, {z})
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* What to Watch For Box */}
                    <div className={`${styles.notice} rounded-[var(--radius-md)] border border-dashed border-[var(--color-border)] px-3 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)] lg:text-[13px]`}>
                      <strong className="text-[var(--color-text)]">What to notice:</strong> {chapter.watchFor}
                    </div>
                  </div>
                ))}
              </div>

              {/* Guided Footer Navigation */}
              <div className={`${styles.storyFooter} mt-4 flex items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-3.5`}>
                <button
                  type="button"
                  disabled={chapterId === 0}
                  onClick={() => goToChapter(chapterId - 1)}
                  className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  ← Back
                </button>
                <button
                  type="button"
                  onClick={nextChapter ? () => goToChapter(nextChapter.id) : enterSandbox}
                  className="min-h-[calc(2lh+0.875rem)] flex-1 cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-2 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)]"
                >
                  {nextChapter ? (
                    <>
                      Next:<span className="hidden @min-[14rem]:inline"> {nextChapter.pill}</span>
                      <span className="@min-[14rem]:hidden"> {nextChapter.id + 1}</span> →
                    </>
                  ) : 'Open Sandbox →'}
                </button>
              </div>
            </div>
          ) : (
            /* ── FULL MOUNTAIN SANDBOX CONTROL DECK ── */
            <>
              <button
                type="button"
                onClick={() => setMobileControlsOpen((v) => !v)}
                aria-expanded={mobileControlsOpen}
                className="flex min-h-[42px] w-full cursor-pointer items-center justify-between border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2 text-xs font-semibold text-[var(--color-text)] lg:hidden"
              >
                <span>Terrains, Optimizers &amp; Hyperparameters</span>
                <span aria-hidden="true">{mobileControlsOpen ? '▴' : '▾'}</span>
              </button>

              <div
                className={`${styles.sandbox} ${
                  mobileControlsOpen ? 'flex' : 'hidden'
                } flex-1 flex-col divide-y divide-[var(--color-border-subtle)] lg:flex`}
              >
                {/* 1. 5 Analytical 3D Terrains */}
                <div className="p-4">
                  <span className="block text-[10px] font-semibold uppercase tracking-widest text-[var(--color-domain-5)]">
                    1. Choose 3D Loss Landscape
                  </span>
                  <div className={`${styles.duplicateTerrains} mt-2 flex flex-wrap gap-1.5`} role="group" aria-label="3D Terrain selector">
                    {SURFACE_LIST.map((s) => {
                      const active = s.id === surfaceId;
                      return (
                        <button
                          key={s.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => applySurfaceDefaults(s.id, true)}
                          className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                            active
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                              : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                          }`}
                        >
                          {s.shortName}
                        </button>
                      );
                    })}
                  </div>
                  <p className="mt-2 text-[11px] leading-snug text-[var(--color-text-muted)]">
                    {surface.intuition}
                  </p>
                </div>

                {/* 2. Optimizer Racers */}
                <div className="p-4">
                  <span className="block text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
                    2. Optimizers in the Race
                  </span>
                  <div className="mt-2 grid grid-cols-2 gap-1.5" role="group" aria-label="Enabled optimizers">
                    {ALL_OPTIMIZERS.map((opt) => {
                      const active = enabledOptimizers.includes(opt);
                      const meta = OPTIMIZER_META[opt];
                      const color = isLight ? meta.lightColor : meta.darkColor;
                      return (
                        <button
                          key={opt}
                          type="button"
                          aria-pressed={active}
                          onClick={() => toggleOptimizer(opt)}
                          className={`flex min-h-[34px] cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] border px-2.5 py-1 text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                            active
                              ? 'border-[var(--color-accent)] bg-[var(--color-bg)] text-[var(--color-text)]'
                              : 'border-[var(--color-border-subtle)] bg-transparent text-[var(--color-text-subtle)] opacity-70 hover:opacity-100'
                          }`}
                        >
                          <span
                            className="h-2.5 w-2.5 shrink-0 rounded-full"
                            style={{ backgroundColor: color }}
                            aria-hidden="true"
                          />
                          <span>{meta.shortName}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* 3. Hyperparameter Dials & Toggles */}
                <div className="flex flex-col gap-3 p-4">
                  <span className="block text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
                    3. Tune Step Size, Noise &amp; Schedule
                  </span>

                  {/* Learning Rate */}
                  <div>
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor={lrSliderId} className="font-medium text-[var(--color-text)]">
                        Learning Rate (<code className="font-mono text-[var(--color-accent-text)]">η</code>)
                      </label>
                      <span className="font-mono text-xs font-bold text-[var(--color-text)]">
                        {lr.toFixed(2)}
                      </span>
                    </div>
                    <input
                      id={lrSliderId}
                      type="range"
                      min={2}
                      max={130}
                      step={1}
                      value={Math.round(lr * 100)}
                      onChange={(e) => {
                        setLr(Number(e.target.value) / 100);
                        setPlayStep(0);
                        setPlaying(true);
                        setReplayNonce((n) => n + 1);
                      }}
                      className="vdb-range mt-1 w-full"
                    />
                  </div>

                  {/* Momentum beta1 */}
                  {enabledOptimizers.includes('momentum') && (
                    <div>
                      <div className="flex items-center justify-between text-xs">
                        <label htmlFor={betaSliderId} className="font-medium text-[var(--color-text)]">
                          Momentum Inertia (<code className="font-mono">β₁</code>)
                        </label>
                        <span className="font-mono text-xs font-bold text-[var(--color-text)]">
                          {beta1.toFixed(2)}
                        </span>
                      </div>
                      <input
                        id={betaSliderId}
                        type="range"
                        min={10}
                        max={95}
                        step={5}
                        value={Math.round(beta1 * 100)}
                        onChange={(e) => {
                          setBeta1(Number(e.target.value) / 100);
                          setPlayStep(0);
                          setPlaying(true);
                          setReplayNonce((n) => n + 1);
                        }}
                        className="vdb-range mt-1 w-full"
                      />
                    </div>
                  )}

                  {/* Mini-Batch Noise */}
                  <div>
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor={noiseSliderId} className="font-medium text-[var(--color-text)]">
                        Mini-Batch Noise
                      </label>
                      <span className="font-mono text-xs font-bold text-[var(--color-text)]">
                        {noise === 0 ? 'Off (0.00)' : noise.toFixed(2)}
                      </span>
                    </div>
                    <input
                      id={noiseSliderId}
                      type="range"
                      min={0}
                      max={60}
                      step={5}
                      value={Math.round(noise * 100)}
                      onChange={(e) => {
                        setNoise(Number(e.target.value) / 100);
                        setPlayStep(0);
                        setPlaying(true);
                        setReplayNonce((n) => n + 1);
                      }}
                      className="vdb-range mt-1 w-full"
                    />
                  </div>

                  {/* Toggles: Warmup + Cosine Decay & 3D Slope Vectors */}
                  <div className={`${styles.switches} grid grid-cols-1 gap-2 pt-1`}>
                    <button
                      type="button"
                      aria-pressed={schedule}
                      onClick={() => {
                        setSchedule((s) => !s);
                        setPlayStep(0);
                        setPlaying(true);
                        setReplayNonce((n) => n + 1);
                      }}
                      className={`flex min-h-[34px] cursor-pointer items-center justify-between rounded-[var(--radius-sm)] border px-3 py-1.5 text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                        schedule
                          ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/18 text-[var(--color-text)]'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      <span>Warmup + Cosine Decay</span>
                      <span className="font-mono text-[10px]">{schedule ? 'ON' : 'OFF'}</span>
                    </button>

                    <button
                      type="button"
                      aria-pressed={showVectors}
                      onClick={() => setShowVectors((v) => !v)}
                      className={`flex min-h-[34px] cursor-pointer items-center justify-between rounded-[var(--radius-sm)] border px-3 py-1.5 text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                        showVectors
                          ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)]/18 text-[var(--color-text)]'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      <span>3D Slope &amp; Velocity Arrows</span>
                      <span className="font-mono text-[10px]">{showVectors ? 'ON' : 'OFF'}</span>
                    </button>
                  </div>

                  {/* Keyboard-Accessible Drop Coordinates & Reset */}
                  <div className="flex items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-2.5 text-[11px]">
                    <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                      Drop: ({dropX.toFixed(2)}, {dropZ.toFixed(2)})
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        const sDef = SURFACES[surfaceId];
                        setDropX(sDef.defaultDrop[0]);
                        setDropZ(sDef.defaultDrop[1]);
                        setLr(sDef.defaultLr);
                        setNoise(0);
                        setSchedule(false);
                        setPlayStep(0);
                        setPlaying(true);
                        setReplayNonce((n) => n + 1);
                      }}
                      className="min-h-[28px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-0.5 text-[10px] font-semibold text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
                    >
                      Reset Drop
                    </button>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
