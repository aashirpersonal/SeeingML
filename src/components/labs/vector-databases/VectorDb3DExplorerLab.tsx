import './vector-walkthrough.css';
import { useSceneStatus } from '../SceneStatus';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CLUSTERS,
  buildCorpus,
  buildHnswIndex,
  buildIvfIndex,
  buildPresetQueries,
  buildQueryNearDoc,
  buildRandomQuery,
  cosineSimilarity,
  searchFlat,
  searchHnsw,
  searchIvf,
  type HnswTraceStep,
  type PresetQuery,
  type VectorDoc,
} from '@lib/utils/vectorDbEngine';
import type {
  CameraTargetSpec,
  HoverPayload,
  HnswThreeScene,
  IndexVisualMode,
  ProjectedLabel,
} from './HnswThreeScene';
import { HnswFallbackSvg } from './HnswFallbackSvg';

type ExperienceMode = 'guided' | 'sandbox';

interface GuidedChapter {
  readonly id: number;
  readonly pill: string;
  readonly badge: string;
  readonly title: string;
  readonly summary: string;
  readonly watchFor?: string;
  readonly mode: IndexVisualMode;
  readonly visibleLayers: 1 | 3;
  readonly targetFloorLift: number;
  readonly focusLayer: number | null;
  readonly showEntryBadge: boolean;
  readonly showWinners: boolean;
}

const GUIDED_CHAPTERS: readonly GuidedChapter[] = [
  {
    id: 0,
    pill: '1. Meaning Map',
    badge: 'Step 1 of 7 · Start Simple',
    title: 'Predict the nearest topic',
    summary:
      'Each dot represents an article. Similar articles cluster together. The gold diamond marks your question.',
    watchFor:
      'Which group contains the closest article? Test your guess, then use Slow Scan to see the five best matches.',
    mode: 'hnsw',
    visibleLayers: 1,
    targetFloorLift: 0,
    focusLayer: null,
    showEntryBadge: false,
    showWinners: false,
  },
  {
    id: 1,
    pill: '2. Slow Scan',
    badge: 'Step 2 of 7 · The Problem',
    title: 'Check every article',
    summary:
      'Flat search compares the question with every article. The five closest matches are our baseline.',
    watchFor:
      'Watch the counter. Even after finding a good match, the scan has to rule out a better one.',
    mode: 'flat',
    visibleLayers: 1,
    targetFloorLift: 0,
    focusLayer: null,
    showEntryBadge: false,
    showWinners: true,
  },
  {
    id: 2,
    pill: '3. 3D Highways',
    badge: 'Step 3 of 7 · The Big Idea',
    title: 'Stack the map in layers',
    summary:
      'HNSW puts a small sample of articles on upper floors. Longer links can move a search across the map quickly.',
    watchFor:
      'Follow a vertical line. It connects copies of the same article, with different links on each floor.',
    mode: 'hnsw',
    visibleLayers: 3,
    targetFloorLift: 1,
    focusLayer: null,
    showEntryBadge: true,
    showWinners: false,
  },
  {
    id: 3,
    pill: '4. Express Hops',
    badge: 'Step 4 of 7 · Floor 2',
    title: 'Cross the top floor',
    summary:
      'Start at the entry point. Check its neighbors and move to a closer one. Repeat until no link improves the match.',
    watchFor:
      'Watch the gold route and the lilac lines. Which articles did the search consider but skip?',
    mode: 'hnsw',
    visibleLayers: 3,
    targetFloorLift: 1,
    focusLayer: 2,
    showEntryBadge: true,
    showWinners: false,
  },
  {
    id: 4,
    pill: '5. Elevator Drop',
    badge: 'Step 5 of 7 · Floor 1',
    title: 'Drop one level',
    summary:
      'The search stays at the same article and moves down a floor. Now it can follow a denser set of links.',
    watchFor:
      'Follow the cyan line. Does dropping one floor change the article, or only the routes available from it?',
    mode: 'hnsw',
    visibleLayers: 3,
    targetFloorLift: 1,
    focusLayer: 1,
    showEntryBadge: true,
    showWinners: false,
  },
  {
    id: 5,
    pill: '6. Local Search',
    badge: 'Step 6 of 7 · Floor 0 & efSearch',
    title: 'Look for nearby matches',
    summary:
      'At ground level, HNSW keeps several routes open. Raise efSearch to explore more candidates. Can you get all five?',
    mode: 'hnsw',
    visibleLayers: 3,
    targetFloorLift: 1,
    focusLayer: 0,
    showEntryBadge: false,
    showWinners: true,
  },
  {
    id: 6,
    pill: '7. Zones (IVF)',
    badge: 'Step 7 of 7 · Another Strategy',
    title: 'Open nearby zones',
    summary:
      'IVF groups articles around centers. Raise nprobe to search more zones. Can a close article lie just across a boundary?',
    mode: 'ivf',
    visibleLayers: 1,
    targetFloorLift: 0,
    focusLayer: null,
    showEntryBadge: false,
    showWinners: true,
  },
];

function getCameraForChapter(chapterId: number, query: PresetQuery): CameraTargetSpec {
  switch (chapterId) {
    case 0:
      return { pos: [1.0, 12.6, 12.6], target: [0, -1.25, 0.2] };
    case 1:
      return { pos: [0.6, 13.8, 12.2], target: [0, -1.3, 0.2] };
    case 2:
      return { pos: [13.6, 10.2, 15.2], target: [0, 1.35, 0] };
    case 3:
      return { pos: [9.8, 9.2, 11.2], target: [0, 4.15, 0] };
    case 4:
      return {
        pos: [11.2, 5.1, 10.6],
        target: [query.x * 0.35, 1.7, query.z * 0.35],
      };
    case 5:
      return {
        pos: [query.x + 6.4, 4.4, query.z + 7.2],
        target: [query.x * 0.8, -1.15, query.z * 0.8],
      };
    case 6:
      return { pos: [1.0, 13.6, 11.8], target: [0, -1.3, 0.2] };
    default:
      return { pos: [13.2, 10.6, 15.2], target: [0, 1.35, 0] };
  }
}

function describeStepPlainly(step: HnswTraceStep, docs: readonly VectorDoc[]): string {
  const title = docs[step.nodeId]?.title ?? 'Article';
  if (step.kind === 'entry') {
    return `Start at Floor ${step.layer} hub "${title}" (match ${Math.round(step.currentBestSim * 100)}%).`;
  }
  if (step.kind === 'greedy-hop') {
    return `Checked ${step.evaluatedIds.length} links on Floor ${step.layer}. Moved to "${title}" (${Math.round(step.currentBestSim * 100)}%).`;
  }
  if (step.kind === 'descend') {
    return `No closer hub on Floor ${step.layer + 1}. Dropped to Floor ${step.layer} at "${title}".`;
  }
  if (step.kind === 'beam-expand') {
    return `Explored ${step.evaluatedIds.length} Floor 0 neighbors around "${title}" (best so far: ${Math.round(step.currentBestSim * 100)}%).`;
  }
  return `Done! Found Top-5 matches after checking only ${step.cumulativeDistChecks} of ${docs.length} articles.`;
}

// Score against the full-dimensional search, never the projected distance on screen.
function TopicPrediction({ nearest, light }: { nearest: VectorDoc; light: boolean }) {
  const [pick, setPick] = useState<number | null>(null);
  const topic = CLUSTERS[nearest.clusterId];
  return (
    <div className="vdb-prediction">
      <div role="group" aria-label="Predict the nearest topic" className="grid grid-cols-2 gap-1.5">
        {CLUSTERS.map((c) => (
          <button key={c.id} type="button" aria-pressed={pick === c.id} onClick={() => setPick(c.id)}>
            <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: light ? c.lightColor : c.darkColor }} />
            {c.shortName}
          </button>
        ))}
      </div>
      <p role="status" className="mt-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
        {pick === null
          ? 'The map is a projection. The search compares all 16 coordinates.'
          : <><strong>{pick === nearest.clusterId ? 'That’s it.' : 'Closest topic: ' + topic.shortName + '.'}</strong> The nearest article is “{nearest.title}”.</>}
      </p>
    </div>
  );
}

export function VectorDb3DExplorerLab() {
  const stageWrapperRef = useRef<HTMLDivElement | null>(null);
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const labelOverlayRef = useRef<HTMLDivElement | null>(null);
  const toolbarRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<HnswThreeScene | null>(null);
  const labelNodesRef = useRef<Map<string, HTMLDivElement>>(new Map());

  // Top-level experience mode: Beginner Guided Walkthrough (default!) vs Free 3D Sandbox
  const [experience, setExperience] = useState<ExperienceMode>('guided');
  const [chapterId, setChapterId] = useState<number>(0);
  const [replayNonce, setReplayNonce] = useState<number>(0);
  const scrubbed = useRef(false);

  // Core algorithm & sandbox parameters
  const [corpusSize, setCorpusSize] = useState<120 | 240>(120);
  const [M, setM] = useState(4);
  const [efConstruction, setEfConstruction] = useState(20);
  const [efSearch, setEfSearch] = useState(12);
  const [nprobe, setNprobe] = useState(2);
  const [showAllEdges, setShowAllEdges] = useState(true);

  // Sandbox mode + animation playback state
  const [sandboxMode, setSandboxMode] = useState<IndexVisualMode>('hnsw');
  const [paused, setPaused] = useState(false);
  const [activeStep, setActiveStep] = useState<number>(-1);
  const [stepAnimProgress, setStepAnimProgress] = useState<number>(1);
  const [flatProgress, setFlatProgress] = useState<number>(0);
  const [theaterMode, setTheaterMode] = useState(false);
  const [controlsOpenMobile, setControlsOpenMobile] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');

  // Query state
  const presetQueries = useMemo(() => buildPresetQueries(), []);
  const [activeQuery, setActiveQuery] = useState<PresetQuery>(() => presetQueries[0]);
  const [randomSeedCounter, setRandomSeedCounter] = useState(1);

  // Theme, WebGL & Reduced Motion detection
  const [isLight, setIsLight] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const sceneStatus = useSceneStatus(canvasHostRef);
  const { ready: webglReady, failure: webglFailed, attempt } = sceneStatus;
  const [hoverInfo, setHoverInfo] = useState<HoverPayload | null>(null);

  // Deterministic corpus, HNSW index, and IVF index
  const docs = useMemo(() => buildCorpus(corpusSize), [corpusSize]);
  const hnsw = useMemo(
    () => buildHnswIndex(docs, { M, efConstruction }),
    [docs, M, efConstruction],
  );
  const ivf = useMemo(
    () => buildIvfIndex(docs, corpusSize === 240 ? 16 : 12),
    [docs, corpusSize],
  );

  // Live deterministic search traces
  const hnswResult = useMemo(
    () => searchHnsw(hnsw, activeQuery.vec, { efSearch, k: 5 }),
    [hnsw, activeQuery, efSearch],
  );
  const flatResult = useMemo(
    () => searchFlat(docs, activeQuery.vec, 5),
    [docs, activeQuery],
  );
  const ivfResult = useMemo(
    () => searchIvf(ivf, docs, activeQuery.vec, { nprobe, k: 5 }),
    [ivf, docs, activeQuery, nprobe],
  );

  // Compute step range boundaries for Floor 2, Floor 1, and Floor 0 in hnswResult.steps
  const layerRanges = useMemo(() => {
    const steps = hnswResult.steps;
    let lastL2 = 0;
    let lastL1 = 0;
    for (let i = 0; i < steps.length; i++) {
      if (steps[i].layer === 2) lastL2 = i;
      if (steps[i].layer === 1) lastL1 = i;
    }
    const firstDescendToL1 = Math.min(steps.length - 1, lastL2 + 1);
    const firstDescendToL0 = Math.min(steps.length - 1, Math.max(firstDescendToL1, lastL1) + 1);
    return {
      lastL2,
      firstDescendToL1,
      lastL1: Math.max(firstDescendToL1, lastL1),
      firstDescendToL0,
      lastStep: steps.length - 1,
    };
  }, [hnswResult]);

  // Derive active scene directives from Guided Chapter vs Sandbox Mode
  const chapter = GUIDED_CHAPTERS[chapterId];
  const effectiveMode: IndexVisualMode =
    experience === 'guided' ? chapter.mode : sandboxMode;
  const effectiveVisibleLayers: 1 | 3 =
    experience === 'guided'
      ? chapter.visibleLayers
      : sandboxMode === 'hnsw'
        ? 3
        : 1;
  const effectiveFloorLift =
    experience === 'guided'
      ? chapter.targetFloorLift
      : sandboxMode === 'hnsw'
        ? 1
        : 0;
  const effectiveFocusLayer =
    experience === 'guided' ? chapter.focusLayer : null;
  const effectiveShowEntry =
    experience === 'guided' ? chapter.showEntryBadge : sandboxMode === 'hnsw';
  const effectiveShowWinners =
    experience === 'guided' ? chapter.showWinners : true;

  // Observe SeeingML dark/light theme & prefers-reduced-motion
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
    const syncMotion = () => setReducedMotion(mq.matches);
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
  }, [experience]);

  // Zero-re-render DOM update for projected 3D labels
  const updateProjectedLabels = useCallback((labels: ProjectedLabel[]) => {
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
      const padX =
        lbl.tone === 'layer'
          ? 76
          : lbl.tone === 'query'
            ? 62
            : lbl.tone === 'cluster' || lbl.tone === 'entry'
              ? 52
              : 28;
      const clampedX = Math.max(
        padX,
        Math.min(overlay.clientWidth - padX, Math.round(lbl.x)),
      );
      const clampedY = Math.max(
        20,
        Math.min(overlay.clientHeight - 28, Math.round(lbl.y)),
      );
      el.style.transform = `translate3d(${clampedX}px, ${clampedY}px, 0) translate(-50%, -50%)`;

      if (lbl.tone === 'layer') {
        el.className =
          'rounded border border-[var(--color-border)] bg-[var(--color-bg)]/88 px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-wider text-[var(--color-text-muted)] backdrop-blur-xs whitespace-nowrap';
        el.textContent = lbl.text;
      } else if (lbl.tone === 'cluster') {
        el.className =
          'rounded-full bg-[var(--color-bg)]/78 px-2 py-0.5 text-[10px] font-semibold tracking-wide whitespace-nowrap border border-[var(--color-border-subtle)]';
        el.style.color = lbl.accent ?? 'var(--color-text-muted)';
        el.textContent = lbl.text;
      } else if (lbl.tone === 'query') {
        el.className =
          'rounded-full bg-[var(--color-domain-5)] px-2 py-0.5 font-mono text-[9px] font-bold tracking-wider text-[var(--color-bg)] shadow-sm whitespace-nowrap';
        el.textContent = lbl.text;
      } else if (lbl.tone === 'entry') {
        el.className =
          'rounded-full border border-[var(--color-domain-5)]/75 bg-[var(--color-bg)]/92 px-2 py-0.5 font-mono text-[9px] font-bold tracking-wider text-[var(--color-domain-5)] whitespace-nowrap';
        el.textContent = lbl.text;
      } else if (lbl.tone === 'winner') {
        el.className =
          'rounded-full bg-[var(--color-domain-4)] px-1.5 py-0.5 font-mono text-[9px] font-bold text-[var(--color-bg)] shadow-sm whitespace-nowrap';
        el.textContent = lbl.subtext ? `${lbl.text} ${lbl.subtext}` : lbl.text;
      }
    }

    for (const [id, node] of labelNodesRef.current.entries()) {
      if (!seen.has(id)) {
        node.remove();
        labelNodesRef.current.delete(id);
      }
    }
  }, []);

  const handleNodeClick = useCallback((doc: VectorDoc) => {
    const nextQ = buildQueryNearDoc(doc);
    setActiveQuery(nextQ);
    setExperience('sandbox');
    setSandboxMode('hnsw');
    setActiveStep(999);
    setStepAnimProgress(1);
    setStatusMessage(`Switched to Free Sandbox and queried near ${doc.title}`);
  }, []);

  // Dynamically load Three.js WebGL scene on client only
  useEffect(() => {
    let cancelled = false;
    let instance: HnswThreeScene | null = null;

    import('./HnswThreeScene')
      .then(({ HnswThreeScene: SceneClass }) => {
        if (cancelled || !canvasHostRef.current) return;
        try {
          instance = new SceneClass(
            canvasHostRef.current,
            {
              mode: effectiveMode,
              hnsw,
              ivf,
              query: activeQuery,
              hnswResult,
              flatResult,
              ivfResult,
              activeStep,
              visibleLayers: effectiveVisibleLayers,
              targetFloorLift: effectiveFloorLift,
              focusLayer: effectiveFocusLayer,
              flatProgress,
              stepAnimProgress,
              showWinners: effectiveShowWinners,
              showEntryBadge: effectiveShowEntry,
              showAllEdges,
              isLight,
              reducedMotion,
              paused,
            },
            {
              onHoverChange: (payload) => setHoverInfo(payload),
              onNodeClick: handleNodeClick,
              onProjectLabels: updateProjectedLabels,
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

  // Push reactive state updates into live Three.js scene
  useEffect(() => {
    if (!sceneRef.current) return;
    sceneRef.current.updateState({
      mode: effectiveMode,
      hnsw,
      ivf,
      query: activeQuery,
      hnswResult,
      flatResult,
      ivfResult,
      activeStep,
      visibleLayers: effectiveVisibleLayers,
      targetFloorLift: effectiveFloorLift,
      focusLayer: effectiveFocusLayer,
      flatProgress,
      stepAnimProgress,
      showWinners: effectiveShowWinners,
      showEntryBadge: effectiveShowEntry,
      showAllEdges,
      isLight,
      reducedMotion,
      paused,
    });
  }, [
    webglReady,
    effectiveMode,
    hnsw,
    ivf,
    activeQuery,
    hnswResult,
    flatResult,
    ivfResult,
    activeStep,
    effectiveVisibleLayers,
    effectiveFloorLift,
    effectiveFocusLayer,
    flatProgress,
    stepAnimProgress,
    effectiveShowWinners,
    effectiveShowEntry,
    showAllEdges,
    isLight,
    reducedMotion,
    paused,
  ]);

  // Choreograph live step-by-step animation whenever the user enters or replays a Guided Chapter!
  useEffect(() => {
    if (experience !== 'guided') return;

    sceneRef.current?.flyToCamera(getCameraForChapter(chapterId, activeQuery));

    // Chapters 0 (Meaning Map), 2 (3D Highways Rise), 6 (IVF Zones) need no HNSW hop playback
    if (chapterId === 0 || chapterId === 2 || chapterId === 6) {
      setActiveStep(-1);
      setStepAnimProgress(1);
      return;
    }

    // Chapter 1: Brute-Force Flat Scan sweeping wave (0 -> 1 over 2.2 seconds)
    if (chapterId === 1) {
      setActiveStep(-1);
      if (reducedMotion || paused) {
        setFlatProgress(1);
        return;
      }
      setFlatProgress(0.03);
      let frame = 0;
      const start = performance.now();
      const duration = 2200;
      const tick = (now: number) => {
        const t = Math.min(1, (now - start) / duration);
        setFlatProgress(t);
        if (t < 1) frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
      return () => cancelAnimationFrame(frame);
    }

    // Chapters 3 (Floor 2 Hops), 4 (Elevator to Floor 1), 5 (Floor 0 Local Beam Search):
    // Animate step-by-step with smooth traveling orb interpolation along each edge!
    let startIdx = 0;
    let endIdx = layerRanges.lastL2;
    let msPerHop = 1050;

    if (chapterId === 3) {
      startIdx = 0;
      endIdx = layerRanges.lastL2;
      msPerHop = 1050;
    } else if (chapterId === 4) {
      startIdx = layerRanges.firstDescendToL1;
      endIdx = layerRanges.lastL1;
      msPerHop = 1100;
    } else if (chapterId === 5) {
      startIdx = layerRanges.firstDescendToL0;
      endIdx = layerRanges.lastStep;
      msPerHop = 340;
    }

    // A manual breadth change should update results immediately. It must not
    // restart the whole traversal or temporarily remove the results under a slider.
    const inspectResult = scrubbed.current;
    scrubbed.current = false;
    if (reducedMotion || paused || inspectResult) {
      setActiveStep(endIdx);
      setStepAnimProgress(1);
      return;
    }

    let cancelled = false;
    let rafId = 0;
    let current = startIdx;
    let hopStartTime = performance.now();
    setActiveStep(current);
    setStepAnimProgress(0);

    const animateHops = (now: number) => {
      if (cancelled) return;
      const elapsed = now - hopStartTime;
      const t = Math.min(1, elapsed / msPerHop);
      const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      setStepAnimProgress(ease);

      if (t >= 1) {
        if (current < endIdx) {
          current += 1;
          hopStartTime = now;
          setActiveStep(current);
          setStepAnimProgress(0);
          rafId = requestAnimationFrame(animateHops);
        } else {
          setStepAnimProgress(1);
        }
      } else {
        rafId = requestAnimationFrame(animateHops);
      }
    };

    rafId = requestAnimationFrame(animateHops);
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    };
  }, [
    experience,
    chapterId,
    replayNonce,
    activeQuery,
    layerRanges,
    reducedMotion,
    paused,
  ]);

  // Sandbox Flat Scan wave animation when switching to Flat Scan in Sandbox
  useEffect(() => {
    if (experience !== 'sandbox' || sandboxMode !== 'flat') return;
    if (reducedMotion || paused) {
      setFlatProgress(1);
      return;
    }
    setFlatProgress(0.04);
    let frame = 0;
    const start = performance.now();
    const duration = 1400;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      setFlatProgress(t);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [experience, sandboxMode, activeQuery, reducedMotion, paused]);

  // Escape key exit + body scroll lock for Fullscreen 3D theater mode
  useEffect(() => {
    if (!theaterMode) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setTheaterMode(false);
        setStatusMessage('Exited fullscreen 3D explorer');
        window.setTimeout(() => sceneRef.current?.handleResize(), 60);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [theaterMode]);

  const toggleFullscreen = () => {
    const next = !theaterMode;
    setTheaterMode(next);
    setStatusMessage(
      next ? 'Entered fullscreen 3D explorer' : 'Exited fullscreen 3D explorer',
    );
    window.setTimeout(() => sceneRef.current?.handleResize(), 60);
  };

  const goToChapter = (nextId: number) => {
    const clamped = Math.max(0, Math.min(GUIDED_CHAPTERS.length - 1, nextId));
    setExperience('guided');
    setChapterId(clamped);
    setStatusMessage(`${GUIDED_CHAPTERS[clamped].badge}: ${GUIDED_CHAPTERS[clamped].title}`);
  };

  const enterSandbox = (initialMode: IndexVisualMode = 'hnsw') => {
    setExperience('sandbox');
    setSandboxMode(initialMode);
    setActiveStep(hnswResult.steps.length - 1);
    setStepAnimProgress(1);
    sceneRef.current?.flyToCamera(
      initialMode === 'hnsw'
        ? { pos: [13.2, 10.6, 15.2], target: [0, 1.35, 0] }
        : { pos: [1.0, 13.6, 11.8], target: [0, -1.3, 0.2] },
    );
    setStatusMessage('Entered Free 3D Sandbox mode');
  };

  const handleSandboxModeSwitch = (nextMode: IndexVisualMode) => {
    setSandboxMode(nextMode);
    if (nextMode === 'hnsw') {
      setActiveStep(hnswResult.steps.length - 1);
      setStepAnimProgress(1);
      sceneRef.current?.flyToCamera({ pos: [13.2, 10.6, 15.2], target: [0, 1.35, 0] });
    } else {
      sceneRef.current?.flyToCamera({ pos: [1.0, 13.6, 11.8], target: [0, -1.3, 0.2] });
    }
    setStatusMessage(`Switched sandbox to ${nextMode.toUpperCase()} mode`);
  };

  const handleQuerySelect = (q: PresetQuery) => {
    setActiveQuery(q);
    if (experience === 'sandbox') {
      setActiveStep(999);
      setStepAnimProgress(1);
    } else {
      setReplayNonce((n) => n + 1);
    }
    setStatusMessage(`Running query: ${q.label}`);
  };

  const handleRandomQuery = () => {
    const nextSeed = randomSeedCounter + 1;
    setRandomSeedCounter(nextSeed);
    handleQuerySelect(buildRandomQuery(nextSeed * 1337 + 91));
  };

  // Telemetry values (plain-English friendly!)
  const clampedStepIdx = Math.max(0, Math.min(activeStep, hnswResult.steps.length - 1));
  const currentHnswStep = activeStep >= 0 ? hnswResult.steps[clampedStepIdx] : null;
  const isTraceComplete =
    effectiveMode === 'ivf' ||
    (effectiveMode === 'flat' && flatProgress >= 1) ||
    (effectiveMode === 'hnsw' && activeStep >= hnswResult.steps.length - 1);

  const articlesChecked =
    effectiveMode === 'hnsw'
      ? activeStep < 0
        ? 0
        : currentHnswStep?.cumulativeDistChecks ?? hnswResult.distanceChecks
      : effectiveMode === 'flat'
        ? Math.round(flatResult.distanceChecks * flatProgress)
        : ivfResult.distanceChecks;

  const skippedPct = Math.max(0, Math.round(((docs.length - articlesChecked) / docs.length) * 100));
  const accuracyPct =
    effectiveMode === 'hnsw'
      ? hnswResult.recallAtK
      : effectiveMode === 'flat'
        ? 100
        : ivfResult.recallAtK;

  const activeMatches =
    effectiveMode === 'hnsw'
      ? hnswResult.matches
      : effectiveMode === 'flat'
        ? flatResult.matches
        : ivfResult.matches;

  // Live play-by-play feed for the currently animating guided chapter (Chapters 3, 4, 5)
  const playByPlaySteps = useMemo(() => {
    if (experience !== 'guided' || activeStep < 0) return [];
    const end = Math.min(activeStep, hnswResult.steps.length - 1);
    const start =
      chapterId === 3
        ? 0
        : chapterId === 4
          ? layerRanges.firstDescendToL1
          : chapterId === 5
            ? layerRanges.firstDescendToL0
            : 0;
    return hnswResult.steps.slice(Math.max(start, end - 2), end + 1);
  }, [experience, chapterId, activeStep, hnswResult.steps, layerRanges]);

  const isGuided = experience === 'guided';
  const hasReplay = [1, 3, 4, 5].includes(chapterId);
  const roman = presetQueries.find((q) => q.id === 'roman-harbors');
  const showTopMetrics =
    experience === 'sandbox' || chapterId === 1 || chapterId >= 3;

  return (
    <div
      ref={stageWrapperRef}
      role="region"
      aria-label="Interactive 3D Vector Database Walkthrough"
      className={`flex flex-col overflow-hidden border border-[var(--color-border)] bg-[var(--color-bg-subtle)] ${
        theaterMode
          ? 'fixed inset-0 z-[100] m-0 h-[100dvh] w-screen rounded-none border-0'
          : 'my-8 rounded-[var(--radius-xl)] shadow-lg'
      }`}
    >
      {/* Clean Top Bar: Guided Walkthrough (Default) vs Free 3D Sandbox */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-7)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Vector search in 3D
          </span>
        </div>

        <div
          ref={toolbarRef}
          role="toolbar"
          {...({ focusgroup: 'toolbar wrap' } as Record<string, string>)}
          aria-label="3D Vector Search Walkthrough controls"
          className="vdb-toolbar flex flex-wrap items-center gap-1.5"
        >
          <div role="group" aria-label="Experience mode" className="inline-flex items-center gap-1">
            <button
              type="button"
              aria-pressed={experience === 'guided'}
              onClick={() => goToChapter(chapterId)}
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              Guided Walkthrough
            </button>
            <button
              type="button"
              aria-pressed={experience === 'sandbox'}
              onClick={() => enterSandbox(sandboxMode)}
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              Free 3D Sandbox
            </button>
          </div>

          <span role="separator" aria-orientation="vertical" />

          <div role="group" aria-label="View controls" className="inline-flex items-center gap-1">
            <button
              type="button"
              onClick={() => {
                setPaused((p) => {
                  const next = !p;
                  setStatusMessage(next ? 'Paused 3D animation' : 'Resumed 3D animation');
                  return next;
                });
              }}
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-1 text-[11px] font-medium text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {paused ? 'Resume' : 'Pause'}
            </button>

            <button
              type="button"
              onClick={() => {
                sceneRef.current?.flyToCamera(
                  experience === 'guided'
                    ? getCameraForChapter(chapterId, activeQuery)
                    : { pos: [13.2, 10.6, 15.2], target: [0, 1.35, 0] },
                );
                setStatusMessage('Reset 3D camera angle');
              }}
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-1 text-[11px] font-medium text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              Reset View
            </button>

            <button
              type="button"
              onClick={toggleFullscreen}
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {theaterMode ? 'Exit Fullscreen' : 'Fullscreen 3D'}
            </button>
          </div>
        </div>
      </div>

      {/* Screen-reader live region outside toolbar */}
      <p role="status" className="sr-only">
        {statusMessage}
      </p>

      {/* Secondary Strip: 7-Step Story Progress Rail (Guided) OR Algorithm Mode Switcher (Sandbox) */}
      {experience === 'guided' ? (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Walkthrough steps">
            {GUIDED_CHAPTERS.map((ch) => {
              const active = ch.id === chapterId;
              const visited = ch.id < chapterId;
              return (
                <button
                  key={ch.id}
                  aria-label={ch.pill}
                  title={ch.pill}
                  type="button"
                  aria-pressed={active}
                  onClick={() => goToChapter(ch.id)}
                  className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    active
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                      : visited
                        ? 'border-[var(--color-domain-4)]/45 bg-[var(--color-domain-4)]/5 text-[var(--color-text)] hover:border-[var(--color-accent)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {ch.pill}
                </button>
              );
            })}
          </div>

          <div className="vdb-rail-actions flex items-center gap-1.5">
              <button disabled={!hasReplay}
                type="button"
                onClick={() => {
                  setPaused(false);
                  setReplayNonce((n) => n + 1);
                  setStatusMessage('Replaying step animation');
                }}
                className="min-h-[28px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
              >
                ↻ Replay
              </button>
            <button
              type="button"
              disabled={chapterId === 0}
              onClick={() => goToChapter(chapterId - 1)}
              className="min-h-[28px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              ← Back
            </button>
            {chapterId < GUIDED_CHAPTERS.length - 1 ? (
              <button
                type="button"
                onClick={() => goToChapter(chapterId + 1)}
                className="min-h-[28px] cursor-pointer rounded bg-[var(--color-accent)] px-3 py-0.5 text-[11px] font-semibold text-[var(--color-bg)] hover:bg-[var(--color-accent-hover)]"
              >
                Next Step →
              </button>
            ) : (
              <button
                type="button"
                onClick={() => enterSandbox('hnsw')}
                className="min-h-[28px] cursor-pointer rounded bg-[var(--color-domain-4)] px-3 py-0.5 text-[11px] font-semibold text-[var(--color-bg)] hover:opacity-90"
              >
                Sandbox →
              </button>
            )}
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Search strategy">
            {(
              [
                { id: 'hnsw', label: 'HNSW (3-Floor Highway)' },
                { id: 'flat', label: 'Flat Scan (Checks All)' },
                { id: 'ivf', label: 'IVF (Voronoi Zones)' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                aria-pressed={sandboxMode === opt.id}
                onClick={() => handleSandboxModeSwitch(opt.id)}
                className={`min-h-[28px] cursor-pointer rounded-full border px-3 py-0.5 text-[11px] font-semibold transition-colors ${
                  sandboxMode === opt.id
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => goToChapter(0)}
            className="min-h-[28px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
          >
            ← Back to Guided Walkthrough
          </button>
        </div>
      )}

      {/* Main Split Stage: Unobstructed 3D Canvas + Right Story / Sandbox Panel */}
      <div
        className={`vdb-stage grid grid-cols-1 ${
          theaterMode ? 'vdb-theater min-h-0 flex-1' : ''
        }`}
      >
        {/* Left: 3D WebGL Viewport */}
        <div
          className={`flex flex-col bg-[var(--color-bg)] ${
            theaterMode ? 'min-h-0 flex-1 lg:h-full' : ''
          }`}
        >
          <div
            className={`relative overflow-hidden bg-[var(--color-bg)] ${
              theaterMode
                ? 'min-h-[340px] flex-1'
                : 'h-[350px] sm:h-[470px] lg:h-auto lg:min-h-[560px] lg:flex-1'
            }`}
          >
            <div ref={canvasHostRef} className="absolute inset-0" style={{visibility: webglFailed ? 'hidden' : 'visible'}} />
            <div ref={labelOverlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true" hidden={Boolean(webglFailed)} />
            {webglFailed && (
              <HnswFallbackSvg
                failure={webglFailed}
                retry={sceneStatus.retry}
                mode={effectiveMode}
                hnsw={hnsw}
                ivf={ivf}
                query={activeQuery}
                hnswResult={hnswResult}
                flatResult={flatResult}
                ivfResult={ivfResult}
                activeStep={Math.max(0, activeStep)}
                showWinners={effectiveShowWinners && isTraceComplete}
                isLight={isLight}
                onSelectDoc={handleNodeClick}
              />
            )}
            {!webglReady && !webglFailed && (
              <div className="absolute inset-0 flex items-center justify-center bg-[var(--color-bg)]/90">
                <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-4 py-2 font-mono text-xs text-[var(--color-text-muted)]">
                  Loading 3D Meaning Map...
                </span>
              </div>
            )}

            {/* Plain-English Live Telemetry Pill Strip (hidden on Chapter 1 & 3 so zero distraction!) */}
            {showTopMetrics && !webglFailed && (
              <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap gap-1.5">
                <div className="vdb-hud-card rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)]/90 px-2.5 py-1.5 backdrop-blur-sm">
                  <span className="block text-[9px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    Articles Checked
                  </span>
                  <span className="font-mono text-sm font-bold text-[var(--color-text)]">
                    {articlesChecked}
                    <span className="text-[11px] font-normal text-[var(--color-text-subtle)]">
                      {' '}of {docs.length}
                    </span>
                  </span>
                </div>

                {isTraceComplete && (
                  <>
                    <div className="vdb-hud-card rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)]/90 px-2.5 py-1.5 backdrop-blur-sm">
                      <span className="block text-[9px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                        Skipped
                      </span>
                      <span className="font-mono text-sm font-bold text-[var(--color-domain-5)]">
                        {skippedPct}%
                      </span>
                    </div>

                    <div className="vdb-hud-card rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)]/90 px-2.5 py-1.5 backdrop-blur-sm">
                      <span className="block text-[9px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                        Recall@5
                      </span>
                      <span
                        className={`font-mono text-sm font-bold ${
                          accuracyPct >= 100
                            ? 'text-[var(--color-domain-4)]'
                            : accuracyPct >= 80
                              ? 'text-[var(--color-domain-5)]'
                              : 'text-[var(--color-domain-6)]'
                        }`}
                      >
                        {accuracyPct}%
                      </span>
                    </div>
                  </>
                )}
              </div>
            )}

            {/* Subtle interaction hint in bottom-right of canvas */}
            <div className="pointer-events-none absolute bottom-2.5 right-3 hidden rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg)]/80 px-2.5 py-1 text-[10px] text-[var(--color-text-subtle)] backdrop-blur-xs sm:block">
              {webglFailed ? 'Select a dot to inspect' : 'Drag to rotate · Scroll to zoom · Hover any dot to inspect'}
            </div>

            {/* Hover Node Inspector Card */}
            {hoverInfo && !webglFailed && (
              <div
                className="pointer-events-none absolute z-20 w-60 rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-bg-elevated)]/96 p-2.5 text-xs shadow-xl backdrop-blur-md"
                style={{
                  left: `${Math.min(Math.max(12, hoverInfo.screenX + 14), 340)}px`,
                  top: `${Math.max(12, hoverInfo.screenY - 96)}px`,
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="rounded-full px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider"
                    style={{
                      color: isLight
                        ? CLUSTERS[hoverInfo.doc.clusterId].lightColor
                        : CLUSTERS[hoverInfo.doc.clusterId].darkColor,
                      background: 'var(--color-bg)',
                    }}
                  >
                    {CLUSTERS[hoverInfo.doc.clusterId].shortName}
                  </span>
                  <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                    Floor {hoverInfo.layer}
                  </span>
                </div>
                <div className="mt-1 font-semibold text-[var(--color-text)]">
                  {hoverInfo.doc.title}
                </div>
                <div className="mt-0.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                  {hoverInfo.doc.snippet}
                </div>
                <div className="mt-1.5 flex items-center justify-between border-t border-[var(--color-border-subtle)] pt-1.5 font-mono text-[10px]">
                  <span className="text-[var(--color-domain-4)]">
                    Match: {Math.round(cosineSimilarity(activeQuery.vec, hoverInfo.doc.vec) * 100)}%
                  </span>
                  <span className="text-[var(--color-text-subtle)]">Click to search here</span>
                </div>
              </div>
            )}
          </div>

          {webglFailed && (isGuided || showTopMetrics) && (
            <div className="vdb-fallback-counts flex flex-wrap justify-center gap-x-4 gap-y-1 border-t border-[var(--color-border-subtle)] px-3 py-2 text-xs tabular-nums text-[var(--color-text)]">
              {showTopMetrics ? <span>Articles Checked {articlesChecked} of {docs.length}</span> : <span>{docs.length} articles on the map</span>}
              {showTopMetrics && isTraceComplete && (
                <>
                  <span>Skipped {skippedPct}%</span>
                  <span>Recall@5 {accuracyPct}%</span>
                </>
              )}
            </div>
          )}

          {/* Sandbox Step Scrubber Strip (only shown in Free Sandbox + HNSW mode) */}
          {experience === 'sandbox' && sandboxMode === 'hnsw' && (
            <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]/75 px-4 py-2.5">
              <div className="flex items-center justify-between gap-3">
                <span className="text-[11px] font-medium text-[var(--color-text-muted)]">
                  {currentHnswStep
                    ? describeStepPlainly(currentHnswStep, docs)
                    : 'Drag the timeline to replay every hop.'}
                </span>
                <span className="shrink-0 whitespace-nowrap font-mono text-[10px] text-[var(--color-text-subtle)]">
                  Hop {clampedStepIdx + 1} / {hnswResult.steps.length}
                </span>
              </div>
              <div className="mt-1.5 flex items-center gap-2.5">
                <label htmlFor="sandbox-step-scrubber" className="shrink-0 whitespace-nowrap font-mono text-[10px] text-[var(--color-text-subtle)]">
                  Replay Hops
                </label>
                <input
                  id="sandbox-step-scrubber"
                  type="range"
                  min={0}
                  max={Math.max(0, hnswResult.steps.length - 1)}
                  value={clampedStepIdx}
                  onChange={(e) => {
                    setActiveStep(Number(e.target.value));
                    setStepAnimProgress(1);
                  }}
                  className="vdb-range h-1.5 w-full"
                />
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Calm Guided Story Narrator OR Full Sandbox Control Deck */}
        <div
          className={`vdb-narrator flex flex-col border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] lg:border-l lg:border-t-0 ${
            theaterMode ? 'lg:overflow-y-auto' : ''
          }`}
        >
          {isGuided ? (
            <div className="vdb-lesson">
              <header>
                <span className="font-mono text-[11px] font-medium text-[var(--color-accent-text)]">
                  {chapter.badge}
                </span>
                <h3 className="mt-1 font-semibold text-[var(--color-text)]">{chapter.title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-[var(--color-text-muted)]">{chapter.summary}</p>
              </header>
              <div className="vdb-question">
                <span className="vdb-caption text-[var(--color-domain-5)]">Active question</span>
                <div className="mt-1 text-xs font-medium text-[var(--color-text)]">{activeQuery.text}</div>
              </div>
              <div className="vdb-prompt">
                {chapterId === 5 || chapterId === 6 ? (
                  <>
                    <label className="flex items-center justify-between text-xs font-semibold">
                      {chapterId === 5 ? 'Search breadth (efSearch)' : 'Zones to open (nprobe)'}
                      <span className="font-mono text-[var(--color-accent-text)]">
                        {chapterId === 5 ? efSearch : nprobe + ' of ' + ivf.nlist}
                      </span>
                      <input
                        type="range" min={1} step={1}
                        id={chapterId === 5 ? 'guided-efsearch' : 'guided-nprobe'}
                        max={chapterId === 5 ? 28 : ivf.nlist}
                        value={chapterId === 5 ? efSearch : nprobe}
                        onChange={(e) => {
                          if (chapterId === 5) {
                            scrubbed.current = true;
                            setEfSearch(e.target.valueAsNumber);
                            setActiveStep(999);
                            setStepAnimProgress(1);
                          } else {
                            setNprobe(e.target.valueAsNumber);
                          }
                        }}
                        className="vdb-range h-5 w-full"
                      />
                    </label>
                    {roman && (
                      <button
                        type="button"
                        className="cursor-pointer text-left text-xs font-medium text-[var(--color-accent-text)] underline underline-offset-2"
                        onClick={() => {
                          setCorpusSize(120);
                          setActiveQuery(roman);
                          if (chapterId === 5) {
                            setEfSearch(1);
                            setReplayNonce((n) => n + 1);
                          } else setNprobe(1);
                        }}
                      >
                        {chapterId === 5 ? 'Try tricky query at efSearch=1' : 'Load Roman Harbors (120 articles, 1 zone)'}
                      </button>
                    )}
                  </>
                ) : (
                  <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">{chapter.watchFor}</p>
                )}
              </div>
              {/* One place for evidence. A running trace yields to the ranked results. */}
              <div className="vdb-evidence">
                {chapterId === 0 ? (
                  <TopicPrediction
                    key={activeQuery.id + corpusSize}
                    nearest={docs[flatResult.matches[0].docId]}
                    light={isLight}
                  />
                ) : chapterId === 2 ? (
                  <div className="grid gap-3">
                    <span className="vdb-caption">Articles on each floor</span>
                    {[2, 1, 0].map((layer) => (
                      <div key={layer}>
                        <div className="mb-1 flex justify-between text-xs">
                          <span>Floor {layer} · {['Local streets', 'Regional links', 'Express links'][layer]}</span>
                          <strong className="font-mono">{hnsw.layerNodes[layer].length}</strong>
                        </div>
                        <div className="h-2 overflow-hidden rounded bg-[var(--color-border)]">
                          <div className="h-full rounded bg-[var(--color-accent)]" style={{width: (100 * hnsw.layerNodes[layer].length / docs.length) + '%'}} />
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (chapterId === 1 || chapterId >= 5) && isTraceComplete ? (
                  <div>
                    <div className="flex items-center justify-between gap-1">
                      <span className="vdb-caption text-[var(--color-domain-4)]">Top-5 Matching Articles Found</span>
                      <span className="font-mono text-[10px] text-[var(--color-text-muted)]">{Math.round(accuracyPct / 20)}/5 exact</span>
                    </div>
                    <ol className="mt-1" role="list" aria-label="Top 5 matching articles">
                      {activeMatches.map((match, i) => {
                        const exact = match.isTrueTopK;
                        return (
                          <li key={match.docId} className="flex items-center gap-2 border-t border-[var(--color-border-subtle)] py-1 text-[11px] leading-snug">
                            <span className="font-mono text-[var(--color-text-muted)]">{i+1}</span>
                            <span className="min-w-0 flex-1">{docs[match.docId].title}</span>
                            <span className="font-mono text-[var(--color-text-muted)]">{Math.round(match.similarity * 100)}%</span>
                            <span className={exact ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
                              <span aria-hidden="true">{exact ? '✓' : '×'}</span>
                              <span className="sr-only">{exact ? 'In the exact top five' : 'Outside the exact top five'}</span>
                            </span>
                          </li>
                        );
                      })}
                    </ol>
                    <p className="mt-1 text-[11px] leading-snug text-[var(--color-text-muted)]">
                      {chapterId === 6 && ivfResult.boundaryMissIds.length > 0
                        ? 'Missed ' + ivfResult.boundaryMissIds.length + ' outside the open zones. Try one more zone.'
                        : 'Percentages show similarity. A tick marks an exact top-five result.'}
                    </p>
                  </div>
                ) : chapterId === 1 ? (
                  <div>
                    <span className="vdb-caption">Checking every article</span>
                    <div className="my-3 font-mono text-xl tabular-nums">{articlesChecked} / {docs.length}</div>
                    <progress aria-label="Articles checked" className="w-full accent-[var(--color-accent)]" max={docs.length} value={articlesChecked}/>
                  </div>
                ) : (
                  <div>
                    <span className="vdb-caption text-[var(--color-accent-text)]">Live search trace</span>
                    <ol role="list" className="mt-1">
                      {playByPlaySteps.map((st) => (
                        <li key={st.index} className="border-t border-[var(--color-border-subtle)] py-2 text-[11px] leading-snug text-[var(--color-text-muted)] last:font-semibold last:text-[var(--color-text)]">
                          {describeStepPlainly(st, docs)}
                        </li>
                      ))}
                    </ol>
                  </div>
                )}
              </div>
              {/* Bottom Prominent Navigation Buttons */}
              <div className="vdb-next flex items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-2.5">
                <button
                  type="button"
                  disabled={chapterId === 0}
                  onClick={() => goToChapter(chapterId - 1)}
                  className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  ← Back
                </button>

                {chapterId < GUIDED_CHAPTERS.length - 1 ? (
                  <button
                    type="button"
                    onClick={() => goToChapter(chapterId + 1)}
                    className="min-h-[36px] flex-1 cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-[var(--color-bg)] transition-colors hover:bg-[var(--color-accent-hover)]"
                  >
                    {GUIDED_CHAPTERS[chapterId + 1].pill} →
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => enterSandbox('hnsw')}
                    className="min-h-[36px] flex-1 cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-domain-4)] px-4 py-1.5 text-xs font-semibold text-[var(--color-bg)] transition-opacity hover:opacity-90"
                  >
                    Open Sandbox →
                  </button>
                )}
              </div>
            </div>
          ) : (
            /* ── FREE 3D SANDBOX PANEL (ALL POWER CONTROLS UNLOCKED!) ── */
            <>
              <button
                type="button"
                onClick={() => setControlsOpenMobile((v) => !v)}
                aria-expanded={controlsOpenMobile}
                className="flex min-h-[42px] w-full cursor-pointer items-center justify-between border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2 text-xs font-semibold text-[var(--color-text)] lg:hidden"
              >
                <span>Sandbox Queries, Parameters &amp; Top-5 Results</span>
                <span aria-hidden="true">{controlsOpenMobile ? '▴' : '▾'}</span>
              </button>

              <div className={`${controlsOpenMobile ? 'flex' : 'hidden'} flex-1 flex-col divide-y divide-[var(--color-border-subtle)] lg:flex`}>
                {/* 1. Query Selector */}
                <div className="p-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
                      Choose a question · synthetic vectors
                    </span>
                    <button
                      type="button"
                      onClick={handleRandomQuery}
                      className="cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 text-[10px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
                    >
                      + Random Query
                    </button>
                  </div>
                  <div className="mt-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-2 text-xs font-medium text-[var(--color-text)]">
                    &ldquo;{activeQuery.text}&rdquo;
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="Preset semantic queries">
                    {presetQueries.map((q) => {
                      const selected = activeQuery.id === q.id;
                      return (
                        <button
                          key={q.id}
                          type="button"
                          aria-pressed={selected}
                          onClick={() => handleQuerySelect(q)}
                          className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                            selected
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                              : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                          }`}
                        >
                          {q.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* 2. Plain-English Labeled Index Controls */}
                <div className="p-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
                      Tune Index Knobs
                    </span>
                    <div className="inline-flex rounded border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-[10px]" role="group" aria-label="Library size">
                      {([120, 240] as const).map((sz) => (
                        <button
                          key={sz}
                          type="button"
                          aria-pressed={corpusSize === sz}
                          onClick={() => setCorpusSize(sz)}
                          className={`cursor-pointer rounded px-2 py-0.5 font-mono font-semibold ${
                            corpusSize === sz
                              ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                              : 'text-[var(--color-text-muted)]'
                          }`}
                        >
                          {sz} docs
                        </button>
                      ))}
                    </div>
                  </div>

                  {sandboxMode === 'hnsw' && (
                    <div className="mt-3 flex flex-col gap-3">
                      <div>
                        <div className="flex justify-between text-xs">
                          <label htmlFor="slider-efsearch" className="font-medium text-[var(--color-text)]">
                            Search Thoroughness (<code className="font-mono text-[var(--color-accent-text)]">efSearch</code>)
                          </label>
                          <span className="font-mono text-xs font-bold text-[var(--color-text)]">{efSearch}</span>
                        </div>
                        <input
                          id="slider-efsearch"
                          type="range"
                          min={1}
                          max={36}
                          step={1}
                          value={efSearch}
                          onChange={(e) => {
                            setEfSearch(Number(e.target.value));
                            setActiveStep(999);
                            setStepAnimProgress(1);
                          }}
                          className="vdb-range mt-1 w-full"
                        />
                      </div>

                      <div className="grid grid-cols-2 gap-3">
                        <div>
                          <div className="flex justify-between text-[11px]">
                            <label htmlFor="slider-m" className="text-[var(--color-text-muted)]">
                              Links/Node (<code className="font-mono">M</code>)
                            </label>
                            <span className="font-mono font-bold text-[var(--color-text)]">{M}</span>
                          </div>
                          <input
                            id="slider-m"
                            type="range"
                            min={3}
                            max={10}
                            step={1}
                            value={M}
                            onChange={(e) => {
                              setM(Number(e.target.value));
                              setActiveStep(999);
                            }}
                            className="vdb-range mt-1 w-full"
                          />
                        </div>
                        <div>
                          <div className="flex justify-between text-[11px]">
                            <label htmlFor="slider-efc" className="text-[var(--color-text-muted)]">
                              Build Quality (<code className="font-mono">efConst</code>)
                            </label>
                            <span className="font-mono font-bold text-[var(--color-text)]">{efConstruction}</span>
                          </div>
                          <input
                            id="slider-efc"
                            type="range"
                            min={10}
                            max={48}
                            step={2}
                            value={efConstruction}
                            onChange={(e) => {
                              setEfConstruction(Number(e.target.value));
                              setActiveStep(999);
                            }}
                            className="vdb-range mt-1 w-full"
                          />
                        </div>
                      </div>

                      <div className="flex items-center justify-between text-[11px] text-[var(--color-text-subtle)]">
                        <span>
                          Floors: F2={hnsw.layerNodes[2].length} · F1={hnsw.layerNodes[1].length} · F0={hnsw.layerNodes[0].length}
                        </span>
                        <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-[var(--color-text-muted)]">
                          <input
                            type="checkbox"
                            checked={showAllEdges}
                            onChange={(e) => setShowAllEdges(e.target.checked)}
                            className="accent-[var(--color-accent)]"
                          />
                          <span>Floor 0 roads</span>
                        </label>
                      </div>
                    </div>
                  )}

                  {sandboxMode === 'ivf' && (
                    <div className="mt-3 flex flex-col gap-2.5">
                      <div>
                        <div className="flex justify-between text-xs">
                          <label htmlFor="slider-nprobe" className="font-medium text-[var(--color-text)]">
                            Zones to Open (<code className="font-mono text-[var(--color-domain-3)]">nprobe</code>)
                          </label>
                          <span className="font-mono text-xs font-bold text-[var(--color-text)]">
                            {nprobe} / {ivf.nlist}
                          </span>
                        </div>
                        <input
                          id="slider-nprobe"
                          type="range"
                          min={1}
                          max={Math.min(8, ivf.nlist)}
                          step={1}
                          value={nprobe}
                          onChange={(e) => setNprobe(Number(e.target.value))}
                          className="vdb-range mt-1 w-full"
                        />
                      </div>
                      <div className="text-[11px] leading-relaxed text-[var(--color-text-muted)]">
                        Checked <strong>{ivfResult.centroidChecks}</strong> zone centers +{' '}
                        <strong>{ivfResult.docChecks}</strong> articles inside opened zones.
                        {ivfResult.boundaryMissIds.length > 0 ? (
                          <span className="ml-1 font-semibold text-[var(--color-domain-6)]">
                            Missed {ivfResult.boundaryMissIds.length} true match(es) across a zone border (coral)!
                          </span>
                        ) : (
                          <span className="ml-1 text-[var(--color-domain-4)]">
                            All Top-5 matches captured!
                          </span>
                        )}
                      </div>
                    </div>
                  )}

                  {sandboxMode === 'flat' && (
                    <div className="mt-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
                      Flat Scan checks every single one of the <strong>{docs.length}</strong> articles. Zero index knobs, guaranteed <strong>100% recall</strong> against exact search, but slows down linearly as your library grows.
                    </div>
                  )}
                </div>

                {/* 3. Live Top-5 Retrieved Documents */}
                <div className="flex-1 p-4">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
                      Top-5 Closest Articles
                    </span>
                    <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                      Similarity
                    </span>
                  </div>
                  <div className="mt-2.5 flex flex-col gap-1.5" role="list" aria-label="Top 5 retrieved documents">
                    {activeMatches.map((m, idx) => {
                      const doc = docs[m.docId];
                      const cMeta = CLUSTERS[doc.clusterId];
                      return (
                        <div
                          key={`${doc.id}-${idx}`}
                          role="listitem"
                          className="flex items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-1.5 text-xs"
                        >
                          <div className="flex min-w-0 items-center gap-2">
                            <span className="font-mono text-[10px] font-bold text-[var(--color-domain-4)]">
                              #{idx + 1}
                            </span>
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ background: isLight ? cMeta.lightColor : cMeta.darkColor }}
                              aria-hidden="true"
                            />
                            <span className="truncate font-medium text-[var(--color-text)]" title={doc.title}>
                              {doc.title}
                            </span>
                          </div>
                          <span className="shrink-0 font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                            {Math.round(m.similarity * 100)}%
                          </span>
                        </div>
                      );
                    })}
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
