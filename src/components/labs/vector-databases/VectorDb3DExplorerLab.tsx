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

interface TourStage {
  readonly id: number;
  readonly shortTitle: string;
  readonly title: string;
  readonly mode: IndexVisualMode;
  readonly narration: string;
  readonly tip: string;
}

const TOUR_STAGES: readonly TourStage[] = [
  {
    id: 0,
    shortTitle: '1. Embedding',
    title: 'Stage 1: Query Enters 3D Semantic Space',
    mode: 'hnsw',
    narration:
      'Your question is embedded into a vector coordinate (the glowing beacon). Similar topics cluster naturally on Layer 0, while HNSW stacks sparse express floors overhead.',
    tip: 'Drag to orbit, scroll to zoom, or hover any sphere to inspect its real cosine similarity.',
  },
  {
    id: 1,
    shortTitle: '2. Brute-Force',
    title: 'Stage 2: The Brute-Force Wall (O(N))',
    mode: 'flat',
    narration:
      'Exact Flat Scan checks cosine distance against EVERY vector on Layer 0. Recall is guaranteed 100%, yet work scales linearly: at 10M vectors, every single query stalls.',
    tip: 'Watch the coral scan ring sweep across every document in the database.',
  },
  {
    id: 2,
    shortTitle: '3. Layer 2 Hop',
    title: 'Stage 3: Layer 2 Express Highway',
    mode: 'hnsw',
    narration:
      'HNSW starts at the sparse Layer 2 hub network. Each long-range greedy hop leaps clear across semantic space in just 1 to 3 comparisons, like flying airport to airport.',
    tip: 'Notice how few nodes live on Layer 2: long bridges skip entire unrelated clusters.',
  },
  {
    id: 3,
    shortTitle: '4. L1 Descent',
    title: 'Stage 4: Vertical Drop to Layer 1',
    mode: 'hnsw',
    narration:
      'Once no Layer 2 neighbor gets closer, HNSW drops vertically down the cyan elevator beam onto Layer 1. Medium-range regional links zero in on the target neighborhood.',
    tip: 'The same document exists on multiple floors, acting as an elevator between zoom levels.',
  },
  {
    id: 4,
    shortTitle: '5. Beam Search',
    title: 'Stage 5: Layer 0 Beam Search (efSearch)',
    mode: 'hnsw',
    narration:
      'On dense Layer 0, HNSW widens from greedy hopping into a dynamic beam of size efSearch. It evaluates local neighbors, locks onto the emerald Top-5 winners, and stops early.',
    tip: 'Drag the efSearch slider below from 1 to 32 and watch distance checks vs. Recall@5 update live.',
  },
  {
    id: 5,
    shortTitle: '6. IVF & Trade-offs',
    title: 'Stage 6: IVF Voronoi Cell Pruning',
    mode: 'ivf',
    narration:
      'Instead of graphs, IVF partitions space with K-Means centroids and scans only the closest nprobe Voronoi cells. Try the "Ancient Roman Harbors" query at nprobe=1 to catch a coral-red boundary miss!',
    tip: 'Switch freely between HNSW, Flat Scan, and IVF, or click any sphere to fire a new query.',
  },
];

function getCameraForStage(stageId: number, query: PresetQuery): CameraTargetSpec {
  switch (stageId) {
    case 0:
      return { pos: [13.6, 10.2, 15.2], target: [0, 1.3, 0] };
    case 1:
      return { pos: [0.6, 14.2, 12.4], target: [0, -1.3, 0.2] };
    case 2:
      return { pos: [10.4, 8.9, 11.2], target: [0, 4.1, 0] };
    case 3:
      return {
        pos: [11.6, 4.7, 10.4],
        target: [query.x * 0.4, 1.65, query.z * 0.4],
      };
    case 4:
      return {
        pos: [query.x + 6.4, 4.1, query.z + 7.2],
        target: [query.x * 0.85, -1.1, query.z * 0.85],
      };
    case 5:
      return { pos: [1.1, 13.8, 11.8], target: [0, -1.3, 0.2] };
    default:
      return { pos: [13.2, 10.6, 15.2], target: [0, 1.35, 0] };
  }
}

function detectWebGLSupport(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    return Boolean(gl);
  } catch {
    return false;
  }
}

export function VectorDb3DExplorerLab() {
  const stageWrapperRef = useRef<HTMLDivElement | null>(null);
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const labelOverlayRef = useRef<HTMLDivElement | null>(null);
  const toolbarRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<HnswThreeScene | null>(null);
  const labelNodesRef = useRef<Map<string, HTMLDivElement>>(new Map());

  // Core algorithm & interactive parameters
  const [corpusSize, setCorpusSize] = useState<120 | 240>(120);
  const [M, setM] = useState(4);
  const [efConstruction, setEfConstruction] = useState(20);
  const [efSearch, setEfSearch] = useState(12);
  const [nprobe, setNprobe] = useState(2);
  const [showAllEdges, setShowAllEdges] = useState(true);

  // Navigation & visual mode
  const [mode, setMode] = useState<IndexVisualMode>('hnsw');
  const [tourStage, setTourStage] = useState<number>(0);
  const [tourAutoPlaying, setTourAutoPlaying] = useState(false);
  const [paused, setPaused] = useState(false);
  const [activeStep, setActiveStep] = useState<number>(999);
  const [flatProgress, setFlatProgress] = useState<number>(1);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [theaterFallback, setTheaterFallback] = useState(false);
  const [controlsOpenMobile, setControlsOpenMobile] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');

  // Query state
  const presetQueries = useMemo(() => buildPresetQueries(), []);
  const [activeQuery, setActiveQuery] = useState<PresetQuery>(() => presetQueries[0]);
  const [randomSeedCounter, setRandomSeedCounter] = useState(1);

  // Theme, WebGL & Reduced Motion detection
  const [isLight, setIsLight] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [webglReady, setWebglReady] = useState(false);
  const [webglFailed, setWebglFailed] = useState(false);
  const [hoverInfo, setHoverInfo] = useState<HoverPayload | null>(null);

  // Build deterministic corpus, HNSW index, and IVF index live
  const docs = useMemo(() => buildCorpus(corpusSize), [corpusSize]);
  const hnsw = useMemo(
    () => buildHnswIndex(docs, { M, efConstruction }),
    [docs, M, efConstruction],
  );
  const ivf = useMemo(() => buildIvfIndex(docs, corpusSize === 240 ? 16 : 12), [docs, corpusSize]);

  // Compute live search traces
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

  // Map tour stages onto exact HNSW step boundaries
  const stageToStepIndex = useCallback(
    (stageId: number): number => {
      const steps = hnswResult.steps;
      if (stageId === 0) return 0;
      if (stageId === 2) {
        // Last step on Layer 2 before dropping to Layer 1
        let idx = 0;
        for (let i = 0; i < steps.length; i++) {
          if (steps[i].layer === 2) idx = i;
        }
        return idx;
      }
      if (stageId === 3) {
        // Last step on Layer 1 (or right after descent to Layer 1)
        let idx = Math.min(2, steps.length - 1);
        for (let i = 0; i < steps.length; i++) {
          if (steps[i].layer === 1) idx = i;
        }
        return idx;
      }
      return steps.length - 1;
    },
    [hnswResult],
  );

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

    const init = () => {
      const items = getItems();
      items.forEach((b, idx) => {
        b.tabIndex = idx === 0 ? 0 : -1;
      });
    };
    init();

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
  }, []);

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
      const clampedX =
        lbl.tone === 'layer'
          ? Math.max(54, Math.min(overlay.clientWidth - 54, Math.round(lbl.x)))
          : Math.round(lbl.x);
      el.style.transform = `translate3d(${clampedX}px, ${Math.round(lbl.y)}px, 0) translate(-50%, -50%)`;

      if (lbl.tone === 'layer') {
        el.className =
          'rounded border border-[var(--color-border)] bg-[var(--color-bg)]/85 px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-wider text-[var(--color-text-muted)] backdrop-blur-xs whitespace-nowrap';
        el.textContent = lbl.text;
      } else if (lbl.tone === 'cluster') {
        el.className =
          'rounded-full bg-[var(--color-bg)]/75 px-2 py-0.5 text-[10px] font-semibold tracking-wide whitespace-nowrap border border-[var(--color-border-subtle)]';
        el.style.color = lbl.accent ?? 'var(--color-text-muted)';
        el.textContent = lbl.text;
      } else if (lbl.tone === 'query') {
        el.className =
          'rounded-full bg-[#d4904a] px-2 py-0.5 font-mono text-[9px] font-bold tracking-wider text-[#1a1614] shadow-sm whitespace-nowrap';
        el.textContent = lbl.text;
      } else if (lbl.tone === 'entry') {
        el.className =
          'rounded-full border border-[#d4904a]/70 bg-[var(--color-bg)]/90 px-2 py-0.5 font-mono text-[9px] font-bold tracking-wider text-[#d4904a] whitespace-nowrap';
        el.textContent = lbl.text;
      } else if (lbl.tone === 'winner') {
        el.className =
          'rounded-full bg-[#4aaa80] px-1.5 py-0.5 font-mono text-[9px] font-bold text-[#14110f] shadow-sm whitespace-nowrap';
        el.textContent = lbl.subtext ? `${lbl.text} ${lbl.subtext}` : lbl.text;
      }
    }

    // Remove stale label nodes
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
    setTourAutoPlaying(false);
    setActiveStep(999);
    setStatusMessage(`Fired live query near ${doc.title}`);
  }, []);

  // Dynamically load Three.js WebGL scene on client only
  useEffect(() => {
    if (!detectWebGLSupport()) {
      setWebglFailed(true);
      return;
    }

    let cancelled = false;
    let instance: HnswThreeScene | null = null;

    import('./HnswThreeScene')
      .then(({ HnswThreeScene: SceneClass }) => {
        if (cancelled || !canvasHostRef.current) return;
        try {
          instance = new SceneClass(
            canvasHostRef.current,
            {
              mode,
              hnsw,
              ivf,
              query: activeQuery,
              hnswResult,
              flatResult,
              ivfResult,
              activeStep,
              flatProgress,
              showAllEdges,
              isLight,
              reducedMotion,
              paused,
            },
            {
              onHoverChange: (payload) => setHoverInfo(payload),
              onNodeClick: handleNodeClick,
              onProjectLabels: updateProjectedLabels,
              onContextLost: () => setWebglFailed(true),
            },
          );
          sceneRef.current = instance;
          setWebglReady(true);
        } catch {
          setWebglFailed(true);
        }
      })
      .catch(() => {
        if (!cancelled) setWebglFailed(true);
      });

    return () => {
      cancelled = true;
      if (instance) {
        instance.destroy();
        sceneRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Push reactive state updates into the live Three.js scene
  useEffect(() => {
    if (!sceneRef.current) return;
    sceneRef.current.updateState({
      mode,
      hnsw,
      ivf,
      query: activeQuery,
      hnswResult,
      flatResult,
      ivfResult,
      activeStep,
      flatProgress,
      showAllEdges,
      isLight,
      reducedMotion,
      paused,
    });
  }, [
    mode,
    hnsw,
    ivf,
    activeQuery,
    hnswResult,
    flatResult,
    ivfResult,
    activeStep,
    flatProgress,
    showAllEdges,
    isLight,
    reducedMotion,
    paused,
  ]);

  // Animate Flat Scan radial wave smoothly when entering Flat mode
  useEffect(() => {
    if (mode !== 'flat') {
      setFlatProgress(1);
      return;
    }
    if (reducedMotion || paused) {
      setFlatProgress(1);
      return;
    }
    setFlatProgress(0.04);
    let frame = 0;
    const start = performance.now();
    const duration = 1250;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      setFlatProgress(t);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [mode, activeQuery, reducedMotion, paused]);

  // Apply a guided tour stage cleanly
  const goToTourStage = useCallback(
    (stageId: number) => {
      const clamped = Math.max(0, Math.min(TOUR_STAGES.length - 1, stageId));
      const spec = TOUR_STAGES[clamped];
      setTourStage(clamped);
      setMode(spec.mode);
      if (spec.mode === 'hnsw') {
        setActiveStep(stageToStepIndex(clamped));
      }
      if (sceneRef.current) {
        sceneRef.current.flyToCamera(getCameraForStage(clamped, activeQuery));
      }
      setStatusMessage(`${spec.title}`);
    },
    [activeQuery, stageToStepIndex],
  );

  // Auto-play tour interval (respects pause & reduced motion)
  useEffect(() => {
    if (!tourAutoPlaying || paused) return;
    const timer = window.setInterval(() => {
      setTourStage((prev) => {
        const next = (prev + 1) % TOUR_STAGES.length;
        const spec = TOUR_STAGES[next];
        setMode(spec.mode);
        if (spec.mode === 'hnsw') {
          setActiveStep(stageToStepIndex(next));
        }
        if (sceneRef.current) {
          sceneRef.current.flyToCamera(getCameraForStage(next, activeQuery));
        }
        return next;
      });
    }, 4600);
    return () => window.clearInterval(timer);
  }, [tourAutoPlaying, paused, activeQuery, stageToStepIndex]);

  // Sync Escape key exit and body scroll lock for full-viewport 3D theater mode
  useEffect(() => {
    if (!theaterFallback) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setTheaterFallback(false);
        setIsFullscreen(false);
        setStatusMessage('Exited fullscreen 3D explorer');
        window.setTimeout(() => sceneRef.current?.handleResize(), 60);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [theaterFallback]);

  const toggleFullscreen = () => {
    const next = !theaterFallback;
    setTheaterFallback(next);
    setIsFullscreen(next);
    setStatusMessage(
      next ? 'Entered fullscreen 3D explorer' : 'Exited fullscreen 3D explorer',
    );
    window.setTimeout(() => sceneRef.current?.handleResize(), 60);
  };

  const handleModeSwitch = (nextMode: IndexVisualMode) => {
    setTourAutoPlaying(false);
    setMode(nextMode);
    if (nextMode === 'hnsw') {
      setActiveStep(hnswResult.steps.length - 1);
      sceneRef.current?.flyToCamera({ pos: [13.2, 10.6, 15.2], target: [0, 1.35, 0] });
    } else if (nextMode === 'flat') {
      sceneRef.current?.flyToCamera({ pos: [0.6, 14.2, 12.4], target: [0, -1.3, 0.2] });
    } else {
      sceneRef.current?.flyToCamera({ pos: [1.1, 13.8, 11.8], target: [0, -1.3, 0.2] });
    }
    setStatusMessage(`Switched 3D explorer to ${nextMode.toUpperCase()} index mode`);
  };

  const handleQuerySelect = (q: PresetQuery) => {
    setActiveQuery(q);
    setTourAutoPlaying(false);
    setActiveStep(999);
    setStatusMessage(`Running query: ${q.label}`);
  };

  const handleRandomQuery = () => {
    const nextSeed = randomSeedCounter + 1;
    setRandomSeedCounter(nextSeed);
    const q = buildRandomQuery(nextSeed * 1337 + 91);
    handleQuerySelect(q);
  };

  // Current telemetry numbers
  const clampedStepIdx = Math.max(0, Math.min(activeStep, hnswResult.steps.length - 1));
  const currentHnswStep = hnswResult.steps[clampedStepIdx];
  const isTraceComplete =
    mode === 'ivf' ||
    (mode === 'flat' && flatProgress >= 0.99) ||
    (mode === 'hnsw' && clampedStepIdx >= hnswResult.steps.length - 1);
  const currentChecks =
    mode === 'hnsw'
      ? currentHnswStep?.cumulativeDistChecks ?? hnswResult.distanceChecks
      : mode === 'flat'
        ? Math.round(flatResult.distanceChecks * flatProgress)
        : ivfResult.distanceChecks;
  const currentRecall =
    mode === 'hnsw'
      ? hnswResult.recallAtK
      : mode === 'flat'
        ? 100
        : ivfResult.recallAtK;
  const speedup = isTraceComplete
    ? `${(docs.length / Math.max(1, currentChecks)).toFixed(1)}x`
    : 'Tracing';
  const activeMatches =
    mode === 'hnsw'
      ? hnswResult.matches
      : mode === 'flat'
        ? flatResult.matches
        : ivfResult.matches;

  const isExpanded = isFullscreen || theaterFallback;
  const activeTourObj = TOUR_STAGES[tourStage];

  return (
    <div
      ref={stageWrapperRef}
      className={`flex flex-col overflow-hidden border border-[var(--color-border)] bg-[var(--color-bg-subtle)] ${
        isExpanded
          ? 'fixed inset-0 z-[100] m-0 h-[100dvh] w-screen rounded-none border-0'
          : 'my-8 rounded-[var(--radius-xl)] shadow-lg'
      }`}
    >
      {/* Top Accessible Toolbar (mode switch, tour playback, fullscreen) */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-7)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive 3D Explorer: HNSW, Brute-Force &amp; IVF
          </span>
          <span className="hidden rounded-full border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-accent-text)] sm:inline-block">
            Live WebGL Engine
          </span>
        </div>

        <div
          ref={toolbarRef}
          role="toolbar"
          {...({ focusgroup: 'toolbar wrap' } as Record<string, string>)}
          aria-label="3D Vector Search Explorer controls"
          className="vdb-toolbar flex flex-wrap items-center gap-1.5"
        >
          <div role="group" aria-label="Index algorithm mode" className="inline-flex items-center gap-1">
            {(
              [
                { id: 'hnsw', label: 'HNSW 3-Layer' },
                { id: 'flat', label: 'Flat Scan' },
                { id: 'ivf', label: 'IVF Voronoi' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                aria-pressed={mode === opt.id}
                onClick={() => handleModeSwitch(opt.id)}
                className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {opt.label}
              </button>
            ))}
          </div>

          <span role="separator" aria-orientation="vertical" />

          <div role="group" aria-label="Playback and view actions" className="inline-flex items-center gap-1">
            <button
              type="button"
              onClick={() => {
                if (tourAutoPlaying) {
                  setTourAutoPlaying(false);
                  setStatusMessage('Paused guided camera tour');
                } else {
                  setPaused(false);
                  setTourAutoPlaying(true);
                  goToTourStage(tourStage === TOUR_STAGES.length - 1 ? 0 : tourStage);
                }
              }}
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {tourAutoPlaying ? 'Pause Tour' : 'Play Tour'}
            </button>

            <button
              type="button"
              onClick={() => {
                setPaused((p) => {
                  const next = !p;
                  if (next) setTourAutoPlaying(false);
                  setStatusMessage(next ? 'Paused 3D motion' : 'Resumed 3D motion');
                  return next;
                });
              }}
              title={paused ? 'Resume idle animation' : 'Pause idle animation'}
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-1 text-[11px] font-medium text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {paused ? 'Resume' : 'Pause'}
            </button>

            <button
              type="button"
              onClick={() => {
                sceneRef.current?.flyToCamera({ pos: [13.2, 10.6, 15.2], target: [0, 1.35, 0] });
                setStatusMessage('Reset 3D camera angle');
              }}
              title="Reset camera perspective"
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-1 text-[11px] font-medium text-[var(--color-text-muted)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              Reset View
            </button>

            <button
              type="button"
              onClick={toggleFullscreen}
              title={isExpanded ? 'Exit Fullscreen 3D Explorer' : 'Open Fullscreen 3D Explorer'}
              className="cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {isExpanded ? 'Exit Fullscreen' : 'Fullscreen 3D'}
            </button>
          </div>
        </div>
      </div>

      {/* Screen-reader live region outside toolbar */}
      <p role="status" className="sr-only">
        {statusMessage}
      </p>

      {/* Guided 6-Stage Camera Story Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2">
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Guided 3D story chapters">
          {TOUR_STAGES.map((st) => {
            const active = tourStage === st.id && mode === st.mode;
            return (
              <button
                key={st.id}
                type="button"
                aria-pressed={active}
                onClick={() => {
                  setTourAutoPlaying(false);
                  goToTourStage(st.id);
                }}
                className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {st.shortTitle}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setTourAutoPlaying(false);
              goToTourStage((tourStage - 1 + TOUR_STAGES.length) % TOUR_STAGES.length);
            }}
            className="min-h-[28px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
          >
            ← Prev
          </button>
          <button
            type="button"
            onClick={() => {
              setTourAutoPlaying(false);
              goToTourStage((tourStage + 1) % TOUR_STAGES.length);
            }}
            className="min-h-[28px] cursor-pointer rounded border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-2.5 py-0.5 text-[11px] font-semibold text-[var(--color-accent-text)] hover:bg-[var(--color-accent)] hover:text-white"
          >
            Next Stage →
          </button>
        </div>
      </div>

      {/* Main Split Stage: 3D WebGL Canvas + Right Inspector & Live Telemetry */}
      <div
        className={`grid grid-cols-1 lg:grid-cols-12 ${
          isExpanded ? 'min-h-0 flex-1' : ''
        }`}
      >
        {/* 3D Viewport Column (unobstructed 3D canvas + sleek docked narration footer) */}
        <div
          className={`flex flex-col bg-[var(--color-bg)] lg:col-span-8 ${
            isExpanded ? 'min-h-0 flex-1 lg:h-full' : ''
          }`}
        >
          <div
            className={`relative overflow-hidden bg-[var(--color-bg)] ${
              isExpanded ? 'min-h-[340px] flex-1' : 'h-[360px] sm:h-[470px] lg:h-[530px]'
            }`}
          >
            {webglFailed ? (
              <HnswFallbackSvg
                mode={mode}
                hnsw={hnsw}
                ivf={ivf}
                query={activeQuery}
                hnswResult={hnswResult}
                flatResult={flatResult}
                ivfResult={ivfResult}
                activeStep={activeStep}
                isLight={isLight}
                onSelectDoc={handleNodeClick}
              />
            ) : (
              <>
                <div ref={canvasHostRef} className="h-full w-full" />
                {/* Crisp DOM label projection layer synced at 60fps */}
                <div
                  ref={labelOverlayRef}
                  className="pointer-events-none absolute inset-0 overflow-hidden"
                  aria-hidden="true"
                />
                {!webglReady && (
                  <div className="absolute inset-0 flex items-center justify-center bg-[var(--color-bg)]/90">
                    <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-4 py-2 font-mono text-xs text-[var(--color-text-muted)]">
                      Initializing 3D HNSW WebGL stage...
                    </span>
                  </div>
                )}
              </>
            )}

            {/* Top-Left Live Telemetry HUD */}
            <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap gap-1.5">
              <div className="vdb-hud-card rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)]/88 px-2.5 py-1.5 backdrop-blur-sm">
                <span className="block text-[9px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Distance Checks
                </span>
                <span className="font-mono text-sm font-bold text-[var(--color-text)]">
                  {currentChecks}
                  <span className="text-[11px] font-normal text-[var(--color-text-subtle)]">
                    {' '}/ {docs.length}
                  </span>
                </span>
              </div>

              <div className="vdb-hud-card rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)]/88 px-2.5 py-1.5 backdrop-blur-sm">
                <span className="block text-[9px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Speedup
                </span>
                <span className="font-mono text-sm font-bold text-[var(--color-domain-5)]">
                  {speedup}
                </span>
              </div>

              <div className="vdb-hud-card rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)]/88 px-2.5 py-1.5 backdrop-blur-sm">
                <span className="block text-[9px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Recall@5
                </span>
                <span
                  className={`font-mono text-sm font-bold ${
                    currentRecall >= 100
                      ? 'text-[var(--color-domain-4)]'
                      : currentRecall >= 80
                        ? 'text-[var(--color-domain-5)]'
                        : 'text-[var(--color-domain-6)]'
                  }`}
                >
                  {currentRecall}%
                </span>
              </div>
            </div>

            {/* Hover Node Inspector Card */}
            {hoverInfo && (
              <div
                className="pointer-events-none absolute z-20 w-60 rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-bg-elevated)]/96 p-2.5 text-xs shadow-xl backdrop-blur-md"
                style={{
                  left: `${Math.min(Math.max(12, hoverInfo.screenX + 14), 340)}px`,
                  top: `${Math.max(12, hoverInfo.screenY - 90)}px`,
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
                    Layer {hoverInfo.layer} · deg {hoverInfo.degreeOnLayer}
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
                    cos = {cosineSimilarity(activeQuery.vec, hoverInfo.doc.vec).toFixed(3)}
                  </span>
                  <span className="text-[var(--color-text-subtle)]">Click to query here</span>
                </div>
              </div>
            )}
          </div>

          {/* Docked Stage Narration & Trace Scrubber (never covers 3D nodes on mobile or desktop!) */}
          <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]/75 px-4 py-3">
            <div className="flex items-center justify-between gap-3">
              <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-accent-text)]">
                {activeTourObj.title}
              </span>
              {mode === 'hnsw' && (
                <span className="shrink-0 whitespace-nowrap font-mono text-[10px] text-[var(--color-text-subtle)]">
                  Step {clampedStepIdx + 1} / {hnswResult.steps.length}
                </span>
              )}
            </div>
            <div className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)]">
              {mode === 'hnsw' && activeStep < hnswResult.steps.length - 1
                ? currentHnswStep?.summary
                : activeTourObj.narration}
            </div>
            {mode === 'hnsw' && (
              <div className="mt-2 flex items-center gap-2.5">
                <label htmlFor="hnsw-step-scrubber" className="shrink-0 whitespace-nowrap font-mono text-[10px] text-[var(--color-text-subtle)]">
                  Trace Step
                </label>
                <input
                  id="hnsw-step-scrubber"
                  type="range"
                  min={0}
                  max={Math.max(0, hnswResult.steps.length - 1)}
                  value={clampedStepIdx}
                  onChange={(e) => {
                    setTourAutoPlaying(false);
                    setActiveStep(Number(e.target.value));
                  }}
                  className="vdb-range h-1.5 w-full"
                />
              </div>
            )}
          </div>
        </div>

        {/* Right Side Control & Live Results Panel */}
        <div
          className={`flex flex-col border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] lg:col-span-4 lg:border-l lg:border-t-0 ${
            isExpanded ? 'overflow-y-auto' : ''
          }`}
        >
          {/* Mobile collapsible toggle */}
          <button
            type="button"
            onClick={() => setControlsOpenMobile((v) => !v)}
            aria-expanded={controlsOpenMobile}
            className="flex min-h-[42px] w-full cursor-pointer items-center justify-between border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2 text-xs font-semibold text-[var(--color-text)] lg:hidden"
          >
            <span>Queries, HNSW Parameters &amp; Top-5 Results</span>
            <span aria-hidden="true">{controlsOpenMobile ? '▴' : '▾'}</span>
          </button>

          <div className={`${controlsOpenMobile ? 'flex' : 'hidden'} flex-1 flex-col divide-y divide-[var(--color-border-subtle)] lg:flex`}>
            {/* 1. Query Selector */}
            <div className="p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
                  Fire a Semantic Query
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
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      {q.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 2. Live Index Parameters */}
            <div className="p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
                  Live Index Parameters
                </span>
                <div className="inline-flex rounded border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-[10px]" role="group" aria-label="Corpus size">
                  {([120, 240] as const).map((sz) => (
                    <button
                      key={sz}
                      type="button"
                      aria-pressed={corpusSize === sz}
                      onClick={() => setCorpusSize(sz)}
                      className={`cursor-pointer rounded px-2 py-0.5 font-mono font-semibold ${
                        corpusSize === sz
                          ? 'bg-[var(--color-accent)] text-white'
                          : 'text-[var(--color-text-muted)]'
                      }`}
                    >
                      {sz} docs
                    </button>
                  ))}
                </div>
              </div>

              {mode === 'hnsw' && (
                <div className="mt-3 flex flex-col gap-3">
                  <div>
                    <div className="flex justify-between text-xs">
                      <label htmlFor="slider-efsearch" className="font-medium text-[var(--color-text)]">
                        Beam Width (<code className="font-mono text-[var(--color-accent-text)]">efSearch</code>)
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
                      }}
                      className="vdb-range mt-1 w-full"
                    />
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <div className="flex justify-between text-[11px]">
                        <label htmlFor="slider-m" className="text-[var(--color-text-muted)]">
                          Links (<code className="font-mono">M</code>)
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
                          Build (<code className="font-mono">efConst</code>)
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
                      Graph: L2={hnsw.layerNodes[2].length} · L1={hnsw.layerNodes[1].length} · L0={hnsw.layerNodes[0].length}
                    </span>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-[var(--color-text-muted)]">
                      <input
                        type="checkbox"
                        checked={showAllEdges}
                        onChange={(e) => setShowAllEdges(e.target.checked)}
                        className="accent-[var(--color-accent)]"
                      />
                      <span>L0 mesh</span>
                    </label>
                  </div>
                </div>
              )}

              {mode === 'ivf' && (
                <div className="mt-3 flex flex-col gap-2.5">
                  <div>
                    <div className="flex justify-between text-xs">
                      <label htmlFor="slider-nprobe" className="font-medium text-[var(--color-text)]">
                        Probed Cells (<code className="font-mono text-[var(--color-domain-3)]">nprobe</code>)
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
                    Checked <strong>{ivfResult.centroidChecks}</strong> centroids +{' '}
                    <strong>{ivfResult.docChecks}</strong> vectors inside probed cells.
                    {ivfResult.boundaryMissIds.length > 0 ? (
                      <span className="ml-1 font-semibold text-[#d96b57]">
                        Missed {ivfResult.boundaryMissIds.length} true Top-5 neighbor(s) across a Voronoi border (shown in coral)!
                      </span>
                    ) : (
                      <span className="ml-1 text-[var(--color-domain-4)]">
                        All Top-5 ground-truth neighbors captured!
                      </span>
                    )}
                  </div>
                </div>
              )}

              {mode === 'flat' && (
                <div className="mt-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
                  Brute-force flat scan has zero tuning knobs and zero index memory overhead: it computes exact cosine similarity against all{' '}
                  <strong>{docs.length}</strong> vectors for guaranteed <strong>100% Recall@5</strong>.
                </div>
              )}
            </div>

            {/* 3. Live Top-5 Retrieved Documents */}
            <div className="flex-1 p-4">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
                  Live Top-5 Retrieved Results
                </span>
                <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                  Cosine Sim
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
                        {m.similarity.toFixed(3)}
                      </span>
                    </div>
                  );
                })}
              </div>
              <div className="mt-2.5 text-[11px] text-[var(--color-text-subtle)]">
                Tip: Drag to orbit in 3D, scroll to zoom, or click any sphere to launch a live search from that document.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
