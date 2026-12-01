import { useEffect, useId, useRef, useState } from 'react';
import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from 'react';

type TabKey = 'regression' | 'knn' | 'attention';

const TABS: { key: TabKey; label: string; guideHref: string; guideLabel: string }[] = [
  {
    key: 'regression',
    label: '1. Drag Data',
    guideHref: '/learn/linear-regression/',
    guideLabel: 'Open Linear Regression (5 labs)',
  },
  {
    key: 'knn',
    label: '2. Paint KNN Map',
    guideHref: '/learn/k-nearest-neighbors/',
    guideLabel: 'Open KNN Explorer (4 labs)',
  },
  {
    key: 'attention',
    label: '3. Touch Attention',
    guideHref: '/learn/self-attention/',
    guideLabel: 'Open Self-Attention (4 labs)',
  },
];

// ============================================================
// TAB 1: Direct-Manipulation Linear Regression (Click + Drag!)
// ============================================================
interface RegPoint {
  id: number;
  x: number; // SVG coords inside [34..426]
  y: number; // SVG coords inside [32..192]
}

const INITIAL_REG_POINTS: RegPoint[] = [
  { id: 1, x: 74, y: 162 },
  { id: 2, x: 136, y: 142 },
  { id: 3, x: 196, y: 118 },
  { id: 4, x: 256, y: 104 },
  { id: 5, x: 320, y: 78 },
  { id: 6, x: 382, y: 58 },
];

function clampReg(x: number, y: number) {
  return {
    x: Number(Math.max(36, Math.min(424, x)).toFixed(1)),
    y: Number(Math.max(34, Math.min(194, y)).toFixed(1)),
  };
}

function solveOls(pts: RegPoint[]) {
  const n = pts.length;
  const meanX = pts.reduce((s, p) => s + p.x, 0) / n;
  const meanY = pts.reduce((s, p) => s + p.y, 0) / n;
  let num = 0;
  let den = 0;
  for (const p of pts) {
    const dx = p.x - meanX;
    num += dx * (p.y - meanY);
    den += dx * dx;
  }
  const slope = den > 1 ? num / den : 0;
  const intercept = meanY - slope * meanX;
  const predY = (x: number) => slope * x + intercept;
  const ssTot = pts.reduce((s, p) => s + (p.y - meanY) ** 2, 0);
  const ssRes = pts.reduce((s, p) => s + (p.y - predY(p.x)) ** 2, 0);
  const r2 = ssTot > 1 ? Math.max(0, 1 - ssRes / ssTot) : 1;
  return { slope, intercept, predY, r2 };
}

// ============================================================
// TAB 2: Live Direct-Manipulation KNN Decision Map
// ============================================================
interface KnnPoint {
  id: number;
  x: number; // [24..436]
  y: number; // [28..198]
  cls: 'teal' | 'coral';
}

const INITIAL_KNN_POINTS: KnnPoint[] = [
  { id: 1, x: 76, y: 66, cls: 'teal' },
  { id: 2, x: 124, y: 56, cls: 'teal' },
  { id: 3, x: 94, y: 112, cls: 'teal' },
  { id: 4, x: 148, y: 98, cls: 'teal' },
  { id: 5, x: 112, y: 162, cls: 'teal' },
  { id: 6, x: 314, y: 62, cls: 'coral' },
  { id: 7, x: 374, y: 78, cls: 'coral' },
  { id: 8, x: 306, y: 122, cls: 'coral' },
  { id: 9, x: 368, y: 144, cls: 'coral' },
  { id: 10, x: 266, y: 164, cls: 'coral' },
];

function clampKnn(x: number, y: number) {
  return {
    x: Number(Math.max(24, Math.min(436, x)).toFixed(1)),
    y: Number(Math.max(30, Math.min(198, y)).toFixed(1)),
  };
}

// 18x8 lightweight decision grid covering [16..444] x [24..204]
const KNN_COLS = 18;
const KNN_ROWS = 8;
const CELL_W = Number(((444 - 16) / KNN_COLS).toFixed(1));
const CELL_H = Number(((204 - 24) / KNN_ROWS).toFixed(1));

// ============================================================
// TAB 3: Interactive Token-by-Token Transformer Self-Attention
// ============================================================
const ATTN_TOKENS_BASE = [
  { idx: 0, word: 'The', x: 36 },
  { idx: 1, word: 'robot', x: 84 },
  { idx: 2, word: 'picked', x: 138 },
  { idx: 3, word: 'up', x: 180 },
  { idx: 4, word: 'the', x: 214 },
  { idx: 5, word: 'glass', x: 256 },
  { idx: 6, word: 'because', x: 312 },
  { idx: 7, word: 'it', x: 356 },
  { idx: 8, word: 'was', x: 390 },
  { idx: 9, word: 'fragile', x: 432 },
] as const;

type WeightMap = Record<number, Array<{ to: number; w: number }>>;

const ATTN_FRAGILE: WeightMap = {
  0: [{ to: 1, w: 0.62 }, { to: 2, w: 0.22 }],
  1: [{ to: 2, w: 0.48 }, { to: 0, w: 0.28 }, { to: 5, w: 0.14 }],
  2: [{ to: 1, w: 0.44 }, { to: 5, w: 0.41 }, { to: 3, w: 0.11 }],
  3: [{ to: 2, w: 0.64 }, { to: 5, w: 0.24 }],
  4: [{ to: 5, w: 0.72 }, { to: 2, w: 0.16 }],
  5: [{ to: 9, w: 0.46 }, { to: 2, w: 0.31 }, { to: 7, w: 0.15 }],
  6: [{ to: 2, w: 0.42 }, { to: 9, w: 0.36 }, { to: 7, w: 0.14 }],
  7: [{ to: 5, w: 0.71 }, { to: 9, w: 0.16 }, { to: 1, w: 0.08 }],
  8: [{ to: 7, w: 0.46 }, { to: 9, w: 0.42 }],
  9: [{ to: 5, w: 0.56 }, { to: 7, w: 0.31 }, { to: 1, w: 0.08 }],
};

const ATTN_STRONG: WeightMap = {
  0: [{ to: 1, w: 0.62 }, { to: 2, w: 0.22 }],
  1: [{ to: 9, w: 0.44 }, { to: 2, w: 0.36 }, { to: 7, w: 0.14 }],
  2: [{ to: 1, w: 0.48 }, { to: 5, w: 0.37 }, { to: 3, w: 0.11 }],
  3: [{ to: 2, w: 0.64 }, { to: 5, w: 0.24 }],
  4: [{ to: 5, w: 0.72 }, { to: 2, w: 0.16 }],
  5: [{ to: 2, w: 0.52 }, { to: 4, w: 0.28 }, { to: 1, w: 0.12 }],
  6: [{ to: 2, w: 0.42 }, { to: 9, w: 0.36 }, { to: 1, w: 0.15 }],
  7: [{ to: 1, w: 0.69 }, { to: 9, w: 0.18 }, { to: 5, w: 0.09 }],
  8: [{ to: 7, w: 0.46 }, { to: 9, w: 0.42 }],
  9: [{ to: 1, w: 0.58 }, { to: 7, w: 0.29 }, { to: 2, w: 0.09 }],
};

function clientToSvg(svg: SVGSVGElement, clientX: number, clientY: number) {
  const rect = svg.getBoundingClientRect();
  const x = ((clientX - rect.left) / rect.width) * 460;
  const y = ((clientY - rect.top) / rect.height) * 218;
  return { x, y };
}

export function HeroInteractivePreview() {
  const [activeTab, setActiveTab] = useState<TabKey>('regression');
  const [liveStatus, setLiveStatus] = useState('');

  // --- Tab 1 state ---
  const [regPts, setRegPts] = useState<RegPoint[]>(INITIAL_REG_POINTS);
  const [draggingRegId, setDraggingRegId] = useState<number | null>(null);
  const regSvgRef = useRef<SVGSVGElement | null>(null);
  const nextRegIdRef = useRef(100);

  // --- Tab 2 state ---
  const [knnPts, setKnnPts] = useState<KnnPoint[]>(INITIAL_KNN_POINTS);
  const [star, setStar] = useState<{ x: number; y: number }>({ x: 214, y: 112 });
  const [draggingStar, setDraggingStar] = useState(false);
  const [paintMode, setPaintMode] = useState<'drag' | 'teal' | 'coral'>('drag');
  const knnSvgRef = useRef<SVGSVGElement | null>(null);
  const nextKnnIdRef = useRef(100);

  // --- Tab 3 state ---
  const [ending, setEnding] = useState<'fragile' | 'strong'>('fragile');
  const [queryIdx, setQueryIdx] = useState<number>(7); // "it" selected by default

  const baseId = useId();
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const panelRefs = useRef<Array<HTMLDivElement | null>>([]);

  // Sync tab selection on Find-in-Page beforematch
  useEffect(() => {
    const cleanups: Array<() => void> = [];
    TABS.forEach((tab, idx) => {
      const panel = panelRefs.current[idx];
      if (!panel) return;
      const handler = () => setActiveTab(tab.key);
      panel.addEventListener('beforematch', handler);
      cleanups.push(() => panel.removeEventListener('beforematch', handler));
    });
    return () => cleanups.forEach((fn) => fn());
  }, []);

  const selectByIndex = (idx: number, moveFocus: boolean) => {
    const clamped = (idx + TABS.length) % TABS.length;
    setActiveTab(TABS[clamped].key);
    const btn = tabRefs.current[clamped];
    if (btn) {
      if (moveFocus) btn.focus();
      btn.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
  };

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      selectByIndex(idx + 1, true);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      selectByIndex(idx - 1, true);
    } else if (e.key === 'Home') {
      e.preventDefault();
      selectByIndex(0, true);
    } else if (e.key === 'End') {
      e.preventDefault();
      selectByIndex(TABS.length - 1, true);
    }
  };

  // ================= TAB 1 HANDLERS =================
  const ols = solveOls(regPts);

  const onRegCanvasClick = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    if ((e.target as Element).closest('[data-reg-dot]')) return;
    if (!regSvgRef.current || regPts.length >= 14) return;
    const raw = clientToSvg(regSvgRef.current, e.clientX, e.clientY);
    const pos = clampReg(raw.x, raw.y);
    const id = nextRegIdRef.current++;
    setRegPts((prev) => [...prev, { id, x: pos.x, y: pos.y }]);
    setLiveStatus(`Added data point; R-squared updated.`);
  };

  const onRegDotDown = (e: ReactPointerEvent<SVGCircleElement>, id: number) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDraggingRegId(id);
  };

  const onRegDotMove = (e: ReactPointerEvent<SVGCircleElement>, id: number) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId) || !regSvgRef.current) return;
    const raw = clientToSvg(regSvgRef.current, e.clientX, e.clientY);
    const pos = clampReg(raw.x, raw.y);
    setRegPts((prev) => prev.map((p) => (p.id === id ? { ...p, x: pos.x, y: pos.y } : p)));
  };

  const onRegDotKey = (e: KeyboardEvent<SVGCircleElement>, id: number) => {
    const step = 12;
    let dx = 0;
    let dy = 0;
    if (e.key === 'ArrowLeft') dx = -step;
    else if (e.key === 'ArrowRight') dx = step;
    else if (e.key === 'ArrowUp') dy = -step;
    else if (e.key === 'ArrowDown') dy = step;
    else return;
    e.preventDefault();
    setRegPts((prev) =>
      prev.map((p) => {
        if (p.id !== id) return p;
        const clamped = clampReg(p.x + dx, p.y + dy);
        return { ...p, x: clamped.x, y: clamped.y };
      }),
    );
    setLiveStatus('Moved data point; regression line refit.');
  };

  const addOutlier = () => {
    const id = nextRegIdRef.current++;
    setRegPts((prev) => [...prev.slice(0, 12), { id, x: 392, y: 184 }]);
    setLiveStatus('Added bottom-right outlier pulling the regression line down.');
  };

  // ================= TAB 2 HANDLERS =================
  const k = 3;
  const nearestToStar = [...knnPts]
    .map((p) => ({ ...p, dist: Math.hypot(p.x - star.x, p.y - star.y) }))
    .sort((a, b) => a.dist - b.dist)
    .slice(0, k);
  const tealVotes = nearestToStar.filter((p) => p.cls === 'teal').length;
  const coralVotes = k - tealVotes;
  const starWinner: 'teal' | 'coral' = tealVotes >= coralVotes ? 'teal' : 'coral';
  const starConfidence = Math.round((Math.max(tealVotes, coralVotes) / k) * 100);

  const onKnnSvgDown = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (e.button !== 0 || !knnSvgRef.current) return;
    if ((e.target as Element).closest('[data-knn-star]')) return;
    const raw = clientToSvg(knnSvgRef.current, e.clientX, e.clientY);
    const pos = clampKnn(raw.x, raw.y);
    if (paintMode === 'drag') {
      // Single-pointer click alternative: clicking moves the Mystery Star directly there!
      setStar(pos);
      setLiveStatus('Moved mystery star to new location.');
    } else if (knnPts.length < 24) {
      const id = nextKnnIdRef.current++;
      setKnnPts((prev) => [...prev, { id, x: pos.x, y: pos.y, cls: paintMode }]);
      setLiveStatus(`Placed ${paintMode} training point; decision boundary updated.`);
    }
  };

  const onStarDown = (e: ReactPointerEvent<SVGGElement>) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDraggingStar(true);
  };

  const onStarMove = (e: ReactPointerEvent<SVGGElement>) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId) || !knnSvgRef.current) return;
    const raw = clientToSvg(knnSvgRef.current, e.clientX, e.clientY);
    setStar(clampKnn(raw.x, raw.y));
  };

  const onStarKey = (e: KeyboardEvent<SVGGElement>) => {
    const step = 16;
    let dx = 0;
    let dy = 0;
    if (e.key === 'ArrowLeft') dx = -step;
    else if (e.key === 'ArrowRight') dx = step;
    else if (e.key === 'ArrowUp') dy = -step;
    else if (e.key === 'ArrowDown') dy = step;
    else return;
    e.preventDefault();
    setStar((prev) => clampKnn(prev.x + dx, prev.y + dy));
    setLiveStatus('Moved mystery star across classification map.');
  };

  // ================= TAB 3 DATA =================
  const tokens = ATTN_TOKENS_BASE.map((t) =>
    t.idx === 9 ? { ...t, word: ending } : t,
  );
  const weightTable = ending === 'fragile' ? ATTN_FRAGILE : ATTN_STRONG;
  const activeEdges = weightTable[queryIdx] ?? [];
  const topEdge = activeEdges[0];
  const queryToken = tokens[queryIdx];
  const topTargetToken = topEdge ? tokens[topEdge.to] : null;

  const activeMeta = TABS.find((t) => t.key === activeTab) ?? TABS[0];

  return (
    <div className="overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]/95 shadow-2xl shadow-black/25 backdrop-blur-sm">
      <div className="sr-only" aria-live="polite">
        {liveStatus}
      </div>

      {/* Single-row accessible tablist */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 pt-2.5">
        <div
          role="tablist"
          aria-label="Direct-manipulation machine learning sandboxes"
          className="hero-tablist gap-1"
        >
          {TABS.map((tab, idx) => {
            const isSelected = activeTab === tab.key;
            return (
              <button
                key={tab.key}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                type="button"
                role="tab"
                id={`${baseId}-tab-${tab.key}`}
                aria-selected={isSelected}
                tabIndex={isSelected ? 0 : -1}
                onClick={() => selectByIndex(idx, false)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
                className="hero-tab cursor-pointer px-3 pb-2.5 pt-1 text-xs text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-[-2px] focus-visible:outline-[var(--color-accent)]"
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <span className="hidden shrink-0 items-center gap-1.5 pb-2 text-[10px] font-semibold uppercase tracking-widest text-[var(--color-domain-4)] sm:inline-flex">
          <span className="h-1.5 w-1.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          Interactive
        </span>
      </div>

      {/* Single-cell panel grid so hidden="until-found" never leaves empty gap strips */}
      <div className="grid">
        {/* ================= PANEL 1: CLICK & DRAG REGRESSION ================= */}
        <div
          ref={(el) => {
            panelRefs.current[0] = el;
          }}
          role="tabpanel"
          aria-labelledby={`${baseId}-tab-regression`}
          hidden={activeTab === 'regression' ? undefined : ('until-found' as unknown as boolean)}
          className="[grid-area:1/1]"
        >
          <div className="p-4">
            <svg
              ref={regSvgRef}
              viewBox="0 0 460 218"
              onPointerDown={onRegCanvasClick}
              className="h-auto w-full cursor-crosshair select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
              aria-label={`Live linear regression canvas with ${regPts.length} points and R-squared ${ols.r2.toFixed(2)}. Click empty space to add a point or drag any dot.`}
            >
              {[50, 92, 134, 176].map((y) => (
                <line key={`rg-${y}`} x1={28} x2={436} y1={y} y2={y} stroke="var(--color-border-subtle)" strokeWidth="1" />
              ))}

              {/* Residual squared boxes + dashed error stems */}
              {regPts.map((p) => {
                const py = Number(ols.predY(p.x).toFixed(1));
                const errPx = Math.abs(p.y - py);
                const topY = Number(Math.min(p.y, py).toFixed(1));
                const side = Number(Math.min(errPx, 58).toFixed(1));
                const boxX = Number((p.x + side > 436 ? p.x - side : p.x).toFixed(1));
                return (
                  <g key={`err-${p.id}`}>
                    <rect
                      x={boxX}
                      y={topY}
                      width={side}
                      height={side}
                      fill={ols.r2 > 0.85 ? '#4aaa80' : '#d96b57'}
                      fillOpacity={0.16}
                      stroke={ols.r2 > 0.85 ? '#4aaa80' : '#d96b57'}
                      strokeOpacity={0.55}
                      strokeWidth="1"
                    />
                    <line
                      x1={p.x}
                      y1={p.y}
                      x2={p.x}
                      y2={py}
                      stroke={ols.r2 > 0.85 ? '#4aaa80' : '#d96b57'}
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                    />
                  </g>
                );
              })}

              {/* Exact live Least Squares Line */}
              <line
                x1={28}
                y1={Number(Math.max(18, Math.min(206, ols.predY(28))).toFixed(1))}
                x2={436}
                y2={Number(Math.max(18, Math.min(206, ols.predY(436))).toFixed(1))}
                stroke="var(--color-accent)"
                strokeWidth="3"
                strokeLinecap="round"
              />

              {/* Draggable data points */}
              {regPts.map((p, idx) => {
                const isDragged = draggingRegId === p.id;
                return (
                  <circle
                    key={p.id}
                    data-reg-dot=""
                    cx={p.x}
                    cy={p.y}
                    r={isDragged ? 8.5 : 6.5}
                    role="button"
                    tabIndex={0}
                    aria-label={`Data point ${idx + 1}. Drag or use arrow keys to bend the regression line.`}
                    fill={isDragged ? 'var(--color-accent)' : 'var(--color-text)'}
                    stroke="var(--color-bg)"
                    strokeWidth="2"
                    onPointerDown={(e) => onRegDotDown(e, p.id)}
                    onPointerMove={(e) => onRegDotMove(e, p.id)}
                    onLostPointerCapture={() => setDraggingRegId(null)}
                    onKeyDown={(e) => onRegDotKey(e, p.id)}
                    className={`drag-handle ${isDragged ? 'dragging' : ''}`}
                  />
                );
              })}

              {/* Live HUD */}
              <text x={18} y={22} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
                Click to add · Drag any dot ({regPts.length} pts)
              </text>
              <text
                x={442}
                y={22}
                textAnchor="end"
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill={ols.r2 > 0.85 ? '#4aaa80' : '#d96b57'}
              >
                Live Fit R² = {ols.r2.toFixed(2)}
              </text>
            </svg>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-[var(--color-text-muted)]">
                Try dragging a dot or dropping an outlier to feel Least Squares react.
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={addOutlier}
                  className="cursor-pointer rounded-[var(--radius-md)] border border-[#d96b57]/50 bg-[#d96b57]/12 px-2.5 py-1 text-xs font-medium text-[#d96b57] transition-colors hover:bg-[#d96b57]/20"
                >
                  + Drop Outlier
                </button>
                <button
                  type="button"
                  onClick={() => setRegPts(INITIAL_REG_POINTS)}
                  className="cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                >
                  Reset
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* ================= PANEL 2: DRAG & PAINT KNN DECISION MAP ================= */}
        <div
          ref={(el) => {
            panelRefs.current[1] = el;
          }}
          role="tabpanel"
          aria-labelledby={`${baseId}-tab-knn`}
          hidden={activeTab === 'knn' ? undefined : ('until-found' as unknown as boolean)}
          className="[grid-area:1/1]"
        >
          <div className="p-4">
            <svg
              ref={knnSvgRef}
              viewBox="0 0 460 218"
              onPointerDown={onKnnSvgDown}
              className={`h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] ${
                paintMode === 'drag' ? 'cursor-pointer' : 'cursor-crosshair'
              }`}
              aria-label={`Interactive K-Nearest Neighbours decision map predicting ${starWinner} at ${starConfidence}% confidence. Drag the purple star or paint new points.`}
            >
              {/* Live 18x8 KNN decision boundary mosaic */}
              {Array.from({ length: KNN_ROWS }, (_, row) =>
                Array.from({ length: KNN_COLS }, (_, col) => {
                  const cx = 16 + (col + 0.5) * CELL_W;
                  const cy = 24 + (row + 0.5) * CELL_H;
                  // Fast K=3 nearest vote per cell
                  let d1 = Infinity;
                  let d2 = Infinity;
                  let d3 = Infinity;
                  let c1: 'teal' | 'coral' = 'teal';
                  let c2: 'teal' | 'coral' = 'teal';
                  let c3: 'teal' | 'coral' = 'teal';
                  for (const pt of knnPts) {
                    const d = (pt.x - cx) ** 2 + (pt.y - cy) ** 2;
                    if (d < d1) {
                      d3 = d2; c3 = c2;
                      d2 = d1; c2 = c1;
                      d1 = d; c1 = pt.cls;
                    } else if (d < d2) {
                      d3 = d2; c3 = c2;
                      d2 = d; c2 = pt.cls;
                    } else if (d < d3) {
                      d3 = d; c3 = pt.cls;
                    }
                  }
                  const tealCount = (c1 === 'teal' ? 1 : 0) + (c2 === 'teal' ? 1 : 0) + (c3 === 'teal' ? 1 : 0);
                  const fill = tealCount >= 2 ? '#4aadbd' : '#d96b57';
                  return (
                    <rect
                      key={`cell-${row}-${col}`}
                      x={Number((16 + col * CELL_W).toFixed(1))}
                      y={Number((24 + row * CELL_H).toFixed(1))}
                      width={CELL_W}
                      height={CELL_H}
                      fill={fill}
                      fillOpacity={0.14}
                    />
                  );
                }),
              )}

              {/* Dashed radar rays to 3 nearest neighbours */}
              {nearestToStar.map((pt) => (
                <line
                  key={`ray-${pt.id}`}
                  x1={star.x}
                  y1={star.y}
                  x2={pt.x}
                  y2={pt.y}
                  stroke={pt.cls === 'teal' ? '#4aadbd' : '#d96b57'}
                  strokeWidth="1.8"
                  strokeDasharray="4 3"
                />
              ))}

              {/* Training points */}
              {knnPts.map((pt) => (
                <circle
                  key={pt.id}
                  cx={pt.x}
                  cy={pt.y}
                  r={5.5}
                  fill={pt.cls === 'teal' ? '#4aadbd' : '#d96b57'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
              ))}

              {/* Draggable Mystery Star */}
              <g
                data-knn-star=""
                transform={`translate(${star.x}, ${star.y})`}
                role="button"
                tabIndex={0}
                aria-label={`Mystery star predicting ${starWinner} (${starConfidence}%). Drag or use arrow keys to explore the decision boundary.`}
                onPointerDown={onStarDown}
                onPointerMove={onStarMove}
                onLostPointerCapture={() => setDraggingStar(false)}
                onKeyDown={onStarKey}
                className={`drag-handle ${draggingStar ? 'dragging' : ''}`}
              >
                <circle r={15} fill="var(--color-accent)" fillOpacity={0.18} stroke="var(--color-accent)" strokeWidth="1.4" strokeDasharray="3 2" />
                <polygon
                  points="0,-10 3,-3 10,-3 4.5,1.5 6.5,9 0,4.5 -6.5,9 -4.5,1.5 -10,-3 -3,-3"
                  fill="var(--color-accent)"
                  stroke="var(--color-bg)"
                  strokeWidth="1.4"
                />
              </g>

              {/* Top HUD */}
              <text x={18} y={18} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
                {paintMode === 'drag' ? 'Drag the star (or click anywhere to move it)' : `Click map to plant ${paintMode} points`}
              </text>
              <text
                x={442}
                y={18}
                textAnchor="end"
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill={starWinner === 'teal' ? '#4aadbd' : '#d96b57'}
              >
                K=3 Vote: {starWinner === 'teal' ? 'Teal' : 'Coral'} ({starConfidence}%)
              </text>
            </svg>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap gap-1.5">
                {[
                  { id: 'drag' as const, label: 'Move Star' },
                  { id: 'teal' as const, label: '+ Paint Teal' },
                  { id: 'coral' as const, label: '+ Paint Coral' },
                ].map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setPaintMode(m.id)}
                    className={`cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                      paintMode === m.id
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => {
                  setKnnPts(INITIAL_KNN_POINTS);
                  setStar({ x: 214, y: 112 });
                  setPaintMode('drag');
                }}
                className="cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
              >
                Reset
              </button>
            </div>
          </div>
        </div>

        {/* ================= PANEL 3: TOUCH ANY TOKEN SELF-ATTENTION ================= */}
        <div
          ref={(el) => {
            panelRefs.current[2] = el;
          }}
          role="tabpanel"
          aria-labelledby={`${baseId}-tab-attention`}
          hidden={activeTab === 'attention' ? undefined : ('until-found' as unknown as boolean)}
          className="[grid-area:1/1]"
        >
          <div className="p-4">
            <svg
              viewBox="0 0 460 218"
              className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
              aria-label={`Interactive Transformer Self-Attention sentence. Selected word ${queryToken.word} attends most strongly to ${topTargetToken?.word ?? ''}.`}
            >
              {/* Dynamic curved attention arcs radiating from the hovered/clicked query token */}
              {activeEdges.map((edge, i) => {
                const from = tokens[queryIdx];
                const to = tokens[edge.to];
                const midX = Number(((from.x + to.x) / 2).toFixed(1));
                const dist = Math.abs(from.x - to.x);
                const archY = Number(Math.max(38, 126 - dist * 0.42).toFixed(1));
                const color = i === 0 ? '#4aaa80' : i === 1 ? '#4aadbd' : '#d4904a';
                const strokeW = Number((1.4 + edge.w * 7.5).toFixed(1));
                const opacity = Number((0.28 + edge.w * 0.72).toFixed(2));
                return (
                  <g key={`arc-${queryIdx}-${edge.to}`}>
                    <path
                      d={`M ${from.x} 138 Q ${midX} ${archY} ${to.x} 138`}
                      fill="none"
                      stroke={color}
                      strokeWidth={strokeW}
                      strokeOpacity={opacity}
                      strokeLinecap="round"
                    />
                    {i === 0 && (
                      <text
                        x={midX}
                        y={Number((archY * 0.5 + 78).toFixed(1))}
                        textAnchor="middle"
                        fontSize="10.5"
                        fontWeight="700"
                        fontFamily="var(--font-mono)"
                        fill={color}
                      >
                        {Math.round(edge.w * 100)}%
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Interactive clickable + hoverable token pills */}
              {tokens.map((t) => {
                const isQuery = t.idx === queryIdx;
                const matchedEdge = activeEdges.find((e) => e.to === t.idx);
                const isTopTarget = topEdge?.to === t.idx;
                const pillW = t.word.length >= 7 ? 48 : t.word.length >= 5 ? 42 : 30;
                const half = pillW / 2;
                const fill = isQuery
                  ? 'var(--color-accent-subtle)'
                  : isTopTarget
                    ? 'rgba(74, 170, 128, 0.24)'
                    : matchedEdge
                      ? 'rgba(74, 173, 189, 0.16)'
                      : 'var(--color-bg-subtle)';
                const stroke = isQuery
                  ? 'var(--color-accent)'
                  : isTopTarget
                    ? '#4aaa80'
                    : matchedEdge
                      ? '#4aadbd'
                      : 'var(--color-border)';

                return (
                  <g
                    key={`tok-${t.idx}`}
                    role="button"
                    tabIndex={0}
                    aria-label={`Inspect self-attention from word ${t.word}`}
                    onMouseEnter={() => setQueryIdx(t.idx)}
                    onClick={() => setQueryIdx(t.idx)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setQueryIdx(t.idx);
                      }
                    }}
                    className="cursor-pointer"
                  >
                    <rect
                      x={Number((t.x - half).toFixed(1))}
                      y={138}
                      width={pillW}
                      height={26}
                      rx={6}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={isQuery || isTopTarget ? 2 : 1.1}
                    />
                    <text
                      x={t.x}
                      y={155}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight={isQuery || isTopTarget ? '700' : '500'}
                      fontFamily="var(--font-mono)"
                      fill="var(--color-text)"
                    >
                      {t.word}
                    </text>
                  </g>
                );
              })}

              {/* Bottom annotation */}
              <text x={230} y={194} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
                Hover or click ANY word above to inspect its live attention weights
              </text>

              {/* Top HUD */}
              <text x={18} y={24} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80">
                Query &ldquo;{queryToken.word}&rdquo; → &ldquo;{topTargetToken?.word}&rdquo; ({topEdge ? Math.round(topEdge.w * 100) : 0}%)
              </text>
            </svg>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-[var(--color-text-muted)]">
                Flip final adjective to watch &ldquo;it&rdquo; jump targets:
              </span>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setEnding('fragile');
                    setQueryIdx(7);
                  }}
                  className={`cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs transition-colors ${
                    ending === 'fragile'
                      ? 'border-[#4aaa80] bg-[#4aaa80]/15 text-[#4aaa80]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                  }`}
                >
                  &ldquo;fragile&rdquo; → glass
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setEnding('strong');
                    setQueryIdx(7);
                  }}
                  className={`cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs transition-colors ${
                    ending === 'strong'
                      ? 'border-[#4aadbd] bg-[#4aadbd]/15 text-[#4aadbd]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                  }`}
                >
                  &ldquo;strong&rdquo; → robot
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom contextual link */}
      <div className="flex items-center justify-between border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 text-xs">
        <span className="text-[var(--color-text-subtle)]">
          Zero slides, zero passive videos. Touch the math directly.
        </span>
        <a
          href={activeMeta.guideHref}
          className="shrink-0 font-semibold text-[var(--color-accent-text)] hover:underline"
        >
          {activeMeta.guideLabel} →
        </a>
      </div>
    </div>
  );
}
