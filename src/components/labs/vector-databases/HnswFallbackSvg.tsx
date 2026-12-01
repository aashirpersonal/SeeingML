import { useMemo } from 'react';
import {
  CLUSTERS,
  type FlatSearchResult,
  type HnswIndex,
  type HnswSearchResult,
  type IvfIndex,
  type IvfSearchResult,
  type PresetQuery,
  type VectorDoc,
} from '@lib/utils/vectorDbEngine';
import type { IndexVisualMode } from './HnswThreeScene';

interface HnswFallbackSvgProps {
  mode: IndexVisualMode;
  hnsw: HnswIndex;
  ivf: IvfIndex;
  query: PresetQuery;
  hnswResult: HnswSearchResult;
  flatResult: FlatSearchResult;
  ivfResult: IvfSearchResult;
  activeStep: number;
  isLight: boolean;
  onSelectDoc: (doc: VectorDoc) => void;
}

/**
 * Interactive 2.5D Isometric SVG Fallback for environments where WebGL is unavailable
 * or GPU context is lost. Driven by the exact same deterministic vectorDbEngine state.
 */
export function HnswFallbackSvg({
  mode,
  hnsw,
  ivf,
  query,
  hnswResult,
  flatResult,
  ivfResult,
  activeStep,
  isLight,
  onSelectDoc,
}: HnswFallbackSvgProps) {
  const isoProject = (x: number, z: number, layer: number) => {
    const cx = 420;
    const baseY = mode === 'hnsw' ? 360 - layer * 116 : 260;
    const px = cx + (x - z * 0.55) * 34;
    const py = baseY + (x * 0.22 + z * 0.42) * 24;
    return { x: px, y: py };
  };

  const { visibleEdges, winnerSet, probedSet } = useMemo(() => {
    const clamped = Math.min(activeStep, hnswResult.steps.length - 1);
    const edges = hnswResult.pathEdges.filter((e) => e.stepIndex <= clamped);
    const matches =
      mode === 'hnsw'
        ? hnswResult.matches
        : mode === 'flat'
          ? flatResult.matches
          : ivfResult.matches;
    return {
      visibleEdges: edges,
      winnerSet: new Set(matches.map((m) => m.docId)),
      probedSet: new Set(ivfResult.scannedDocIds),
    };
  }, [activeStep, mode, hnswResult, flatResult, ivfResult]);

  const layersToDraw = mode === 'hnsw' ? [0, 1, 2] : [0];
  const qPt = isoProject(query.x, query.z, 0);

  return (
    <div className="relative flex h-full w-full flex-col items-center justify-center bg-[var(--color-bg)] p-2">
      <div className="mb-1 rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-0.5 text-[10px] font-medium text-[var(--color-text-subtle)]">
        2.5D Interactive Fallback View (WebGL unavailable on this browser)
      </div>
      <svg
        viewBox="0 0 840 480"
        className="h-full max-h-[520px] w-full"
        role="img"
        aria-label="Isometric multi-layer HNSW vector search visualization"
      >
        {layersToDraw.map((l) => {
          const p1 = isoProject(-6.2, -5.8, l);
          const p2 = isoProject(6.2, -5.8, l);
          const p3 = isoProject(6.2, 5.8, l);
          const p4 = isoProject(-6.2, 5.8, l);
          return (
            <g key={`slab-${l}`}>
              <polygon
                points={`${p1.x},${p1.y} ${p2.x},${p2.y} ${p3.x},${p3.y} ${p4.x},${p4.y}`}
                fill="var(--color-bg-elevated)"
                fillOpacity={0.55}
                stroke="var(--color-border)"
                strokeWidth={1.2}
              />
              <text
                x={p4.x + 8}
                y={p4.y - 6}
                fontSize="10"
                fontFamily="var(--font-mono)"
                fontWeight="700"
                fill="var(--color-text-subtle)"
              >
                {mode === 'hnsw'
                  ? l === 2
                    ? 'LAYER 2 · EXPRESS'
                    : l === 1
                      ? 'LAYER 1 · REGIONAL'
                      : 'LAYER 0 · DENSE'
                  : mode === 'flat'
                    ? 'FLAT BRUTE-FORCE SCAN'
                    : 'IVF VORONOI CELLS'}
              </text>
            </g>
          );
        })}

        {/* IVF centroids */}
        {mode === 'ivf' &&
          ivf.centroids.map((c) => {
            const pt = isoProject(c.x, c.z, 0);
            const probed = ivfResult.probedCentroidIds.includes(c.id);
            return (
              <circle
                key={`cent-${c.id}`}
                cx={pt.x}
                cy={pt.y}
                r={probed ? 34 : 26}
                fill="none"
                stroke={probed ? '#4aadbd' : 'var(--color-border)'}
                strokeWidth={probed ? 2 : 1}
                strokeDasharray="4 3"
                opacity={probed ? 0.8 : 0.35}
              />
            );
          })}

        {/* Active HNSW path edges */}
        {mode === 'hnsw' &&
          visibleEdges.map((edge, idx) => {
            const a = hnsw.docs[edge.fromId];
            const b = hnsw.docs[edge.toId];
            const pa = isoProject(a.x, a.z, edge.fromLayer);
            const pb = isoProject(b.x, b.z, edge.toLayer);
            const color =
              edge.kind === 'descend'
                ? '#4aadbd'
                : edge.kind === 'hop'
                  ? '#d4904a'
                  : '#c99748';
            return (
              <line
                key={`pe-${idx}`}
                x1={pa.x}
                y1={pa.y}
                x2={pb.x}
                y2={pb.y}
                stroke={color}
                strokeWidth={edge.kind === 'beam' ? 1.5 : 2.8}
                opacity={edge.kind === 'beam' ? 0.65 : 0.95}
              />
            );
          })}

        {/* Nodes across visible layers */}
        {layersToDraw.map((l) =>
          hnsw.layerNodes[l].map((docId) => {
            const doc = hnsw.docs[docId];
            const pt = isoProject(doc.x, doc.z, l);
            const cMeta = CLUSTERS[doc.clusterId];
            const isWin = l === 0 && winnerSet.has(docId);
            const dimmed = mode === 'ivf' && !probedSet.has(docId) && !isWin;
            return (
              <circle
                key={`n-${l}-${docId}`}
                cx={pt.x}
                cy={pt.y}
                r={isWin ? 6.5 : l === 2 ? 5.2 : l === 1 ? 4.2 : 3.4}
                fill={isWin ? '#4aaa80' : isLight ? cMeta.lightColor : cMeta.darkColor}
                opacity={dimmed ? 0.25 : 0.92}
                stroke={isWin ? 'var(--color-bg)' : 'none'}
                strokeWidth={isWin ? 1.6 : 0}
                className="cursor-pointer"
                onClick={() => onSelectDoc(doc)}
              >
                <title>{doc.title}</title>
              </circle>
            );
          }),
        )}

        {/* Query star */}
        <polygon
          points={`${qPt.x},${qPt.y - 9} ${qPt.x + 8},${qPt.y} ${qPt.x},${qPt.y + 9} ${qPt.x - 8},${qPt.y}`}
          fill="#f4b860"
          stroke="var(--color-bg)"
          strokeWidth={1.6}
        />
      </svg>
    </div>
  );
}
