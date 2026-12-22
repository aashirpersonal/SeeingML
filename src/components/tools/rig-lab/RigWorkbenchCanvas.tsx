// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { slotName } from './labWorkflow';
import { useId, useMemo, type KeyboardEvent } from 'react';
import {
  GIB,
  formatContextLabel,
  getInterconnectSpec,
  round1,
  round2,
  type ClusterInterconnectId,
  type ModelPreset,
} from '@lib/utils/llmVramEngine';
import {
  classifyRigPlacement,
  type GpuSlotAllocation,
  type ResolvedGpuSlot,
  type ResolvedRigTopology,
  type RigSimulationResult,
  type RigSpec,
} from '@lib/utils/rigPhysicsEngine';
import type { OptimalRecipe } from '@lib/utils/rigSolver';

export type InspectorTarget =
  | { readonly kind: 'gpu'; readonly slotIndex: number }
  | { readonly kind: 'add_gpu' }
  | { readonly kind: 'cable'; readonly slotIndex: number }
  | { readonly kind: 'cluster_link' }
  | { readonly kind: 'cpu' }
  | { readonly kind: 'ram' }
  | { readonly kind: 'storage' }
  | { readonly kind: 'model' }
  | null;

export interface SnappedPartsState {
  readonly cpu: boolean;
  readonly gpus: boolean;
  readonly ramAndStorage: boolean;
  readonly model: boolean;
}

export interface RigWorkbenchCanvasProps {
  readonly rig: RigSpec;
  readonly topology: ResolvedRigTopology;
  readonly model: ModelPreset;
  readonly activeRecipe: OptimalRecipe | null;
  readonly snapped: SnappedPartsState;
  readonly setupComplete: boolean;
  readonly activeOnboardingStep?: 1 | 2 | 3 | 4;
  readonly isAssessing?: boolean;
  readonly selectedTarget: InspectorTarget;
  readonly onSelectTarget: (target: InspectorTarget) => void;
  readonly onQuickConnectBox?: () => void;
  readonly matchedCpuChipLabel?: string | null;
}

const MAX_GPU_SLOTS = 8;

const CANVAS_STYLES = `
/* Enlarge the actual drawing, including its labels. Keep the scroll area local
   to the preview so expanded hardware never widens the rest of the Lab. */
.tw-lab .tw-zoom {
  display: flex;
  align-items: center;
  justify-content: center;
  align-self: center;
  gap: 6px;
  min-height: 44px;
  padding: 8px 12px;
  font-size: .85rem;
  font-weight: 550;
  color: var(--tw-accent);
}
.tw-lab .tw-zoom:hover {
  text-decoration: underline;
  text-underline-offset: 3px;
}
.tw-lab :is(.tw-blueprint, .tw-machine) .tw-diagram[data-zoom="true"] {
  display: block;
  overflow: auto;
  overscroll-behavior-inline: contain;
  aspect-ratio: auto;
  height: min(52dvh, 560px);
  max-height: none;
}
.tw-lab .tw-diagram[data-zoom="true"] .rig-mac-root {
  width: 1224px;
  height: 562px;
  padding: 6px 12px;
}
.tw-lab .tw-diagram[data-zoom="true"] .rig-mac-root > div {
  max-width: none;
}
.rig-mac-root [role="button"]:focus-visible {
  outline: 3px solid var(--color-accent-text);
  outline-offset: 3px;
  border-radius: 8px;
}

.rig-mac-node {
  cursor: pointer;
  outline: none;
}
.rig-mac-node .rig-mac-card {
  transition: stroke 0.16s ease, fill 0.16s ease, filter 0.16s ease, transform 0.16s ease;
}
.rig-mac-node .rig-edit-pill {
  opacity: 0.62;
  transition: opacity 0.16s ease, fill 0.16s ease, stroke 0.16s ease;
}
.rig-mac-node:hover .rig-mac-card,
.rig-mac-node:focus-visible .rig-mac-card {
  stroke: var(--color-accent);
  stroke-width: 2px;
}
.rig-mac-node:hover .rig-edit-pill,
.rig-mac-node:focus-visible .rig-edit-pill,
.rig-mac-node[data-selected="true"] .rig-edit-pill {
  opacity: 1;
}
.rig-mac-cable {
  cursor: pointer;
  outline: none;
}
.rig-mac-cable .rig-mac-cable-pill {
  transition: stroke 0.16s ease, fill 0.16s ease;
}
.rig-mac-cable:hover .rig-mac-cable-pill,
.rig-mac-cable:focus-visible .rig-mac-cable-pill {
  stroke: var(--color-accent);
  stroke-width: 1.7px;
}
.rig-add-gpu {
  cursor: pointer;
  outline: none;
}
.rig-add-gpu .rig-add-card {
  transition: stroke 0.16s ease, fill 0.16s ease;
}
.rig-add-gpu:hover .rig-add-card,
.rig-add-gpu:focus-visible .rig-add-card {
  stroke: var(--color-accent);
  fill: var(--color-accent-subtle);
}
@keyframes rig-mac-snap {
  0% {
    opacity: 0;
    transform: scale(0.94);
  }
  100% {
    opacity: 1;
    transform: scale(1);
  }
}
@keyframes rig-mac-flow {
  from { stroke-dashoffset: 36; }
  to   { stroke-dashoffset: 0; }
}
@keyframes rig-wire-draw {
  from { stroke-dashoffset: 340; opacity: 0.3; }
  to   { stroke-dashoffset: 0; opacity: 1; }
}
@keyframes rig-assess-card-pulse {
  0%, 100% {
    stroke: var(--color-border);
  }
  50% {
    stroke: var(--color-accent);
  }
}
.rig-mac-pulse {
  stroke-dasharray: 8 10;
  stroke-linecap: round;
}
.rig-mac-scan-pulse {
  stroke-dasharray: 10 18;
  stroke-linecap: round;
}
@media (prefers-reduced-motion: no-preference) {
  .rig-mac-snapped {
    transform-box: fill-box;
    transform-origin: center;
    animation: rig-mac-snap 0.3s cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  .rig-mac-wire-draw {
    stroke-dasharray: 340;
    animation: rig-wire-draw 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  .rig-mac-live .rig-mac-pulse-fast {
    animation: rig-mac-flow 1.1s linear infinite;
  }
  .rig-mac-live .rig-mac-pulse-med {
    animation: rig-mac-flow 1.65s linear infinite;
  }
  .rig-mac-live .rig-mac-pulse-slow {
    animation: rig-mac-flow 2.5s linear infinite;
  }
  .rig-mac-assessing .rig-mac-snapped .rig-mac-card {
    animation: rig-assess-card-pulse 1.05s ease-in-out infinite;
  }
  .rig-mac-assessing .rig-mac-scan-pulse {
    animation: rig-mac-flow 0.65s linear infinite;
  }
}
`;

function truncateText(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, Math.max(3, maxChars - 1))}...`;
}

function cleanGpuShortName(shortName: string): string {
  return shortName.replace(/\s*\(\d+\s*GB\)\s*$/i, '').trim();
}

function formatUnifiedDisplayTitle(slot: ResolvedGpuSlot): string {
  const base = cleanGpuShortName(slot.gpu.shortName);
  const labeled = slot.gpu.isAppleSilicon && !/^(apple|mac)/i.test(base) ? `Apple ${base}` : base;
  return `${labeled} · ${Math.round(slot.rawVramGB)} GiB`;
}

function shortCablePillText(shortLabel: string): string {
  switch (shortLabel) {
    case 'PCIe 5.0 x16':
      return 'PCIe 5.0 x16';
    case 'PCIe 5.0 x8':
      return 'PCIe 5.0 x8';
    case 'PCIe 4.0 x16':
      return 'PCIe 4.0 x16';
    case 'PCIe 4.0 x8':
      return 'PCIe 4.0 x8';
    case 'PCIe 4.0 x4':
      return 'PCIe 4.0 x4';
    case 'PCIe 3.0 x16':
      return 'PCIe 3.0 x16';
    case 'PCIe 3.0 x8':
      return 'PCIe 3.0 x8';
    case 'PCIe 3.0 x4':
      return 'PCIe 3.0 x4';
    case 'OCuLink 4i':
      return 'OCuLink';
    default:
      return truncateText(shortLabel, 13);
  }
}

function shortOsLabel(osId: ResolvedRigTopology['osSpec']['id']): string {
  switch (osId) {
    case 'macos_metal':
      return 'macOS';
    case 'windows_wddm':
      return 'Windows';
    case 'linux_headless':
      return 'Linux Server';
    default:
      return 'Linux Desktop';
  }
}

function formatGpuArchLabel(arch: string): string {
  switch (arch.toLowerCase()) {
    case 'blackwell':
      return 'Blackwell';
    case 'ada':
      return 'Ada';
    case 'hopper':
      return 'Hopper';
    case 'ampere':
      return 'Ampere';
    case 'turing':
      return 'Turing';
    case 'volta':
      return 'Volta';
    case 'pascal':
      return 'Pascal';
    case 'rdna4':
      return 'RDNA 4';
    case 'rdna3':
      return 'RDNA 3';
    case 'cdna3':
      return 'CDNA 3';
    case 'cdna2':
      return 'CDNA 2';
    case 'vega':
      return 'Vega 20';
    case 'battlemage':
      return 'Battlemage';
    case 'alchemist':
      return 'Alchemist';
    case 'apple':
      return 'Apple Silicon';
    default:
      return arch.charAt(0).toUpperCase() + arch.slice(1);
  }
}

function isTargetMatch(a: InspectorTarget, b: NonNullable<InspectorTarget>): boolean {
  if (!a || a.kind !== b.kind) return false;
  if ((a.kind === 'gpu' && b.kind === 'gpu') || (a.kind === 'cable' && b.kind === 'cable')) {
    return a.slotIndex === b.slotIndex;
  }
  return true;
}

function makeSvgButtonKeys(action: () => void) {
  return {
    onKeyDown: (e: KeyboardEvent<SVGGElement>) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        action();
      } else if (e.key === ' ') {
        e.preventDefault();
      }
    },
    onKeyUp: (e: KeyboardEvent<SVGGElement>) => {
      if (e.key === ' ') {
        e.preventDefault();
        action();
      }
    },
  };
}

function EditMicroBadge({
  x,
  y,
  selected,
}: {
  readonly x: number;
  readonly y: number;
  readonly selected?: boolean;
}) {
  return (
    <g className="rig-edit-pill" transform={`translate(${x}, ${y})`} pointerEvents="none">
      <rect
        x="-21"
        y="-10"
        width="42"
        height="20"
        rx="10"
        fill={selected ? 'var(--color-accent)' : 'var(--color-bg)'}
        stroke={selected ? 'var(--color-accent)' : 'var(--color-border)'}
        strokeWidth="1"
      />
      <text
        x="0"
        y="3.5"
        textAnchor="middle"
        fill={selected ? '#ffffff' : 'var(--color-text-muted)'}
        fontSize="9.5"
        fontWeight="600"
        style={{ fontFamily: 'var(--font-mono)' }}
      >
        Edit
      </text>
    </g>
  );
}

function GhostTile({
  x,
  y,
  w,
  h,
  label,
  sub,
  icon,
  highlighted = false,
}: {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
  readonly label: string;
  readonly sub: string;
  readonly icon: 'model' | 'storage' | 'cpu' | 'ram' | 'gpu';
  readonly highlighted?: boolean;
}) {
  const cx = round1(x + w / 2);
  const cy = round1(y + h / 2 - 12);
  return (
    <g pointerEvents="none">
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx="18"
        fill={highlighted ? 'var(--color-accent-subtle)' : 'var(--color-bg-subtle)'}
        fillOpacity={highlighted ? '0.68' : '0.78'}
        stroke={highlighted ? 'var(--color-accent)' : 'var(--color-border)'}
        strokeWidth={highlighted ? '1.8' : '1.4'}
        strokeDasharray="6 5"
      />
      <rect
        x={cx - 18}
        y={cy - 18}
        width="36"
        height="36"
        rx="10"
        fill="var(--color-bg-elevated)"
        stroke={highlighted ? 'var(--color-accent)' : 'var(--color-border)'}
        strokeOpacity={highlighted ? '0.7' : '0.85'}
        strokeWidth="1.1"
      />
      <g
        transform={`translate(${cx - 10}, ${cy - 10})`}
        stroke={highlighted ? 'var(--color-accent-text)' : 'var(--color-text-muted)'}
        strokeWidth="1.5"
        fill="none"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        {icon === 'model' && (
          <>
            <path d="M10 2.5L17 6.5v7L10 17.5 3 13.5v-7L10 2.5Z" />
            <path d="M10 17.5V10m0 0L17 6.5M10 10L3 6.5" />
          </>
        )}
        {icon === 'storage' && (
          <>
            <rect x="2.5" y="6" width="15" height="8" rx="2" />
            <rect x="5.5" y="8.5" width="4" height="3" rx="0.6" />
            <circle cx="14" cy="10" r="1" fill="currentColor" stroke="none" />
          </>
        )}
        {icon === 'cpu' && (
          <>
            <rect x="5.5" y="5.5" width="9" height="9" rx="1.8" />
            <path d="M8 2.5v3m4-3v3m-4 9v3m4-3v3M2.5 8h3m-3 4h3m9-4h3m-3 4h3" />
          </>
        )}
        {icon === 'ram' && (
          <>
            <rect x="3" y="5.5" width="14" height="7.5" rx="1.5" />
            <path d="M6 8v2.5M10 8v2.5M14 8v2.5M5.5 13v2.5M10 13v2.5M14.5 13v2.5" />
          </>
        )}
        {icon === 'gpu' && (
          <>
            <rect x="2" y="4.5" width="16" height="10" rx="2.2" />
            <circle cx="7.5" cy="9.5" r="2.4" />
            <circle cx="13.5" cy="9.5" r="2.4" />
            <path d="M5.5 16.5h9" />
          </>
        )}
      </g>
      <text
        x={cx}
        y={round1(cy + 34)}
        textAnchor="middle"
        fill={highlighted ? 'var(--color-text)' : 'var(--color-text-muted)'}
        fontSize="13"
        fontWeight="600"
        style={{ fontFamily: 'var(--font-display)' }}
      >
        {label}
      </text>
      <text
        x={cx}
        y={round1(cy + 51)}
        textAnchor="middle"
        fill={highlighted ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}
        fontSize="10.5"
        style={{ fontFamily: 'var(--font-mono)' }}
      >
        {sub}
      </text>
    </g>
  );
}

function RazorMemoryBar({
  x,
  y,
  w,
  h = 6,
  usableGB,
  weightsGB,
  hotCacheGB,
  kvGB,
  overheadGB,
  dimmed = false,
}: {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h?: number;
  readonly usableGB: number;
  readonly weightsGB: number;
  readonly hotCacheGB: number;
  readonly kvGB: number;
  readonly overheadGB: number;
  readonly dimmed?: boolean;
}) {
  const denom = Math.max(0.1, usableGB);
  const total = weightsGB + hotCacheGB + kvGB + overheadGB;
  const scale = total > denom ? denom / total : 1;
  const r = round1(h / 2);

  let cursor = x;
  const segments: Array<{ sx: number; sw: number; fill: string }> = [];
  const push = (valGB: number, fill: string) => {
    const sw = round1(((valGB * scale) / denom) * w);
    if (sw <= 0.6) return;
    const clamped = Math.min(sw, round1(x + w - cursor));
    if (clamped <= 0.4) return;
    segments.push({ sx: round1(cursor), sw: round1(clamped), fill });
    cursor += clamped;
  };

  push(weightsGB, dimmed ? 'var(--color-text-subtle)' : 'var(--color-accent)');
  push(hotCacheGB, 'var(--color-domain-5)');
  push(kvGB, 'var(--color-domain-3)');
  push(overheadGB, 'var(--color-text-muted)');

  return (
    <g pointerEvents="none">
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={r}
        fill="var(--color-bg)"
        stroke="var(--color-border-subtle)"
        strokeWidth="0.7"
      />
      {segments.map((s, idx) => (
        <rect
          key={`bar-${idx}`}
          x={s.sx}
          y={y}
          width={s.sw}
          height={h}
          rx={idx === 0 || idx === segments.length - 1 ? r : 0.5}
          fill={s.fill}
          opacity={dimmed ? 0.4 : 0.96}
        />
      ))}
    </g>
  );
}

function FanSilhouette({
  cx,
  cy,
  r,
  accent,
  isDatacenter,
}: {
  readonly cx: number;
  readonly cy: number;
  readonly r: number;
  readonly accent: string;
  readonly isDatacenter: boolean;
}) {
  if (isDatacenter) {
    const half = round1(r * 0.85);
    return (
      <g pointerEvents="none">
        <rect
          x={round1(cx - half)}
          y={round1(cy - half)}
          width={round1(half * 2)}
          height={round1(half * 2)}
          rx="5"
          fill="var(--color-bg)"
          stroke="var(--color-border)"
          strokeWidth="1.2"
        />
        <rect
          x={round1(cx - half * 0.46)}
          y={round1(cy - half * 0.46)}
          width={round1(half * 0.92)}
          height={round1(half * 0.92)}
          rx="2.5"
          fill={accent}
          opacity="0.24"
          stroke={accent}
          strokeWidth="1.2"
        />
      </g>
    );
  }
  return (
    <g pointerEvents="none">
      <circle
        cx={cx}
        cy={cy}
        r={r}
        fill="var(--color-bg)"
        stroke="var(--color-border)"
        strokeWidth="1.2"
      />
      <circle
        cx={cx}
        cy={cy}
        r={round1(r * 0.68)}
        fill="none"
        stroke="var(--color-border)"
        strokeOpacity="0.65"
        strokeWidth="0.9"
      />
      {[0, 60, 120, 180, 240, 300].map((deg) => {
        const rad = (deg * Math.PI) / 180;
        return (
          <line
            key={deg}
            x1={cx}
            y1={cy}
            x2={round1(cx + Math.cos(rad) * (r * 0.74))}
            y2={round1(cy + Math.sin(rad) * (r * 0.74))}
            stroke="var(--color-text-muted)"
            strokeWidth="1.1"
            opacity="0.55"
          />
        );
      })}
      <circle cx={cx} cy={cy} r={round1(r * 0.24)} fill={accent} opacity="0.9" />
    </g>
  );
}

export function RigWorkbenchCanvas({
  rig,
  topology,
  model,
  activeRecipe,
  snapped,
  setupComplete,
  activeOnboardingStep,
  isAssessing = false,
  selectedTarget,
  onSelectTarget,
  onQuickConnectBox,
  matchedCpuChipLabel = null,
}: RigWorkbenchCanvasProps) {
  const uid = useId().replace(/:/g, '');
  const shadowFilterId = `rig-mac-shadow-${uid}`;
  const sim: RigSimulationResult | null = activeRecipe?.simulation ?? null;

  const placement = useMemo(() => (sim ? classifyRigPlacement(sim) : null), [sim]);

  const ramDisplayUsedGB = placement ? placement.ramUsedGB : 0;
  const ssdSpillGB = placement ? placement.ssdUsedGB : 0;

  const isWeightOrExpertStreaming = Boolean(placement?.isWeightOrExpertStreaming);
  const isSparseTableOnlyInRam = Boolean(placement?.isSparseTableOnlyInRam);
  const isSparseTableInSsd = Boolean(placement?.isSparseTableInSsd);
  const hasWeightOrExpertSsdSpill = Boolean(placement?.hasWeightOrExpertSsdSpill);
  const isSsdActive = ssdSpillGB > 0.05;

  const activeSlots = topology.activeGpuSlots;
  const isUnifiedVisual = topology.isUnifiedRig && snapped.gpus && activeSlots.length > 0;
  const unifiedClusterLinkSpec = useMemo(() => {
    if (!isUnifiedVisual || activeSlots.length === 0) return null;
    const firstGpu = activeSlots[0].gpu;
    const linkId: ClusterInterconnectId =
      rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
        ? rig.clusterInterconnect
        : (firstGpu.defaultInterconnect ?? (firstGpu.isAppleSilicon ? 'tb5_120g' : 'nic_200g'));
    return getInterconnectSpec(linkId);
  }, [isUnifiedVisual, activeSlots, rig.clusterInterconnect]);
  const canShowAddGpuGhost =
    setupComplete &&
    !isUnifiedVisual &&
    snapped.gpus &&
    activeSlots.length >= 1 &&
    activeSlots.length < MAX_GPU_SLOTS &&
    activeSlots.length <= 3;

  const cpuDisplayName = matchedCpuChipLabel
    ? matchedCpuChipLabel.split('(')[0].trim()
    : topology.cpuFamily.shortLabel;

  // Per-slot memory breakdown for segmented razor bars
  const slotBreakdownMap = useMemo(() => {
    const map = new Map<
      number,
      {
        alloc: GpuSlotAllocation;
        weightsGB: number;
        hotCacheGB: number;
        kvGB: number;
        overheadGB: number;
      }
    >();
    if (!sim) return map;

    const totalSlotAllocated = Math.max(
      0.01,
      sim.slotAllocations.reduce((acc, a) => acc + (a.isUsed ? a.allocatedGB : 0), 0),
    );
    const isDynamicHotCache = sim.resolvedOffloadMode === 'moe_cache' && sim.coldExpertsGB > 0.05;
    const totalHotPool = isDynamicHotCache ? Math.max(0, sim.hotExpertCacheGB) : 0;
    const totalWeightsPool = Math.max(0, sim.gpuWeightsGB - totalHotPool);
    const totalKvPool = Math.max(0, sim.vramKvGB);
    // Exact VRAM accounting matching sim.totalVramUsedGB (vramKvGB already includes fixedSsmStateGB; vramReserveGB is unallocated headroom)
    const totalOvPool = Math.max(0, sim.runtimeOverheadGB + sim.mtpHeadVramGB);

    for (const alloc of sim.slotAllocations) {
      if (!alloc.isUsed || alloc.allocatedGB <= 0.01) {
        map.set(alloc.slotIndex, {
          alloc,
          weightsGB: 0,
          hotCacheGB: 0,
          kvGB: 0,
          overheadGB: 0,
        });
        continue;
      }
      const exact = sim.devicePlan?.devices.find((d) => d.slotIndex === alloc.slotIndex);
      if (exact) {
        const { weightsBytes, cacheBytes, workspaceBytes } = exact.memory.allocations;
        map.set(alloc.slotIndex, {
          alloc,
          weightsGB: round2(weightsBytes / GIB),
          hotCacheGB: 0,
          kvGB: round2(cacheBytes / GIB),
          overheadGB: round2(workspaceBytes / GIB),
        });
        continue;
      }
      const share = alloc.allocatedGB / totalSlotAllocated;
      map.set(alloc.slotIndex, {
        alloc,
        weightsGB: round2(totalWeightsPool * share),
        hotCacheGB: round2(totalHotPool * share),
        kvGB: round2(totalKvPool * share),
        overheadGB: round2(totalOvPool * share),
      });
    }
    return map;
  }, [sim]);

  // Identify slowest used slot in heterogeneous multi-GPU builds
  const slowLimiterSlotIndex = useMemo(() => {
    if (!sim || sim.usedSlotIndices.length <= 1 || topology.isHomogeneous) return -1;
    let slowestIdx = -1;
    let lowestBw = Infinity;
    for (const a of sim.slotAllocations) {
      if (a.isUsed && a.bandwidthGBs < lowestBw) {
        lowestBw = a.bandwidthGBs;
        slowestIdx = a.slotIndex;
      }
    }
    return lowestBw < sim.rawHarmonicBandwidthGBs * 0.88 ? slowestIdx : -1;
  }, [sim, topology.isHomogeneous]);

  // Discrete GPU slot geometry inside right column (x = 610..950, y = 16..424)
  const { discreteCardRects, addGpuGhostRect } = useMemo(() => {
    if (isUnifiedVisual || activeSlots.length === 0) {
      return { discreteCardRects: [], addGpuGhostRect: null };
    }
    const count = activeSlots.length;

    if (count === 1) {
      if (canShowAddGpuGhost) {
        return {
          discreteCardRects: [
            { slot: activeSlots[0], x: 610, y: 18, w: 340, h: 274, level: 0 as const },
          ],
          addGpuGhostRect: { x: 610, y: 310, w: 340, h: 112 },
        };
      }
      return {
        discreteCardRects: [
          { slot: activeSlots[0], x: 610, y: 64, w: 340, h: 312, level: 0 as const },
        ],
        addGpuGhostRect: null,
      };
    }

    if (count === 2) {
      if (canShowAddGpuGhost) {
        return {
          discreteCardRects: activeSlots.map((slot, i) => ({
            slot,
            x: 610,
            y: i === 0 ? 16 : 196,
            w: 340,
            h: 164,
            level: 1 as const,
          })),
          addGpuGhostRect: { x: 610, y: 374, w: 340, h: 50 },
        };
      }
      return {
        discreteCardRects: activeSlots.map((slot, i) => ({
          slot,
          x: 610,
          y: i === 0 ? 20 : 230,
          w: 340,
          h: 188,
          level: 1 as const,
        })),
        addGpuGhostRect: null,
      };
    }

    if (count <= 4) {
      const gap = 10;
      const topY = 16;
      const reserveAddH = canShowAddGpuGhost ? 52 : 0;
      const totalH = 408 - reserveAddH;
      const h = Math.floor((totalH - gap * (count - 1)) / count);
      return {
        discreteCardRects: activeSlots.map((slot, i) => ({
          slot,
          x: 610,
          y: topY + i * (h + gap),
          w: 340,
          h,
          level: 2 as const,
        })),
        addGpuGhostRect: canShowAddGpuGhost
          ? { x: 610, y: topY + count * (h + gap) + 2, w: 340, h: 44 }
          : null,
      };
    }

    // 5..8 GPUs: crisp 2-column blade array
    const rows = Math.ceil(count / 2);
    const gapY = 10;
    const topY = 16;
    const totalH = 408;
    const h = Math.floor((totalH - gapY * (rows - 1)) / rows);
    return {
      discreteCardRects: activeSlots.map((slot, i) => {
        const col = i % 2;
        const row = Math.floor(i / 2);
        return {
          slot,
          x: col === 0 ? 606 : 782,
          y: topY + row * (h + gapY),
          w: 166,
          h,
          level: 3 as const,
        };
      }),
      addGpuGhostRect: null,
    };
  }, [activeSlots, isUnifiedVisual, canShowAddGpuGhost]);

  const selectNode = (next: NonNullable<InspectorTarget>) => {
    onSelectTarget(next);
  };

  // Column coordinates for Unified vs Standard modes (scaled ~15% to fill canvas cleanly)
  const leftColX = isUnifiedVisual ? 20 : 10;
  const leftColW = isUnifiedVisual ? 240 : 216;

  // Color coding for CPU <-> RAM bus wire
  const cpuRamStroke = isWeightOrExpertStreaming
    ? 'var(--color-domain-5)'
    : isSparseTableOnlyInRam
      ? 'var(--color-domain-3)'
      : topology.isCpuOnlyRig
        ? 'var(--color-accent)'
        : 'var(--color-border)';
  const cpuRamActive = isWeightOrExpertStreaming || isSparseTableOnlyInRam || topology.isCpuOnlyRig;
  const cpuRamFlowBadge =
    setupComplete && sim
      ? isSparseTableOnlyInRam
        ? { label: 'O(1) Lookup', color: 'var(--color-domain-3)', width: 92 }
        : isWeightOrExpertStreaming && model.isMoE
          ? { label: 'MoE Stream', color: 'var(--color-domain-5)', width: 92 }
          : isWeightOrExpertStreaming
            ? { label: 'RAM Spill', color: 'var(--color-domain-5)', width: 84 }
            : topology.isCpuOnlyRig
              ? { label: 'RAM Decode', color: 'var(--color-accent-text)', width: 92 }
              : null
      : null;

  // Color coding for Storage wire
  const ssdWireColor = hasWeightOrExpertSsdSpill
    ? 'var(--color-domain-6)'
    : isSparseTableInSsd
      ? 'var(--color-domain-5)'
      : 'var(--color-border)';

  const isAddGpuSelected = isTargetMatch(selectedTarget, { kind: 'add_gpu' });

  return (
    <section
      aria-label="Interactive 2D hardware lab"
      className={`rig-mac-root relative flex h-full w-full flex-1 flex-col items-center justify-center overflow-hidden px-1.5 py-1.5 sm:px-3 ${
        setupComplete && sim && !isAssessing ? 'rig-mac-live' : ''
      } ${isAssessing ? 'rig-mac-assessing' : ''}`}
      style={{
        backgroundImage:
          'radial-gradient(ellipse 68% 58% at 50% 48%, color-mix(in srgb, var(--color-accent) 7%, transparent), transparent 74%)',
      }}
    >
      <style>{CANVAS_STYLES}</style>

      <div className="flex h-full w-full max-w-[1120px] flex-col items-center justify-center">
        <svg
          viewBox="0 0 960 440"
          role="group"
          aria-label="Hardware components and memory use. Select a component to edit it."
          className="h-auto max-h-full w-full select-none"
        >
          <defs>
            <filter id={shadowFilterId} x="-8%" y="-8%" width="116%" height="122%">
              <feDropShadow
                dx="0"
                dy="4"
                stdDeviation="5"
                floodColor="#000000"
                floodOpacity="0.14"
              />
            </filter>
          </defs>

          {/* ── ARCHITECTURAL BUS WIRES (2.5px crisp traces + directional animated pulses) ── */}
          {isUnifiedVisual ? (
            <g>
              {/* Model -> Unified Silicon */}
              {snapped.model && (
                <g pointerEvents="none">
                  <path
                    d="M260 109 H296 Q304 109 304 117 V148 Q304 156 312 156 H344"
                    fill="none"
                    stroke={setupComplete && sim ? 'var(--color-domain-4)' : 'var(--color-border)'}
                    strokeOpacity={setupComplete && sim ? 0.55 : 0.85}
                    strokeWidth="2.5"
                    className="rig-mac-wire-draw"
                  />
                  {((setupComplete && sim) || isAssessing) && (
                    <path
                      d="M260 109 H296 Q304 109 304 117 V148 Q304 156 312 156 H344"
                      fill="none"
                      stroke={isAssessing ? 'var(--color-accent)' : 'var(--color-domain-4)'}
                      strokeWidth="3.2"
                      className={
                        isAssessing ? 'rig-mac-scan-pulse' : 'rig-mac-pulse rig-mac-pulse-fast'
                      }
                      opacity="0.98"
                    />
                  )}
                </g>
              )}

              {/* Storage -> Unified Silicon */}
              {snapped.ramAndStorage && (
                <g pointerEvents="none">
                  <path
                    d="M260 331 H296 Q304 331 304 323 V292 Q304 284 312 284 H344"
                    fill="none"
                    stroke={ssdWireColor}
                    strokeWidth={isSsdActive ? '2.8' : '2.0'}
                    opacity={isSsdActive ? 0.92 : 0.45}
                    className="rig-mac-wire-draw"
                  />
                  {((setupComplete && sim && isSsdActive) || isAssessing) && (
                    <path
                      d="M260 331 H296 Q304 331 304 323 V292 Q304 284 312 284 H344"
                      fill="none"
                      stroke={isAssessing ? 'var(--color-accent)' : ssdWireColor}
                      strokeWidth="3.2"
                      className={
                        isAssessing ? 'rig-mac-scan-pulse' : 'rig-mac-pulse rig-mac-pulse-slow'
                      }
                      opacity="0.98"
                    />
                  )}
                </g>
              )}
            </g>
          ) : (
            <g>
              {/* Model -> CPU */}
              {snapped.model && snapped.cpu && (
                <g pointerEvents="none">
                  <line
                    x1="226"
                    y1="109"
                    x2="270"
                    y2="109"
                    stroke={setupComplete && sim ? 'var(--color-domain-4)' : 'var(--color-border)'}
                    strokeOpacity={setupComplete && sim ? 0.55 : 0.85}
                    strokeWidth="2.5"
                    className="rig-mac-wire-draw"
                  />
                  {((setupComplete && sim) || isAssessing) && (
                    <line
                      x1="226"
                      y1="109"
                      x2="270"
                      y2="109"
                      stroke={isAssessing ? 'var(--color-accent)' : 'var(--color-domain-4)'}
                      strokeWidth="3.2"
                      className={
                        isAssessing ? 'rig-mac-scan-pulse' : 'rig-mac-pulse rig-mac-pulse-fast'
                      }
                      opacity="0.98"
                    />
                  )}
                </g>
              )}

              {/* Storage -> RAM */}
              {snapped.ramAndStorage && (
                <g pointerEvents="none">
                  <line
                    x1="226"
                    y1="331"
                    x2="270"
                    y2="331"
                    stroke={ssdWireColor}
                    strokeWidth={isSsdActive ? '2.8' : '2.0'}
                    opacity={isSsdActive ? 0.92 : 0.4}
                    className="rig-mac-wire-draw"
                  />
                  {((setupComplete && sim && isSsdActive) || isAssessing) && (
                    <line
                      x1="226"
                      y1="331"
                      x2="270"
                      y2="331"
                      stroke={isAssessing ? 'var(--color-accent)' : ssdWireColor}
                      strokeWidth="3.2"
                      className={
                        isAssessing ? 'rig-mac-scan-pulse' : 'rig-mac-pulse rig-mac-pulse-slow'
                      }
                      opacity="0.98"
                    />
                  )}
                </g>
              )}

              {/* RAM -> CPU (Directional pulse flows UP from RAM into CPU -> PCIe -> GPU!) */}
              {snapped.cpu && snapped.ramAndStorage && (
                <g pointerEvents="none">
                  <line
                    x1="380"
                    y1="240"
                    x2="380"
                    y2="200"
                    stroke={cpuRamStroke}
                    strokeWidth={cpuRamActive ? '2.8' : '2.0'}
                    opacity={cpuRamActive ? 0.9 : 0.42}
                    className="rig-mac-wire-draw"
                  />
                  {((setupComplete && sim && cpuRamActive) || isAssessing) && (
                    <line
                      x1="380"
                      y1="240"
                      x2="380"
                      y2="200"
                      stroke={isAssessing ? 'var(--color-accent)' : cpuRamStroke}
                      strokeWidth="3.4"
                      className={
                        isAssessing
                          ? 'rig-mac-scan-pulse'
                          : `rig-mac-pulse ${isWeightOrExpertStreaming ? 'rig-mac-pulse-fast' : 'rig-mac-pulse-med'}`
                      }
                      opacity="0.98"
                    />
                  )}
                  {cpuRamFlowBadge && (
                    <g>
                      <rect
                        x={round1(380 - cpuRamFlowBadge.width / 2)}
                        y="209"
                        width={cpuRamFlowBadge.width}
                        height="22"
                        rx="11"
                        fill="var(--color-bg-elevated)"
                        stroke={cpuRamFlowBadge.color}
                        strokeWidth="1.25"
                      />
                      <text
                        x="380"
                        y="223.5"
                        textAnchor="middle"
                        fill={cpuRamFlowBadge.color}
                        fontSize="10"
                        fontWeight="700"
                        style={{ fontFamily: 'var(--font-mono)' }}
                      >
                        {cpuRamFlowBadge.label}
                      </text>
                    </g>
                  )}
                </g>
              )}

              {/* CPU <-> Discrete GPU(s) + Clickable Cable Pills */}
              {snapped.cpu && snapped.gpus && discreteCardRects.length > 0 && (
                <g>
                  {discreteCardRects.map((card) => {
                    const isRightBlade = card.level === 3 && card.x > 700;
                    if (isRightBlade) {
                      const yMid = round1(card.y + card.h / 2);
                      return (
                        <line
                          key={`blade-link-${card.slot.slotIndex}`}
                          x1="772"
                          y1={yMid}
                          x2={card.x}
                          y2={yMid}
                          stroke={
                            topology.hasNvlinkFabric
                              ? 'var(--color-domain-4)'
                              : 'var(--color-border)'
                          }
                          strokeWidth="2.4"
                          pointerEvents="none"
                        />
                      );
                    }

                    const startY = 109;
                    const endY = round1(card.y + card.h / 2);
                    const trunkX = 504;
                    const endX = card.x;
                    const dy = endY - startY;
                    const pathD =
                      Math.abs(dy) < 4
                        ? `M490 ${startY} H${endX}`
                        : `M490 ${startY} H${trunkX - 8} Q${trunkX} ${startY} ${trunkX} ${
                            startY + Math.sign(dy) * 8
                          } V${endY - Math.sign(dy) * 8} Q${trunkX} ${endY} ${
                            trunkX + 8
                          } ${endY} H${endX}`;

                    const isSelectedCable = isTargetMatch(selectedTarget, {
                      kind: 'cable',
                      slotIndex: card.slot.slotIndex,
                    });
                    const isSlowCable =
                      card.slot.effectiveLinkBwGBs <= 7.0 || card.slot.isExternalEgpu;
                    const isBottleneckedCable =
                      isSlowCable &&
                      (isWeightOrExpertStreaming ||
                        sim?.latencyWaterfall.primaryBottleneck === 'pcie_dma');
                    const isDirectFabric = card.slot.hostLink.isDirectFabric;
                    const slotUsed = !sim || sim.usedSlotIndices.includes(card.slot.slotIndex);

                    const wireStroke = isSelectedCable
                      ? 'var(--color-accent)'
                      : isBottleneckedCable
                        ? 'var(--color-domain-6)'
                        : isDirectFabric
                          ? 'var(--color-domain-4)'
                          : isWeightOrExpertStreaming
                            ? 'var(--color-domain-5)'
                            : isSlowCable
                              ? 'var(--color-domain-5)'
                              : setupComplete && sim && slotUsed
                                ? 'var(--color-domain-4)'
                                : 'var(--color-border)';

                    const wireW = isDirectFabric
                      ? 3.4
                      : card.slot.effectiveLinkBwGBs >= 24
                        ? 2.6
                        : 2.2;

                    const pillW = 98;
                    const pillH = 26;
                    const pillX = round1((trunkX + endX) / 2 - pillW / 2);
                    const pillY = round1(endY - pillH / 2);
                    const pillAction = () =>
                      selectNode({ kind: 'cable', slotIndex: card.slot.slotIndex });
                    const cableLabel = shortCablePillText(card.slot.hostLink.shortLabel);
                    const cableFlowCaption =
                      setupComplete && sim && slotUsed && card.level <= 1
                        ? isBottleneckedCable
                          ? 'Bottleneck'
                          : isWeightOrExpertStreaming
                            ? `${round1(card.slot.effectiveLinkBwGBs)} GB/s DMA`
                            : null
                        : null;

                    return (
                      <g key={`wire-${card.slot.slotIndex}`}>
                        <path
                          d={pathD}
                          fill="none"
                          stroke={wireStroke}
                          strokeWidth={wireW}
                          opacity={slotUsed ? (setupComplete && sim ? 0.65 : 0.85) : 0.3}
                          className="rig-mac-wire-draw"
                          pointerEvents="none"
                        />
                        {((setupComplete && sim && slotUsed) || isAssessing) && (
                          <path
                            d={pathD}
                            fill="none"
                            stroke={isAssessing ? 'var(--color-accent)' : wireStroke}
                            strokeWidth={isAssessing ? wireW + 0.9 : wireW + 0.8}
                            className={
                              isAssessing
                                ? 'rig-mac-scan-pulse'
                                : `rig-mac-pulse ${
                                    isBottleneckedCable
                                      ? 'rig-mac-pulse-slow'
                                      : isWeightOrExpertStreaming
                                        ? 'rig-mac-pulse-med'
                                        : 'rig-mac-pulse-fast'
                                  }`
                            }
                            opacity="0.98"
                            pointerEvents="none"
                          />
                        )}

                        {/* Clickable PCIe / Bus Link Badge */}
                        <g
                          className="rig-mac-cable"
                          role="button"
                          tabIndex={0}
                          aria-label={`Edit ${card.slot.hostLink.shortLabel} link for GPU ${card.slot.slotIndex + 1}`}
                          aria-pressed={isSelectedCable}
                          onClick={pillAction}
                          {...makeSvgButtonKeys(pillAction)}
                        >
                          <rect
                            x={pillX}
                            y={pillY}
                            width={pillW}
                            height={pillH}
                            rx="13"
                            className="rig-mac-cable-pill"
                            fill={
                              isSelectedCable
                                ? 'var(--color-accent-subtle)'
                                : 'var(--color-bg-elevated)'
                            }
                            stroke={
                              isSelectedCable
                                ? 'var(--color-accent)'
                                : isBottleneckedCable
                                  ? 'var(--color-domain-6)'
                                  : isWeightOrExpertStreaming || isSlowCable
                                    ? 'var(--color-domain-5)'
                                    : 'var(--color-border)'
                            }
                            strokeWidth={isSelectedCable ? '1.8' : '1.3'}
                          />
                          <text
                            x={round1(pillX + pillW / 2)}
                            y={round1(pillY + 16.5)}
                            textAnchor="middle"
                            fill={
                              isSelectedCable
                                ? 'var(--color-accent-text)'
                                : isBottleneckedCable
                                  ? 'var(--color-domain-6)'
                                  : isWeightOrExpertStreaming || isSlowCable
                                    ? 'var(--color-domain-5)'
                                    : 'var(--color-text)'
                            }
                            fontSize="10.5"
                            fontWeight="600"
                            style={{ fontFamily: 'var(--font-mono)' }}
                            pointerEvents="none"
                          >
                            {cableLabel}
                          </text>
                        </g>

                        {cableFlowCaption && (
                          <text
                            x={round1(pillX + pillW / 2)}
                            y={round1(pillY + pillH + 13)}
                            textAnchor="middle"
                            fill={
                              isBottleneckedCable
                                ? 'var(--color-domain-6)'
                                : 'var(--color-domain-5)'
                            }
                            fontSize="9.5"
                            fontWeight="600"
                            style={{ fontFamily: 'var(--font-mono)' }}
                            pointerEvents="none"
                          >
                            {cableFlowCaption}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {/* Subtle Dashed Branch to + Add GPU Ghost Slot */}
                  {addGpuGhostRect && (
                    <path
                      d={`M504 109 V${round1(addGpuGhostRect.y + addGpuGhostRect.h / 2 - 8)} Q504 ${round1(
                        addGpuGhostRect.y + addGpuGhostRect.h / 2,
                      )} 512 ${round1(addGpuGhostRect.y + addGpuGhostRect.h / 2)} H${addGpuGhostRect.x}`}
                      fill="none"
                      stroke="var(--color-border)"
                      strokeWidth="1.6"
                      strokeDasharray="5 5"
                      opacity="0.6"
                      pointerEvents="none"
                    />
                  )}

                  {/* Multi-GPU Peer Bridge (2..4 GPUs) */}
                  {discreteCardRects.length >= 2 && discreteCardRects.length <= 4 && (
                    <g pointerEvents="none">
                      {discreteCardRects.slice(0, -1).map((upper, idx) => {
                        const lower = discreteCardRects[idx + 1];
                        const bx = round1(upper.x + upper.w / 2);
                        const y1 = upper.y + upper.h;
                        const y2 = lower.y;
                        const midY = round1((y1 + y2) / 2);
                        const bridgeColor = topology.hasNvlinkFabric
                          ? 'var(--color-domain-4)'
                          : 'var(--color-border)';
                        return (
                          <g key={`p2p-${idx}`}>
                            <line
                              x1={bx}
                              y1={y1}
                              x2={bx}
                              y2={y2}
                              stroke={bridgeColor}
                              strokeWidth={topology.hasNvlinkFabric ? '2.8' : '1.8'}
                              strokeDasharray={topology.hasNvlinkFabric ? undefined : '4 3'}
                            />
                            {y2 - y1 >= 16 && (
                              <>
                                <rect
                                  x={round1(bx - 28)}
                                  y={round1(midY - 8.5)}
                                  width="56"
                                  height="17"
                                  rx="8.5"
                                  fill="var(--color-bg-elevated)"
                                  stroke={bridgeColor}
                                  strokeWidth="1"
                                />
                                <text
                                  x={bx}
                                  y={round1(midY + 3.5)}
                                  textAnchor="middle"
                                  fill={
                                    topology.hasNvlinkFabric
                                      ? 'var(--color-domain-4)'
                                      : 'var(--color-text-muted)'
                                  }
                                  fontSize="8.5"
                                  fontWeight="600"
                                  style={{ fontFamily: 'var(--font-mono)' }}
                                >
                                  {topology.hasNvlinkFabric ? 'NVLink' : 'P2P'}
                                </text>
                              </>
                            )}
                          </g>
                        );
                      })}
                    </g>
                  )}
                </g>
              )}
            </g>
          )}

          {/* ── 1. MODEL NODE (LEFT-TOP) ── */}
          {!snapped.model ? (
            <GhostTile
              x={leftColX}
              y={18}
              w={leftColW}
              h={182}
              label="AI Model"
              sub="Step 4 · Weights & KV"
              icon="model"
              highlighted={!setupComplete && activeOnboardingStep === 4}
            />
          ) : (
            (() => {
              const x = leftColX;
              const y = 18;
              const w = leftColW;
              const h = 182;
              const selected = isTargetMatch(selectedTarget, { kind: 'model' });
              const action = () => selectNode({ kind: 'model' });
              const table = model.sparseTableParamsB;
              const parameters = table
                ? [
                    `${model.activeParamsB}B active per token`,
                    `${model.totalParamsB}B stored including`,
                    `${table}B lookup table`,
                  ]
                : model.isMoE
                  ? [
                      `${model.totalParamsB}B stored · MoE`,
                      `${model.activeParamsB}B active per token`,
                    ]
                  : [`${model.totalParamsB}B · Dense`];
              const runtime = sim
                ? `${sim.effectiveQuantLabel} · ${formatContextLabel(sim.config.contextLength)}`
                : null;

              return (
                <g
                  key="snapped-model"
                  className="rig-mac-node rig-mac-snapped"
                  data-selected={selected ? 'true' : 'false'}
                  role="button"
                  tabIndex={0}
                  aria-label={`Replace model ${model.shortName}. ${parameters.join(' ')}${runtime ? '. ' + runtime : ''}`}
                  aria-pressed={selected}
                  onClick={action}
                  {...makeSvgButtonKeys(action)}
                >
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    rx="18"
                    className="rig-mac-card"
                    fill="var(--color-bg-elevated)"
                    stroke={selected ? 'var(--color-accent)' : 'var(--color-border)'}
                    strokeWidth={selected ? '2.2' : '1.4'}
                    filter={`url(#${shadowFilterId})`}
                  />
                  {/* Cartridge contact bar */}
                  <rect
                    x={round1(x + w / 2 - 24)}
                    y={y + 6}
                    width="48"
                    height="3.5"
                    rx="1.75"
                    fill="var(--color-border)"
                    opacity="0.85"
                    pointerEvents="none"
                  />
                  {/* AI cube glyph badge */}
                  <rect
                    x={x + 16}
                    y={y + 22}
                    width="38"
                    height="38"
                    rx="11"
                    fill="var(--color-accent-subtle)"
                    stroke="var(--color-accent)"
                    strokeOpacity="0.35"
                    strokeWidth="1"
                    pointerEvents="none"
                  />
                  <g
                    transform={`translate(${x + 25}, ${y + 31})`}
                    stroke="var(--color-accent-text)"
                    strokeWidth="1.7"
                    fill="none"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    pointerEvents="none"
                  >
                    <path d="M10 2L17 6v8l-7 4-7-4V6l7-4Z" />
                    <path d="M10 18v-8m0 0l7-4m-7 4L3 6" />
                  </g>

                  <EditMicroBadge x={x + w - 32} y={y + 30} selected={selected} />

                  <text
                    x={x + 16}
                    y={y + (table ? 79 : 86)}
                    fill="var(--color-text)"
                    fontSize="16.5"
                    fontWeight="700"
                    style={{ fontFamily: 'var(--font-display)' }}
                    pointerEvents="none"
                  >
                    {truncateText(model.shortName, isUnifiedVisual ? 20 : 18)}
                  </text>
                  {parameters.map((line, i) => (
                    <text
                      key={line}
                      x={x + 16}
                      y={y + (table ? 98 : 109) + i * 16}
                      fill="var(--color-text-muted)"
                      fontSize="12.5"
                      fontWeight="550"
                      style={{ fontFamily: 'var(--font-mono)' }}
                      pointerEvents="none"
                    >
                      {line}
                    </text>
                  ))}
                  {sim && runtime && (
                    <g pointerEvents="none" style={{ fontFamily: 'var(--font-mono)' }}>
                      <text
                        x={x + 16}
                        y={y + 149}
                        fill="var(--color-accent-text)"
                        fontSize="13"
                        fontWeight="650"
                      >
                        {truncateText(runtime, isUnifiedVisual ? 24 : 21)}
                      </text>
                      <text x={x + 16} y={y + 166} fill="var(--color-text-muted)" fontSize="12.5">
                        {round1(sim.totalWeightsGB)} GiB weights
                      </text>
                    </g>
                  )}
                </g>
              );
            })()
          )}

          {/* ── 2. STORAGE NODE (LEFT-BOTTOM) ── */}
          {!snapped.ramAndStorage ? (
            <GhostTile
              x={leftColX}
              y={240}
              w={leftColW}
              h={182}
              label="SSD Storage"
              sub="Step 3 · NVMe / SATA"
              icon="storage"
              highlighted={!setupComplete && activeOnboardingStep === 3}
            />
          ) : (
            (() => {
              const x = leftColX;
              const y = 240;
              const w = leftColW;
              const h = 182;
              const selected = isTargetMatch(selectedTarget, { kind: 'storage' });
              const action = () => selectNode({ kind: 'storage' });
              const storageRatio = isSsdActive ? Math.min(1, ssdSpillGB / 32) : 0;
              const ssdStatusText =
                !setupComplete || !sim
                  ? `${topology.storageSpec.spillReadBwGBs} GB/s read`
                  : hasWeightOrExpertSsdSpill
                    ? `${round1(ssdSpillGB)} GiB SSD spill`
                    : isSparseTableInSsd
                      ? `${round1(ssdSpillGB)} GiB lookup table`
                      : `Idle · ${topology.storageSpec.spillReadBwGBs} GB/s`;
              const ssdStatusColor = hasWeightOrExpertSsdSpill
                ? 'var(--color-domain-6)'
                : isSparseTableInSsd
                  ? 'var(--color-domain-5)'
                  : 'var(--color-text-muted)';

              return (
                <g
                  key="snapped-storage"
                  className="rig-mac-node rig-mac-snapped"
                  data-selected={selected ? 'true' : 'false'}
                  role="button"
                  tabIndex={0}
                  aria-label={`Replace storage ${topology.storageSpec.shortLabel}`}
                  aria-pressed={selected}
                  onClick={action}
                  {...makeSvgButtonKeys(action)}
                >
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    rx="18"
                    className="rig-mac-card"
                    fill="var(--color-bg-elevated)"
                    stroke={
                      selected
                        ? 'var(--color-accent)'
                        : hasWeightOrExpertSsdSpill
                          ? 'var(--color-domain-6)'
                          : 'var(--color-border)'
                    }
                    strokeWidth={selected ? '2.2' : '1.4'}
                    filter={`url(#${shadowFilterId})`}
                  />
                  {/* M.2 SSD glyph */}
                  <rect
                    x={x + 16}
                    y={y + 24}
                    width="46"
                    height="28"
                    rx="6.5"
                    fill="var(--color-bg)"
                    stroke="var(--color-border)"
                    strokeWidth="1.2"
                    pointerEvents="none"
                  />
                  <rect
                    x={x + 23}
                    y={y + 31}
                    width="14"
                    height="14"
                    rx="2.5"
                    fill={isSsdActive ? ssdStatusColor : 'var(--color-border)'}
                    opacity="0.8"
                    pointerEvents="none"
                  />
                  <circle
                    cx={x + 51}
                    cy={y + 38}
                    r="2.8"
                    fill={isSsdActive ? ssdStatusColor : 'var(--color-domain-4)'}
                    opacity={isSsdActive ? 1 : 0.6}
                    pointerEvents="none"
                  />

                  <EditMicroBadge x={x + w - 32} y={y + 30} selected={selected} />

                  <text
                    x={x + 16}
                    y={y + 92}
                    fill="var(--color-text)"
                    fontSize="16.5"
                    fontWeight="700"
                    style={{ fontFamily: 'var(--font-display)' }}
                    pointerEvents="none"
                  >
                    {truncateText(topology.storageSpec.shortLabel, 18)}
                  </text>
                  <text
                    x={x + 16}
                    y={y + 118}
                    fill={ssdStatusColor}
                    fontSize="12"
                    fontWeight="600"
                    style={{ fontFamily: 'var(--font-mono)' }}
                    pointerEvents="none"
                  >
                    {truncateText(ssdStatusText, 22)}
                  </text>
                  <text
                    x={x + 16}
                    y={y + 140}
                    fill="var(--color-text-subtle)"
                    fontSize="11"
                    fontWeight="500"
                    style={{ fontFamily: 'var(--font-mono)' }}
                    pointerEvents="none"
                  >
                    {hasWeightOrExpertSsdSpill
                      ? 'Severe spill bottleneck'
                      : isSparseTableInSsd
                        ? 'Direct I/O table path'
                        : 'No weight spill'}
                  </text>

                  {/* Activity bar */}
                  <rect
                    x={x + 16}
                    y={y + h - 24}
                    width={w - 32}
                    height="6.5"
                    rx="3.25"
                    fill="var(--color-bg)"
                    stroke="var(--color-border-subtle)"
                    strokeWidth="0.7"
                    pointerEvents="none"
                  />
                  {storageRatio > 0 && (
                    <rect
                      x={x + 16}
                      y={y + h - 24}
                      width={Math.max(12, round1((w - 32) * storageRatio))}
                      height="6.5"
                      rx="3.25"
                      fill={ssdStatusColor}
                      pointerEvents="none"
                    />
                  )}
                </g>
              );
            })()
          )}

          {/* ── 3. UNIFIED SILICON CENTERPIECE (Single or Multi-Node Connected Cluster) ── */}
          {isUnifiedVisual ? (
            (() => {
              const count = activeSlots.length;
              const isCluster = count > 1;
              const selectedClusterLink = isTargetMatch(selectedTarget, { kind: 'cluster_link' });
              const actionClusterLink = () => selectNode({ kind: 'cluster_link' });
              const actionConnectMore = () => {
                if (onQuickConnectBox) onQuickConnectBox();
                else selectNode({ kind: 'gpu', slotIndex: 0 });
              };
              const linkSpec = unifiedClusterLinkSpec;
              const isSlowClusterLink = Boolean(linkSpec && linkSpec.bandwidthGBs < 2.0);
              const linkAccent = selectedClusterLink
                ? 'var(--color-accent)'
                : isSlowClusterLink
                  ? 'var(--color-domain-5)'
                  : 'var(--color-domain-4)';

              if (!isCluster) {
                const slot = activeSlots[0];
                const x = 344;
                const y = 28;
                const w = 596;
                const h = 384;
                const selectedGpu = isTargetMatch(selectedTarget, { kind: 'gpu', slotIndex: 0 });
                const selectedCpu = isTargetMatch(selectedTarget, { kind: 'cpu' });
                const actionGpu = () => selectNode({ kind: 'gpu', slotIndex: 0 });
                const actionOs = () => selectNode({ kind: 'cpu' });
                const bd = slotBreakdownMap.get(slot.slotIndex);
                const title = formatUnifiedDisplayTitle(slot);

                return (
                  <g key={`snapped-unified-${slot.gpu.id}`} role="group" aria-label={title}>
                    <g
                      className="rig-mac-node rig-mac-snapped"
                      data-selected={selectedGpu ? 'true' : 'false'}
                      role="button"
                      tabIndex={0}
                      aria-label={`Replace ${title}`}
                      aria-pressed={selectedGpu}
                      onClick={actionGpu}
                      {...makeSvgButtonKeys(actionGpu)}
                    >
                      <rect
                        x={x}
                        y={y}
                        width={w}
                        height={h}
                        rx="24"
                        className="rig-mac-card"
                        fill="var(--color-bg-elevated)"
                        stroke={selectedGpu ? 'var(--color-accent)' : 'var(--color-border)'}
                        strokeWidth={selectedGpu ? '2.2' : '1.4'}
                        filter={`url(#${shadowFilterId})`}
                      />

                      <EditMicroBadge x={x + w - 36} y={y + 28} selected={selectedGpu} />

                      {/* Unified SoC Silicon Die Graphic */}
                      <g pointerEvents="none">
                        <rect
                          x={x + 34}
                          y={y + 92}
                          width="140"
                          height="140"
                          rx="24"
                          fill="var(--color-bg)"
                          stroke="var(--color-border)"
                          strokeWidth="1.4"
                        />
                        <rect
                          x={x + 52}
                          y={y + 110}
                          width="104"
                          height="104"
                          rx="16"
                          fill="var(--color-bg-subtle)"
                          stroke="var(--color-accent)"
                          strokeOpacity="0.55"
                          strokeWidth="1.4"
                        />
                        <rect
                          x={x + 66}
                          y={y + 124}
                          width="34"
                          height="34"
                          rx="6"
                          fill="var(--color-accent)"
                          opacity="0.24"
                        />
                        <rect
                          x={x + 108}
                          y={y + 124}
                          width="34"
                          height="34"
                          rx="6"
                          fill="var(--color-accent)"
                          opacity="0.24"
                        />
                        <rect
                          x={x + 66}
                          y={y + 166}
                          width="76"
                          height="32"
                          rx="6"
                          fill="var(--color-domain-3)"
                          opacity="0.22"
                        />
                        <text
                          x={x + 104}
                          y={y + 186}
                          textAnchor="middle"
                          fill="var(--color-text)"
                          fontSize="9.5"
                          fontWeight="700"
                          style={{ fontFamily: 'var(--font-mono)' }}
                        >
                          UNIFIED
                        </text>
                      </g>

                      <text
                        x={x + 206}
                        y={y + 132}
                        fill="var(--color-text)"
                        fontSize="24.5"
                        fontWeight="700"
                        style={{ fontFamily: 'var(--font-display)' }}
                        pointerEvents="none"
                      >
                        {truncateText(title, 25)}
                      </text>
                      <text
                        x={x + 206}
                        y={y + 162}
                        fill="var(--color-text-muted)"
                        fontSize="14"
                        fontWeight="600"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        {shortOsLabel(topology.osSpec.id)} · {slot.bandwidthGBs.toLocaleString()}{' '}
                        GB/s unified
                      </text>

                      <RazorMemoryBar
                        x={x + 206}
                        y={y + 260}
                        w={348}
                        h={10}
                        usableGB={slot.usableVramGB}
                        weightsGB={setupComplete ? (bd?.weightsGB ?? 0) : 0}
                        hotCacheGB={setupComplete ? (bd?.hotCacheGB ?? 0) : 0}
                        kvGB={setupComplete ? (bd?.kvGB ?? 0) : 0}
                        overheadGB={setupComplete ? (bd?.overheadGB ?? 0) : 0}
                      />
                      <text
                        x={x + 206}
                        y={y + 292}
                        fill="var(--color-text-muted)"
                        fontSize="13"
                        fontWeight="600"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        {setupComplete && sim
                          ? `${round1(sim.totalVramUsedGB)} / ${round1(slot.usableVramGB)} GiB used (${Math.round(sim.utilizationPct)}%)`
                          : `${round1(slot.usableVramGB)} GiB usable unified memory`}
                      </text>
                    </g>
                    {/* Clickable OS / Wired Pool pill */}
                    <g
                      className="rig-mac-cable"
                      role="button"
                      tabIndex={0}
                      aria-label="Adjust unified memory limit and OS settings"
                      aria-pressed={selectedCpu}
                      onClick={actionOs}
                      {...makeSvgButtonKeys(actionOs)}
                    >
                      <rect
                        x={x + 206}
                        y={y + 178}
                        width="168"
                        height="40"
                        rx="12"
                        className="rig-mac-cable-pill"
                        fill={selectedCpu ? 'var(--color-accent-subtle)' : 'var(--color-bg)'}
                        stroke={selectedCpu ? 'var(--color-accent)' : 'var(--color-border)'}
                        strokeWidth="1.2"
                      />
                      <text
                        x={x + 290}
                        y={y + 202}
                        textAnchor="middle"
                        fill={selectedCpu ? 'var(--color-accent-text)' : 'var(--color-text)'}
                        fontSize="11.5"
                        fontWeight="600"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        {rig.osEnv === 'macos_metal'
                          ? rig.unifiedOverride
                            ? 'Wired limit · 88%'
                            : 'Wired limit · 75%'
                          : `${round1(slot.usableVramGB)} GiB usable`}
                      </text>
                    </g>

                    {/* Quick + Connect Box pill (enables 2x-8x clustered AI Boxes / Macs right from canvas) */}
                    {setupComplete && (
                      <g
                        className="rig-mac-cable"
                        role="button"
                        tabIndex={0}
                        aria-label={`Connect another ${cleanGpuShortName(slot.gpu.shortName)}`}
                        onClick={actionConnectMore}
                        {...makeSvgButtonKeys(actionConnectMore)}
                      >
                        <rect
                          x={x + 384}
                          y={y + 178}
                          width="152"
                          height="40"
                          rx="12"
                          className="rig-mac-cable-pill"
                          fill="var(--color-accent-subtle)"
                          stroke="var(--color-accent)"
                          strokeOpacity="0.65"
                          strokeWidth="1.2"
                          strokeDasharray="4 2"
                        />
                        <text
                          x={x + 460}
                          y={y + 202}
                          textAnchor="middle"
                          fill="var(--color-accent-text)"
                          fontSize="11"
                          fontWeight="700"
                          style={{ fontFamily: 'var(--font-mono)' }}
                          pointerEvents="none"
                        >
                          + Connect {slot.gpu.isAppleSilicon ? 'Mac' : 'Box'}
                        </text>
                      </g>
                    )}
                  </g>
                );
              }

              // Multi-node connected unified cluster (2..8 AI Boxes or Macs)
              const canAddNode = count < MAX_GPU_SLOTS;
              const firstSlot = activeSlots[0];
              const nodeNoun = firstSlot.gpu.isAppleSilicon ? 'Mac' : 'Box';
              const totalRawGB = Math.round(topology.totalRawVramGB);
              const totalUsableGB = round1(topology.totalUsableVramGB);
              const topBarY = 16;
              const gridTopY = 58;
              const gridBottomY = canAddNode && setupComplete && count === 2 ? 380 : 422;
              const gridH = gridBottomY - gridTopY;

              let nodeRects: Array<{
                slot: ResolvedGpuSlot;
                x: number;
                y: number;
                w: number;
                h: number;
                compact: boolean;
              }> = [];
              let ghostAddCell: { x: number; y: number; w: number; h: number } | null = null;

              if (count === 2) {
                const gapY = 36;
                const cardH = Math.floor((gridH - gapY) / 2);
                nodeRects = activeSlots.map((slot, i) => ({
                  slot,
                  x: 344,
                  y: gridTopY + i * (cardH + gapY),
                  w: 600,
                  h: cardH,
                  compact: false,
                }));
                if (canAddNode && setupComplete) {
                  ghostAddCell = { x: 344, y: 388, w: 600, h: 36 };
                }
              } else if (count <= 4) {
                const gapX = 28;
                const gapY = 26;
                const colW = Math.floor((600 - gapX) / 2);
                const rowH = Math.floor((gridH - gapY) / 2);
                nodeRects = activeSlots.map((slot, i) => ({
                  slot,
                  x: 344 + (i % 2) * (colW + gapX),
                  y: gridTopY + Math.floor(i / 2) * (rowH + gapY),
                  w: colW,
                  h: rowH,
                  compact: true,
                }));
                if (count === 3 && setupComplete) {
                  ghostAddCell = {
                    x: 344 + colW + gapX,
                    y: gridTopY + rowH + gapY,
                    w: colW,
                    h: rowH,
                  };
                }
              } else {
                const rows = Math.ceil(count / 2);
                const gapX = 24;
                const gapY = 12;
                const colW = Math.floor((600 - gapX) / 2);
                const rowH = Math.floor((gridH - gapY * (rows - 1)) / rows);
                nodeRects = activeSlots.map((slot, i) => ({
                  slot,
                  x: 344 + (i % 2) * (colW + gapX),
                  y: gridTopY + Math.floor(i / 2) * (rowH + gapY),
                  w: colW,
                  h: rowH,
                  compact: true,
                }));
              }

              const spineX = 644;
              const pillLabel = linkSpec
                ? `${linkSpec.shortLabel} · ${linkSpec.bandwidthGBs} GB/s`
                : 'Cluster Link';
              const pillW = Math.max(156, Math.min(220, pillLabel.length * 7.2 + 26));
              const showHeaderAdd = canAddNode && setupComplete && count >= 4;

              return (
                <g key={`unified-cluster-${count}`}>
                  {/* Cluster Summary Header Bar */}
                  <g>
                    <rect
                      x="344"
                      y={topBarY}
                      width="600"
                      height="32"
                      rx="10"
                      fill="var(--color-bg-elevated)"
                      stroke="var(--color-border-subtle)"
                      strokeWidth="1.1"
                      pointerEvents="none"
                    />
                    <text
                      x="358"
                      y={topBarY + 20}
                      fill="var(--color-text)"
                      fontSize="11.5"
                      fontWeight="700"
                      style={{ fontFamily: 'var(--font-mono)' }}
                      pointerEvents="none"
                    >
                      {count}× {truncateText(cleanGpuShortName(firstSlot.gpu.shortName), 18)} ·{' '}
                      {totalUsableGB}/{totalRawGB} GiB usable
                    </text>

                    <g
                      className="rig-mac-cable"
                      role="button"
                      tabIndex={0}
                      aria-label={`Change cluster interconnect (${pillLabel})`}
                      aria-pressed={selectedClusterLink}
                      onClick={actionClusterLink}
                      {...makeSvgButtonKeys(actionClusterLink)}
                    >
                      <rect
                        x={round1(936 - pillW - (showHeaderAdd ? 76 : 0))}
                        y={topBarY + 4}
                        width={pillW}
                        height="24"
                        rx="12"
                        className="rig-mac-cable-pill"
                        fill={
                          selectedClusterLink ? 'var(--color-accent-subtle)' : 'var(--color-bg)'
                        }
                        stroke={linkAccent}
                        strokeWidth={selectedClusterLink ? '1.8' : '1.25'}
                      />
                      <text
                        x={round1(936 - pillW / 2 - (showHeaderAdd ? 76 : 0))}
                        y={topBarY + 19.5}
                        textAnchor="middle"
                        fill={linkAccent}
                        fontSize="10"
                        fontWeight="700"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        {pillLabel}
                      </text>
                    </g>

                    {showHeaderAdd && (
                      <g
                        className="rig-mac-cable"
                        role="button"
                        tabIndex={0}
                        aria-label={`Connect another ${nodeNoun}`}
                        onClick={actionConnectMore}
                        {...makeSvgButtonKeys(actionConnectMore)}
                      >
                        <rect
                          x="866"
                          y={topBarY + 4}
                          width="70"
                          height="24"
                          rx="12"
                          className="rig-mac-cable-pill"
                          fill="var(--color-accent-subtle)"
                          stroke="var(--color-accent)"
                          strokeWidth="1.2"
                        />
                        <text
                          x="901"
                          y={topBarY + 19.5}
                          textAnchor="middle"
                          fill="var(--color-accent-text)"
                          fontSize="10"
                          fontWeight="700"
                          style={{ fontFamily: 'var(--font-mono)' }}
                          pointerEvents="none"
                        >
                          + {nodeNoun}
                        </text>
                      </g>
                    )}
                  </g>

                  {/* Inter-Node Fabric Traces + Animated Flow Pulses */}
                  {count === 2 ? (
                    <g>
                      {(() => {
                        const y1 = nodeRects[0].y + nodeRects[0].h;
                        const y2 = nodeRects[1].y;
                        const midY = round1((y1 + y2) / 2);
                        return (
                          <>
                            <line
                              x1={spineX - 90}
                              y1={y1}
                              x2={spineX - 90}
                              y2={y2}
                              stroke={linkAccent}
                              strokeWidth="2.6"
                              opacity="0.72"
                              pointerEvents="none"
                            />
                            <line
                              x1={spineX + 90}
                              y1={y1}
                              x2={spineX + 90}
                              y2={y2}
                              stroke={linkAccent}
                              strokeWidth="2.6"
                              opacity="0.72"
                              pointerEvents="none"
                            />
                            {((setupComplete && sim) || isAssessing) && (
                              <>
                                <line
                                  x1={spineX - 90}
                                  y1={y1}
                                  x2={spineX - 90}
                                  y2={y2}
                                  stroke={isAssessing ? 'var(--color-accent)' : linkAccent}
                                  strokeWidth="3.2"
                                  className={
                                    isAssessing
                                      ? 'rig-mac-scan-pulse'
                                      : `rig-mac-pulse ${isSlowClusterLink ? 'rig-mac-pulse-slow' : 'rig-mac-pulse-fast'}`
                                  }
                                  pointerEvents="none"
                                />
                                <line
                                  x1={spineX + 90}
                                  y1={y2}
                                  x2={spineX + 90}
                                  y2={y1}
                                  stroke={isAssessing ? 'var(--color-accent)' : linkAccent}
                                  strokeWidth="3.2"
                                  className={
                                    isAssessing
                                      ? 'rig-mac-scan-pulse'
                                      : `rig-mac-pulse ${isSlowClusterLink ? 'rig-mac-pulse-slow' : 'rig-mac-pulse-fast'}`
                                  }
                                  pointerEvents="none"
                                />
                              </>
                            )}
                            <g
                              className="rig-mac-cable"
                              role="button"
                              tabIndex={0}
                              aria-label={`Edit cluster interconnect (${pillLabel})`}
                              aria-pressed={selectedClusterLink}
                              onClick={actionClusterLink}
                              {...makeSvgButtonKeys(actionClusterLink)}
                            >
                              <rect
                                x={round1(spineX - 78)}
                                y={round1(midY - 12)}
                                width="156"
                                height="24"
                                rx="12"
                                className="rig-mac-cable-pill"
                                fill={
                                  selectedClusterLink
                                    ? 'var(--color-accent-subtle)'
                                    : 'var(--color-bg-elevated)'
                                }
                                stroke={linkAccent}
                                strokeWidth={selectedClusterLink ? '1.8' : '1.3'}
                              />
                              <text
                                x={spineX}
                                y={round1(midY + 4)}
                                textAnchor="middle"
                                fill={linkAccent}
                                fontSize="10"
                                fontWeight="700"
                                style={{ fontFamily: 'var(--font-mono)' }}
                                pointerEvents="none"
                              >
                                {linkSpec?.shortLabel ?? 'Cluster Link'}
                              </text>
                            </g>
                          </>
                        );
                      })()}
                    </g>
                  ) : (
                    <g pointerEvents="none">
                      <line
                        x1={spineX}
                        y1={gridTopY + 18}
                        x2={spineX}
                        y2={gridBottomY - 18}
                        stroke={linkAccent}
                        strokeWidth="2.8"
                        opacity="0.72"
                      />
                      {((setupComplete && sim) || isAssessing) && (
                        <line
                          x1={spineX}
                          y1={gridTopY + 18}
                          x2={spineX}
                          y2={gridBottomY - 18}
                          stroke={isAssessing ? 'var(--color-accent)' : linkAccent}
                          strokeWidth="3.4"
                          className={
                            isAssessing
                              ? 'rig-mac-scan-pulse'
                              : `rig-mac-pulse ${isSlowClusterLink ? 'rig-mac-pulse-slow' : 'rig-mac-pulse-fast'}`
                          }
                        />
                      )}
                      {nodeRects.map((nr) => {
                        const cy = round1(nr.y + nr.h / 2);
                        const edgeX = nr.x < spineX ? nr.x + nr.w : nr.x;
                        return (
                          <line
                            key={`cluster-tap-${nr.slot.slotIndex}`}
                            x1={edgeX}
                            y1={cy}
                            x2={spineX}
                            y2={cy}
                            stroke={linkAccent}
                            strokeWidth="2.2"
                            opacity="0.75"
                          />
                        );
                      })}
                    </g>
                  )}

                  {/* Connected Unified Box Cards */}
                  {nodeRects.map((nr) => {
                    const { slot, x, y, w, h, compact } = nr;
                    const selected = isTargetMatch(selectedTarget, {
                      kind: 'gpu',
                      slotIndex: slot.slotIndex,
                    });
                    const action = () => selectNode({ kind: 'gpu', slotIndex: slot.slotIndex });
                    const bd = slotBreakdownMap.get(slot.slotIndex);
                    const alloc = bd?.alloc;
                    const slotUsed = !sim || Boolean(alloc?.isUsed);
                    const isVeryCompact = count >= 5;

                    return (
                      <g
                        key={`unified-node-${slot.slotIndex}`}
                        className="rig-mac-node rig-mac-snapped"
                        data-selected={selected ? 'true' : 'false'}
                        role="button"
                        tabIndex={0}
                        aria-label={`Edit connected ${nodeNoun} ${slot.slotIndex + 1} (${slot.gpu.shortName})`}
                        aria-pressed={selected}
                        onClick={action}
                        {...makeSvgButtonKeys(action)}
                      >
                        <rect
                          x={x}
                          y={y}
                          width={w}
                          height={h}
                          rx={isVeryCompact ? '13' : '18'}
                          className="rig-mac-card"
                          fill="var(--color-bg-elevated)"
                          stroke={selected ? 'var(--color-accent)' : 'var(--color-border)'}
                          strokeWidth={selected ? '2.2' : '1.4'}
                          opacity={slotUsed ? 1 : 0.55}
                          filter={`url(#${shadowFilterId})`}
                        />

                        {!isVeryCompact && (
                          <g pointerEvents="none">
                            <rect
                              x={x + 16}
                              y={y + (compact ? 16 : 26)}
                              width={compact ? '46' : '74'}
                              height={compact ? '46' : '74'}
                              rx={compact ? '11' : '16'}
                              fill="var(--color-bg)"
                              stroke="var(--color-border)"
                              strokeWidth="1.2"
                            />
                            <rect
                              x={x + (compact ? 24 : 28)}
                              y={y + (compact ? 24 : 38)}
                              width={compact ? '30' : '50'}
                              height={compact ? '30' : '50'}
                              rx={compact ? '7' : '10'}
                              fill="var(--color-accent)"
                              opacity="0.18"
                              stroke="var(--color-accent)"
                              strokeOpacity="0.6"
                              strokeWidth="1.2"
                            />
                            <text
                              x={x + (compact ? 39 : 53)}
                              y={y + (compact ? 42 : 67)}
                              textAnchor="middle"
                              fill="var(--color-accent-text)"
                              fontSize={compact ? '9' : '11'}
                              fontWeight="700"
                              style={{ fontFamily: 'var(--font-mono)' }}
                            >
                              N{slot.slotIndex + 1}
                            </text>
                          </g>
                        )}

                        {!isVeryCompact && (
                          <EditMicroBadge x={x + w - 30} y={y + 22} selected={selected} />
                        )}

                        <text
                          x={x + (isVeryCompact ? 14 : compact ? 74 : 108)}
                          y={y + (isVeryCompact ? 26 : compact ? 34 : 48)}
                          fill="var(--color-text)"
                          fontSize={isVeryCompact ? '13' : compact ? '14.5' : '18'}
                          fontWeight="700"
                          style={{ fontFamily: 'var(--font-display)' }}
                          pointerEvents="none"
                        >
                          {isVeryCompact
                            ? `N${slot.slotIndex + 1} · ${truncateText(cleanGpuShortName(slot.gpu.shortName), 16)}`
                            : truncateText(
                                cleanGpuShortName(slot.gpu.shortName),
                                compact ? 18 : 26,
                              )}
                        </text>
                        <text
                          x={x + (isVeryCompact ? 14 : compact ? 74 : 108)}
                          y={y + (isVeryCompact ? 44 : compact ? 54 : 72)}
                          fill="var(--color-text-muted)"
                          fontSize={isVeryCompact ? '10.5' : compact ? '11' : '12.5'}
                          fontWeight="600"
                          style={{ fontFamily: 'var(--font-mono)' }}
                          pointerEvents="none"
                        >
                          {Math.round(slot.rawVramGB)} GiB · {slot.bandwidthGBs} GB/s
                          {!compact ? ` · Node ${slot.slotIndex + 1} of ${count}` : ''}
                        </text>

                        <RazorMemoryBar
                          x={x + (isVeryCompact ? 14 : compact ? 16 : 108)}
                          y={y + h - (isVeryCompact ? 22 : compact ? 38 : 44)}
                          w={w - (isVeryCompact ? 28 : compact ? 32 : 128)}
                          h={isVeryCompact ? 6 : 8}
                          usableGB={slot.usableVramGB}
                          weightsGB={setupComplete ? (bd?.weightsGB ?? 0) : 0}
                          hotCacheGB={setupComplete ? (bd?.hotCacheGB ?? 0) : 0}
                          kvGB={setupComplete ? (bd?.kvGB ?? 0) : 0}
                          overheadGB={setupComplete ? (bd?.overheadGB ?? 0) : 0}
                          dimmed={!slotUsed}
                        />
                        {!isVeryCompact && (
                          <text
                            x={x + (compact ? 16 : 108)}
                            y={y + h - 14}
                            fill="var(--color-text-subtle)"
                            fontSize={compact ? '10.5' : '11.5'}
                            fontWeight="600"
                            style={{ fontFamily: 'var(--font-mono)' }}
                            pointerEvents="none"
                          >
                            {setupComplete && sim && alloc
                              ? `${round1(alloc.allocatedGB)} / ${round1(slot.usableVramGB)} GiB used (${Math.round(alloc.utilizationPct)}%)`
                              : `${round1(slot.usableVramGB)} GiB usable unified`}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {ghostAddCell && (
                    <g
                      className="rig-add-gpu"
                      role="button"
                      tabIndex={0}
                      aria-label={`Connect another ${nodeNoun}`}
                      onClick={actionConnectMore}
                      {...makeSvgButtonKeys(actionConnectMore)}
                    >
                      <rect
                        x={ghostAddCell.x}
                        y={ghostAddCell.y}
                        width={ghostAddCell.w}
                        height={ghostAddCell.h}
                        rx={ghostAddCell.h <= 40 ? '11' : '18'}
                        className="rig-add-card"
                        fill="var(--color-bg)"
                        fillOpacity="0.55"
                        stroke="var(--color-border)"
                        strokeWidth="1.5"
                        strokeDasharray="6 4"
                      />
                      <text
                        x={round1(ghostAddCell.x + ghostAddCell.w / 2)}
                        y={round1(
                          ghostAddCell.y + ghostAddCell.h / 2 + (ghostAddCell.h <= 40 ? 4 : -4),
                        )}
                        textAnchor="middle"
                        fill="var(--color-accent-text)"
                        fontSize={ghostAddCell.h <= 40 ? '11.5' : '13.5'}
                        fontWeight="700"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        + Connect {nodeNoun} {count + 1} (
                        {totalRawGB + Math.round(firstSlot.rawVramGB)} GiB Pool)
                      </text>
                      {ghostAddCell.h > 40 && (
                        <text
                          x={round1(ghostAddCell.x + ghostAddCell.w / 2)}
                          y={round1(ghostAddCell.y + ghostAddCell.h / 2 + 16)}
                          textAnchor="middle"
                          fill="var(--color-text-muted)"
                          fontSize="11"
                          style={{ fontFamily: 'var(--font-mono)' }}
                          pointerEvents="none"
                        >
                          via {linkSpec?.shortLabel ?? 'Cluster Link'}
                        </text>
                      )}
                    </g>
                  )}
                </g>
              );
            })()
          ) : (
            <>
              {/* ── 3A. CPU NODE (CENTER-TOP) ── */}
              {!snapped.cpu ? (
                <GhostTile
                  x={270}
                  y={18}
                  w={220}
                  h={182}
                  label="Processor (CPU)"
                  sub="Step 1 · Platform & OS"
                  icon="cpu"
                  highlighted={!setupComplete && activeOnboardingStep === 1}
                />
              ) : (
                (() => {
                  const x = 270;
                  const y = 18;
                  const w = 220;
                  const h = 182;
                  const selected = isTargetMatch(selectedTarget, { kind: 'cpu' });
                  const action = () => selectNode({ kind: 'cpu' });
                  const isMultiSocket = topology.sockets >= 2;

                  return (
                    <g
                      key="snapped-cpu"
                      className="rig-mac-node rig-mac-snapped"
                      data-selected={selected ? 'true' : 'false'}
                      role="button"
                      tabIndex={0}
                      aria-label={`Edit processor ${cpuDisplayName}`}
                      aria-pressed={selected}
                      onClick={action}
                      {...makeSvgButtonKeys(action)}
                    >
                      <rect
                        x={x}
                        y={y}
                        width={w}
                        height={h}
                        rx="18"
                        className="rig-mac-card"
                        fill="var(--color-bg-elevated)"
                        stroke={selected ? 'var(--color-accent)' : 'var(--color-border)'}
                        strokeWidth={selected ? '2.2' : '1.4'}
                        filter={`url(#${shadowFilterId})`}
                      />
                      {/* IHS Silicon Die */}
                      <g pointerEvents="none">
                        <rect
                          x={x + 16}
                          y={y + 22}
                          width="40"
                          height="40"
                          rx="9"
                          fill="var(--color-bg)"
                          stroke="var(--color-border)"
                          strokeWidth="1.2"
                        />
                        <rect
                          x={x + 24}
                          y={y + 30}
                          width="24"
                          height="24"
                          rx="4.5"
                          fill="var(--color-bg-subtle)"
                          stroke="var(--color-domain-3)"
                          strokeOpacity="0.85"
                          strokeWidth="1.3"
                        />
                        <polygon
                          points={`${x + 20},${y + 58} ${x + 26},${y + 58} ${x + 20},${y + 52}`}
                          fill="var(--color-domain-5)"
                        />
                        {isMultiSocket && (
                          <rect
                            x={x + 62}
                            y={y + 26}
                            width="30"
                            height="30"
                            rx="6"
                            fill="var(--color-bg)"
                            stroke="var(--color-border)"
                            strokeWidth="1.2"
                          />
                        )}
                      </g>

                      <EditMicroBadge x={x + w - 32} y={y + 30} selected={selected} />

                      <text
                        x={x + 16}
                        y={y + 94}
                        fill="var(--color-text)"
                        fontSize={cpuDisplayName.length > 17 ? '14.8' : '16.5'}
                        fontWeight="700"
                        style={{ fontFamily: 'var(--font-display)' }}
                        pointerEvents="none"
                      >
                        {truncateText(cpuDisplayName, 22)}
                      </text>
                      <text
                        x={x + 16}
                        y={y + 120}
                        fill="var(--color-text-muted)"
                        fontSize="12.5"
                        fontWeight="600"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        {shortOsLabel(topology.osSpec.id)}
                        {isMultiSocket ? ` · ${topology.sockets}x CPU` : ''}
                      </text>
                      <text
                        x={x + 16}
                        y={y + 146}
                        fill="var(--color-text-subtle)"
                        fontSize="11.5"
                        fontWeight="500"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        PCIe {topology.hostPcieGen}.0 · {topology.cpuSimdClass.toUpperCase()}
                      </text>
                    </g>
                  );
                })()
              )}

              {/* ── 3B. RAM NODE (CENTER-BOTTOM) ── */}
              {!snapped.ramAndStorage ? (
                <GhostTile
                  x={270}
                  y={240}
                  w={220}
                  h={182}
                  label="System RAM"
                  sub="Step 3 · Capacity & DDR"
                  icon="ram"
                  highlighted={!setupComplete && activeOnboardingStep === 3}
                />
              ) : (
                (() => {
                  const x = 270;
                  const y = 240;
                  const w = 220;
                  const h = 182;
                  const selected = isTargetMatch(selectedTarget, { kind: 'ram' });
                  const action = () => selectNode({ kind: 'ram' });
                  const fillRatio =
                    setupComplete && sim && topology.usableHostRamGB > 0
                      ? Math.min(1, ramDisplayUsedGB / topology.usableHostRamGB)
                      : 0;
                  const ramBarColor = isWeightOrExpertStreaming
                    ? 'var(--color-domain-5)'
                    : isSparseTableOnlyInRam
                      ? 'var(--color-domain-3)'
                      : 'var(--color-accent)';
                  const ramPrimaryMetric =
                    setupComplete && sim && ramDisplayUsedGB > 0.05
                      ? isSparseTableOnlyInRam
                        ? `${round1(ramDisplayUsedGB)} GiB lookup table`
                        : `${round1(ramDisplayUsedGB)} GiB used`
                      : `${topology.channels}-ch memory`;
                  const ramSecondaryMetric = `${Math.round(topology.effectiveHostRamBwGBs)} GB/s · ${topology.channels}-ch`;

                  return (
                    <g
                      key="snapped-ram"
                      className="rig-mac-node rig-mac-snapped"
                      data-selected={selected ? 'true' : 'false'}
                      role="button"
                      tabIndex={0}
                      aria-label={`Edit memory ${Math.round(rig.hostRamGB)} GiB ${topology.ramGen.toUpperCase()}`}
                      aria-pressed={selected}
                      onClick={action}
                      {...makeSvgButtonKeys(action)}
                    >
                      <rect
                        x={x}
                        y={y}
                        width={w}
                        height={h}
                        rx="18"
                        className="rig-mac-card"
                        fill="var(--color-bg-elevated)"
                        stroke={
                          selected
                            ? 'var(--color-accent)'
                            : isWeightOrExpertStreaming
                              ? 'var(--color-domain-5)'
                              : 'var(--color-border)'
                        }
                        strokeWidth={selected ? '2.2' : '1.4'}
                        filter={`url(#${shadowFilterId})`}
                      />
                      {/* DIMM sticks */}
                      <g pointerEvents="none">
                        {[0, 1, 2, 3].map((stick) => (
                          <rect
                            key={stick}
                            x={x + 16 + stick * 11}
                            y={y + 22}
                            width="7"
                            height="36"
                            rx="2.5"
                            fill={
                              stick < Math.min(4, Math.max(2, topology.channels))
                                ? 'var(--color-bg)'
                                : 'var(--color-bg-subtle)'
                            }
                            stroke={cpuRamActive ? cpuRamStroke : 'var(--color-border)'}
                            strokeOpacity={
                              stick < Math.min(4, Math.max(2, topology.channels)) ? 0.94 : 0.35
                            }
                            strokeWidth="1.3"
                          />
                        ))}
                      </g>

                      <EditMicroBadge x={x + w - 32} y={y + 30} selected={selected} />

                      <text
                        x={x + 16}
                        y={y + 92}
                        fill="var(--color-text)"
                        fontSize="16.5"
                        fontWeight="700"
                        style={{ fontFamily: 'var(--font-display)' }}
                        pointerEvents="none"
                      >
                        {Math.round(rig.hostRamGB)} GiB {topology.ramGen.toUpperCase()}
                      </text>
                      <text
                        x={x + 16}
                        y={y + 118}
                        fill={cpuRamActive ? ramBarColor : 'var(--color-text-muted)'}
                        fontSize="12.5"
                        fontWeight="700"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        {truncateText(ramPrimaryMetric, 22)}
                      </text>
                      <text
                        x={x + 16}
                        y={y + 140}
                        fill="var(--color-text-subtle)"
                        fontSize="11.5"
                        fontWeight="500"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        {ramSecondaryMetric}
                      </text>

                      {/* RAM utilization bar */}
                      <rect
                        x={x + 16}
                        y={y + h - 24}
                        width={w - 32}
                        height="6.5"
                        rx="3.25"
                        fill="var(--color-bg)"
                        stroke="var(--color-border-subtle)"
                        strokeWidth="0.7"
                        pointerEvents="none"
                      />
                      {fillRatio > 0 && (
                        <rect
                          x={x + 16}
                          y={y + h - 24}
                          width={Math.max(10, round1((w - 32) * fillRatio))}
                          height="6.5"
                          rx="3.25"
                          fill={ramBarColor}
                          pointerEvents="none"
                        />
                      )}
                    </g>
                  );
                })()
              )}

              {/* ── 4. DISCRETE GPU / CPU-ONLY AREA (RIGHT COLUMN) ── */}
              {!snapped.gpus ? (
                <GhostTile
                  x={610}
                  y={18}
                  w={340}
                  h={404}
                  label="Graphics Card (GPU)"
                  sub="Step 2 · Single or Multi-GPU"
                  icon="gpu"
                  highlighted={!setupComplete && activeOnboardingStep === 2}
                />
              ) : activeSlots.length === 0 ? (
                (() => {
                  const selected = isTargetMatch(selectedTarget, { kind: 'add_gpu' });
                  const action = () => selectNode({ kind: 'add_gpu' });
                  return (
                    <g
                      key="snapped-cpu-only"
                      className="rig-add-gpu rig-mac-snapped"
                      data-selected={selected ? 'true' : 'false'}
                      role="button"
                      tabIndex={0}
                      aria-label="CPU only mode. Click to add a graphics card"
                      aria-pressed={selected}
                      onClick={action}
                      {...makeSvgButtonKeys(action)}
                    >
                      <rect
                        x="610"
                        y="124"
                        width="340"
                        height="192"
                        rx="20"
                        className="rig-add-card"
                        fill={selected ? 'var(--color-accent-subtle)' : 'var(--color-bg-subtle)'}
                        stroke={selected ? 'var(--color-accent)' : 'var(--color-border)'}
                        strokeWidth={selected ? '2.2' : '1.5'}
                        strokeDasharray={selected ? undefined : '6 5'}
                      />
                      <text
                        x="780"
                        y="208"
                        textAnchor="middle"
                        fill="var(--color-text)"
                        fontSize="18"
                        fontWeight="700"
                        style={{ fontFamily: 'var(--font-display)' }}
                        pointerEvents="none"
                      >
                        CPU-Only Mode
                      </text>
                      <text
                        x="780"
                        y="236"
                        textAnchor="middle"
                        fill="var(--color-accent-text)"
                        fontSize="13"
                        fontWeight="600"
                        style={{ fontFamily: 'var(--font-mono)' }}
                        pointerEvents="none"
                      >
                        + Click to add a discrete GPU
                      </text>
                    </g>
                  );
                })()
              ) : (
                <>
                  {discreteCardRects.map((card) => {
                    const slot = card.slot;
                    const bd = slotBreakdownMap.get(slot.slotIndex);
                    const isUsed = !sim || Boolean(bd?.alloc.isUsed);
                    const usableGB =
                      setupComplete && sim?.devicePlan && bd && isUsed
                        ? bd.alloc.usableVramGB
                        : slot.usableVramGB;
                    const isLimiter = slot.slotIndex === slowLimiterSlotIndex;
                    const selected = isTargetMatch(selectedTarget, {
                      kind: 'gpu',
                      slotIndex: slot.slotIndex,
                    });
                    const action = () => selectNode({ kind: 'gpu', slotIndex: slot.slotIndex });
                    const gpuName = cleanGpuShortName(slotName(slot));
                    const gpuInfo =
                      slot.rawVramGB !== slot.gpu.vramGB &&
                      !rig.gpus[slot.slotIndex]?.customBandwidthGBs
                        ? 'Custom VRAM'
                        : slot.bandwidthGBs.toLocaleString() + ' GB/s';
                    const isDatacenter = slot.gpu.category === 'Data Center';
                    const fanAccent = isLimiter
                      ? 'var(--color-domain-5)'
                      : isUsed
                        ? 'var(--color-accent)'
                        : 'var(--color-text-subtle)';
                    const splitPct = bd?.alloc.tensorSplitPct ?? 0;
                    const showMultiBadge = activeSlots.length > 1 && setupComplete && sim;

                    // Compact 2-column blade (5..8 GPUs)
                    if (card.level === 3) {
                      return (
                        <g
                          key={`snapped-gpu-${slot.slotIndex}`}
                          className="rig-mac-node rig-mac-snapped"
                          data-selected={selected ? 'true' : 'false'}
                          role="button"
                          tabIndex={0}
                          aria-label={`Edit ${gpuName}`}
                          aria-pressed={selected}
                          onClick={action}
                          {...makeSvgButtonKeys(action)}
                        >
                          <rect
                            x={card.x}
                            y={card.y}
                            width={card.w}
                            height={card.h}
                            rx="14"
                            className="rig-mac-card"
                            fill="var(--color-bg-elevated)"
                            stroke={selected ? 'var(--color-accent)' : 'var(--color-border)'}
                            strokeWidth={selected ? '2.2' : '1.3'}
                            opacity={isUsed ? 1 : 0.65}
                          />
                          <text
                            x={card.x + 12}
                            y={card.y + 24}
                            fill="var(--color-text)"
                            fontSize="12"
                            fontWeight="700"
                            style={{ fontFamily: 'var(--font-display)' }}
                            pointerEvents="none"
                          >
                            {truncateText(gpuName, 14)}
                          </text>
                          {showMultiBadge && (
                            <text
                              x={card.x + card.w - 10}
                              y={card.y + 24}
                              textAnchor="end"
                              fill={
                                isUsed ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'
                              }
                              fontSize="9.5"
                              fontWeight="600"
                              style={{ fontFamily: 'var(--font-mono)' }}
                              pointerEvents="none"
                            >
                              {isUsed ? `${splitPct}%` : 'Idle'}
                            </text>
                          )}
                          <text
                            x={card.x + 12}
                            y={card.y + 42}
                            fill="var(--color-text-muted)"
                            fontSize="10"
                            style={{ fontFamily: 'var(--font-mono)' }}
                            pointerEvents="none"
                          >
                            {setupComplete && sim && bd
                              ? `${round1(bd.alloc.allocatedGB)}/${round1(usableGB)} GiB`
                              : `${Math.round(slot.rawVramGB)} GiB · ${gpuInfo}`}
                          </text>
                          <RazorMemoryBar
                            x={card.x + 12}
                            y={card.y + card.h - 15}
                            w={card.w - 24}
                            h={5}
                            usableGB={usableGB}
                            weightsGB={setupComplete ? (bd?.weightsGB ?? 0) : 0}
                            hotCacheGB={setupComplete ? (bd?.hotCacheGB ?? 0) : 0}
                            kvGB={setupComplete ? (bd?.kvGB ?? 0) : 0}
                            overheadGB={setupComplete ? (bd?.overheadGB ?? 0) : 0}
                            dimmed={!isUsed}
                          />
                        </g>
                      );
                    }

                    // Compact 3..4 stacked cards
                    if (card.level === 2) {
                      const fanR = Math.min(20, Math.floor((card.h - 26) / 2));
                      const fanCx = card.x + 34;
                      const fanCy = round1(card.y + card.h / 2 - 4);
                      return (
                        <g
                          key={`snapped-gpu-${slot.slotIndex}`}
                          className="rig-mac-node rig-mac-snapped"
                          data-selected={selected ? 'true' : 'false'}
                          role="button"
                          tabIndex={0}
                          aria-label={`Edit ${gpuName}`}
                          aria-pressed={selected}
                          onClick={action}
                          {...makeSvgButtonKeys(action)}
                        >
                          <rect
                            x={card.x}
                            y={card.y}
                            width={card.w}
                            height={card.h}
                            rx="16"
                            className="rig-mac-card"
                            fill="var(--color-bg-elevated)"
                            stroke={selected ? 'var(--color-accent)' : 'var(--color-border)'}
                            strokeWidth={selected ? '2.2' : '1.4'}
                            opacity={isUsed ? 1 : 0.65}
                            filter={`url(#${shadowFilterId})`}
                          />
                          <FanSilhouette
                            cx={fanCx}
                            cy={fanCy}
                            r={fanR}
                            accent={fanAccent}
                            isDatacenter={isDatacenter}
                          />
                          <text
                            x={card.x + 68}
                            y={card.y + 30}
                            fill="var(--color-text)"
                            fontSize="14"
                            fontWeight="700"
                            style={{ fontFamily: 'var(--font-display)' }}
                            pointerEvents="none"
                          >
                            {truncateText(gpuName, 19)}
                          </text>
                          <text
                            x={card.x + 68}
                            y={card.y + 50}
                            fill="var(--color-text-muted)"
                            fontSize="10.5"
                            style={{ fontFamily: 'var(--font-mono)' }}
                            pointerEvents="none"
                          >
                            {setupComplete && sim && bd
                              ? `${round1(bd.alloc.allocatedGB)} / ${round1(usableGB)} GiB · ${gpuInfo}`
                              : `${Math.round(slot.rawVramGB)} GiB · ${gpuInfo}`}
                          </text>
                          {showMultiBadge ? (
                            <g pointerEvents="none">
                              {isLimiter && (
                                <circle
                                  cx={card.x + card.w - 64}
                                  cy={card.y + 24}
                                  r="3.5"
                                  fill="var(--color-domain-5)"
                                />
                              )}
                              <rect
                                x={card.x + card.w - 54}
                                y={card.y + 14}
                                width="42"
                                height="20"
                                rx="10"
                                fill={isUsed ? 'var(--color-accent-subtle)' : 'var(--color-bg)'}
                              />
                              <text
                                x={card.x + card.w - 33}
                                y={card.y + 27.5}
                                textAnchor="middle"
                                fill={
                                  isUsed ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'
                                }
                                fontSize="9.5"
                                fontWeight="600"
                                style={{ fontFamily: 'var(--font-mono)' }}
                              >
                                {isUsed ? `${splitPct}%` : 'Idle'}
                              </text>
                            </g>
                          ) : (
                            <EditMicroBadge
                              x={card.x + card.w - 32}
                              y={card.y + 24}
                              selected={selected}
                            />
                          )}
                          <RazorMemoryBar
                            x={card.x + 68}
                            y={card.y + card.h - 18}
                            w={card.w - 86}
                            h={5}
                            usableGB={usableGB}
                            weightsGB={setupComplete ? (bd?.weightsGB ?? 0) : 0}
                            hotCacheGB={setupComplete ? (bd?.hotCacheGB ?? 0) : 0}
                            kvGB={setupComplete ? (bd?.kvGB ?? 0) : 0}
                            overheadGB={setupComplete ? (bd?.overheadGB ?? 0) : 0}
                            dimmed={!isUsed}
                          />
                        </g>
                      );
                    }

                    // Spacious 1 or 2 Discrete GPU cards (scaled up ~15% for effortless legibility)
                    const isSingle = card.level === 0;
                    const fanR = isSingle ? 35 : 26;
                    const fanCx = card.x + (isSingle ? 58 : 46);
                    const fanCy = round1(card.y + (isSingle ? 110 : 72));
                    const textX = card.x + (isSingle ? 112 : 88);

                    return (
                      <g
                        key={`snapped-gpu-${slot.slotIndex}`}
                        className="rig-mac-node rig-mac-snapped"
                        data-selected={selected ? 'true' : 'false'}
                        role="button"
                        tabIndex={0}
                        aria-label={`Edit ${gpuName}`}
                        aria-pressed={selected}
                        onClick={action}
                        {...makeSvgButtonKeys(action)}
                      >
                        <rect
                          x={card.x}
                          y={card.y}
                          width={card.w}
                          height={card.h}
                          rx="20"
                          className="rig-mac-card"
                          fill="var(--color-bg-elevated)"
                          stroke={selected ? 'var(--color-accent)' : 'var(--color-border)'}
                          strokeWidth={selected ? '2.2' : '1.4'}
                          opacity={isUsed ? 1 : 0.65}
                          filter={`url(#${shadowFilterId})`}
                        />
                        {/* Gold PCIe edge fingers */}
                        {[0, 1, 2, 3, 4, 5].map((pin) => (
                          <rect
                            key={pin}
                            x={card.x + 28 + pin * 10}
                            y={card.y + card.h - 4}
                            width="6"
                            height="3"
                            rx="1"
                            fill="var(--color-domain-5)"
                            opacity="0.55"
                            pointerEvents="none"
                          />
                        ))}

                        <FanSilhouette
                          cx={fanCx}
                          cy={fanCy}
                          r={fanR}
                          accent={fanAccent}
                          isDatacenter={isDatacenter}
                        />

                        {showMultiBadge ? (
                          <g pointerEvents="none">
                            {isLimiter && (
                              <circle
                                cx={card.x + card.w - 86}
                                cy={card.y + 24}
                                r="4"
                                fill="var(--color-domain-5)"
                              />
                            )}
                            <rect
                              x={card.x + card.w - 76}
                              y={card.y + 14}
                              width="62"
                              height="20"
                              rx="10"
                              fill={isUsed ? 'var(--color-accent-subtle)' : 'var(--color-bg)'}
                              stroke={isUsed ? 'var(--color-accent)' : 'var(--color-border)'}
                              strokeOpacity="0.4"
                              strokeWidth="1"
                            />
                            <text
                              x={card.x + card.w - 45}
                              y={card.y + 27.5}
                              textAnchor="middle"
                              fill={
                                isUsed ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'
                              }
                              fontSize="10"
                              fontWeight="600"
                              style={{ fontFamily: 'var(--font-mono)' }}
                            >
                              {isUsed ? `split ${splitPct}%` : 'Idle'}
                            </text>
                          </g>
                        ) : (
                          <EditMicroBadge
                            x={card.x + card.w - 34}
                            y={card.y + 28}
                            selected={selected}
                          />
                        )}

                        <text
                          x={textX}
                          y={card.y + (isSingle ? 92 : 62)}
                          fill="var(--color-text)"
                          fontSize={isSingle ? '22' : '17.5'}
                          fontWeight="700"
                          style={{ fontFamily: 'var(--font-display)' }}
                          pointerEvents="none"
                        >
                          {truncateText(gpuName, isSingle ? 16 : 17)}
                        </text>
                        <text
                          x={textX}
                          y={card.y + (isSingle ? 120 : 86)}
                          fill="var(--color-text)"
                          fontSize={isSingle ? '13.5' : '12'}
                          fontWeight="600"
                          style={{ fontFamily: 'var(--font-mono)' }}
                          pointerEvents="none"
                        >
                          {setupComplete && sim && bd
                            ? `${round1(bd.alloc.allocatedGB)} / ${round1(usableGB)} GiB VRAM`
                            : `${Math.round(slot.rawVramGB)} GiB VRAM`}
                        </text>
                        <text
                          x={textX}
                          y={card.y + (isSingle ? 142 : 106)}
                          fill="var(--color-text-muted)"
                          fontSize={isSingle ? '12' : '11'}
                          fontWeight="500"
                          style={{ fontFamily: 'var(--font-mono)' }}
                          pointerEvents="none"
                        >
                          {gpuInfo} · {formatGpuArchLabel(slot.gpu.arch)}
                        </text>

                        <RazorMemoryBar
                          x={card.x + 22}
                          y={card.y + card.h - (isSingle ? 72 : 34)}
                          w={card.w - 44}
                          h={isSingle ? 9 : 6.5}
                          usableGB={usableGB}
                          weightsGB={setupComplete ? (bd?.weightsGB ?? 0) : 0}
                          hotCacheGB={setupComplete ? (bd?.hotCacheGB ?? 0) : 0}
                          kvGB={setupComplete ? (bd?.kvGB ?? 0) : 0}
                          overheadGB={setupComplete ? (bd?.overheadGB ?? 0) : 0}
                          dimmed={!isUsed}
                        />

                        {isSingle && (
                          <g pointerEvents="none">
                            <text
                              x={card.x + 22}
                              y={card.y + card.h - 42}
                              fill="var(--color-text-muted)"
                              fontSize="12"
                              fontWeight="600"
                              style={{ fontFamily: 'var(--font-mono)' }}
                            >
                              {setupComplete && sim && bd
                                ? `${Math.round(bd.alloc.utilizationPct)}% usable VRAM allocated`
                                : `${round1(usableGB)} GiB usable after OS`}
                            </text>
                            {/* Compact VRAM legend (shows Hot Cache only during active MoE streaming) */}
                            {setupComplete && sim && (
                              <g transform={`translate(${card.x + 22}, ${card.y + card.h - 20})`}>
                                <circle cx="4" cy="-3.5" r="3.5" fill="var(--color-accent)" />
                                <text
                                  x="12"
                                  y="0"
                                  fill="var(--color-text-muted)"
                                  fontSize="10.5"
                                  fontWeight="500"
                                  style={{ fontFamily: 'var(--font-mono)' }}
                                >
                                  Weights
                                </text>
                                {(bd?.hotCacheGB ?? 0) > 0.05 ? (
                                  <>
                                    <circle
                                      cx="74"
                                      cy="-3.5"
                                      r="3.5"
                                      fill="var(--color-domain-5)"
                                    />
                                    <text
                                      x="82"
                                      y="0"
                                      fill="var(--color-text-muted)"
                                      fontSize="10.5"
                                      fontWeight="500"
                                      style={{ fontFamily: 'var(--font-mono)' }}
                                    >
                                      Hot Cache
                                    </text>
                                    <circle
                                      cx="158"
                                      cy="-3.5"
                                      r="3.5"
                                      fill="var(--color-domain-3)"
                                    />
                                    <text
                                      x="166"
                                      y="0"
                                      fill="var(--color-text-muted)"
                                      fontSize="10.5"
                                      fontWeight="500"
                                      style={{ fontFamily: 'var(--font-mono)' }}
                                    >
                                      KV
                                    </text>
                                  </>
                                ) : (
                                  <>
                                    <circle
                                      cx="74"
                                      cy="-3.5"
                                      r="3.5"
                                      fill="var(--color-domain-3)"
                                    />
                                    <text
                                      x="82"
                                      y="0"
                                      fill="var(--color-text-muted)"
                                      fontSize="10.5"
                                      fontWeight="500"
                                      style={{ fontFamily: 'var(--font-mono)' }}
                                    >
                                      KV
                                    </text>
                                  </>
                                )}
                              </g>
                            )}
                          </g>
                        )}
                      </g>
                    );
                  })}

                  {/* Direct Rig Manipulation: Clickable + Add GPU Ghost Slot */}
                  {addGpuGhostRect && (
                    <g
                      className="rig-add-gpu"
                      role="button"
                      tabIndex={0}
                      aria-label="Add another GPU for multi-GPU or mixed rig testing"
                      aria-pressed={isAddGpuSelected}
                      onClick={() => selectNode({ kind: 'add_gpu' })}
                      {...makeSvgButtonKeys(() => selectNode({ kind: 'add_gpu' }))}
                    >
                      <rect
                        x={addGpuGhostRect.x}
                        y={addGpuGhostRect.y}
                        width={addGpuGhostRect.w}
                        height={addGpuGhostRect.h}
                        rx="16"
                        className="rig-add-card"
                        fill={
                          isAddGpuSelected ? 'var(--color-accent-subtle)' : 'var(--color-bg-subtle)'
                        }
                        fillOpacity={isAddGpuSelected ? '0.9' : '0.68'}
                        stroke={isAddGpuSelected ? 'var(--color-accent)' : 'var(--color-border)'}
                        strokeWidth={isAddGpuSelected ? '2' : '1.4'}
                        strokeDasharray="6 5"
                      />
                      {addGpuGhostRect.h >= 80 ? (
                        <>
                          <text
                            x={round1(addGpuGhostRect.x + addGpuGhostRect.w / 2)}
                            y={round1(addGpuGhostRect.y + addGpuGhostRect.h / 2 - 4)}
                            textAnchor="middle"
                            fill={
                              isAddGpuSelected ? 'var(--color-accent-text)' : 'var(--color-text)'
                            }
                            fontSize="13.5"
                            fontWeight="600"
                            style={{ fontFamily: 'var(--font-display)' }}
                            pointerEvents="none"
                          >
                            + Add GPU
                          </text>
                          <text
                            x={round1(addGpuGhostRect.x + addGpuGhostRect.w / 2)}
                            y={round1(addGpuGhostRect.y + addGpuGhostRect.h / 2 + 16)}
                            textAnchor="middle"
                            fill="var(--color-text-muted)"
                            fontSize="10.5"
                            style={{ fontFamily: 'var(--font-mono)' }}
                            pointerEvents="none"
                          >
                            Test dual-GPU, Tensor Parallel, or mixed rig
                          </text>
                        </>
                      ) : (
                        <text
                          x={round1(addGpuGhostRect.x + addGpuGhostRect.w / 2)}
                          y={round1(addGpuGhostRect.y + addGpuGhostRect.h / 2 + 4.5)}
                          textAnchor="middle"
                          fill={
                            isAddGpuSelected
                              ? 'var(--color-accent-text)'
                              : 'var(--color-text-muted)'
                          }
                          fontSize="12"
                          fontWeight="600"
                          style={{ fontFamily: 'var(--font-mono)' }}
                          pointerEvents="none"
                        >
                          + Add GPU (Slot {activeSlots.length + 1})
                        </text>
                      )}
                    </g>
                  )}
                </>
              )}
            </>
          )}
        </svg>
      </div>
    </section>
  );
}

export default RigWorkbenchCanvas;
