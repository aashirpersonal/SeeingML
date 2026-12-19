// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useId } from 'react';
import { round1, round2 } from '@lib/utils/llmVramEngine';
import type {
  ResolvedGpuSlot,
  ResolvedRigTopology,
  RigSimulationResult,
  RigSpec,
} from '@lib/utils/rigPhysicsEngine';

export interface RigMiniSchematicProps {
  readonly rig: RigSpec;
  readonly topology: ResolvedRigTopology;
  readonly simulation?: RigSimulationResult | null;
  readonly badgeLabel?: string;
  readonly accentTone?: 'amber' | 'teal' | 'violet';
  readonly compact?: boolean;
}

function truncateText(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, Math.max(3, maxChars - 2))}..`;
}

function getAccentVar(tone: 'amber' | 'teal' | 'violet'): string {
  if (tone === 'amber') return 'var(--color-domain-5)';
  if (tone === 'teal') return 'var(--color-domain-3)';
  return 'var(--color-accent)';
}

function shortCpuTag(topology: ResolvedRigTopology): string {
  const id = topology.cpuFamily.id;
  switch (id) {
    case 'ryzen_7000_9000':
      return 'Ryzen 7/9K';
    case 'ryzen_3000_5000':
      return 'Ryzen 3/5K';
    case 'intel_core_12_14_ultra':
      return 'Core Ultra';
    case 'amd_epyc_server':
      return 'AMD EPYC';
    case 'intel_xeon_server':
      return 'Intel Xeon';
    case 'workstation_hedt':
      return 'HEDT / TR';
    case 'mini_pc_low_power':
      return 'Mini PC';
    case 'older_pc':
      return 'Legacy x86';
    default:
      return 'Modern CPU';
  }
}

function shortLinkTag(topology: ResolvedRigTopology): { label: string; sub: string; bw: number; isSlow: boolean } {
  if (topology.isCpuOnlyRig) {
    return {
      label: `${topology.ramGen.toUpperCase()} Bus`,
      sub: `${Math.round(topology.effectiveHostRamBwGBs)} GB/s`,
      bw: topology.effectiveHostRamBwGBs,
      isSlow: topology.effectiveHostRamBwGBs < 40,
    };
  }
  if (topology.isUnifiedRig) {
    return {
      label: 'Unified SoC',
      sub: 'Zero-Copy',
      bw: 400,
      isSlow: false,
    };
  }
  const slots = topology.activeGpuSlots;
  if (slots.length === 0) {
    return { label: 'Host Bus', sub: 'CPU RAM', bw: 40, isSlow: false };
  }
  let slowest: ResolvedGpuSlot = slots[0];
  for (let i = 1; i < slots.length; i++) {
    if (slots[i].effectiveLinkBwGBs < slowest.effectiveLinkBwGBs) {
      slowest = slots[i];
    }
  }
  const short = slowest.hostLink.shortLabel
    .replace('PCIe ', 'PCIe')
    .replace('.0 ', ' ');
  return {
    label: short,
    sub: `${round1(slowest.effectiveLinkBwGBs)} GB/s`,
    bw: slowest.effectiveLinkBwGBs,
    isSlow: slowest.effectiveLinkBwGBs <= 7.0 || slowest.isExternalEgpu,
  };
}

function formatGpuSummaryForAria(topology: ResolvedRigTopology): string {
  if (topology.isCpuOnlyRig) {
    return `CPU-only with ${Math.round(topology.rawHostRamGB)} GB ${topology.ramGen.toUpperCase()} RAM`;
  }
  const slots = topology.activeGpuSlots;
  if (slots.length === 0) return 'No active GPUs';
  if (slots.length === 1) {
    return `${slots[0].gpu.shortName} (${round1(slots[0].usableVramGB)} GB usable)`;
  }
  const allSame = slots.every((s) => s.gpu.id === slots[0].gpu.id);
  if (allSame) {
    return `${slots.length}x ${slots[0].gpu.shortName} (${round1(topology.totalUsableVramGB)} GB total usable)`;
  }
  return slots.map((s) => s.gpu.shortName).join(' plus ');
}

export function RigMiniSchematic({
  rig,
  topology,
  simulation = null,
  badgeLabel,
  accentTone = 'violet',
  compact = false,
}: RigMiniSchematicProps) {
  const uid = useId().replace(/:/g, '');
  const dotPatternId = `mini-grid-${uid}`;
  const accent = getAccentVar(accentTone);
  const linkInfo = shortLinkTag(topology);
  const activeSlots = topology.activeGpuSlots;

  // Compute RAM fill percentage from optional simulation
  const ramUsedGB = simulation
    ? topology.isCpuOnlyRig
      ? round2(simulation.totalVramUsedGB)
      : simulation.resolvedOffloadMode === 'cpu_only' || simulation.hostMemory
        ? round2(simulation.requiredHostRamGB)
        : round2(
            Math.max(0, simulation.coldExpertsGB - simulation.nvmeExpertSpillGB) +
              simulation.ramResidentTableGB +
              simulation.ramStreamedKvGB,
          )
    : 0;
  const ramFillRatio =
    simulation && topology.usableHostRamGB > 0
      ? Math.min(1, Math.max(0, ramUsedGB / topology.usableHostRamGB))
      : 0;

  const isLinkBottleneck =
    simulation?.latencyWaterfall.primaryBottleneck === 'pcie_dma' ||
    simulation?.latencyWaterfall.primaryBottleneck === 'inter_gpu_link';
  const isRamBottleneck = simulation?.latencyWaterfall.primaryBottleneck === 'host_ram_bandwidth';
  const isGpuBottleneck = simulation?.latencyWaterfall.primaryBottleneck === 'gpu_vram_bandwidth';

  const wireStroke = isLinkBottleneck
    ? 'var(--color-domain-6)'
    : linkInfo.isSlow
      ? 'var(--color-domain-5)'
      : accent;
  const wireWidth = linkInfo.bw >= 100 ? 3.2 : linkInfo.bw >= 24 ? 2.4 : linkInfo.bw >= 10 ? 1.9 : 1.4;

  const ariaSummary = `${badgeLabel ? `${badgeLabel}: ` : ''}${topology.cpuFamily.shortLabel}, ${Math.round(rig.hostRamGB)} GB ${topology.ramGen.toUpperCase()} RAM, ${linkInfo.label}, ${formatGpuSummaryForAria(topology)}${simulation ? `, ${simulation.estimatedTokPerSec} tokens per second` : ''}.`;

  // Compute VRAM fill helper for any slot index
  const getSlotFillPct = (slotIndex: number): { pct: number; isUsed: boolean } => {
    if (!simulation) return { pct: 0, isUsed: true };
    const alloc = simulation.slotAllocations.find((a) => a.slotIndex === slotIndex);
    if (!alloc) return { pct: 0, isUsed: true };
    return {
      pct: Math.min(100, Math.max(0, round1(alloc.utilizationPct))),
      isUsed: alloc.isUsed,
    };
  };

  return (
    <div
      className={`w-full overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] ${
        compact ? 'p-1.5' : 'p-2'
      }`}
    >
      <svg
        role="img"
        aria-label={ariaSummary}
        viewBox="0 0 360 92"
        className="block h-auto w-full select-none"
        style={{ aspectRatio: '360 / 92' }}
      >
        <defs>
          <pattern id={dotPatternId} width="10" height="10" patternUnits="userSpaceOnUse">
            <circle cx="1.5" cy="1.5" r="0.7" fill="var(--color-border)" opacity="0.55" />
          </pattern>
        </defs>

        {/* Blueprint bench substrate */}
        <rect x="0.5" y="0.5" width="359" height="91" rx="7" fill="var(--color-bg)" />
        <rect x="0.5" y="0.5" width="359" height="91" rx="7" fill={`url(#${dotPatternId})`} />

        {/* Optional top-left micro badge */}
        {badgeLabel && (
          <g>
            <rect
              x="8"
              y="5"
              width={Math.min(118, Math.max(54, badgeLabel.length * 5.6 + 14))}
              height="13"
              rx="3.5"
              fill="var(--color-bg-elevated)"
              stroke={accent}
              strokeOpacity="0.6"
              strokeWidth="0.8"
            />
            <text
              x="14"
              y="14"
              fontSize="7"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill={accent}
              letterSpacing="0.04em"
            >
              {truncateText(badgeLabel.toUpperCase(), 18)}
            </text>
          </g>
        )}

        {/* Top-right speed pill when simulation is present */}
        {simulation && (
          <g>
            <rect
              x="284"
              y="5"
              width="68"
              height="13"
              rx="3.5"
              fill="var(--color-bg-elevated)"
              stroke="var(--color-border)"
              strokeWidth="0.8"
            />
            <text
              x="318"
              y="14"
              textAnchor="middle"
              fontSize="7.2"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-text)"
            >
              {simulation.estimatedTokPerSec >= 100
                ? `${Math.round(simulation.estimatedTokPerSec)} tok/s`
                : `${round1(simulation.estimatedTokPerSec)} tok/s`}
            </text>
          </g>
        )}

        {/* 1. LEFT: CPU SOCKET PACKAGE (x=8..66, y=22..84) */}
        <g>
          {/* Perimeter pin ticks */}
          {[28, 36, 44, 52, 60, 68, 76].map((py) => (
            <g key={`pin-${py}`} stroke="var(--color-border)" strokeWidth="1">
              <line x1="6" y1={py} x2="8.5" y2={py} />
              <line x1="66.5" y1={py} x2="69" y2={py} />
            </g>
          ))}
          <rect
            x="9"
            y="22"
            width="57"
            height="62"
            rx="5"
            fill="var(--color-bg-subtle)"
            stroke={
              topology.sockets >= 2 && topology.numaMode === 'numa_unaware'
                ? 'var(--color-domain-5)'
                : 'var(--color-border)'
            }
            strokeWidth="1.2"
          />
          {/* Inner silicon IHS chamfer */}
          <rect
            x="14"
            y="27"
            width="47"
            height="28"
            rx="3"
            fill="var(--color-bg-elevated)"
            stroke="var(--color-border-subtle)"
            strokeWidth="0.8"
          />
          <polygon points="14,32 19,27 14,27" fill={accent} opacity="0.7" />
          <text
            x="37.5"
            y="38"
            textAnchor="middle"
            fontSize="6.8"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text-muted)"
          >
            {topology.sockets >= 2 ? `${topology.sockets}x CPU` : 'CPU'}
          </text>
          <text
            x="37.5"
            y="49"
            textAnchor="middle"
            fontSize="7.4"
            fontWeight="700"
            fontFamily="var(--font-display)"
            fill="var(--color-text)"
          >
            {truncateText(shortCpuTag(topology), 10)}
          </text>
          <text
            x="37.5"
            y="66"
            textAnchor="middle"
            fontSize="6.5"
            fontFamily="var(--font-mono)"
            fill="var(--color-text-subtle)"
          >
            {topology.osSpec.id === 'windows_wddm'
              ? 'Win WDDM'
              : topology.osSpec.id === 'macos_metal'
                ? 'macOS'
                : 'Linux'}
          </text>
          <text
            x="37.5"
            y="77"
            textAnchor="middle"
            fontSize="6.4"
            fontFamily="var(--font-mono)"
            fill={
              topology.sockets >= 2 && topology.numaMode === 'numa_unaware'
                ? 'var(--color-domain-5)'
                : 'var(--color-text-muted)'
            }
          >
            {topology.sockets >= 2
              ? topology.numaMode === 'numa_unaware'
                ? 'NUMA WARN'
                : 'NUMA OK'
              : topology.cpuSimdClass.toUpperCase()}
          </text>
        </g>

        {/* Short host bus between CPU and RAM */}
        <line
          x1="67"
          y1="53"
          x2="75"
          y2="53"
          stroke={isRamBottleneck ? 'var(--color-domain-5)' : 'var(--color-border)'}
          strokeWidth="2"
        />

        {/* 2. HOST RAM DIMM BANK (x=75..131, y=22..84) */}
        <g>
          <rect
            x="75"
            y="22"
            width="56"
            height="62"
            rx="5"
            fill="var(--color-bg-subtle)"
            stroke={isRamBottleneck ? 'var(--color-domain-5)' : 'var(--color-border)'}
            strokeWidth={isRamBottleneck ? '1.5' : '1.2'}
          />
          <text
            x="103"
            y="32"
            textAnchor="middle"
            fontSize="6.8"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            {Math.round(rig.hostRamGB)}G {topology.ramGen.replace('_6400', '').toUpperCase()}
          </text>
          {/* 3 mini vertical DIMM sticks with fill */}
          {[83, 98, 113].map((dx, i) => {
            const stickH = 26;
            const fillH = round1(stickH * ramFillRatio);
            return (
              <g key={`dimm-${i}`}>
                <rect
                  x={dx}
                  y="37"
                  width="10"
                  height={stickH}
                  rx="1.5"
                  fill="var(--color-bg-elevated)"
                  stroke="var(--color-border)"
                  strokeWidth="0.7"
                />
                {fillH > 0.5 && (
                  <rect
                    x={dx + 1}
                    y={round1(37 + stickH - fillH)}
                    width="8"
                    height={Math.max(1.5, round1(fillH - 0.5))}
                    rx="1"
                    fill={isRamBottleneck ? 'var(--color-domain-5)' : accent}
                    opacity="0.85"
                  />
                )}
                {/* Gold DIMM edge pins */}
                <rect x={dx + 1.5} y="63.5" width="7" height="2" rx="0.5" fill="var(--color-domain-5)" opacity="0.7" />
              </g>
            );
          })}
          <text
            x="103"
            y="77"
            textAnchor="middle"
            fontSize="6.5"
            fontFamily="var(--font-mono)"
            fill={isRamBottleneck ? 'var(--color-domain-5)' : 'var(--color-text-muted)'}
          >
            {Math.round(topology.effectiveHostRamBwGBs)} GB/s
          </text>
        </g>

        {/* 3. CENTER BUS WIRE + LINK BADGE (x=131..203) */}
        <g>
          <line
            x1="131"
            y1="53"
            x2="205"
            y2="53"
            stroke={wireStroke}
            strokeWidth={wireWidth}
            strokeDasharray={linkInfo.isSlow ? '4 2.5' : undefined}
          />
          <circle cx="133" cy="53" r="2.2" fill={wireStroke} />
          <circle cx="203" cy="53" r="2.2" fill={wireStroke} />
          <rect
            x="138"
            y="38"
            width="60"
            height="30"
            rx="5"
            fill="var(--color-bg-elevated)"
            stroke={wireStroke}
            strokeWidth="1"
          />
          <text
            x="168"
            y="50.5"
            textAnchor="middle"
            fontSize="7"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            {truncateText(linkInfo.label, 11)}
          </text>
          <text
            x="168"
            y="61.5"
            textAnchor="middle"
            fontSize="6.4"
            fontFamily="var(--font-mono)"
            fill={isLinkBottleneck || linkInfo.isSlow ? 'var(--color-domain-5)' : 'var(--color-text-muted)'}
          >
            {linkInfo.sub}
          </text>
        </g>

        {/* 4. RIGHT: ACCELERATOR / UNIFIED SOC / CPU-ONLY RACK (x=205..352, y=22..84) */}
        {topology.isCpuOnlyRig ? (
          <g>
            <rect
              x="205"
              y="22"
              width="147"
              height="62"
              rx="6"
              fill="var(--color-bg-subtle)"
              stroke="var(--color-border)"
              strokeWidth="1.2"
              strokeDasharray="4 2.5"
            />
            <text
              x="278.5"
              y="38"
              textAnchor="middle"
              fontSize="7.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-muted)"
            >
              PURE CPU EXECUTION
            </text>
            <text
              x="278.5"
              y="50"
              textAnchor="middle"
              fontSize="7"
              fontFamily="var(--font-display)"
              fill="var(--color-text-subtle)"
            >
              No discrete GPU installed
            </text>
            {/* Usable host RAM meter */}
            <rect
              x="217"
              y="59"
              width="123"
              height="8"
              rx="3"
              fill="var(--color-bg-elevated)"
              stroke="var(--color-border-subtle)"
              strokeWidth="0.8"
            />
            {ramFillRatio > 0 && (
              <rect
                x="218"
                y="60"
                width={round1(121 * ramFillRatio)}
                height="6"
                rx="2.5"
                fill="var(--color-domain-5)"
              />
            )}
            <text
              x="278.5"
              y="78"
              textAnchor="middle"
              fontSize="6.6"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-muted)"
            >
              {round1(topology.usableHostRamGB)}G usable RAM | {topology.storageSpec.shortLabel}
            </text>
          </g>
        ) : topology.isUnifiedRig && activeSlots.length > 0 ? (
          (() => {
            const slot = activeSlots[0];
            const fill = getSlotFillPct(slot.slotIndex);
            const barW = 123;
            const fillW = round1((barW * fill.pct) / 100);
            return (
              <g>
                <rect
                  x="205"
                  y="22"
                  width="147"
                  height="62"
                  rx="6"
                  fill="var(--color-bg-subtle)"
                  stroke={isGpuBottleneck ? accent : 'var(--color-border)'}
                  strokeWidth="1.4"
                />
                {/* Unified SoC die icon */}
                <rect
                  x="213"
                  y="30"
                  width="24"
                  height="24"
                  rx="3.5"
                  fill="var(--color-bg-elevated)"
                  stroke={accent}
                  strokeOpacity="0.7"
                  strokeWidth="1"
                />
                <text
                  x="225"
                  y="44.5"
                  textAnchor="middle"
                  fontSize="6.5"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                  fill={accent}
                >
                  SoC
                </text>
                <text
                  x="244"
                  y="39"
                  fontSize="8.2"
                  fontWeight="700"
                  fontFamily="var(--font-display)"
                  fill="var(--color-text)"
                >
                  {truncateText(slot.gpu.shortName, 17)}
                </text>
                <text
                  x="244"
                  y="50"
                  fontSize="6.8"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-muted)"
                >
                  {round1(slot.usableVramGB)}G unified | {slot.bandwidthGBs} GB/s
                </text>
                {/* Unified pool bar */}
                <rect
                  x="213"
                  y="60"
                  width={barW + 8}
                  height="8"
                  rx="3"
                  fill="var(--color-bg-elevated)"
                  stroke="var(--color-border-subtle)"
                  strokeWidth="0.7"
                />
                {fillW > 0 && (
                  <rect
                    x="214"
                    y="61"
                    width={round1(((barW + 6) * fill.pct) / 100)}
                    height="6"
                    rx="2"
                    fill={accent}
                  />
                )}
                <text
                  x="213"
                  y="78"
                  fontSize="6.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {simulation
                    ? `${round1(simulation.totalVramUsedGB)}G / ${round1(slot.usableVramGB)}G (${Math.round(fill.pct)}%)`
                    : `${Math.round(topology.power.loadWatts)}W load | Unified Pool`}
                </text>
              </g>
            );
          })()
        ) : activeSlots.length === 1 ? (
          (() => {
            const slot = activeSlots[0];
            const fill = getSlotFillPct(slot.slotIndex);
            const barW = 111;
            const fillW = round1((barW * fill.pct) / 100);
            return (
              <g>
                {/* PCIe finger edge */}
                <rect x="203" y="42" width="3" height="22" rx="0.8" fill="var(--color-domain-5)" opacity="0.85" />
                <rect
                  x="206"
                  y="22"
                  width="146"
                  height="62"
                  rx="6"
                  fill="var(--color-bg-subtle)"
                  stroke={isGpuBottleneck ? accent : 'var(--color-border)'}
                  strokeWidth="1.4"
                />
                {/* Dual GPU cooling fans */}
                <circle
                  cx="221"
                  cy="41"
                  r="8"
                  fill="var(--color-bg-elevated)"
                  stroke="var(--color-border)"
                  strokeWidth="1"
                />
                <circle cx="221" cy="41" r="2.2" fill={accent} opacity="0.75" />
                <circle
                  cx="221"
                  cy="63"
                  r="8"
                  fill="var(--color-bg-elevated)"
                  stroke="var(--color-border)"
                  strokeWidth="1"
                />
                <circle cx="221" cy="63" r="2.2" fill={accent} opacity="0.75" />

                <text
                  x="235"
                  y="36"
                  fontSize="8.2"
                  fontWeight="700"
                  fontFamily="var(--font-display)"
                  fill="var(--color-text)"
                >
                  {truncateText(slot.gpu.shortName, 17)}
                </text>
                <text
                  x="235"
                  y="47"
                  fontSize="6.7"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-muted)"
                >
                  {round1(slot.usableVramGB)}G usable | {slot.bandwidthGBs.toLocaleString()} GB/s
                </text>
                {/* VRAM fill bar */}
                <rect
                  x="235"
                  y="55"
                  width={barW}
                  height="8.5"
                  rx="3"
                  fill="var(--color-bg-elevated)"
                  stroke="var(--color-border-subtle)"
                  strokeWidth="0.7"
                />
                {fillW > 0 && (
                  <rect
                    x="236"
                    y="56"
                    width={Math.max(2, round1(((barW - 2) * fill.pct) / 100))}
                    height="6.5"
                    rx="2"
                    fill={fill.pct > 92 ? 'var(--color-domain-5)' : accent}
                  />
                )}
                <text
                  x="235"
                  y="76"
                  fontSize="6.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {simulation
                    ? `VRAM ${round1(simulation.totalVramUsedGB)}G (${Math.round(fill.pct)}%)`
                    : `${Math.round(topology.power.loadWatts)}W | ${topology.storageSpec.shortLabel}`}
                </text>
              </g>
            );
          })()
        ) : activeSlots.length === 2 ? (
          <g>
            {/* Inter-GPU bridge bar on right edge */}
            <line
              x1="348"
              y1="36"
              x2="348"
              y2="70"
              stroke={topology.hasNvlinkFabric ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
              strokeWidth={topology.hasNvlinkFabric ? '2.8' : '1.6'}
              strokeDasharray={topology.hasNvlinkFabric ? undefined : '2.5 2'}
            />
            {activeSlots.map((slot, idx) => {
              const y = idx === 0 ? 22 : 55;
              const fill = getSlotFillPct(slot.slotIndex);
              const dimmed = simulation ? !fill.isUsed : false;
              const barW = 114;
              return (
                <g key={`mini-gpu-${slot.slotIndex}`} opacity={dimmed ? 0.45 : 1}>
                  <rect x="203" y={y + 8} width="3" height="12" rx="0.6" fill="var(--color-domain-5)" opacity="0.8" />
                  <rect
                    x="206"
                    y={y}
                    width="139"
                    height="29"
                    rx="4.5"
                    fill="var(--color-bg-subtle)"
                    stroke={idx === 0 && isGpuBottleneck ? accent : 'var(--color-border)'}
                    strokeWidth="1.1"
                  />
                  <circle
                    cx="217"
                    cy={y + 14.5}
                    r="5.8"
                    fill="var(--color-bg-elevated)"
                    stroke="var(--color-border)"
                    strokeWidth="0.9"
                  />
                  <circle cx="217" cy={y + 14.5} r="1.8" fill={accent} opacity="0.75" />
                  <text
                    x="227"
                    y={y + 11}
                    fontSize="7.2"
                    fontWeight="700"
                    fontFamily="var(--font-display)"
                    fill="var(--color-text)"
                  >
                    G{idx}: {truncateText(slot.gpu.shortName, 14)}
                  </text>
                  <text
                    x="341"
                    y={y + 11}
                    textAnchor="end"
                    fontSize="6.4"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-muted)"
                  >
                    {round1(slot.usableVramGB)}G
                  </text>
                  <rect
                    x="227"
                    y={y + 16.5}
                    width={barW}
                    height="6"
                    rx="2"
                    fill="var(--color-bg-elevated)"
                  />
                  {fill.pct > 0 && (
                    <rect
                      x="227.5"
                      y={y + 17}
                      width={Math.max(2, round1(((barW - 1) * fill.pct) / 100))}
                      height="5"
                      rx="1.5"
                      fill={dimmed ? 'var(--color-text-subtle)' : accent}
                    />
                  )}
                </g>
              );
            })}
          </g>
        ) : (
          /* 3 to 8 GPUs compact rack stack */
          (() => {
            const first = activeSlots[0];
            const allSame = activeSlots.every((s) => s.gpu.id === first.gpu.id);
            const totalPct = simulation
              ? Math.min(100, Math.max(0, round1(simulation.utilizationPct)))
              : 0;
            const visibleCards = Math.min(4, activeSlots.length);
            return (
              <g>
                <rect
                  x="206"
                  y="22"
                  width="146"
                  height="62"
                  rx="6"
                  fill="var(--color-bg-subtle)"
                  stroke={isGpuBottleneck ? accent : 'var(--color-border)'}
                  strokeWidth="1.2"
                />
                <text
                  x="215"
                  y="35"
                  fontSize="7.6"
                  fontWeight="700"
                  fontFamily="var(--font-display)"
                  fill="var(--color-text)"
                >
                  {allSame
                    ? `${activeSlots.length}x ${truncateText(first.gpu.shortName, 14)}`
                    : `${activeSlots.length}x Mixed GPU Rack`}
                </text>
                <text
                  x="215"
                  y="45.5"
                  fontSize="6.6"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-muted)"
                >
                  {round1(topology.totalUsableVramGB)}G usable | {topology.hasNvlinkFabric ? 'NVLink' : 'PCIe P2P'}
                </text>
                {/* Mini rack card strips */}
                <g>
                  {Array.from({ length: visibleCards }).map((_, idx) => {
                    const slot = activeSlots[idx];
                    const fill = getSlotFillPct(slot.slotIndex);
                    const cx = 215 + idx * 32;
                    return (
                      <g key={`rack-mini-${slot.slotIndex}`}>
                        <rect
                          x={cx}
                          y="51"
                          width="27"
                          height="16"
                          rx="2.5"
                          fill="var(--color-bg-elevated)"
                          stroke="var(--color-border)"
                          strokeWidth="0.8"
                        />
                        {fill.pct > 0 && (
                          <rect
                            x={cx + 1}
                            y={round1(51 + 15 * (1 - fill.pct / 100))}
                            width="25"
                            height={Math.max(1.5, round1((15 * fill.pct) / 100))}
                            rx="1.5"
                            fill={fill.isUsed ? accent : 'var(--color-text-subtle)'}
                            opacity="0.7"
                          />
                        )}
                        <text
                          x={cx + 13.5}
                          y="61.5"
                          textAnchor="middle"
                          fontSize="6"
                          fontWeight="700"
                          fontFamily="var(--font-mono)"
                          fill="var(--color-text)"
                        >
                          G{idx}
                        </text>
                      </g>
                    );
                  })}
                </g>
                <text
                  x="215"
                  y="78"
                  fontSize="6.4"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {simulation
                    ? `Pool ${Math.round(totalPct)}% used (${simulation.usedSlotIndices.length}/${activeSlots.length} active)`
                    : `${Math.round(topology.power.loadWatts)}W load | ${topology.backendMode.toUpperCase()}`}
                </text>
              </g>
            );
          })()
        )}
      </svg>
    </div>
  );
}

export default RigMiniSchematic;
