// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useEffect, useMemo, useRef, useState } from 'react';
import {
  INFERENCE_ENGINE_CATALOG,
  round1,
  type InferenceEngineId,
  type ModelPreset,
} from '@lib/utils/llmVramEngine';
import {
  evaluateEngineEligibility,
  type ResolvedRigTopology,
  type RigSpec,
} from '@lib/utils/rigPhysicsEngine';

export interface RuntimeAssessmentOverlayProps {
  readonly rig: RigSpec;
  readonly topology: ResolvedRigTopology;
  readonly model: ModelPreset;
  readonly onComplete: () => void;
}

interface EngineBadgeStatus {
  readonly id: string;
  readonly label: string;
  readonly eligible: boolean;
}

const OVERLAY_STYLES = `
@keyframes assess-card-in {
  0% { opacity: 0; transform: translateY(10px) scale(0.97); }
  100% { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes assess-orbit {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
@keyframes assess-shimmer {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(220%); }
}
@keyframes assess-row-in {
  0% { opacity: 0.4; transform: translateX(-4px); }
  100% { opacity: 1; transform: translateX(0); }
}
@media (prefers-reduced-motion: no-preference) {
  .assess-card {
    animation: assess-card-in 240ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  .assess-orbit-ring {
    transform-origin: 20px 20px;
    animation: assess-orbit 1.8s linear infinite;
  }
  .assess-shimmer {
    animation: assess-shimmer 1.15s ease-in-out infinite;
  }
  .assess-row-active {
    animation: assess-row-in 200ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
}
`;

const PHASE_DURATION_MS = 280;
const COMPLETE_DELAY_MS = 1550;

function cleanGpuShort(shortName: string): string {
  return shortName.replace(/\s*\(\d+\s*GB\)\s*$/i, '').trim();
}

function summarizeRigSubtitle(rig: RigSpec, topology: ResolvedRigTopology): string {
  if (topology.isUnifiedRig && topology.activeGpuSlots[0]) {
    const slot = topology.activeGpuSlots[0];
    return `${cleanGpuShort(slot.gpu.shortName)} · ${Math.round(slot.rawVramGB)} GB Unified · ${slot.bandwidthGBs} GB/s`;
  }
  if (topology.isCpuOnlyRig) {
    return `${topology.cpuFamily.shortLabel} · ${Math.round(rig.hostRamGB)} GB ${topology.ramGen.toUpperCase()} (CPU only)`;
  }

  const counts = new Map<string, number>();
  for (const s of topology.activeGpuSlots) {
    const name = cleanGpuShort(s.gpu.shortName);
    counts.set(name, (counts.get(name) ?? 0) + 1);
  }
  const gpuSummary = Array.from(counts.entries())
    .map(([name, qty]) => (qty > 1 ? `${qty}x ${name}` : name))
    .join(' + ');

  return `${topology.cpuFamily.shortLabel} · ${gpuSummary} · ${Math.round(rig.hostRamGB)} GB ${topology.ramGen.toUpperCase()}`;
}

export function RuntimeAssessmentOverlay({
  rig,
  topology,
  model,
  onComplete,
}: RuntimeAssessmentOverlayProps) {
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;
  const completedRef = useRef(false);

  const [activePhase, setActivePhase] = useState<number>(0);
  const [progressPct, setProgressPct] = useState<number>(12);

  const finishOnce = () => {
    if (completedRef.current) return;
    completedRef.current = true;
    onCompleteRef.current();
  };

  useEffect(() => {
    if (
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    ) {
      finishOnce();
      return;
    }

    const timers: number[] = [];
    const progressMilestones = [24, 46, 68, 86, 100];

    for (let i = 1; i <= 4; i++) {
      timers.push(
        window.setTimeout(() => {
          setActivePhase(i);
          setProgressPct(progressMilestones[i]);
        }, i * PHASE_DURATION_MS),
      );
    }

    timers.push(
      window.setTimeout(() => {
        setProgressPct(24);
      }, 60),
    );

    timers.push(
      window.setTimeout(() => {
        finishOnce();
      }, COMPLETE_DELAY_MS),
    );

    return () => {
      for (const id of timers) window.clearTimeout(id);
    };
  }, []);

  // Dynamically evaluate every catalog engine against the user's exact topology
  const engineGroups = useMemo(() => {
    const check = (id: InferenceEngineId): EngineBadgeStatus => {
      const spec = INFERENCE_ENGINE_CATALOG.find((e) => e.id === id);
      const elig = evaluateEngineEligibility(topology, id);
      return {
        id,
        label: spec?.shortLabel ?? id,
        eligible: elig.eligible,
      };
    };

    const isApple =
      topology.isUnifiedRig &&
      topology.activeGpuSlots.every((s) => Boolean(s.gpu.isAppleSilicon));

    const localIds: InferenceEngineId[] = isApple
      ? ['mlx', 'llamacpp', 'ollama']
      : ['llamacpp', 'ik_llamacpp', 'ollama', 'exllamav3', 'ktransformers'];

    const localEngines = localIds.map(check);

    const streamingBadges: EngineBadgeStatus[] = isApple
      ? [
          { id: 'metal-zero-copy', label: 'Unified Metal zero-copy', eligible: true },
          {
            id: 'mtp-spec',
            label: model.mtpHeads > 0 ? 'MTP Speculative' : 'Group-64 MLX Quant',
            eligible: true,
          },
        ]
      : [
          check('strata'),
          check('basalt'),
          {
            id: 'spec-path',
            label: model.supportsDflash ? 'MTP / DFlash' : 'MTP Speculative',
            eligible: model.mtpHeads > 0 || model.supportsDflash,
          },
        ];

    const servingEngines: EngineBadgeStatus[] = (['vllm', 'sglang', 'trtllm'] as const).map(
      check,
    );

    const eligibleCount = INFERENCE_ENGINE_CATALOG.filter(
      (e) => evaluateEngineEligibility(topology, e.id).eligible,
    ).length;

    return {
      isApple,
      localEngines,
      streamingBadges,
      servingEngines,
      eligibleCount,
    };
  }, [topology, model]);

  const rigSubtitle = useMemo(() => summarizeRigSubtitle(rig, topology), [rig, topology]);

  const phases = useMemo(
    () => [
      {
        id: 'topology',
        title: topology.isUnifiedRig
          ? 'Inspecting unified SoC topology, memory headroom & bandwidth'
          : 'Inspecting hardware topology, VRAM headroom & PCIe/RAM bandwidth',
        badges: [
          {
            id: 'mem-pool',
            label: topology.isCpuOnlyRig
              ? `${round1(topology.usableHostRamGB)} GB Usable RAM`
              : `${round1(topology.totalUsableVramGB)} GB Usable ${topology.isUnifiedRig ? 'Unified' : 'VRAM'}`,
            eligible: true,
          },
          {
            id: 'ram-bw',
            label:
              topology.isUnifiedRig && topology.activeGpuSlots[0]
                ? `${topology.activeGpuSlots[0].bandwidthGBs.toLocaleString()} GB/s Unified`
                : `${round1(topology.effectiveHostRamBwGBs)} GB/s Host RAM`,
            eligible: true,
          },
        ],
      },
      {
        id: 'local',
        title: 'Testing local engines:',
        badges: engineGroups.localEngines,
      },
      {
        id: 'streaming',
        title: engineGroups.isApple
          ? 'Testing Apple Silicon memory & Metal paths:'
          : 'Testing MoE streaming & speculative paths:',
        badges: engineGroups.streamingBadges,
      },
      {
        id: 'serving',
        title: 'Testing serving engines:',
        badges: engineGroups.servingEngines,
      },
      {
        id: 'rank',
        title: 'Ranking optimal speed, quality & max-context setups',
        badges: [
          {
            id: 'eligible-summary',
            label: `${engineGroups.eligibleCount} of ${INFERENCE_ENGINE_CATALOG.length} runtimes compatible`,
            eligible: true,
          },
        ],
      },
    ],
    [topology, engineGroups],
  );

  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Simulating runtimes on your hardware"
      className="assess-card pointer-events-auto mx-auto w-[calc(100%-1.5rem)] max-w-xl rounded-2xl border border-[var(--color-border)] bg-[color-mix(in_srgb,var(--color-bg-elevated)_94%,transparent)] p-4 shadow-2xl backdrop-blur-2xl sm:p-5"
    >
      <style>{OVERLAY_STYLES}</style>

      {/* Header Row: Animated Radar Icon + Title + Quiet Skip Button */}
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 flex-1 items-center gap-3">
          <div className="relative flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)]">
            <svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true">
              <circle
                cx="20"
                cy="20"
                r="14"
                stroke="var(--color-accent)"
                strokeOpacity="0.24"
                strokeWidth="1.25"
              />
              <circle
                cx="20"
                cy="20"
                r="8.5"
                stroke="var(--color-accent)"
                strokeOpacity="0.35"
                strokeWidth="1.1"
                strokeDasharray="2.5 2.5"
              />
              <g className="assess-orbit-ring">
                <path
                  d="M20 6A14 14 0 0 1 34 20"
                  stroke="var(--color-accent)"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                />
                <circle cx="34" cy="20" r="2.4" fill="var(--color-accent-text)" />
              </g>
              <circle cx="20" cy="20" r="3" fill="var(--color-accent)" />
            </svg>
          </div>
          <div className="min-w-0 flex-1">
            <h2 className="whitespace-nowrap text-[15px] font-semibold tracking-tight text-[var(--color-text)] sm:text-base">
              Simulating Your Hardware...
            </h2>
            <p className="mt-0.5 break-words font-mono text-[11px] leading-snug text-[var(--color-text-muted)]">
              {model.shortName} on {rigSubtitle}
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={finishOnce}
          className="min-h-[28px] shrink-0 cursor-pointer rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-subtle)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
        >
          Skip
        </button>
      </div>

      {/* Smooth Live Progress Bar with Subtle Shimmer */}
      <div className="mt-4 flex items-center gap-2.5">
        <div className="relative h-2 flex-1 overflow-hidden rounded-full bg-[var(--color-bg)]">
          <div
            className="relative h-full overflow-hidden rounded-full bg-[var(--color-accent)] transition-[width] duration-300 ease-out"
            style={{ width: `${progressPct}%` }}
          >
            <span
              aria-hidden="true"
              className="assess-shimmer absolute inset-y-0 left-0 w-1/2 bg-gradient-to-r from-transparent via-white/35 to-transparent"
            />
          </div>
        </div>
        <span className="w-9 text-right font-mono text-[11px] font-semibold tabular-nums text-[var(--color-accent-text)]">
          {progressPct}%
        </span>
      </div>

      {/* Animated 5-Phase Live Engine Assessment Checklist */}
      <ol className="mt-4 flex flex-col gap-2.5">
        {phases.map((phase, idx) => {
          const isDone = idx < activePhase;
          const isCurrent = idx === activePhase;
          const isPending = idx > activePhase;

          return (
            <li
              key={phase.id}
              className={`rounded-xl border px-3 py-2 transition-all duration-200 ${
                isCurrent
                  ? 'assess-row-active border-[var(--color-accent)]/55 bg-[var(--color-bg)]'
                  : isDone
                    ? 'border-[var(--color-border-subtle)] bg-[var(--color-bg)]/70'
                    : 'border-transparent bg-[var(--color-bg)]/30 opacity-45'
              }`}
            >
              <div className="flex items-start gap-2.5">
                {/* Status Indicator */}
                <span
                  aria-hidden="true"
                  className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full ${
                    isDone
                      ? 'bg-[var(--color-domain-4)] text-white'
                      : isCurrent
                        ? 'border-2 border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                        : 'border border-[var(--color-border)] bg-[var(--color-bg-elevated)]'
                  }`}
                >
                  {isDone ? (
                    <svg width="10" height="10" viewBox="0 0 16 16" fill="none">
                      <path
                        d="M3.5 8.5L6.5 11.5L12.5 5"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  ) : isCurrent ? (
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--color-accent)]" />
                  ) : null}
                </span>

                <div className="min-w-0 flex-1">
                  <p
                    className={`text-xs leading-snug ${
                      isCurrent
                        ? 'font-semibold text-[var(--color-text)]'
                        : isDone
                          ? 'font-medium text-[var(--color-text-muted)]'
                          : 'text-[var(--color-text-subtle)]'
                    }`}
                  >
                    {phase.title}
                  </p>

                  {!isPending && phase.badges.length > 0 && (
                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {phase.badges.map((badge) => (
                        <span
                          key={badge.id}
                          className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                            badge.eligible
                              ? isDone
                                ? 'border-[var(--color-domain-4)]/35 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                                : 'border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                              : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-subtle)] opacity-75'
                          }`}
                        >
                          <span>{badge.label}</span>
                          {!badge.eligible && (
                            <span className="rounded bg-[var(--color-bg)] px-1 text-[9px] uppercase">
                              Skipped
                            </span>
                          )}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

export default RuntimeAssessmentOverlay;
