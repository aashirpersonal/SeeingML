import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  CACHE_PRESETS,
  PROVIDER_LIST,
  PROVIDER_PROFILES,
  createPresetBlocks,
  evaluatePrefixCache,
  parsePromptCacheParams,
  serializePromptCacheParams,
  type BlockCacheStatus,
  type CachePresetId,
  type PromptBlock,
  type ProviderId,
} from '@lib/utils/promptCachingEngine';
import { EmbedButton } from '@components/ui/EmbedButton';

export interface PromptPrefixCascadeLabProps {
  embedMode?: boolean;
}

type ExperienceMode = 'guided' | 'sandbox';

interface GuidedStepSpec {
  readonly id: number;
  readonly pill: string;
  readonly badge: string;
  readonly title: string;
  readonly summary: string;
  readonly promptHint: string;
  readonly preset: CachePresetId;
  readonly provider: ProviderId;
  readonly turns: number;
}

const GUIDED_STEPS: readonly GuidedStepSpec[] = [
  {
    id: 0,
    pill: '1. 10x Bill Mystery',
    badge: 'Step 1 of 4 · The Bug',
    title: 'Why is this 19K-token agent prompt costing nearly 10x more than expected?',
    summary:
      'A tiny 40-token Current Time chip sits at Block 1. Because it changes every second, the LLM prefix scanner fails at Token 0 and forces all 19K static tokens below it to recompute from scratch.',
    promptHint:
      'Click "Move Dynamic Chip to Bottom" below, or drag / arrow the red block down past Chat History to watch the wall snap green.',
    preset: 'timestamp-top',
    provider: 'anthropic-5m',
    turns: 8,
  },
  {
    id: 1,
    pill: '2. The Domino Rule',
    badge: 'Step 2 of 4 · Prefix Cascade',
    title: 'One changed block knocks down every block below it',
    summary:
      'Prompt caching only reuses an exact uninterrupted prefix starting from Token 0. Everything ABOVE the first edit stays cached; the edit itself and EVERY block below it turn into a full-price cache miss.',
    promptHint:
      'Test moving the dynamic block to Position 1 vs Position 3 vs the Bottom, or click the real-world bug presets to see how much prefix survives.',
    preset: 'add-tool',
    provider: 'anthropic-5m',
    turns: 8,
  },
  {
    id: 2,
    pill: '3. Cache Breakpoints',
    badge: 'Step 3 of 4 · Provider Rules',
    title: 'Explicit cache_control markers vs. Automatic Prefix Matching',
    summary:
      'Anthropic Claude and AWS Bedrock let you pin up to 4 explicit cache_control breakpoints (one after Codebase Docs, one after Prior Chat History). OpenAI and Gemini automatically cache any matching prefix above 1,024 to 2,048 tokens.',
    promptHint:
      'Toggle the "BP" pin buttons on static blocks below, then switch between Claude 5m and OpenAI Auto to compare.',
    preset: 'optimal-static-first',
    provider: 'anthropic-5m',
    turns: 8,
  },
  {
    id: 3,
    pill: '4. Prompt Architect Sandbox',
    badge: 'Step 4 of 4 · Full Sandbox',
    title: 'Design your production prompt stack and forecast monthly savings',
    summary:
      'Reorder any block, toggle breakpoints, compare all 5 provider profiles, and dial session turns and daily volume to calculate exact monthly bill savings and TTFT speedups.',
    promptHint:
      'Use "Copy Share Link" to bookmark or send your exact prompt stack configuration to a teammate.',
    preset: 'optimal-static-first',
    provider: 'anthropic-5m',
    turns: 8,
  },
];

function formatTokens(tokens: number): string {
  if (tokens >= 1000) {
    return `${(tokens / 1000).toFixed(tokens % 1000 === 0 ? 0 : 1)}K`;
  }
  return `${tokens}`;
}

function formatUsd(amount: number): string {
  if (amount >= 100) return `$${Math.round(amount).toLocaleString()}`;
  if (amount >= 1) return `$${amount.toFixed(2)}`;
  if (amount >= 0.01) return `$${amount.toFixed(3)}`;
  return `$${amount.toFixed(4)}`;
}

function statusTheme(status: BlockCacheStatus): {
  border: string;
  bg: string;
  badgeBg: string;
  badgeBorder: string;
  badgeText: string;
  svgFill: string;
  svgStroke: string;
} {
  switch (status) {
    case 'hit':
      return {
        border: 'var(--color-domain-4)',
        bg: 'color-mix(in srgb, var(--color-domain-4) 11%, var(--color-bg-subtle))',
        badgeBg: 'color-mix(in srgb, var(--color-domain-4) 20%, var(--color-bg))',
        badgeBorder: 'var(--color-domain-4)',
        badgeText: 'var(--color-domain-4)',
        svgFill: 'var(--color-domain-4)',
        svgStroke: 'var(--color-domain-4)',
      };
    case 'poison-breaker':
      return {
        border: 'var(--color-domain-6)',
        bg: 'color-mix(in srgb, var(--color-domain-6) 18%, var(--color-bg-subtle))',
        badgeBg: 'var(--color-domain-6)',
        badgeBorder: 'var(--color-domain-6)',
        badgeText: '#ffffff',
        svgFill: 'var(--color-domain-6)',
        svgStroke: 'var(--color-domain-6)',
      };
    case 'miss-cascade':
      return {
        border: 'color-mix(in srgb, var(--color-domain-6) 70%, var(--color-border))',
        bg: 'color-mix(in srgb, var(--color-domain-6) 8%, var(--color-bg-subtle))',
        badgeBg: 'color-mix(in srgb, var(--color-domain-6) 16%, var(--color-bg))',
        badgeBorder: 'color-mix(in srgb, var(--color-domain-6) 65%, var(--color-border))',
        badgeText: 'var(--color-domain-6)',
        svgFill: 'color-mix(in srgb, var(--color-domain-6) 65%, var(--color-bg-elevated))',
        svgStroke: 'var(--color-domain-6)',
      };
    case 'unmarked-static':
    case 'below-threshold':
      return {
        border: 'var(--color-domain-5)',
        bg: 'color-mix(in srgb, var(--color-domain-5) 10%, var(--color-bg-subtle))',
        badgeBg: 'color-mix(in srgb, var(--color-domain-5) 18%, var(--color-bg))',
        badgeBorder: 'var(--color-domain-5)',
        badgeText: 'var(--color-domain-5)',
        svgFill: 'var(--color-domain-5)',
        svgStroke: 'var(--color-domain-5)',
      };
    case 'dynamic-tail':
    default:
      return {
        border: 'var(--color-border)',
        bg: 'var(--color-bg-subtle)',
        badgeBg: 'var(--color-bg-elevated)',
        badgeBorder: 'var(--color-border)',
        badgeText: 'var(--color-text-muted)',
        svgFill: 'var(--color-text-subtle)',
        svgStroke: 'var(--color-border)',
      };
  }
}

export function PromptPrefixCascadeLab({ embedMode = false }: PromptPrefixCascadeLabProps) {
  const [experience, setExperience] = useState<ExperienceMode>('guided');
  const [stepIndex, setStepIndex] = useState<number>(0);
  const [activePreset, setActivePreset] = useState<CachePresetId>('timestamp-top');
  const [providerId, setProviderId] = useState<ProviderId>('anthropic-5m');
  const [blocks, setBlocks] = useState<PromptBlock[]>(() => createPresetBlocks('timestamp-top'));
  const [turns, setTurns] = useState<number>(8);
  const [sessionsPerDay, setSessionsPerDay] = useState<number>(500);
  const [copyFeedback, setCopyFeedback] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [liveAnnouncement, setLiveAnnouncement] = useState<string>('');
  const [prefersReducedMotion, setPrefersReducedMotion] = useState<boolean>(false);

  // Pointer drag state (single pointer tracking + midpoint drop index)
  const [dragState, setDragState] = useState<{
    pointerId: number;
    dragIndex: number;
    dropTargetIndex: number;
    offsetY: number;
    startY: number;
  } | null>(null);

  const listRef = useRef<HTMLOListElement | null>(null);
  const itemRefs = useRef<Map<string, HTMLLIElement>>(new Map());
  const copyTimerRef = useRef<number | null>(null);

  const turnsSliderId = useId();
  const sessionsSliderId = useId();
  const ribbonPatternId = useId();

  const currentStep = GUIDED_STEPS[stepIndex] ?? GUIDED_STEPS[0];
  const showBreakpointsUi =
    experience === 'sandbox' || stepIndex >= 2 || PROVIDER_PROFILES[providerId].explicitBreakpoints;

  // Respect prefers-reduced-motion
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setPrefersReducedMotion(mq.matches);
    const handler = (e: MediaQueryListEvent) => setPrefersReducedMotion(e.matches);
    mq.addEventListener('change', handler);
    return () => mq.removeEventListener('change', handler);
  }, []);

  // Restore shareable URL parameters on initial client mount
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const parsed = parsePromptCacheParams(window.location.search);
    if (!parsed.provider && !parsed.poison && !parsed.order && !parsed.turns) return;

    const targetPreset: CachePresetId = parsed.poison ?? 'timestamp-top';
    let initialBlocks = createPresetBlocks(targetPreset);
    if (parsed.order) {
      const byId = new Map(initialBlocks.map((b) => [b.id, b]));
      const reordered = parsed.order
        .map((id) => byId.get(id))
        .filter((b): b is PromptBlock => Boolean(b));
      if (reordered.length === initialBlocks.length) {
        initialBlocks = reordered;
      }
    }

    setActivePreset(targetPreset);
    setBlocks(initialBlocks);
    if (parsed.provider) setProviderId(parsed.provider);
    if (parsed.turns) setTurns(parsed.turns);
    setExperience('sandbox');
    setStepIndex(3);
  }, []);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const evaluation = useMemo(
    () => evaluatePrefixCache(blocks, providerId, turns, sessionsPerDay),
    [blocks, providerId, turns, sessionsPerDay],
  );

  const applyPreset = useCallback((preset: CachePresetId, announce = true) => {
    setActivePreset(preset);
    setBlocks(createPresetBlocks(preset));
    if (announce) {
      const spec = CACHE_PRESETS.find((p) => p.id === preset);
      if (spec) setLiveAnnouncement(`Loaded preset: ${spec.label}.`);
    }
  }, []);

  const goToStep = useCallback((nextIdx: number) => {
    const clamped = Math.max(0, Math.min(GUIDED_STEPS.length - 1, nextIdx));
    const step = GUIDED_STEPS[clamped];
    setStepIndex(clamped);
    setExperience('guided');
    setActivePreset(step.preset);
    setBlocks(createPresetBlocks(step.preset));
    setProviderId(step.provider);
    setTurns(step.turns);
    setLiveAnnouncement(`Moved to ${step.badge}: ${step.title}`);
  }, []);

  const moveBlock = useCallback((fromIndex: number, toIndex: number) => {
    setBlocks((prev) => {
      if (
        fromIndex < 0 ||
        fromIndex >= prev.length ||
        toIndex < 0 ||
        toIndex >= prev.length ||
        fromIndex === toIndex
      ) {
        return prev;
      }
      const next = [...prev];
      const [moved] = next.splice(fromIndex, 1);
      next.splice(toIndex, 0, moved);
      setLiveAnnouncement(
        `Moved ${moved.shortLabel} from position ${fromIndex + 1} to position ${toIndex + 1}.`,
      );
      return next;
    });
  }, []);

  const moveDynamicToBottom = useCallback(() => {
    setBlocks((prev) => {
      const staticBlocks = prev.filter((b) => !b.isDynamic);
      const dynamicBlocks = prev.filter((b) => b.isDynamic);
      const next = [...staticBlocks, ...dynamicBlocks];
      // Ensure at least one static breakpoint exists when fixing in explicit mode
      const hasBp = next.some((b) => !b.isDynamic && b.hasBreakpoint);
      if (!hasBp && staticBlocks.length > 0) {
        const lastStaticIdx = staticBlocks.length - 1;
        next[lastStaticIdx] = { ...next[lastStaticIdx], hasBreakpoint: true };
      }
      return next;
    });
    setActivePreset('optimal-static-first');
    setLiveAnnouncement(
      'Moved dynamic blocks to the bottom. Static prefix snapped into a full cache hit.',
    );
  }, []);

  const placeDynamicAt = useCallback((targetPos: number) => {
    setBlocks((prev) => {
      const dynIdx = prev.findIndex((b) => b.id === 'dynamic-meta' || b.isDynamic);
      if (dynIdx === -1) return prev;
      const next = [...prev];
      const [item] = next.splice(dynIdx, 1);
      const clamped = Math.max(0, Math.min(next.length, targetPos));
      next.splice(clamped, 0, item);
      setLiveAnnouncement(`Placed ${item.shortLabel} at Block ${clamped + 1}.`);
      return next;
    });
  }, []);

  const toggleBreakpoint = useCallback((blockId: string) => {
    setBlocks((prev) => {
      const target = prev.find((b) => b.id === blockId);
      if (!target || target.isDynamic) return prev;
      const currentCount = prev.filter((b) => b.hasBreakpoint).length;
      const nextVal = !target.hasBreakpoint;
      if (nextVal && currentCount >= 4) {
        setLiveAnnouncement('Maximum of 4 explicit cache breakpoints reached.');
        return prev;
      }
      setLiveAnnouncement(
        `${nextVal ? 'Added' : 'Removed'} cache_control breakpoint on ${target.shortLabel}.`,
      );
      return prev.map((b) => (b.id === blockId ? { ...b, hasBreakpoint: nextVal } : b));
    });
  }, []);

  // Pointer drag handlers scoped strictly to the drag handle
  const computeDropIndexFromClientY = useCallback(
    (clientY: number, dragIndex: number): number => {
      let targetIdx = blocks.length - 1;
      for (let i = 0; i < blocks.length; i++) {
        const el = itemRefs.current.get(blocks[i].id);
        if (!el) continue;
        const rect = el.getBoundingClientRect();
        const midY = rect.top + rect.height / 2;
        if (clientY < midY) {
          targetIdx = i;
          break;
        }
      }
      return Math.max(0, Math.min(blocks.length - 1, targetIdx ?? dragIndex));
    },
    [blocks],
  );

  const handleDragPointerDown = useCallback(
    (e: React.PointerEvent<HTMLButtonElement>, index: number) => {
      if (e.button !== 0) return;
      if (dragState !== null) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      setDragState({
        pointerId: e.pointerId,
        dragIndex: index,
        dropTargetIndex: index,
        offsetY: 0,
        startY: e.clientY,
      });
    },
    [dragState],
  );

  const handleDragPointerMove = useCallback(
    (e: React.PointerEvent<HTMLButtonElement>) => {
      if (!dragState || e.pointerId !== dragState.pointerId) return;
      const offsetY = e.clientY - dragState.startY;
      const dropTargetIndex = computeDropIndexFromClientY(e.clientY, dragState.dragIndex);
      setDragState((prev) => (prev ? { ...prev, offsetY, dropTargetIndex } : null));
    },
    [dragState, computeDropIndexFromClientY],
  );

  const finishDrag = useCallback(
    (e: React.PointerEvent<HTMLButtonElement>, commit: boolean) => {
      if (!dragState || e.pointerId !== dragState.pointerId) return;
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // Ignore capture release errors
      }
      const { dragIndex, dropTargetIndex } = dragState;
      setDragState(null);
      if (commit && dragIndex !== dropTargetIndex) {
        moveBlock(dragIndex, dropTargetIndex);
      }
    },
    [dragState, moveBlock],
  );

  // Allow Escape to cancel an active drag
  useEffect(() => {
    if (!dragState) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setDragState(null);
        setLiveAnnouncement('Drag cancelled. Block returned to its original position.');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [dragState]);

  const handleCopyShareLink = useCallback(async () => {
    if (typeof window === 'undefined') return;
    const query = serializePromptCacheParams({
      provider: providerId,
      poison: activePreset,
      order: blocks.map((b) => b.id),
      turns,
    });
    const shareUrl = `${window.location.origin}${window.location.pathname}?${query}#prefix-cascade`;
    let ok = false;
    try {
      await navigator.clipboard.writeText(shareUrl);
      ok = true;
    } catch {
      try {
        const ta = document.createElement('textarea');
        ta.value = shareUrl;
        ta.setAttribute('readonly', '');
        ta.style.cssText = 'position:fixed;opacity:0;pointer-events:none';
        document.body.append(ta);
        ta.select();
        ok = document.execCommand('copy');
        ta.remove();
      } catch {
        ok = false;
      }
    }
    setCopyFeedback(ok ? 'copied' : 'failed');
    setLiveAnnouncement(ok ? 'Share link copied to clipboard.' : 'Could not copy share link.');
    if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    copyTimerRef.current = window.setTimeout(() => setCopyFeedback('idle'), 2200);
  }, [providerId, activePreset, blocks, turns]);

  // SVG Proportional Token Ribbon Layout (640px wide, minimum visual width 12px so 40-tok chip is clearly visible)
  const ribbonSegments = useMemo(() => {
    const W = 620;
    const minW = 14;
    const rawWidths = evaluation.evaluatedBlocks.map((eb) =>
      Math.max(minW, (eb.block.tokens / Math.max(1, evaluation.totalInputTokens)) * W),
    );
    const totalRaw = rawWidths.reduce((a, b) => a + b, 0);
    const scale = W / totalRaw;
    let x = 10;
    return evaluation.evaluatedBlocks.map((eb, idx) => {
      const w = Number((rawWidths[idx] * scale).toFixed(2));
      const seg = { ...eb, x: Number(x.toFixed(2)), w };
      x += w;
      return seg;
    });
  }, [evaluation]);

  const costBarMax = Math.max(evaluation.baselineInputCostUsd, evaluation.cachedInputCostUsd, 0.001);
  const baselineBarPct = Number(((evaluation.baselineInputCostUsd / costBarMax) * 100).toFixed(1));
  const cachedBarPct = Number(((evaluation.cachedInputCostUsd / costBarMax) * 100).toFixed(1));

  const billMultiplier =
    evaluation.hitTurnCachedInputUsd > 0
      ? Number((evaluation.hitTurnBaselineInputUsd / evaluation.hitTurnCachedInputUsd).toFixed(1))
      : 1;

  return (
    <section
      aria-label="Prompt Caching Prefix Domino Wall Interactive Lab"
      className={`not-prose my-6 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] shadow-sm ${
        dragState ? 'cursor-grabbing select-none' : ''
      }`}
    >
      {/* ── Top Header & Mode Switcher ── */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            LAB 1 · PREFIX DOMINO WALL
          </span>

          <div
            role="group"
            aria-label="Lab experience mode"
            className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5"
          >
            <button
              type="button"
              aria-pressed={experience === 'guided'}
              onClick={() => setExperience('guided')}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                experience === 'guided'
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Guided Story
            </button>
            <button
              type="button"
              aria-pressed={experience === 'sandbox'}
              onClick={() => {
                setExperience('sandbox');
                setStepIndex(3);
              }}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                experience === 'sandbox'
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Free Sandbox
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleCopyShareLink}
            className="inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            <span>{copyFeedback === 'copied' ? 'Link Copied!' : 'Copy Share Link'}</span>
          </button>

          {!embedMode && (
            <EmbedButton
              embedId="prompt-caching-lab"
              title="Prompt Caching Prefix Domino Wall"
              canonicalUrl="https://seeingml.com/learn/prompt-caching/"
              compactHeight={740}
              standardHeight={880}
              tallHeight={1040}
              size="sm"
            />
          )}
        </div>
      </div>

      {/* Screen-reader polite status region */}
      <div role="status" aria-live="polite" className="sr-only">
        {liveAnnouncement}
      </div>

      {/* ── Secondary Strip: Guided 4-Step Rail OR Sandbox Provider Bar ── */}
      {experience === 'guided' ? (
        <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3 sm:px-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Guided steps">
              {GUIDED_STEPS.map((st) => {
                const active = st.id === stepIndex;
                const visited = st.id < stepIndex;
                return (
                  <button
                    key={st.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => goToStep(st.id)}
                    className={`min-h-[32px] cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : visited
                          ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/10 text-[var(--color-text)] hover:border-[var(--color-accent)]'
                          : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {st.pill}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={stepIndex === 0}
                onClick={() => goToStep(stepIndex - 1)}
                className="min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                Prev
              </button>
              <button
                type="button"
                onClick={() =>
                  stepIndex < GUIDED_STEPS.length - 1
                    ? goToStep(stepIndex + 1)
                    : setExperience('sandbox')
                }
                className="min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {stepIndex < GUIDED_STEPS.length - 1 ? 'Next Step ->' : 'Open Full Sandbox ->'}
              </button>
            </div>
          </div>

          <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5">
            <div className="flex flex-wrap items-baseline gap-2">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                {currentStep.badge}
              </span>
              <span className="text-sm font-semibold text-[var(--color-text)]">
                {currentStep.title}
              </span>
            </div>
            <div className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)]">
              {currentStep.summary}{' '}
              <span className="font-medium text-[var(--color-text)]">{currentStep.promptHint}</span>
            </div>
          </div>
        </div>
      ) : null}

      {/* ── Quick Actions & Real-World Bug Presets Row ── */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-4 py-2.5 sm:px-5">
        <div className="flex flex-wrap items-center gap-1.5">
          {evaluation.isPoisonedLayout && (
            <button
              type="button"
              onClick={moveDynamicToBottom}
              className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-domain-4)] bg-[var(--color-domain-4)] px-3.5 py-1.5 text-xs font-bold text-white shadow-sm transition-opacity hover:opacity-90 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span>Move Dynamic Chip to Bottom</span>
              <span aria-hidden="true">↓</span>
            </button>
          )}

          {stepIndex === 1 && experience === 'guided' && (
            <div
              role="group"
              aria-label="Quick domino position tests"
              className="inline-flex flex-wrap items-center gap-1"
            >
              {[
                { label: 'Put Dynamic at #1', pos: 0 },
                { label: 'Put Dynamic at #3', pos: 2 },
                { label: 'Put Dynamic at Bottom', pos: 5 },
              ].map((opt) => (
                <button
                  key={opt.label}
                  type="button"
                  onClick={() => placeDynamicAt(opt.pos)}
                  className="min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* 1-Click Break My Cache Real-World Presets */}
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Real-world prompt bug presets">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Scenarios:
          </span>
          {CACHE_PRESETS.map((preset) => {
            const isCurrent = activePreset === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                aria-pressed={isCurrent}
                onClick={() => applyPreset(preset.id)}
                className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 text-[11px] font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  isCurrent
                    ? preset.id === 'optimal-static-first'
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15 text-[var(--color-text)]'
                      : 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)]/15 text-[var(--color-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {preset.shortLabel}
              </button>
            );
          })}
        </div>
      </div>

      {/* ── Main Wide-Stage Grid: Prompt Stack (Left 7 cols) + Live Bill & Economics (Right 5 cols) ── */}
      <div className="grid grid-cols-1 gap-5 p-4 sm:p-5 lg:grid-cols-12">
        {/* LEFT COLUMN: Proportional Ribbon + Tactile Reorderable Prompt Stack */}
        <div className="flex flex-col gap-4 lg:col-span-7">
          {/* Proportional Token Prefix Scanner Ribbon (SVG) */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="font-mono font-semibold text-[var(--color-text)]">
                Token Prefix Scanner (Token 0 -&gt; {formatTokens(evaluation.totalInputTokens)})
              </span>
              <span
                className="font-mono font-semibold"
                style={{
                  color: evaluation.isPoisonedLayout
                    ? 'var(--color-domain-6)'
                    : evaluation.cachedReadTokens > 0
                      ? 'var(--color-domain-4)'
                      : 'var(--color-domain-5)',
                }}
              >
                {evaluation.isPoisonedLayout
                  ? `BROKEN AT BLOCK ${evaluation.breakIndex + 1} (${formatTokens(evaluation.wastedStaticTokens)} static wasted)`
                  : evaluation.cachedReadTokens > 0
                    ? `${formatTokens(evaluation.cachedReadTokens)} CACHED (${evaluation.cachedPrefixPct}%)`
                    : '0 TOKENS CACHED'}
              </span>
            </div>

            <svg
              role="img"
              aria-label={`Proportional token bar showing ${formatTokens(evaluation.cachedReadTokens)} cached tokens out of ${formatTokens(evaluation.totalInputTokens)} total prompt tokens.`}
              viewBox="0 0 640 58"
              className="h-auto w-full overflow-visible"
            >
              <defs>
                <pattern
                  id={ribbonPatternId}
                  width="8"
                  height="8"
                  patternUnits="userSpaceOnUse"
                  patternTransform="rotate(45)"
                >
                  <line
                    x1="0"
                    y1="0"
                    x2="0"
                    y2="8"
                    stroke="var(--color-domain-6)"
                    strokeWidth="2.5"
                    strokeOpacity="0.45"
                  />
                </pattern>
              </defs>

              {/* Background rail */}
              <rect
                x="10"
                y="14"
                width="620"
                height="26"
                rx="6"
                fill="var(--color-bg-elevated)"
                stroke="var(--color-border)"
                strokeWidth="1"
              />

              {/* Proportional block slices */}
              {ribbonSegments.map((seg) => {
                const st = statusTheme(seg.status);
                const showInlineLabel = seg.w >= 54;
                return (
                  <g key={seg.block.id}>
                    <rect
                      x={seg.x}
                      y="14"
                      width={Math.max(2, seg.w - 1.5)}
                      height="26"
                      rx="4"
                      fill={seg.status === 'miss-cascade' ? `url(#${ribbonPatternId})` : st.svgFill}
                      fillOpacity={
                        seg.status === 'hit'
                          ? 0.85
                          : seg.status === 'poison-breaker'
                            ? 0.95
                            : seg.status === 'miss-cascade'
                              ? 1
                              : 0.4
                      }
                      stroke={st.svgStroke}
                      strokeWidth={seg.status === 'poison-breaker' ? 2 : 1}
                    />
                    {showInlineLabel && (
                      <text
                        x={Number((seg.x + seg.w / 2).toFixed(1))}
                        y="31"
                        textAnchor="middle"
                        fontSize="10"
                        fontWeight="700"
                        fontFamily="var(--font-mono)"
                        fill={
                          seg.status === 'hit' || seg.status === 'poison-breaker'
                            ? '#ffffff'
                            : 'var(--color-text)'
                        }
                      >
                        {formatTokens(seg.block.tokens)}
                      </text>
                    )}
                    {/* Breakpoint tick marker on top of ribbon */}
                    {evaluation.provider.explicitBreakpoints &&
                      seg.block.hasBreakpoint &&
                      !seg.block.isDynamic && (
                        <g>
                          <line
                            x1={Number((seg.x + seg.w - 1).toFixed(1))}
                            y1="8"
                            x2={Number((seg.x + seg.w - 1).toFixed(1))}
                            y2="46"
                            stroke="var(--color-accent)"
                            strokeWidth="2"
                            strokeDasharray="3 2"
                          />
                          <circle
                            cx={Number((seg.x + seg.w - 1).toFixed(1))}
                            cy="8"
                            r="3.5"
                            fill="var(--color-accent)"
                          />
                        </g>
                      )}
                  </g>
                );
              })}

              {/* Poison break lightning indicator */}
              {evaluation.isPoisonedLayout &&
                ribbonSegments[evaluation.breakIndex] && (() => {
                  const brk = ribbonSegments[evaluation.breakIndex];
                  const bx = Number((brk.x + brk.w / 2).toFixed(1));
                  return (
                    <g>
                      <line
                        x1={bx}
                        y1="4"
                        x2={bx}
                        y2="52"
                        stroke="var(--color-domain-6)"
                        strokeWidth="2"
                      />
                      <circle cx={bx} cy="4" r="3.5" fill="var(--color-domain-6)" />
                    </g>
                  );
                })()}

              {/* Bottom token scale ticks */}
              <text x="10" y="54" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                Token 0
              </text>
              <text
                x="320"
                y="54"
                textAnchor="middle"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {evaluation.cachedReadTokens > 0
                  ? `Prefix cached through token ${evaluation.cachedReadTokens.toLocaleString()}`
                  : 'Prefix stops immediately at first dynamic token'}
              </text>
              <text
                x="630"
                y="54"
                textAnchor="end"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {evaluation.totalInputTokens.toLocaleString()} tok
              </text>
            </svg>
          </div>

          {/* Interactive Reorderable Prompt Block Stack */}
          <div>
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Prompt Stack (Top = Token 0 · Drag Handle or Use Arrows)
              </h3>
              {evaluation.provider.explicitBreakpoints && (
                <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                  Breakpoints: {evaluation.activeBreakpointCount}/{evaluation.provider.maxBreakpoints}
                </span>
              )}
            </div>

            <ol
              ref={listRef}
              style={{ listStyle: 'none', paddingLeft: 0, margin: 0, maxWidth: 'none' }}
              className="relative m-0 flex list-none flex-col gap-2 p-0"
              role="list"
            >
              {evaluation.evaluatedBlocks.map((eb) => {
                const { block, index, status, statusLabel } = eb;
                const st = statusTheme(status);
                const isDraggingThis = dragState?.dragIndex === index;
                const showDropBefore =
                  dragState !== null &&
                  dragState.dropTargetIndex === index &&
                  dragState.dragIndex > index;
                const showDropAfter =
                  dragState !== null &&
                  dragState.dropTargetIndex === index &&
                  dragState.dragIndex < index;

                const tokenSharePct = Math.max(
                  3,
                  Math.round((block.tokens / Math.max(1, evaluation.totalInputTokens)) * 100),
                );

                return (
                  <li
                    key={block.id}
                    ref={(el) => {
                      if (el) itemRefs.current.set(block.id, el);
                      else itemRefs.current.delete(block.id);
                    }}
                    style={{
                      listStyle: 'none',
                      margin: 0,
                      borderColor: st.border,
                      backgroundColor: st.bg,
                      transform: isDraggingThis
                        ? `translateY(${dragState.offsetY}px) scale(1.015)`
                        : undefined,
                      zIndex: isDraggingThis ? 30 : undefined,
                      transition:
                        isDraggingThis || prefersReducedMotion
                          ? 'none'
                          : 'border-color 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease',
                    }}
                    className={`relative rounded-[var(--radius-lg)] border px-2.5 py-2.5 sm:px-3 ${
                      isDraggingThis ? 'shadow-xl ring-2 ring-[var(--color-accent)]' : ''
                    }`}
                  >
                    {/* Explicit drop destination line above/below item */}
                    {showDropBefore && (
                      <div
                        aria-hidden="true"
                        className="pointer-events-none absolute -top-1.5 right-2 left-2 h-1 rounded-full bg-[var(--color-accent)]"
                      />
                    )}
                    {showDropAfter && (
                      <div
                        aria-hidden="true"
                        className="pointer-events-none absolute right-2 -bottom-1.5 left-2 h-1 rounded-full bg-[var(--color-accent)]"
                      />
                    )}

                    <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-2 sm:gap-3">
                      {/* Dedicated Drag Handle */}
                      <button
                        type="button"
                        aria-label={`Drag ${block.shortLabel} to reorder (position ${index + 1} of ${blocks.length})`}
                        onPointerDown={(e) => handleDragPointerDown(e, index)}
                        onPointerMove={handleDragPointerMove}
                        onPointerUp={(e) => finishDrag(e, true)}
                        onPointerCancel={(e) => finishDrag(e, false)}
                        className={`drag-handle flex min-h-[36px] min-w-[30px] items-center justify-center rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                          isDraggingThis ? 'dragging border-[var(--color-accent)] text-[var(--color-text)]' : ''
                        }`}
                      >
                        <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                          <circle cx="5.5" cy="3.5" r="1.3" />
                          <circle cx="10.5" cy="3.5" r="1.3" />
                          <circle cx="5.5" cy="8" r="1.3" />
                          <circle cx="10.5" cy="8" r="1.3" />
                          <circle cx="5.5" cy="12.5" r="1.3" />
                          <circle cx="10.5" cy="12.5" r="1.3" />
                        </svg>
                      </button>

                      {/* Block Details & Status */}
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-mono text-[10px] font-bold text-[var(--color-text-subtle)]">
                            #{index + 1}
                          </span>
                          <span className="truncate text-xs font-bold text-[var(--color-text)] sm:text-sm">
                            {block.label}
                          </span>
                          <span className="rounded bg-[var(--color-bg)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-text-muted)]">
                            {formatTokens(block.tokens)} tok
                          </span>
                          <span
                            style={{
                              backgroundColor: st.badgeBg,
                              borderColor: st.badgeBorder,
                              color: st.badgeText,
                            }}
                            className="rounded-full border px-2 py-0.5 font-mono text-[9.5px] font-bold tracking-wide"
                          >
                            {statusLabel}
                          </span>
                        </div>

                        <div className="mt-0.5 truncate font-mono text-[11px] leading-snug text-[var(--color-text-subtle)]">
                          {block.isDynamic && block.dynamicReason ? block.dynamicReason : block.sampleText}
                        </div>

                        {/* Mini proportional token bar */}
                        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)]">
                          <div
                            style={{
                              width: `${tokenSharePct}%`,
                              backgroundColor: st.svgFill,
                            }}
                            className="h-full rounded-full"
                          />
                        </div>
                      </div>

                      {/* Right Controls: Breakpoint Pin + Keyboard Up/Down */}
                      <div className="flex items-center gap-1">
                        {showBreakpointsUi &&
                          evaluation.provider.explicitBreakpoints &&
                          !block.isDynamic && (
                            <button
                              type="button"
                              aria-pressed={Boolean(block.hasBreakpoint)}
                              aria-label={`${block.hasBreakpoint ? 'Remove' : 'Add'} cache breakpoint after ${block.shortLabel}`}
                              onClick={() => toggleBreakpoint(block.id)}
                              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border px-2 py-1 font-mono text-[10px] font-bold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                                block.hasBreakpoint
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                              }`}
                            >
                              {block.hasBreakpoint ? 'BP ON' : '+BP'}
                            </button>
                          )}

                        <div className="flex flex-col gap-0.5 sm:flex-row">
                          <button
                            type="button"
                            disabled={index === 0}
                            aria-label={`Move ${block.shortLabel} up`}
                            onClick={() => moveBlock(index, index - 1)}
                            className="flex min-h-[30px] min-w-[30px] cursor-pointer items-center justify-center rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] text-xs font-bold text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-35 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                          >
                            ↑
                          </button>
                          <button
                            type="button"
                            disabled={index === blocks.length - 1}
                            aria-label={`Move ${block.shortLabel} down`}
                            onClick={() => moveBlock(index, index + 1)}
                            className="flex min-h-[30px] min-w-[30px] cursor-pointer items-center justify-center rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] text-xs font-bold text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-35 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                          >
                            ↓
                          </button>
                        </div>
                      </div>
                    </div>
                  </li>
                );
              })}
            </ol>
          </div>
        </div>

        {/* RIGHT COLUMN: Live Cost & Latency Dashboard + Provider & Scale Controls */}
        <div className="flex flex-col gap-4 lg:col-span-5">
          {/* 2x2 Key Metrics Grid */}
          <div className="grid grid-cols-2 gap-2.5">
            {/* Warm-Turn Input Cost */}
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Warm Turn Input Bill
              </span>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span
                  className="font-mono text-xl font-bold"
                  style={{
                    color:
                      evaluation.hitTurnInputSavingsPct >= 50
                        ? 'var(--color-domain-4)'
                        : evaluation.isPoisonedLayout
                          ? 'var(--color-domain-6)'
                          : 'var(--color-text)',
                  }}
                >
                  {formatUsd(evaluation.hitTurnCachedInputUsd)}
                </span>
                <span className="font-mono text-[11px] text-[var(--color-text-subtle)] line-through">
                  {formatUsd(evaluation.hitTurnBaselineInputUsd)}
                </span>
              </div>
              <div className="mt-1 font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                {evaluation.hitTurnInputSavingsPct > 0
                  ? `${evaluation.hitTurnInputSavingsPct.toFixed(0)}% cheaper (${billMultiplier}x less)`
                  : '0% discount (full 100% bill)'}
              </div>
            </div>

            {/* Time to First Token (TTFT) */}
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Time to First Token
              </span>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span
                  className="font-mono text-xl font-bold"
                  style={{
                    color:
                      evaluation.speedupFactor >= 2
                        ? 'var(--color-domain-4)'
                        : evaluation.isPoisonedLayout
                          ? 'var(--color-domain-6)'
                          : 'var(--color-text)',
                  }}
                >
                  {evaluation.cachedTtftSec.toFixed(2)}s
                </span>
                <span className="font-mono text-[11px] text-[var(--color-text-subtle)] line-through">
                  {evaluation.baselineTtftSec.toFixed(2)}s
                </span>
              </div>
              <div className="mt-1 font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                {evaluation.speedupFactor > 1.05
                  ? `${evaluation.speedupFactor.toFixed(1)}x faster prefill`
                  : 'Full 19K prefill every turn'}
              </div>
            </div>

            {/* Session Input Savings */}
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                {evaluation.turns}-Turn Session Input
              </span>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="font-mono text-lg font-bold text-[var(--color-text)]">
                  {formatUsd(evaluation.cachedInputCostUsd)}
                </span>
                <span
                  className="font-mono text-[11px] font-bold"
                  style={{
                    color:
                      evaluation.inputSavingsPct > 0
                        ? 'var(--color-domain-4)'
                        : evaluation.inputSavingsPct < 0
                          ? 'var(--color-domain-6)'
                          : 'var(--color-text-subtle)',
                  }}
                >
                  {evaluation.inputSavingsPct > 0
                    ? `-${evaluation.inputSavingsPct.toFixed(0)}%`
                    : evaluation.inputSavingsPct < 0
                      ? `+${Math.abs(evaluation.inputSavingsPct).toFixed(0)}%`
                      : '0%'}
                </span>
              </div>
              <div className="mt-1 text-[11px] text-[var(--color-text-subtle)]">
                Includes Turn 1 ({evaluation.provider.cacheWriteMultiplier}x write)
              </div>
            </div>

            {/* Monthly Input Projection */}
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Monthly Input ({evaluation.sessionsPerDay}/day)
              </span>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="font-mono text-lg font-bold text-[var(--color-text)]">
                  {formatUsd(evaluation.monthlyCachedInputUsd)}
                </span>
                <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">/mo</span>
              </div>
              <div
                className="mt-1 font-mono text-[11px] font-semibold"
                style={{
                  color:
                    evaluation.monthlyInputSavingsUsd > 0
                      ? 'var(--color-domain-4)'
                      : evaluation.monthlyInputSavingsUsd < 0
                        ? 'var(--color-domain-6)'
                        : 'var(--color-text-subtle)',
                }}
              >
                {evaluation.monthlyInputSavingsUsd > 0
                  ? `Saves ${formatUsd(evaluation.monthlyInputSavingsUsd)}/mo`
                  : evaluation.monthlyInputSavingsUsd < 0
                    ? `Costs +${formatUsd(Math.abs(evaluation.monthlyInputSavingsUsd))}/mo`
                    : `Baseline ${formatUsd(evaluation.monthlyBaselineInputUsd)}/mo`}
              </div>
            </div>
          </div>

          {/* Visual Session Cost Comparison Bars */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5">
            <div className="flex items-center justify-between text-xs font-semibold text-[var(--color-text)]">
              <span>{evaluation.turns}-Turn Prompt Input Cost</span>
              <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                {evaluation.provider.shortName}
              </span>
            </div>

            <div className="mt-3 space-y-2.5">
              <div>
                <div className="flex justify-between font-mono text-[11px] text-[var(--color-text-muted)]">
                  <span>Without Prompt Cache</span>
                  <span>{formatUsd(evaluation.baselineInputCostUsd)}</span>
                </div>
                <div className="mt-1 h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    style={{
                      width: `${baselineBarPct}%`,
                      backgroundColor: 'var(--color-text-subtle)',
                    }}
                    className="h-full rounded-full opacity-75"
                  />
                </div>
              </div>

              <div>
                <div className="flex justify-between font-mono text-[11px] font-semibold text-[var(--color-text)]">
                  <span>With Current Stack Layout</span>
                  <span
                    style={{
                      color:
                        evaluation.inputSavingsPct > 15
                          ? 'var(--color-domain-4)'
                          : evaluation.isPoisonedLayout || evaluation.inputSavingsPct < 0
                            ? 'var(--color-domain-6)'
                            : 'var(--color-domain-5)',
                    }}
                  >
                    {formatUsd(evaluation.cachedInputCostUsd)}
                  </span>
                </div>
                <div className="mt-1 h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    style={{
                      width: `${cachedBarPct}%`,
                      backgroundColor:
                        evaluation.inputSavingsPct > 15
                          ? 'var(--color-domain-4)'
                          : evaluation.isPoisonedLayout || evaluation.inputSavingsPct < 0
                            ? 'var(--color-domain-6)'
                            : 'var(--color-domain-5)',
                      transition: prefersReducedMotion ? 'none' : 'width 0.25s ease',
                    }}
                    className="h-full rounded-full"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Provider Switcher & Scale Sliders */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5">
            <span className="block font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              LLM Provider Pricing & Rules (Illustrative 2026 Ratios)
            </span>
            <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="Select LLM provider">
              {PROVIDER_LIST.map((prov) => {
                const active = prov.id === providerId;
                return (
                  <button
                    key={prov.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => {
                      setProviderId(prov.id);
                      setLiveAnnouncement(`Switched provider to ${prov.name}.`);
                    }}
                    className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {prov.shortName}
                  </button>
                );
              })}
            </div>

            <div className="mt-2.5 grid grid-cols-3 gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2 font-mono text-[10.5px]">
              <div>
                <span className="block text-[var(--color-text-subtle)]">Write / Read</span>
                <span className="font-bold text-[var(--color-text)]">
                  {evaluation.provider.cacheWriteMultiplier}x / {evaluation.provider.cacheReadMultiplier}x
                </span>
              </div>
              <div>
                <span className="block text-[var(--color-text-subtle)]">TTL Window</span>
                <span className="font-bold text-[var(--color-text)]">
                  {evaluation.provider.ttlLabel}
                </span>
              </div>
              <div>
                <span className="block text-[var(--color-text-subtle)]">Matching</span>
                <span className="font-bold text-[var(--color-text)]">
                  {evaluation.provider.explicitBreakpoints ? 'Up to 4 BPs' : 'Automatic'}
                </span>
              </div>
            </div>

            {/* Sliders for Turns & Daily Sessions */}
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor={turnsSliderId} className="font-medium text-[var(--color-text-muted)]">
                    Turns / Session
                  </label>
                  <span className="font-mono font-bold text-[var(--color-text)]">{turns}</span>
                </div>
                <input
                  id={turnsSliderId}
                  type="range"
                  min={1}
                  max={12}
                  step={1}
                  value={turns}
                  onChange={(e) => setTurns(Number(e.target.value))}
                  className="vdb-range mt-1 w-full"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor={sessionsSliderId} className="font-medium text-[var(--color-text-muted)]">
                    Sessions / Day
                  </label>
                  <span className="font-mono font-bold text-[var(--color-text)]">
                    {sessionsPerDay.toLocaleString()}
                  </span>
                </div>
                <input
                  id={sessionsSliderId}
                  type="range"
                  min={50}
                  max={5000}
                  step={50}
                  value={sessionsPerDay}
                  onChange={(e) => setSessionsPerDay(Number(e.target.value))}
                  className="vdb-range mt-1 w-full"
                />
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* ── Live Coach Verdict Bar ── */}
      <div
        aria-live="polite"
        style={{
          borderTopColor: evaluation.isPoisonedLayout
            ? 'var(--color-domain-6)'
            : evaluation.cachedReadTokens > 0
              ? 'var(--color-domain-4)'
              : 'var(--color-domain-5)',
          backgroundColor: evaluation.isPoisonedLayout
            ? 'color-mix(in srgb, var(--color-domain-6) 10%, var(--color-bg-elevated))'
            : evaluation.cachedReadTokens > 0
              ? 'color-mix(in srgb, var(--color-domain-4) 10%, var(--color-bg-elevated))'
              : 'color-mix(in srgb, var(--color-domain-5) 10%, var(--color-bg-elevated))',
        }}
        className="flex items-start gap-2.5 border-t px-4 py-3 sm:px-5"
      >
        <span
          aria-hidden="true"
          style={{
            backgroundColor: evaluation.isPoisonedLayout
              ? 'var(--color-domain-6)'
              : evaluation.cachedReadTokens > 0
                ? 'var(--color-domain-4)'
                : 'var(--color-domain-5)',
          }}
          className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full"
        />
        <div className="m-0 text-xs leading-relaxed font-medium text-[var(--color-text)] sm:text-sm">
          {evaluation.coachMessage}
        </div>
      </div>
    </section>
  );
}
