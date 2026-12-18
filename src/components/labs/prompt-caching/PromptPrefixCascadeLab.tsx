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
    pill: '1. The first change',
    badge: 'Step 1 of 4 · The Bug',
    title: 'Why does a changing timestamp affect the cost of the whole prompt?',
    summary: 'The clock changes every request, blocking reuse below it.',
    promptHint:
      'Predict the savings, then click “Move Dynamic Chip to Bottom” or drag it below Chat History.',
    preset: 'timestamp-top',
    provider: 'anthropic-5m',
    turns: 8,
  },
  {
    id: 1,
    pill: '2. The Domino Rule',
    badge: 'Step 2 of 4 · Prefix Cascade',
    title: 'One changed block knocks down every block below it',
    summary: 'Matching stops at the first change. Check the minimum and breakpoint rules.',
    promptHint: 'Compare positions 1, 3 and the bottom, then try a preset.',
    preset: 'add-tool',
    provider: 'anthropic-5m',
    turns: 8,
  },
  {
    id: 2,
    pill: '3. Cache Breakpoints',
    badge: 'Step 3 of 4 · Example rules',
    title: 'Explicit cache_control markers vs. Automatic Prefix Matching',
    summary: 'Some profiles require a marker. Others match the prefix automatically.',
    promptHint: 'Toggle the BP buttons, then compare Claude 5m with OpenAI Auto.',
    preset: 'optimal-static-first',
    provider: 'anthropic-5m',
    turns: 8,
  },
  {
    id: 3,
    pill: '4. Prompt Architect Sandbox',
    badge: 'Step 4 of 4 · Full Sandbox',
    title: 'Design your production prompt stack and forecast monthly savings',
    summary: 'Vary order, breakpoints and turns. Compare monthly input costs and first-token time.',
    promptHint: '“Copy Share Link” saves the order, provider and turns.',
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
        badgeText: 'var(--color-bg)',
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
  // In the compact two-column layout, one shared line previews the focused block.
  const [previewId, setPreviewId] = useState<string | null>(null);
  const previewIndex = Math.max(
    0,
    blocks.findIndex((block) => block.id === previewId),
  );
  const previewBlock = blocks[previewIndex];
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

  // A vertical swipe can begin on a range input. Restore its value when the browser takes over scrolling.
  const turnsBeforeDrag = useRef(turns);
  const sessionsBeforeDrag = useRef(sessionsPerDay);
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

  const costBarMax = Math.max(
    evaluation.baselineInputCostUsd,
    evaluation.cachedInputCostUsd,
    0.001,
  );
  const baselineBarPct = Number(((evaluation.baselineInputCostUsd / costBarMax) * 100).toFixed(1));
  const cachedBarPct = Number(((evaluation.cachedInputCostUsd / costBarMax) * 100).toFixed(1));

  const costColor =
    evaluation.inputSavingsPct > 15
      ? 'var(--color-domain-4)'
      : evaluation.isPoisonedLayout || evaluation.inputSavingsPct < 0
        ? 'var(--color-domain-6)'
        : 'var(--color-domain-5)';
  const billMultiplier =
    evaluation.hitTurnCachedInputUsd > 0
      ? Number((evaluation.hitTurnBaselineInputUsd / evaluation.hitTurnCachedInputUsd).toFixed(1))
      : 1;

  return (
    <section
      aria-label="Prompt Caching Prefix Domino Wall Interactive Lab"
      className={`not-prose @container my-6 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] shadow-sm ${
        dragState ? 'cursor-grabbing select-none' : ''
      }`}
    >
      {/* ── Top Header & Mode Switcher ── */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-t-[var(--radius-xl)] border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3 py-1">
        <div className="flex flex-wrap items-center gap-2.5">
          <span
            className={`${stepIndex === 1 && experience === 'guided' ? '@min-[700px]:@max-[920px]:sr-only' : ''} inline-flex items-center gap-1.5 rounded-full border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)]`}
          >
            <span
              className="h-1.5 w-1.5 rounded-full bg-[var(--color-accent)]"
              aria-hidden="true"
            />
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
                  ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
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
                  ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Free Sandbox
            </button>
          </div>
        </div>

        {stepIndex === 1 && experience === 'guided' && (
          <div
            role="group"
            aria-label="Quick domino position tests"
            className="inline-flex flex-wrap items-center gap-1 @max-[540px]:[&_button]:min-h-11 @max-[540px]:[&_button]:min-w-11"
          >
            <span className="text-xs font-medium text-[var(--color-text-muted)]">
              Put Dynamic at
            </span>
            {[
              { label: '#1', pos: 0 },
              { label: '#3', pos: 2 },
              { label: 'Bottom', pos: 5 },
            ].map((opt) => (
              <button
                key={opt.pos}
                aria-label={`Put Dynamic at ${opt.label}`}
                type="button"
                onClick={() => placeDynamicAt(opt.pos)}
                className="min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {opt.label}
              </button>
            ))}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleCopyShareLink}
            className="inline-flex min-h-[34px] min-w-[120px] cursor-pointer items-center justify-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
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

      {/* Guided step controls and prediction */}
      {experience === 'guided' ? (
        <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-1">
          <div className="flex flex-wrap items-center justify-between gap-2 @min-[700px]:@max-[920px]:flex-nowrap">
            <div
              className="grid w-full grid-cols-2 gap-1.5 @max-[540px]:[&_button]:min-h-11 @min-[660px]:flex @min-[660px]:w-auto @min-[700px]:@max-[920px]:[&_button]:px-1.5 @min-[700px]:@max-[920px]:[&_button]:py-0.5"
              role="group"
              aria-label="Guided steps"
            >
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
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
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

            <div className="flex items-center gap-1.5 @min-[700px]:@max-[920px]:shrink-0">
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
                className="min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-[var(--color-bg)] transition-opacity hover:opacity-90 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {stepIndex < GUIDED_STEPS.length - 1 ? 'Next Step ->' : 'Open Full Sandbox ->'}
              </button>
            </div>
          </div>

          <div className="mt-1">
            <div className="flex flex-wrap items-baseline gap-x-2">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                {currentStep.badge}
              </span>
              <span className="text-sm font-semibold text-[var(--color-text)]">
                {currentStep.title}
              </span>
            </div>
            <div className="text-xs leading-4 text-[var(--color-text-muted)] @min-[700px]:@max-[920px]:min-h-8">
              {currentStep.summary}{' '}
              <span className="font-medium text-[var(--color-text)]">{currentStep.promptHint}</span>
            </div>
          </div>
        </div>
      ) : null}

      {/* ── Quick Actions & Real-World Bug Presets Row ── */}
      <div className="flex flex-wrap items-center justify-between gap-2 @min-[700px]:@max-[920px]:flex-nowrap border-b border-[var(--color-border-subtle)] px-3 py-1">
        <button
          type="button"
          onClick={moveDynamicToBottom}
          disabled={!evaluation.isPoisonedLayout}
          className="inline-flex min-h-[36px] @min-[700px]:@max-[920px]:shrink-0 cursor-pointer items-center @max-[540px]:min-h-11 gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-domain-4)] bg-[var(--color-domain-4)] px-3.5 py-1.5 text-xs font-bold text-[var(--color-bg)] shadow-sm transition-opacity hover:opacity-90 disabled:cursor-default disabled:opacity-60 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
        >
          <span>Move Dynamic Chip to Bottom</span>
          <span aria-hidden="true">↓</span>
        </button>

        {/* 1-Click Break My Cache Real-World Presets */}
        <div
          className="grid w-full grid-cols-2 gap-1.5 @max-[540px]:[&_button]:min-h-11 @min-[660px]:flex @min-[660px]:w-auto @min-[700px]:@max-[920px]:[&_button]:px-1.5 @min-[700px]:@max-[920px]:[&_button]:py-0.5"
          role="group"
          aria-label="Real-world prompt bug presets"
        >
          <span className="col-span-2 @min-[700px]:@max-[920px]:sr-only font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Scenarios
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

      {/* ── Prompt stack and live estimates ── */}
      <div className="grid grid-cols-1 gap-x-4 gap-y-3 px-3 py-1.5 @min-[700px]:@max-[920px]:gap-x-2 @min-[700px]:@max-[920px]:grid-cols-[1.38fr_1fr] @min-[920px]:grid-cols-[1.45fr_1fr]">
        {/* LEFT COLUMN: Proportional Ribbon + Tactile Reorderable Prompt Stack */}
        <div className="flex min-w-0 flex-col gap-0.5">
          {/* Proportional Token Prefix Scanner Ribbon (SVG) */}
          <div className="min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-x-2 text-[11px]">
              <span className="font-mono font-semibold text-[var(--color-text)]">
                Token Prefix Scanner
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
                {evaluation.isPoisonedLayout ? (
                  <>
                    <span className="@min-[700px]:@max-[920px]:hidden">BROKEN AT BLOCK </span>
                    <span className="hidden @min-[700px]:@max-[920px]:inline">BREAK #</span>
                    {evaluation.breakIndex + 1} ({formatTokens(evaluation.wastedStaticTokens)}{' '}
                    static wasted)
                  </>
                ) : evaluation.cachedReadTokens > 0 ? (
                  `${formatTokens(evaluation.cachedReadTokens)} CACHED (${evaluation.cachedPrefixPct}%)`
                ) : (
                  '0 TOKENS CACHED'
                )}
              </span>
            </div>

            <svg
              role="img"
              aria-label={`Proportional token bar showing ${formatTokens(evaluation.cachedReadTokens)} cached tokens out of ${formatTokens(evaluation.totalInputTokens)} total prompt tokens.`}
              viewBox="0 0 640 44"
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
                        y="27"
                        dominantBaseline="central"
                        textAnchor="middle"
                        className="text-[23px] @min-[410px]:text-[16px] @min-[540px]:text-[13px] @min-[700px]:@max-[920px]:text-[18px]"
                        fontWeight="700"
                        fontFamily="var(--font-mono)"
                        fill={
                          seg.status === 'hit' || seg.status === 'poison-breaker'
                            ? 'var(--color-bg)'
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
                            y2="43"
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
                ribbonSegments[evaluation.breakIndex] &&
                (() => {
                  const brk = ribbonSegments[evaluation.breakIndex];
                  const bx = Number((brk.x + brk.w / 2).toFixed(1));
                  return (
                    <g>
                      <line
                        x1={bx}
                        y1="4"
                        x2={bx}
                        y2="43"
                        stroke="var(--color-domain-6)"
                        strokeWidth="2"
                      />
                      <circle cx={bx} cy="4" r="3.5" fill="var(--color-domain-6)" />
                    </g>
                  );
                })()}
            </svg>
            <div className="flex flex-wrap justify-between px-1.5 font-mono text-[11px] leading-[14px] text-[var(--color-text-subtle)]">
              <span>Token 0</span>
              <span className="order-last w-full text-center @min-[420px]:order-none @min-[420px]:w-auto">
                {evaluation.cachedReadTokens > 0
                  ? `Prefix cached through token ${evaluation.cachedReadTokens.toLocaleString()}`
                  : evaluation.breakIndex === 0
                    ? 'Prefix stops at first dynamic token'
                    : 'No eligible cached prefix'}
              </span>
              <span>{evaluation.totalInputTokens.toLocaleString()} tok</span>
            </div>
          </div>

          {/* Interactive Reorderable Prompt Block Stack */}
          <div>
            <div className="mb-0.5 flex flex-wrap items-baseline justify-between gap-x-2">
              <h3 className="font-semibold text-[var(--color-text)]">Prompt Stack</h3>
              <span className="mr-auto text-xs text-[var(--color-text-muted)]">
                Drag or use arrows
                <span className="@min-[700px]:@max-[920px]:sr-only"> · Top starts at token 0</span>
              </span>
              {evaluation.provider.explicitBreakpoints && (
                <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                  Breakpoints: {evaluation.activeBreakpointCount}/
                  {evaluation.provider.maxBreakpoints}
                </span>
              )}
            </div>

            <ol
              ref={listRef}
              style={{ listStyle: 'none', paddingLeft: 0, margin: 0, maxWidth: 'none' }}
              className="relative m-0 flex list-none flex-col gap-1 p-0"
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
                    onPointerEnter={() => setPreviewId(block.id)}
                    onFocus={() => setPreviewId(block.id)}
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
                    className={`relative rounded-[var(--radius-md)] border px-1.5 py-1.5 @min-[540px]:py-0.5 ${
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

                    <div className="grid grid-cols-[auto_minmax(0,1fr)] items-center gap-1.5 @min-[540px]:grid-cols-[auto_minmax(0,1fr)_auto] @max-[540px]:[&_button]:min-h-11 @max-[540px]:[&_button]:min-w-11">
                      {/* Dedicated Drag Handle */}
                      <button
                        type="button"
                        aria-label={`Drag ${block.shortLabel} to reorder (position ${index + 1} of ${blocks.length})`}
                        onPointerDown={(e) => handleDragPointerDown(e, index)}
                        onPointerMove={handleDragPointerMove}
                        onPointerUp={(e) => finishDrag(e, true)}
                        onPointerCancel={(e) => finishDrag(e, false)}
                        className={`drag-handle flex min-h-[36px] min-w-[30px] items-center justify-center rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                          isDraggingThis
                            ? 'dragging border-[var(--color-accent)] text-[var(--color-text)]'
                            : ''
                        }`}
                      >
                        <svg
                          width="14"
                          height="14"
                          viewBox="0 0 16 16"
                          fill="currentColor"
                          aria-hidden="true"
                        >
                          <circle cx="5.5" cy="3.5" r="1.3" />
                          <circle cx="10.5" cy="3.5" r="1.3" />
                          <circle cx="5.5" cy="8" r="1.3" />
                          <circle cx="10.5" cy="8" r="1.3" />
                          <circle cx="5.5" cy="12.5" r="1.3" />
                          <circle cx="10.5" cy="12.5" r="1.3" />
                        </svg>
                      </button>

                      {/* Block Details & Status */}
                      <div className="col-span-2 row-start-1 min-w-0 @min-[540px]:col-span-1 @min-[540px]:row-auto">
                        <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 @min-[700px]:@max-[920px]:gap-y-0">
                          <span className="font-mono text-[10px] font-bold text-[var(--color-text-subtle)]">
                            #{index + 1}
                          </span>
                          <span className="text-xs font-bold leading-5 text-[var(--color-text)] sm:text-sm @min-[700px]:@max-[920px]:w-[calc(100%-20px)]">
                            {block.label}
                          </span>
                          <span className="rounded bg-[var(--color-bg)] px-1.5 py-0.5 @min-[700px]:@max-[920px]:px-0.5 font-mono text-[10px] font-semibold text-[var(--color-text-muted)]">
                            {formatTokens(block.tokens)} tok
                          </span>
                          <span
                            style={{
                              backgroundColor: st.badgeBg,
                              borderColor: st.badgeBorder,
                              color: st.badgeText,
                            }}
                            title={statusLabel}
                            className="ml-auto rounded-full border px-1.5 py-px font-mono text-[10px] font-bold"
                          >
                            {status === 'poison-breaker'
                              ? 'PREFIX BROKEN'
                              : status === 'dynamic-tail'
                                ? 'DYNAMIC · 1× RATE'
                                : statusLabel}
                          </span>
                        </div>

                        <div className="text-[11px] leading-[14px] text-[var(--color-text-muted)] @min-[700px]:@max-[920px]:sr-only">
                          {block.isDynamic && block.dynamicReason
                            ? block.dynamicReason
                            : block.sampleText}
                        </div>

                        {/* Mini proportional token bar */}
                        <div className="mt-0.5 h-[3px] w-full rounded-full bg-[var(--color-bg)]">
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
                      <div className="flex items-center justify-end gap-1">
                        {showBreakpointsUi &&
                          evaluation.provider.explicitBreakpoints &&
                          !block.isDynamic && (
                            <button
                              type="button"
                              aria-pressed={Boolean(block.hasBreakpoint)}
                              aria-label={`${block.hasBreakpoint ? 'BP ON · Remove' : '+BP · Add'} cache breakpoint after ${block.shortLabel}`}
                              onClick={() => toggleBreakpoint(block.id)}
                              className={`min-h-[32px] min-w-12 cursor-pointer rounded-[var(--radius-sm)] border px-1 py-1 font-mono text-[10px] font-bold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                                block.hasBreakpoint
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                              }`}
                            >
                              {block.hasBreakpoint ? 'BP ON' : '+BP'}
                            </button>
                          )}

                        <div className="flex gap-1">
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
            <div className="mt-0.5 hidden text-[11px] leading-[14px] text-[var(--color-text-muted)] @min-[700px]:@max-[920px]:block">
              <span className="font-mono font-bold">#{previewIndex + 1}</span>{' '}
              {previewBlock.dynamicReason ?? previewBlock.sampleText}
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Live Cost & Latency Dashboard + Provider & Scale Controls */}
        <div className="flex min-w-0 flex-col gap-1.5">
          <div className="text-xs leading-4 text-[var(--color-text-muted)]">
            Estimated costs and times use sample settings. Uncached input is $
            {evaluation.provider.baseInputPerMTok} per million tokens. Rates and retention vary by
            model.
          </div>
          {/* 2x2 Key Metrics Grid */}
          <div className="grid gap-px @min-[700px]:@max-[920px]:[&>div]:px-1 @min-[700px]:@max-[920px]:[&>div]:py-0.5 border-y border-[var(--color-border)] bg-[var(--color-border)] @min-[340px]:grid-cols-2">
            {/* Warm-Turn Input Cost */}
            <div className="bg-[var(--color-bg)] px-2 py-1.5">
              <span className="block font-mono text-[10.5px] leading-4 font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
                Warm turn input
              </span>
              <div className="flex flex-wrap items-baseline gap-x-1.5">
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
              <div className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                {evaluation.hitTurnInputSavingsPct > 0
                  ? `${evaluation.hitTurnInputSavingsPct.toFixed(0)}% off · Base ${billMultiplier}×`
                  : '0% off · Full rate'}
              </div>
            </div>

            {/* Time to First Token (TTFT) */}
            <div className="bg-[var(--color-bg)] px-2 py-1.5">
              <span className="block font-mono text-[10.5px] leading-4 font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
                Time to first token
              </span>
              <div className="flex flex-wrap items-baseline gap-x-1.5">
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
              <div className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                {evaluation.speedupFactor > 1.05
                  ? `${evaluation.speedupFactor.toFixed(1)}x faster prefill`
                  : 'Full prompt prefill'}
              </div>
            </div>

            {/* Session Input Savings */}
            <div className="bg-[var(--color-bg)] px-2 py-1.5">
              <span className="block font-mono text-[10.5px] leading-4 font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
                {evaluation.turns}-Turn Session Input
              </span>
              <div className="flex flex-wrap items-baseline gap-x-1.5">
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
              <div className="text-[11px] text-[var(--color-text-subtle)]">
                Turn 1 write at {evaluation.provider.cacheWriteMultiplier}×
              </div>
            </div>

            {/* Monthly Input Projection */}
            <div className="bg-[var(--color-bg)] px-2 py-1.5">
              <span className="block font-mono text-[10.5px] leading-4 font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
                Monthly ({evaluation.sessionsPerDay}/day)
              </span>
              <div className="flex flex-wrap items-baseline gap-x-1.5">
                <span className="font-mono text-lg font-bold text-[var(--color-text)]">
                  {formatUsd(evaluation.monthlyCachedInputUsd)}
                </span>
                <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">/mo</span>
              </div>
              <div
                className="font-mono text-[11px] font-semibold"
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

          {/* Compare one session with and without caching. */}
          <div
            role="group"
            aria-label={`${evaluation.turns}-Turn Prompt Input Cost`}
            className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1 font-mono text-[11px]"
          >
            <span className="text-[var(--color-text-muted)]">Without cache</span>
            <div className="h-3 rounded-full bg-[var(--color-bg-elevated)]">
              <div
                style={{ width: `${baselineBarPct}%` }}
                className="h-full rounded-full bg-[var(--color-text-subtle)] opacity-75"
              />
            </div>
            <span className="text-right text-[var(--color-text-muted)]">
              {formatUsd(evaluation.baselineInputCostUsd)}
            </span>
            <span className="font-semibold text-[var(--color-text)]">Current stack</span>
            <div className="h-3 rounded-full bg-[var(--color-bg-elevated)]">
              <div
                style={{
                  width: `${cachedBarPct}%`,
                  backgroundColor: costColor,
                  transition: prefersReducedMotion ? 'none' : 'width 0.25s ease',
                }}
                className="h-full rounded-full"
              />
            </div>
            <span className="text-right font-semibold" style={{ color: costColor }}>
              {formatUsd(evaluation.cachedInputCostUsd)}
            </span>
          </div>

          {/* Provider Switcher & Scale Sliders */}
          <div className="border-t border-[var(--color-border)] pt-1.5">
            <span className="block font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Example provider settings
            </span>
            <div
              className="mt-1 grid grid-cols-2 gap-1 @min-[700px]:@max-[920px]:[&_button]:px-0.5 @max-[540px]:[&_button]:min-h-11 @min-[360px]:grid-cols-5"
              role="group"
              aria-label="Select LLM provider"
            >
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
                    className={`min-h-[36px] cursor-pointer rounded-[var(--radius-sm)] border px-1 py-0.5 text-[11px] leading-3.5 font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {prov.shortName}
                  </button>
                );
              })}
            </div>

            <div className="mt-1 grid grid-cols-[1.1fr_1.3fr_1fr] gap-1 font-mono text-[10.5px] @min-[700px]:@max-[920px]:min-h-12">
              <div>
                <span className="block text-[var(--color-text-subtle)]">Write / Read</span>
                <span className="font-bold text-[var(--color-text)]">
                  {evaluation.provider.cacheWriteMultiplier}x /{' '}
                  {evaluation.provider.cacheReadMultiplier}x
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
            <div className="mt-1.5 grid grid-cols-1 gap-3 @min-[700px]:@max-[920px]:gap-1.5 @min-[340px]:grid-cols-2">
              <div>
                <div className="flex items-center justify-between text-xs">
                  <label
                    htmlFor={turnsSliderId}
                    className="font-medium text-[var(--color-text-muted)]"
                  >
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
                  onPointerDown={() => {
                    turnsBeforeDrag.current = turns;
                  }}
                  onPointerCancel={() => setTurns(turnsBeforeDrag.current)}
                  onChange={(e) => setTurns(Number(e.target.value))}
                  className="vdb-range mt-1 block w-full touch-pan-y @max-[540px]:h-11"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs">
                  <label
                    htmlFor={sessionsSliderId}
                    className="font-medium text-[var(--color-text-muted)]"
                  >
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
                  onPointerDown={() => {
                    sessionsBeforeDrag.current = sessionsPerDay;
                  }}
                  onPointerCancel={() => setSessionsPerDay(sessionsBeforeDrag.current)}
                  onChange={(e) => setSessionsPerDay(Number(e.target.value))}
                  className="vdb-range mt-1 block w-full touch-pan-y @max-[540px]:h-11"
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
        className="flex items-center gap-2.5 rounded-b-[var(--radius-xl)] border-t px-3 py-1 @min-[920px]:min-h-[49px]"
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
          className="h-2.5 w-2.5 shrink-0 rounded-full"
        />
        <div className="m-0 text-xs font-medium text-[var(--color-text)] sm:text-sm sm:leading-5">
          {evaluation.coachMessage}
        </div>
      </div>
    </section>
  );
}
