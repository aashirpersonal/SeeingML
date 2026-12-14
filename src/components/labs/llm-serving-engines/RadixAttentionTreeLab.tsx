import { useState } from 'react';

type NodeId = 'root' | 'turn1' | 'turn2' | 'ragB';
type PromptId = 'turn1' | 'turn2' | 'ragB';

interface TreeNode {
  readonly id: NodeId;
  readonly parentId: NodeId | null;
  readonly title: string;
  readonly tokens: number;
  readonly tokLabel: string;
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}

interface PromptSpec {
  readonly id: PromptId;
  readonly label: string;
  readonly path: readonly NodeId[];
}

const NODES: Record<NodeId, TreeNode> = {
  root:  { id: 'root',  parentId: null,    title: 'System + Tools',   tokens: 4000, tokLabel: '4.0K tok', x: 24,  y: 78,  w: 186, h: 64 },
  turn1: { id: 'turn1', parentId: 'root',  title: 'Turn 1 History',   tokens: 2300, tokLabel: '2.3K tok', x: 268, y: 26,  w: 182, h: 62 },
  turn2: { id: 'turn2', parentId: 'turn1', title: 'Turn 2 Follow-up', tokens: 1200, tokLabel: '1.2K tok', x: 508, y: 26,  w: 188, h: 62 },
  ragB:  { id: 'ragB',  parentId: 'root',  title: 'RAG Doc B',        tokens: 2000, tokLabel: '2.0K tok', x: 268, y: 132, w: 182, h: 62 },
};

const NODE_LIST: readonly TreeNode[] = [NODES.root, NODES.turn1, NODES.turn2, NODES.ragB];

const PROMPTS: readonly PromptSpec[] = [
  { id: 'turn1', label: '1. Agent Turn 1', path: ['root', 'turn1'] },
  { id: 'turn2', label: '2. Agent Turn 2', path: ['root', 'turn1', 'turn2'] },
  { id: 'ragB',  label: '3. RAG Branch B', path: ['root', 'ragB'] },
];

const PREFILL_TOK_PER_SEC = 3500;

interface TreeState {
  readonly activePrompt: PromptId | null;
  readonly cached: readonly NodeId[];
  readonly hits: readonly NodeId[];
  readonly misses: readonly NodeId[];
  readonly reusedPct: number;
  readonly savedSec: number;
  readonly caption: string;
}

const INITIAL_STATE: TreeState = {
  activePrompt: 'turn1',
  cached: ['root', 'turn1'],
  hits: [],
  misses: ['root', 'turn1'],
  reusedPct: 0,
  savedSec: 0,
  caption:
    'Turn 1 started on a cold cache and computed 6.3K tokens (System + Tools + Turn 1). Now click "2. Agent Turn 2"!',
};

function edgePath(parent: TreeNode, child: TreeNode): string {
  const x1 = parent.x + parent.w;
  const y1 = parent.y + parent.h / 2;
  const x2 = child.x;
  const y2 = child.y + child.h / 2;
  const midX = (x1 + x2) / 2;
  return `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`;
}

export function RadixAttentionTreeLab() {
  const [state, setState] = useState<TreeState>(INITIAL_STATE);

  function runPrompt(prompt: PromptSpec) {
    const cachedSet = new Set<NodeId>(state.cached);
    const hits: NodeId[] = [];
    const misses: NodeId[] = [];

    let prefixMatched = true;
    for (const id of prompt.path) {
      if (prefixMatched && cachedSet.has(id)) {
        hits.push(id);
      } else {
        prefixMatched = false;
        misses.push(id);
      }
    }

    const nextCached = Array.from(new Set<NodeId>([...state.cached, ...prompt.path]));
    const reusedTokens = hits.reduce((sum, id) => sum + NODES[id].tokens, 0);
    const computedTokens = misses.reduce((sum, id) => sum + NODES[id].tokens, 0);
    const totalTokens = reusedTokens + computedTokens;
    const reusedPct = totalTokens > 0 ? Math.round((reusedTokens / totalTokens) * 100) : 0;
    const savedSec = Number((reusedTokens / PREFILL_TOK_PER_SEC).toFixed(1));

    const caption =
      hits.length === 0
        ? `${prompt.label} ran on a cold branch and computed ${(computedTokens / 1000).toFixed(1)}K tokens. Click the next prompt to reuse its glowing prefix!`
        : misses.length === 0
          ? `${prompt.label} matched 100% from cache (${(reusedTokens / 1000).toFixed(1)}K tokens reused, ${savedSec.toFixed(1)}s saved with zero prefill)!`
          : `${prompt.label} reused ${reusedPct}% (${(reusedTokens / 1000).toFixed(1)}K tokens) straight from the green trunk, computing only ${(computedTokens / 1000).toFixed(1)}K new tokens and saving ${savedSec.toFixed(1)}s!`;

    setState({ activePrompt: prompt.id, cached: nextCached, hits, misses, reusedPct, savedSec, caption });
  }

  function resetTree() {
    setState({
      activePrompt: null,
      cached: [],
      hits: [],
      misses: [],
      reusedPct: 0,
      savedSec: 0,
      caption:
        'Tree cleared to empty VRAM. Click "1. Agent Turn 1", then "2. Agent Turn 2", then "3. RAG Branch B" to watch the shared trunk light up.',
    });
  }

  return (
    <section
      aria-label="SGLang RadixAttention Branching Prefix Tree Interactive Lab"
      className="not-prose my-7 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      {/* Top Bar + 2 Scannable Numbers */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: SGLang RadixAttention Prefix Tree
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-4 font-mono text-xs tabular-nums">
          <span className="text-[var(--color-text-muted)]">
            Prefix Reused:{' '}
            <strong className="text-sm" style={{ color: state.reusedPct > 0 ? 'var(--color-domain-4)' : 'var(--color-text)' }}>
              {state.reusedPct}%
            </strong>
          </span>
          <span className="text-[var(--color-text-muted)]">
            Prefill Saved:{' '}
            <strong className="text-sm" style={{ color: state.savedSec > 0 ? 'var(--color-domain-4)' : 'var(--color-text)' }}>
              {state.savedSec.toFixed(1)}s
            </strong>
          </span>
        </div>
      </div>

      <div className="px-4 pb-3 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Click the 3 incoming prompts
          in order to watch SGLang reuse the glowing green shared prefix trunk instead of
          recomputing from scratch.
        </p>

        {/* Single Clean Control Group: 3 Request Pills + Reset Tree */}
        <div className="mb-3.5 flex flex-wrap items-center gap-2" role="group" aria-label="Incoming prompts">
          {PROMPTS.map((prompt) => {
            const isSelected = state.activePrompt === prompt.id;
            return (
              <button
                key={prompt.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => runPrompt(prompt)}
                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  isSelected
                    ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-4)] hover:text-[var(--color-text)]'
                }`}
              >
                {prompt.label}
              </button>
            );
          })}
          <button
            type="button"
            onClick={resetTree}
            className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            Reset Tree
          </button>
        </div>

        {/* Big Illustrated Branching Prefix Tree SVG */}
        <svg
          viewBox="0 0 720 220"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`SGLang RadixAttention prefix tree: ${state.reusedPct}% prefix reused, saving ${state.savedSec.toFixed(1)} seconds of prefill compute.`}
        >
          <style>{`
            @keyframes radixFlow { from { stroke-dashoffset: 24; } to { stroke-dashoffset: 0; } }
            @media (prefers-reduced-motion: no-preference) { .radix-flow-edge { animation: radixFlow 1.05s linear infinite; } }
          `}</style>

          {/* Branching Tree Edges */}
          {NODE_LIST.map((node) => {
            if (!node.parentId) return null;
            const parent = NODES[node.parentId];
            const d = edgePath(parent, node);
            const isParentHit = state.hits.includes(parent.id);
            const isChildHit = state.hits.includes(node.id);
            const isChildMiss = state.misses.includes(node.id);
            const isCachedEdge = state.cached.includes(node.id);
            const isGreenFlow = isParentHit && isChildHit;
            const stroke = isGreenFlow
              ? 'var(--color-domain-4)'
              : isChildMiss
                ? 'var(--color-domain-5)'
                : isCachedEdge
                  ? 'var(--color-border)'
                  : 'var(--color-border-subtle)';

            return (
              <g key={`edge-${node.id}`}>
                <path d={d} fill="none" stroke={stroke} strokeWidth={isGreenFlow || isChildMiss ? 2.6 : 1.6} strokeDasharray={isCachedEdge ? undefined : '5 4'} opacity={isCachedEdge ? 1 : 0.55} />
                {(isGreenFlow || (isParentHit && isChildMiss)) && (
                  <path d={d} fill="none" stroke="var(--color-domain-4)" strokeWidth="3.2" strokeDasharray="6 18" strokeLinecap="round" className="radix-flow-edge" />
                )}
              </g>
            );
          })}

          {/* Prefix Tree Nodes */}
          {NODE_LIST.map((node) => {
            const isHit = state.hits.includes(node.id);
            const isMiss = state.misses.includes(node.id);
            const isCached = state.cached.includes(node.id);
            const fill = isHit
              ? 'color-mix(in srgb, var(--color-domain-4) 17%, var(--color-bg-elevated))'
              : isMiss
                ? 'color-mix(in srgb, var(--color-domain-5) 16%, var(--color-bg-elevated))'
                : isCached
                  ? 'var(--color-bg-elevated)'
                  : 'var(--color-bg-subtle)';
            const stroke = isHit ? 'var(--color-domain-4)' : isMiss ? 'var(--color-domain-5)' : 'var(--color-border)';
            const badgeText = isHit ? 'REUSED · 0ms!' : isMiss ? 'COMPUTE' : isCached ? 'CACHED' : 'EMPTY';
            const badgeColor = isHit ? 'var(--color-domain-4)' : isMiss ? 'var(--color-domain-5)' : 'var(--color-text-subtle)';

            return (
              <g key={node.id} opacity={isCached ? 1 : 0.52}>
                {isHit && (
                  <rect x={node.x - 3} y={node.y - 3} width={node.w + 6} height={node.h + 6} rx="13" fill="none" stroke="var(--color-domain-4)" strokeWidth="4" strokeOpacity="0.22" />
                )}
                <rect x={node.x} y={node.y} width={node.w} height={node.h} rx="10" fill={fill} stroke={stroke} strokeWidth={isHit || isMiss ? 2.1 : 1.2} strokeDasharray={isCached ? undefined : '5 4'} />
                <text x={node.x + 12} y={node.y + 23} fontSize="12" fontWeight="700" fill="var(--color-text)">{node.title}</text>
                <text x={node.x + 12} y={node.y + 44} fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">{node.tokLabel}</text>
                <text x={node.x + node.w - 11} y={node.y + 44} textAnchor="end" fontSize="9.5" fontWeight="800" fontFamily="var(--font-mono)" fill={badgeColor}>{badgeText}</text>
              </g>
            );
          })}

          {/* Minimal Visual Legend in Lower-Right Corner */}
          <rect x="508" y="132" width="188" height="62" rx="10" fill="var(--color-bg-subtle)" stroke="var(--color-border-subtle)" strokeWidth="1" />
          <circle cx="523" cy="148" r="4" fill="var(--color-domain-4)" />
          <text x="534" y="151.5" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">Reused Trunk (0ms)</text>
          <circle cx="523" cy="164" r="4" fill="var(--color-domain-5)" />
          <text x="534" y="167.5" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">New Prefill Compute</text>
          <circle cx="523" cy="180" r="4" fill="var(--color-border)" />
          <text x="534" y="183.5" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">Kept Warm in VRAM</text>
        </svg>
      </div>

      {/* Fixed-Height Dynamic 1-Line Caption (CLS = 0) */}
      <div className="flex min-h-[48px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {state.caption}
        </p>
      </div>
    </section>
  );
}
