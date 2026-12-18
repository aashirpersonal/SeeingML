import { useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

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

interface TreeState {
  readonly activePrompt: PromptId | null;
  readonly cached: readonly NodeId[];
  readonly hits: readonly NodeId[];
  readonly misses: readonly NodeId[];
  readonly reusedPct: number;
  readonly computedTokens: number;
  readonly caption: string;
}

const INITIAL_STATE: TreeState = {
  activePrompt: null,
  cached: [],
  hits: [],
  misses: [],
  reusedPct: 0,
  computedTokens: 0,
  caption: 'This prefix has no cached tokens. Send a prompt to store its path.',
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
  const [alternate, setAlternate] = useState(false);
  const [original, setOriginal] = useState<TreeState>(INITIAL_STATE);
  const [changed, setChanged] = useState<TreeState>(INITIAL_STATE);
  const state = alternate ? changed : original;
  const setState = alternate ? setChanged : setOriginal;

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
    const caption = hits.length === 0
      ? `${prompt.label} starts on a cold branch. Compute all ${computedTokens} tokens.`
      : misses.length === 0
        ? `The whole ${reusedTokens}-token prefix matches in this example. A real runtime may still process the final token or an incomplete block.`
        : `${prompt.label} reuses ${reusedTokens} prefix tokens and adds ${computedTokens} new tokens.`;

    setState({ activePrompt: prompt.id, cached: nextCached, hits, misses, reusedPct, computedTokens, caption });
  }

  function resetTree() {
    setOriginal(INITIAL_STATE);
    setChanged(INITIAL_STATE);
    setAlternate(false);
  }

  return (
    <section
      aria-label="SGLang RadixAttention Branching Prefix Tree Interactive Lab"
      className={s.frame}
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-sm font-semibold text-[var(--color-text)]">
            RadixAttention prefix tree
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-4 font-mono text-xs tabular-nums">
          <span className="text-[var(--color-text-muted)]">
            Prefix reused{' '}
            <strong className="text-sm text-[var(--color-text)]">{state.reusedPct}%</strong>
          </span>
          <span className="text-[var(--color-text-muted)]">
            Tokens to process{' '}
            <strong className="text-sm text-[var(--color-text)]">{state.computedTokens}</strong>
          </span>
        </div>
      </div>

      <div className="px-4 pb-3 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Send Turn 1 and Turn 2. Change the first token from A to B and repeat Turn 2. Both branches stay in memory until you reset the tree. This example assumes exact matches and no eviction.
        </p>

        <div className="mb-3.5 flex flex-wrap items-center gap-2" role="group" aria-label="Incoming prompts">
          {PROMPTS.map((prompt) => {
            const isSelected = state.activePrompt === prompt.id;
            return (
              <button
                key={prompt.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => runPrompt(prompt)}
                className={s.option}
              >
                {prompt.label}
              </button>
            );
          })}
          <button
            type="button"
            aria-pressed={alternate}
            onClick={() => setAlternate(value => !value)}
            className={s.option}
          >
            {alternate ? 'Restore first token A' : 'Change first token to B'}
          </button>
          <button
            type="button"
            onClick={resetTree}
            className={s.option}
          >
            Reset Tree
          </button>
        </div>

        {/* Big Illustrated Branching Prefix Tree SVG */}
        <div className="space-y-2 sm:hidden">
          {NODE_LIST.map(node=>{
            const status = state.hits.includes(node.id) ? 'Reused'
                : state.misses.includes(node.id) ? 'New'
                : state.cached.includes(node.id) ? 'Cached' : 'Empty';
            return <div key={node.id} style={{marginLeft:node.id==='root'?0:node.id==='turn2'?32:16}}
              className="border-l-2 border-[var(--color-border)] pl-2">
              <div className="rounded-md border border-[var(--color-border)] bg-[var(--color-bg)] p-2 text-xs">
                <strong>{node.title}{node.id==='root'&&(alternate?' · B':' · A')}</strong>
                <div className={s.note}>{node.tokens} tokens · {status}</div>
              </div>
            </div>
          })}
        </div>
        <svg
          viewBox="0 0 720 220"
          className="hidden sm:block h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`SGLang RadixAttention prefix tree: ${state.reusedPct}% prefix reused, ${state.computedTokens} tokens require prefill under prefix ${alternate ? "B" : "A"}.`}
        >
          <style>{`
            @keyframes radixFlow { from { stroke-dashoffset: 24; } to { stroke-dashoffset: 0; } }
            @media (prefers-reduced-motion: no-preference) { .radix-flow-edge { animation: radixFlow 1.05s linear 2; } }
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
            const badgeText = isHit ? 'REUSED' : isMiss ? 'COMPUTE' : isCached ? 'CACHED' : 'EMPTY';
            const badgeColor = isHit ? 'var(--color-domain-4)' : isMiss ? 'var(--color-domain-5)' : 'var(--color-text-subtle)';

            return (
              <g key={node.id} opacity={isCached ? 1 : 0.52}>
                {isHit && (
                  <rect x={node.x - 3} y={node.y - 3} width={node.w + 6} height={node.h + 6} rx="13" fill="none" stroke="var(--color-domain-4)" strokeWidth="4" strokeOpacity="0.22" />
                )}
                <rect x={node.x} y={node.y} width={node.w} height={node.h} rx="10" fill={fill} stroke={stroke} strokeWidth={isHit || isMiss ? 2.1 : 1.2} strokeDasharray={isCached ? undefined : '5 4'} />
                <text x={node.x + 12} y={node.y + 23} fontSize="12" fontWeight="700" fill="var(--color-text)">{node.title}{node.id === 'root' && (alternate ? ' · B' : ' · A')}</text>
                <text x={node.x + 12} y={node.y + 44} fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">{node.tokLabel}</text>
                <text x={node.x + node.w - 11} y={node.y + 44} textAnchor="end" fontSize="9.5" fontWeight="800" fontFamily="var(--font-mono)" fill={badgeColor}>{badgeText}</text>
              </g>
            );
          })}

          {/* Minimal Visual Legend in Lower-Right Corner */}
          <rect x="508" y="132" width="188" height="62" rx="10" fill="var(--color-bg-subtle)" stroke="var(--color-border-subtle)" strokeWidth="1" />
          <circle cx="523" cy="148" r="4" fill="var(--color-domain-4)" />
          <text x="534" y="151.5" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">Reused prefix</text>
          <circle cx="523" cy="164" r="4" fill="var(--color-domain-5)" />
          <text x="534" y="167.5" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">New Prefill Compute</text>
          <circle cx="523" cy="180" r="4" fill="var(--color-border)" />
          <text x="534" y="183.5" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">Kept Warm in VRAM</text>
        </svg>
      </div>

      <div className="flex min-h-[48px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {state.caption}
        </p>
      </div>
    </section>
  );
}
