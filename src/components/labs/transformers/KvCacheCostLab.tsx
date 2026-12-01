import { useState } from 'react';

type ContextId = '100' | '4k' | '32k';

interface ContextOption {
  id: ContextId;
  label: string;
  subtitle: string;
  n: number;
  noCachePairs: string;
  cachePairs: string;
  noCacheMs: number;
  cacheMs: number;
  noCacheTimeLabel: string;
  cacheTimeLabel: string;
  speedup: string;
  kvRam: string;
}

const CONTEXTS: readonly ContextOption[] = [
  {
    id: '100',
    label: '100 words',
    subtitle: 'Short chat',
    n: 100,
    noCachePairs: '10,000',
    cachePairs: '100',
    noCacheMs: 22,
    cacheMs: 12,
    noCacheTimeLabel: '22 ms / word',
    cacheTimeLabel: '12 ms / word',
    speedup: '~2x faster',
    kvRam: '0.02 GB',
  },
  {
    id: '4k',
    label: '4,000 words',
    subtitle: 'Long essay',
    n: 4000,
    noCachePairs: '16 Million',
    cachePairs: '4,000',
    noCacheMs: 260,
    cacheMs: 14,
    noCacheTimeLabel: '260 ms / word',
    cacheTimeLabel: '14 ms / word',
    speedup: '~18x faster',
    kvRam: '0.5 GB',
  },
  {
    id: '32k',
    label: '32,000 words',
    subtitle: 'Short book',
    n: 32000,
    noCachePairs: '1.02 Billion',
    cachePairs: '32,000',
    noCacheMs: 2100,
    cacheMs: 18,
    noCacheTimeLabel: '2.1 sec / word!',
    cacheTimeLabel: '18 ms / word',
    speedup: '~115x faster',
    kvRam: '4.0 GB',
  },
];

const MAX_MS = 2100;

export function KvCacheCostLab() {
  // Start with KV Cache OFF so beginners feel the slow re-reading problem first!
  const [kvCacheOn, setKvCacheOn] = useState(false);
  const [ctxId, setCtxId] = useState<ContextId>('32k');

  const active = CONTEXTS.find((c) => c.id === ctxId) ?? CONTEXTS[2];

  const noCacheBarPct = Math.max(4, Math.round((active.noCacheMs / MAX_MS) * 100));
  const cacheBarPct = Math.max(3, Math.round((active.cacheMs / MAX_MS) * 100));

  const pastTiles = [
    { key: 'w1', label: 'Word 1' },
    { key: 'w2', label: 'Word 2' },
    { key: 'w3', label: 'Word 3' },
    { key: 'gap', label: `... ${(active.n - 4).toLocaleString()} more ...` },
    { key: 'wn', label: `Word ${active.n.toLocaleString()}` },
  ];

  const takeaway = kvCacheOn
    ? `Sticky notes active! Instead of re-reading ${active.n.toLocaleString()} words (${active.noCachePairs} pairs), the model computes ONLY 1 new word and glances at saved Key/Value notes (${active.cachePairs} lookups), streaming at ${active.cacheTimeLabel} (${active.speedup}) using ${active.kvRam} of GPU memory.`
    : `Without sticky notes, writing just ONE new word forces the model to re-read all ${active.n.toLocaleString()} earlier words from scratch (${active.noCachePairs} word pairs, ${active.noCacheTimeLabel}). Flip KV Cache ON above to see sticky notes slash that wait!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full transition-colors"
            style={{ background: kvCacheOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Sticky Notes vs. Re-Reading (KV Cache)
          </span>
        </div>

        <div
          className="grid w-full grid-cols-1 gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs sm:inline-flex sm:w-auto sm:gap-0"
          role="group"
          aria-label="Toggle KV Cache mode"
        >
          <button
            type="button"
            aria-pressed={!kvCacheOn}
            onClick={() => setKvCacheOn(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
              !kvCacheOn
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            KV Cache: OFF (Re-read all)
          </button>
          <button
            type="button"
            aria-pressed={kvCacheOn}
            onClick={() => setKvCacheOn(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
              kvCacheOn
                ? 'bg-[var(--color-domain-4)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            KV Cache: ON (Use Sticky Notes)
          </button>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {/* Guided Prompt + Conversation Length Selector */}
        <div className="mb-3 text-xs text-[var(--color-text-muted)]">
          Step 1: Watch the re-reading work with <strong className="text-[var(--color-text)]">KV Cache OFF</strong> -&gt; Step 2: Turn{' '}
          <strong className="text-[var(--color-text)]">KV Cache ON</strong> and test longer chats!
        </div>

        <div
          className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3"
          role="group"
          aria-label="Choose conversation length"
        >
          {CONTEXTS.map((c) => {
            const selected = c.id === ctxId;
            return (
              <button
                key={c.id}
                type="button"
                aria-pressed={selected}
                onClick={() => setCtxId(c.id)}
                className={`min-h-[42px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-left text-xs transition-colors sm:text-center ${
                  selected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                <span className="block font-bold">{c.label}</span>
                <span className={`block text-[10px] ${selected ? 'text-white/90' : 'text-[var(--color-text-subtle)]'}`}>
                  {c.subtitle}
                </span>
              </button>
            );
          })}
        </div>

        {/* Visual Step-by-Step Past Word Tile Strip */}
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span
              className="font-bold"
              style={{ color: kvCacheOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            >
              {kvCacheOn
                ? 'Saved! Only compute 1 new word and check green sticky notes.'
                : `Re-reading ALL ${active.n.toLocaleString()} past words from scratch just to write 1 new word!`}
            </span>
            <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
              {kvCacheOn ? '1 x N lookups (O(N))' : 'N x N pairs (O(N²))'}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {pastTiles.map((tile) => (
              <div
                key={tile.key}
                className="flex flex-col items-center rounded-[var(--radius-md)] border px-2.5 py-2 text-center transition-colors"
                style={
                  kvCacheOn
                    ? {
                        borderColor: 'var(--color-domain-4)',
                        background: 'color-mix(in srgb, var(--color-domain-4) 12%, var(--color-bg-subtle))',
                      }
                    : {
                        borderColor: 'var(--color-domain-6)',
                        background: 'color-mix(in srgb, var(--color-domain-6) 14%, var(--color-bg-subtle))',
                      }
                }
              >
                <span className="font-mono text-[11px] font-semibold text-[var(--color-text)]">{tile.label}</span>
                <span
                  className="mt-1 inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 text-[10px] font-bold"
                  style={
                    kvCacheOn
                      ? {
                          background: 'var(--color-domain-4)',
                          color: '#ffffff',
                        }
                      : {
                          background: 'var(--color-domain-6)',
                          color: '#ffffff',
                        }
                  }
                >
                  {kvCacheOn ? (
                    <>
                      <svg viewBox="0 0 12 12" className="h-2.5 w-2.5 shrink-0" aria-hidden="true">
                        <path d="M2 1.5h8v6.5L7.5 10.5H2z" fill="currentColor" opacity="0.3" />
                        <path d="M2 1.5h8v6.5L7.5 10.5H2V1.5zm5.5 6.5v2.5" fill="none" stroke="currentColor" strokeWidth="1.2" />
                      </svg>
                      Saved K,V
                    </>
                  ) : (
                    'Re-read!'
                  )}
                </span>
              </div>
            ))}

            <span className="px-1 font-mono text-sm font-bold text-[var(--color-text-subtle)]" aria-hidden="true">
              -&gt;
            </span>

            {/* New Word Tile */}
            <div
              className="flex flex-col items-center rounded-[var(--radius-md)] border-2 px-3 py-2 text-center"
              style={{
                borderColor: 'var(--color-accent)',
                background: 'color-mix(in srgb, var(--color-accent) 18%, var(--color-bg-subtle))',
              }}
            >
              <span className="font-mono text-[11px] font-bold text-[var(--color-text)]">New Word</span>
              <span className="mt-1 rounded-full bg-[var(--color-accent)] px-2 py-0.5 text-[10px] font-bold text-white">
                {kvCacheOn ? 'Compute 1x' : 'Waiting...'}
              </span>
            </div>
          </div>
        </div>

        {/* Visual Horizontal Speed & Work Comparison Bars */}
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs">
          <div className="mb-2.5 font-semibold text-[var(--color-text)]">
            Wait Time to Write 1 New Word ({active.label} conversation)
          </div>

          <div className="space-y-3">
            {/* Bar 1: Without KV Cache */}
            <div className={`transition-opacity ${kvCacheOn ? 'opacity-55' : 'opacity-100'}`}>
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-[var(--color-text)]">
                  Without KV Cache (Re-read all)
                  {!kvCacheOn && (
                    <span className="ml-2 rounded-full bg-[var(--color-domain-6)] px-2 py-0.5 text-[10px] font-bold text-white">
                      Active
                    </span>
                  )}
                </span>
                <span className="font-mono font-bold text-[var(--color-domain-6)]">
                  {active.noCacheTimeLabel} ({active.noCachePairs} pairs)
                </span>
              </div>
              <div className="h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${noCacheBarPct}%`,
                    background: 'var(--color-domain-6)',
                  }}
                />
              </div>
            </div>

            {/* Bar 2: With KV Cache */}
            <div className={`transition-opacity ${kvCacheOn ? 'opacity-100' : 'opacity-65'}`}>
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-[var(--color-text)]">
                  With KV Cache (Sticky Notes)
                  {kvCacheOn && (
                    <span className="ml-2 rounded-full bg-[var(--color-domain-4)] px-2 py-0.5 text-[10px] font-bold text-white">
                      Active
                    </span>
                  )}
                </span>
                <span className="font-mono font-bold text-[var(--color-domain-4)]">
                  {active.cacheTimeLabel} ({active.cachePairs} lookups)
                </span>
              </div>
              <div className="h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${cacheBarPct}%`,
                    background: 'var(--color-domain-4)',
                  }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Compact Summary Readouts */}
        <div className="grid grid-cols-1 gap-2.5 text-center font-mono text-xs sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">Work per New Word</span>
            <strong
              className="mt-1 block text-sm"
              style={{ color: kvCacheOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            >
              {kvCacheOn ? `${active.cachePairs} lookups` : `${active.noCachePairs} pairs`}
            </strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">Streaming Speed</span>
            <strong
              className="mt-1 block text-sm"
              style={{ color: kvCacheOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            >
              {kvCacheOn ? `${active.cacheTimeLabel} (${active.speedup})` : active.noCacheTimeLabel}
            </strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">Sticky-Note Shelf (GPU RAM)</span>
            <strong className="mt-1 block text-sm text-[var(--color-text)]">
              {kvCacheOn ? `${active.kvRam} stored` : '0 GB (re-reading)'}
            </strong>
          </div>
        </div>

        {/* Reactive Takeaway Banner */}
        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">Takeaway: </strong>
          {takeaway}
        </div>
      </div>
    </div>
  );
}
