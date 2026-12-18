import { useState } from 'react';

type ContextId = '100' | '4k' | '32k';

interface ContextOption {
  id: ContextId;
  label: string;
  subtitle: string;
  n: number;
  noCacheMs: number;
  cacheMs: number;
}

// Example timings only. The score counts and cache storage below are calculated.
const CONTEXTS: readonly ContextOption[] = [
  { id: '100', label: '100 tokens', subtitle: 'Short chat', n: 100, noCacheMs: 22, cacheMs: 12 },
  { id: '4k', label: '4,000 tokens', subtitle: 'Long essay', n: 4000, noCacheMs: 260, cacheMs: 14 },
  { id: '32k', label: '32,000 tokens', subtitle: 'Short book', n: 32000, noCacheMs: 2100, cacheMs: 18 },
];

// One sequence, 32 layers, 8 KV heads, 128 values per head, K and V, FP16.
const KV_BYTES_PER_TOKEN = 32 * 8 * 128 * 2 * 2;

export function KvCacheCostLab() {
  // Start with KV Cache OFF so beginners feel the slow re-reading problem first!
  const [kvCacheOn, setKvCacheOn] = useState(false);
  const [ctxId, setCtxId] = useState<ContextId>('32k');

  const active = CONTEXTS.find((c) => c.id === ctxId) ?? CONTEXTS[2];

  const { n, noCacheMs, cacheMs } = active;
  const denseScores = (n * n).toLocaleString('en-US');
  const visibleScores = (n * (n + 1) / 2).toLocaleString('en-US');
  const cachedScores = n.toLocaleString('en-US');
  const cacheSize = (n * KV_BYTES_PER_TOKEN / 1e9).toFixed(3);
  const ratio = (noCacheMs / cacheMs).toFixed(1);

  const pastTiles = [
    { key: 'w1', label: 'Token 1' },
    { key: 'w2', label: 'Token 2' },
    { key: 'w3', label: 'Token 3' },
    { key: 'gap', label: `… ${(n - 5).toLocaleString('en-US')} more …` },
    { key: 'wn', label: `Token ${(n - 1).toLocaleString('en-US')}` },
  ];

  const takeaway = kvCacheOn
    ? `Keep the first ${(n - 1).toLocaleString('en-US')} sets of keys and values, then add the current one. Only the newest query needs attention scores, one for each of the ${cachedScores} positions. The cache grows with the sequence.`
    : `A dense attention matrix has ${denseScores} entries per head. A causal mask allows ${visibleScores} of them, and optimized kernels can skip masked entries. Turn on the cache. How many rows still need to be computed?`;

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
                ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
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
                ? 'bg-[var(--color-domain-4)] text-[var(--color-bg)]'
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
          Compare one decoding step after prefill. N counts all tokens including the current one.
          Times are illustrative. Actual latency depends on the model, hardware and implementation.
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
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                <span className="block font-bold">{c.label}</span>
                <span className={`block text-[10px] ${selected ? 'text-[var(--color-bg)]' : 'text-[var(--color-text-subtle)]'}`}>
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
                ? 'Reuse earlier keys and values. Compute one new row.'
                : `Recompute all ${cachedScores} positions to predict the next token.`}
            </span>
            <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
              {kvCacheOn ? '1 × N scores (O(N))' : 'N × N dense scores (O(N²))'}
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
                          color: 'var(--color-bg)',
                        }
                      : {
                          background: 'var(--color-domain-6)',
                          color: 'var(--color-bg)',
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

            {/* Current Token Tile */}
            <div
              className="flex flex-col items-center rounded-[var(--radius-md)] border-2 px-3 py-2 text-center"
              style={{
                borderColor: 'var(--color-accent)',
                background: 'color-mix(in srgb, var(--color-accent) 18%, var(--color-bg-subtle))',
              }}
            >
              <span className="font-mono text-[11px] font-bold text-[var(--color-text)]">Token {cachedScores}</span>
              <span className="mt-1 rounded-full bg-[var(--color-accent)] px-2 py-0.5 text-[10px] font-bold text-[var(--color-bg)]">
                Compute
              </span>
            </div>
          </div>
        </div>

        {/* Visual Horizontal Speed & Work Comparison Bars */}
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs">
          <div className="mb-2.5 font-semibold text-[var(--color-text)]">
            Example time per token ({active.label})
          </div>

          <div className="space-y-3">
            {/* Bar 1: Without KV Cache */}
            <div>
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-[var(--color-text)]">
                  Without KV Cache (Re-read all)
                  {!kvCacheOn && (
                    <span className="ml-2 rounded-full bg-[var(--color-domain-6)] px-2 py-0.5 text-[10px] font-bold text-[var(--color-bg)]">
                      Active
                    </span>
                  )}
                </span>
                <span className="font-mono font-bold text-[var(--color-domain-6)]">
                  {noCacheMs} ms
                </span>
              </div>
              <div className="h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: '100%',
                    background: 'var(--color-domain-6)',
                  }}
                />
              </div>
            </div>

            {/* Bar 2: With KV Cache */}
            <div>
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-[var(--color-text)]">
                  With KV Cache (Sticky Notes)
                  {kvCacheOn && (
                    <span className="ml-2 rounded-full bg-[var(--color-domain-4)] px-2 py-0.5 text-[10px] font-bold text-[var(--color-bg)]">
                      Active
                    </span>
                  )}
                </span>
                <span className="font-mono font-bold text-[var(--color-domain-4)]">
                  {cacheMs} ms
                </span>
              </div>
              <div className="h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${(cacheMs / noCacheMs) * 100}%`,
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
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">Dense scores per head</span>
            <strong
              className="mt-1 block text-sm"
              style={{ color: kvCacheOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            >
              {kvCacheOn ? cachedScores : denseScores}
            </strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">Example latency</span>
            <strong
              className="mt-1 block text-sm"
              style={{ color: kvCacheOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            >
              {kvCacheOn ? `${cacheMs} ms (${ratio}× speedup)` : `${noCacheMs} ms`}
            </strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">KV cache only</span>
            <strong className="mt-1 block text-sm text-[var(--color-text)]">
              {kvCacheOn ? `${cacheSize} GB` : '0 GB'}
            </strong>
          </div>
        </div>

        <p className="mt-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Cache estimate for one sequence with 32 layers, 8 KV heads and 128 values per head.
          Two FP16 vectors per head use 128 KiB per token across all layers. Model weights and other memory are excluded.
        </p>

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
