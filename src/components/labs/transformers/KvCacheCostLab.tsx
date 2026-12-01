import { useState } from 'react';

const CONTEXTS = [
  { id: '1k', label: '1K Tokens (~1.5 pages)', n: 1000, pairs: '1.0 Million', kvRam: '0.1 GB', noCacheOps: 1, cacheOps: 0.02 },
  { id: '8k', label: '8K Tokens (~12 pages)', n: 8000, pairs: '64.0 Million', kvRam: '1.0 GB', noCacheOps: 8, cacheOps: 0.08 },
  { id: '32k', label: '32K Tokens (Short book)', n: 32000, pairs: '1.02 Billion', kvRam: '4.0 GB', noCacheOps: 32, cacheOps: 0.32 },
  { id: '128k', label: '128K Tokens (Full repo)', n: 128000, pairs: '16.4 Billion!', kvRam: '16.0 GB', noCacheOps: 100, cacheOps: 1.5 },
] as const;

export function KvCacheCostLab() {
  const [ctxId, setCtxId] = useState<string>('32k');
  const [kvCacheOn, setKvCacheOn] = useState(true);

  const active = CONTEXTS.find((c) => c.id === ctxId) ?? CONTEXTS[2];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Quadratic Context Cost O(N²) &amp; How the KV Cache Accelerates LLMs
          </span>
        </div>

        <button
          type="button"
          aria-pressed={kvCacheOn}
          onClick={() => setKvCacheOn((v) => !v)}
          className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
            kvCacheOn
              ? 'border-[#4aaa80] bg-[#4aaa80] text-white'
              : 'border-[#c45c5c] bg-[#c45c5c] text-white'
          }`}
        >
          KV Cache: {kvCacheOn ? 'ON (Fast Reuse)' : 'OFF (Recompute All!)'}
        </button>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Choose context window size">
          {CONTEXTS.map((c) => (
            <button
              key={c.id}
              type="button"
              aria-pressed={c.id === ctxId}
              onClick={() => setCtxId(c.id)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
                c.id === ctxId
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {c.label}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-center font-mono text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">Full Attention Pairs (N²)</span>
            <strong className="mt-1 block text-base text-[var(--color-accent-text)]">{active.pairs}</strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">Per-New-Token Compute</span>
            <strong className={`mt-1 block text-base ${kvCacheOn ? 'text-[var(--color-domain-4)]' : 'text-[#c45c5c]'}`}>
              {kvCacheOn ? `O(N): 1 new Q × ${active.id} K` : `O(N²): Recompute ALL ${active.id}!`}
            </strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">KV Cache GPU RAM (8B Model)</span>
            <strong className="mt-1 block text-base text-[var(--color-text)]">
              {kvCacheOn ? active.kvRam : '0 GB (Crawling speed!)'}
            </strong>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {kvCacheOn
            ? `With KV Caching ON, generating the next word only computes ONE new Query vector and looks up the already-saved Keys and Values of the prior ${active.n.toLocaleString()} tokens in GPU RAM (${active.kvRam})! That speeds up streaming replies by over 100x.`
            : `Without a KV Cache, every single word the LLM streams forces it to re-read and re-project all ${active.n.toLocaleString()} earlier tokens from scratch (${active.pairs} pairs per single word!), turning a 5-second answer into a 10-minute crawl!`}
        </p>
      </div>
    </div>
  );
}
