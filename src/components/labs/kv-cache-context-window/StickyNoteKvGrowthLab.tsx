import { useEffect, useId, useState, type CSSProperties } from 'react';
import { GUIDE_HARDWARE_TIERS, GUIDE_REFERENCE_MODELS } from '@lib/data/localLlmGuideData';

const CTX_STOPS = [4, 8, 16, 32, 64, 128] as const;
const STACK_CFG = [
  { count: 3, step: 13 },
  { count: 6, step: 13 },
  { count: 10, step: 13.5 },
  { count: 12, step: 11.8 },
  { count: 14, step: 10.5 },
  { count: 16, step: 9.3 },
] as const;
const SAMPLE_WORDS = ['The', 'butler', 'hid', 'the', 'silver', 'key'] as const;

const GPU = GUIDE_HARDWARE_TIERS.find((g) => g.id === 'rtx-4090-24');
const MODEL = GUIDE_REFERENCE_MODELS.find((m) => m.id === 'qwen-3-32b');
const WEIGHTS_GB = MODEL?.q4WeightGB ?? 19.9;
const RUNTIME_GB = 0.5;
const USABLE_GB = GPU?.usableMemGB ?? 23.0;
const KV_GB_PER_1K = (MODEL?.kvMbPer1kTokensFp16 ?? 256) / 1024;

function meterHeight(gb: number): number {
  if (gb <= 0) return 0;
  if (gb <= USABLE_GB) return (gb / USABLE_GB) * 100;
  return 100 + Math.min(64, Math.sqrt((gb - USABLE_GB) / 30) * 64);
}

export function StickyNoteKvGrowthLab() {
  const [stopIdx, setStopIdx] = useState<number>(1);
  const [kvOn, setKvOn] = useState<boolean>(true);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);
  const sliderId = useId();

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const ctxK = CTX_STOPS[stopIdx];
  const stack = STACK_CFG[stopIdx];
  const kvGB = kvOn ? ctxK * KV_GB_PER_1K : 0;
  const baseGB = WEIGHTS_GB + RUNTIME_GB;
  const totalGB = baseGB + kvGB;
  const isOom = kvOn && totalGB > USABLE_GB;
  const progressPct = (stopIdx / (CTX_STOPS.length - 1)) * 100;

  const baseH = meterHeight(baseGB);
  const totalH = meterHeight(totalGB);
  const kvH = Math.max(0, totalH - baseH);
  const barBottom = 194;
  const cliffY = barBottom - 100;
  const topNoteY = 174 - (stack.count - 1) * stack.step;
  const anim = reducedMotion ? undefined : { transition: 'all 0.26s ease' };

  const takeaway = !kvOn
    ? `KV Cache OFF saves ${(ctxK * KV_GB_PER_1K).toFixed(1)} GB of VRAM, but forces the GPU to re-read all ${(ctxK * 1024).toLocaleString()} tokens from Word 1 before every new word (10x-50x slower!).`
    : isOom
      ? `OOM Crash! At ${ctxK}K context, ${kvGB.toFixed(1)} GB of sticky notes push total VRAM to ${totalGB.toFixed(1)} GB (${(totalGB - USABLE_GB).toFixed(1)} GB over the 23.0 GB desk limit).`
      : `Fits safely! Fixed ${WEIGHTS_GB.toFixed(1)} GB weights + ${kvGB.toFixed(1)} GB of sticky notes leave ${(USABLE_GB - totalGB).toFixed(1)} GB of spare headroom on this 24 GB GPU.`;

  return (
    <section
      aria-label="Sticky-Note KV Cache and 24 GB GPU OOM Cliff Visualizer"
      className="not-prose my-6 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      {/* Header + 2 Big Scannable Numbers */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-8)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Sticky-Note KV Cache &amp; OOM Cliff
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2.5 font-mono text-xs tabular-nums">
          <span className="text-[var(--color-text-muted)]">
            KV Notes:{' '}
            <strong style={{ color: !kvOn ? 'var(--color-text-subtle)' : isOom ? 'var(--color-domain-6)' : 'var(--color-domain-8)' }}>
              {kvGB.toFixed(1)} GB
            </strong>
          </span>
          <span aria-hidden="true" className="text-[var(--color-border)]">·</span>
          <span className="text-[var(--color-text-muted)]">
            Total:{' '}
            <strong style={{ color: isOom ? 'var(--color-domain-6)' : 'var(--color-text)' }}>
              {totalGB.toFixed(1)} / {USABLE_GB.toFixed(1)} GB
            </strong>
          </span>
        </div>
      </div>

      {/* Try It + 2 Controls */}
      <div className="px-4 pb-3 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Drag Chat Length from 4K to 128K
          to watch sticky notes pile up on a 24 GB GPU desk until they trigger an OOM crash (or toggle KV Cache OFF to see slow re-reading).
        </p>

        <div className="mb-3.5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex-1 sm:max-w-[360px]">
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={sliderId} className="font-semibold text-[var(--color-text)]">Chat Length</label>
              <span className="font-mono font-bold text-[var(--color-domain-8)] tabular-nums">{ctxK}K tokens</span>
            </div>
            <input
              id={sliderId}
              type="range"
              min={0}
              max={CTX_STOPS.length - 1}
              step={1}
              value={stopIdx}
              aria-valuetext={`${ctxK}K tokens`}
              onChange={(e) => setStopIdx(Number(e.target.value))}
              style={{ '--range-progress': `${progressPct}%` } as CSSProperties}
              className="vdb-range w-full"
            />
            <div className="mt-0.5 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
              {CTX_STOPS.map((stop) => (
                <span key={stop} className={stop === ctxK ? 'font-bold text-[var(--color-text)]' : undefined}>
                  {stop}K
                </span>
              ))}
            </div>
          </div>

          <div role="group" aria-label="KV Cache toggle" className="inline-flex shrink-0 self-start rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 sm:self-center">
            <button
              type="button"
              aria-pressed={kvOn}
              onClick={() => setKvOn(true)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 text-xs font-semibold transition-colors ${
                kvOn ? 'bg-[var(--color-domain-8)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              KV Cache ON
            </button>
            <button
              type="button"
              aria-pressed={!kvOn}
              onClick={() => setKvOn(false)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 text-xs font-semibold transition-colors ${
                !kvOn ? 'bg-[var(--color-domain-6)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              KV Cache OFF
            </button>
          </div>
        </div>

        {/* Illustrated SVG (720 x 230) */}
        <svg
          viewBox="0 0 720 230"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={
            kvOn
              ? `24 GB GPU desk holding fixed 19.9 GB Qwen 3 32B book and ${kvGB.toFixed(1)} GB of KV sticky notes at ${ctxK}K tokens`
              : 'KV Cache OFF showing red re-reading loops back to Word 1 with zero sticky notes saved'
          }
        >
          <rect
            x="14" y="14" width="470" height="202" rx="10"
            fill={isOom ? 'color-mix(in srgb, var(--color-domain-6) 8%, var(--color-bg-subtle))' : 'var(--color-bg-subtle)'}
            stroke={isOom ? 'var(--color-domain-6)' : 'var(--color-border-subtle)'}
            strokeWidth={isOom ? '1.6' : '1'}
            style={anim}
          />

          {kvOn ? (
            <g>
              {/* 23.0 GB OOM Ceiling */}
              <line x1="24" y1="62" x2="474" y2="62" stroke="var(--color-domain-6)" strokeWidth="1.5" strokeDasharray="6 4" />
              <text x="30" y="54" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
                23.0 GB DESK LIMIT
              </text>

              {/* Fixed Qwen 3 32B Model Book */}
              <rect x="42" y="92" width="156" height="94" rx="7" fill="color-mix(in srgb, var(--color-domain-1) 20%, var(--color-bg-elevated))" stroke="var(--color-domain-1)" strokeWidth="1.8" />
              <rect x="42" y="92" width="14" height="94" rx="4" fill="var(--color-domain-1)" />
              <line x1="68" y1="178" x2="186" y2="178" stroke="var(--color-border)" strokeWidth="1" />
              <text x="126" y="116" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">FIXED WEIGHTS</text>
              <text x="126" y="138" textAnchor="middle" fontSize="14.5" fontWeight="700" fill="var(--color-text)">Qwen 3 32B</text>
              <text x="126" y="163" textAnchor="middle" fontSize="16" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">19.9 GB</text>

              {/* Growing Sticky Note Stack */}
              {Array.from({ length: stack.count }).map((_, idx) => {
                const y = 174 - idx * stack.step;
                const xOff = idx % 2 === 0 ? -2 : 2;
                const col = y < 62 ? 'var(--color-domain-6)' : 'var(--color-domain-8)';
                return (
                  <g key={`note-${idx}`} style={anim}>
                    <rect x={232 + xOff} y={y} width="136" height="10.5" rx="3" fill={`color-mix(in srgb, ${col} 28%, var(--color-bg-elevated))`} stroke={col} strokeWidth="1.3" />
                    <rect x={238 + xOff} y={y + 3.2} width="18" height="3.5" rx="1.5" fill={col} />
                  </g>
                );
              })}

              <text x="300" y={Math.max(26, topNoteY - 7)} textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill={isOom ? 'var(--color-domain-6)' : 'var(--color-domain-8)'}>
                KV NOTES: {kvGB.toFixed(1)} GB
              </text>

              {/* Status Pill + Falling Sticky Notes on OOM */}
              {isOom ? (
                <g>
                  {[
                    { x: 392, y: 74, rot: 22 },
                    { x: 414, y: 112, rot: -26 },
                    { x: 396, y: 148, rot: 34 },
                  ].map((n, i) => (
                    <rect
                      key={`fall-${i}`} x={n.x} y={n.y} width="52" height="13" rx="3"
                      transform={`rotate(${n.rot} ${n.x + 26} ${n.y + 6.5})`}
                      fill="color-mix(in srgb, var(--color-domain-6) 30%, var(--color-bg-elevated))"
                      stroke="var(--color-domain-6)" strokeWidth="1.4"
                    />
                  ))}
                  <rect x="372" y="23" width="98" height="23" rx="11.5" fill="var(--color-domain-6)" />
                  <text x="421" y="38.5" textAnchor="middle" fontSize="10.5" fontWeight="800" fontFamily="var(--font-mono)" fill="#ffffff">OOM CRASH!</text>
                </g>
              ) : (
                <g>
                  <rect x="372" y="23" width="98" height="23" rx="11.5" fill="color-mix(in srgb, var(--color-domain-4) 20%, var(--color-bg))" stroke="var(--color-domain-4)" strokeWidth="1.2" />
                  <text x="421" y="38.5" textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">FITS SAFELY</text>
                </g>
              )}
            </g>
          ) : (
            <g>
              {/* KV Cache OFF: Re-reading Loops Back to Word 1 */}
              <rect x="86" y="22" width="326" height="22" rx="11" fill="var(--color-domain-6)" />
              <text x="249" y="36.5" textAnchor="middle" fontSize="10.5" fontWeight="800" fontFamily="var(--font-mono)" fill="#ffffff">
                RE-READS FROM WORD 1 · 10x-50x SLOWER!
              </text>

              {SAMPLE_WORDS.map((word, idx) => {
                const cx = 56 + idx * 74;
                const lastX = 56 + (SAMPLE_WORDS.length - 1) * 74;
                const isLast = idx === SAMPLE_WORDS.length - 1;
                const arcY = 92 - (SAMPLE_WORDS.length - 1 - idx) * 8.5;
                return (
                  <g key={word}>
                    {!isLast && (
                      <path d={`M ${lastX} 96 Q ${(cx + lastX) / 2} ${arcY} ${cx} 96`} fill="none" stroke="var(--color-domain-6)" strokeWidth="1.7" strokeDasharray="4 3" opacity="0.9" />
                    )}
                    <rect
                      x={cx - 28} y="98" width="56" height="26" rx="6"
                      fill={isLast ? 'var(--color-domain-6)' : 'color-mix(in srgb, var(--color-domain-6) 14%, var(--color-bg-elevated))'}
                      stroke="var(--color-domain-6)" strokeWidth="1.3"
                    />
                    <text x={cx} y="115" textAnchor="middle" fontSize="11" fontWeight="700" fill={isLast ? '#ffffff' : 'var(--color-text)'}>{word}</text>
                  </g>
                );
              })}

              <rect x="42" y="142" width="156" height="44" rx="6" fill="color-mix(in srgb, var(--color-domain-1) 20%, var(--color-bg-elevated))" stroke="var(--color-domain-1)" strokeWidth="1.5" />
              <text x="120" y="168" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--color-text)">Qwen 3 32B · 19.9 GB</text>
              <rect x="236" y="142" width="196" height="44" rx="6" fill="none" stroke="var(--color-border)" strokeWidth="1.5" strokeDasharray="5 4" />
              <text x="334" y="168" textAnchor="middle" fontSize="11" fontWeight="600" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">0 STICKY NOTES SAVED</text>
            </g>
          )}

          {/* Desk Surface & Legs */}
          <rect x="24" y="186" width="450" height="16" rx="4" fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
          <rect x="44" y="202" width="12" height="14" rx="2" fill="var(--color-border)" />
          <rect x="442" y="202" width="12" height="14" rx="2" fill="var(--color-border)" />
          <text x="249" y="197.5" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            24 GB GPU DESK (RTX 4090)
          </text>

          {/* Right Panel: Vertical 24 GB VRAM Cliff Gauge */}
          <rect x="512" y="26" width="76" height="168" rx="8" fill="var(--color-bg-subtle)" stroke="var(--color-border)" strokeWidth="1.2" />
          <rect x="516" y={barBottom - baseH} width="68" height={baseH} rx="5" fill="var(--color-domain-1)" opacity="0.88" />
          <text x="550" y={barBottom - baseH / 2 + 4} textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#ffffff">19.9G</text>
          {kvH > 0 && (
            <rect x="516" y={barBottom - totalH} width="68" height={kvH} rx="4" fill={isOom ? 'var(--color-domain-6)' : 'var(--color-domain-8)'} style={anim} />
          )}
          <line x1="504" y1={cliffY} x2="598" y2={cliffY} stroke="var(--color-domain-6)" strokeWidth="2" strokeDasharray="5 3" />

          {/* Gauge Callouts */}
          <text x="606" y="42" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">STATUS</text>
          <text x="606" y="62" fontSize="15" fontWeight="800" fontFamily="var(--font-mono)" fill={!kvOn || isOom ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}>
            {!kvOn ? 'SLOW' : isOom ? 'OOM!' : 'SAFE'}
          </text>
          <text x="606" y={cliffY + 4} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">23.0 GB</text>
          <text x="606" y={cliffY + 17} fontSize="9.5" fill="var(--color-text-subtle)">Usable cliff</text>
          <text x="606" y="160" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">TOTAL</text>
          <text x="606" y="179" fontSize="15" fontWeight="800" fontFamily="var(--font-mono)" fill={isOom ? 'var(--color-domain-6)' : 'var(--color-text)'}>
            {totalGB.toFixed(1)} GB
          </text>
        </svg>
      </div>

      {/* Fixed-Height Bottom 1-Line Takeaway (Zero CLS) */}
      <div className="flex min-h-[50px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">{takeaway}</p>
      </div>
    </section>
  );
}
