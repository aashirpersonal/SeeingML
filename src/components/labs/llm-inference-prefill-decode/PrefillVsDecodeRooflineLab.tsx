import { useId, useState } from 'react';

type Phase = 'prefill' | 'decode';
type PromptSize = '1k' | '16k';

interface Scenario {
  readonly ttft: string;
  readonly decodeSpeed: string;
  readonly computePct: number;
  readonly highwayPct: number;
  readonly kvNote: string;
  readonly prefillCaption: string;
  readonly decodeCaption: string;
}

const SCENARIOS: Record<PromptSize, Scenario> = {
  '1k': {
    ttft: '0.48s',
    decodeSpeed: '38 tok/s',
    computePct: 90,
    highwayPct: 22,
    kvNote: '0.3 GB KV',
    prefillCaption:
      'Reading a 1K prompt fires up 90% of your math cores at once, finishing Prefill in 0.48s while the memory highway stays relaxed.',
    decodeCaption:
      'Writing your reply drops math cores to 8% while jamming the memory highway to 94%: your GPU hauls ~20 GB of weights for every single word.',
  },
  '16k': {
    ttft: '7.9s',
    decodeSpeed: '33 tok/s',
    computePct: 92,
    highwayPct: 18,
    kvNote: '4.0 GB KV',
    prefillCaption:
      'A 16K prompt demands over 16x more parallel math, keeping compute cores pegged at 92% for 7.9s before the first word appears.',
    decodeCaption:
      'During Decode, the memory highway stays 94% jammed and slows to 33 tok/s as the 4.0 GB KV cache rides along with all 19.9 GB of weights.',
  },
};

const CORE_INDICES = Array.from({ length: 18 }, (_, i) => i);
const PREFILL_OFFSETS = [0, 62, 118];
const DECODE_COLS = [0, 44, 88, 132, 176, 220];

export function PrefillVsDecodeRooflineLab() {
  const [phase, setPhase] = useState<Phase>('prefill');
  const [promptSize, setPromptSize] = useState<PromptSize>('1k');
  const pipeClipId = useId();

  const data = SCENARIOS[promptSize];
  const isPrefill = phase === 'prefill';
  const computePct = isPrefill ? data.computePct : 8;
  const highwayPct = isPrefill ? data.highwayPct : 94;
  const activeCores = isPrefill ? 17 : 2;

  return (
    <section
      aria-label="GPU Bottleneck X-Ray comparing Prefill and Decode"
      className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      <style>{`
        @keyframes pvdDriftSlow { from { transform: translateX(0); } to { transform: translateX(-180px); } }
        @keyframes pvdJamFast { from { transform: translateX(0); } to { transform: translateX(-44px); } }
        @keyframes pvdCorePulse { 0%, 100% { opacity: 0.78; } 50% { opacity: 1; } }
        .pvd-stream-slow { animation: pvdDriftSlow 3.4s linear infinite; }
        .pvd-stream-fast { animation: pvdJamFast 0.55s linear infinite; }
        .pvd-core-hot { animation: pvdCorePulse 1.4s ease-in-out infinite; }
        @media (prefers-reduced-motion: reduce) {
          .pvd-stream-slow, .pvd-stream-fast, .pvd-core-hot { animation: none !important; }
        }
      `}</style>

      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: GPU Bottleneck X-Ray
          </span>
        </div>
        <span className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
          RTX 4090 · 32B Q4 (19.9 GB)
        </span>
      </div>

      {/* Body */}
      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Flip between Phase 1
          (Reading Prompt) and Phase 2 (Writing Reply) to watch your GPU&apos;s bottleneck jump
          from Compute Cores to the Memory Highway.
        </p>

        {/* Only 2 Controls: Phase Toggle + Prompt Length Switch */}
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap gap-2" role="group" aria-label="Inference phase">
            <button
              type="button"
              aria-pressed={isPrefill}
              onClick={() => setPhase('prefill')}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                isPrefill
                  ? 'border-[var(--color-domain-1)] bg-[var(--color-domain-1)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-1)] hover:text-[var(--color-text)]'
              }`}
            >
              Phase 1: Prefill (Reading)
            </button>
            <button
              type="button"
              aria-pressed={!isPrefill}
              onClick={() => setPhase('decode')}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                !isPrefill
                  ? 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-5)] hover:text-[var(--color-text)]'
              }`}
            >
              Phase 2: Decode (Writing)
            </button>
          </div>

          <div
            className="inline-flex items-center gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-1"
            role="group"
            aria-label="Prompt length"
          >
            {(['1k', '16k'] as const).map((sz) => (
              <button
                key={sz}
                type="button"
                aria-pressed={promptSize === sz}
                onClick={() => setPromptSize(sz)}
                className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-mono text-[11px] font-semibold transition-colors ${
                  promptSize === sz
                    ? 'bg-[var(--color-accent)] text-white'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {sz === '1k' ? '1K Short' : '16K Long'}
              </button>
            ))}
          </div>
        </div>

        {/* Illustrated GPU Silicon SVG */}
        <svg
          viewBox="0 0 720 220"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`GPU silicon diagram in ${phase} phase: Math Engine at ${computePct}% and Memory Highway at ${highwayPct}%.`}
        >
          <defs>
            <clipPath id={pipeClipId}>
              <rect x="415" y="60" width="200" height="82" rx="8" />
            </clipPath>
          </defs>

          {/* Left Chamber: Math Engine / Flame Grid (TFLOPS) */}
          <rect x="16" y="16" width="308" height="188" rx="14" fill="var(--color-bg-subtle)" stroke={isPrefill ? 'var(--color-domain-1)' : 'var(--color-border)'} strokeWidth={isPrefill ? 2.4 : 1.2} />
          <g transform="translate(30, 27)">
            <path d="M9 1C11 4.5 14 6.5 14 10.5C14 13.8 11.6 16.5 8.5 16.5C5.4 16.5 3 13.8 3 10.5C3 8.2 4.3 6.2 6 4.8C5.8 6.4 6.8 7.5 7.8 7.5C6.8 5.2 7.5 2.8 9 1Z" fill={isPrefill ? 'var(--color-domain-1)' : 'none'} stroke={isPrefill ? 'var(--color-domain-1)' : 'var(--color-text-subtle)'} strokeWidth="1.5" />
          </g>
          <text x="52" y="40" fontSize="12" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">MATH ENGINE</text>
          <text x="308" y="41" textAnchor="end" fontSize="16" fontWeight="800" fontFamily="var(--font-mono)" fill={isPrefill ? 'var(--color-domain-1)' : 'var(--color-text-subtle)'}>{computePct}%</text>

          {CORE_INDICES.map((idx) => {
            const isHot = isPrefill ? idx < activeCores : idx === 0 || idx === 7;
            return (
              <rect
                key={idx}
                x={32 + (idx % 6) * 46}
                y={58 + Math.floor(idx / 6) * 31}
                width="39"
                height="24"
                rx="5"
                className={isHot ? 'pvd-core-hot' : undefined}
                style={isHot ? { animationDelay: `${(idx % 5) * 0.18}s` } : undefined}
                fill={isHot ? 'var(--color-domain-1)' : 'var(--color-bg-elevated)'}
                stroke={isHot ? 'var(--color-accent-text)' : 'var(--color-border)'}
                strokeWidth="1"
              />
            );
          })}

          <text x="32" y="167" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill={isPrefill ? 'var(--color-domain-1)' : 'var(--color-text-subtle)'}>
            {isPrefill ? 'BOTTLENECK: TFLOPS MAXED' : 'SLEEPY: 92% CORES IDLE'}
          </text>
          <rect x="32" y="176" width="274" height="10" rx="5" fill="var(--color-bg-elevated)" />
          <rect x="32" y="176" width={Math.round((274 * computePct) / 100)} height="10" rx="5" fill={isPrefill ? 'var(--color-domain-1)' : 'var(--color-text-subtle)'} style={{ transition: 'width 280ms ease' }} />

          {/* Center Silicon Flow Bridge */}
          {[96, 124].map((yLine) => (
            <g key={yLine}>
              <line x1="392" y1={yLine} x2="334" y2={yLine} stroke={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-domain-3)'} strokeWidth={!isPrefill ? 3 : 2} strokeDasharray={!isPrefill ? 'none' : '4 4'} />
              <polygon points={`327,${yLine} 337,${yLine - 6} 337,${yLine + 6}`} fill={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-domain-3)'} />
            </g>
          ))}
          <text x="360" y="148" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">WEIGHTS</text>

          {/* Right Chamber: Memory Highway Pipe (GB/s) */}
          <rect x="396" y="16" width="308" height="188" rx="14" fill="var(--color-bg-subtle)" stroke={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-border)'} strokeWidth={!isPrefill ? 2.4 : 1.2} />
          <text x="412" y="40" fontSize="12" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">MEMORY HIGHWAY</text>
          <text x="688" y="41" textAnchor="end" fontSize="16" fontWeight="800" fontFamily="var(--font-mono)" fill={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-domain-3)'}>{highwayPct}%</text>

          <rect x="412" y="58" width="206" height="86" rx="10" fill="var(--color-bg)" stroke={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-border)'} strokeWidth={!isPrefill ? 1.8 : 1} />
          {[86, 115].map((yLine) => (
            <line key={yLine} x1="418" y1={yLine} x2="612" y2={yLine} stroke="var(--color-border)" strokeDasharray="6 6" strokeWidth="1" />
          ))}

          {/* Moving Data Bytes (seamless clipped stream) */}
          <g clipPath={`url(#${pipeClipId})`}>
            {isPrefill ? (
              <g className="pvd-stream-slow">
                {[0, 1, 2].map((lane) =>
                  [0, 180].map((shift) => (
                    <rect key={`s-${lane}-${shift}`} x={432 + PREFILL_OFFSETS[lane] + shift} y={65 + lane * 29} width="22" height="14" rx="4" fill="var(--color-domain-3)" opacity="0.88" />
                  )),
                )}
              </g>
            ) : (
              <g className="pvd-stream-fast">
                {[0, 1, 2].map((lane) =>
                  DECODE_COLS.map((dx) => (
                    <rect key={`f-${lane}-${dx}`} x={418 + dx + (lane % 2) * 14} y={65 + lane * 29} width="32" height="14" rx="4" fill="var(--color-domain-5)" opacity="0.95" />
                  )),
                )}
              </g>
            )}
          </g>

          {/* VRAM Stack Icon */}
          <rect x="628" y="58" width="60" height="86" rx="8" fill="var(--color-bg-elevated)" stroke={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-border)'} strokeWidth="1.2" />
          <text x="658" y="88" textAnchor="middle" fontSize="10.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">VRAM</text>
          <text x="658" y="107" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-text-muted)'}>19.9 GB</text>
          <text x="658" y="125" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--color-domain-3)">+{data.kvNote}</text>

          <text x="412" y="167" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-domain-3)'}>
            {!isPrefill ? 'BOTTLENECK: GB/s JAMMED FULL' : 'OPEN ROAD: READ WEIGHTS 1x'}
          </text>
          <rect x="412" y="176" width="276" height="10" rx="5" fill="var(--color-bg-elevated)" />
          <rect x="412" y="176" width={Math.round((276 * highwayPct) / 100)} height="10" rx="5" fill={!isPrefill ? 'var(--color-domain-5)' : 'var(--color-domain-3)'} style={{ transition: 'width 280ms ease' }} />
        </svg>

        {/* 2 Big Scannable Numbers */}
        <div className="mt-3 grid grid-cols-2 gap-3">
          <div
            className="flex items-baseline justify-between rounded-[var(--radius-lg)] border px-3.5 py-2.5 transition-colors"
            style={{
              borderColor: isPrefill ? 'var(--color-domain-1)' : 'var(--color-border-subtle)',
              backgroundColor: isPrefill ? 'color-mix(in srgb, var(--color-domain-1) 12%, var(--color-bg))' : 'var(--color-bg)',
            }}
          >
            <span className="font-mono text-[11px] font-semibold uppercase text-[var(--color-text-muted)]">TTFT Wait</span>
            <span className="font-mono text-xl font-extrabold text-[var(--color-text)] sm:text-2xl">{data.ttft}</span>
          </div>
          <div
            className="flex items-baseline justify-between rounded-[var(--radius-lg)] border px-3.5 py-2.5 transition-colors"
            style={{
              borderColor: !isPrefill ? 'var(--color-domain-5)' : 'var(--color-border-subtle)',
              backgroundColor: !isPrefill ? 'color-mix(in srgb, var(--color-domain-5) 12%, var(--color-bg))' : 'var(--color-bg)',
            }}
          >
            <span className="font-mono text-[11px] font-semibold uppercase text-[var(--color-text-muted)]">Decode Speed</span>
            <span className="font-mono text-xl font-extrabold text-[var(--color-text)] sm:text-2xl">{data.decodeSpeed}</span>
          </div>
        </div>
      </div>

      {/* Fixed-Height Caption Bar (CLS = 0) */}
      <div className="flex min-h-[56px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isPrefill ? data.prefillCaption : data.decodeCaption}
        </p>
      </div>
    </section>
  );
}
