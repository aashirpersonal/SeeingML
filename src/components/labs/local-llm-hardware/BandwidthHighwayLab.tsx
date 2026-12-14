import { useEffect, useMemo, useRef, useState } from 'react';
import {
  GUIDE_HARDWARE_TIERS,
  GUIDE_REFERENCE_MODELS,
  estimateSingleStreamTokPerSec,
} from '@lib/data/localLlmGuideData';

const LANE_CONFIG = [
  { id: 'cpu-ddr5', label: 'DDR5 RAM', roadH: 8, cars: 2 },
  { id: 'rtx-4060-8', label: 'RTX 4060', roadH: 13, cars: 3 },
  { id: 'm4-max-128', label: 'M4 Max', roadH: 17, cars: 4 },
  { id: 'rtx-4090-24', label: 'RTX 4090', roadH: 22, cars: 5 },
  { id: 'rtx-5090-32', label: 'RTX 5090', roadH: 26, cars: 6 },
] as const;

type LaneId = (typeof LANE_CONFIG)[number]['id'];
type ModelKey = '8b' | '32b';

const REPLY_WORDS = 60;
const REPLY_TOKENS = 80; // ~60 English words at ~0.75 words/token
const HUMAN_READ_TOK = 6;
const TILE_COUNT = 20;
const round1 = (v: number) => Math.round(v * 10) / 10;

export function BandwidthHighwayLab() {
  const [modelKey, setModelKey] = useState<ModelKey>('8b');
  const [selectedId, setSelectedId] = useState<LaneId>('rtx-4060-8');
  const [reducedMotion, setReducedMotion] = useState(false);
  const [isPlaying, setIsPlaying] = useState(true);
  const [flowSec, setFlowSec] = useState(0);
  const [replySec, setReplySec] = useState(0);

  const rafRef = useRef<number | null>(null);
  const prevTsRef = useRef<number | null>(null);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    if (mq.matches) {
      setReducedMotion(true);
      setIsPlaying(false);
      setReplySec(999);
    }
    const onChange = (e: MediaQueryListEvent) => {
      setReducedMotion(e.matches);
      if (e.matches) {
        setIsPlaying(false);
        setReplySec(999);
      }
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  useEffect(() => {
    if (!isPlaying || reducedMotion) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      prevTsRef.current = null;
      return;
    }
    const tick = (now: number) => {
      if (prevTsRef.current === null) prevTsRef.current = now;
      const dt = Math.min(0.05, (now - prevTsRef.current) / 1000);
      prevTsRef.current = now;
      setFlowSec((t) => (t + dt) % 1000);
      setReplySec((t) => Math.min(120, t + dt));
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      prevTsRef.current = null;
    };
  }, [isPlaying, reducedMotion]);

  const model = useMemo(() => {
    const w8 = GUIDE_REFERENCE_MODELS.find((m) => m.id === 'llama-3.1-8b')?.q4WeightGB ?? 4.9;
    const w32 = GUIDE_REFERENCE_MODELS.find((m) => m.id === 'qwen-3-32b')?.q4WeightGB ?? 19.9;
    return modelKey === '8b'
      ? { weightGB: w8, kvGB: 0.5, footprintGB: round1(w8 + 0.9), readGB: round1(w8 + 0.5) }
      : { weightGB: w32, kvGB: 1.0, footprintGB: round1(w32 + 1.6), readGB: round1(w32 + 1.0) };
  }, [modelKey]);

  const lanes = useMemo(
    () =>
      LANE_CONFIG.map((cfg) => {
        const hw = GUIDE_HARDWARE_TIERS.find((h) => h.id === cfg.id)!;
        const spilled = model.footprintGB > hw.usableMemGB;
        let tokPerSec: number;
        if (!spilled) {
          tokPerSec = estimateSingleStreamTokPerSec(model.weightGB, model.kvGB, hw.bandwidthGBs, 0.78);
        } else {
          const spillGB = model.footprintGB - hw.usableMemGB;
          const onGpuGB = Math.max(0, model.readGB - spillGB);
          const sec = onGpuGB / (hw.bandwidthGBs * 0.78) + spillGB / (26.0 * 0.78);
          tokPerSec = Math.max(0.2, round1(1 / Math.max(0.001, sec)));
        }
        return { ...cfg, hw, spilled, tokPerSec };
      }),
    [model],
  );

  const maxTok = Math.max(...lanes.map((l) => l.tokPerSec), 1);
  const selected = lanes.find((l) => l.id === selectedId) ?? lanes[1];
  const finishSec = REPLY_TOKENS / selected.tokPerSec;
  const progress = Math.min(1, replySec / finishSec);
  const isDone = progress >= 1;
  const wordsDone = isDone ? REPLY_WORDS : Math.floor(progress * REPLY_WORDS);
  const exactTiles = progress * TILE_COUNT;
  const finishLabel = finishSec < 10 ? finishSec.toFixed(1) : Math.round(finishSec).toString();

  const ratio = selected.tokPerSec / HUMAN_READ_TOK;
  const paceSummary = selected.spilled
    ? `VRAM overflow onto PCIe: ${(HUMAN_READ_TOK / selected.tokPerSec).toFixed(1)}x slower than human reading (~${HUMAN_READ_TOK} tok/s)`
    : ratio < 1
      ? `${(HUMAN_READ_TOK / selected.tokPerSec).toFixed(1)}x slower than human reading (~${HUMAN_READ_TOK} tok/s) · Feels sluggish`
      : `${ratio.toFixed(1)}x faster than human reading (~${HUMAN_READ_TOK} tok/s) · ${ratio > 8 ? 'Instant flash' : 'Smooth chat'}`;

  const selectLane = (id: LaneId) => {
    setSelectedId(id);
    setReplySec(reducedMotion ? 999 : 0);
    if (!reducedMotion) setIsPlaying(true);
  };

  const switchModel = (next: ModelKey) => {
    setModelKey(next);
    setReplySec(reducedMotion ? 999 : 0);
    if (!reducedMotion) setIsPlaying(true);
  };

  const togglePlay = () => {
    if (reducedMotion) {
      setReplySec((prev) => (prev >= finishSec ? finishSec * 0.5 : 999));
      return;
    }
    if (!isPlaying && isDone) setReplySec(0);
    setIsPlaying((p) => !p);
  };

  const resetRace = () => {
    setReplySec(0);
    if (!reducedMotion) setIsPlaying(true);
  };

  return (
    <section
      aria-label="Memory Bandwidth Highway Race Interactive Lab"
      className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Memory Bandwidth Highway
          </span>
        </div>
        <span className="font-mono text-xs tabular-nums text-[var(--color-text-muted)]">
          Human reading pace: <strong className="text-[var(--color-text)]">~6 tok/s</strong>
        </span>
      </div>

      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Hit Play (or switch 8B vs. 32B) to watch how highway width (GB/s) controls how fast each chip delivers a 60-word reply.
        </p>

        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5" role="group" aria-label="Model size">
            {([
              { k: '8b', label: '8B (4.9 GB)' },
              { k: '32b', label: '32B (19.9 GB)' },
            ] as const).map((item) => (
              <button
                key={item.k}
                type="button"
                aria-pressed={modelKey === item.k}
                onClick={() => switchModel(item.k)}
                className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-mono text-xs font-semibold transition-colors ${
                  modelKey === item.k ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          <div className="inline-flex items-center gap-1.5" role="group" aria-label="Playback">
            <button
              type="button"
              onClick={togglePlay}
              className="min-h-[32px] min-w-[74px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
            >
              {reducedMotion ? (isDone ? 'Halfway' : 'Complete') : isPlaying ? 'Pause' : 'Play'}
            </button>
            <button
              type="button"
              onClick={resetRace}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-semibold text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
            >
              Reset
            </button>
          </div>
        </div>

        <svg
          viewBox="0 0 720 230"
          role="img"
          aria-label={`5-lane memory bandwidth highway comparing DDR5 RAM, RTX 4060, M4 Max, RTX 4090, and RTX 5090 running a ${modelKey.toUpperCase()} model.`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
        >
          <text x="18" y="17" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">CHIP (CLICK LANE)</text>
          <text x="186" y="17" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">MEMORY HIGHWAY (WIDTH = GB/s)</text>
          <text x="580" y="17" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">DECODE SPEED</text>

          {lanes.map((lane, idx) => {
            const rowY = 26 + idx * 40;
            const cy = rowY + 17;
            const roadX = 186;
            const roadW = 376;
            const roadY = cy - lane.roadH / 2;
            const active = lane.id === selectedId;
            const color = lane.spilled ? 'var(--color-domain-6)' : lane.hw.accent;
            const fillPct = Math.max(0.04, lane.tokPerSec / maxTok);
            const carSpeed = lane.spilled ? 18 : Math.min(270, 26 + Math.sqrt(lane.tokPerSec) * 14);

            return (
              <g
                key={lane.id}
                role="button"
                tabIndex={0}
                aria-label={`Inspect ${lane.label} (${lane.hw.bandwidthGBs} GB/s): ${lane.tokPerSec} tokens per second`}
                onClick={() => selectLane(lane.id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    selectLane(lane.id);
                  }
                }}
                className="cursor-pointer focus:outline-none"
              >
                <rect x="8" y={rowY} width="704" height="34" rx="7" fill={active ? 'var(--color-bg-elevated)' : 'var(--color-bg-subtle)'} stroke={lane.spilled ? 'var(--color-domain-6)' : active ? 'var(--color-accent)' : 'var(--color-border-subtle)'} strokeWidth={active || lane.spilled ? 1.5 : 1} />
                <circle cx="22" cy={cy} r="4" fill={color} />
                <text x="34" y={rowY + 15} fontSize="11.5" fontWeight="700" fill="var(--color-text)">{lane.label}</text>
                <text x="34" y={rowY + 28} fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{lane.hw.bandwidthGBs.toLocaleString()} GB/s</text>

                {/* Proportional Highway Surface & Dashed Lane Line */}
                <rect x={roadX} y={roadY} width={roadW} height={lane.roadH} rx={Math.min(5, lane.roadH / 2)} fill="var(--color-bg)" stroke={lane.spilled ? 'var(--color-domain-6)' : 'var(--color-border)'} strokeWidth="1" />
                <rect x={roadX + 1} y={roadY + 1} width={Math.max(6, (roadW - 2) * fillPct)} height={lane.roadH - 2} rx={Math.min(4, lane.roadH / 2)} fill={color} fillOpacity="0.22" />
                {lane.roadH >= 16 && <line x1={roadX + 8} y1={cy} x2={roadX + roadW - 8} y2={cy} stroke="var(--color-border)" strokeWidth="1" strokeDasharray="6 6" />}

                {/* Moving Token Capsules */}
                {Array.from({ length: lane.cars }).map((_, cIdx) => {
                  const px = roadX + ((cIdx * (roadW / lane.cars) + flowSec * carSpeed) % roadW);
                  const capW = lane.spilled ? 10 : Math.min(20, 10 + lane.cars * 1.5);
                  const clipW = Math.max(0, Math.min(capW, roadX + roadW - px - 2));
                  if (clipW < 3) return null;
                  const capH = lane.roadH >= 16 ? Math.max(4, Math.min(7, lane.roadH / 2 - 3)) : Math.max(4, lane.roadH - 4);
                  const py = lane.roadH >= 16 ? (cIdx % 2 === 0 ? roadY + 2 : roadY + lane.roadH - capH - 2) : roadY + 2;
                  return <rect key={cIdx} x={Number(px.toFixed(1))} y={Number(py.toFixed(1))} width={Number(clipW.toFixed(1))} height={Number(capH.toFixed(1))} rx="2.5" fill={color} fillOpacity="0.92" />;
                })}

                {lane.spilled && (
                  <g>
                    <rect x={roadX + roadW / 2 - 58} y={cy - 9} width="116" height="18" rx="4" fill="var(--color-bg)" stroke="var(--color-domain-6)" strokeWidth="1.2" />
                    <text x={roadX + roadW / 2} y={cy + 3.5} textAnchor="middle" fontSize="9" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">8G SPILL · PCIe 26 GB/s</text>
                  </g>
                )}

                <rect x="576" y={rowY + 5} width={lane.spilled ? 78 : 126} height="24" rx="12" fill={color} fillOpacity="0.14" stroke={color} strokeOpacity="0.55" strokeWidth="1" />
                <text x={lane.spilled ? 615 : 639} y={rowY + 20.5} textAnchor="middle" fontSize="10.5" fontWeight="800" fontFamily="var(--font-mono)" fill={lane.spilled ? 'var(--color-domain-6)' : 'var(--color-text)'}>
                  {lane.tokPerSec} tok/s
                </text>
                {lane.spilled && (
                  <g>
                    <rect x="658" y={rowY + 5} width="46" height="24" rx="12" fill="var(--color-domain-6)" />
                    <text x="681" y={rowY + 20.5} textAnchor="middle" fontSize="9" fontWeight="800" fontFamily="var(--font-mono)" fill="#ffffff">SPILL</text>
                  </g>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Locked Fixed-Height 60-Word Reply Progress Strip (ZERO FLICKER, ZERO CLS) */}
      <div className="flex h-[84px] flex-col justify-between border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: selected.spilled ? 'var(--color-domain-6)' : selected.hw.accent }} aria-hidden="true" />
            <span className="truncate text-xs font-bold text-[var(--color-text)]">60-Word Reply: {selected.label}</span>
            <span className="hidden font-mono text-[11px] tabular-nums text-[var(--color-text-subtle)] sm:inline">({selected.tokPerSec} tok/s)</span>
          </div>

          <span
            className="inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 font-mono text-[11px] font-bold tabular-nums"
            style={{
              background: isDone ? 'color-mix(in srgb, var(--color-domain-4) 16%, transparent)' : 'var(--color-bg-subtle)',
              color: isDone ? 'var(--color-domain-4)' : 'var(--color-text-muted)',
            }}
          >
            {isDone ? (
              <>
                <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M3.5 8.5L6.5 11.5L12.5 4.5" />
                </svg>
                Done in {finishLabel}s!
              </>
            ) : (
              `${wordsDone} / ${REPLY_WORDS} words`
            )}
          </span>
        </div>

        <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${TILE_COUNT}, minmax(0, 1fr))` }} aria-hidden="true">
          {Array.from({ length: TILE_COUNT }).map((_, i) => {
            const tileFill = Math.max(0, Math.min(1, exactTiles - i));
            return (
              <span
                key={i}
                className="h-3 rounded-[3px] border border-[var(--color-border-subtle)]"
                style={{
                  background: tileFill > 0 ? (selected.spilled ? 'var(--color-domain-6)' : selected.hw.accent) : 'var(--color-bg-subtle)',
                  opacity: tileFill > 0 ? 0.35 + tileFill * 0.65 : 1,
                }}
              />
            );
          })}
        </div>

        <p className="truncate text-[11px] text-[var(--color-text-muted)]">{paceSummary}</p>
      </div>
    </section>
  );
}
