import { useState } from 'react';

type VramTier = 8 | 12 | 16 | 24;
type RamTier = 32 | 16;

interface TierProfile {
  readonly hotSlots: number;
  readonly hotCacheGB: number;
  readonly hitPct: number;
  readonly tok32: number;
  readonly tok16: number;
}

const VRAM_TIERS: readonly VramTier[] = [8, 12, 16, 24];

// Qwen 4 35B-A3B Q4_K_M: 21.2 GB = 3.2 GB pinned backbone + 18.0 GB routed experts (12 ranked slots)
const PROFILES: Record<VramTier, TierProfile> = {
  8: { hotSlots: 3, hotCacheGB: 3.7, hitPct: 71, tok32: 36, tok16: 6 },
  12: { hotSlots: 5, hotCacheGB: 7.7, hitPct: 84, tok32: 64, tok16: 28 },
  16: { hotSlots: 8, hotCacheGB: 11.7, hitPct: 92, tok32: 98, tok16: 98 },
  24: { hotSlots: 12, hotCacheGB: 18.0, hitPct: 100, tok32: 235, tok16: 235 },
};

// Tile heights reflect the steep 80/20 (Zipfian) curve: busiest experts on left, rarest on right
const SLOT_HEIGHTS = [34, 28, 23, 19, 16, 14, 12, 11, 10, 9, 8, 7] as const;

export function ZipfianHotExpertCacheLab() {
  const [vram, setVram] = useState<VramTier>(8);
  const [ram, setRam] = useState<RamTier>(32);

  const p = PROFILES[vram];
  const coldNeededGB = Number((18.0 - p.hotCacheGB).toFixed(1));
  const usableRamGB = ram === 32 ? 26.0 : 10.0;
  const ramPoolGB = Number(Math.min(coldNeededGB, usableRamGB).toFixed(1));
  const spillGB = Number(Math.max(0, coldNeededGB - usableRamGB).toFixed(1));
  const hasSpill = spillGB > 0.05;
  const isFullGpu = p.hotSlots === 12;

  const spillSlots = hasSpill ? Math.max(1, Math.round((spillGB / 18.0) * 12)) : 0;
  const ramSlots = 12 - p.hotSlots - spillSlots;
  const missPct = 100 - p.hitPct;
  const tokPerSec = ram === 32 ? p.tok32 : p.tok16;

  const hotBayWidth = Math.round((p.hotSlots / 12) * 342);
  const elevatorY = hasSpill ? 32 : isFullGpu ? 158 : 94;
  const elevatorColor = hasSpill ? 'var(--color-domain-6)' : isFullGpu ? 'var(--color-domain-4)' : 'var(--color-domain-5)';
  const speedColor = hasSpill ? 'var(--color-domain-6)' : 'var(--color-domain-4)';

  const caption = hasSpill
    ? `RAM overflow! ${spillGB} GB of cold experts spill to Floor 3 NVMe SSD, stalling speed to ~${tokPerSec} tok/s. Flip RAM to 32 GB to clear the spill.`
    : isFullGpu
      ? 'All 12 specialist groups fit on Floor 1 GPU VRAM (100% cache hit, zero PCIe elevator rides) for full ~235 tok/s speed.'
      : `Top ${p.hotSlots} of 12 hottest experts sit on Floor 1 (${p.hitPct}% GPU hits), while ${ramPoolGB} GB of cooler specialists ride the PCIe elevator from Floor 2 RAM (~${tokPerSec} tok/s).`;

  return (
    <section
      aria-label="Three-story MoE hot expert cache building lab"
      className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full"
            style={{ background: hasSpill ? 'var(--color-domain-6)' : 'var(--color-domain-4)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: 3-Story Expert Cache (Qwen 4 35B-A3B)
          </span>
        </div>
        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          {hasSpill ? `NVMe Spill: ${spillGB} GB` : isFullGpu ? '100% GPU Resident' : '0 GB NVMe Spill'}
        </span>
      </div>

      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Slide your GPU VRAM from{' '}
          <span className="font-mono font-semibold text-[var(--color-text)]">8 GB</span> to{' '}
          <span className="font-mono font-semibold text-[var(--color-text)]">24 GB</span> to watch the busiest
          specialist experts move down to Floor 1 (fast GPU cache).
        </p>

        {/* Primary control: 4 GPU VRAM pills + tiny RAM toggle */}
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose GPU VRAM">
            {VRAM_TIERS.map((gb) => (
              <button
                key={gb}
                type="button"
                aria-pressed={vram === gb}
                onClick={() => setVram(gb)}
                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 font-mono text-xs font-semibold transition-colors motion-reduce:transition-none ${
                  vram === gb
                    ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {gb} GB GPU
              </button>
            ))}
          </div>

          <div className="inline-flex items-center gap-1" role="group" aria-label="Choose System RAM">
            {([32, 16] as const).map((r) => {
              const active = ram === r;
              const isSpillBtn = r === 16 && vram <= 12;
              return (
                <button
                  key={r}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setRam(r)}
                  className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs font-semibold transition-colors motion-reduce:transition-none ${
                    active
                      ? isSpillBtn
                        ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                        : 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)]/20 text-[var(--color-domain-5)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {r} GB RAM
                </button>
              );
            })}
          </div>
        </div>

        {/* 3-Story Building Cutaway SVG */}
        <svg
          viewBox="0 0 720 225"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Three-story building cutaway for ${vram} GB GPU and ${ram} GB RAM: Floor 1 GPU VRAM caches ${p.hotSlots} of 12 expert slots with ${p.hitPct} percent hit rate, Floor 2 System RAM holds ${ramPoolGB} GB, Floor 3 NVMe SSD has ${spillGB} GB spill`}
        >
          {/* Building Roofline & Outer Shell */}
          <path d="M 14 18 L 360 6 L 706 18" fill="none" stroke="var(--color-border)" strokeWidth="1.6" strokeLinecap="round" />
          <rect x="14" y="18" width="692" height="196" rx="11" fill="var(--color-bg)" stroke="var(--color-border)" strokeWidth="1.4" />

          {/* FLOOR 3: NVMe SSD (Top Story) */}
          <rect
            x="22" y="25" width="576" height="55" rx="9"
            fill={hasSpill ? 'color-mix(in srgb, var(--color-domain-6) 14%, var(--color-bg-subtle))' : 'var(--color-bg-subtle)'}
            stroke={hasSpill ? 'var(--color-domain-6)' : 'var(--color-border-subtle)'}
            strokeWidth={hasSpill ? '1.9' : '1.2'}
          />
          <text x="34" y="45" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill={hasSpill ? 'var(--color-domain-6)' : 'var(--color-text-subtle)'}>
            FLOOR 3 · SSD
          </text>
          <text x="34" y="61" fontSize="10" fill={hasSpill ? 'var(--color-domain-6)' : 'var(--color-text-muted)'}>
            {hasSpill ? `Spill: ${spillGB} GB` : 'Cold Storage'}
          </text>

          {hasSpill ? (
            <g>
              {Array.from({ length: spillSlots }, (_, k) => {
                const h = SLOT_HEIGHTS[12 - spillSlots + k] + 8;
                return <rect key={k} x={152 + k * 28} y={72 - h} width="22" height={h} rx="4" fill="var(--color-domain-6)" opacity="0.9" />;
              })}
              <text x="275" y="57" fontSize="10.5" fontWeight="700" fill="var(--color-domain-6)">Slow SSD Spill!</text>
            </g>
          ) : (
            <g>
              <rect x="152" y="34" width="286" height="37" rx="7" fill="var(--color-bg)" stroke="var(--color-border-subtle)" strokeDasharray="4 4" />
              <text x="295" y="56" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                0 GB Expert Spill (Calm)
              </text>
            </g>
          )}

          {/* Floor 3: Peaceful O(1) Reference Book Badge */}
          <rect
            x="450" y="33" width="138" height="39" rx="7"
            fill="color-mix(in srgb, var(--color-domain-8) 14%, var(--color-bg-elevated))"
            stroke="var(--color-domain-8)" strokeWidth="1.3"
          />
          <path d="M460 44c3-1.4 6-1.4 8 0 2-1.4 5-1.4 8 0v13c-3-1.4-6-1.4-8 0-2-1.4-5-1.4-8 0zM468 44v13" fill="none" stroke="var(--color-domain-8)" strokeWidth="1.5" strokeLinejoin="round" />
          <text x="484" y="49" fontSize="9.5" fontWeight="700" fill="var(--color-text)">O(1) Book</text>
          <text x="484" y="63" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--color-domain-8)">2.1G · 4KB/tok</text>

          {/* FLOOR 2: System RAM (Middle Story) */}
          <rect
            x="22" y="86" width="576" height="55" rx="9"
            fill={isFullGpu ? 'var(--color-bg-subtle)' : 'color-mix(in srgb, var(--color-domain-5) 10%, var(--color-bg-subtle))'}
            stroke={isFullGpu ? 'var(--color-border-subtle)' : 'var(--color-domain-5)'}
            strokeWidth={isFullGpu ? '1.2' : '1.7'}
          />
          <text x="34" y="106" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-5)">
            FLOOR 2 · RAM
          </text>
          <text x="34" y="122" fontSize="10" fill="var(--color-text-muted)">{ram} GB Pool</text>

          {isFullGpu ? (
            <g>
              <rect x="152" y="95" width="436" height="37" rx="7" fill="var(--color-bg)" stroke="var(--color-border-subtle)" strokeDasharray="4 4" />
              <text x="370" y="117" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                Empty · All Experts Downstairs on Floor 1
              </text>
            </g>
          ) : (
            <g>
              {Array.from({ length: ramSlots }, (_, k) => {
                const h = SLOT_HEIGHTS[p.hotSlots + k] + 8;
                return <rect key={k} x={152 + k * 30} y={133 - h} width="24" height={h} rx="4" fill="var(--color-domain-5)" opacity="0.82" />;
              })}
              <text x="584" y="118" textAnchor="end" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-5)">
                {ramPoolGB} GB Warm
              </text>
            </g>
          )}

          {/* FLOOR 1: Fast GPU VRAM (Ground Floor) */}
          <rect
            x="22" y="147" width="576" height="60" rx="9"
            fill="color-mix(in srgb, var(--color-domain-4) 11%, var(--color-bg-subtle))"
            stroke="var(--color-domain-4)" strokeWidth="2"
          />
          <text x="34" y="169" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">FLOOR 1 · GPU</text>
          <text x="34" y="186" fontSize="10.5" fontWeight="700" fill="var(--color-text)">{vram} GB VRAM</text>

          {/* Pinned Backbone + Expanding Hot Expert Cache Bay */}
          <rect x="152" y="155" width="84" height="44" rx="7" fill="color-mix(in srgb, var(--color-domain-1) 22%, var(--color-bg-elevated))" stroke="var(--color-domain-1)" strokeWidth="1.5" />
          <text x="194" y="174" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-text)">Backbone</text>
          <text x="194" y="189" textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">3.2G Pin</text>

          <rect x="244" y="155" width="344" height="44" rx="7" fill="var(--color-bg)" stroke="var(--color-border-subtle)" />
          <rect
            x="245" y="156" width={hotBayWidth} height="42" rx="6"
            fill="color-mix(in srgb, var(--color-domain-4) 22%, var(--color-bg-elevated))"
            stroke="var(--color-domain-4)" strokeWidth="1.5"
            className="transition-all duration-300 motion-reduce:transition-none"
          />
          {Array.from({ length: p.hotSlots }, (_, i) => {
            const h = SLOT_HEIGHTS[i];
            return <rect key={i} x={252 + i * 27.5} y={194 - h} width="21" height={h} rx="3.5" fill="var(--color-domain-4)" opacity={i < 3 ? '0.96' : '0.8'} />;
          })}
          {!isFullGpu && (
            <text x="580" y="181" textAnchor="end" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
              {p.hotCacheGB}G Hot
            </text>
          )}

          {/* Right: PCIe Elevator Shaft */}
          <rect x="608" y="25" width="90" height="182" rx="9" fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.3" />
          <line x1="653" y1="32" x2="653" y2="200" stroke={elevatorColor} strokeWidth="2" strokeDasharray="4 4" opacity="0.6" />
          <g style={{ transform: `translateY(${elevatorY}px)` }} className="transition-transform duration-300 motion-reduce:transition-none">
            <rect x="616" y="0" width="74" height="42" rx="7" fill={`color-mix(in srgb, ${elevatorColor} 20%, var(--color-bg))`} stroke={elevatorColor} strokeWidth="1.8" />
            <text x="653" y="17" textAnchor="middle" fontSize="9" fontWeight="700" fontFamily="var(--font-mono)" fill={elevatorColor}>
              {hasSpill ? 'SSD LIFT' : isFullGpu ? 'PCIe IDLE' : 'PCIe LIFT'}
            </text>
            <text x="653" y="32" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-text)">
              {hasSpill ? 'Stalled!' : `${missPct}% miss`}
            </text>
          </g>
        </svg>

        {/* 2 Big Scannable Numbers */}
        <div className="mt-3.5 grid grid-cols-2 gap-3">
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">GPU Cache Hit</div>
            <div className="mt-0.5 flex flex-wrap items-baseline gap-2">
              <span className="font-mono text-xl font-bold text-[var(--color-domain-4)]">{p.hitPct}%</span>
              <span className="font-mono text-xs text-[var(--color-text-muted)]">Top {p.hotSlots}/12 on Floor 1</span>
            </div>
          </div>
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">Estimated Speed</div>
            <div className="mt-0.5 flex flex-wrap items-baseline gap-2">
              <span className="font-mono text-xl font-bold" style={{ color: speedColor }}>~{tokPerSec} tok/s</span>
              <span className="font-mono text-xs text-[var(--color-text-muted)]">
                {hasSpill ? 'SSD spill stall' : isFullGpu ? 'Full GPU speed' : 'PCIe streaming'}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Fixed-height 1-line bottom caption (CLS = 0) */}
      <div className="flex min-h-[50px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">{caption}</p>
      </div>
    </section>
  );
}
