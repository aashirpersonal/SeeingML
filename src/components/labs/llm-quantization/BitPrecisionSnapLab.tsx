import { useEffect, useMemo, useState } from 'react';
import { GUIDE_QUANT_VARIANTS, estimateWeightGB } from '@lib/data/localLlmGuideData';

type PrecisionId = 'fp16' | 'q8' | 'q4' | 'iq2';

interface PrecisionPreset {
  readonly id: PrecisionId;
  readonly pillLabel: string;
  readonly notchesLabel: string;
  readonly levels: number;
  readonly bpw: number;
  readonly qualityOn: number;
  readonly qualityOff: number;
  readonly accent: string;
  readonly ratioTag: string;
}

const NORMAL_VALS = [-0.78, -0.57, -0.36, -0.15, 0.13, 0.35, 0.58, 0.79] as const;
const WEIGHTS = [
  { id: 0, val: -2.85, isVip: true },
  ...NORMAL_VALS.map((val, i) => ({ id: i + 1, val, isVip: false })),
  { id: 9, val: 2.95, isVip: true },
] as const;

const IQ2_BOOK = [-0.88, -0.26, 0.26, 0.88] as const;
const AXIS_MAX = 3.2;
const NORMAL_MAX = 0.82;
const GLOBAL_MAX = 2.95;

const bpwOf = (id: string, fallback: number) =>
  GUIDE_QUANT_VARIANTS.find((v) => v.id === id)?.bpw ?? fallback;

const PRESETS: readonly PrecisionPreset[] = [
  { id: 'fp16', pillLabel: '16-bit FP16', notchesLabel: '65,536 shades', levels: 65536, bpw: bpwOf('fp16', 16.0), qualityOn: 100, qualityOff: 100, accent: 'var(--color-domain-1)', ratioTag: 'Baseline' },
  { id: 'q8', pillLabel: '8-bit Q8', notchesLabel: '256 notches', levels: 256, bpw: bpwOf('q8_0', 8.5), qualityOn: 99.8, qualityOff: 99.1, accent: 'var(--color-domain-8)', ratioTag: '1.9x smaller' },
  { id: 'q4', pillLabel: '4-bit Q4_K_M', notchesLabel: '16 notches', levels: 16, bpw: bpwOf('q4_k_m', 4.85), qualityOn: 97.5, qualityOff: 89.0, accent: 'var(--color-domain-4)', ratioTag: '3.3x smaller' },
  { id: 'iq2', pillLabel: '2-bit IQ2', notchesLabel: '4 notches', levels: 4, bpw: bpwOf('iq2_s', 2.5), qualityOn: 88, qualityOff: 72, accent: 'var(--color-domain-5)', ratioTag: '6.4x smaller' },
];

function snapValue(val: number, maxRange: number, levels: number, useBook: boolean): number {
  if (levels >= 1000) return val;
  if (useBook) {
    const norm = val / maxRange;
    const best = IQ2_BOOK.reduce((a, b) => (Math.abs(norm - b) < Math.abs(norm - a) ? b : a));
    return best * maxRange;
  }
  const half = (levels - 1) / 2;
  const step = maxRange / half;
  const idx = Math.max(-Math.floor(half), Math.min(Math.floor(half), Math.round(val / step)));
  return idx * step;
}

const toX = (val: number) => Number((360 + (val / AXIS_MAX) * 304).toFixed(1));
const ROOM_LEFT = toX(-0.88);
const ROOM_W = Number((toX(0.88) - ROOM_LEFT).toFixed(1));

export function BitPrecisionSnapLab() {
  const [presetId, setPresetId] = useState<PrecisionId>('q4');
  const [shieldOn, setShieldOn] = useState<boolean>(true);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[2];
  const animStyle = { transition: reducedMotion ? 'none' : 'all 280ms cubic-bezier(0.22, 1, 0.36, 1)' };
  const activeMiniRoom = shieldOn && preset.id !== 'fp16';

  const sim = useMemo(() => {
    const isFp16 = preset.id === 'fp16';
    const isIq2 = preset.id === 'iq2';
    const normalRange = shieldOn ? NORMAL_MAX : GLOBAL_MAX;

    const snapped = WEIGHTS.map((w) => {
      if (isFp16) return { ...w, q: w.val };
      const q =
        shieldOn && w.isVip
          ? snapValue(w.val, GLOBAL_MAX, 64, false)
          : snapValue(w.val, normalRange, preset.levels, isIq2);
      return { ...w, q };
    });

    const ticks: number[] = [];
    if (isIq2) IQ2_BOOK.forEach((c) => ticks.push(c * normalRange));
    else if (preset.id === 'q4') for (let i = -7; i <= 7; i++) ticks.push((i / 7.5) * normalRange);
    else if (preset.id === 'q8') for (let i = -14; i <= 14; i++) ticks.push((i / 14) * normalRange);

    const sizeGB = Math.round(estimateWeightGB(70.6, preset.bpw));
    const fp16GB = Math.round(estimateWeightGB(70.6, 16.0));
    const quality = shieldOn ? preset.qualityOn : preset.qualityOff;
    const barW = Number(Math.max(44, (sizeGB / fp16GB) * 324).toFixed(1));

    const [statusTag, statusColor] = isFp16
      ? ['Exact', 'var(--color-domain-1)']
      : quality >= 99
        ? ['Lossless', 'var(--color-domain-8)']
        : !shieldOn && preset.levels <= 16
          ? ['Crushed!', 'var(--color-domain-6)']
          : quality < 92
            ? ['Coarse', 'var(--color-domain-5)']
            : ['Sweet Spot', 'var(--color-domain-4)'];

    const caption = isFp16
      ? '16-bit FP16 gives 65,536 smooth shades (zero snap error), but a 70B model eats 141 GB of memory.'
      : !shieldOn && preset.levels <= 16
        ? `Shield OFF: the 2 amber VIP outliers stretch all ${preset.levels} notches out wide, starving normal weights and spiking red error stems.`
        : preset.id === 'q4'
          ? 'Outlier Shield gives normal weights a tight mini-room ruler and shields both VIPs: 70B shrinks from 141 GB to 43 GB at 97.5% quality.'
          : isIq2
            ? 'At 2-bit (just 4 notches), 70B shrinks to 22 GB, but wide snap gaps remain even with Outlier Shield ON.'
            : '8-bit Q8 packs 256 fine notches, cutting a 70B model nearly in half (75 GB) with virtually zero snap error.';

    return { snapped, ticks, sizeGB, quality, barW, statusTag, statusColor, caption };
  }, [preset, shieldOn]);

  return (
    <div className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Compact Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Paint-Swatch Precision Ruler
          </span>
        </div>
        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          {preset.pillLabel}: <strong className="text-[var(--color-accent-text)]">{preset.notchesLabel}</strong>
        </span>
      </div>

      {/* Try It + 2 Tactile Controls */}
      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Step down from 16-bit to 2-bit (and toggle Outlier Shield) to watch raw weights snap onto fewer ruler notches while the model shrinks 4x.
        </p>

        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Choose bit precision">
            {PRESETS.map((p) => {
              const active = p.id === presetId;
              return (
                <button
                  key={p.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setPresetId(p.id)}
                  className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 font-mono text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    active
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {p.pillLabel}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            aria-pressed={shieldOn}
            onClick={() => setShieldOn((prev) => !prev)}
            className="inline-flex min-h-[34px] cursor-pointer items-center gap-2 rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            style={{
              borderColor: shieldOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
              backgroundColor: `color-mix(in srgb, ${shieldOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)'} 16%, var(--color-bg))`,
              color: shieldOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
            }}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M12 3l7 3v5c0 5-3.2 8.4-7 10-3.8-1.6-7-5-7-10V6l7-3z" />
              {shieldOn && <path d="M9 12l2 2 4-4" />}
            </svg>
            Outlier Shield: {shieldOn ? 'ON' : 'OFF'}
          </button>
        </div>

        {/* Illustrated Precision Ruler + 70B Size Box SVG */}
        <svg
          viewBox="0 0 720 220"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Precision ruler showing 10 weights snapping at ${preset.pillLabel} with Outlier Shield ${shieldOn ? 'ON' : 'OFF'}. 70B model size is ${sim.sizeGB} GB at ${sim.quality}% quality.`}
        >
          <defs>
            <linearGradient id="paint-swatch-fp16" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="var(--color-domain-1)" stopOpacity="0.45" />
              <stop offset="50%" stopColor="var(--color-domain-8)" stopOpacity="0.55" />
              <stop offset="100%" stopColor="var(--color-domain-4)" stopOpacity="0.45" />
            </linearGradient>
          </defs>

          {/* Top Panel: Paint-Swatch Precision Ruler */}
          <rect x="16" y="10" width="688" height="112" rx="12" fill="var(--color-bg-subtle)" stroke="var(--color-border-subtle)" />
          <rect
            x={ROOM_LEFT}
            y="24"
            width={ROOM_W}
            height="86"
            rx="8"
            fill={activeMiniRoom ? 'var(--color-domain-4)' : 'var(--color-border)'}
            fillOpacity={activeMiniRoom ? '0.11' : '0.18'}
            stroke={activeMiniRoom ? 'var(--color-domain-4)' : 'var(--color-border)'}
            strokeOpacity="0.55"
            strokeDasharray="4 3"
          />
          <text x="360" y="20" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill={activeMiniRoom ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}>
            {activeMiniRoom ? 'MINI-ROOM RULER' : 'NORMAL WEIGHTS'}
          </text>
          <text x="26" y="51" fontSize="9" fontWeight="600" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">RAW</text>
          <text x="26" y="88" fontSize="9" fontWeight="600" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">SNAP</text>
          <line x1="68" y1="84" x2="684" y2="84" stroke="var(--color-border)" strokeWidth="2.5" strokeLinecap="round" />

          {preset.id === 'fp16' ? (
            <rect x="68" y="79" width="616" height="10" rx="5" fill="url(#paint-swatch-fp16)" />
          ) : (
            sim.ticks.map((t, i) => (
              <line
                key={i}
                x1={toX(t)}
                y1="72"
                x2={toX(t)}
                y2="96"
                stroke={preset.accent}
                strokeWidth={preset.levels <= 16 ? '2.4' : '1.4'}
                strokeOpacity={preset.levels <= 16 ? '0.85' : '0.5'}
                strokeLinecap="round"
                style={animStyle}
              />
            ))
          )}

          {sim.snapped.map((pt) => {
            const ox = toX(pt.val);
            const qx = toX(pt.q);
            const bigErr = Math.abs(qx - ox) > 4.5;
            const fill = pt.isVip ? 'var(--color-domain-5)' : bigErr ? 'var(--color-domain-6)' : 'var(--color-domain-4)';
            return (
              <g key={pt.id}>
                {pt.isVip && activeMiniRoom && (
                  <circle cx={qx} cy="84" r="11" fill="var(--color-domain-5)" fillOpacity="0.18" stroke="var(--color-domain-5)" strokeWidth="1.2" strokeDasharray="2 2" style={animStyle} />
                )}
                <line x1={ox} y1="53" x2={qx} y2="78" stroke={bigErr ? 'var(--color-domain-6)' : 'var(--color-text-subtle)'} strokeWidth={bigErr ? '2.2' : '1.2'} strokeOpacity={bigErr ? '0.95' : '0.45'} strokeLinecap="round" style={animStyle} />
                <circle cx={ox} cy="48" r="4.8" fill="var(--color-bg)" stroke={pt.isVip ? 'var(--color-domain-5)' : 'var(--color-text-muted)'} strokeWidth="1.8" />
                <circle cx={qx} cy="84" r="5.6" fill={fill} stroke="var(--color-bg)" strokeWidth="1.5" style={animStyle} />
                {pt.isVip && (
                  <text x={ox} y="34" textAnchor="middle" fontSize="9.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-5)">VIP</text>
                )}
              </g>
            );
          })}

          {/* Bottom Left Panel: Animated 70B Model Size Box */}
          <rect x="16" y="132" width="484" height="78" rx="12" fill="var(--color-bg-subtle)" stroke="var(--color-border-subtle)" />
          <text x="32" y="151" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">70B MODEL SIZE</text>
          <text x="356" y="151" textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">141 GB FP16 FULL</text>
          <rect x="32" y="160" width="324" height="34" rx="8" fill="var(--color-bg)" stroke="var(--color-border)" strokeDasharray="4 3" />
          <rect x="32" y="160" width={sim.barW} height="34" rx="8" fill={preset.accent} fillOpacity="0.88" style={animStyle} />
          <text x="372" y="178" fontSize="22" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">{sim.sizeGB} GB</text>
          <text x="372" y="195" fontSize="10" fontWeight="600" fontFamily="var(--font-mono)" fill={preset.accent}>{preset.ratioTag}</text>

          {/* Bottom Right Panel: Big Quality Pill */}
          <rect x="512" y="132" width="192" height="78" rx="12" fill="var(--color-bg-subtle)" stroke="var(--color-border-subtle)" />
          <text x="528" y="151" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">QUALITY KEPT</text>
          <text x="528" y="187" fontSize="24" fontWeight="800" fontFamily="var(--font-mono)" fill={sim.statusColor}>{sim.quality}%</text>
          <rect x="614" y="168" width="76" height="22" rx="11" fill={sim.statusColor} fillOpacity="0.16" stroke={sim.statusColor} strokeOpacity="0.5" />
          <text x="652" y="183" textAnchor="middle" fontSize="10" fontWeight="700" fill={sim.statusColor}>{sim.statusTag}</text>
        </svg>
      </div>

      {/* Fixed-Height Single-Line Dynamic Caption (CLS = 0) */}
      <div className="flex min-h-[54px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3">
        <p aria-live="polite" className="m-0 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {sim.caption}
        </p>
      </div>
    </div>
  );
}
