import { useEffect, useId, useMemo, useState } from 'react';
import { estimateSingleStreamTokPerSec, estimateWeightGB } from '@lib/data/localLlmGuideData';

type ModelId = '8b' | '32b' | '70b';
type PrecisionId = 'fp16' | 'q4';
type ChipId = 'gpu-8' | 'gpu-24' | 'mac-128';

const MODELS = [
  { id: '8b' as const, label: '8B', name: 'Llama 3.1 8B', paramsB: 8.0, kvGB: 0.5, runtimeGB: 0.4 },
  { id: '32b' as const, label: '32B', name: 'Qwen 3 32B', paramsB: 32.8, kvGB: 1.0, runtimeGB: 0.6 },
  { id: '70b' as const, label: '70B', name: 'Llama 3.3 70B', paramsB: 70.6, kvGB: 1.3, runtimeGB: 0.9 },
];

const CHIPS = [
  { id: 'gpu-8' as const, label: '8 GB GPU', title: 'RTX 4060', totalGB: 8, usableGB: 6.9, bwGBs: 272, isUnified: false, spillBwGBs: 26 },
  { id: 'gpu-24' as const, label: '24 GB GPU', title: 'RTX 4090', totalGB: 24, usableGB: 23.0, bwGBs: 1008, isUnified: false, spillBwGBs: 26 },
  { id: 'mac-128' as const, label: '128 GB Mac', title: 'M4 Max', totalGB: 128, usableGB: 96.0, bwGBs: 546, isUnified: true, spillBwGBs: 3.5 },
];

const BOOK_H = [86, 80, 90, 83, 88, 79, 86, 82, 89, 81] as const;
const round1 = (v: number) => Math.round(v * 10) / 10;

export function ModelDeskSizerLab() {
  const [modelId, setModelId] = useState<ModelId>('8b');
  const [precision, setPrecision] = useState<PrecisionId>('fp16');
  const [chipId, setChipId] = useState<ChipId>('gpu-8');
  const [reducedMotion, setReducedMotion] = useState(false);
  const hatchId = useId();

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const model = MODELS.find((m) => m.id === modelId) ?? MODELS[0];
  const chip = CHIPS.find((c) => c.id === chipId) ?? CHIPS[0];
  const bpw = precision === 'fp16' ? 16.0 : 4.85;

  const stats = useMemo(() => {
    const weightGB = estimateWeightGB(model.paramsB, bpw);
    const totalNeededGB = round1(weightGB + model.kvGB + model.runtimeGB);
    const osGB = round1(chip.totalGB - chip.usableGB);
    const spillGB = round1(Math.max(0, totalNeededGB - chip.usableGB));
    const fits = spillGB === 0;
    const freeGB = round1(Math.max(0, chip.usableGB - totalNeededGB));

    const idealTok = estimateSingleStreamTokPerSec(weightGB, model.kvGB, chip.bwGBs, 0.78);
    let actualTok = idealTok;
    if (!fits) {
      const activeGB = weightGB + model.kvGB;
      const spilled = Math.min(activeGB, spillGB);
      const onDesk = Math.max(0, activeGB - spilled);
      const sec = onDesk / (chip.bwGBs * 0.78) + spilled / (chip.spillBwGBs * 0.78);
      actualTok = Math.max(0.1, round1(1 / Math.max(0.001, sec)));
    }
    return { weightGB, totalNeededGB, osGB, spillGB, fits, freeGB, actualTok };
  }, [model, bpw, chip]);

  // SVG layout inside viewBox="0 0 720 230"
  const deskX = 24;
  const deskW = 416;
  const deskTopY = 158;
  const innerX = deskX + 8;
  const innerW = deskW - 16;
  const osW = Math.max(36, Math.min(86, Math.round((stats.osGB / chip.totalGB) * innerW)));
  const usableW = innerW - osW - 6;

  const weightsOnDeskGB = Math.min(stats.weightGB, chip.usableGB);
  const kvOnDeskGB = Math.min(model.kvGB, Math.max(0, chip.usableGB - weightsOnDeskGB));
  const weightsW = Math.max(18, Math.round((weightsOnDeskGB / chip.usableGB) * usableW));
  const kvW = kvOnDeskGB > 0 ? Math.max(12, Math.min(usableW - weightsW, Math.round((kvOnDeskGB / chip.usableGB) * usableW))) : 0;
  const freeW = Math.max(0, usableW - weightsW - kvW);

  const deskBooks = Math.max(2, Math.min(10, Math.round(weightsW / 28)));
  const spillRatio = stats.fits ? 0 : Math.min(1, Math.max(0.28, stats.spillGB / Math.max(chip.usableGB, stats.spillGB)));
  const spillW = Math.round(spillRatio * 130);
  const spillBooks = stats.fits ? 0 : Math.max(2, Math.min(6, Math.round(spillW / 22)));

  const deskLabel = chip.isUnified ? 'MAC' : 'GPU';
  const spillTarget = chip.isUnified ? 'SWAP' : 'RAM';
  const accentColor = stats.fits ? 'var(--color-domain-4)' : 'var(--color-domain-6)';
  const anim = reducedMotion ? '' : 'transition-all duration-300 ease-out';

  const takeaway = stats.fits
    ? `All ${stats.totalNeededGB} GB fit cleanly on ${chip.title} (${stats.freeGB} GB free), streaming at ~${stats.actualTok} tok/s with zero ${spillTarget} slowdown.`
    : precision === 'fp16'
      ? `${model.label} Full 16-bit (${stats.totalNeededGB} GB) spills ${stats.spillGB} GB off ${chip.title}, slashing speed to ~${stats.actualTok} tok/s. Flip to 4-bit Quant to shrink the books over 3x.`
      : `${model.label} 4-bit (${stats.totalNeededGB} GB) still spills ${stats.spillGB} GB onto slow ${spillTarget} (~${stats.actualTok} tok/s). Pick a bigger desk to pull the books back on-chip.`;

  return (
    <section
      aria-label="GPU Desk and VRAM Sizer Interactive Lab"
      className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: GPU Desk &amp; VRAM Sizer
          </span>
        </div>
        <span
          className="inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-bold tabular-nums"
          style={{
            borderColor: accentColor,
            background: `color-mix(in srgb, ${accentColor} 14%, transparent)`,
            color: accentColor,
          }}
        >
          {stats.fits
            ? `FITS ON ${deskLabel} (${stats.totalNeededGB} / ${chip.usableGB} GB)`
            : `SPILLS +${stats.spillGB} GB TO ${spillTarget}`}
        </span>
      </div>

      <div className="px-4 pb-3 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Pick a model size and flip between{' '}
          <span className="font-semibold text-[var(--color-text)]">Full 16-bit</span> and{' '}
          <span className="font-semibold text-[var(--color-text)]">4-bit Quant</span> to see when the books fit on your GPU desk vs. spill onto the slow hallway cart.
        </p>

        {/* Controls: Model + Precision + Hardware Desk */}
        <div className="mb-3.5 flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5" role="group" aria-label="Model size">
            {MODELS.map((m) => (
              <button
                key={m.id}
                type="button"
                aria-pressed={modelId === m.id}
                onClick={() => setModelId(m.id)}
                className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-mono text-xs font-semibold transition-colors ${
                  modelId === m.id ? 'bg-[var(--color-domain-1)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5" role="group" aria-label="Precision">
            {([
              { id: 'fp16', label: 'Full 16-bit' },
              { id: 'q4', label: '4-bit Quant' },
            ] as const).map((p) => (
              <button
                key={p.id}
                type="button"
                aria-pressed={precision === p.id}
                onClick={() => setPrecision(p.id)}
                className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 text-xs font-semibold transition-colors ${
                  precision === p.id ? 'bg-[var(--color-domain-4)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 sm:ml-auto" role="group" aria-label="Hardware desk">
            {CHIPS.map((c) => (
              <button
                key={c.id}
                type="button"
                aria-pressed={chipId === c.id}
                onClick={() => setChipId(c.id)}
                className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-semibold transition-colors ${
                  chipId === c.id ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>
        </div>

        {/* Illustrated Study Desk + Rolling Hallway Cart SVG */}
        <svg
          viewBox="0 0 720 230"
          role="img"
          aria-label={`${model.name} in ${precision === 'fp16' ? 'Full 16-bit' : '4-bit Quant'} on ${chip.title}. Needs ${stats.totalNeededGB} GB out of ${chip.usableGB} GB usable. ${stats.fits ? 'Fits on desk.' : `Spills ${stats.spillGB} GB onto ${spillTarget}.`}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
        >
          <defs>
            <pattern id={hatchId} width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="7" stroke="var(--color-text-subtle)" strokeWidth="1.8" strokeOpacity="0.35" />
            </pattern>
          </defs>

          <line x1="16" y1="206" x2="704" y2="206" stroke="var(--color-border-subtle)" strokeWidth="1.5" />

          {/* Desk Title & Status Pill */}
          <text x={deskX} y="26" fontSize="12" fontWeight="700" fill="var(--color-text)">
            {chip.title} Study Desk
          </text>
          <text x={deskX} y="41" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            {chip.usableGB} GB usable · {chip.bwGBs.toLocaleString()} GB/s
          </text>
          <rect x="318" y="13" width="122" height="22" rx="11" fill={accentColor} fillOpacity="0.16" stroke={accentColor} strokeWidth="1.2" />
          <text x="379" y="27.5" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill={accentColor}>
            {stats.fits ? `FITS ON ${deskLabel}` : 'DESK FULL'}
          </text>

          {/* Desk Workspace + Hatched OS Slice */}
          <rect x={innerX} y="54" width={innerW} height="102" rx="7" fill="var(--color-bg-subtle)" fillOpacity="0.65" stroke="var(--color-border-subtle)" strokeDasharray="4 4" strokeWidth="1" />
          <rect x={innerX + innerW - osW} y="56" width={osW - 2} height="98" rx="5" fill={`url(#${hatchId})`} stroke="var(--color-border)" strokeWidth="1" />
          <text x={innerX + innerW - osW / 2} y="102" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">OS</text>
          <text x={innerX + innerW - osW / 2} y="116" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{stats.osGB}G</text>

          {/* Model Weight Book Blocks */}
          {Array.from({ length: deskBooks }).map((_, i) => {
            const bw = weightsW / deskBooks;
            const bx = innerX + 2 + i * bw;
            const bh = BOOK_H[i % BOOK_H.length];
            const by = deskTopY - 2 - bh;
            return (
              <g key={`b-${i}`} className={anim}>
                <rect x={Number(bx.toFixed(1))} y={by} width={Number(Math.max(4, bw - 2).toFixed(1))} height={bh} rx="3" fill="var(--color-domain-1)" fillOpacity={i % 2 === 0 ? 0.92 : 0.78} stroke="var(--color-bg)" strokeWidth="1" />
                <line x1={Number((bx + 2).toFixed(1))} y1={by + 10} x2={Number((bx + Math.max(4, bw - 4)).toFixed(1))} y2={by + 10} stroke="#ffffff" strokeOpacity="0.28" strokeWidth="1.5" />
              </g>
            );
          })}
          {weightsW >= 78 && (
            <g>
              <rect x={Number((innerX + 2 + weightsW / 2 - 44).toFixed(1))} y="100" width="88" height="32" rx="6" fill="var(--color-bg)" fillOpacity="0.9" stroke="var(--color-domain-1)" strokeWidth="1" />
              <text x={innerX + 2 + weightsW / 2} y="114" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-text)">Weights</text>
              <text x={innerX + 2 + weightsW / 2} y="126" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fontWeight="700" fill="var(--color-accent-text)">{round1(weightsOnDeskGB)} GB</text>
            </g>
          )}

          {/* Teal Chat Notes + Free Label */}
          {kvW > 0 && (
            <g className={anim}>
              <rect x={innerX + 3 + weightsW} y={deskTopY - 68} width={Math.max(8, kvW - 2)} height="66" rx="3" fill="var(--color-domain-3)" fillOpacity="0.92" stroke="var(--color-bg)" strokeWidth="1" />
              {kvW >= 32 && <text x={innerX + 3 + weightsW + (kvW - 2) / 2} y={deskTopY - 32} textAnchor="middle" fontSize="9" fontWeight="700" fill="#ffffff">Notes</text>}
            </g>
          )}
          {stats.fits && freeW >= 58 && (
            <text x={innerX + 2 + weightsW + kvW + freeW / 2} y="112" textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
              +{stats.freeGB}G free
            </text>
          )}

          {/* Desk Surface, Legs & Under-Desk Readout */}
          <rect x={deskX} y={deskTopY} width={deskW} height="14" rx="5" fill="var(--color-bg-elevated)" stroke={stats.fits ? 'var(--color-border)' : 'var(--color-domain-6)'} strokeWidth="1.5" />
          <rect x={deskX + 20} y={deskTopY + 14} width="12" height="34" rx="3" fill="var(--color-border)" />
          <rect x={deskX + deskW - 32} y={deskTopY + 14} width="12" height="34" rx="3" fill="var(--color-border)" />
          <text x={deskX + deskW / 2} y="196" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fontWeight="600" fill="var(--color-text-muted)">
            {stats.totalNeededGB} GB needed / {chip.usableGB} GB desk · ~{stats.actualTok} tok/s
          </text>

          {/* PCIe / Swap Bottleneck Arrow */}
          <g opacity={stats.fits ? 0.35 : 1} className={anim}>
            <line x1="448" y1="116" x2="508" y2="116" stroke={stats.fits ? 'var(--color-text-subtle)' : 'var(--color-domain-6)'} strokeWidth={stats.fits ? 1.5 : 3} strokeDasharray={stats.fits ? '4 4' : undefined} />
            {!stats.fits && <polygon points="505,109 518,116 505,123" fill="var(--color-domain-6)" />}
            <text x="482" y="104" textAnchor="middle" fontSize="9" fontWeight="700" fontFamily="var(--font-mono)" fill={stats.fits ? 'var(--color-text-subtle)' : 'var(--color-domain-6)'}>
              {stats.fits ? 'idle' : chip.isUnified ? 'SWAP' : 'PCIe'}
            </text>
            {!stats.fits && <text x="482" y="134" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">{chip.spillBwGBs} GB/s</text>}
          </g>

          {/* Rolling Hallway Cart (System RAM / Swap) */}
          <g opacity={stats.fits ? 0.36 : 1} className={anim}>
            <text x="526" y="26" fontSize="11.5" fontWeight="700" fill={stats.fits ? 'var(--color-text-subtle)' : 'var(--color-domain-6)'}>Hallway Cart</text>
            <text x="526" y="41" fontSize="9.5" fontFamily="var(--font-mono)" fill={stats.fits ? 'var(--color-text-subtle)' : 'var(--color-domain-6)'}>
              {stats.fits ? (chip.isUnified ? 'SSD Swap · Empty' : 'System RAM · Empty') : `SPILLS TO ${spillTarget} · SLOW!`}
            </text>
            <rect x="526" y="62" width="148" height="96" rx="7" fill="var(--color-bg-subtle)" stroke={stats.fits ? 'var(--color-border)' : 'var(--color-domain-6)'} strokeDasharray="5 4" strokeWidth="1.5" />
            <path d="M 674 158 L 686 158 L 692 94 L 680 94" fill="none" stroke={stats.fits ? 'var(--color-border)' : 'var(--color-domain-6)'} strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
            <rect x="524" y="158" width="154" height="10" rx="4" fill="var(--color-bg-elevated)" stroke={stats.fits ? 'var(--color-border)' : 'var(--color-domain-6)'} strokeWidth="1.3" />
            {[552, 650].map((cx) => (
              <g key={cx}>
                <circle cx={cx} cy="191" r="13" fill="var(--color-bg-elevated)" stroke={stats.fits ? 'var(--color-border)' : 'var(--color-domain-6)'} strokeWidth="2.5" />
                <circle cx={cx} cy="191" r="4" fill={stats.fits ? 'var(--color-text-subtle)' : 'var(--color-domain-6)'} />
              </g>
            ))}
            {stats.fits ? (
              <text x="600" y="116" textAnchor="middle" fontSize="11" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">Empty</text>
            ) : (
              <>
                {Array.from({ length: spillBooks }).map((_, i) => {
                  const bw = spillW / spillBooks;
                  const bh = BOOK_H[(i + 2) % BOOK_H.length] - 8;
                  return (
                    <rect key={`sb-${i}`} x={Number((535 + i * bw).toFixed(1))} y={deskTopY - 2 - bh} width={Number(Math.max(8, bw - 2).toFixed(1))} height={bh} rx="3" fill="var(--color-domain-6)" fillOpacity={i % 2 === 0 ? 0.9 : 0.72} stroke="var(--color-bg)" strokeWidth="1" />
                  );
                })}
                <rect x="556" y="100" width="88" height="24" rx="6" fill="var(--color-bg)" fillOpacity="0.92" stroke="var(--color-domain-6)" strokeWidth="1.2" />
                <text x="600" y="116" textAnchor="middle" fontSize="10.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">+{stats.spillGB} GB</text>
              </>
            )}
          </g>
        </svg>

        <div className="mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[var(--color-text-subtle)]">
          <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[var(--color-domain-1)]" aria-hidden="true" />Model weights</span>
          <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[var(--color-domain-3)]" aria-hidden="true" />Chat notes (KV)</span>
          <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm border border-[var(--color-border)] bg-[var(--color-bg-elevated)]" aria-hidden="true" />OS reserve</span>
          <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[var(--color-domain-6)]" aria-hidden="true" />Spilled overflow</span>
        </div>
      </div>

      {/* Fixed-Height Takeaway Footer (CLS = 0) */}
      <div className="flex min-h-[60px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {takeaway}
        </p>
      </div>
    </section>
  );
}
