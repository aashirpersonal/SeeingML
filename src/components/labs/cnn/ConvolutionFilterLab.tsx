import { useMemo, useState } from 'react';
import {
  convolveValid,
  IMAGE_PRESETS,
  KERNEL_PRESETS,
  type ImagePresetKey,
  type KernelPresetKey,
} from '@lib/utils/cnn';

export function ConvolutionFilterLab() {
  const [imgKey, setImgKey] = useState<ImagePresetKey>('vertical');
  const [kerKey, setKerKey] = useState<KernelPresetKey>('vertEdge');
  const [focus, setFocus] = useState<{ r: number; c: number }>({ r: 1, c: 1 });

  const img = IMAGE_PRESETS[imgKey].grid;
  const ker = KERNEL_PRESETS[kerKey];
  const featureMap = useMemo(() => convolveValid(img, ker.weights), [img, ker.weights]);

  const activeVal = featureMap[focus.r][focus.c];

  // Max absolute value for crisp colour scaling
  const maxAbs = Math.max(1, ...featureMap.flat().map((v) => Math.abs(v)));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Slide a 3×3 Filter Across Pixels (Click Any Output Cell!)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Window ({focus.r}, {focus.c}) → Score:{' '}
          <strong className="text-[var(--color-accent-text)]">{activeVal}</strong>
        </span>
      </div>

      <div className="p-5">
        {/* Preset pickers */}
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex flex-wrap items-center gap-1" role="group" aria-label="Choose input image">
            <span className="mr-1 text-[11px] font-semibold text-[var(--color-text-subtle)]">Image:</span>
            {(['vertical', 'horizontal', 'plus'] as const).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={imgKey === k}
                onClick={() => setImgKey(k)}
                className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 text-xs font-medium ${
                  imgKey === k
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                }`}
              >
                {IMAGE_PRESETS[k].label}
              </button>
            ))}
          </div>

          <div className="inline-flex flex-wrap items-center gap-1" role="group" aria-label="Choose 3x3 filter kernel">
            <span className="mr-1 text-[11px] font-semibold text-[var(--color-text-subtle)]">3×3 Filter:</span>
            {(['vertEdge', 'horizEdge', 'blur'] as const).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={kerKey === k}
                onClick={() => setKerKey(k)}
                className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 text-xs font-medium ${
                  kerKey === k
                    ? 'border-[#4aaa80] bg-[#4aaa80] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                }`}
              >
                {KERNEL_PRESETS[k].label}
              </button>
            ))}
          </div>
        </div>

        {/* 3-panel visual: 6x6 Input -> 3x3 Filter -> 4x4 Feature Map */}
        <div className="grid grid-cols-1 items-center gap-4 md:grid-cols-12">
          {/* Input 6x6 */}
          <div className="md:col-span-5">
            <span className="mb-2 block text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              6×6 Input Pixels (Purple = 3×3 Window)
            </span>
            <div className="mx-auto grid w-fit grid-cols-6 gap-1 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
              {img.map((row, r) =>
                row.map((val, c) => {
                  const inWin = r >= focus.r && r < focus.r + 3 && c >= focus.c && c < focus.c + 3;
                  const bright = val > 4;
                  return (
                    <div
                      key={`${r}-${c}`}
                      className={`flex h-8 w-8 items-center justify-center rounded font-mono text-xs font-bold transition-all ${
                        inWin ? 'ring-2 ring-[var(--color-accent)]' : ''
                      }`}
                      style={{
                        background: bright ? 'var(--color-text)' : 'var(--color-bg-elevated)',
                        color: bright ? 'var(--color-bg)' : 'var(--color-text-subtle)',
                      }}
                    >
                      {val}
                    </div>
                  );
                }),
              )}
            </div>
          </div>

          {/* 3x3 Kernel */}
          <div className="md:col-span-3">
            <span className="mb-2 block text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              3×3 Kernel Weights
            </span>
            <div className="mx-auto grid w-fit grid-cols-3 gap-1 rounded-[var(--radius-md)] border border-[var(--color-accent)]/40 bg-[var(--color-bg)] p-2">
              {ker.weights.map((row, r) =>
                row.map((w, c) => (
                  <div
                    key={`${r}-${c}`}
                    className="flex h-9 w-9 items-center justify-center rounded bg-[var(--color-accent-subtle)] font-mono text-[11px] font-bold text-[var(--color-accent-text)]"
                  >
                    {w > 0 && w === 1 ? '+1' : w}
                  </div>
                )),
              )}
            </div>
            <span className="mt-1.5 block text-center font-mono text-[10px] text-[var(--color-text-subtle)]">
              Multiply &amp; sum 9 pairs →
            </span>
          </div>

          {/* 4x4 Output Feature Map (clickable!) */}
          <div className="md:col-span-4">
            <span className="mb-2 block text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              4×4 Output Map (Click Cells!)
            </span>
            <div className="mx-auto grid w-fit grid-cols-4 gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
              {featureMap.map((row, r) =>
                row.map((val, c) => {
                  const selected = focus.r === r && focus.c === c;
                  const intensity = Number(Math.min(0.85, Math.abs(val) / maxAbs * 0.72 + 0.08).toFixed(2));
                  const bg =
                    Math.abs(val) < 0.05
                      ? 'var(--color-bg-elevated)'
                      : val > 0
                        ? `rgba(74, 170, 128, ${intensity})`
                        : `rgba(196, 92, 92, ${intensity})`;
                  return (
                    <button
                      key={`${r}-${c}`}
                      type="button"
                      aria-label={`Inspect output cell row ${r + 1} column ${c + 1} with score ${val}`}
                      aria-pressed={selected}
                      onClick={() => setFocus({ r, c })}
                      className={`flex h-10 w-10 cursor-pointer items-center justify-center rounded font-mono text-xs font-bold text-[var(--color-text)] transition-transform hover:scale-105 ${
                        selected ? 'ring-2 ring-[var(--color-accent)]' : ''
                      }`}
                      style={{ background: bg }}
                    >
                      {val}
                    </button>
                  );
                }),
              )}
            </div>
          </div>
        </div>

        <p aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">{ker.label}:</strong> {ker.desc} Notice how flat uniform regions output <strong>0</strong> under edge filters, while true boundaries pop straight out!
        </p>
      </div>
    </div>
  );
}
