import { useMemo, useState } from 'react';
import {
  convolveValid,
  formatKernelWeight,
  getConvolutionBreakdown,
  IMAGE_PRESETS,
  KERNEL_PRESETS,
  type ImagePresetKey,
  type KernelPresetKey,
} from '@lib/utils/cnn';

function formatMapScore(val: number, isBlur: boolean): string {
  if (isBlur) return val.toFixed(1);
  if (val > 0) return `+${val}`;
  return String(val);
}

function formatProduct(val: number): string {
  if (val > 0) return `+${val}`;
  return String(val);
}

export function ConvolutionFilterLab() {
  const [imgKey, setImgKey] = useState<ImagePresetKey>('vertical');
  const [kerKey, setKerKey] = useState<KernelPresetKey>('vertEdge');
  const [focus, setFocus] = useState<{ r: number; c: number }>({ r: 1, c: 1 });

  const img = IMAGE_PRESETS[imgKey].grid;
  const ker = KERNEL_PRESETS[kerKey];
  const isBlur = kerKey === 'blur';

  const featureMap = useMemo(() => convolveValid(img, ker.weights), [img, ker.weights]);
  const breakdown = useMemo(
    () => getConvolutionBreakdown(img, ker.weights, focus.r, focus.c),
    [img, ker.weights, focus.r, focus.c],
  );

  const activeVal = featureMap[focus.r][focus.c];
  const activeScoreText = formatMapScore(activeVal, isBlur);

  // Max absolute value for crisp color scaling
  const maxAbs = Math.max(1, ...featureMap.flat().map((v) => Math.abs(v)));

  const verdict = useMemo(() => {
    if (isBlur) {
      return {
        label: 'Smooth Local Average',
        tone: 'positive' as const,
      };
    }
    if (activeVal > 0) {
      return {
        label: kerKey === 'vertEdge' ? 'Strong Vertical Edge!' : 'Strong Horizontal Edge!',
        tone: 'positive' as const,
      };
    }
    if (activeVal < 0) {
      return {
        label: kerKey === 'vertEdge' ? 'Opposite Vertical Edge!' : 'Opposite Horizontal Edge!',
        tone: 'negative' as const,
      };
    }
    return {
      label: 'Flat Region (No Edge)',
      tone: 'neutral' as const,
    };
  }, [activeVal, isBlur, kerKey]);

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
          Row {focus.r + 1}, Col {focus.c + 1} → Score:{' '}
          <strong className="text-[var(--color-accent-text)]">{activeScoreText}</strong>
        </span>
      </div>

      <div className="p-5">
        {/* Preset pickers */}
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex flex-wrap items-center gap-1.5" role="group" aria-label="Choose input image">
            <span className="mr-0.5 text-[11px] font-semibold text-[var(--color-text-subtle)]">Image:</span>
            {(['vertical', 'horizontal', 'plus'] as const).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={imgKey === k}
                onClick={() => setImgKey(k)}
                className={`min-h-[30px] cursor-pointer rounded border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                  imgKey === k
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {IMAGE_PRESETS[k].label}
              </button>
            ))}
          </div>

          <div className="inline-flex flex-wrap items-center gap-1.5" role="group" aria-label="Choose 3x3 filter">
            <span className="mr-0.5 text-[11px] font-semibold text-[var(--color-text-subtle)]">3×3 Filter:</span>
            {(['vertEdge', 'horizEdge', 'blur'] as const).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={kerKey === k}
                onClick={() => setKerKey(k)}
                className={`min-h-[30px] cursor-pointer rounded border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                  kerKey === k
                    ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {KERNEL_PRESETS[k].label}
              </button>
            ))}
          </div>
        </div>

        {/* 3-panel visual: 6x6 Input -> 3x3 Filter -> 4x4 Feature Map */}
        <div className="grid grid-cols-1 items-start gap-4 md:grid-cols-12">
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
                      className={`flex h-8 w-8 items-center justify-center rounded border font-mono text-xs font-bold transition-all ${
                        inWin
                          ? 'border-[var(--color-accent)] ring-2 ring-[var(--color-accent)]'
                          : 'border-[var(--color-border)]/70'
                      }`}
                      style={{
                        background: bright ? '#f5f0e8' : '#2a2420',
                        color: bright ? '#1c1714' : '#d5cabd',
                      }}
                    >
                      {val}
                    </div>
                  );
                }),
              )}
            </div>
            <div className="mt-1.5 flex items-center justify-center gap-3 text-[10px] text-[var(--color-text-subtle)]">
              <span className="inline-flex items-center gap-1">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-sm border border-[var(--color-border)]"
                  style={{ background: '#2a2420' }}
                  aria-hidden="true"
                />
                1 = dark
              </span>
              <span className="inline-flex items-center gap-1">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-sm border border-[var(--color-border)]"
                  style={{ background: '#f5f0e8' }}
                  aria-hidden="true"
                />
                8 = bright
              </span>
            </div>
          </div>

          {/* 3x3 Kernel */}
          <div className="md:col-span-3">
            <span className="mb-2 block text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              3×3 Filter (Kernel)
            </span>
            <div className="mx-auto grid w-fit grid-cols-3 gap-1 rounded-[var(--radius-md)] border border-[var(--color-accent)]/40 bg-[var(--color-bg)] p-2">
              {ker.weights.map((row, r) =>
                row.map((w, c) => {
                  const bg =
                    w > 0
                      ? 'color-mix(in srgb, var(--color-domain-4) 20%, var(--color-bg-elevated))'
                      : w < 0
                        ? 'color-mix(in srgb, var(--color-domain-6) 20%, var(--color-bg-elevated))'
                        : 'var(--color-bg-elevated)';
                  const textColor =
                    w > 0
                      ? 'var(--color-domain-4)'
                      : w < 0
                        ? 'var(--color-domain-6)'
                        : 'var(--color-text-subtle)';
                  return (
                    <div
                      key={`${r}-${c}`}
                      className="flex h-9 w-9 items-center justify-center rounded font-mono text-[11px] font-bold"
                      style={{ background: bg, color: textColor }}
                    >
                      {formatKernelWeight(w)}
                    </div>
                  );
                }),
              )}
            </div>
            <span className="mt-1.5 block text-center font-mono text-[10px] text-[var(--color-text-subtle)]">
              Multiply &amp; sum 9 pairs {'->'}
            </span>
          </div>

          {/* 4x4 Output Feature Map (clickable!) */}
          <div className="md:col-span-4">
            <span className="mb-2 block text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              4×4 Feature Map (Click Any Cell!)
            </span>
            <div className="mx-auto grid w-fit grid-cols-4 gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
              {featureMap.map((row, r) =>
                row.map((val, c) => {
                  const selected = focus.r === r && focus.c === c;
                  const pct = Math.round(Math.min(44, (Math.abs(val) / maxAbs) * 34 + 10));
                  const bg =
                    Math.abs(val) < 0.05
                      ? 'var(--color-bg-elevated)'
                      : val > 0
                        ? `color-mix(in srgb, var(--color-domain-4) ${pct}%, var(--color-bg-elevated))`
                        : `color-mix(in srgb, var(--color-domain-6) ${pct}%, var(--color-bg-elevated))`;
                  const labelText = formatMapScore(val, isBlur);
                  return (
                    <button
                      key={`${r}-${c}`}
                      type="button"
                      aria-label={`Inspect output cell row ${r + 1} column ${c + 1} with score ${labelText}`}
                      aria-pressed={selected}
                      onClick={() => setFocus({ r, c })}
                      className={`flex h-10 w-10 cursor-pointer items-center justify-center rounded font-mono text-xs font-bold text-[var(--color-text)] transition-transform hover:scale-105 ${
                        selected ? 'ring-2 ring-[var(--color-accent)]' : ''
                      }`}
                      style={{ background: bg }}
                    >
                      {labelText}
                    </button>
                  );
                }),
              )}
            </div>
            {/* Color key */}
            <div className="mt-2 flex flex-wrap items-center justify-center gap-x-3 gap-y-1 text-[10px] text-[var(--color-text-subtle)]">
              <span className="inline-flex items-center gap-1">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-sm"
                  style={{ background: 'var(--color-domain-4)' }}
                  aria-hidden="true"
                />
                Green (+ match)
              </span>
              <span className="inline-flex items-center gap-1">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-sm border border-[var(--color-border)] bg-[var(--color-bg-elevated)]"
                  aria-hidden="true"
                />
                0 (flat)
              </span>
              <span className="inline-flex items-center gap-1">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-sm"
                  style={{ background: 'var(--color-domain-6)' }}
                  aria-hidden="true"
                />
                Coral (- opposite edge)
              </span>
            </div>
          </div>
        </div>

        {/* Crisp live 9-pair arithmetic breakdown */}
        <div className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Live 9-Pair Math for Row {focus.r + 1}, Col {focus.c + 1}
            </span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
              style={{
                background:
                  verdict.tone === 'positive'
                    ? 'color-mix(in srgb, var(--color-domain-4) 18%, transparent)'
                    : verdict.tone === 'negative'
                      ? 'color-mix(in srgb, var(--color-domain-6) 18%, transparent)'
                      : 'var(--color-bg-elevated)',
                color:
                  verdict.tone === 'positive'
                    ? 'var(--color-domain-4)'
                    : verdict.tone === 'negative'
                      ? 'var(--color-domain-6)'
                      : 'var(--color-text-muted)',
              }}
            >
              {activeScoreText} {'->'} {verdict.label}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
            {breakdown.pairs.map((pair) => {
              const pTone =
                pair.product > 0
                  ? 'var(--color-domain-4)'
                  : pair.product < 0
                    ? 'var(--color-domain-6)'
                    : 'var(--color-text-subtle)';
              return (
                <div
                  key={`${pair.row}-${pair.col}`}
                  className="flex flex-wrap items-center justify-center gap-1 rounded border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-1.5 py-1 text-center"
                >
                  <span className="text-[var(--color-text)]">{pair.pixel}</span>
                  <span className="text-[var(--color-text-subtle)]">×</span>
                  <span className="text-[var(--color-accent-text)]">
                    {pair.weight < 0 ? `(${pair.weightLabel})` : pair.weightLabel}
                  </span>
                  {!isBlur && (
                    <>
                      <span className="text-[var(--color-text-subtle)]">=</span>
                      <strong style={{ color: pTone }}>{formatProduct(Math.round(pair.product))}</strong>
                    </>
                  )}
                </div>
              );
            })}
          </div>

          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-2 font-mono text-xs text-[var(--color-text-muted)]">
            {isBlur ? (
              <span>
                Sum of 9 pixels / 9 = <strong className="text-[var(--color-text)]">{breakdown.pixelSum} / 9</strong> ={' '}
                <strong style={{ color: 'var(--color-domain-4)' }}>{activeScoreText}</strong>
              </span>
            ) : (
              <span>
                Sum of 9 matching products ={' '}
                <strong
                  style={{
                    color:
                      activeVal > 0
                        ? 'var(--color-domain-4)'
                        : activeVal < 0
                          ? 'var(--color-domain-6)'
                          : 'var(--color-text)',
                  }}
                >
                  {activeScoreText}
                </strong>{' '}
                {'->'} {verdict.label}
              </span>
            )}
          </div>
        </div>

        <div role="status" aria-live="polite" className="mt-3.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">
            {ker.label} at Row {focus.r + 1}, Col {focus.c + 1}:
          </strong>{' '}
          {isBlur
            ? `Every pixel in the purple 3×3 window gets an equal 1/9 vote, averaging their brightness to ${activeScoreText}. Notice how flat regions of 8s average cleanly to 8.0, while sharp edges soften into middle values.`
            : activeVal > 0
              ? `Bright 8s lined up with the +1 side of the filter while dark 1s lined up with the -1 side, adding up to ${activeScoreText} (green match)! Click a flat area to see the score drop to 0.`
              : activeVal < 0
                ? `This boundary runs in the opposite direction (bright 8s on the -1 side, dark 1s on the +1 side), producing ${activeScoreText} (coral). The filter still spots the edge, just reversed!`
                : `All 9 pixels in this purple window sit on a flat uniform patch, so the -1 and +1 weights cancel out to exactly 0! Click a cell right over a brightness jump to watch the score spike.`}
        </div>
      </div>
    </div>
  );
}
