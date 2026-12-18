import { useState } from 'react';

const MODES = {
  sigmoid: {
    label: 'Sigmoid',
    subtitle: 'Sigmoid: learning slope is at most 0.25 per layer',
    factor: 0.25,
    factorLabel: '0.25',
    colorVar: 'var(--color-domain-6)',
    activeBtnClass: 'bg-[var(--color-domain-6)] text-[var(--color-bg)]',
    whisperDesc: 'Each layer whispers at 1/4 volume',
  },
  tanh: {
    label: 'Tanh',
    subtitle: 'Tanh: slope at input 1 is about 0.42 per layer',
    factor: 0.42,
    factorLabel: '0.42',
    colorVar: 'var(--color-domain-5)',
    activeBtnClass: 'bg-[#d4904a] text-[#1c1714]',
    whisperDesc: 'Each layer passes less than half volume',
  },
  relu: {
    label: 'ReLU',
    subtitle: 'ReLU: active neurons keep a steady 1.00 slope per layer',
    factor: 1.0,
    factorLabel: '1.00',
    colorVar: 'var(--color-domain-4)',
    activeBtnClass: 'bg-[var(--color-domain-4)] text-[var(--color-bg)]',
    whisperDesc: 'Each active layer repeats at full volume',
  },
} as const;

type ModeKey = keyof typeof MODES;

function getVolumeLabel(pct: number): string {
  if (pct >= 80) return 'Full Volume';
  if (pct >= 20) return 'Soft Voice';
  if (pct >= 3) return 'Quiet Whisper';
  if (pct >= 0.3) return 'Barely Audible';
  return 'Nearly Silent';
}

export function VanishingGradientLab() {
  const [mode, setMode] = useState<ModeKey>('sigmoid');
  const active = MODES[mode];

  // Backward learning signal flowing from Layer 6 -> Layer 1
  const layers = [6, 5, 4, 3, 2, 1].map((layerNum, idx) => {
    const strength = Number(Math.pow(active.factor, idx + 1).toFixed(5));
    const pct = Number(Math.min(100, strength * 100).toFixed(2));
    return {
      layerNum,
      step: idx + 1,
      strength,
      pct,
      volume: getVolumeLabel(pct),
    };
  });

  const layer1 = layers[layers.length - 1];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: active.colorVar }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: The Telephone Game Across 6 Layers (Vanishing Gradients)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose hidden layer activation"
        >
          {(['sigmoid', 'tanh', 'relu'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={mode === k}
              onClick={() => setMode(k)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                mode === k
                  ? MODES[k].activeBtnClass
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {MODES[k].label}
            </button>
          ))}
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-[var(--color-text)]">
              Whisper / Telephone Game: {active.whisperDesc}
            </span>
            <span className="font-mono text-[11px] font-semibold" style={{ color: active.colorVar }}>
              100% {'->'} (x {active.factorLabel})^6 {'->'} {layer1.pct}%
            </span>
          </div>
          <div className="mt-1 text-[11px] text-[var(--color-text-subtle)]">
            All weights are one here. Each step multiplies the incoming gradient by the selected activation slope.
          </div>
        </div>

        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Backward Learning Signal Traveling Output {'->'} Layer 6 {'->'} Layer 1
          </span>
          <span className="text-[11px] font-medium text-[var(--color-text-muted)]">
            {active.subtitle}
          </span>
        </div>

        <div className="flex flex-col gap-2.5" role="list" aria-label="Backward learning signal strength by layer">
          {layers.map((l) => (
            <div
              key={l.layerNum}
              role="listitem"
              className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5"
            >
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-[var(--color-text)]">
                    Layer {l.layerNum}
                    {l.layerNum === 6
                      ? ' (Closest to Output)'
                      : l.layerNum === 1
                        ? ' (Earliest Input Layer)'
                        : ''}
                  </span>
                  <span className="rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--color-text-subtle)]">
                    x {active.factorLabel}
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-[var(--color-text-subtle)]">
                    {l.volume}
                  </span>
                  <span className="font-mono font-bold" style={{ color: active.colorVar }}>
                    {l.pct >= 1 ? `${l.pct}%` : `${l.pct}% (${l.strength})`}
                  </span>
                </div>
              </div>

              <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${Math.max(1.5, l.pct)}%`,
                    background: active.colorVar,
                  }}
                />
              </div>
            </div>
          ))}
        </div>

        <div
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {mode === 'sigmoid' && (
            <>
              <strong className="text-[var(--color-text)]">
                Message lost in a whisper (Layer 1 hears just {layer1.pct}%):
              </strong>{' '}
              Every step through Sigmoid multiplies the learning signal by at most{' '}
              <span className="font-mono text-[var(--color-text)]">0.25</span>. Multiplying{' '}
              <span className="font-mono text-[var(--color-text)]">0.25</span> six times drops feedback to{' '}
              <span className="font-mono text-[var(--color-text)]">{layer1.strength}</span> ({layer1.pct}%), so
              Layer 1 weights barely budge (Vanishing Gradient). Click{' '}
              <strong className="text-[var(--color-text)]">Tanh</strong> or{' '}
              <strong className="text-[var(--color-text)]">ReLU</strong> above to hear the signal recover!
            </>
          )}

          {mode === 'tanh' && (
            <>
              <strong className="text-[var(--color-text)]">
                Louder than Sigmoid, yet still fading (Layer 1 hears {layer1.pct}%):
              </strong>{' '}
              Tanh reaches slope <span className="font-mono text-[var(--color-text)]">1.00</span> right at zero,
              but this example uses a score of 1 at each layer (slope{' '}
              <span className="font-mono text-[var(--color-text)]">0.42</span>). Across 6 layers, feedback still
              shrinks to <span className="font-mono text-[var(--color-text)]">{layer1.pct}%</span>, slowing deep
              training. Click <strong className="text-[var(--color-text)]">ReLU</strong> above to keep feedback at
              full volume!
            </>
          )}

          {mode === 'relu' && (
            <>
              <strong style={{ color: 'var(--color-domain-4)' }}>
                Full volume all the way to Layer 1 ({layer1.pct}%)!
              </strong>{' '}
              For active neurons (positive scores), ReLU keeps a steady learning slope of{' '}
              <span className="font-mono text-[var(--color-text)]">1.00</span>. Multiplying by{' '}
              <span className="font-mono text-[var(--color-text)]">1.00</span> across 6 (or even 50!) layers keeps
              the learning signal loud and crisp all the way back to the earliest weights.
            </>
          )}
        </div>
      </div>
    </div>
  );
}
