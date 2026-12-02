import { useState } from 'react';

const CNN_PARAMS = 32 * (3 * 3 * 3 + 1); // 896 shared weights

const SIZES = [
  {
    id: '28',
    label: '28×28 (Tiny Color Icon)',
    res: 28,
    mlpParams: 28 * 28 * 3 * 256, // 602,112
    cnnParams: CNN_PARAMS,
  },
  {
    id: '64',
    label: '64×64 (Color Thumbnail)',
    res: 64,
    mlpParams: 64 * 64 * 3 * 256, // 3,145,728
    cnnParams: CNN_PARAMS,
  },
  {
    id: '224',
    label: '224×224 (Standard Photo)',
    res: 224,
    mlpParams: 224 * 224 * 3 * 256, // 38,535,168
    cnnParams: CNN_PARAMS,
  },
  {
    id: '512',
    label: '512×512 (HD Photo)',
    res: 512,
    mlpParams: 512 * 512 * 3 * 256, // 201,326,592
    cnnParams: CNN_PARAMS,
  },
] as const;

// Exact log10 bar width on a 1 (10^0) to 1B (10^9) ruler
function logBarPercent(value: number): number {
  const clamped = Math.max(1, value);
  return Number(((Math.log10(clamped) / 9) * 100).toFixed(1));
}

export function MlpVsCnnParamsLab() {
  const [selected, setSelected] = useState<string>('224');
  const active = SIZES.find((s) => s.id === selected) ?? SIZES[2];
  const ratio = Math.round(active.mlpParams / active.cnnParams).toLocaleString();
  const totalInputs = (active.res * active.res * 3).toLocaleString();
  const mlpWidth = logBarPercent(active.mlpParams);
  const cnnWidth = logBarPercent(active.cnnParams);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full"
            style={{ background: 'var(--color-domain-6)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Why Dense MLPs Explode on Photos (Parameter Sharing!)
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-xs font-semibold"
          style={{
            background: 'color-mix(in srgb, var(--color-domain-6) 16%, transparent)',
            color: 'var(--color-domain-6)',
          }}
        >
          MLP needs {ratio}× MORE weights!
        </span>
      </div>

      <div className="p-5">
        <div
          className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4"
          role="group"
          aria-label="Choose color image resolution"
        >
          {SIZES.map((s) => (
            <button
              key={s.id}
              type="button"
              aria-pressed={s.id === selected}
              onClick={() => setSelected(s.id)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                s.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs">
          {/* Honest scale banner + pixel count */}
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] pb-2.5 text-[11px] text-[var(--color-text-subtle)]">
            <span>
              Input size:{' '}
              <strong className="font-mono text-[var(--color-text)]">
                {active.res}×{active.res} × 3 RGB = {totalInputs} color numbers
              </strong>
            </span>
            <span className="rounded bg-[var(--color-bg-elevated)] px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-text-muted)]">
              Log-scale visual comparison (1,000× per tick)
            </span>
          </div>

          <div className="flex flex-col gap-4">
            {/* Dense MLP Bar */}
            <div>
              <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                <span className="font-semibold text-[var(--color-text)]">
                  Flattened Dense MLP Layer (256 neurons)
                </span>
                <span className="font-mono font-bold" style={{ color: 'var(--color-domain-6)' }}>
                  {active.mlpParams.toLocaleString()} weights
                </span>
              </div>
              <div className="relative h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <span
                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-[var(--color-border)]"
                  style={{ left: '33.3%' }}
                  aria-hidden="true"
                />
                <span
                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-[var(--color-border)]"
                  style={{ left: '66.7%' }}
                  aria-hidden="true"
                />
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${mlpWidth}%`,
                    background: 'var(--color-domain-6)',
                  }}
                />
              </div>
              <div className="mt-1 font-mono text-[11px] text-[var(--color-text-subtle)]">
                {active.res}×{active.res} × 3 RGB × 256 neurons = {active.mlpParams.toLocaleString()} connection weights
              </div>
            </div>

            {/* CNN Bar */}
            <div>
              <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                <span className="font-semibold text-[var(--color-text)]">
                  3×3 Convolutional Layer (32 shared RGB filters)
                </span>
                <span className="font-mono font-bold" style={{ color: 'var(--color-domain-4)' }}>
                  {active.cnnParams.toLocaleString()} weights (Constant!)
                </span>
              </div>
              <div className="relative h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <span
                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-[var(--color-border)]"
                  style={{ left: '33.3%' }}
                  aria-hidden="true"
                />
                <span
                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-[var(--color-border)]"
                  style={{ left: '66.7%' }}
                  aria-hidden="true"
                />
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${cnnWidth}%`,
                    background: 'var(--color-domain-4)',
                  }}
                />
              </div>
              <div className="mt-1 font-mono text-[11px] text-[var(--color-text-subtle)]">
                32 × (3×3 × 3 + 1) = 896 shared weights (32 filters, each with 27 RGB weights + 1 baseline)
              </div>
            </div>

            {/* Log-scale axis ruler */}
            <div
              className="flex items-center justify-between border-t border-[var(--color-border-subtle)] pt-1.5 font-mono text-[10px] text-[var(--color-text-subtle)]"
              aria-hidden="true"
            >
              <span>1</span>
              <span>1K</span>
              <span>1M</span>
              <span>1B</span>
            </div>
          </div>

          <div className="mt-1.5 text-[10px] text-[var(--color-text-subtle)]">
            Note: Bars use a log scale so both fit on screen. On a linear bar for a {active.res}×{active.res} photo, the CNN bar would be {ratio}× shorter (thinner than 1 pixel!).
          </div>

          <div
            role="status"
            aria-live="polite"
            className="mt-3.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 leading-relaxed text-[var(--color-text-muted)]"
          >
            <strong className="text-[var(--color-text)]">Takeaway ({active.label}): </strong>
            A dense MLP wires a separate weight to every single color value in the {active.res}×{active.res} grid, exploding to{' '}
            <strong className="text-[var(--color-text)]">{active.mlpParams.toLocaleString()} weights</strong> in just ONE layer (and forgetting what a cat looks like if it shifts 5 pixels left!). A CNN shares the exact same{' '}
            <strong className="text-[var(--color-text)]">32 tiny 3×3 templates (896 weights total)</strong> across the entire image at every resolution!
          </div>
        </div>
      </div>
    </div>
  );
}
