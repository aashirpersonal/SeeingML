import { useState } from 'react';

const SIZES = [
  {
    id: '28',
    label: '28×28 (MNIST Digit)',
    res: 28,
    mlpParams: 784 * 3 * 256, // 602,112
    cnnParams: 3 * 3 * 3 * 32 + 32, // 896
    mlpBar: 14,
  },
  {
    id: '64',
    label: '64×64 (Thumbnail)',
    res: 64,
    mlpParams: 64 * 64 * 3 * 256, // 3,145,728
    cnnParams: 896,
    mlpBar: 36,
  },
  {
    id: '224',
    label: '224×224 (ImageNet Photo)',
    res: 224,
    mlpParams: 224 * 224 * 3 * 256, // 38,535,168
    cnnParams: 896,
    mlpBar: 74,
  },
  {
    id: '512',
    label: '512×512 (HD Photo)',
    res: 512,
    mlpParams: 512 * 512 * 3 * 256, // 201,326,592
    cnnParams: 896,
    mlpBar: 100,
  },
] as const;

export function MlpVsCnnParamsLab() {
  const [selected, setSelected] = useState<string>('224');
  const active = SIZES.find((s) => s.id === selected) ?? SIZES[2];
  const ratio = Math.round(active.mlpParams / active.cnnParams).toLocaleString();

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Why Dense MLPs Explode on Photos (Parameter Sharing!)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold text-[#c45c5c]">
          MLP needs {ratio}× MORE weights!
        </span>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Choose photo resolution">
          {SIZES.map((s) => (
            <button
              key={s.id}
              type="button"
              aria-pressed={s.id === selected}
              onClick={() => setSelected(s.id)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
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
          <div className="flex flex-col gap-3.5">
            <div>
              <div className="mb-1 flex items-center justify-between">
                <span className="font-semibold text-[var(--color-text)]">Flattened Dense MLP Layer (256 units on RGB image)</span>
                <span className="font-mono font-bold text-[#c45c5c]">{active.mlpParams.toLocaleString()} weights</span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div className="h-full rounded-full bg-[#c45c5c] transition-all duration-300" style={{ width: `${active.mlpBar}%` }} />
              </div>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between">
                <span className="font-semibold text-[var(--color-text)]">3×3 Convolutional Layer (32 RGB shared filters)</span>
                <span className="font-mono font-bold text-[var(--color-domain-4)]">{active.cnnParams.toLocaleString()} weights (Constant!)</span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div className="h-full rounded-full bg-[#4aaa80]" style={{ width: '2%' }} />
              </div>
            </div>
          </div>

          <p aria-live="polite" className="mt-4 leading-relaxed text-[var(--color-text-muted)]">
            A dense MLP assigns a brand-new weight to EVERY pixel coordinate, exploding to <strong>{active.mlpParams.toLocaleString()} weights</strong> in just ONE layer on a {active.res}×{active.res} photo (and forgetting what a cat looks like if it moves 5 pixels left!). A CNN reuses the exact same <strong>32 tiny 3×3 filters (896 total weights)</strong> across the entire image regardless of resolution!
          </p>
        </div>
      </div>
    </div>
  );
}
