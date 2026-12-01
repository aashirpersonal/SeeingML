import { useState } from 'react';

const SYMPTOMS = [
  {
    id: 'gap',
    title: '1. 99% Train / 71% Val Gap',
    diagnosis: 'Classic Overfitting (Memorizing Training Noise)',
    cure: 'Add Dropout (p = 0.2 to 0.5 on dense layers), AdamW Weight Decay (0.01), and Early Stopping restoring the best validation checkpoint.',
    why: 'Forces redundant pathways and keeps weight norms modest so the network learns general patterns instead of individual rows.',
  },
  {
    id: 'spiky',
    title: '2. Wild Spiky Loss & Slow Start',
    diagnosis: 'Unstable Internal Layer Distributions',
    cure: 'Insert BatchNorm (after Conv layers in CNNs) or LayerNorm / RMSNorm (inside Transformer blocks), plus a short Linear Learning Rate Warmup.',
    why: 'Re-centers activations cleanly to mean 0, std 1 at every depth so higher learning rates converge smoothly without exploding.',
  },
  {
    id: 'tiny',
    title: '3. Only 800 Training Photos',
    diagnosis: 'Data Starvation (Too Few Examples for Deep Weights)',
    cure: 'Apply realistic Data Augmentation (random crops, flips, colour jitter) AND fine-tune a pretrained backbone (Transfer Learning).',
    why: 'No regulariser beats showing the model real variety! Augmentation multiplies effective dataset diversity for free.',
  },
  {
    id: 'evalbug',
    title: '4. Noisy Random Test Predictions',
    diagnosis: 'Forgot model.eval() at Inference Time!',
    cure: 'Always wrap inference in model.eval() and with torch.no_grad(): so Dropout turns OFF and BatchNorm switches to frozen running averages.',
    why: 'Leaving model.train() on during testing keeps dropping random neurons on every API request and crashes batch-size-1 BatchNorm!',
  },
] as const;

export function RegularisationToolkitLab() {
  const [selected, setSelected] = useState<string>('gap');
  const active = SYMPTOMS.find((s) => s.id === selected) ?? SYMPTOMS[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Deep Learning Regularization Doctor (Pick the Symptom)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-2" role="group" aria-label="Choose training symptom">
          {SYMPTOMS.map((s) => (
            <button
              key={s.id}
              type="button"
              aria-pressed={s.id === selected}
              onClick={() => setSelected(s.id)}
              className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-left text-xs font-semibold transition-colors ${
                s.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {s.title}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <p className="text-[var(--color-text)]">
            <strong>Diagnosis:</strong> {active.diagnosis}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-domain-4)]">First-line prescription:</strong> {active.cure}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-accent-text)]">Why it works:</strong> {active.why}
          </p>
        </div>
      </div>
    </div>
  );
}
