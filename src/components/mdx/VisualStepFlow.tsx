import { renderVisualIcon, type VisualAccentId, type VisualIconId } from './VersusCard';

const ACCENT_VAR: Record<VisualAccentId, string> = {
  violet: 'var(--color-domain-1)',
  teal: 'var(--color-domain-8)',
  emerald: 'var(--color-domain-4)',
  amber: 'var(--color-domain-5)',
  rose: 'var(--color-domain-7)',
};

export interface VisualStep {
  readonly step: string;
  readonly icon: VisualIconId;
  readonly accent: VisualAccentId;
  readonly title: string;
  readonly caption: string;
}

interface VisualStepFlowProps {
  readonly title?: string;
  readonly steps: readonly VisualStep[];
}

// Static SSR visual step pipeline (0 KB JS) for crisp 3-to-4 step mental models.
export function VisualStepFlow({ title, steps }: VisualStepFlowProps) {
  return (
    <div className="not-prose my-6 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4 sm:p-5">
      {title && (
        <div className="mb-3.5 text-xs font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
          {title}
        </div>
      )}
      <div className={`grid grid-cols-1 gap-3 ${steps.length === 4 ? 'sm:grid-cols-4' : 'sm:grid-cols-3'}`}>
        {steps.map((s, idx) => {
          const color = ACCENT_VAR[s.accent];
          return (
            <div key={s.step} className="relative flex flex-col rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
              <div className="flex items-center justify-between gap-2">
                <span
                  className="flex h-8 w-8 items-center justify-center rounded-[var(--radius-md)] border"
                  style={{
                    borderColor: `color-mix(in srgb, ${color} 45%, transparent)`,
                    background: `color-mix(in srgb, ${color} 14%, transparent)`,
                  }}
                >
                  {renderVisualIcon(s.icon, color)}
                </span>
                <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  {s.step}
                </span>
              </div>
              <div className="mt-2.5 text-sm font-bold text-[var(--color-text)]">{s.title}</div>
              <p className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)]">{s.caption}</p>
              {idx < steps.length - 1 && (
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute -right-2.5 top-1/2 z-10 hidden -translate-y-1/2 rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-1 text-[10px] font-bold text-[var(--color-text-subtle)] sm:inline-block"
                >
                  →
                </span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
