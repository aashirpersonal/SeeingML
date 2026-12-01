import type { PlaygroundContext } from '@lib/types';

interface ContextPanelProps {
  context: PlaygroundContext;
}

export function ContextPanel({ context }: ContextPanelProps) {
  return (
    <div className="mb-5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3">
      <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
        Scenario
      </p>
      <p className="text-sm leading-relaxed text-[var(--color-text-muted)]">{context.scenario}</p>
      <p className="mt-2 text-xs text-[var(--color-text-subtle)]">{context.defaultStateDescription}</p>
      <p className="mt-1.5 text-xs italic text-[var(--color-text-subtle)]">{context.whatToNotice}</p>
    </div>
  );
}
