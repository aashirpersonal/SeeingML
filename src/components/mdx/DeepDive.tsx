import type { ReactNode } from 'react';

interface DeepDiveProps {
  title: string;
  tag?: string;
  children: ReactNode;
}

// Native <details>/<summary> progressive disclosure for optional math & Python.
// Beginners stay in plain-English visual flow; curious readers expand on demand.
// Note: never nest heading elements inside <summary> (accordion accessibility rule).
export function DeepDive({ title, tag = 'Optional', children }: DeepDiveProps) {
  return (
    <details className="deep-dive my-6 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <summary className="flex min-h-[44px] cursor-pointer items-center gap-3 px-4 py-3 text-sm font-medium text-[var(--color-text)] transition-colors hover:text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]">
        <span className="flex-1">{title}</span>
        <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
          {tag}
        </span>
      </summary>
      <div className="border-t border-[var(--color-border-subtle)] px-5 py-4 text-sm leading-relaxed text-[var(--color-text-muted)]">
        {children}
      </div>
    </details>
  );
}
