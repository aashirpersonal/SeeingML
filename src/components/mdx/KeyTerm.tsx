import type { ReactNode } from 'react';
import glossaryData from '@content/glossary.json';

interface KeyTermProps {
  id: string;
  children: ReactNode;
}

type GlossaryEntry = { id: string; term: string; definition: string };
const GLOSSARY: Record<string, GlossaryEntry> = Object.fromEntries(
  (glossaryData as GlossaryEntry[]).map((g) => [g.id, g]),
);

// Server-rendered CSS tooltip — no client hydration needed.
// Glossary lookup happens at build time via the imported JSON.
// Accessibility: the trigger is focusable (tabIndex=0) and aria-describedby
// points at the popover; the popover surfaces on hover AND on keyboard/click
// focus via group-focus-within, matching WAI-ARIA tooltip pattern.
export function KeyTerm({ id, children }: KeyTermProps) {
  const entry = GLOSSARY[id];
  const tooltipId = `kt-${id}`;
  return (
    <span className="group relative inline-block" data-glossary-id={id}>
      <span
        tabIndex={0}
        role="button"
        aria-describedby={tooltipId}
        className="cursor-help rounded-sm border-b border-dotted border-[var(--color-accent)] text-[var(--color-text)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      >
        {children}
      </span>
      <span
        id={tooltipId}
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-0 z-20 mb-2 w-64 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] p-3 shadow-lg opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-within:opacity-100"
      >
        {entry ? (
          <>
            <span className="block text-xs font-semibold text-[var(--color-text)]">
              {entry.term}
            </span>
            <span className="mt-1.5 block text-xs leading-relaxed text-[var(--color-text-muted)]">
              {entry.definition}
            </span>
          </>
        ) : (
          <span className="block text-xs text-[var(--color-text-subtle)]">{id}</span>
        )}
      </span>
    </span>
  );
}
