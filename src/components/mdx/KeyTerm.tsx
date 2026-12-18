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

// Native popovers work with keyboard, touch and Escape without a React island.
export function KeyTerm({ id, children }: KeyTermProps) {
  const entry = GLOSSARY[id];
  if (!entry) throw new Error('Unknown glossary entry: ' + id);
  const target = 'kt-' + id;
  return (
    <span data-glossary-id={id}>
      <button
        type="button"
        popoverTarget={target}
        className="cursor-help border-b border-dotted border-[var(--ink-accent)] text-[var(--color-text)]"
      >
        {children}
      </button>
      <span id={target} popover="auto" className="info-tip-popover">
        <strong className="mb-1 block text-sm">{entry.term}</strong>
        <span className="block text-sm leading-relaxed">{entry.definition}</span>
      </span>
    </span>
  );
}
