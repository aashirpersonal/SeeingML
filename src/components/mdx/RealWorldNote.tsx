import type { ReactNode } from 'react';
import { BlockNote } from './BlockNote';

interface RealWorldNoteProps {
  children: ReactNode;
}

export function RealWorldNote({ children }: RealWorldNoteProps) {
  return (
    <BlockNote
      label="Real World"
      borderClass="border-l-4 border-[var(--color-accent)]/70"
      bgClass="bg-[var(--color-accent)]/5"
      labelClass="text-[var(--color-text-subtle)]"
    >
      {children}
    </BlockNote>
  );
}
