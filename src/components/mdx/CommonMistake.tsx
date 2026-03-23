import type { ReactNode } from 'react';
import { BlockNote } from './BlockNote';

interface CommonMistakeProps {
  children: ReactNode;
}

export function CommonMistake({ children }: CommonMistakeProps) {
  return (
    <BlockNote
      label="Common Mistake"
      borderClass="border-l-4 border-red-500/70"
      bgClass="bg-red-500/5"
      labelClass="text-[var(--color-text-subtle)]"
    >
      {children}
    </BlockNote>
  );
}
