import type { ReactNode } from 'react';

// Internal base component — not exported from index.ts.
// Used by RealWorldNote, CommonMistake, and QuickRecap.
// Callers pass Tailwind class strings for the themed parts so no inline styles are needed.
// borderClass must include both the width (border-l-4) and color.

interface BlockNoteProps {
  label: string;
  borderClass: string;
  bgClass: string;
  labelClass: string;
  children: ReactNode;
}

export function BlockNote({ label, borderClass, bgClass, labelClass, children }: BlockNoteProps) {
  return (
    <div className={`my-6 rounded-r-[var(--radius-md)] px-4 py-3 ${borderClass} ${bgClass}`}>
      <span className={`mb-2 block text-xs font-semibold uppercase tracking-widest ${labelClass}`}>
        {label}
      </span>
      <div className="text-sm text-[var(--color-text-muted)]">{children}</div>
    </div>
  );
}
