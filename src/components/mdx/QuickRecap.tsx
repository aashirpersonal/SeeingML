import { BlockNote } from './BlockNote';

interface QuickRecapProps {
  points: string[];
}

export function QuickRecap({ points }: QuickRecapProps) {
  return (
    <BlockNote
      label="Key Points"
      borderClass="border-l-4 border-[var(--color-border)]"
      bgClass="bg-[var(--color-bg-elevated)]"
      labelClass="text-[var(--color-text-muted)]"
    >
      <ul className="mt-1 space-y-2">
        {points.map((point, i) => (
          <li key={i} className="flex items-start gap-2 text-sm text-[var(--color-text-muted)]">
            <span className="mt-0.5 shrink-0 text-[var(--color-accent)]">✓</span>
            <span>{point}</span>
          </li>
        ))}
      </ul>
    </BlockNote>
  );
}
