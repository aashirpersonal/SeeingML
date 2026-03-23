import type { ReactNode } from 'react';

type CalloutType = 'insight' | 'warning' | 'tip' | 'history';

// DRY: type→style mapping as a const — no switch statement.
// All classes use CSS vars so both warm-dark and warm-light themes work
// without any component changes.
const CALLOUT_CONFIG: Record<
  CalloutType,
  { icon: string; label: string; borderClass: string; bgClass: string; labelClass: string }
> = {
  insight: {
    icon: '💡',
    label: 'Insight',
    borderClass: 'border-l-4 border-[var(--color-accent)]/70',
    bgClass: 'bg-[var(--color-accent)]/5',
    labelClass: 'text-[var(--color-text-subtle)]',
  },
  warning: {
    icon: '⚠️',
    label: 'Warning',
    borderClass: 'border-l-4 border-[var(--color-domain-5)]/70',
    bgClass: 'bg-[var(--color-warning-subtle)]',
    labelClass: 'text-[var(--color-text-subtle)]',
  },
  tip: {
    icon: '✓',
    label: 'Tip',
    borderClass: 'border-l-4 border-[var(--color-domain-4)]/70',
    bgClass: 'bg-[var(--color-tip-subtle)]',
    labelClass: 'text-[var(--color-text-subtle)]',
  },
  history: {
    icon: '📖',
    label: 'History',
    borderClass: 'border-l-4 border-[var(--color-border)]',
    bgClass: 'bg-[var(--color-history-subtle)]',
    labelClass: 'text-[var(--color-text-subtle)]',
  },
};

interface CalloutProps {
  type: CalloutType;
  children: ReactNode;
}

export function Callout({ type, children }: CalloutProps) {
  const { icon, label, borderClass, bgClass, labelClass } = CALLOUT_CONFIG[type];

  return (
    <div className={`my-6 rounded-r-[var(--radius-md)] px-4 py-3 ${borderClass} ${bgClass}`}>
      <span className={`mb-2 block text-xs font-semibold uppercase tracking-widest ${labelClass}`}>
        {icon} {label}
      </span>
      <div className="text-sm text-[var(--color-text-muted)]">{children}</div>
    </div>
  );
}
