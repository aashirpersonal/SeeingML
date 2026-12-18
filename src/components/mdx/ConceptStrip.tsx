import { linkTarget } from '@lib/utils/linkTarget';
import { renderVisualIcon, type VisualAccentId, type VisualIconId } from './VersusCard';

const ACCENT_VAR: Record<VisualAccentId, string> = {
  violet: 'var(--color-domain-1)',
  teal: 'var(--color-domain-8)',
  emerald: 'var(--color-domain-4)',
  amber: 'var(--color-domain-5)',
  rose: 'var(--color-domain-7)',
};

export interface ConceptStripItem {
  readonly icon: VisualIconId;
  readonly accent: VisualAccentId;
  readonly tag?: string;
  readonly title: string;
  readonly summary: string;
  readonly href?: string;
  readonly linkLabel?: string;
}

interface ConceptStripProps {
  readonly items: readonly ConceptStripItem[];
}

// Static SSR 3-column icon-first visual concept strip (0 KB JS).
export function ConceptStrip({ items }: ConceptStripProps) {
  return (
    <div className="not-prose my-6 grid grid-cols-1 gap-3.5 sm:grid-cols-3">
      {items.map((item) => {
        const color = ACCENT_VAR[item.accent];
        return (
          <div
            key={item.title}
            className="flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4"
          >
            <div>
              <div className="flex items-center justify-between gap-2">
                <span
                  className="flex h-9 w-9 items-center justify-center rounded-[var(--radius-md)] border"
                  style={{
                    borderColor: `color-mix(in srgb, ${color} 45%, transparent)`,
                    background: `color-mix(in srgb, ${color} 14%, transparent)`,
                  }}
                >
                  {renderVisualIcon(item.icon, color)}
                </span>
                {item.tag && (
                  <span
                    className="rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider"
                    style={{
                      color,
                      background: `color-mix(in srgb, ${color} 14%, transparent)`,
                    }}
                  >
                    {item.tag}
                  </span>
                )}
              </div>
              <h3 className="mt-3 text-sm font-bold text-[var(--color-text)]">{item.title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
                {item.summary}
              </p>
            </div>
            {item.href && (
              <a
                href={item.href}
                {...linkTarget(item.href)}
                className="mt-3 inline-flex items-center gap-1 text-xs font-semibold text-[var(--color-accent-text)] underline decoration-[var(--color-accent)]/45 underline-offset-2 transition-colors hover:text-[var(--color-text)] hover:decoration-[var(--color-accent)]"
              >
                {item.linkLabel ?? 'Explore visually'} →
              </a>
            )}
          </div>
        );
      })}
    </div>
  );
}
