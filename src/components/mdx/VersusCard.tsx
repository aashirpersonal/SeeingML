import type { ReactNode } from 'react';

export type VisualIconId =
  | 'terminal'
  | 'window'
  | 'apple'
  | 'bolt'
  | 'layers'
  | 'server'
  | 'tree'
  | 'chip'
  | 'box'
  | 'network'
  | 'desk'
  | 'highway'
  | 'brain'
  | 'shield'
  | 'sparkles';

export type VisualAccentId = 'violet' | 'teal' | 'emerald' | 'amber' | 'rose';

const ACCENT_VAR: Record<VisualAccentId, string> = {
  violet: 'var(--color-domain-1)',
  teal: 'var(--color-domain-8)',
  emerald: 'var(--color-domain-4)',
  amber: 'var(--color-domain-5)',
  rose: 'var(--color-domain-7)',
};

export function renderVisualIcon(icon: VisualIconId, color: string): ReactNode {
  const common = {
    width: 20,
    height: 20,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: color,
    strokeWidth: 1.9,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true,
  };

  switch (icon) {
    case 'terminal':
      return (
        <svg {...common}>
          <rect x="3" y="4" width="18" height="16" rx="3" />
          <path d="M7 10l3 2.5L7 15" />
          <path d="M12.5 15H17" />
        </svg>
      );
    case 'window':
      return (
        <svg {...common}>
          <rect x="3" y="4" width="18" height="16" rx="3" />
          <path d="M3 9h18" />
          <circle cx="6.5" cy="6.5" r="0.8" fill={color} stroke="none" />
          <circle cx="9.5" cy="6.5" r="0.8" fill={color} stroke="none" />
        </svg>
      );
    case 'apple':
      return (
        <svg {...common}>
          <rect x="4" y="4" width="16" height="16" rx="4" />
          <rect x="8" y="8" width="8" height="8" rx="1.5" />
          <path d="M9 2v2M15 2v2M9 20v2M15 20v2M2 9h2M2 15h2M20 9h2M20 15h2" />
        </svg>
      );
    case 'bolt':
      return (
        <svg {...common}>
          <path d="M13 2L4.5 13.5H12L11 22l8.5-11.5H12L13 2z" />
        </svg>
      );
    case 'layers':
      return (
        <svg {...common}>
          <path d="M12 3l9 4.5-9 4.5-9-4.5L12 3z" />
          <path d="M3 12l9 4.5 9-4.5" />
          <path d="M3 16.5L12 21l9-4.5" />
        </svg>
      );
    case 'server':
      return (
        <svg {...common}>
          <rect x="3" y="4" width="18" height="6" rx="2" />
          <rect x="3" y="14" width="18" height="6" rx="2" />
          <circle cx="7" cy="7" r="1" fill={color} stroke="none" />
          <circle cx="7" cy="17" r="1" fill={color} stroke="none" />
          <path d="M11 7h6M11 17h6" />
        </svg>
      );
    case 'tree':
      return (
        <svg {...common}>
          <circle cx="12" cy="5" r="2.5" />
          <circle cx="6" cy="18" r="2.5" />
          <circle cx="18" cy="18" r="2.5" />
          <path d="M10.5 7.2L7.2 15.6M13.5 7.2l3.3 8.4" />
        </svg>
      );
    case 'chip':
      return (
        <svg {...common}>
          <rect x="6" y="6" width="12" height="12" rx="2" />
          <rect x="9.5" y="9.5" width="5" height="5" rx="1" />
          <path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" />
        </svg>
      );
    case 'box':
      return (
        <svg {...common}>
          <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z" />
          <path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" />
        </svg>
      );
    case 'network':
      return (
        <svg {...common}>
          <rect x="2.5" y="7" width="6" height="10" rx="1.5" />
          <rect x="15.5" y="7" width="6" height="10" rx="1.5" />
          <path d="M8.5 10h7M8.5 14h7" />
        </svg>
      );
    case 'desk':
      return (
        <svg {...common}>
          <path d="M3 10h18M5 10v9M19 10v9" />
          <rect x="6" y="5" width="5" height="5" rx="1" />
          <rect x="12" y="6.5" width="5" height="3.5" rx="1" />
        </svg>
      );
    case 'highway':
      return (
        <svg {...common}>
          <path d="M4 19L9 5M20 19L15 5" />
          <path d="M12 6v3M12 12v3M12 18v1" />
        </svg>
      );
    case 'brain':
      return (
        <svg {...common}>
          <circle cx="12" cy="12" r="8" />
          <path d="M9 9.5a2 2 0 0 1 3 1.7V16M15 9.5a2 2 0 0 0-3 1.7" />
          <circle cx="9.5" cy="14" r="1" fill={color} stroke="none" />
          <circle cx="14.5" cy="14" r="1" fill={color} stroke="none" />
        </svg>
      );
    case 'shield':
      return (
        <svg {...common}>
          <path d="M12 3l7 3v5c0 5-3.2 8.4-7 10-3.8-1.6-7-5-7-10V6l7-3z" />
          <path d="M9 12l2 2 4-4" />
        </svg>
      );
    case 'sparkles':
    default:
      return (
        <svg {...common}>
          <path d="M12 3l2 5.5L19.5 10.5 14 12.5 12 18l-2-5.5L4.5 10.5 10 8.5 12 3z" />
        </svg>
      );
  }
}

export interface VersusSide {
  readonly name: string;
  readonly badge: string;
  readonly icon: VisualIconId;
  readonly accent: VisualAccentId;
  readonly pickIf: string;
}

export interface VersusMetricRow {
  readonly label: string;
  readonly leftLabel: string;
  readonly leftScore: number;
  readonly rightLabel: string;
  readonly rightScore: number;
}

interface VersusCardProps {
  readonly left: VersusSide;
  readonly right: VersusSide;
  readonly metrics: readonly VersusMetricRow[];
  readonly verdict?: string;
}

function MeterBlocks({ score, color }: { score: number; color: string }) {
  const clamped = Math.max(1, Math.min(5, Math.round(score)));
  return (
    <span className="inline-flex items-center gap-1" aria-label={`${clamped} out of 5`}>
      {[1, 2, 3, 4, 5].map((i) => (
        <span
          key={i}
          className="h-2 w-3.5 rounded-[2px]"
          style={{
            background: i <= clamped ? color : 'var(--color-border)',
            opacity: i <= clamped ? 0.92 : 0.45,
          }}
        />
      ))}
    </span>
  );
}

// Static SSR visual head-to-head card: 0 KB client JS, 100% Google & AI-crawler indexable.
export function VersusCard({ left, right, metrics, verdict }: VersusCardProps) {
  const leftColor = ACCENT_VAR[left.accent];
  const rightColor = ACCENT_VAR[right.accent];

  return (
    <div className="not-prose my-6 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Side-by-side identity header */}
      <div className="grid grid-cols-1 divide-y divide-[var(--color-border-subtle)] border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] sm:grid-cols-2 sm:divide-x sm:divide-y-0">
        {[
          { side: left, color: leftColor },
          { side: right, color: rightColor },
        ].map(({ side, color }) => (
          <div key={side.name} className="flex items-center gap-3 px-4 py-3.5">
            <span
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[var(--radius-md)] border"
              style={{
                borderColor: `color-mix(in srgb, ${color} 45%, transparent)`,
                background: `color-mix(in srgb, ${color} 14%, transparent)`,
              }}
            >
              {renderVisualIcon(side.icon, color)}
            </span>
            <div className="min-w-0">
              <div className="text-sm font-bold text-[var(--color-text)]">{side.name}</div>
              <div className="text-xs text-[var(--color-text-muted)]">{side.badge}</div>
            </div>
          </div>
        ))}
      </div>

      {/* Visual meter rows */}
      <div className="divide-y divide-[var(--color-border-subtle)] px-4 py-1 sm:px-5">
        {metrics.map((row) => (
          <div
            key={row.label}
            className="grid grid-cols-1 items-center gap-2 py-2.5 sm:grid-cols-[1fr_auto_1fr] sm:gap-4"
          >
            <div className="flex items-center justify-between gap-2 sm:justify-end">
              <span className="font-mono text-xs font-medium text-[var(--color-text)]">
                {row.leftLabel}
              </span>
              <MeterBlocks score={row.leftScore} color={leftColor} />
            </div>

            <span className="text-left text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)] sm:min-w-[116px] sm:text-center">
              {row.label}
            </span>

            <div className="flex items-center justify-between gap-2 sm:justify-start">
              <MeterBlocks score={row.rightScore} color={rightColor} />
              <span className="font-mono text-xs font-medium text-[var(--color-text)]">
                {row.rightLabel}
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* Pick-if action footer */}
      <div className="grid grid-cols-1 gap-2.5 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:grid-cols-2 sm:px-5">
        <div
          className="rounded-[var(--radius-md)] border-l-[3px] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs leading-relaxed text-[var(--color-text-muted)]"
          style={{ borderLeftColor: leftColor }}
        >
          <strong className="text-[var(--color-text)]">Pick {left.name} if:</strong> {left.pickIf}
        </div>
        <div
          className="rounded-[var(--radius-md)] border-l-[3px] bg-[var(--color-bg-subtle)] px-3 py-2 text-xs leading-relaxed text-[var(--color-text-muted)]"
          style={{ borderLeftColor: rightColor }}
        >
          <strong className="text-[var(--color-text)]">Pick {right.name} if:</strong> {right.pickIf}
        </div>
      </div>

      {verdict && (
        <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5 text-xs text-[var(--color-text-muted)] sm:px-5">
          <strong className="text-[var(--color-text)]">Bottom line:</strong> {verdict}
        </div>
      )}
    </div>
  );
}
