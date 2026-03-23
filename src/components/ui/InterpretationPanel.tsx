import { useMemo } from 'react';
import type { Interpretation, InterpretationCondition } from '@lib/types';

function matchesAll(
  conditions: readonly InterpretationCondition[],
  values: Record<string, unknown>,
): boolean {
  return conditions.every((c) => {
    const raw = values[c.param];
    const useNumeric = typeof c.value === 'number';
    const actual = useNumeric ? Number(raw) : raw;

    switch (c.operator) {
      case '>':  return (actual as number) >  (c.value as number);
      case '<':  return (actual as number) <  (c.value as number);
      case '>=': return (actual as number) >= (c.value as number);
      case '<=': return (actual as number) <= (c.value as number);
      case '==': return actual == c.value;   // intentional loose equality
      case '!=': return actual != c.value;
    }
  });
}

interface InterpretationPanelProps {
  interpretations: readonly Interpretation[];
  values: Record<string, unknown>;
}

export function InterpretationPanel({ interpretations, values }: InterpretationPanelProps) {
  const active = useMemo(() => {
    const withConditions = interpretations.filter((i) => i.conditions.length > 0);
    const matched = withConditions.find((i) => matchesAll(i.conditions, values));
    if (matched) return matched;
    return interpretations.find((i) => i.conditions.length === 0) ?? null;
  }, [interpretations, values]);

  if (!active) return null;

  return (
    <div className="mt-5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3">
      <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
        What you're seeing
      </p>
      <p className="text-sm font-semibold text-[var(--color-text)]">{active.headline}</p>
      <p className="mt-1.5 text-xs leading-relaxed text-[var(--color-text-muted)]">{active.body}</p>
      {active.implication && (
        <p className="mt-2 text-xs text-[var(--color-text-subtle)]">
          <span className="font-medium text-[var(--color-text-muted)]">Implication: </span>
          {active.implication}
        </p>
      )}
      {active.leadsTo && (
        <p className="mt-2 text-xs italic text-[var(--color-text-subtle)]">{active.leadsTo}</p>
      )}
    </div>
  );
}
