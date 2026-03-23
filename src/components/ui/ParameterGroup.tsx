// Internal component — used only by ParameterPanel.
// Import ParameterGroup type with alias to avoid name clash with the component function.
import type { ParameterGroup as PGConfig, Parameter } from '@lib/types';
import { CONTROL_MAP } from './parameter-controls/index';

interface ParameterGroupProps {
  group: PGConfig;
  parameters: Parameter[];
  values: Record<string, unknown>;
  onChange: (id: string, value: unknown) => void;
}

export function ParameterGroup({ group, parameters, values, onChange }: ParameterGroupProps) {
  const controls = parameters.map((param) => {
    const Control = CONTROL_MAP[param.type];
    return (
      <Control
        key={param.id}
        param={param}
        value={values[param.id]}
        onChange={(v) => onChange(param.id, v)}
        allValues={values}
      />
    );
  });

  if (!group.collapsible) {
    return (
      <div className="mt-4 border-t border-[var(--color-border-subtle)] pt-3">
        <p className="mb-2 text-xs font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
          {group.label}
        </p>
        {controls}
      </div>
    );
  }

  return (
    <details
      open={group.defaultExpanded || undefined}
      className="mt-4 border-t border-[var(--color-border-subtle)] pt-3"
    >
      <summary className="cursor-pointer list-none text-xs font-semibold uppercase tracking-widest text-[var(--color-text-subtle)] hover:text-[var(--color-text-muted)]">
        {group.label}
      </summary>
      <div className="mt-2">{controls}</div>
    </details>
  );
}
