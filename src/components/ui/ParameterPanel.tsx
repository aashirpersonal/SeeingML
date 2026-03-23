import type { Parameter, ParameterGroup as PGConfig } from '@lib/types';
import { CONTROL_MAP } from './parameter-controls/index';
import { ParameterGroup } from './ParameterGroup';

// CONTROL_MAP is defined in ./parameter-controls/index.ts and imported here.
// It maps every ParameterType to its control component — no switch statements.

interface ParameterPanelProps {
  parameters: Parameter[];
  groups: PGConfig[];
  values: Record<string, unknown>;
  onChange: (parameterId: string, value: unknown) => void;
}

export function ParameterPanel({ parameters, groups, values, onChange }: ParameterPanelProps) {
  const groupIds = new Set(groups.map((g) => g.id));

  // Parameters whose group id has no matching ParameterGroup entry render ungrouped.
  const ungrouped = parameters.filter((p) => !groupIds.has(p.group));

  // Map each group to the parameters that belong to it.
  const paramsByGroup = new Map<string, Parameter[]>(groups.map((g) => [g.id, []]));
  for (const param of parameters) {
    paramsByGroup.get(param.group)?.push(param);
  }

  return (
    <div className="w-full rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-4">
      {ungrouped.map((param) => {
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
      })}

      {groups.map((group) => (
        <ParameterGroup
          key={group.id}
          group={group}
          parameters={paramsByGroup.get(group.id) ?? []}
          values={values}
          onChange={onChange}
        />
      ))}
    </div>
  );
}
