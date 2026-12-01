import type { ControlProps } from './types';
import { ParameterTooltip } from '@components/ui/ParameterTooltip';

export function SelectControl({ param, value, onChange }: ControlProps) {
  const strValue = value as string;

  return (
    <div className="py-2">
      <label htmlFor={`select-${param.id}`} className="mb-1 flex items-center text-sm text-[var(--color-text-muted)]">
        {param.label}
        {param.tooltip && <ParameterTooltip tooltip={param.tooltip} />}
      </label>
      <select
        id={`select-${param.id}`}
        value={strValue}
        onChange={(e) => onChange(e.target.value)}
        className="w-full cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-sm text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      >
        {(param.options ?? []).map((opt) => (
          <option key={opt.value} value={opt.value} title={opt.description}>
            {opt.label}
          </option>
        ))}
      </select>
    </div>
  );
}
