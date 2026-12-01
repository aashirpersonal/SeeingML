import type { ControlProps } from './types';
import { ParameterTooltip } from '@components/ui/ParameterTooltip';

export function ToggleControl({ param, value, onChange }: ControlProps) {
  const boolValue = value as boolean;

  return (
    <div className="flex items-center justify-between py-2">
      <label className="flex items-center text-sm text-[var(--color-text-muted)]">
        {param.label}
        {param.tooltip && <ParameterTooltip tooltip={param.tooltip} />}
      </label>
      <button
        type="button"
        role="switch"
        aria-checked={boolValue}
        aria-label={param.label}
        onClick={() => onChange(!boolValue)}
        className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors duration-200 focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
          boolValue
            ? 'border-[var(--color-accent)] bg-[var(--color-accent)]'
            : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)]'
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow transition-transform duration-200 ${
            boolValue ? 'translate-x-[1.125rem]' : 'translate-x-0.5'
          }`}
        />
      </button>
    </div>
  );
}
