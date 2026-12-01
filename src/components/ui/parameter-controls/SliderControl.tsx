import type { ControlProps } from './types';
import { applyDisplayFormat } from './types';
import { ParameterTooltip } from '@components/ui/ParameterTooltip';

export function SliderControl({ param, value, onChange }: ControlProps) {
  const numValue = value as number;
  const formatted = applyDisplayFormat(param.displayFormat, numValue);
  const displayValue = param.unit ? `${formatted} ${param.unit}` : formatted;

  return (
    <div className="py-2">
      <div className="mb-1 flex items-center justify-between">
        <label htmlFor={`slider-${param.id}`} className="flex items-center text-sm text-[var(--color-text-muted)]">
          {param.label}
          {param.tooltip && <ParameterTooltip tooltip={param.tooltip} />}
        </label>
        <span className="font-[var(--font-mono)] text-sm text-[var(--color-text)]">{displayValue}</span>
      </div>
      <input
        id={`slider-${param.id}`}
        type="range"
        min={param.min}
        max={param.max}
        step={param.step ?? 0.01}
        value={numValue}
        onChange={(e) => onChange(e.target.valueAsNumber)}
        className="w-full cursor-pointer accent-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      />
      {param.affects && !/^[a-z0-9-]+$/.test(param.affects.trim()) && (
        <p className="mt-0.5 text-xs text-[var(--color-text-subtle)]">Affects: {param.affects}</p>
      )}
    </div>
  );
}
