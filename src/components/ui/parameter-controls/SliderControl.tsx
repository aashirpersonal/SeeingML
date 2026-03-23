import type { ControlProps } from './types';
import { applyDisplayFormat } from './types';

export function SliderControl({ param, value, onChange }: ControlProps) {
  const numValue = value as number;
  const formatted = applyDisplayFormat(param.displayFormat, numValue);

  return (
    <div className="py-2">
      <div className="mb-1 flex items-baseline justify-between">
        <label htmlFor={`slider-${param.id}`} className="text-sm text-[var(--color-text-muted)]">{param.label}</label>
        <span className="font-[var(--font-mono)] text-sm text-[var(--color-text)]">{formatted}</span>
      </div>
      <input
        id={`slider-${param.id}`}
        type="range"
        min={param.min}
        max={param.max}
        step={param.step ?? 0.01}
        value={numValue}
        onChange={(e) => onChange(e.target.valueAsNumber)}
        className="w-full cursor-pointer accent-[var(--color-accent)]"
      />
      {param.affects && (
        <p className="mt-0.5 text-xs text-[var(--color-text-subtle)]">Affects: {param.affects}</p>
      )}
    </div>
  );
}
