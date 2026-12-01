import { useState, useEffect, useRef } from 'react';
import type { ControlProps } from './types';
import { useDebounce } from '@lib/hooks/useDebounce';
import { validateParameter } from '@lib/utils/validateParameter';
import { ParameterTooltip } from '@components/ui/ParameterTooltip';

export function NumberInputControl({ param, value, onChange, allValues = {} }: ControlProps) {
  const numValue = value as number;
  const [local, setLocal] = useState(numValue);
  const debounced = useDebounce(local, 300);

  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  useEffect(() => {
    setLocal(numValue);
  }, [numValue]);

  useEffect(() => {
    onChangeRef.current(debounced);
  }, [debounced]);

  // Validate against all conditions after the debounced value settles.
  const validationValues = { ...allValues, [param.id]: debounced };
  const error = validateParameter(param, validationValues);

  return (
    <div className="py-2">
      <label htmlFor={`number-${param.id}`} className="mb-1 flex items-center text-sm text-[var(--color-text-muted)]">
        {param.label}
        {param.unit && <span className="ml-1 text-xs text-[var(--color-text-subtle)]">({param.unit})</span>}
        {param.tooltip && <ParameterTooltip tooltip={param.tooltip} />}
      </label>
      <input
        id={`number-${param.id}`}
        type="number"
        value={local}
        min={param.min}
        max={param.max}
        step={param.step}
        onChange={(e) => setLocal(e.target.valueAsNumber)}
        className={`w-full rounded-[var(--radius-sm)] border bg-[var(--color-bg-elevated)] px-3 py-1.5 text-sm text-[var(--color-text)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 ${
          error
            ? 'border-[var(--color-domain-6)] focus:border-[var(--color-domain-6)] focus-visible:outline-[var(--color-domain-6)]'
            : 'border-[var(--color-border)] focus:border-[var(--color-accent)] focus-visible:outline-[var(--color-accent)]'
        }`}
      />
      {error !== null && (
        <p className="mt-1 text-xs text-[var(--color-domain-6)]">{error}</p>
      )}
    </div>
  );
}
