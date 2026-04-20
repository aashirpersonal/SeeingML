import { useState, useEffect, useRef } from 'react';
import type { ControlProps } from './types';
import { useDebounce } from '@lib/hooks/useDebounce';
import { ParameterTooltip } from '@components/ui/ParameterTooltip';

export function TextInputControl({ param, value, onChange }: ControlProps) {
  const strValue = value as string;
  const [local, setLocal] = useState(strValue);
  const debounced = useDebounce(local, 300);

  // Stable ref so the effect below doesn't re-run when onChange identity changes.
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  // Sync if a parent reset pushes a new value in.
  useEffect(() => {
    setLocal(strValue);
  }, [strValue]);

  // Propagate debounced value — fires 300ms after the user stops typing.
  useEffect(() => {
    onChangeRef.current(debounced);
  }, [debounced]);

  return (
    <div className="py-2">
      <label htmlFor={`text-${param.id}`} className="mb-1 flex items-center text-sm text-[var(--color-text-muted)]">
        {param.label}
        {param.tooltip && <ParameterTooltip tooltip={param.tooltip} />}
      </label>
      <input
        id={`text-${param.id}`}
        type="text"
        value={local}
        placeholder={param.description}
        onChange={(e) => setLocal(e.target.value)}
        className="w-full rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-sm text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      />
    </div>
  );
}
