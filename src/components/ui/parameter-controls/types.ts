import type { Parameter } from '@lib/types';

// Shared props interface satisfied by all 6 control components.
// value and onChange use unknown so a single CONTROL_MAP can hold all component types.
// Each control casts value to its specific type internally.
// allValues is optional — passed by ParameterPanel for cross-parameter validation.
export interface ControlProps {
  param: Parameter;
  value: unknown;
  onChange: (value: unknown) => void;
  allValues?: Record<string, unknown>;
}

// Formats a value string using a displayFormat template.
// e.g. applyDisplayFormat("η = {{value}}", 0.1) → "η = 0.1"
export function applyDisplayFormat(format: string | undefined, value: number): string {
  if (format === undefined) return String(value);
  return format.replace('{{value}}', String(value));
}
