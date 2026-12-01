// Barrel for all control sub-components.
// CONTROL_MAP lives here so both ParameterPanel and ParameterGroup can import it
// without creating a circular dependency.

import type { ParameterType } from '@lib/types';
import type { ControlProps } from './types';
import type { ComponentType } from 'react';

export { SliderControl } from './SliderControl';
export { ToggleControl } from './ToggleControl';
export { SelectControl } from './SelectControl';
export { TextInputControl } from './TextInputControl';
export { NumberInputControl } from './NumberInputControl';
export { PointDragControl } from './PointDragControl';
export type { ControlProps } from './types';
export { applyDisplayFormat } from './types';

import { SliderControl } from './SliderControl';
import { ToggleControl } from './ToggleControl';
import { SelectControl } from './SelectControl';
import { TextInputControl } from './TextInputControl';
import { NumberInputControl } from './NumberInputControl';
import { PointDragControl } from './PointDragControl';

// DRY: one entry per ParameterType — no switch statements with JSX elsewhere.
// Cast required because each control's value type is narrower than ControlProps['value'].
export const CONTROL_MAP: Record<ParameterType, ComponentType<ControlProps>> = {
  slider: SliderControl,
  toggle: ToggleControl,
  select: SelectControl,
  'text-input': TextInputControl,
  'number-input': NumberInputControl,
  'point-drag': PointDragControl,
};
