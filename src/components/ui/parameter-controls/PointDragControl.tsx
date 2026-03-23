import type { ControlProps } from './types';

// Placeholder — point-drag interaction is handled directly by the playground canvas.
// This entry exists to keep the type system complete and the CONTROL_MAP exhaustive.
// The playground renders the actual drag handle via its visualisation layer.
export function PointDragControl({ param }: ControlProps) {
  return (
    <div className="my-2 flex items-center justify-center rounded-[var(--radius-sm)] border border-dashed border-[var(--color-border)] px-4 py-3">
      <p className="text-xs text-[var(--color-text-subtle)]">
        {param.label} — point drag rendered by playground canvas
      </p>
    </div>
  );
}
