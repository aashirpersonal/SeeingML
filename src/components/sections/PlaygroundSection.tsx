// LAYOUT OWNER: This component owns the 3-column playground layout.
// Individual playground components render canvas only — no layout wrappers.
// Responsive stacking (flex-col → lg:flex-row) is defined here, once.

import { useMemo } from 'react';
import { createPlaygroundStore } from '@lib/stores';
import { ParameterPanel } from '@components/ui/ParameterPanel';
import { GradientDescentPlayground } from '@components/playgrounds/GradientDescentPlayground';
import { FunctionPlayground } from '@components/playgrounds/FunctionPlayground';
import { MatrixTransformPlayground } from '@components/playgrounds/MatrixTransformPlayground';
import type { PlaygroundContent, Parameter, ParameterGroup } from '@lib/types';

interface PlaygroundSectionProps {
  config: PlaygroundContent;
}

export function PlaygroundSection({ config }: PlaygroundSectionProps) {
  // One store per playground instance, never recreated.
  const useStore = useMemo(() => createPlaygroundStore(config), []);

  const values = useStore((s) => s.values);
  const setParameter = useStore((s) => s.setParameter);
  const resetPlayground = useStore((s) => s.resetPlayground);

  return (
    <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)]">

      {/* Zone marker — accent top border + PLAYGROUND label */}
      <div className="flex items-center gap-3 border-t-2 border-t-[var(--color-accent)] bg-[var(--color-bg-subtle)] px-5 py-2.5">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
          Playground
        </span>
        <span className="text-[10px] text-[var(--color-border)]" aria-hidden="true">—</span>
        <span className="truncate text-[10px] text-[var(--color-text-muted)]">{config.title}</span>
      </div>

      {/* 3-column layout */}
      <div className="flex w-full flex-col border-t border-[var(--color-border-subtle)] lg:min-h-[520px] lg:flex-row">

      {/* Col 1 — context / insights — full width on mobile, 25% on lg+ */}
      <div className="border-b border-[var(--color-border)] px-5 py-6 lg:w-[25%] lg:shrink-0 lg:border-b-0 lg:border-r lg:py-8">
        <h2 className="text-sm font-semibold text-[var(--color-text)]">{config.title}</h2>

        {config.insights.length > 0 && (
          <div className="mt-6 lg:sticky lg:top-24">
            <span className="mb-2 block text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Insights
            </span>
            <div className="flex flex-col gap-2">
              {config.insights.map((insight) => (
                <details
                  key={insight.id}
                  className="rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)]"
                >
                  <summary className="flex cursor-pointer list-none items-start gap-1.5 px-3 py-2.5 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]">
                    <span className="mt-px shrink-0">›</span>
                    <span>{insight.trigger}</span>
                  </summary>
                  <div className="border-t border-[var(--color-border-subtle)] px-3 pb-3 pt-2">
                    <p className="text-xs text-[var(--color-text-muted)]">{insight.observation}</p>
                    <p className="mt-2 text-xs text-[var(--color-text-muted)]">{insight.explanation}</p>
                  </div>
                </details>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Col 2 — parameter panel — full width on mobile, 30% on lg+ */}
      <div className="flex flex-col gap-5 overflow-y-auto border-b border-[var(--color-border)] p-6 lg:w-[30%] lg:shrink-0 lg:border-b-0 lg:border-r">
        <ParameterPanel
          parameters={config.parameters as Parameter[]}
          groups={config.parameterGroups as ParameterGroup[]}
          values={values}
          onChange={setParameter}
        />
        <button
          type="button"
          onClick={resetPlayground}
          className="self-start rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-4 py-2 text-sm text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
        >
          Reset
        </button>
      </div>

      {/* Col 3 — canvas — full width on mobile, flex-1 on lg+ */}
      <div className="flex flex-1 flex-col">
        {config.playgroundType === 'function-2d' && (
          <FunctionPlayground config={config} values={values} setParameter={setParameter} />
        )}
        {config.playgroundType === 'gradient-descent' && (
          <GradientDescentPlayground config={config} values={values} setParameter={setParameter} />
        )}
        {config.playgroundType === 'matrix-transform' && (
          <MatrixTransformPlayground config={config} values={values} setParameter={setParameter} />
        )}
      </div>

      </div>{/* end 3-column layout */}
    </div>
  );
}
