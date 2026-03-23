// LAYOUT OWNER: This component owns the 3-column playground layout.
// Individual playground components render canvas only — no layout wrappers.
// Responsive stacking (flex-col → lg:flex-row) is defined here, once.

import { useMemo, useState, useEffect } from 'react';
import { createPlaygroundStore } from '@lib/stores';
import { ParameterPanel } from '@components/ui/ParameterPanel';
import { ContextPanel } from '@components/ui/ContextPanel';
import { InterpretationPanel } from '@components/ui/InterpretationPanel';
import { GradientDescentPlayground } from '@components/playgrounds/GradientDescentPlayground';
import { FunctionPlayground } from '@components/playgrounds/FunctionPlayground';
import { MatrixTransformPlayground } from '@components/playgrounds/MatrixTransformPlayground';
import { ScatterBoundaryPlayground } from '@components/playgrounds/ScatterBoundaryPlayground';
import { ProbabilitySamplerPlayground } from '@components/playgrounds/ProbabilitySamplerPlayground';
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

  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  if (!mounted) {
    return (
      <div
        className="w-full rounded-[var(--radius-lg)] border border-[var(--color-border)] animate-pulse"
        style={{ minHeight: '420px', background: 'var(--color-bg-elevated)' }}
        aria-label="Loading playground..."
      />
    );
  }

  return (
    // overflow-clip preserves border-radius clipping without creating a scroll context,
    // so lg:sticky works correctly inside Col 1 and Col 2.
    <div className="overflow-clip rounded-[var(--radius-lg)] border border-[var(--color-border)]">

      {/* Zone marker — accent top border + PLAYGROUND label */}
      <div className="flex items-center gap-3 border-t-2 border-t-[var(--color-accent)] bg-[var(--color-bg-subtle)] px-5 py-2.5">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
          Playground
        </span>
        <span className="text-[10px] text-[var(--color-border)]" aria-hidden="true">—</span>
        <span className="truncate text-[10px] text-[var(--color-text-muted)]">{config.title}</span>
      </div>

      {/* 3-column layout: stacks vertically on mobile, side-by-side on lg+.
          Mobile order: col1 (title/context/insights) → col2 (controls) → col3 (interpretation/canvas). */}
      <div className="flex w-full flex-col border-t border-[var(--color-border-subtle)] lg:flex-row">

        {/* Col 1 — title / context / insights */}
        <div className="border-b border-[var(--color-border)] px-5 py-6 lg:w-1/3 lg:border-b-0 lg:border-r lg:py-8">
          <div className="flex flex-col gap-4 lg:sticky lg:top-24 lg:self-start">

            <div>
              <h2 className="text-sm font-semibold text-[var(--color-text)]">{config.title}</h2>
              {config.subtitle && (
                <p className="mt-1 text-xs text-[var(--color-text-subtle)]">{config.subtitle}</p>
              )}
            </div>

            {config.context && <ContextPanel context={config.context} />}

            {config.insights.length > 0 && (
              <div>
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
        </div>

        {/* Col 2 — parameter controls */}
        <div className="border-b border-[var(--color-border)] px-5 py-6 lg:w-1/3 lg:border-b-0 lg:border-r lg:py-8">
          <div className="flex flex-col gap-4 lg:sticky lg:top-24 lg:self-start">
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
        </div>

        {/* Col 3 — interpretation / canvas — not sticky, scrolls naturally */}
        <div className="flex flex-col lg:w-1/3" style={{ minHeight: '420px' }}>
          {config.interpretations && config.interpretations.length > 0 && (
            <div className="px-5 pb-4 pt-6 lg:pt-8">
              <InterpretationPanel interpretations={config.interpretations} values={values} />
            </div>
          )}
          {config.playgroundType === 'function-2d' && (
            <FunctionPlayground config={config} values={values} setParameter={setParameter} />
          )}
          {config.playgroundType === 'gradient-descent' && (
            <GradientDescentPlayground config={config} values={values} setParameter={setParameter} />
          )}
          {config.playgroundType === 'matrix-transform' && (
            <MatrixTransformPlayground config={config} values={values} setParameter={setParameter} />
          )}
          {config.playgroundType === 'scatter-boundary' && (
            <ScatterBoundaryPlayground config={config} values={values} setParameter={setParameter} />
          )}
          {config.playgroundType === 'probability-sampler' && (
            <ProbabilitySamplerPlayground config={config} values={values} setParameter={setParameter} />
          )}
        </div>

      </div>{/* end 3-column layout */}
    </div>
  );
}
