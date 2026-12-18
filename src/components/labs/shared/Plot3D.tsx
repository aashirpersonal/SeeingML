import { useEffect, useRef, type ReactNode } from 'react';
import { useSceneStatus, SceneStatus } from '../SceneStatus';
import type { PlotState, mountPlot } from './plotRuntime';

type Props = PlotState & { label: string; fallback: ReactNode };

export function Plot3D({ label, fallback, ...state }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<ReturnType<typeof mountPlot> | null>(null);
  const current = useRef(state);
  const status = useSceneStatus(host);
  const { ready, failure, attempt } = status;
  useEffect(() => {
    current.current = state;
    view.current?.update(state);
  });

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let stopped = false;
    const fail = (error: unknown) => {
      if (!stopped) status.failed('init', error);
    };
    const start = () => {
      import('./plotRuntime').then(
        ({ mountPlot }) => {
          if (stopped) return;
          try {
            view.current = mountPlot(el, current.current, status.lost, fail);
            status.mounted();
          } catch (error) {
            fail(error);
          }
        },
        (error) => {
          if (!stopped) status.failed('load', error);
        },
      );
    };
    // Many guides contain a plot below the first screen. Keep the initial SVG
    // usable until the visitor actually approaches it.
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        if (!stopped) start();
      },
      { rootMargin: '240px' },
    );
    observer.observe(el);
    return () => {
      stopped = true;
      observer.disconnect();
      view.current?.dispose();
      view.current = null;
    };
  }, [attempt]);

  return (
    <div
      className="relative h-full w-full min-w-0 overflow-hidden rounded-[inherit]"
      role="group"
      aria-label={label}
      data-plot
    >
      <div
        ref={host}
        className="absolute inset-0"
        style={{ visibility: failure || !ready ? 'hidden' : 'visible' }}
      />
      {failure || !ready ? (
        <div className="absolute inset-0 flex flex-col">
          <div className="min-h-0 flex-1">{fallback}</div>
          {failure && <SceneStatus failure={failure} retry={status.retry} />}
        </div>
      ) : (
        <>
          <button
            type="button"
            className="absolute right-2 top-2 min-h-8 cursor-pointer rounded-md border border-[var(--color-border)] bg-[var(--color-bg)]/95 px-2 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
            onClick={() => view.current?.reset()}
          >
            Reset view
          </button>
          <span className="pointer-events-none absolute bottom-2 left-2 rounded bg-[var(--color-bg)]/95 px-2 py-1 text-[11px] text-[var(--color-text-muted)]">
            Drag to orbit
          </span>
        </>
      )}
    </div>
  );
}
