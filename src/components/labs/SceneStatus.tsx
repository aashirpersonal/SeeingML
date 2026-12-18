import { useEffect, useState, type RefObject } from 'react';

const messages = {
  unavailable: 'This browser could not start WebGL 2.',
  load: 'The 3D files could not load.',
  init: 'The 3D view could not start.',
  lost: 'Graphics interrupted. Waiting for 3D to reconnect.',
};

type Failure = keyof typeof messages;

export function useSceneStatus(host: RefObject<HTMLDivElement | null>) {
  const [failure, setFailure] = useState<Failure | null>(null);
  const [ready, setReady] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const element = host.current;
    const restored = () => setFailure((previous) => (previous === 'lost' ? null : previous));
    // Context events don't bubble. The original canvas must remain mounted
    // while Three.js rebuilds its GPU state after a context loss.
    element?.addEventListener('webglcontextrestored', restored, true);
    return () => element?.removeEventListener('webglcontextrestored', restored, true);
  }, [host]);

  function retry() {
    // A failed module fetch can remain cached for the life of the document.
    if (failure === 'load') {
      window.location.reload();
      return;
    }
    setReady(false);
    setFailure(null);
    setAttempt((value) => value + 1);
  }

  return {
    failure,
    ready,
    attempt,
    retry,
    mounted: () => setReady(true),
    lost: () => setFailure('lost'),
    failed: (stage: 'load' | 'init', error: unknown) => {
      if (stage === 'init' && error instanceof DOMException && error.name === 'NotSupportedError') {
        setFailure('unavailable');
      } else {
        console.warn('SeeingML 3D scene could not ' + stage, error);
        setFailure(stage);
      }
    },
  };
}

export function SceneStatus({ failure, retry }: { failure: Failure; retry: () => void }) {
  return (
    <div
      role="status"
      data-scene-error={failure}
      className="relative z-10 flex flex-wrap items-center justify-center gap-x-2 rounded-lg bg-[var(--color-bg-elevated)] px-3 py-1 text-xs text-[var(--color-text-muted)]"
    >
      {messages[failure]}
      <button
        type="button"
        className="min-h-8 cursor-pointer text-[var(--ink-accent)] underline"
        onClick={retry}
      >
        {failure === 'load' ? 'Reload page' : 'Retry 3D'}
      </button>
    </div>
  );
}
