import { create } from 'zustand';

interface FigureAnimationState {
  progress: number;       // 0 → 1, driven by rAF
  isPlaying: boolean;
  hasCompleted: boolean;
  start: () => void;
  reset: () => void;
  _rafId: number | null;
}

// Factory — one store per figure component module, same pattern as createPlaygroundStore.
// Each figure file calls createFigureStore() at module level to get its own isolated store.
export function createFigureStore() {
  return create<FigureAnimationState>()((set, get) => ({
    progress: 0,
    isPlaying: false,
    hasCompleted: false,
    _rafId: null,

    start: () => {
      if (get().hasCompleted) return;
      if (get().isPlaying) return;

      const startTime = performance.now();
      const duration = 2000; // ms

      const tick = (now: number) => {
        const elapsed = now - startTime;
        const raw = Math.min(elapsed / duration, 1);
        // Ease-out cubic
        const progress = 1 - Math.pow(1 - raw, 3);

        set({ progress });

        if (raw < 1) {
          const rafId = requestAnimationFrame(tick);
          set({ _rafId: rafId });
        } else {
          set({ isPlaying: false, hasCompleted: true, _rafId: null });
        }
      };

      set({ isPlaying: true });
      const rafId = requestAnimationFrame(tick);
      set({ _rafId: rafId });
    },

    reset: () => {
      const { _rafId } = get();
      if (_rafId !== null) cancelAnimationFrame(_rafId);
      set({ progress: 0, isPlaying: false, hasCompleted: false, _rafId: null });
    },
  }));
}

export type FigureStore = ReturnType<typeof createFigureStore>;
