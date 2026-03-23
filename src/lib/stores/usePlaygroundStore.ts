import { create } from 'zustand';
import type { PlaygroundContent } from '@lib/types';
import { validateParameter } from '@lib/utils/validateParameter';

// DRY: single lookup used by both setParameter and resetPlayground.
function getParameterDefault(config: PlaygroundContent, id: string): unknown {
  return config.initialState[id];
}

interface PlaygroundState {
  values: Record<string, unknown>;
  revealedInsights: string[];
  isResetting: boolean;
  setParameter: (id: string, value: unknown) => void;
  resetPlayground: () => void;
  revealInsight: (id: string) => void;
}

// Factory — each playground instance calls this to get its own isolated store.
// Never use a singleton; multiple playgrounds on one page must not share state.
export function createPlaygroundStore(config: PlaygroundContent) {
  return create<PlaygroundState>()((set, get) => ({
    values: { ...config.initialState },
    revealedInsights: [],
    isResetting: false,

    setParameter(id, value) {
      const param = config.parameters.find((p) => p.id === id);
      if (!param) return;

      // Validate before committing. On failure: warn and bail — no throws.
      const testValues = { ...get().values, [id]: value };
      const error = validateParameter(param, testValues);
      if (error !== null) {
        console.warn(`[PlaygroundStore] "${param.label}": ${error}`);
        return;
      }

      set((state) => ({ values: { ...state.values, [id]: value } }));
    },

    resetPlayground() {
      set({ isResetting: true });

      if (config.resetBehavior === 'full-reset') {
        // Restore every value to its initial state, including parameters.
        const defaults: Record<string, unknown> = {};
        for (const param of config.parameters) {
          defaults[param.id] = getParameterDefault(config, param.id) ?? param.default;
        }
        set({ values: defaults, revealedInsights: [] });
      } else {
        // keep-parameters: only reset non-parameter state.
        set({ revealedInsights: [] });
      }

      setTimeout(() => set({ isResetting: false }), 300);
    },

    revealInsight(id) {
      set((state) => ({
        revealedInsights: state.revealedInsights.includes(id)
          ? state.revealedInsights
          : [...state.revealedInsights, id],
      }));
    },
  }));
}
