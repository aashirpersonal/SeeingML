import { useState } from 'react';
import { GUIDE_ENGINE_PROFILES, guideStyle as s } from '@lib/data/localLlmGuideData';

const paths = GUIDE_ENGINE_PROFILES.slice(0, 9).map((path) => ({
  ...path,
  work: (
    {
      Ollama: 'Run layers through llama.cpp',
      'LM Studio': 'Run layers through llama.cpp',
      'llama.cpp': 'Run layers through llama.cpp',
      Strata: 'Compute overflow experts on CPU',
      Basalt: 'Share experts with a peer GPU',
      'MLX LM': 'Evaluate arrays in shared memory',
      ExLlamaV3: 'Run quantized layers on GPU',
      'ik_llama.cpp': 'Use kernels for the chosen weights',
      KTransformers: 'Run CPU experts with GPU attention',
    } as Record<string, string>
  )[path.name],
}));
const layers = [
  ['app', 'Interface'],
  ['engine', 'Engine'],
  ['hardware', 'Device'],
  ['work', 'How it runs'],
] as const;
type Route = (typeof paths)[number];

export function LocalStackXrayLab() {
  const [active, setActive] = useState(paths.findIndex((path) => path.name === 'LM Studio'));
  const [mlx, setMlx] = useState(false);
  const [pin, setPin] = useState<Route | null>(paths[0]);
  function chooseRunner(index: number) {
    setActive(index);
    setMlx(false);
  }
  const item = paths[active];
  const dual = ['Ollama', 'LM Studio'].includes(item.name);
  const current =
    dual && mlx
      ? {
          ...item,
          engine: 'MLX',
          file: 'MLX safetensors',
          work: 'Evaluate arrays in shared memory',
          hardware: 'Apple silicon',
          check: 'The app now calls MLX. CPU and GPU can work with arrays in one memory pool.',
          href:
            active === 0
              ? 'https://github.com/ollama/ollama/blob/main/docs/development.md'
              : item.href,
        }
      : item;
  const routes = pin ? [pin, current] : [current];
  return (
    <section className={s.frame} aria-label="Local LLM stack explorer">
      <div className={s.heading}>What changes between runs?</div>
      <div className={s.stage + ' max-sm:space-y-2'}>
        <select
          className={s.option + ' w-full sm:hidden'}
          aria-label="Choose a runner"
          value={active}
          onChange={(event) => chooseRunner(Number(event.target.value))}
        >
          {paths.map((p, i) => (
            <option key={p.name} value={i}>
              {p.name}
            </option>
          ))}
        </select>
        <div
          className="hidden flex-wrap items-center gap-2 sm:flex"
          role="group"
          aria-label="Choose a runner"
        >
          {paths.map((p, i) => (
            <button
              type="button"
              key={p.name}
              className={s.option}
              aria-pressed={i === active}
              onClick={() => chooseRunner(i)}
            >
              {p.name}
            </button>
          ))}
        </div>
        <div className={s.row}>
          <button
            type="button"
            className={s.option}
            aria-label={`Pin ${current.name} as baseline`}
            onClick={() => setPin(current)}
          >
            Pin<span className="hidden sm:inline"> {current.name} as baseline</span>
          </button>
          {pin && (
            <button type="button" className={s.option} onClick={() => setPin(null)}>
              Unpin
            </button>
          )}
          {dual && (
            <button
              type="button"
              className={s.option + ' max-sm:px-2'}
              aria-pressed={mlx}
              onClick={() => setMlx(!mlx)}
            >
              Apple MLX path
            </button>
          )}
        </div>
        <div className={pin ? 'grid grid-cols-2 gap-2 sm:gap-5' : 'max-w-sm mx-auto'}>
          {routes.map((p, i) => (
            <div key={i} className="min-w-0 text-center [overflow-wrap:anywhere]">
              <div className={s.note}>{pin && i === 0 ? 'Pinned' : 'Selected'}</div>
              <strong className="max-sm:text-xs">{p.name}</strong>
              {layers.map(([key, label], idx) => {
                const changed = pin && i === 1 && p[key] !== pin[key];
                return (
                  <div key={key}>
                    {idx > 0 && (
                      <div
                        aria-hidden="true"
                        className="max-sm:invisible max-sm:h-1 [@media(max-height:680px)]:invisible [@media(max-height:680px)]:h-1 text-[var(--color-text-subtle)]"
                      >
                        ↕
                      </div>
                    )}
                    <div
                      className={
                        'grid min-h-20 content-center rounded-xl border p-1 sm:p-2 text-xs sm:text-sm [overflow-wrap:anywhere] ' +
                        (changed
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)]/10'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)]')
                      }
                    >
                      <span className={s.note}>
                        {label}
                        {changed && <span className="max-[385px]:sr-only"> · Changed</span>}
                      </span>
                      <strong>{p[key]}</strong>
                    </div>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
        <p className={s.note}>18 Dec 2026 · Highlights show differences from the pinned setup.</p>
      </div>
      <div className={s.caption} aria-live="polite">
        <p className="min-h-[5lh] min-[380px]:min-h-[4lh] sm:min-h-[3lh] lg:min-h-[2lh]">
          <a className="underline" href={current.href} target="_blank" rel="noopener noreferrer">
            {current.name}
          </a>{' '}
          · {current.file}. {current.check}
        </p>
      </div>
    </section>
  );
}
