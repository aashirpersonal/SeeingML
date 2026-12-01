import { useId, useMemo, useState } from 'react';
import { CAFE_CANDIDATES, softmaxTemperature } from '@lib/utils/decoding';

export function TemperatureLab() {
  const [tempInt, setTempInt] = useState(7); // 0..20 -> /10 => 0.0..2.0
  const sliderId = useId();
  const temp = tempInt / 10;

  const probs = useMemo(
    () => softmaxTemperature(CAFE_CANDIDATES.map((c) => c.logit), temp),
    [temp],
  );

  const weirdMass = Number(
    (CAFE_CANDIDATES.reduce((acc, c, i) => (c.isWeird ? acc + probs[i] : acc), 0) * 100).toFixed(1),
  );

  const explain =
    temp === 0
      ? 'T = 0.0 (Greedy Decoding): divides by ~0 so the single #1 token ("espresso") takes 100.0%! Deterministic and crisp for SQL/JSON code, yet repetitive for creative writing.'
      : temp <= 0.5
        ? `T = ${temp.toFixed(1)} (Focused & Factual): sharpens the bars heavily onto top winners ("espresso" & "latte") while nonsense words stay at ${weirdMass}%. Great for coding and factual Q&A.`
        : temp <= 1.0
          ? `T = ${temp.toFixed(1)} (Natural Conversational Sweet Spot): balances lively variety across realistic words ("espresso", "latte", "croissants", "matcha") while keeping weird tail words tiny (${weirdMass}%).`
          : `T = ${temp.toFixed(1)} (High Temperature Chaos!): dividing logits by ${temp.toFixed(1)} flattens all differences so nonsensical tail words ("gravity", "purple") now steal ${weirdMass}% probability and derail the reply!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Reshaping Probabilities With Temperature (T = 0.0 to 2.0)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Nonsense Tail Risk:{' '}
          <strong className={weirdMass > 10 ? 'text-[#c45c5c]' : 'text-[var(--color-domain-4)]'}>
            {weirdMass}%
          </strong>
        </span>
      </div>

      <div className="p-5">
        <div className="mb-4 flex flex-wrap gap-1.5" role="group" aria-label="Temperature presets">
          {[
            { label: 'T = 0.0 (Greedy)', v: 0 },
            { label: 'T = 0.3 (Code/Fact)', v: 3 },
            { label: 'T = 0.7 (Balanced)', v: 7 },
            { label: 'T = 1.8 (Gibberish!)', v: 18 },
          ].map((p) => (
            <button
              key={p.v}
              type="button"
              aria-pressed={tempInt === p.v}
              onClick={() => setTempInt(p.v)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                tempInt === p.v
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="flex flex-col gap-2.5 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          {CAFE_CANDIDATES.map((c, i) => {
            const pct = Number((probs[i] * 100).toFixed(1));
            return (
              <div key={c.word}>
                <div className="mb-0.5 flex justify-between font-mono text-xs">
                  <span className={c.isWeird ? 'text-[#c45c5c]' : 'font-semibold text-[var(--color-text)]'}>
                    "{c.word}" {c.isWeird ? '(nonsense tail!)' : `(logit ${c.logit})`}
                  </span>
                  <span className={`font-bold ${c.isWeird ? 'text-[#c45c5c]' : 'text-[var(--color-accent-text)]'}`}>
                    {pct}%
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className={`h-full rounded-full transition-all duration-200 ${c.isWeird ? 'bg-[#c45c5c]' : 'bg-[var(--color-accent)]'}`}
                    style={{ width: `${Math.max(1, pct)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-4">
          <div className="mb-1 flex justify-between text-xs">
            <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">Temperature Dial (T)</label>
            <span className="font-mono text-[var(--color-accent-text)]">T = {temp.toFixed(1)}</span>
          </div>
          <input id={sliderId} type="range" min={0} max={20} step={1} value={tempInt} onChange={(e) => setTempInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {explain}
        </p>
      </div>
    </div>
  );
}
