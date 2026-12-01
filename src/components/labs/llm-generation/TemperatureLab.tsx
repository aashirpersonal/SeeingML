import { useId, useMemo, useState } from 'react';
import { CAFE_CANDIDATES, softmaxTemperature } from '@lib/utils/decoding';

interface RollEntry {
  readonly word: string;
  readonly isWeird: boolean;
  readonly rollNum: number;
}

function sampleWeightedIndex(probs: readonly number[]): number {
  const r = Math.random();
  let cum = 0;
  for (let i = 0; i < probs.length; i++) {
    cum += probs[i];
    if (r <= cum) return i;
  }
  return probs.length - 1;
}

export function TemperatureLab() {
  const [tempInt, setTempInt] = useState(7); // 0..20 -> /10 => 0.0..2.0
  const [rolls, setRolls] = useState<readonly RollEntry[]>([]);
  const [rollCounter, setRollCounter] = useState(0);
  const sliderId = useId();
  const temp = tempInt / 10;

  const probs = useMemo(
    () => softmaxTemperature(CAFE_CANDIDATES.map((c) => c.logit), temp),
    [temp],
  );

  const weirdMass = Number(
    (CAFE_CANDIDATES.reduce((acc, c, i) => (c.isWeird ? acc + probs[i] : acc), 0) * 100).toFixed(1),
  );

  const lastRoll = rolls.length > 0 ? rolls[rolls.length - 1] : null;

  function updateTemp(nextInt: number) {
    setTempInt(nextInt);
    setRolls([]);
  }

  function handleRoll() {
    const idx = sampleWeightedIndex(probs);
    const picked = CAFE_CANDIDATES[idx];
    const nextNum = rollCounter + 1;
    setRollCounter(nextNum);
    setRolls((prev) => [
      ...prev.slice(-5),
      { word: picked.word, isWeird: Boolean(picked.isWeird), rollNum: nextNum },
    ]);
  }

  const baseExplain =
    temp === 0
      ? 'T = 0.0 (Always Top Pick / Greedy): divides by nearly 0 so the #1 word ("espresso") takes 100.0%! Click "Roll 1 Sample Word" five times and you will get "espresso" every single time: crisp for SQL/JSON, yet rigid for stories.'
      : temp <= 0.5
        ? `T = ${temp.toFixed(1)} (Focused & Factual): sharpens probabilities heavily onto the top winners ("espresso" and "latte") while nonsense words stay tiny (${weirdMass}%). Great for coding and factual Q&A.`
        : temp <= 1.0
          ? `T = ${temp.toFixed(1)} (Natural Conversational Sweet Spot): balances lively variety across realistic cafe words ("espresso", "latte", "croissants", "matcha") while keeping nonsense tail words small (${weirdMass}%).`
          : `T = ${temp.toFixed(1)} (High Temperature Chaos!): dividing raw scores by ${temp.toFixed(1)} squashes differences so nonsense words ("gravity", "purple") now grab ${weirdMass}% combined chance and derail the sentence!`;

  const rollPrefix = lastRoll
    ? lastRoll.isWeird
      ? `Whoa! At T = ${temp.toFixed(1)}, your roll landed on nonsense word "${lastRoll.word}"! `
      : `Rolled "${lastRoll.word}" at T = ${temp.toFixed(1)}. `
    : '';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Reshaping Chances With Temperature (T = 0.0 to 2.0)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Nonsense Tail Risk:{' '}
          <strong
            className={
              weirdMass > 10 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
            }
          >
            {weirdMass}%
          </strong>
        </span>
      </div>

      <div className="p-5">
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Active Prompt
              </span>
              <div className="mt-1 font-mono text-sm font-semibold text-[var(--color-text)]">
                "The corner cafe serves the best{' '}
                {lastRoll ? (
                  <span
                    className={`rounded px-1.5 py-0.5 font-bold ${
                      lastRoll.isWeird
                        ? 'bg-[var(--color-domain-6)]/20 text-[var(--color-domain-6)]'
                        : 'bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                    }`}
                  >
                    {lastRoll.word}
                  </span>
                ) : (
                  <span className="rounded border border-dashed border-[var(--color-border)] px-1.5 py-0.5 text-[var(--color-accent-text)]">
                    ___
                  </span>
                )}
                "
              </div>
            </div>

            <button
              type="button"
              onClick={handleRoll}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3.5 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
            >
              Roll 1 Sample Word
            </button>
          </div>

          {rolls.length > 0 ? (
            <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-[var(--color-border-subtle)] pt-2 text-[11px]">
              <span className="font-medium text-[var(--color-text-subtle)]">
                Recent rolls at T = {temp.toFixed(1)}:
              </span>
              {rolls.map((r) => (
                <span
                  key={r.rollNum}
                  className={`rounded-full border px-2 py-0.5 font-mono font-semibold ${
                    r.isWeird
                      ? 'border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                      : 'border-[var(--color-domain-4)]/40 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                  }`}
                >
                  {r.word}
                </span>
              ))}
            </div>
          ) : (
            <div className="mt-2 text-[11px] text-[var(--color-text-subtle)]">
              Tip: Click <strong className="text-[var(--color-text-muted)]">Roll 1 Sample Word</strong> several times at T = 0.0, then try T = 1.8 to feel the chaos!
            </div>
          )}
        </div>

        <div className="mb-4 flex flex-wrap gap-1.5" role="group" aria-label="Temperature presets">
          {[
            { label: '0.0 (Always Top Pick)', v: 0 },
            { label: '0.3 (Code / Facts)', v: 3 },
            { label: '0.7 (Balanced)', v: 7 },
            { label: '1.8 (Wild Chaos!)', v: 18 },
          ].map((p) => (
            <button
              key={p.v}
              type="button"
              aria-pressed={tempInt === p.v}
              onClick={() => updateTemp(p.v)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                tempInt === p.v
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="flex flex-col gap-2.5 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="mb-0.5 flex flex-wrap justify-between gap-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            <span>Candidate Word &amp; Raw Score (Logit)</span>
            <span>Chance After Dividing by T = {temp.toFixed(1)}</span>
          </div>

          {CAFE_CANDIDATES.map((c, i) => {
            const pct = Number((probs[i] * 100).toFixed(1));
            const isJustRolled = lastRoll?.word === c.word;
            return (
              <div
                key={c.word}
                className={`rounded-[var(--radius-md)] px-2 py-1.5 transition-colors ${
                  isJustRolled
                    ? c.isWeird
                      ? 'bg-[var(--color-domain-6)]/15'
                      : 'bg-[var(--color-tip-subtle)]'
                    : ''
                }`}
              >
                <div className="mb-0.5 flex flex-wrap justify-between gap-1 font-mono text-xs">
                  <span
                    className={
                      c.isWeird
                        ? 'text-[var(--color-domain-6)]'
                        : 'font-semibold text-[var(--color-text)]'
                    }
                  >
                    "{c.word}"{' '}
                    <span className="font-normal opacity-80">
                      {c.isWeird
                        ? `(raw score ${c.logit}, nonsense tail!)`
                        : `(raw score ${c.logit})`}
                    </span>
                    {isJustRolled ? (
                      <span
                        className={`ml-1.5 rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
                          c.isWeird
                            ? 'bg-[var(--color-domain-6)] text-white'
                            : 'bg-[var(--color-domain-4)] text-white'
                        }`}
                      >
                        Rolled!
                      </span>
                    ) : null}
                  </span>
                  <span
                    className={`font-bold ${
                      c.isWeird
                        ? 'text-[var(--color-domain-6)]'
                        : 'text-[var(--color-accent-text)]'
                    }`}
                  >
                    {pct}%
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className={`h-full rounded-full transition-all duration-200 ${
                      c.isWeird ? 'bg-[var(--color-domain-6)]' : 'bg-[var(--color-accent)]'
                    }`}
                    style={{ width: `${Math.max(1, pct)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-4">
          <div className="mb-1 flex justify-between text-xs">
            <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
              Temperature Dial (T)
            </label>
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">
              T = {temp.toFixed(1)}
            </span>
          </div>
          <input
            id={sliderId}
            type="range"
            min={0}
            max={20}
            step={1}
            value={tempInt}
            onChange={(e) => updateTemp(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
          <div className="mt-1 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
            <span>0.0 (Strict)</span>
            <span>0.7 (Balanced)</span>
            <span>2.0 (Chaotic)</span>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {rollPrefix}
          {baseExplain}
        </div>
      </div>
    </div>
  );
}
