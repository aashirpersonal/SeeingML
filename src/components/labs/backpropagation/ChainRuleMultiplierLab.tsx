import { useId, useState } from 'react';

const CLIP_MAX = 5.0;
const LOG_MIN = Math.log10(0.01);
const LOG_MAX = Math.log10(50);

function toLogPct(v: number): number {
  const clamped = Math.max(0.005, v);
  const raw = ((Math.log10(clamped) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100;
  return Number(Math.min(100, Math.max(4, raw)).toFixed(1));
}

const HEALTHY_PCT = toLogPct(1.0);
const CLIP_PCT = toLogPct(CLIP_MAX);

function formatFactor(v: number): string {
  if (v < 0.1) return v.toFixed(3);
  if (v < 10) return v.toFixed(2);
  return v.toFixed(1);
}

export function ChainRuleMultiplierLab() {
  const [scaleInt, setScaleInt] = useState(22); // 3..25 -> /10 => 0.3..2.5 per layer
  const [clip, setClip] = useState(false);
  const sliderId = useId();

  const scale = scaleInt / 10;
  const rawSteps = [1, 2, 3, 4].map((d) => Number(Math.pow(scale, d).toFixed(3)));
  const finalRaw = rawSteps[3];
  const finalDisplay = clip ? Number(Math.min(CLIP_MAX, finalRaw).toFixed(3)) : finalRaw;

  const isVanishing = finalRaw < 0.1;
  const isFading = finalRaw >= 0.1 && finalRaw < 0.6;
  const isHealthy = finalRaw >= 0.6 && finalRaw <= 1.8;
  const isExploding = finalRaw > CLIP_MAX;

  const status = isVanishing
    ? { label: 'Vanishing Signal (< 0.1×)', color: 'var(--color-domain-5)' }
    : isFading
      ? { label: 'Fading Signal (< 0.6×)', color: 'var(--color-domain-5)' }
      : isExploding
        ? clip
          ? { label: 'Runaway Capped at 5.0×!', color: 'var(--color-domain-4)' }
          : { label: 'Exploding (> 5.0×, NaN risk!)', color: 'var(--color-domain-6)' }
        : isHealthy
          ? { label: 'Healthy Flow (~1.0×)', color: 'var(--color-domain-4)' }
          : { label: 'Growing Fast (> 1.8×)', color: 'var(--color-domain-5)' };

  const takeaway = isVanishing
    ? `Vanishing signal! Multiplying by ${scale.toFixed(1)}× across 4 layers shrinks blame all the way down to ${formatFactor(finalRaw)}×. Early layers hear almost nothing and stop learning. Notice gradient clipping cannot rescue a vanished signal: click Balanced Start (1.0×) to see how balanced starting weights keep feedback alive.`
    : isFading
      ? `Signal fading: at ${scale.toFixed(1)}× per layer, blame fades to ${formatFactor(finalRaw)}× after 4 layers. Across a 50-layer network, this quiet fade shrinks to zero. Click Balanced Start (1.0×) to hold blame steady near the healthy baseline.`
      : isExploding && !clip
        ? `Exploding blame! Multiplying by ${scale.toFixed(1)}× four times snowballs blame to ${formatFactor(finalRaw)}×! In a deep network, numbers overflow past computer limits into NaN ("Not a Number") and crash training. Click "Gradient Clipping: OFF" above to cap the runaway signal, or switch to Balanced Start (1.0×).`
        : isExploding && clip
          ? `Saved by gradient clipping! Raw blame snowballed to ${formatFactor(finalRaw)}×, which would have wrecked the weights, but gradient clipping held every layer safely at the 5.0× ceiling while keeping the exact downhill direction intact.`
          : isHealthy
            ? `Healthy blame flow! At ${scale.toFixed(1)}× per layer, blame stays right near the 1.0× healthy baseline (${formatFactor(finalRaw)}× after 4 layers), so both early and late layers learn together. Balanced starting weights (He / Xavier initialization) and skip connections are designed to keep networks in this zone.`
            : `Growing fast: at ${scale.toFixed(1)}× per layer, blame reaches ${formatFactor(finalRaw)}× after just 4 layers. Stack 15 or 20 layers and it explodes into NaN! Drag the slider higher to trigger an explosion, then test gradient clipping or Balanced Start (1.0×).`;

  const presets = [
    { label: 'Tiny Weights (0.3×)', val: 3 },
    { label: 'Balanced Start (1.0×)', val: 10 },
    { label: 'Huge Weights (2.2×)', val: 22 },
  ] as const;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: status.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: The Chain Rule Multiplier (Vanishing vs. Exploding Blame)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold" style={{ color: status.color }}>
          {status.label}
        </span>
      </div>

      <div className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose per-layer weight scale preset">
            {presets.map((p) => {
              const active = scaleInt === p.val;
              return (
                <button
                  key={p.val}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setScaleInt(p.val)}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                    active
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            aria-pressed={clip}
            onClick={() => setClip((c) => !c)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
              clip
                ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            {clip ? 'Gradient Clipping: ON (max 5.0×)' : 'Gradient Clipping: OFF'}
          </button>
        </div>

        <div className="grid grid-cols-2 gap-2.5 font-mono text-xs sm:grid-cols-4">
          {rawSteps.map((rawVal, idx) => {
            const wasClipped = clip && rawVal > CLIP_MAX;
            const shown = wasClipped ? CLIP_MAX : rawVal;
            const shownPct = toLogPct(shown);
            const rawPct = toLogPct(rawVal);

            return (
              <div
                key={idx}
                className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3"
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10px] font-sans text-[var(--color-text-subtle)]">
                    After {idx + 1} Layer{idx > 0 ? 's' : ''}
                  </span>
                  {wasClipped && (
                    <span className="rounded bg-[var(--color-bg-elevated)] px-1 py-0.5 text-[9px] text-[var(--color-domain-6)]">
                      raw {formatFactor(rawVal)}×
                    </span>
                  )}
                </div>

                <div className="mt-1 text-base font-bold text-[var(--color-text)]">
                  {formatFactor(shown)}×
                </div>

                {/* Log-scaled meter with 1.0× healthy baseline marker */}
                <div className="relative mt-2.5 h-3 w-full rounded-full bg-[var(--color-bg-elevated)]">
                  {/* Ghost bar showing unclipped overshoot when clipping is active */}
                  {wasClipped && (
                    <div
                      className="absolute inset-y-0 left-0 rounded-full opacity-25 transition-all duration-200"
                      style={{ width: `${rawPct}%`, background: 'var(--color-domain-6)' }}
                      aria-hidden="true"
                    />
                  )}
                  {/* Active signal bar */}
                  <div
                    className="relative h-full rounded-full transition-all duration-200"
                    style={{ width: `${shownPct}%`, background: status.color }}
                  />
                  {/* 1.0× Healthy baseline tick */}
                  <div
                    className="pointer-events-none absolute -top-0.5 bottom-[-2px] w-0.5 bg-[var(--color-text-subtle)] opacity-75"
                    style={{ left: `${HEALTHY_PCT}%` }}
                    title="1.0× Healthy Baseline"
                    aria-hidden="true"
                  />
                  {/* 5.0× Clipping safety wall tick when clipping is ON */}
                  {clip && (
                    <div
                      className="pointer-events-none absolute -top-0.5 bottom-[-2px] w-0.5 bg-[var(--color-domain-4)]"
                      style={{ left: `${CLIP_PCT}%` }}
                      title="5.0× Gradient Clipping Ceiling"
                      aria-hidden="true"
                    />
                  )}
                </div>

                <div className="mt-1 flex justify-between text-[9px] text-[var(--color-text-subtle)]">
                  <span>0.01×</span>
                  <span>1.0×</span>
                  <span>50×</span>
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[var(--color-text-subtle)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-0.5 bg-[var(--color-text-subtle)]" aria-hidden="true" />
            <span>Vertical tick = 1.0× Healthy baseline (log scale)</span>
          </span>
          {clip && (
            <span className="inline-flex items-center gap-1.5 text-[var(--color-domain-4)]">
              <span className="inline-block h-2.5 w-0.5 bg-[var(--color-domain-4)]" aria-hidden="true" />
              <span>Green wall = 5.0× Clip ceiling</span>
            </span>
          )}
        </div>

        <div className="mt-4">
          <div className="mb-1 flex flex-wrap justify-between gap-2 text-xs">
            <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
              Per-Layer Slope Multiplier
            </label>
            <span className="font-mono text-[var(--color-accent-text)]">
              {scale.toFixed(1)}× per layer -&gt; {formatFactor(finalDisplay)}× after 4 layers
            </span>
          </div>
          <input
            id={sliderId}
            type="range"
            min={3}
            max={25}
            step={1}
            value={scaleInt}
            onChange={(e) => setScaleInt(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
