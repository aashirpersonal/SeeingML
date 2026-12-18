import { useId, useMemo, useState } from 'react';
import { ACTIVATIONS, type ActivationKey } from '@lib/utils/activations';

const W = 680;
const H = 250;
const PAD = { top: 18, right: 24, bottom: 46, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function ActivationGalleryLab() {
  const [selected, setSelected] = useState<ActivationKey>('relu');
  const [zInt, setZInt] = useState(15); // -50..50 -> /10 => -5.0..+5.0
  const [showSlope, setShowSlope] = useState(false);
  const sliderId = useId();
  const clipId = useId();

  const spec = ACTIVATIONS.find((a) => a.id === selected) ?? ACTIVATIONS[0];
  const z = zInt / 10;

  const { yMin, yMax, yTicks } = spec;

  const sx = (v: number) => Number((PAD.left + ((v + 5) / 10) * PW).toFixed(1));
  const sy = (v: number) =>
    Number((PAD.top + ((yMax - v) / (yMax - yMin)) * PH).toFixed(1));

  const curves = useMemo(() => {
    const fPts: string[] = [];
    const dPts: string[] = [];
    for (let i = 0; i <= 120; i++) {
      const x = -5 + (i / 120) * 10;
      fPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(spec.fn(x))}`);
      dPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(spec.deriv(x))}`);
    }
    return { fPath: fPts.join(' '), dPath: dPts.join(' ') };
  }, [spec, yMin, yMax]);

  const fVal = spec.fn(z);
  const dVal = spec.deriv(z);
  const signedZ = `${z >= 0 ? '+' : ''}${z.toFixed(1)}`;
  const scaleMin = yTicks[0];
  const scaleMax = yTicks[yTicks.length - 1];

  const liveInsight = useMemo(() => {
    if (selected === 'relu') {
      if (z <= 0) {
        return `Flat shelf at input ${signedZ}: ReLU clips negative scores to 0.00, and its learning slope drops to 0.00 (nudging the score slightly does not change the output).`;
      }
      return `Active ramp at input ${signedZ}: ReLU passes ${fVal.toFixed(2)} straight through unchanged with a steady learning slope of 1.00.`;
    }
    if (selected === 'sigmoid') {
      const pct = (fVal * 100).toFixed(1);
      if (Math.abs(z) >= 3) {
        return `Flat outer tail at input ${signedZ}: Sigmoid squishes the score near ${pct}% and its learning slope shrinks to ${dVal.toFixed(2)}, so nudging the input barely moves the output.`;
      }
      return `Middle S-curve at input ${signedZ}: Sigmoid turns the score into a ${pct}% probability. Even near the steepest center, its learning slope peaks at just 0.25 (currently ${dVal.toFixed(2)}).`;
    }
    if (selected === 'tanh') {
      if (Math.abs(z) >= 2.5) {
        return `Flat outer edge at input ${signedZ}: Tanh levels off near ${fVal.toFixed(2)} and its learning slope shrinks to ${dVal.toFixed(2)}.`;
      }
      return `Centered ramp at input ${signedZ}: Tanh outputs ${fVal.toFixed(2)} with a learning slope of ${dVal.toFixed(2)} (peaking at 1.00 right at zero).`;
    }
    if (selected === 'leaky') {
      if (z <= 0) {
        return `Gentle negative trickle at input ${signedZ}: unlike Standard ReLU, Leaky ReLU outputs ${fVal.toFixed(2)} and keeps a 0.10 learning slope alive so the neuron never freezes.`;
      }
      return `Active positive ramp at input ${signedZ}: Leaky ReLU passes ${fVal.toFixed(2)} straight through with a full 1.00 learning slope.`;
    }
    if (z < 0) {
      return `Smooth dip at input ${signedZ}: GELU curves gently (${fVal.toFixed(2)}) with a non-zero learning slope (${dVal.toFixed(2)}) instead of snapping sharply to zero.`;
    }
    return `Smooth positive ramp at input ${signedZ}: GELU outputs ${fVal.toFixed(2)} with a strong learning slope of ${dVal.toFixed(2)}.`;
  }, [selected, z, signedZ, fVal, dVal]);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: 'var(--color-domain-4)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Activation Gallery
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-[var(--color-text-muted)]">
          <span>
            Input <strong className="text-[var(--color-text)]">{signedZ}</strong> {'->'} Output{' '}
            <strong className="text-[var(--color-accent-text)]">{fVal.toFixed(2)}</strong>
          </span>
          {showSlope && (
            <span>
              | Slope{' '}
              <strong
                style={{
                  color: Math.abs(dVal) < 0.05 ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                }}
              >
                {dVal.toFixed(2)}
              </strong>
            </span>
          )}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Choose activation function">
            {ACTIVATIONS.map((a) => (
              <button
                key={a.id}
                type="button"
                aria-pressed={a.id === selected}
                onClick={() => setSelected(a.id)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
                  a.id === selected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {a.name}
              </button>
            ))}
          </div>

          <button
            type="button"
            aria-pressed={showSlope}
            onClick={() => setShowSlope((prev) => !prev)}
            className={`inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
              showSlope
                ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{ background: showSlope ? '#ffffff' : 'var(--color-domain-4)' }}
              aria-hidden="true"
            />
            Show Learning Slope (Optional)
          </button>
        </div>

        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-accent-text)]">
              <span
                className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-accent)]"
                aria-hidden="true"
              />
              Output value ({spec.shortRule})
            </span>
            {showSlope && (
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-domain-4)]">
                <span
                  className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
                  aria-hidden="true"
                />
                Learning slope (steepness)
              </span>
            )}
          </div>
          <span className="rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
            Y-axis: {scaleMin} to {scaleMax}
          </span>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`${spec.name} activation output curve${showSlope ? ' and learning slope curve' : ''}`}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {yTicks.map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke={v === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
              />
              <text
                x={PAD.left - 8}
                y={sy(v) + 4}
                textAnchor="end"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {Number.isInteger(v) ? v : v.toFixed(2)}
              </text>
            </g>
          ))}

          <line
            x1={sx(0)}
            x2={sx(0)}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
          />

          {[-4, -2, 0, 2, 4].map((v) => (
            <text
              key={v}
              x={sx(v)}
              y={PAD.top + PH + 16}
              textAnchor="middle"
              fontSize="10"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {v > 0 ? `+${v}` : v}
            </text>
          ))}

          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            {showSlope ? 'Output / Slope' : 'Output Value'}
          </text>

          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="500"
            fill="var(--color-text-muted)"
          >
            Neuron Input Score (before activation switch)
          </text>

          <g clipPath={`url(#${clipId})`}>
            {showSlope && (
              <path
                d={curves.dPath}
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth="2.2"
                strokeDasharray="5 3"
              />
            )}
            <path d={curves.fPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" />
          </g>

          <line
            x1={sx(z)}
            x2={sx(z)}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-text-subtle)"
            strokeDasharray="2 2"
          />
          <circle
            cx={sx(z)}
            cy={sy(fVal)}
            r={5.5}
            fill="var(--color-accent)"
            stroke="var(--color-bg)"
            strokeWidth="1.8"
          />
          {showSlope && (
            <circle
              cx={sx(z)}
              cy={sy(dVal)}
              r={5}
              fill="var(--color-domain-4)"
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />
          )}
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Test an Input Score (-5.0 to +5.0)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">
            Input = {signedZ} · Range: {spec.range}
          </span>
        </div>
        <input
          id={sliderId}
          type="range"
          min={-50}
          max={50}
          step={1}
          value={zInt}
          onChange={(e) => setZInt(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">{spec.name}:</strong> {liveInsight}{' '}
          <strong className="text-[var(--color-text)]">Best for:</strong> {spec.whereUsed}.
          {!showSlope && (
            <span className="mt-1 block text-[var(--color-text-subtle)]">
              Ready for the next layer? Click <strong className="text-[var(--color-text)]">Show Learning Slope (Optional)</strong> above to see where nudging this switch passes feedback vs. goes flat.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
