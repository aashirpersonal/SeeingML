import { useId, useMemo, useState } from 'react';
import { mulberry32 } from '@lib/utils/dataSplits';

const W = 680;
const H = 264;
const PAD = { top: 32, right: 28, bottom: 48, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const TEMP_MIN = 10;
const TEMP_MAX = 34;
const TEMP_TICKS = [10, 16, 22, 28, 34] as const;

const SALES_MIN = 100;
const SALES_MAX = 900;
const SALES_TICKS = [100, 300, 500, 700, 900] as const;

const FAIL_MIN = 0;
const FAIL_MAX = 100;
const FAIL_TICKS = [0, 25, 50, 75, 100] as const;

export function CorrelationExplorerLab() {
  const [rPct, setRPct] = useState(85); // -95..95
  const [parabolaTrap, setParabolaTrap] = useState(false);
  const rId = useId();

  const points = useMemo(() => {
    if (parabolaTrap) {
      return Array.from({ length: 33 }, (_, i) => {
        const temp = TEMP_MIN + (i / 32) * (TEMP_MAX - TEMP_MIN);
        const norm = (temp - 22) / 12; // -1..1 symmetric around 22C
        const failPct = 6 + 84 * norm * norm;
        return { x: Number(temp.toFixed(2)), y: Number(failPct.toFixed(2)) };
      });
    }
    const r = rPct / 100;
    const rand = mulberry32(314);
    const out: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < 42; i++) {
      // Box-Muller deterministic standard normals mapped onto realistic temp and sales ranges
      const u1 = Math.max(1e-5, rand());
      const u2 = rand();
      const u3 = Math.max(1e-5, rand());
      const u4 = rand();
      const z1 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      const z2 = Math.sqrt(-2 * Math.log(u3)) * Math.cos(2 * Math.PI * u4);
      const zx = Math.max(-2.4, Math.min(2.4, z1));
      const zy = Math.max(-2.4, Math.min(2.4, r * z1 + Math.sqrt(Math.max(0, 1 - r * r)) * z2));
      const temp = 22 + (zx / 2.6) * 11.2;
      const sales = 500 + (zy / 2.6) * 360;
      out.push({ x: Number(temp.toFixed(2)), y: Number(sales.toFixed(1)) });
    }
    return out;
  }, [rPct, parabolaTrap]);

  const { actualR, slope, intercept } = useMemo(() => {
    const n = points.length;
    const mx = points.reduce((a, p) => a + p.x, 0) / n;
    const my = points.reduce((a, p) => a + p.y, 0) / n;
    let num = 0;
    let dx2 = 0;
    let dy2 = 0;
    for (const p of points) {
      num += (p.x - mx) * (p.y - my);
      dx2 += (p.x - mx) ** 2;
      dy2 += (p.y - my) ** 2;
    }
    if (parabolaTrap) {
      return { actualR: 0, slope: 0, intercept: my };
    }
    const rVal = Number((num / Math.max(1e-6, Math.sqrt(dx2 * dy2))).toFixed(2));
    const mVal = num / Math.max(1e-6, dx2);
    const bVal = my - mVal * mx;
    return { actualR: rVal, slope: mVal, intercept: bVal };
  }, [points, parabolaTrap]);

  const yMin = parabolaTrap ? FAIL_MIN : SALES_MIN;
  const yMax = parabolaTrap ? FAIL_MAX : SALES_MAX;
  const yTicks = parabolaTrap ? FAIL_TICKS : SALES_TICKS;

  const sx = (x: number) => Number((PAD.left + ((x - TEMP_MIN) / (TEMP_MAX - TEMP_MIN)) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((yMax - y) / (yMax - yMin)) * PH).toFixed(1));

  // Clamp best-fit straight line to the plot box
  const fitY1 = Math.max(yMin, Math.min(yMax, slope * TEMP_MIN + intercept));
  const fitY2 = Math.max(yMin, Math.min(yMax, slope * TEMP_MAX + intercept));

  const isNegativeStory = !parabolaTrap && actualR < -0.05;
  const yAxisTitle = parabolaTrap
    ? 'Machine Failure Rate (%)'
    : isNegativeStory
      ? 'Hot Cocoa Sales ($)'
      : 'Ice Cream Sales ($)';
  const xAxisTitle = parabolaTrap ? 'Room Temp (°C)' : 'Outside Temp (°C)';

  const chartHeadline = parabolaTrap
    ? 'Room Temp vs. Machine Failure Rate: Clear U-Curve, Yet Straight-Line r = 0.00!'
    : isNegativeStory
      ? `Outside Temp vs. Hot Cocoa Sales (Pearson r = ${actualR.toFixed(2)})`
      : `Outside Temp vs. Ice Cream Sales (Pearson r = ${actualR >= 0 ? '+' : ''}${actualR.toFixed(2)})`;

  const takeaway = parabolaTrap
    ? 'Trap revealed! Machine failures spike whenever the room is too cold (10°C) OR too hot (34°C), making Room Temp a super-strong clue. Yet the best straight line (dashed) lies flat at r = 0.00 because the downward left half and upward right half cancel out. Always plot a clue before dropping it!'
    : actualR >= 0.7
      ? `Strong upward straight-line link (r = +${actualR.toFixed(2)}): warmer days reliably boost ice cream sales, so a simple model can use this clue right away. Now click "Show r = 0.00 Curved Trap!" to see where Pearson r misses a huge pattern.`
      : actualR <= -0.7
        ? `Strong downward straight-line link (r = ${actualR.toFixed(2)}): warmer days reliably cut hot cocoa sales. Negative r is just as useful as positive r, just moving in the opposite direction! Now click "Show r = 0.00 Curved Trap!" to see where straight-line scores fail.`
        : Math.abs(actualR) >= 0.3
          ? `Moderate straight-line link (r = ${actualR >= 0 ? '+' : ''}${actualR.toFixed(2)}): you can still spot the tilt around the dashed line, though daily sales scatter wider. Slide r closer to +0.95 or -0.95, or click "Show r = 0.00 Curved Trap!".`
          : `Near-zero straight-line score (r = ${actualR.toFixed(2)}): here the dots form a flat random cloud with no clear trend. Wait: does r = 0.00 always mean useless noise? Click "Show r = 0.00 Curved Trap!" to see a dramatic counterexample!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Straight-Line Correlation &amp; the r = 0.00 Curved Trap
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Pearson r ={' '}
          <strong className={parabolaTrap ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-text)]'}>
            {actualR > 0 ? `+${actualR.toFixed(2)}` : actualR.toFixed(2)}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={
            parabolaTrap
              ? 'Scatter plot of Room Temperature versus Machine Failure Rate showing a clear U-shaped curve where the flat dashed straight-line fit gives Pearson r equals 0.00'
              : `Scatter plot of Outside Temperature versus ${isNegativeStory ? 'Hot Cocoa' : 'Ice Cream'} Sales with Pearson correlation ${actualR.toFixed(2)}`
          }
        >
          {/* Top headline */}
          <text
            x={PAD.left + PW / 2}
            y={19}
            textAnchor="middle"
            fontSize="11"
            fontWeight="700"
            fill={parabolaTrap ? 'var(--color-domain-6)' : 'var(--color-text)'}
          >
            {chartHeadline}
          </text>

          {/* Horizontal gridlines + Y ticks */}
          {yTicks.map((val) => {
            const yy = sy(val);
            return (
              <g key={val}>
                <line
                  x1={PAD.left}
                  x2={PAD.left + PW}
                  y1={yy}
                  y2={yy}
                  stroke="var(--color-border-subtle)"
                  strokeDasharray={val === yMin ? undefined : '3 3'}
                />
                <text
                  x={PAD.left - 8}
                  y={yy + 3.5}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {parabolaTrap ? `${val}%` : `$${val}`}
                </text>
              </g>
            );
          })}

          {/* Vertical gridlines + X ticks */}
          {TEMP_TICKS.map((t) => {
            const xx = sx(t);
            return (
              <g key={t}>
                <line
                  x1={xx}
                  x2={xx}
                  y1={PAD.top}
                  y2={PAD.top + PH}
                  stroke="var(--color-border-subtle)"
                  strokeDasharray={t === TEMP_MIN ? undefined : '3 3'}
                />
                <text
                  x={xx}
                  y={PAD.top + PH + 16}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {t}°C
                </text>
              </g>
            );
          })}

          {/* Crisp axes */}
          <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" strokeWidth="1.5" />
          <line x1={PAD.left} x2={PAD.left} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border)" strokeWidth="1.5" />

          {/* Best straight-line fit */}
          <line
            x1={sx(TEMP_MIN)}
            y1={sy(fitY1)}
            x2={sx(TEMP_MAX)}
            y2={sy(fitY2)}
            stroke={parabolaTrap ? 'var(--color-text-muted)' : 'var(--color-accent)'}
            strokeWidth="2.2"
            strokeDasharray="6 4"
          />

          {/* Scatter points */}
          {points.map((p, i) => (
            <circle
              key={i}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={4.8}
              fill={
                parabolaTrap
                  ? 'var(--color-domain-6)'
                  : actualR >= 0
                    ? 'var(--color-domain-4)'
                    : 'var(--color-domain-5)'
              }
              fillOpacity={0.86}
              stroke="var(--color-bg)"
              strokeWidth="1.4"
            />
          ))}

          {/* Helpful curve labels when in U-shape trap */}
          {parabolaTrap && (
            <>
              <text x={sx(12.2)} y={sy(94)} textAnchor="start" fontSize="9.5" fontWeight="600" fill="var(--color-domain-6)">
                Too cold (fails!)
              </text>
              <text x={sx(31.8)} y={sy(94)} textAnchor="end" fontSize="9.5" fontWeight="600" fill="var(--color-domain-6)">
                Too hot (fails!)
              </text>
              <text x={sx(22)} y={sy(16)} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-domain-4)">
                Sweet spot (22°C)
              </text>
              <text x={sx(22)} y={sy(fitY1) - 7} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Best straight line: flat (r = 0.00)
              </text>
            </>
          )}

          {/* X-axis title */}
          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            {xAxisTitle}
          </text>

          {/* Y-axis title */}
          <text
            x={17}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 17 ${PAD.top + PH / 2})`}
          >
            {yAxisTitle}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-[220px] flex-1">
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={rId} className="font-medium text-[var(--color-text)]">
                Straight-Line Correlation (r)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">
                {rPct > 0 ? `+${(rPct / 100).toFixed(2)}` : (rPct / 100).toFixed(2)}
              </span>
            </div>
            <input
              id={rId}
              type="range"
              min={-95}
              max={95}
              step={5}
              value={rPct}
              disabled={parabolaTrap}
              onChange={(e) => setRPct(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)] disabled:opacity-45"
            />
          </div>

          <button
            type="button"
            aria-pressed={parabolaTrap}
            onClick={() => setParabolaTrap((v) => !v)}
            className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              parabolaTrap
                ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
            }`}
          >
            {parabolaTrap ? 'Back to Straight-Line Slider' : 'Show r = 0.00 Curved Trap!'}
          </button>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
