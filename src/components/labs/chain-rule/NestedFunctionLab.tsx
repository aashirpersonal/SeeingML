import { useId, useState } from 'react';

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

// S-curve SVG coordinate system
const SVG_W = 440;
const SVG_H = 220;
const PAD_L = 48;
const PAD_R = 20;
const PAD_T = 22;
const PAD_B = 42;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;
const U_MIN = -6;
const U_MAX = 6;

const mapX = (uVal: number) => PAD_L + ((uVal - U_MIN) / (U_MAX - U_MIN)) * PLOT_W;
const mapY = (yVal: number) => PAD_T + (1 - yVal) * PLOT_H;

const CURVE_PATH = Array.from({ length: 73 }, (_, i) => {
  const uSample = U_MIN + (i / 72) * (U_MAX - U_MIN);
  const xPx = mapX(uSample).toFixed(1);
  const yPx = mapY(sigmoid(uSample)).toFixed(1);
  return `${i === 0 ? 'M' : 'L'} ${xPx} ${yPx}`;
}).join(' ');

export function NestedFunctionLab() {
  const [wInt, setWInt] = useState(5); // w = 0.5 (ranges -3.0 to +3.0 in 0.1 steps)
  const [xInt, setXInt] = useState(20); // x = 2.0 (ranges 0.5 to 2.0 in 0.1 steps)
  const uid = useId();
  const wId = `${uid}-w`;
  const xId = `${uid}-x`;
  const clipId = `${uid}-plot-clip`;

  const w = wInt / 10;
  const x = xInt / 10;
  const u = w * x; // guaranteed in [-6.0, +6.0]
  const y = sigmoid(u);

  const duDw = x;
  const dyDu = y * (1 - y);
  const dyDw = dyDu * duDw;

  const saturated = dyDu < 0.03;
  const slowing = !saturated && dyDu < 0.12;
  const atCenter = Math.abs(u) <= 0.6;

  const statusColor = saturated
    ? 'var(--color-domain-6)'
    : slowing
      ? 'var(--color-domain-5)'
      : 'var(--color-domain-4)';

  const statusLabel = saturated
    ? 'Flat Tail (Vanishing!)'
    : slowing
      ? 'Flattening Slope'
      : 'Steep Active Zone';

  // Tangent line segment around (u, y) with exact slope dyDu
  const tanSpan = 1.75;
  const tanX1 = mapX(u - tanSpan);
  const tanY1 = mapY(y - dyDu * tanSpan);
  const tanX2 = mapX(u + tanSpan);
  const tanY2 = mapY(y + dyDu * tanSpan);
  const dotX = mapX(u);
  const dotY = mapY(y);

  // Meter percentages
  const curveSlopePct = Math.min(100, Math.max(2, (dyDu / 0.25) * 100));
  const inputSlopePct = Math.min(100, Math.max(8, (duDw / 2.0) * 100));
  const totalSlopePct = Math.min(100, Math.max(2, (Math.abs(dyDw) / 0.5) * 100));

  const isCenterPreset = wInt === 0 && xInt === 20;
  const isActivePreset = wInt === 5 && xInt === 20;
  const isFlatTailPreset = wInt === 25 && xInt === 20;
  const isNegTailPreset = wInt === -25 && xInt === 20;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Inside One Artificial Neuron (w → u → S-Curve)
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
          style={{
            backgroundColor: `color-mix(in srgb, ${statusColor} 15%, transparent)`,
            color: statusColor,
          }}
        >
          dy/dw = {dyDw.toFixed(3)} ({statusLabel})
        </span>
      </div>

      <div className="px-5 py-4">
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-[var(--color-text-muted)]">
            Step 1: Check steep center, then click Flat Tail:
          </span>
          <button
            type="button"
            aria-pressed={isCenterPreset}
            onClick={() => {
              setWInt(0);
              setXInt(20);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isCenterPreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Steep Center (u = 0.0)
          </button>
          <button
            type="button"
            aria-pressed={isActivePreset}
            onClick={() => {
              setWInt(5);
              setXInt(20);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isActivePreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Active Zone (u = 1.0)
          </button>
          <button
            type="button"
            aria-pressed={isFlatTailPreset}
            onClick={() => {
              setWInt(25);
              setXInt(20);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isFlatTailPreset
                ? 'border-[var(--color-domain-6)] text-[var(--color-domain-6)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={
              isFlatTailPreset
                ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 14%, transparent)' }
                : undefined
            }
          >
            Flat Tail (u = +5.0)
          </button>
          <button
            type="button"
            aria-pressed={isNegTailPreset}
            onClick={() => {
              setWInt(-25);
              setXInt(20);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isNegTailPreset
                ? 'border-[var(--color-domain-6)] text-[var(--color-domain-6)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={
              isNegTailPreset
                ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 14%, transparent)' }
                : undefined
            }
          >
            Negative Flat Tail (u = -5.0)
          </button>
        </div>

        {/* Visual S-curve SVG + live tangent slope meter */}
        <div className="mb-3 grid grid-cols-1 gap-3 md:grid-cols-12">
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2 md:col-span-7">
            <svg
              viewBox={`0 0 ${SVG_W} ${SVG_H}`}
              className="h-auto w-full select-none"
              role="img"
              aria-label={`Sigmoid S-curve showing current point at pre-activation u = ${u.toFixed(2)}, output y = ${y.toFixed(3)}, and tangent curve slope ${dyDu.toFixed(3)}`}
            >
              <defs>
                <clipPath id={clipId}>
                  <rect x={PAD_L} y={PAD_T} width={PLOT_W} height={PLOT_H} />
                </clipPath>
              </defs>

              {/* Shaded flat tail and steep middle zones */}
              <rect
                x={mapX(-6)}
                y={PAD_T}
                width={mapX(-3) - mapX(-6)}
                height={PLOT_H}
                fill="var(--color-domain-6)"
                fillOpacity={0.07}
              />
              <rect
                x={mapX(-2)}
                y={PAD_T}
                width={mapX(2) - mapX(-2)}
                height={PLOT_H}
                fill="var(--color-domain-4)"
                fillOpacity={0.07}
              />
              <rect
                x={mapX(3)}
                y={PAD_T}
                width={mapX(6) - mapX(3)}
                height={PLOT_H}
                fill="var(--color-domain-6)"
                fillOpacity={0.07}
              />

              {/* Zone captions */}
              <text
                x={mapX(-4.5)}
                y={PAD_T + 14}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--color-domain-6)"
              >
                Flat tail
              </text>
              <text
                x={mapX(0)}
                y={PAD_T + 14}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--color-domain-4)"
              >
                Steep middle
              </text>
              <text
                x={mapX(4.5)}
                y={PAD_T + PLOT_H - 8}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--color-domain-6)"
              >
                Flat tail
              </text>

              {/* Grid lines and asymptotes */}
              <line
                x1={PAD_L}
                y1={mapY(1)}
                x2={SVG_W - PAD_R}
                y2={mapY(1)}
                stroke="var(--color-border)"
                strokeDasharray="4 4"
                strokeWidth="1"
              />
              <line
                x1={PAD_L}
                y1={mapY(0.5)}
                x2={SVG_W - PAD_R}
                y2={mapY(0.5)}
                stroke="var(--color-border-subtle)"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
              <line
                x1={PAD_L}
                y1={mapY(0)}
                x2={SVG_W - PAD_R}
                y2={mapY(0)}
                stroke="var(--color-border)"
                strokeWidth="1.2"
              />
              <line
                x1={mapX(0)}
                y1={PAD_T}
                x2={mapX(0)}
                y2={PAD_T + PLOT_H}
                stroke="var(--color-border)"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
              <line
                x1={PAD_L}
                y1={PAD_T}
                x2={PAD_L}
                y2={PAD_T + PLOT_H}
                stroke="var(--color-border)"
                strokeWidth="1.2"
              />

              {/* Y-axis ticks */}
              {[
                { val: 1, label: '1.0' },
                { val: 0.5, label: '0.5' },
                { val: 0, label: '0.0' },
              ].map((t) => (
                <text
                  key={t.label}
                  x={PAD_L - 8}
                  y={mapY(t.val) + 3.5}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-muted)"
                >
                  {t.label}
                </text>
              ))}

              {/* X-axis ticks */}
              {[-6, -4, -2, 0, 2, 4, 6].map((tick) => (
                <g key={tick}>
                  <line
                    x1={mapX(tick)}
                    y1={PAD_T + PLOT_H}
                    x2={mapX(tick)}
                    y2={PAD_T + PLOT_H + 4}
                    stroke="var(--color-border)"
                    strokeWidth="1.2"
                  />
                  <text
                    x={mapX(tick)}
                    y={PAD_T + PLOT_H + 16}
                    textAnchor="middle"
                    fontSize="10"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-muted)"
                  >
                    {tick > 0 ? `+${tick}` : `${tick}`}
                  </text>
                </g>
              ))}

              {/* Axis titles */}
              <text
                x={PAD_L + PLOT_W / 2}
                y={SVG_H - 6}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="600"
                fill="var(--color-text-muted)"
              >
                Pre-activation score (u = w · x)
              </text>
              <text
                x={14}
                y={PAD_T + PLOT_H / 2}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="600"
                fill="var(--color-text-muted)"
                transform={`rotate(-90 14 ${PAD_T + PLOT_H / 2})`}
              >
                Output (y)
              </text>

              {/* S-curve */}
              <path
                d={CURVE_PATH}
                fill="none"
                stroke="var(--color-accent-text)"
                strokeWidth="2.8"
                strokeLinecap="round"
              />

              {/* Crosshair drop lines */}
              <line
                x1={dotX}
                y1={dotY}
                x2={dotX}
                y2={PAD_T + PLOT_H}
                stroke={statusColor}
                strokeWidth="1.2"
                strokeDasharray="3 3"
                strokeOpacity={0.65}
              />
              <line
                x1={PAD_L}
                y1={dotY}
                x2={dotX}
                y2={dotY}
                stroke={statusColor}
                strokeWidth="1.2"
                strokeDasharray="3 3"
                strokeOpacity={0.65}
              />

              {/* Live tangent line (clipped inside plot) */}
              <g clipPath={`url(#${clipId})`}>
                <line
                  x1={Number(tanX1.toFixed(1))}
                  y1={Number(tanY1.toFixed(1))}
                  x2={Number(tanX2.toFixed(1))}
                  y2={Number(tanY2.toFixed(1))}
                  stroke={statusColor}
                  strokeWidth="3"
                  strokeLinecap="round"
                />
              </g>

              {/* Live point (u, y) */}
              <circle
                cx={Number(dotX.toFixed(1))}
                cy={Number(dotY.toFixed(1))}
                r={9}
                fill={statusColor}
                fillOpacity={0.22}
              />
              <circle
                cx={Number(dotX.toFixed(1))}
                cy={Number(dotY.toFixed(1))}
                r={4.8}
                fill={statusColor}
                stroke="var(--color-bg)"
                strokeWidth="1.8"
              />

              {/* Live coordinate badge (placed in guaranteed clear space opposite the curve) */}
              <rect
                x={u > 1 ? PAD_L + 10 : SVG_W - PAD_R - 144}
                y={u > 1 ? PAD_T + 26 : PAD_T + 90}
                width={134}
                height={38}
                rx={7}
                fill="var(--color-bg-elevated)"
                stroke={statusColor}
                strokeWidth="1.2"
              />
              <text
                x={u > 1 ? PAD_L + 77 : SVG_W - PAD_R - 77}
                y={u > 1 ? PAD_T + 41 : PAD_T + 105}
                textAnchor="middle"
                fontSize="10"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-text)"
              >
                (u={u.toFixed(1)}, y={y.toFixed(2)})
              </text>
              <text
                x={u > 1 ? PAD_L + 77 : SVG_W - PAD_R - 77}
                y={u > 1 ? PAD_T + 56 : PAD_T + 120}
                textAnchor="middle"
                fontSize="10"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill={statusColor}
              >
                Tangent = {dyDu.toFixed(3)}
              </text>
            </svg>
          </div>

          {/* Right side: Crisp tangent slope bars */}
          <div className="flex flex-col justify-between gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 md:col-span-5">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                Live Slope Strength Bars
              </div>
              <div className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)]">
                Watch the tangent bar flatten when the dot enters either tail.
              </div>
            </div>

            <div className="flex flex-col gap-3">
              {/* Curve slope bar */}
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-[var(--color-text)]">
                    Curve slope here (dy/du)
                  </span>
                  <span className="font-mono font-bold" style={{ color: statusColor }}>
                    {dyDu.toFixed(3)} / 0.250
                  </span>
                </div>
                <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full transition-all duration-200"
                    style={{ width: `${curveSlopePct}%`, backgroundColor: statusColor }}
                  />
                </div>
              </div>

              {/* First link bar */}
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-[var(--color-text)]">
                    Input multiplier (du/dw = x)
                  </span>
                  <span className="font-mono font-bold text-[var(--color-domain-3)]">
                    {duDw.toFixed(2)}
                  </span>
                </div>
                <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full bg-[var(--color-domain-3)] transition-all duration-200"
                    style={{ width: `${inputSlopePct}%` }}
                  />
                </div>
              </div>

              {/* Total weight slope bar */}
              <div className="border-t border-[var(--color-border-subtle)] pt-2.5">
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-semibold text-[var(--color-text)]">
                    Total weight slope (dy/dw)
                  </span>
                  <span className="font-mono font-bold" style={{ color: statusColor }}>
                    {dyDw.toFixed(3)}
                  </span>
                </div>
                <div className="h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full transition-all duration-200"
                    style={{ width: `${totalSlopePct}%`, backgroundColor: statusColor }}
                  />
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 3-stage neuron forward + backward chain diagram */}
        <div className="grid grid-cols-1 items-center gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:grid-cols-5">
          <div
            className="rounded-[var(--radius-md)] border p-3 text-center"
            style={{
              borderColor: 'color-mix(in srgb, var(--color-domain-5) 45%, transparent)',
              backgroundColor: 'color-mix(in srgb, var(--color-domain-5) 10%, transparent)',
            }}
          >
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-5)]">
              1. Weight Knob
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              w = {w.toFixed(1)}
            </span>
            <span className="mt-0.5 block font-mono text-[11px] text-[var(--color-text-muted)]">
              input x = {x.toFixed(1)}
            </span>
          </div>

          <div className="text-center">
            <span className="block font-mono text-xs font-bold text-[var(--color-domain-3)]">
              → u = w · x →
            </span>
            <span className="mt-1 block font-mono text-[11px] font-semibold text-[var(--color-domain-3)]">
              ← du/dw = {duDw.toFixed(2)} ←
            </span>
          </div>

          <div
            className="rounded-[var(--radius-md)] border p-3 text-center"
            style={{
              borderColor: 'color-mix(in srgb, var(--color-domain-3) 45%, transparent)',
              backgroundColor: 'color-mix(in srgb, var(--color-domain-3) 10%, transparent)',
            }}
          >
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-3)]">
              2. Pre-Activation
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              u = {u.toFixed(2)}
            </span>
            <span className="mt-0.5 block text-[11px] text-[var(--color-text-muted)]">
              Raw score before curve
            </span>
          </div>

          <div className="text-center">
            <span className="block font-mono text-xs font-bold" style={{ color: statusColor }}>
              → S-curve →
            </span>
            <span
              className="mt-1 block font-mono text-[11px] font-semibold"
              style={{ color: statusColor }}
            >
              ← dy/du = {dyDu.toFixed(3)} ←
            </span>
          </div>

          <div
            className="rounded-[var(--radius-md)] border p-3 text-center"
            style={{
              borderColor: `color-mix(in srgb, ${statusColor} 45%, transparent)`,
              backgroundColor: `color-mix(in srgb, ${statusColor} 10%, transparent)`,
            }}
          >
            <span
              className="block text-[10px] font-semibold uppercase tracking-wider"
              style={{ color: statusColor }}
            >
              3. Output Prob
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              y = {y.toFixed(3)}
            </span>
            <span className="mt-0.5 block text-[11px] font-medium text-[var(--color-text-muted)]">
              Curve slope here: {dyDu.toFixed(3)}
            </span>
          </div>
        </div>

        {/* Product bar */}
        <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 text-center font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">Chain Rule Product: </span>
          <strong className="text-[var(--color-text)]">dy/dw</strong> ={' '}
          <span style={{ color: statusColor }}>{dyDu.toFixed(3)}</span> (curve slope) ×{' '}
          <span className="text-[var(--color-domain-3)]">{duDw.toFixed(2)}</span> (input x) ={' '}
          <strong style={{ color: statusColor }}>{dyDw.toFixed(3)}</strong>
        </div>

        {/* Sliders */}
        <div className="mt-4 grid grid-cols-1 gap-4 text-xs sm:grid-cols-2">
          <div>
            <div className="mb-1 flex justify-between gap-2">
              <label htmlFor={wId} className="font-medium text-[var(--color-text)]">
                Neuron Weight (w)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-5)]">
                {w.toFixed(1)}
              </span>
            </div>
            <input
              id={wId}
              type="range"
              min={-30}
              max={30}
              step={1}
              value={wInt}
              onChange={(e) => setWInt(Number(e.target.value))}
              className="vdb-range w-full"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between gap-2">
              <label htmlFor={xId} className="font-medium text-[var(--color-text)]">
                Input Signal (x)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-3)]">
                {x.toFixed(1)}
              </span>
            </div>
            <input
              id={xId}
              type="range"
              min={5}
              max={20}
              step={1}
              value={xInt}
              onChange={(e) => setXInt(Number(e.target.value))}
              className="vdb-range w-full"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {saturated ? (
            <>
              <strong style={{ color: statusColor }}>Flat-Tail Bottleneck!</strong> Because the
              pre-activation score <strong>u = {u.toFixed(2)}</strong> sits far out on the{' '}
              {u >= 0 ? 'upper' : 'lower'} flat tail of the S-curve, the curve barely rises or
              falls. Its local slope drops to <strong>{dyDu.toFixed(3)}</strong>, choking the Chain
              Rule product down to <strong>dy/dw = {dyDw.toFixed(3)}</strong> even though input x is{' '}
              <strong>{x.toFixed(1)}</strong>!
            </>
          ) : atCenter ? (
            <>
              <strong style={{ color: statusColor }}>Steepest Part of the S-Curve!</strong> Near{' '}
              <strong>u = 0</strong> (currently <strong>{u.toFixed(2)}</strong>), the tangent bar
              tilts as steeply as an S-curve ever can (curve slope{' '}
              <strong>{dyDu.toFixed(3)}</strong> out of <strong>0.250</strong> max). Nudging weight
              w moves the output cleanly with total slope <strong>dy/dw = {dyDw.toFixed(3)}</strong>.
            </>
          ) : slowing ? (
            <>
              <strong style={{ color: statusColor }}>Heading Toward the Flat Tail:</strong> At{' '}
              <strong>u = {u.toFixed(2)}</strong>, the S-curve is starting to bend flat, lowering
              the curve slope to <strong>{dyDu.toFixed(3)}</strong>. Keep sliding weight w outward
              to watch the tangent go nearly horizontal and shrink <strong>dy/dw</strong> close to
              zero.
            </>
          ) : (
            <>
              <strong style={{ color: statusColor }}>Healthy Active Zone:</strong> At{' '}
              <strong>u = {u.toFixed(2)}</strong>, the dot sits on the steep middle hill of the
              S-curve. Multiplying the local input slope (<strong>du/dw = {duDw.toFixed(2)}</strong>
              ) by the curve slope here (<strong>dy/du = {dyDu.toFixed(3)}</strong>) passes a clear
              learning signal of <strong>dy/dw = {dyDw.toFixed(3)}</strong> back to weight w.
            </>
          )}
        </div>
      </div>
    </div>
  );
}
