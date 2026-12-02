import { useId, useState } from 'react';
import { convOutputSize } from '@lib/utils/cnn';

export function StridePaddingLab() {
  const [n, setN] = useState(6);
  const [k, setK] = useState<3 | 5>(3);
  const [padding, setPadding] = useState<0 | 1>(0);
  const [stride, setStride] = useState<1 | 2>(1);
  const nId = useId();

  const outSize = convOutputSize(n, k, padding, stride);
  const paddedN = n + 2 * padding;
  const isSame = outSize === n;
  const isExactHalf = stride === 2 && outSize * 2 === n;
  const hasStep2 = stride + k <= paddedN;
  const slideRoom = paddedN - k;
  const stepCount = Math.floor(slideRoom / stride);

  const isSamePreset = k === 3 && padding === 1 && stride === 1;
  const isHalfPreset = k === 3 && padding === 1 && stride === 2;

  // Crisp SVG layout for the padded input grid + 1st (purple) & 2nd (dashed teal) filter windows
  const cell = 26;
  const gap = 4;
  const step = cell + gap;
  const topPad = 24;
  const sidePad = 12;
  const bottomPad = 12;
  const gridPx = paddedN * cell + (paddedN - 1) * gap;
  const svgW = gridPx + sidePad * 2;
  const svgH = gridPx + topPad + bottomPad;
  const boxPx = k * cell + (k - 1) * gap;

  const box1X = sidePad - 2;
  const box1Y = topPad - 2;
  const box1Size = boxPx + 4;

  const box2X = sidePad + stride * step + 1;
  const box2Y = topPad + 1;
  const box2Size = boxPx - 2;

  const statusBadge = isSame
    ? '(Same Size!)'
    : isExactHalf
      ? '(Exact Half!)'
      : stride === 2
        ? '(Shrunk!)'
        : '(Trimmed)';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full"
            style={{ background: 'var(--color-domain-4)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Stride &amp; Zero-Padding Geometry Calculator
          </span>
        </div>

        <span
          className="rounded-full px-3 py-0.5 font-mono text-xs font-semibold"
          style={{
            background: isSame
              ? 'color-mix(in srgb, var(--color-domain-4) 18%, transparent)'
              : 'var(--color-accent-subtle)',
            color: isSame ? 'var(--color-domain-4)' : 'var(--color-accent-text)',
          }}
        >
          Output Grid: {outSize} × {outSize} {statusBadge}
        </span>
      </div>

      <div className="p-5">
        {/* Quick beginner presets */}
        <div
          className="mb-5 flex flex-wrap items-center gap-2"
          role="group"
          aria-label="Quick stride and padding presets"
        >
          <span className="text-[11px] font-semibold text-[var(--color-text-subtle)]">
            Quick Presets:
          </span>
          <button
            type="button"
            aria-pressed={isSamePreset}
            onClick={() => {
              setK(3);
              setPadding(1);
              setStride(1);
            }}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
              isSamePreset
                ? 'border-[var(--color-domain-4)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={isSamePreset ? { background: 'var(--color-domain-4)' } : undefined}
          >
            Keep Same Size (Pad 1, Step 1)
          </button>
          <button
            type="button"
            aria-pressed={isHalfPreset}
            onClick={() => {
              setK(3);
              setPadding(1);
              setStride(2);
            }}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
              isHalfPreset
                ? 'border-[var(--color-domain-3)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={isHalfPreset ? { background: 'var(--color-domain-3)' } : undefined}
          >
            Shrink by Half (Pad 1, Step 2)
          </button>
        </div>

        <div className="grid grid-cols-1 items-center gap-6 md:grid-cols-2">
          {/* Padded Input Visual with 1st (purple solid) and 2nd (teal dashed) filter outlines */}
          <div className="flex flex-col items-center">
            <span className="mb-2 text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Input ({n}×{n}) + Zero Border ({padding}) = {paddedN}×{paddedN} Grid
            </span>

            <div className="flex w-full justify-center rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="h-auto w-full"
                style={{ maxWidth: `${Math.min(310, Math.round(svgW * 1.05))}px` }}
                role="img"
                aria-label={`Padded ${paddedN} by ${paddedN} input grid showing the first ${k} by ${k} filter position in purple${
                  hasStep2
                    ? ` and the second filter position ${stride} ${stride === 1 ? 'cell' : 'cells'} to the right in dashed teal`
                    : ''
                }`}
              >
                {/* Grid cells */}
                {Array.from({ length: paddedN * paddedN }).map((_, idx) => {
                  const r = Math.floor(idx / paddedN);
                  const c = idx % paddedN;
                  const isPad =
                    r < padding || c < padding || r >= paddedN - padding || c >= paddedN - padding;
                  const cx = sidePad + c * step;
                  const cy = topPad + r * step;
                  return (
                    <g key={idx}>
                      <rect
                        x={cx}
                        y={cy}
                        width={cell}
                        height={cell}
                        rx={4}
                        fill={
                          isPad
                            ? 'color-mix(in srgb, var(--color-domain-3) 14%, var(--color-bg))'
                            : 'var(--color-bg-elevated)'
                        }
                        stroke={isPad ? 'var(--color-domain-3)' : 'var(--color-border-subtle)'}
                        strokeWidth={1}
                        strokeDasharray={isPad ? '3 2' : undefined}
                      />
                      <text
                        x={cx + cell / 2}
                        y={cy + cell / 2 + 4}
                        textAnchor="middle"
                        fontSize={isPad ? 11 : 13}
                        fontWeight={isPad ? 700 : 600}
                        fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                        fill={isPad ? 'var(--color-domain-3)' : 'var(--color-text-subtle)'}
                      >
                        {isPad ? '0' : '·'}
                      </text>
                    </g>
                  );
                })}

                {/* Step 1 window: solid purple outline */}
                <rect
                  x={box1X}
                  y={box1Y}
                  width={box1Size}
                  height={box1Size}
                  rx={6}
                  fill="color-mix(in srgb, var(--color-accent) 10%, transparent)"
                  stroke="var(--color-accent)"
                  strokeWidth={2.5}
                  style={{ transition: 'all 180ms ease' }}
                />
                <text
                  x={sidePad}
                  y={topPad - 8}
                  textAnchor="start"
                  fontSize={11}
                  fontWeight={700}
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                  fill="var(--color-accent-text)"
                >
                  1st
                </text>

                {/* Step 2 window: dashed teal outline */}
                {hasStep2 && (
                  <>
                    <rect
                      x={box2X}
                      y={box2Y}
                      width={box2Size}
                      height={box2Size}
                      rx={5}
                      fill="color-mix(in srgb, var(--color-domain-3) 10%, transparent)"
                      stroke="var(--color-domain-3)"
                      strokeWidth={2.5}
                      strokeDasharray="6 3"
                      style={{ transition: 'all 180ms ease' }}
                    />
                    <text
                      x={sidePad + stride * step + boxPx}
                      y={topPad - 8}
                      textAnchor="end"
                      fontSize={11}
                      fontWeight={700}
                      fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                      fill="var(--color-domain-3)"
                    >
                      2nd (+{stride})
                    </text>
                  </>
                )}
              </svg>
            </div>

            {/* Visual legend */}
            <div className="mt-2 flex flex-wrap items-center justify-center gap-x-3 gap-y-1 text-[10px] text-[var(--color-text-subtle)]">
              <span className="inline-flex items-center gap-1">
                <span
                  className="inline-block h-2.5 w-3.5 rounded-[2px] border-2"
                  style={{ borderColor: 'var(--color-accent)' }}
                  aria-hidden="true"
                />
                1st position
              </span>
              {hasStep2 ? (
                <span className="inline-flex items-center gap-1">
                  <span
                    className="inline-block h-2.5 w-3.5 rounded-[2px] border-2 border-dashed"
                    style={{ borderColor: 'var(--color-domain-3)' }}
                    aria-hidden="true"
                  />
                  2nd position ({stride === 1 ? 'slides 1 cell right' : 'jumps 2 cells right'})
                </span>
              ) : (
                <span>Only 1 position fits horizontally</span>
              )}
            </div>
          </div>

          {/* Output Feature Map Visual + Plain-English Breakdown */}
          <div className="flex flex-col items-center">
            <span className="mb-2 text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Output Feature Map ({outSize}×{outSize} = {outSize * outSize} Scores)
            </span>
            <div
              className="grid gap-1 rounded-[var(--radius-md)] border bg-[var(--color-bg)] p-2.5"
              style={{
                borderColor: 'color-mix(in srgb, var(--color-domain-4) 45%, var(--color-border))',
                gridTemplateColumns: `repeat(${Math.max(1, outSize)}, minmax(0, 1fr))`,
              }}
            >
              {Array.from({ length: Math.max(1, outSize * outSize) }).map((_, idx) => {
                const isFirst = idx === 0;
                const isSecond = idx === 1 && hasStep2;
                return (
                  <div
                    key={idx}
                    className="flex h-6 w-6 items-center justify-center rounded-sm font-mono text-[10px] font-bold sm:h-7 sm:w-7"
                    style={{
                      background: isFirst
                        ? 'color-mix(in srgb, var(--color-accent) 22%, var(--color-bg-elevated))'
                        : isSecond
                          ? 'color-mix(in srgb, var(--color-domain-3) 22%, var(--color-bg-elevated))'
                          : 'color-mix(in srgb, var(--color-domain-4) 24%, var(--color-bg-elevated))',
                      border: isFirst
                        ? '2px solid var(--color-accent)'
                        : isSecond
                          ? '2px dashed var(--color-domain-3)'
                          : '1px solid color-mix(in srgb, var(--color-domain-4) 60%, transparent)',
                      color: isFirst
                        ? 'var(--color-accent-text)'
                        : isSecond
                          ? 'var(--color-domain-3)'
                          : 'var(--color-text-subtle)',
                    }}
                  >
                    {isFirst ? '1' : isSecond ? '2' : ''}
                  </div>
                );
              })}
            </div>

            <div className="mt-3 w-full max-w-[320px] rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-center text-[11px] text-[var(--color-text-muted)]">
              <div>
                <span className="font-semibold text-[var(--color-text)]">Plain English:</span>{' '}
                {paddedN} wide minus {k} filter = {slideRoom} cells left {'->'} {stepCount}{' '}
                {stepCount === 1 ? 'jump' : 'jumps'} of {stride} + 1 start ={' '}
                <strong className="text-[var(--color-text)]">{outSize}</strong>
              </div>
              <div className="mt-1 border-t border-[var(--color-border-subtle)] pt-1 font-mono text-[11px]">
                Formula: floor(({n} + 2 × {padding} - {k}) / {stride}) + 1 ={' '}
                <strong className="text-[var(--color-text)]">{outSize}</strong>
              </div>
            </div>
          </div>
        </div>

        {/* 4 labeled controls */}
        <div className="mt-5 grid grid-cols-1 gap-3 border-t border-[var(--color-border-subtle)] pt-4 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={nId} className="font-medium text-[var(--color-text)]">
                Input Size (N)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">
                {n}×{n}
              </span>
            </div>
            <input
              id={nId}
              type="range"
              min={5}
              max={8}
              step={1}
              value={n}
              onChange={(e) => setN(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>

          <div>
            <span className="mb-1 block font-medium text-[var(--color-text)]">
              Filter Size (K)
            </span>
            <div className="inline-flex gap-1.5" role="group" aria-label="Choose filter size">
              {([3, 5] as const).map((kv) => (
                <button
                  key={kv}
                  type="button"
                  aria-pressed={k === kv}
                  onClick={() => setK(kv)}
                  className={`min-h-[30px] cursor-pointer rounded border px-2.5 py-0.5 font-mono transition-colors ${
                    k === kv
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {kv}×{kv}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="mb-1 block font-medium text-[var(--color-text)]">
              Zero Padding (P)
            </span>
            <div className="inline-flex gap-1.5" role="group" aria-label="Choose zero padding">
              {([0, 1] as const).map((pv) => (
                <button
                  key={pv}
                  type="button"
                  aria-pressed={padding === pv}
                  onClick={() => setPadding(pv)}
                  className={`min-h-[30px] cursor-pointer rounded border px-2.5 py-0.5 font-mono transition-colors ${
                    padding === pv
                      ? 'border-[var(--color-domain-3)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                  style={padding === pv ? { background: 'var(--color-domain-3)' } : undefined}
                >
                  P = {pv}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="mb-1 block font-medium text-[var(--color-text)]">
              Step Size / Stride (S)
            </span>
            <div className="inline-flex gap-1.5" role="group" aria-label="Choose stride step size">
              {([1, 2] as const).map((sv) => (
                <button
                  key={sv}
                  type="button"
                  aria-pressed={stride === sv}
                  onClick={() => setStride(sv)}
                  className={`min-h-[30px] cursor-pointer rounded border px-2.5 py-0.5 font-mono transition-colors ${
                    stride === sv
                      ? 'border-[var(--color-domain-4)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                  style={stride === sv ? { background: 'var(--color-domain-4)' } : undefined}
                >
                  S = {sv}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div
          role="status"
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">What is happening: </strong>
          {isSame
            ? `Same Padding achieved! With a 3×3 filter, a 1-pixel zero border (P = 1), and step size 1 (S = 1), the dashed teal second box slides 1 cell right and the output stays at the exact same ${n}×${n} size so you can stack many layers deep without shrinking away.`
            : stride === 2 && hasStep2
              ? `Stride 2 makes the dashed teal second filter jump 2 cells right instead of 1, shrinking your ${n}×${n} grid down to ${outSize}×${outSize} (${outSize * outSize} cells instead of ${n * n}) so deeper layers have far less grid area to scan.`
              : outSize === 1
                ? `The ${k}×${k} filter covers almost the entire ${paddedN}×${paddedN} grid, leaving room for just 1 single output score (1×1). Try a 3×3 filter, a larger input, or adding padding!`
                : padding === 0
                  ? `Without zero padding (P = 0), the ${k}×${k} filter cannot step past the border, trimming your ${n}×${n} grid down to ${outSize}×${outSize}. Click "Keep Same Size (Pad 1, Step 1)" above to add a border of zeros and keep every cell!`
                  : `A wider 5×5 filter trims 2 border cells on each side, so a 1-pixel border (P = 1) still shrinks your ${n}×${n} grid down to ${outSize}×${outSize}. Switch back to a 3×3 filter to hit exact Same Padding with P = 1.`}
        </div>
      </div>
    </div>
  );
}
