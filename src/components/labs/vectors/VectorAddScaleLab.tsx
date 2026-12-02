import { useId, useState } from 'react';

const W = 640;
const H = 264;
const CX = 320;
const CY = 148;
const SCALE = 20;

const U = { x: 3, y: 2 };

function shortenEnd(x1: number, y1: number, x2: number, y2: number, trim: number) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len <= trim) return { x: x1, y: y1, len };
  const ratio = (len - trim) / len;
  return {
    x: Number((x1 + dx * ratio).toFixed(1)),
    y: Number((y1 + dy * ratio).toFixed(1)),
    len,
  };
}

function fmtSigned(n: number) {
  return n < 0 ? `(${n})` : `${n}`;
}

function cleanZero(n: number) {
  return Math.abs(n) < 0.005 ? 0 : n;
}

export function VectorAddScaleLab() {
  const [mode, setMode] = useState<'add' | 'scale'>('add');
  const [vx, setVx] = useState(2);
  const [vy, setVy] = useState(-3);
  const [scalarInt, setScalarInt] = useState(15); // -20..25 -> -2.0..+2.5

  const uid = useId().replace(/:/g, '');
  const vxId = `add-vx-${uid}`;
  const vyId = `add-vy-${uid}`;
  const sId = `scale-c-${uid}`;
  const arrowUId = `arrow-u-${uid}`;
  const arrowVId = `arrow-v-${uid}`;
  const arrowSumId = `arrow-sum-${uid}`;
  const arrowRefId = `arrow-ref-${uid}`;
  const arrowScaleId = `arrow-scale-${uid}`;

  const c = cleanZero(scalarInt / 10);
  const sum = { x: U.x + vx, y: U.y + vy };
  const scaled = {
    x: cleanZero(Number((U.x * c).toFixed(1))),
    y: cleanZero(Number((U.y * c).toFixed(1))),
  };

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const uPx = { x: sx(U.x), y: sy(U.y) };
  const sumPx = { x: sx(sum.x), y: sy(sum.y) };
  const scaledPx = { x: sx(scaled.x), y: sy(scaled.y) };

  const uShaft = shortenEnd(CX, CY, uPx.x, uPx.y, 7.5);
  const vShaft = shortenEnd(uPx.x, uPx.y, sumPx.x, sumPx.y, 7.5);
  const sumShaft = shortenEnd(CX, CY, sumPx.x, sumPx.y, 7.5);
  const scaledShaft = shortenEnd(CX, CY, scaledPx.x, scaledPx.y, 7.5);

  // Position label for dashed orange v right on the outside of the v arrow
  const vMidX = (uPx.x + sumPx.x) / 2;
  const vMidY = (uPx.y + sumPx.y) / 2;
  const vLabelPos = (() => {
    const dx = sumPx.x - uPx.x;
    const dy = sumPx.y - uPx.y;
    const len = Math.hypot(dx, dy);
    if (len < 1) return { x: uPx.x + 12, y: uPx.y + 16, anchor: 'start' as const };
    let nx = -dy / len;
    let ny = dx / len;
    // Push label outward away from the origin so it stays clear of the triangle interior
    const toMidX = vMidX - CX;
    const toMidY = vMidY - CY;
    if (nx * toMidX + ny * toMidY < 0) {
      nx = -nx;
      ny = -ny;
    }
    const lx = vMidX + nx * 16;
    const ly = vMidY + ny * 16 + 4;
    const anchor = nx > 0.25 ? ('start' as const) : nx < -0.25 ? ('end' as const) : ('middle' as const);
    return { x: Number(lx.toFixed(1)), y: Number(ly.toFixed(1)), anchor };
  })();

  const scaleColor = c < 0 ? 'var(--color-domain-6)' : 'var(--color-accent)';
  const scaleTextColor = c < 0 ? 'var(--color-domain-6)' : 'var(--color-accent-text)';
  const baseLen = Math.hypot(U.x, U.y);
  const scaledLen = Math.hypot(scaled.x, scaled.y);

  const takeaway = (() => {
    if (mode === 'add') {
      if (vx === 0 && vy === 0) {
        return 'Your second trip v is [0, 0], so you stay right at the end of u = [3, 2]. Slide v East/West or North/South above to walk a second leg tip-to-tail.';
      }
      if (sum.x === 0 && sum.y === 0) {
        return 'Exact cancellation! Walking along u = [3, 2] and then walking the exact opposite trip v = [-3, -2] brings you right back to [0, 0]. Adding matching slots gives [3 + (-3), 2 + (-2)] = [0, 0].';
      }
      return `Add two trips tip-to-tail: start at [0, 0], walk along teal u = [3, 2], then follow dashed orange v = [${vx}, ${vy}]. You land at the green shortcut u + v = [${sum.x}, ${sum.y}], which matches adding slot-by-slot: [3 + ${fmtSigned(vx)}, 2 + ${fmtSigned(vy)}] = [${sum.x}, ${sum.y}].`;
    }
    if (c === 0) {
      return 'Multiplying by the scalar 0 shrinks every coordinate to [0, 0]. The arrow collapses to a single dot at the starting point with length 0.00.';
    }
    if (c < 0) {
      const sizeWord =
        Math.abs(c) > 1
          ? `stretches it to ${Math.abs(c).toFixed(1)}x its length`
          : Math.abs(c) < 1
            ? `shrinks it to ${Math.round(Math.abs(c) * 100)}% of its length`
            : 'keeps its exact same length';
      return `Negative scalar (${c.toFixed(1)})! The minus sign flips the arrow 180 degrees to point the exact opposite way, while ${Math.abs(c).toFixed(1)} ${sizeWord}. That flip is how Gradient Descent turns an uphill arrow into a smooth downhill step.`;
    }
    if (c === 1) {
      return 'Multiplying by 1.0 leaves arrow u = [3, 2] completely unchanged. Drag the slider higher to stretch it, between 0 and 1 to shrink it, or below 0 to flip it 180 degrees.';
    }
    if (c > 1) {
      return `Positive scalar (${c.toFixed(1)}) stretches arrow u to ${c.toFixed(1)}x its length (from ${baseLen.toFixed(2)} to ${scaledLen.toFixed(2)}) while pointing in the exact same direction.`;
    }
    return `Positive scalar (${c.toFixed(1)}) shrinks arrow u down to ${Math.round(c * 100)}% of its original length (from ${baseLen.toFixed(2)} to ${scaledLen.toFixed(2)}) without changing its direction.`;
  })();

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Add Two Trips or Stretch &amp; Flip
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose vector operation"
        >
          <button
            type="button"
            aria-pressed={mode === 'add'}
            onClick={() => setMode('add')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'add'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Add Two Trips (u + v)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'scale'}
            onClick={() => setMode('scale')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'scale'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Stretch or Flip (c · u)
          </button>
        </div>
      </div>

      {/* Live plain-English math strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2 text-xs sm:px-5">
        {mode === 'add' ? (
          <>
            <span className="text-[var(--color-text-muted)]">Add two trips tip-to-tail:</span>
            <span className="font-mono text-[var(--color-text)]">
              <span className="font-semibold text-[var(--color-domain-3)]">[3, 2]</span>
              {' + '}
              <span className="font-semibold text-[var(--color-domain-5)]">[{vx}, {vy}]</span>
              {' = '}
              <strong className="text-[var(--color-domain-4)]">[{sum.x}, {sum.y}]</strong>
            </span>
          </>
        ) : (
          <>
            <span className="text-[var(--color-text-muted)]">Stretch or flip with a plain number (scalar):</span>
            <span className="font-mono text-[var(--color-text)]">
              <strong style={{ color: scaleTextColor }}>{c.toFixed(1)}</strong>
              {' × [3, 2] = '}
              <strong style={{ color: scaleTextColor }}>[{scaled.x.toFixed(1)}, {scaled.y.toFixed(1)}]</strong>
            </span>
          </>
        )}
      </div>

      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={
            mode === 'add'
              ? `Tip-to-tail vector addition of u=[3, 2] and v=[${vx}, ${vy}] landing at u+v=[${sum.x}, ${sum.y}]`
              : `Scalar multiplication of u=[3, 2] by ${c.toFixed(1)} resulting in [${scaled.x.toFixed(1)}, ${scaled.y.toFixed(1)}]`
          }
        >
          <defs>
            <marker id={arrowUId} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill="var(--color-domain-3)" />
            </marker>
            <marker id={arrowVId} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill="var(--color-domain-5)" />
            </marker>
            <marker id={arrowSumId} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill="var(--color-domain-4)" />
            </marker>
            <marker id={arrowRefId} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.5 L 10.5 6 L 0 10.5 z" fill="var(--color-text-subtle)" />
            </marker>
            <marker id={arrowScaleId} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill={scaleColor} />
            </marker>
          </defs>

          {/* Subtle unit grid */}
          {[-10, -8, -6, -4, -2, 2, 4, 6, 8, 10].map((gx) => (
            <line key={`gx-${gx}`} x1={sx(gx)} x2={sx(gx)} y1={18} y2={H - 18} stroke="var(--color-border-subtle)" />
          ))}
          {[-4, -3, -2, -1, 1, 2, 3, 4, 5].map((gy) => (
            <line key={`gy-${gy}`} x1={40} x2={W - 40} y1={sy(gy)} y2={sy(gy)} stroke="var(--color-border-subtle)" />
          ))}
          <line x1={40} x2={W - 40} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.5" />
          <line x1={CX} x2={CX} y1={18} y2={H - 18} stroke="var(--color-border)" strokeWidth="1.5" />

          {mode === 'add' ? (
            <>
              {/* First trip u from origin */}
              <line
                x1={CX}
                y1={CY}
                x2={uShaft.x}
                y2={uShaft.y}
                stroke="var(--color-domain-3)"
                strokeWidth="3"
                strokeLinecap="butt"
                markerEnd={`url(#${arrowUId})`}
              />

              {/* Second trip v slid tip-to-tail starting at tip of u */}
              {vShaft.len >= 1 && (
                <line
                  x1={uPx.x}
                  y1={uPx.y}
                  x2={vShaft.len >= 12 ? vShaft.x : sumPx.x}
                  y2={vShaft.len >= 12 ? vShaft.y : sumPx.y}
                  stroke="var(--color-domain-5)"
                  strokeWidth="3"
                  strokeDasharray="6 3.5"
                  strokeLinecap="butt"
                  markerEnd={vShaft.len >= 12 ? `url(#${arrowVId})` : undefined}
                />
              )}

              {/* Combined shortcut u + v */}
              {sumShaft.len >= 1 ? (
                <line
                  x1={CX}
                  y1={CY}
                  x2={sumShaft.len >= 12 ? sumShaft.x : sumPx.x}
                  y2={sumShaft.len >= 12 ? sumShaft.y : sumPx.y}
                  stroke="var(--color-domain-4)"
                  strokeWidth="3.6"
                  strokeLinecap="butt"
                  markerEnd={sumShaft.len >= 12 ? `url(#${arrowSumId})` : undefined}
                />
              ) : (
                <circle cx={CX} cy={CY} r={7} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="2" />
              )}

              {/* Direct labels on u, v, and u + v */}
              <text
                x={(CX + uPx.x) / 2 - 10}
                y={(CY + uPx.y) / 2 - 12}
                textAnchor="end"
                fontSize="11.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-3)"
              >
                u = [3, 2]
              </text>

              <text
                x={vLabelPos.x}
                y={vLabelPos.y}
                textAnchor={vLabelPos.anchor}
                fontSize="11.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-5)"
              >
                v = [{vx}, {vy}]
              </text>

              <text
                x={sum.x >= 0 ? sumPx.x + 12 : sumPx.x - 12}
                y={sum.y >= 4 ? sumPx.y + 14 : sumPx.y + 4}
                textAnchor={sum.x >= 0 ? 'start' : 'end'}
                fontSize="12"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                {sum.x === 0 && sum.y === 0 ? 'u + v = [0, 0]' : `u + v = [${sum.x}, ${sum.y}]`}
              </text>
            </>
          ) : (
            <>
              {/* Original reference arrow u */}
              <line
                x1={CX}
                y1={CY}
                x2={uShaft.x}
                y2={uShaft.y}
                stroke="var(--color-text-subtle)"
                strokeWidth="2.4"
                strokeDasharray="5 3"
                strokeLinecap="butt"
                opacity={0.75}
                markerEnd={`url(#${arrowRefId})`}
              />
              <text
                x={uPx.x + 10}
                y={uPx.y - 10}
                fontSize="11"
                fontWeight="600"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                Original u = [3, 2]
              </text>

              {/* Scaled arrow c * u */}
              {c !== 0 ? (
                <line
                  x1={CX}
                  y1={CY}
                  x2={scaledShaft.len >= 12 ? scaledShaft.x : scaledPx.x}
                  y2={scaledShaft.len >= 12 ? scaledShaft.y : scaledPx.y}
                  stroke={scaleColor}
                  strokeWidth="3.6"
                  strokeLinecap="butt"
                  markerEnd={scaledShaft.len >= 12 ? `url(#${arrowScaleId})` : undefined}
                />
              ) : (
                <circle cx={CX} cy={CY} r={7} fill={scaleColor} stroke="var(--color-bg)" strokeWidth="2" />
              )}

              <text
                x={scaled.x >= 0 ? scaledPx.x + 12 : scaledPx.x - 12}
                y={scaled.y >= 4 ? scaledPx.y + 15 : scaled.y <= -3 ? scaledPx.y - 10 : scaledPx.y + 16}
                textAnchor={scaled.x >= 0 ? 'start' : 'end'}
                fontSize="12"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill={scaleTextColor}
              >
                {c.toFixed(1)} · u = [{scaled.x.toFixed(1)}, {scaled.y.toFixed(1)}]
              </text>
            </>
          )}

          {/* Origin dot */}
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" />
        </svg>

        <div className="mt-2 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 text-[11px] font-medium">
          {mode === 'add' ? (
            <>
              <span className="inline-flex items-center gap-1.5 text-[var(--color-domain-3)]">
                <span className="inline-block h-0.5 w-4 bg-[var(--color-domain-3)]" aria-hidden="true" />
                First trip u = [3, 2]
              </span>
              <span className="inline-flex items-center gap-1.5 text-[var(--color-domain-5)]">
                <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-5)]" aria-hidden="true" />
                Second trip v = [{vx}, {vy}]
              </span>
              <span className="inline-flex items-center gap-1.5 text-[var(--color-domain-4)]">
                <span className="inline-block h-0.5 w-4 bg-[var(--color-domain-4)]" aria-hidden="true" />
                Shortcut u + v = [{sum.x}, {sum.y}]
              </span>
            </>
          ) : (
            <>
              <span className="font-semibold" style={{ color: scaleTextColor }}>
                {c < 0
                  ? 'Negative scalar: flipped 180 degrees!'
                  : c === 0
                    ? 'Zero scalar: collapsed to [0, 0]'
                    : c > 1
                      ? `Stretched ${c.toFixed(1)}x longer in the same direction`
                      : c < 1
                        ? `Shrunk to ${Math.round(c * 100)}% length in the same direction`
                        : 'Original size (1.0x)'}
              </span>
              <span className="font-mono text-[var(--color-text-muted)]">
                Length: {baseLen.toFixed(2)} to {scaledLen.toFixed(2)}
              </span>
            </>
          )}
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        {mode === 'add' ? (
          <div>
            <div className="mb-3 flex flex-wrap items-center gap-1.5" role="group" aria-label="Quick second trip presets">
              <span className="mr-1 text-xs text-[var(--color-text-subtle)]">Try a trip v:</span>
              {[
                { label: 'Story trip [2, -3]', x: 2, y: -3 },
                { label: 'Same way [3, 2]', x: 3, y: 2 },
                { label: 'Cancel back to [0, 0]', x: -3, y: -2 },
              ].map((p) => {
                const active = vx === p.x && vy === p.y;
                return (
                  <button
                    key={p.label}
                    type="button"
                    aria-pressed={active}
                    onClick={() => {
                      setVx(p.x);
                      setVy(p.y);
                    }}
                    className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {p.label}
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
              <div>
                <div className="mb-1 flex justify-between">
                  <label htmlFor={vxId} className="font-medium text-[var(--color-text)]">
                    Move second trip v East/West
                  </label>
                  <span className="font-mono font-semibold text-[var(--color-domain-5)]">{vx}</span>
                </div>
                <input
                  id={vxId}
                  type="range"
                  min={-5}
                  max={4}
                  step={1}
                  value={vx}
                  onChange={(e) => setVx(Number(e.target.value))}
                  className="w-full accent-[var(--color-accent)]"
                />
              </div>
              <div>
                <div className="mb-1 flex justify-between">
                  <label htmlFor={vyId} className="font-medium text-[var(--color-text)]">
                    Move second trip v North/South
                  </label>
                  <span className="font-mono font-semibold text-[var(--color-domain-5)]">{vy}</span>
                </div>
                <input
                  id={vyId}
                  type="range"
                  min={-4}
                  max={3}
                  step={1}
                  value={vy}
                  onChange={(e) => setVy(Number(e.target.value))}
                  className="w-full accent-[var(--color-accent)]"
                />
              </div>
            </div>
          </div>
        ) : (
          <div>
            <div className="mb-3 flex flex-wrap items-center gap-1.5" role="group" aria-label="Quick scalar presets">
              <span className="mr-1 text-xs text-[var(--color-text-subtle)]">Quick scalars:</span>
              {[
                { label: 'Flip (-1.0)', val: -10 },
                { label: 'Downhill step (-0.5)', val: -5 },
                { label: 'Zero (0.0)', val: 0 },
                { label: 'Half (0.5)', val: 5 },
                { label: 'Double (2.0)', val: 20 },
              ].map((p) => {
                const active = scalarInt === p.val;
                return (
                  <button
                    key={p.label}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setScalarInt(p.val)}
                    className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {p.label}
                  </button>
                );
              })}
            </div>

            <div className="mb-1 flex justify-between text-xs">
              <label htmlFor={sId} className="font-medium text-[var(--color-text)]">
                Plain number multiplier (scalar c)
              </label>
              <span className="font-mono font-semibold" style={{ color: scaleTextColor }}>
                c = {c.toFixed(1)}
              </span>
            </div>
            <input
              id={sId}
              type="range"
              min={-20}
              max={25}
              step={1}
              value={scalarInt}
              onChange={(e) => setScalarInt(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        )}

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
