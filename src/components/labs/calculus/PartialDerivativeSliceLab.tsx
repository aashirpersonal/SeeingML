import { useId, useState } from 'react';

const W = 680;
const H = 264;

// Loss surface: L(w1, w2) = 0.5*w1^2 + 1.5*w2^2
// Partial wrt w1 = w1 ; Partial wrt w2 = 3*w2
const lossFn = (w1: number, w2: number) => 0.5 * w1 * w1 + 1.5 * w2 * w2;

const CONTOURS = [
  { lvl: 5.4, fill: 'var(--color-domain-6)', opacity: 0.07 },
  { lvl: 3.2, fill: 'var(--color-domain-5)', opacity: 0.07 },
  { lvl: 1.5, fill: 'var(--color-domain-3)', opacity: 0.07 },
  { lvl: 0.5, fill: 'var(--color-domain-4)', opacity: 0.14 },
] as const;

export function PartialDerivativeSliceLab() {
  const [sliceAxis, setSliceAxis] = useState<'w1' | 'w2'>('w1');
  const [w1Int, setW1Int] = useState(10); // 1.0
  const [w2Int, setW2Int] = useState(10); // 1.0
  const w1Id = useId();
  const w2Id = useId();
  const rightClipId = useId();

  const w1 = w1Int / 10;
  const w2 = w2Int / 10;
  const curLoss = lossFn(w1, w2);
  const dw1 = w1;
  const dw2 = 3 * w2;

  // Left pane: 2D contour map (center at 166, 134)
  const LCX = 166;
  const LCY = 134;
  const LSCALE = 40;
  const lsx = (x: number) => Number((LCX + x * LSCALE).toFixed(1));
  const lsy = (y: number) => Number((LCY - y * LSCALE).toFixed(1));

  // Right pane: 1D side-profile parabola (x in [382..650], y in [44..212])
  const rx = (v: number) => Number((382 + ((v + 2.2) / 4.4) * 268).toFixed(1));
  const ry = (lv: number) => Number((212 - (Math.min(lv, 10.5) / 10.5) * 168).toFixed(1));

  const slicePts = Array.from({ length: 45 }, (_, i) => {
    const v = -2.2 + (i / 44) * 4.4;
    const lv = sliceAxis === 'w1' ? lossFn(v, w2) : lossFn(w1, v);
    return `${rx(v)},${ry(lv)}`;
  }).join(' ');

  const activeVar = sliceAxis === 'w1' ? w1 : w2;
  const activeSlope = sliceAxis === 'w1' ? dw1 : dw2;
  const activeColor = sliceAxis === 'w1' ? 'var(--color-domain-3)' : 'var(--color-domain-6)';

  const tL = { v: activeVar - 0.55, lv: curLoss + activeSlope * -0.55 };
  const tR = { v: activeVar + 0.55, lv: curLoss + activeSlope * 0.55 };

  // Safe, honest takeaway logic (guards against 0 and near-0 slopes!)
  const absDw1 = Math.abs(dw1);
  const absDw2 = Math.abs(dw2);
  const bothFlat = absDw1 < 0.01 && absDw2 < 0.01;
  const w1Flat = absDw1 < 0.01;
  const w2Flat = absDw2 < 0.01;

  const renderTakeaway = () => {
    if (bothFlat) {
      return (
        <>
          <strong>Right at the valley floor (0.0, 0.0)!</strong> Both partial slopes are completely flat (<strong>∂L/∂w₁ = 0.00</strong> and <strong>∂L/∂w₂ = 0.00</strong>), so nudging either knob barely changes the error. Drag <strong>w₁</strong> or <strong>w₂</strong> away from zero to see the walls tilt!
        </>
      );
    }

    if (sliceAxis === 'w2' && w2Flat) {
      return (
        <>
          Right now the slope along <strong>w₂</strong> is completely flat (<strong>∂L/∂w₂ = 0.00</strong>), so nudging <strong>w₂</strong> barely changes the error. Switch to <strong>Slice East-West</strong> (<strong>∂L/∂w₁ = {dw1.toFixed(2)}</strong>) or slide <strong>w₂</strong> away from 0.0 to feel how steep the North-South wall gets!
        </>
      );
    }

    if (sliceAxis === 'w1' && w1Flat) {
      return (
        <>
          Right now the slope along <strong>w₁</strong> is completely flat (<strong>∂L/∂w₁ = 0.00</strong>), so nudging <strong>w₁</strong> barely changes the error. Switch to <strong>Slice North-South</strong> (<strong>∂L/∂w₂ = {dw2.toFixed(2)}</strong>) to see the steeper wall along <strong>w₂</strong>!
        </>
      );
    }

    if (w2Flat) {
      return (
        <>
          Freezing <strong>w₂ = 0.0</strong> cuts a clean 1D slice along <strong>w₁</strong> with slope <strong>∂L/∂w₁ = {dw1.toFixed(2)}</strong>. Because <strong>w₂</strong> sits right in its center trough (<strong>∂L/∂w₂ = 0.00</strong>), only nudging <strong>w₁</strong> changes the error from here.
        </>
      );
    }

    if (w1Flat) {
      return (
        <>
          Freezing <strong>w₁ = 0.0</strong> cuts a clean 1D slice along <strong>w₂</strong> with slope <strong>∂L/∂w₂ = {dw2.toFixed(2)}</strong>. Because <strong>w₁</strong> sits right in its center trough (<strong>∂L/∂w₁ = 0.00</strong>), nudging <strong>w₂</strong> changes the error fastest from here.
        </>
      );
    }

    if (Math.abs(absDw2 - absDw1) < 0.05) {
      return (
        <>
          Freezing <strong>{sliceAxis === 'w1' ? `w₂ = ${w2.toFixed(1)}` : `w₁ = ${w1.toFixed(1)}`}</strong> turns the 2D mountain into an ordinary 1D curve. At this spot, both slopes have equal steepness (<strong>|∂L/∂w₁| = {absDw1.toFixed(2)}</strong> and <strong>|∂L/∂w₂| = {absDw2.toFixed(2)}</strong>).
        </>
      );
    }

    if (absDw2 > absDw1) {
      const ratio = (absDw2 / absDw1).toFixed(1);
      return (
        <>
          Freezing <strong>{sliceAxis === 'w1' ? `w₂ = ${w2.toFixed(1)}` : `w₁ = ${w1.toFixed(1)}`}</strong> turns the 2D mountain into an ordinary 1D curve. Right here, the North-South slope (<strong>∂L/∂w₂ = {dw2.toFixed(2)}</strong>) is <strong>{ratio}× steeper</strong> than the East-West slope (<strong>∂L/∂w₁ = {dw1.toFixed(2)}</strong>).
        </>
      );
    }

    const ratio = (absDw1 / absDw2).toFixed(1);
    return (
      <>
        Freezing <strong>{sliceAxis === 'w1' ? `w₂ = ${w2.toFixed(1)}` : `w₁ = ${w1.toFixed(1)}`}</strong> turns the 2D mountain into an ordinary 1D curve. Because <strong>w₁ = {w1.toFixed(1)}</strong> is much farther from zero than <strong>w₂ = {w2.toFixed(1)}</strong>, the East-West slope (<strong>∂L/∂w₁ = {dw1.toFixed(2)}</strong>) is currently <strong>{ratio}× steeper</strong> than <strong>∂L/∂w₂ = {dw2.toFixed(2)}</strong>.
      </>
    );
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Partial Derivatives = Freeze Every Knob Except One
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          {sliceAxis === 'w1' ? '∂L/∂w₁' : '∂L/∂w₂'} ={' '}
          <strong style={{ color: activeColor }}>{activeSlope.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2">
          <button
            type="button"
            aria-pressed={sliceAxis === 'w1'}
            onClick={() => setSliceAxis('w1')}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              sliceAxis === 'w1'
                ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)]/15 text-[var(--color-domain-3)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Slice East-West (∂L/∂w₁, Freeze w₂ = {w2.toFixed(1)})
          </button>
          <button
            type="button"
            aria-pressed={sliceAxis === 'w2'}
            onClick={() => setSliceAxis('w2')}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              sliceAxis === 'w2'
                ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Slice North-South (∂L/∂w₂, Freeze w₁ = {w1.toFixed(1)})
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`2D elevation contour map over weights w1 and w2 with 1D cross-section slice along ${sliceAxis}, showing partial slope ${activeSlope.toFixed(2)}`}
        >
          <defs>
            <clipPath id={rightClipId}>
              <rect x={378} y={38} width={276} height={176} />
            </clipPath>
          </defs>

          {/* Divider */}
          <line x1={336} x2={336} y1={14} y2={H - 14} stroke="var(--color-border-subtle)" strokeDasharray="4 4" />

          {/* LEFT PANE: 2D Top-Down Contour Map */}
          <text x={18} y={24} fontSize="10.5" fontWeight="700" fill="var(--color-text)">
            Top-Down Elevation Map (Low Center, High Rim)
          </text>

          {/* Layered elevation rings */}
          {CONTOURS.map((c) => (
            <ellipse
              key={`c-${c.lvl}`}
              cx={LCX}
              cy={LCY}
              rx={Number((Math.sqrt(c.lvl / 0.5) * LSCALE).toFixed(1))}
              ry={Number((Math.sqrt(c.lvl / 1.5) * LSCALE).toFixed(1))}
              fill={c.fill}
              fillOpacity={c.opacity}
              stroke="var(--color-border)"
              strokeWidth="1.2"
            />
          ))}

          {/* Axes with explicit w1 and w2 labels */}
          <line x1={26} x2={302} y1={LCY} y2={LCY} stroke="var(--color-border)" strokeWidth="1" />
          <line x1={LCX} x2={LCX} y1={42} y2={224} stroke="var(--color-border)" strokeWidth="1" />
          <text x={306} y={LCY + 4} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-3)">
            w₁
          </text>
          <text x={LCX + 7} y={48} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
            w₂
          </text>

          {/* Explicit Low / High elevation cues */}
          <circle cx={LCX} cy={LCY} r={3} fill="var(--color-domain-4)" />
          <text x={LCX + 6} y={LCY + 13} fontSize="9.5" fontWeight="700" fill="var(--color-domain-4)">
            Low
          </text>
          <text x={274} y={64} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-6)">
            High
          </text>
          <text x={166} y={248} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            Center = Low error · Outer rings = High error
          </text>

          {/* Active laser slice line */}
          {sliceAxis === 'w1' ? (
            <line
              x1={32}
              x2={298}
              y1={lsy(w2)}
              y2={lsy(w2)}
              stroke="var(--color-domain-3)"
              strokeWidth="2.5"
              strokeDasharray="5 3"
            />
          ) : (
            <line
              x1={lsx(w1)}
              x2={lsx(w1)}
              y1={46}
              y2={220}
              stroke="var(--color-domain-6)"
              strokeWidth="2.5"
              strokeDasharray="5 3"
            />
          )}

          {/* Current point on map */}
          <circle cx={lsx(w1)} cy={lsy(w2)} r={6} fill={activeColor} stroke="var(--color-bg)" strokeWidth="2" />

          {/* RIGHT PANE: 1D Cross-Section Slice */}
          <text x={356} y={24} fontSize="10.5" fontWeight="700" fill={activeColor}>
            1D Side Slice ({sliceAxis === 'w1' ? `vary w₁, freeze w₂ = ${w2.toFixed(1)}` : `vary w₂, freeze w₁ = ${w1.toFixed(1)}`})
          </text>

          {/* Right pane axes */}
          <line x1={380} x2={654} y1={212} y2={212} stroke="var(--color-border)" strokeWidth="1.2" />
          <line x1={380} x2={380} y1={42} y2={212} stroke="var(--color-border)" strokeWidth="1.2" />
          <text
            x={364}
            y={128}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform="rotate(-90 364 128)"
          >
            Error L
          </text>
          <text x={516} y={228} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-muted)">
            {sliceAxis === 'w1' ? 'Weight w₁ (sliding East-West)' : 'Weight w₂ (sliding North-South)'}
          </text>

          <g clipPath={`url(#${rightClipId})`}>
            <polyline points={slicePts} fill="none" stroke="var(--color-text)" strokeWidth="2.3" strokeOpacity={0.85} />
            <line
              x1={rx(tL.v)}
              y1={ry(tL.lv)}
              x2={rx(tR.v)}
              y2={ry(tR.lv)}
              stroke={activeColor}
              strokeWidth="3"
              strokeLinecap="round"
            />
          </g>
          <circle cx={rx(activeVar)} cy={ry(curLoss)} r={6} fill={activeColor} stroke="var(--color-bg)" strokeWidth="2" />

          <text x={516} y={248} textAnchor="middle" fontSize="10" fontWeight="600" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
            Slice slope = {activeSlope.toFixed(2)} · Current Error = {curLoss.toFixed(2)}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w1Id} className="font-medium text-[var(--color-text)]">
                Weight w₁ (Gentle East-West Axis)
              </label>
              <span className="font-mono text-[var(--color-domain-3)]">w₁ = {w1.toFixed(1)}</span>
            </div>
            <input
              id={w1Id}
              type="range"
              min={-20}
              max={20}
              step={5}
              value={w1Int}
              onChange={(e) => setW1Int(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w2Id} className="font-medium text-[var(--color-text)]">
                Weight w₂ (Steeper North-South Axis)
              </label>
              <span className="font-mono text-[var(--color-domain-6)]">w₂ = {w2.toFixed(1)}</span>
            </div>
            <input
              id={w2Id}
              type="range"
              min={-20}
              max={20}
              step={5}
              value={w2Int}
              onChange={(e) => setW2Int(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {renderTakeaway()}
        </div>
      </div>
    </div>
  );
}
