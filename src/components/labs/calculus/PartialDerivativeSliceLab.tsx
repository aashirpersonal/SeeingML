import { useId, useState } from 'react';

const W = 680;
const H = 240;

// Loss surface: L(w1, w2) = 0.5*w1^2 + 1.5*w2^2
// Partial wrt w1 = w1 ; Partial wrt w2 = 3*w2
const lossFn = (w1: number, w2: number) => 0.5 * w1 * w1 + 1.5 * w2 * w2;

export function PartialDerivativeSliceLab() {
  const [sliceAxis, setSliceAxis] = useState<'w1' | 'w2'>('w1');
  const [w1Int, setW1Int] = useState(10); // 1.0
  const [w2Int, setW2Int] = useState(10); // 1.0
  const w1Id = useId();
  const w2Id = useId();

  const w1 = w1Int / 10;
  const w2 = w2Int / 10;
  const curLoss = lossFn(w1, w2);
  const dw1 = w1;
  const dw2 = 3 * w2;

  // Left pane: 2D contour map (x in [20..300], center at 160, 125)
  const LCX = 160;
  const LCY = 128;
  const LSCALE = 44;
  const lsx = (x: number) => Number((LCX + x * LSCALE).toFixed(1));
  const lsy = (y: number) => Number((LCY - y * LSCALE).toFixed(1));

  // Right pane: 1D side-profile parabola (x in [360..650], y in [34..206])
  const rx = (v: number) => Number((376 + ((v + 2.2) / 4.4) * 268).toFixed(1));
  const ry = (lv: number) => Number((206 - (Math.min(lv, 9.5) / 9.5) * 164).toFixed(1));

  const slicePts = Array.from({ length: 45 }, (_, i) => {
    const v = -2.2 + (i / 44) * 4.4;
    const lv = sliceAxis === 'w1' ? lossFn(v, w2) : lossFn(w1, v);
    return `${rx(v)},${ry(lv)}`;
  }).join(' ');

  const activeVar = sliceAxis === 'w1' ? w1 : w2;
  const activeSlope = sliceAxis === 'w1' ? dw1 : dw2;
  const activeColor = sliceAxis === 'w1' ? '#4aadbd' : '#d97757';

  const tL = { v: activeVar - 0.6, lv: curLoss + activeSlope * -0.6 };
  const tR = { v: activeVar + 0.6, lv: curLoss + activeSlope * 0.6 };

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
            onClick={() => setSliceAxis('w1')}
            className={`rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              sliceAxis === 'w1'
                ? 'border-[#4aadbd] bg-[#4aadbd]/15 text-[#4aadbd]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Slice East-West (∂L/∂w₁, Freeze w₂ = {w2.toFixed(1)})
          </button>
          <button
            type="button"
            onClick={() => setSliceAxis('w2')}
            className={`rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              sliceAxis === 'w2'
                ? 'border-[#d97757] bg-[#d97757]/15 text-[#d97757]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            Slice North-South (∂L/∂w₂, Freeze w₁ = {w1.toFixed(1)})
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`2D contour map and 1D cross-section slice along ${sliceAxis} showing partial derivative ${activeSlope.toFixed(2)}`}
        >
          {/* Divider */}
          <line x1={332} x2={332} y1={14} y2={H - 14} stroke="var(--color-border-subtle)" strokeDasharray="4 4" />

          {/* LEFT PANE: 2D Top-Down Contour Map */}
          <text x={20} y={24} fontSize="10.5" fontWeight="700" fill="var(--color-text)">
            Top-Down Map: L = 0.5w₁² + 1.5w₂²
          </text>
          {[0.6, 1.8, 3.6, 6.0].map((lvl) => (
            <ellipse
              key={`c-${lvl}`}
              cx={LCX}
              cy={LCY}
              rx={Number((Math.sqrt(lvl / 0.5) * LSCALE).toFixed(1))}
              ry={Number((Math.sqrt(lvl / 1.5) * LSCALE).toFixed(1))}
              fill="none"
              stroke="var(--color-border)"
              strokeWidth="1.2"
            />
          ))}
          <line x1={30} x2={290} y1={LCY} y2={LCY} stroke="var(--color-border-subtle)" />
          <line x1={LCX} x2={LCX} y1={34} y2={220} stroke="var(--color-border-subtle)" />

          {/* Active laser slice line */}
          {sliceAxis === 'w1' ? (
            <line x1={36} x2={284} y1={lsy(w2)} y2={lsy(w2)} stroke="#4aadbd" strokeWidth="2.5" strokeDasharray="5 3" />
          ) : (
            <line x1={lsx(w1)} x2={lsx(w1)} y1={36} y2={218} stroke="#d97757" strokeWidth="2.5" strokeDasharray="5 3" />
          )}

          {/* Current point on map */}
          <circle cx={lsx(w1)} cy={lsy(w2)} r={6} fill={activeColor} stroke="var(--color-bg)" strokeWidth="2" />

          {/* RIGHT PANE: 1D Cross-Section Slice */}
          <text x={356} y={24} fontSize="10.5" fontWeight="700" fill={activeColor}>
            1D Side Slice ({sliceAxis === 'w1' ? `vary w₁, w₂=${w2.toFixed(1)}` : `vary w₂, w₁=${w1.toFixed(1)}`})
          </text>
          <line x1={360} x2={656} y1={206} y2={206} stroke="var(--color-border)" strokeWidth="1.2" />
          <polyline points={slicePts} fill="none" stroke="var(--color-text)" strokeWidth="2.3" strokeOpacity={0.85} />
          <line x1={rx(tL.v)} y1={ry(tL.lv)} x2={rx(tR.v)} y2={ry(tR.lv)} stroke={activeColor} strokeWidth="3" strokeLinecap="round" />
          <circle cx={rx(activeVar)} cy={ry(curLoss)} r={6} fill={activeColor} stroke="var(--color-bg)" strokeWidth="2" />

          <text x={356} y={226} fontSize="10.5" fontWeight="600" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
            Slope along slice = {activeSlope.toFixed(2)} (Loss = {curLoss.toFixed(2)})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w1Id} className="font-medium text-[var(--color-text)]">Weight w₁ (Gentle Axis)</label>
              <span className="font-mono text-[#4aadbd]">{w1.toFixed(1)}</span>
            </div>
            <input id={w1Id} type="range" min={-20} max={20} step={5} value={w1Int} onChange={(e) => setW1Int(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w2Id} className="font-medium text-[var(--color-text)]">Weight w₂ (3× Steeper Axis)</label>
              <span className="font-mono text-[#d97757]">{w2.toFixed(1)}</span>
            </div>
            <input id={w2Id} type="range" min={-20} max={20} step={5} value={w2Int} onChange={(e) => setW2Int(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          A partial derivative is zero mystery: freeze every knob except one, slice straight through the mountain, and measure an ordinary 1D slope! Here, <strong>∂L/∂w₂ = {dw2.toFixed(2)}</strong> is 3× steeper than <strong>∂L/∂w₁ = {dw1.toFixed(2)}</strong> at equal distance from zero.
        </p>
      </div>
    </div>
  );
}
