import { useState } from 'react';

const TARGET = { name: 'You', age: 28, salary: 52000 };
const CAND_B = { name: 'Candidate B', age: 62, salary: 52400 }; // 34 yrs older, £400 diff
const CAND_C = { name: 'Candidate C', age: 29, salary: 58000 }; // 1 yr older, £6k diff

// Population mean and typical spread (standard deviation)
const AGE_MEAN = 42;
const AGE_SD = 12;
const SAL_MEAN = 55000;
const SAL_SD = 18000;

const W = 680;
const H = 274;

export function WhyScaleMattersLab() {
  const [scaled, setScaled] = useState(false);

  const distRaw = (p: { age: number; salary: number }) =>
    Math.hypot(p.age - TARGET.age, p.salary - TARGET.salary);

  const distScaled = (p: { age: number; salary: number }) =>
    Math.hypot((p.age - TARGET.age) / AGE_SD, (p.salary - TARGET.salary) / SAL_SD);

  const dB = scaled ? distScaled(CAND_B) : distRaw(CAND_B);
  const dC = scaled ? distScaled(CAND_C) : distRaw(CAND_C);
  const winner = dB < dC ? 'B' : 'C';

  // Plot frame geometry genuinely morphs between modes:
  // Unscaled: wide horizontal ribbon (Salary £50k to £60k stretched wide, Age 20 to 70 squashed flat)
  // Scaled: fair 1:1 square box (1 standard deviation = 55.6 px on BOTH axes)
  const box = scaled
    ? { x: 240, y: 26, w: 200, h: 200 }
    : { x: 122, y: 114, w: 438, h: 38 };

  const mapPoint = (p: { age: number; salary: number }) => {
    if (!scaled) {
      const px = box.x + ((p.salary - 50000) / 10000) * box.w;
      const py = box.y + box.h - ((p.age - 20) / 50) * box.h;
      return { x: Number(px.toFixed(1)), y: Number(py.toFixed(1)) };
    }
    const zSal = (p.salary - SAL_MEAN) / SAL_SD;
    const zAge = (p.age - AGE_MEAN) / AGE_SD;
    // Both axes span [-1.6, +2.0] (width 3.6 SD) for an exact 1:1 visual aspect ratio
    const px = box.x + ((zSal + 1.6) / 3.6) * box.w;
    const py = box.y + box.h - ((zAge + 1.6) / 3.6) * box.h;
    return { x: Number(px.toFixed(1)), y: Number(py.toFixed(1)) };
  };

  const pYou = mapPoint(TARGET);
  const pB = mapPoint(CAND_B);
  const pC = mapPoint(CAND_C);

  const pxDistB = Math.hypot(pB.x - pYou.x, pB.y - pYou.y);
  const pxDistC = Math.hypot(pC.x - pYou.x, pC.y - pYou.y);
  const searchRadius = Number(Math.min(pxDistB, pxDistC).toFixed(1));

  const reaction = scaled
    ? `Now Age and Salary share a fair 1:1 box! Candidate C (29 yrs, £58k) snaps right next to you at just ${dC.toFixed(2)} units away, easily beating 62-year-old Candidate B (${dB.toFixed(2)} units). Scaling restored common sense!`
    : `Without scaling, pounds stretch the Salary axis so wide that Age gets squashed nearly flat! Straight-line distance claims 62-year-old Candidate B (distance ${Math.round(dB).toLocaleString()}) is 15x closer to you than 29-year-old Candidate C (distance ${Math.round(dC).toLocaleString()}). Click "Scaled (Fair Units)" to fix the geometry!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: scaled ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Why Unscaled Pounds Bully Years in Distance Models
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Toggle raw versus scaled features"
        >
          <button
            type="button"
            aria-pressed={!scaled}
            onClick={() => setScaled(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !scaled
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Unscaled (Raw £ &amp; Years)
          </button>
          <button
            type="button"
            aria-pressed={scaled}
            onClick={() => setScaled(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scaled
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Scaled (Fair Units)
          </button>
        </div>
      </div>

      {/* Guided prompt */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)]/60 px-5 py-2 text-xs text-[var(--color-text-muted)]">
        {scaled
          ? 'Both clues now share equal visual footing (1:1 square). Toggle back anytime to see the unscaled distortion.'
          : 'Step 1: Notice how raw pounds squash Age into a thin strip so B sits inside your search circle. Step 2: Click "Scaled (Fair Units)".'}
      </div>

      {/* SVG Map */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Customer age versus salary geometry before and after feature scaling"
        >
          {/* Plot coordinate frame (morphs from flat ribbon to 1:1 square!) */}
          <rect
            x={box.x}
            y={box.y}
            width={box.w}
            height={box.h}
            rx={6}
            fill="var(--color-bg)"
            stroke="var(--color-border)"
            strokeWidth="1.5"
            className="transition-all duration-300"
          />

          {/* Subtle inner gridlines */}
          {scaled ? (
            <>
              {[-1, 0, 1].map((z) => {
                const gx = Number((box.x + ((z + 1.6) / 3.6) * box.w).toFixed(1));
                const gy = Number((box.y + box.h - ((z + 1.6) / 3.6) * box.h).toFixed(1));
                return (
                  <g key={z}>
                    <line
                      x1={gx}
                      y1={box.y}
                      x2={gx}
                      y2={box.y + box.h}
                      stroke="var(--color-border-subtle)"
                      strokeDasharray={z === 0 ? undefined : '3 3'}
                    />
                    <line
                      x1={box.x}
                      y1={gy}
                      x2={box.x + box.w}
                      y2={gy}
                      stroke="var(--color-border-subtle)"
                      strokeDasharray={z === 0 ? undefined : '3 3'}
                    />
                    <text
                      x={gx}
                      y={box.y + box.h + 16}
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="var(--font-mono)"
                      fill="var(--color-text-subtle)"
                    >
                      {z > 0 ? `+${z}` : z}
                    </text>
                  </g>
                );
              })}
              <text
                x={box.x - 14}
                y={box.y + box.h / 2 - 4}
                textAnchor="end"
                fontSize="10.5"
                fontWeight="600"
                fill="var(--color-text-muted)"
              >
                Scaled Age
              </text>
              <text
                x={box.x - 14}
                y={box.y + box.h / 2 + 10}
                textAnchor="end"
                fontSize="9.5"
                fill="var(--color-text-subtle)"
              >
                (equal 1:1 scale)
              </text>
              <text
                x={box.x + box.w / 2}
                y={H - 10}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="600"
                fill="var(--color-text-muted)"
              >
                Scaled Salary (standard deviations, 1:1 with Age)
              </text>
            </>
          ) : (
            <>
              {[50000, 55000, 60000].map((sal) => {
                const gx = Number((box.x + ((sal - 50000) / 10000) * box.w).toFixed(1));
                return (
                  <g key={sal}>
                    <line
                      x1={gx}
                      y1={box.y}
                      x2={gx}
                      y2={box.y + box.h}
                      stroke="var(--color-border-subtle)"
                      strokeDasharray="3 3"
                    />
                    <text
                      x={gx}
                      y={box.y + box.h + 16}
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="var(--font-mono)"
                      fill="var(--color-text-subtle)"
                    >
                      £{sal / 1000}k
                    </text>
                  </g>
                );
              })}
              <text
                x={box.x - 12}
                y={box.y + 15}
                textAnchor="end"
                fontSize="10.5"
                fontWeight="600"
                fill="var(--color-domain-6)"
              >
                Age (20 to 70)
              </text>
              <text
                x={box.x - 12}
                y={box.y + 29}
                textAnchor="end"
                fontSize="9.5"
                fill="var(--color-text-subtle)"
              >
                squashed flat!
              </text>
              <text
                x={box.x + box.w / 2}
                y={H - 10}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="600"
                fill="var(--color-text-muted)"
              >
                Raw Annual Salary (£) stretches 200x wider than Age (Years)
              </text>
            </>
          )}

          {/* Nearest-neighbor search circle around You */}
          <circle
            cx={pYou.x}
            cy={pYou.y}
            r={searchRadius}
            fill={winner === 'C' ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
            fillOpacity={0.12}
            stroke={winner === 'C' ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
            strokeWidth="1.5"
            strokeDasharray="4 3"
            className="transition-all duration-300"
          />

          {/* Straight-line distance connectors from You to B and C */}
          <line
            x1={pYou.x}
            y1={pYou.y}
            x2={pB.x}
            y2={pB.y}
            stroke={winner === 'B' ? 'var(--color-domain-6)' : 'var(--color-border)'}
            strokeWidth={winner === 'B' ? 2.8 : 1.5}
            strokeDasharray={winner === 'B' ? undefined : '5 4'}
          />
          <line
            x1={pYou.x}
            y1={pYou.y}
            x2={pC.x}
            y2={pC.y}
            stroke={winner === 'C' ? 'var(--color-domain-4)' : 'var(--color-border)'}
            strokeWidth={winner === 'C' ? 2.8 : 1.5}
            strokeDasharray={winner === 'C' ? undefined : '5 4'}
          />

          {/* Customer dots */}
          <circle
            cx={pYou.x}
            cy={pYou.y}
            r={7.5}
            fill="var(--color-accent)"
            stroke="var(--color-bg)"
            strokeWidth="2.2"
            className="transition-all duration-300"
          />
          <circle
            cx={pB.x}
            cy={pB.y}
            r={7}
            fill={winner === 'B' ? 'var(--color-domain-6)' : 'var(--color-domain-5)'}
            stroke="var(--color-bg)"
            strokeWidth="2"
            className="transition-all duration-300"
          />
          <circle
            cx={pC.x}
            cy={pC.y}
            r={7}
            fill={winner === 'C' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
            stroke="var(--color-bg)"
            strokeWidth="2"
            className="transition-all duration-300"
          />

          {/* Non-overlapping callout labels for each mode */}
          {scaled ? (
            <>
              {/* You label on left */}
              <line
                x1={230}
                y1={pYou.y}
                x2={pYou.x - 10}
                y2={pYou.y}
                stroke="var(--color-accent)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <text x={224} y={pYou.y - 2} textAnchor="end" fontSize="11" fontWeight="700" fill="var(--color-accent-text)">
                You
              </text>
              <text x={224} y={pYou.y + 12} textAnchor="end" fontSize="10" fill="var(--color-text-muted)">
                28 yrs, £52k
              </text>

              {/* Candidate C label on right-bottom */}
              <line
                x1={pC.x + 10}
                y1={pC.y}
                x2={450}
                y2={pC.y}
                stroke="var(--color-domain-4)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <text x={456} y={pC.y - 2} textAnchor="start" fontSize="11" fontWeight="700" fill="var(--color-domain-4)">
                Candidate C (Closest!)
              </text>
              <text x={456} y={pC.y + 12} textAnchor="start" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                29 yrs, £58k (dist {dC.toFixed(2)})
              </text>

              {/* Candidate B label on right-top */}
              <line
                x1={pB.x + 10}
                y1={pB.y}
                x2={450}
                y2={pB.y}
                stroke="var(--color-border)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <text x={456} y={pB.y - 2} textAnchor="start" fontSize="11" fontWeight="700" fill="var(--color-text-muted)">
                Candidate B (Far away)
              </text>
              <text x={456} y={pB.y + 12} textAnchor="start" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                62 yrs, £52.4k (dist {dB.toFixed(2)})
              </text>
            </>
          ) : (
            <>
              {/* Candidate B label above left */}
              <line
                x1={pB.x}
                y1={pB.y - 9}
                x2={pB.x}
                y2={84}
                stroke="var(--color-domain-6)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <text x={pB.x} y={64} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-6)">
                Candidate B (Closest!)
              </text>
              <text x={pB.x} y={78} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                62 yrs, £52.4k (dist {Math.round(dB).toLocaleString()})
              </text>

              {/* Candidate C label above right */}
              <line
                x1={pC.x}
                y1={pC.y - 9}
                x2={pC.x}
                y2={84}
                stroke="var(--color-border)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <text x={pC.x} y={64} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text-muted)">
                Candidate C (Looks far!)
              </text>
              <text x={pC.x} y={78} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                29 yrs, £58k (dist {Math.round(dC).toLocaleString()})
              </text>

              {/* You label below ribbon */}
              <line
                x1={pYou.x}
                y1={pYou.y + 9}
                x2={pYou.x}
                y2={198}
                stroke="var(--color-accent)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <text x={pYou.x} y={213} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-accent-text)">
                You (28 yrs, £52k)
              </text>
            </>
          )}
        </svg>
      </div>

      {/* Footer */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">
            Model picks nearest neighbor:{' '}
            <strong className={winner === 'C' ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
              {winner === 'C' ? 'Candidate C (29 yrs, £58k) ✓' : 'Candidate B (62 yrs, £52.4k) ✗'}
            </strong>
          </span>
          <span className="text-[var(--color-text-subtle)]">
            Straight-line distance: B = {scaled ? dB.toFixed(2) : Math.round(dB).toLocaleString()} | C ={' '}
            {scaled ? dC.toFixed(2) : Math.round(dC).toLocaleString()}
          </span>
        </div>

        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
