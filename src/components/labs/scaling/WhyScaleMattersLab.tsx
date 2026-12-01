import { useState } from 'react';

const TARGET = { name: 'You (Target)', age: 28, salary: 52000 };
const CAND_B = { name: 'Candidate B', age: 62, salary: 52400 }; // 34 yrs older, £400 diff
const CAND_C = { name: 'Candidate C', age: 29, salary: 58000 }; // 1 yr older, £6k diff

// Population scales: Age mean 42, sd 12; Salary mean 55000, sd 18000
const AGE_SD = 12;
const SAL_SD = 18000;

export function WhyScaleMattersLab() {
  const [scaled, setScaled] = useState(false);

  const distRaw = (p: { age: number; salary: number }) =>
    Math.hypot(p.age - TARGET.age, p.salary - TARGET.salary);

  const distScaled = (p: { age: number; salary: number }) =>
    Math.hypot((p.age - TARGET.age) / AGE_SD, (p.salary - TARGET.salary) / SAL_SD);

  const dB = scaled ? distScaled(CAND_B) : distRaw(CAND_B);
  const dC = scaled ? distScaled(CAND_C) : distRaw(CAND_C);
  const winner = dB < dC ? 'B' : 'C';

  const W = 680;
  const H = 225;
  const PAD = { top: 26, right: 30, bottom: 42, left: 66 };
  const PW = W - PAD.left - PAD.right;
  const PH = H - PAD.top - PAD.bottom;

  // Map age [20..70] and salary [40k..70k] visually
  const sx = (age: number) => Number((PAD.left + ((age - 20) / 50) * PW).toFixed(1));
  const sy = (sal: number) => Number((PAD.top + ((68000 - sal) / 26000) * PH).toFixed(1));

  const reaction = scaled
    ? `Now Age and Salary speak the same standard-deviation language! Candidate C (29 yrs, £58k) is just ${dC.toFixed(2)} units away, beating 62-year-old Candidate B (${dB.toFixed(2)} units). Scaling restored common sense!`
    : `Without scaling, raw Euclidean distance says 62-year-old Candidate B (distance ${Math.round(dB).toLocaleString()}) is 15x closer to a 28-year-old than 29-year-old Candidate C (distance ${Math.round(dC).toLocaleString()})! Because pounds are thousands of times bigger numerically than years, Age barely counts at all.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Why Unscaled Pounds Bully Years in Distance Models
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle raw versus scaled features">
          <button
            type="button"
            aria-pressed={!scaled}
            onClick={() => setScaled(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !scaled
                ? 'bg-[#c45c5c] text-white'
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
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Scaled (Fair Units)
          </button>
        </div>
      </div>

      {/* SVG Map */}
      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label="Customer age versus salary comparing nearest neighbour before and after feature scaling">
          {[45000, 52000, 60000, 66000].map((s) => (
            <g key={s}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(s)} y2={sy(s)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(s) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                £{s / 1000}k
              </text>
            </g>
          ))}
          {[20, 30, 40, 50, 60, 70].map((a) => (
            <text key={a} x={sx(a)} y={H - 20} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {a} yrs
            </text>
          ))}
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Customer Age (Years) vs. Annual Salary (£)
          </text>

          {/* Lines from Target to B and C */}
          <line
            x1={sx(TARGET.age)}
            y1={sy(TARGET.salary)}
            x2={sx(CAND_B.age)}
            y2={sy(CAND_B.salary)}
            stroke={winner === 'B' ? '#c45c5c' : 'var(--color-border)'}
            strokeWidth={winner === 'B' ? 3 : 1.6}
            strokeDasharray={winner === 'B' ? undefined : '5 4'}
          />
          <line
            x1={sx(TARGET.age)}
            y1={sy(TARGET.salary)}
            x2={sx(CAND_C.age)}
            y2={sy(CAND_C.salary)}
            stroke={winner === 'C' ? '#4aaa80' : 'var(--color-border)'}
            strokeWidth={winner === 'C' ? 3 : 1.6}
            strokeDasharray={winner === 'C' ? undefined : '5 4'}
          />

          {/* Points */}
          <circle cx={sx(TARGET.age)} cy={sy(TARGET.salary)} r={8} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2.2" />
          <text x={sx(TARGET.age) + 12} y={sy(TARGET.salary) + 18} fontSize="10.5" fontWeight="700" fill="var(--color-accent-text)">
            You (28 yrs, £52k)
          </text>

          <circle cx={sx(CAND_B.age)} cy={sy(CAND_B.salary)} r={7} fill={winner === 'B' ? '#c45c5c' : '#d4904a'} stroke="var(--color-bg)" strokeWidth="2" />
          <text x={sx(CAND_B.age) - 10} y={sy(CAND_B.salary) - 12} textAnchor="end" fontSize="10.5" fontWeight="700" fill={winner === 'B' ? '#c45c5c' : 'var(--color-text-muted)'}>
            B: 62 yrs, £52.4k (dist {scaled ? dB.toFixed(2) : Math.round(dB).toLocaleString()})
          </text>

          <circle cx={sx(CAND_C.age)} cy={sy(CAND_C.salary)} r={7} fill={winner === 'C' ? '#4aaa80' : '#d4904a'} stroke="var(--color-bg)" strokeWidth="2" />
          <text x={sx(CAND_C.age) + 12} y={sy(CAND_C.salary) - 8} fontSize="10.5" fontWeight="700" fill={winner === 'C' ? '#4aaa80' : 'var(--color-text-muted)'}>
            C: 29 yrs, £58k (dist {scaled ? dC.toFixed(2) : Math.round(dC).toLocaleString()})
          </text>
        </svg>
      </div>

      {/* Footer */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div className="mb-2 flex items-center justify-between font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">
            Model picks nearest neighbour:{' '}
            <strong className={winner === 'C' ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
              {winner === 'C' ? 'Candidate C (29 yrs, £58k) ✓' : 'Candidate B (62 yrs, £52.4k) ✗'}
            </strong>
          </span>
        </div>

        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
