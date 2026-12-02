import { useState } from 'react';

const MODELS = [
  {
    name: 'K-Nearest Neighbors (KNN)',
    needs: true,
    why: 'Measures straight-line distance between rows. Huge-number columns like salary completely drown out small-number columns like age.',
  },
  {
    name: 'Linear & Logistic Models (Ridge & Lasso)',
    needs: true,
    why: 'Penalizes large model weights to keep predictions steady. Unscaled columns get unfairly harsh or tiny weight penalties based purely on their units.',
  },
  {
    name: 'Neural Networks & Deep Learning',
    needs: true,
    why: 'Learns by rolling downhill inside a mistake bowl. Mismatched scales cause wild zigzagging and push internal neurons into flat zones where learning stalls.',
  },
  {
    name: 'PCA & K-Means Clustering',
    needs: true,
    why: 'Looks for the biggest spread and shortest straight-line distances. £500k house prices overwhelm 1 to 5 bedroom counts unless scaled first.',
  },
  {
    name: 'Decision Trees & Random Forests',
    needs: false,
    why: 'Splits one column at a time using simple cutoffs like "Salary < £50k". Multiplying every salary by 1,000 just shifts the cutoff to £50,000 and keeps the exact same split!',
  },
  {
    name: 'Gradient Boosted Trees (XGBoost / LightGBM)',
    needs: false,
    why: 'Also builds yes/no splits from sorted column order rather than distances or weight sizes, so stretching a column never changes which rows go left or right.',
  },
] as const;

// Mini-demo dataset: Target (You: age 30, salary 48 in £k)
// Alex (age 31, salary 54 in £k) -> right life-stage match
// Sam (age 62, salary 49 in £k) -> wrong match, 32 yrs older
const YOU = { age: 30, salaryK: 48 };
const ALEX = { name: 'Alex', age: 31, salaryK: 54 };
const SAM = { name: 'Sam', age: 62, salaryK: 49 };

export function WhichModelsNeedScalingLab() {
  const [multiplied, setMultiplied] = useState(false);
  const [filter, setFilter] = useState<'all' | 'needs' | 'free'>('all');

  const factor = multiplied ? 1000 : 1;
  const distAlex = Math.hypot(ALEX.age - YOU.age, (ALEX.salaryK - YOU.salaryK) * factor);
  const distSam = Math.hypot(SAM.age - YOU.age, (SAM.salaryK - YOU.salaryK) * factor);
  const knnWinner = distAlex < distSam ? 'Alex' : 'Sam';

  const maxBar = Math.max(distAlex, distSam);
  const alexBarPct = Math.max(10, Math.round((distAlex / maxBar) * 100));
  const samBarPct = Math.max(10, Math.round((distSam / maxBar) * 100));

  const shown = MODELS.filter((m) =>
    filter === 'all' ? true : filter === 'needs' ? m.needs : !m.needs,
  );

  const demoTakeaway = multiplied
    ? 'Multiplying the Salary column by 1,000 broke the Distance Model (KNN flipped from 31-year-old Alex to 62-year-old Sam!), while the Decision Tree simply updated its cutoff from £50k to £50,000 and made the exact same split.'
    : 'In balanced units (Salary in £k), KNN picks 31-year-old Alex and the Decision Tree puts 3 people left and 1 right. Click "Multiply Salary × 1,000" to see which model breaks!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: 'var(--color-domain-4)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Which Models Need Scaling (and Which Don&apos;t)?
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Filter models by scaling requirement"
        >
          {[
            { id: 'all' as const, label: 'All Models (6)' },
            { id: 'needs' as const, label: 'Needs Scaling (4)' },
            { id: 'free' as const, label: "Doesn't Need Scaling (2)" },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={filter === opt.id}
              onClick={() => setFilter(opt.id)}
              className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                filter === opt.id
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Compact Live Cause-and-Effect Mini-Demo */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs font-semibold text-[var(--color-text)]">
            Live Unit-Stretch Test: Multiply Salary by 1,000 (£k to raw £)
          </div>

          <button
            type="button"
            aria-pressed={multiplied}
            onClick={() => setMultiplied((v) => !v)}
            className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              multiplied
                ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)]'
            }`}
          >
            {multiplied ? 'Reset to Normal Units (£k)' : 'Multiply Salary × 1,000'}
          </button>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
          {/* Left: Distance Model (KNN) breaks */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <strong className="text-[var(--color-text)]">Distance Model (KNN)</strong>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                  knnWinner === 'Alex'
                    ? 'bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                    : 'bg-[var(--color-domain-6)]/20 text-[var(--color-domain-6)]'
                }`}
              >
                {knnWinner === 'Alex' ? 'Picks Alex ✓' : 'Flipped to Sam! ✗'}
              </span>
            </div>

            <div className="mt-2 text-[11px] text-[var(--color-text-subtle)]">
              Nearest neighbor to You (30 yrs, {multiplied ? '£48,000' : '£48k'}):
            </div>

            <div className="mt-2.5 space-y-2 text-xs">
              {/* Alex bar */}
              <div>
                <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                  <span className="text-[var(--color-text)]">
                    Alex (31 yrs, {multiplied ? '£54,000' : '£54k'})
                  </span>
                  <span
                    className={
                      knnWinner === 'Alex'
                        ? 'font-bold text-[var(--color-domain-4)]'
                        : 'text-[var(--color-text-muted)]'
                    }
                  >
                    dist {multiplied ? Math.round(distAlex).toLocaleString() : distAlex.toFixed(1)}
                  </span>
                </div>
                <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)]">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${alexBarPct}%`,
                      backgroundColor:
                        knnWinner === 'Alex' ? 'var(--color-domain-4)' : 'var(--color-border)',
                    }}
                  />
                </div>
              </div>

              {/* Sam bar */}
              <div>
                <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                  <span className="text-[var(--color-text)]">
                    Sam (62 yrs, {multiplied ? '£49,000' : '£49k'})
                  </span>
                  <span
                    className={
                      knnWinner === 'Sam'
                        ? 'font-bold text-[var(--color-domain-6)]'
                        : 'text-[var(--color-text-muted)]'
                    }
                  >
                    dist {multiplied ? Math.round(distSam).toLocaleString() : distSam.toFixed(1)}
                  </span>
                </div>
                <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)]">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${samBarPct}%`,
                      backgroundColor:
                        knnWinner === 'Sam' ? 'var(--color-domain-6)' : 'var(--color-border)',
                    }}
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Right: Decision Tree Split stays completely identical */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <strong className="text-[var(--color-text)]">Decision Tree Split</strong>
              <span className="rounded-full bg-[var(--color-tip-subtle)] px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-4)]">
                Exact same split! ✓
              </span>
            </div>

            <svg
              viewBox="0 0 300 114"
              className="mt-1.5 h-auto w-full select-none"
              aria-label="Decision tree split comparing cutoff before and after multiplying salary by 1,000"
            >
              {/* Branches */}
              <line x1={150} y1={34} x2={89} y2={68} stroke="var(--color-domain-4)" strokeWidth="1.8" />
              <line x1={150} y1={34} x2={237} y2={68} stroke="var(--color-domain-4)" strokeWidth="1.8" />

              {/* Root split rule box */}
              <rect
                x={68}
                y={6}
                width={164}
                height={28}
                rx={6}
                fill="var(--color-bg)"
                stroke="var(--color-domain-4)"
                strokeWidth="1.4"
              />
              <text
                x={150}
                y={24}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-text)"
              >
                {multiplied ? 'Salary < £50,000?' : 'Salary < £50k?'}
              </text>

              {/* Yes / No branch labels */}
              <text x={106} y={54} textAnchor="end" fontSize="9.5" fontWeight="600" fill="var(--color-domain-4)">
                Yes
              </text>
              <text x={204} y={54} textAnchor="start" fontSize="9.5" fontWeight="600" fill="var(--color-domain-4)">
                No
              </text>

              {/* Left leaf */}
              <rect
                x={6}
                y={68}
                width={166}
                height={40}
                rx={6}
                fill="var(--color-bg)"
                stroke="var(--color-border)"
                strokeWidth="1.2"
              />
              <text x={89} y={85} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-text)">
                Jo, You, Sam
              </text>
              <text x={89} y={99} textAnchor="middle" fontSize="8.8" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {multiplied ? '£38,000, £48,000, £49,000' : '£38k, £48k, £49k'}
              </text>

              {/* Right leaf */}
              <rect
                x={180}
                y={68}
                width={114}
                height={40}
                rx={6}
                fill="var(--color-bg)"
                stroke="var(--color-border)"
                strokeWidth="1.2"
              />
              <text x={237} y={85} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-text)">
                Alex
              </text>
              <text x={237} y={99} textAnchor="middle" fontSize="8.8" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {multiplied ? '£54,000' : '£54k'}
              </text>
            </svg>
          </div>
        </div>

        {/* Reactive mini-demo takeaway */}
        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {demoTakeaway}
        </div>
      </div>

      {/* Filterable 6-model plain-English checklist */}
      <div className="grid grid-cols-1 gap-3 p-4 sm:grid-cols-2">
        {shown.map((m) => (
          <div
            key={m.name}
            className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <strong className="text-[var(--color-text)]">{m.name}</strong>
              <span
                className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                  m.needs
                    ? 'bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
                    : 'bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                }`}
              >
                {m.needs ? 'Needs Scaling' : "Doesn't Need Scaling"}
              </span>
            </div>
            <div className="mt-1.5 leading-relaxed text-[var(--color-text-muted)]">{m.why}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
