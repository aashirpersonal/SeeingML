import { useId, useMemo, useState } from 'react';
import { computeSummary, generateDeliveryTimes } from '@lib/utils/descriptiveStats';

const W = 680;
const H = 205;
const PAD = { top: 24, right: 24, bottom: 40, left: 24 };
const PW = W - PAD.left - PAD.right;

export function SpreadAndIqrLab() {
  const [appBSpread, setAppBSpread] = useState(11);
  const spreadId = useId();

  const appA = useMemo(() => computeSummary(generateDeliveryTimes(2)), []);
  const appB = useMemo(() => computeSummary(generateDeliveryTimes(appBSpread)), [appBSpread]);

  const sx = (mins: number) => Number((PAD.left + ((mins - 0) / 60) * PW).toFixed(1));

  const reaction =
    appBSpread <= 3
      ? `Both apps average 25 minutes AND both are super reliable (App B SD is only ${appB.sd.toFixed(1)} min). Now drag App B's unpredictability slider up to 14!`
      : `Same exact 25-minute average! Yet App A delivers calmly between ${appA.min} and ${appA.max} min (SD ${appA.sd.toFixed(1)} min, IQR ${appA.iqr.toFixed(1)} min), while App B swings wildly from ${appB.min} to ${appB.max} min (SD ${appB.sd.toFixed(1)} min, IQR ${appB.iqr.toFixed(1)} min).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Same 25-Min Average, Totally Different Spread (SD &amp; Box Plot)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Both Means: <strong className="text-[var(--color-text)]">25.0 min</strong>
        </span>
      </div>

      {/* Dual Box Plot + Dot Strip SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Two takeaway delivery apps with identical 25-minute mean compared via box plots and standard deviation"
        >
          {/* Vertical 25-min shared mean guide */}
          <line x1={sx(25)} x2={sx(25)} y1={16} y2={H - 36} stroke="var(--color-border)" strokeDasharray="4 4" />
          <text x={sx(25)} y={13} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
            Shared Mean: 25 min
          </text>

          {/* App A (Steady) at y = 62 */}
          <text x={PAD.left} y={40} fontSize="11" fontWeight="700" fill="#4aaa80">
            App A (Steady) · SD {appA.sd.toFixed(1)}m · IQR {appA.iqr.toFixed(1)}m
          </text>
          <line x1={sx(appA.min)} x2={sx(appA.max)} y1={62} y2={62} stroke="#4aaa80" strokeWidth="2" />
          <rect
            x={sx(appA.q1)}
            y={50}
            width={Math.max(4, Number((sx(appA.q3) - sx(appA.q1)).toFixed(1)))}
            height={24}
            rx={4}
            fill="#4aaa80"
            fillOpacity={0.25}
            stroke="#4aaa80"
            strokeWidth="2"
          />
          <line x1={sx(appA.median)} x2={sx(appA.median)} y1={50} y2={74} stroke="#4aaa80" strokeWidth="2.8" />
          {appA.sorted.map((v, i) => (
            <circle key={`a-${i}`} cx={sx(v)} cy={84} r={3.2} fill="#4aaa80" opacity={0.8} />
          ))}

          {/* App B (Controllable Spread) at y = 132 */}
          <text x={PAD.left} y={110} fontSize="11" fontWeight="700" fill="#d4904a">
            App B (Your Slider) · SD {appB.sd.toFixed(1)}m · IQR {appB.iqr.toFixed(1)}m
          </text>
          <line x1={sx(appB.min)} x2={sx(appB.max)} y1={132} y2={132} stroke="#d4904a" strokeWidth="2" />
          <line x1={sx(appB.min)} x2={sx(appB.min)} y1={124} y2={140} stroke="#d4904a" strokeWidth="2" />
          <line x1={sx(appB.max)} x2={sx(appB.max)} y1={124} y2={140} stroke="#d4904a" strokeWidth="2" />
          <rect
            x={sx(appB.q1)}
            y={120}
            width={Math.max(4, Number((sx(appB.q3) - sx(appB.q1)).toFixed(1)))}
            height={24}
            rx={4}
            fill="#d4904a"
            fillOpacity={0.25}
            stroke="#d4904a"
            strokeWidth="2"
          />
          <line x1={sx(appB.median)} x2={sx(appB.median)} y1={120} y2={144} stroke="#d4904a" strokeWidth="2.8" />
          {appB.sorted.map((v, i) => (
            <circle key={`b-${i}`} cx={sx(v)} cy={154} r={3.2} fill="#d4904a" opacity={0.85} />
          ))}

          {/* X Axis */}
          {[0, 10, 20, 30, 40, 50, 60].map((m) => (
            <text key={m} x={sx(m)} y={H - 18} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {m}m
            </text>
          ))}
          <text x={W / 2} y={H - 3} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Takeaway Delivery Time (Minutes) · Shaded Box = Middle 50% (Q1 to Q3 = IQR)
          </text>
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={spreadId} className="font-medium text-[var(--color-text)]">
            App B Unpredictability (Spread)
          </label>
          <span className="font-mono text-[#d4904a]">SD = {appB.sd.toFixed(1)} min</span>
        </div>
        <input
          id={spreadId}
          type="range"
          min={2}
          max={14}
          step={1}
          value={appBSpread}
          onChange={(e) => setAppBSpread(Number(e.target.value))}
          className="w-full accent-[#d4904a]"
        />

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
