import { useId, useMemo, useState } from 'react';
import { computeSummary, generateDeliveryTimes } from '@lib/utils/descriptiveStats';

const W = 680;
const H = 228;
const PAD = { top: 24, right: 24, bottom: 40, left: 24 };
const PW = W - PAD.left - PAD.right;

// Reflect rounded values in pairs to keep the example mean exactly 25 minutes.
function deliverySample(spread: number) {
  const times = generateDeliveryTimes(spread);
  const faster = times.slice(0, times.length / 2);
  const slower = faster.map(time => Number((50 - time).toFixed(1))).reverse();
  return computeSummary([...faster, ...slower]);
}

export function SpreadAndIqrLab() {
  const [appBSpread, setAppBSpread] = useState(11);
  const spreadId = useId();

  const appA = useMemo(() => deliverySample(2), []);
  const appB = useMemo(() => deliverySample(appBSpread), [appBSpread]);

  const sx = (mins: number) => Number((PAD.left + ((mins - 0) / 60) * PW).toFixed(1));

  const lateA = appA.sorted.filter(t => t > 35).length;
  const lateB = appB.sorted.filter(t => t > 35).length;
  const reaction = `Over 35 minutes · App A had ${lateA} of ${appA.sorted.length} late deliveries. App B had ${lateB} of ${appB.sorted.length} (${Math.round(100 * lateB / appB.sorted.length)}%). These counts describe the displayed orders.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full bg-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Which deliveries miss lunch?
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
          role="img"
          aria-label="Two takeaway delivery apps with identical 25-minute mean compared via box plots showing Q1, Q3, Middle Half IQR, and SD"
        >
          <line x1={sx(35)} x2={sx(35)} y1={18} y2={H-36} stroke="var(--color-domain-6)" strokeDasharray="3 3"/>
          <text x={sx(35)} y={13} fontSize="10" fill="var(--color-domain-6)">35 min deadline</text>
          {/* Vertical 25-min shared mean guide */}
          <line
            x1={sx(25)}
            x2={sx(25)}
            y1={18}
            y2={H - 36}
            stroke="var(--color-border)"
            strokeDasharray="4 4"
          />
          <text
            x={sx(25)}
            y={13}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-subtle)"
          >
            Shared Mean: 25 min
          </text>

          {/* App A (Steady) centered at y = 66 */}
          <text x={PAD.left} y={42} fontSize="11" fontWeight="700" fill="var(--color-domain-4)">
            App A (Steady) · SD {appA.sd.toFixed(1)}m · Middle Half (IQR) {appA.iqr.toFixed(1)}m
          </text>
          <line
            x1={sx(appA.min)}
            x2={sx(appA.max)}
            y1={66}
            y2={66}
            stroke="var(--color-domain-4)"
            strokeWidth="2"
          />
          <line
            x1={sx(appA.min)}
            x2={sx(appA.min)}
            y1={58}
            y2={74}
            stroke="var(--color-domain-4)"
            strokeWidth="2"
          />
          <line
            x1={sx(appA.max)}
            x2={sx(appA.max)}
            y1={58}
            y2={74}
            stroke="var(--color-domain-4)"
            strokeWidth="2"
          />
          <rect
            x={sx(appA.q1)}
            y={54}
            width={Math.max(4, Number((sx(appA.q3) - sx(appA.q1)).toFixed(1)))}
            height={24}
            rx={4}
            fill="var(--color-domain-4)"
            fillOpacity={0.25}
            stroke="var(--color-domain-4)"
            strokeWidth="2"
          />
          <line
            x1={sx(appA.median)}
            x2={sx(appA.median)}
            y1={54}
            y2={78}
            stroke="var(--color-domain-4)"
            strokeWidth="2.8"
          />
          {appA.sorted.map((v, i) => (
            <circle
              key={`a-${i}`}
              cx={sx(v)}
              cy={88}
              r={3.2}
              fill="var(--color-domain-4)"
              opacity={0.85}
            />
          ))}

          {/* App B (Controllable Spread) centered at y = 148 */}
          <text x={PAD.left} y={114} fontSize="11" fontWeight="700" fill="var(--color-domain-5)">
            App B (Your Slider) · SD {appB.sd.toFixed(1)}m · Middle Half (IQR) {appB.iqr.toFixed(1)}m
          </text>

          {/* Q1 and Q3 callout labels on App B's shaded box */}
          <line
            x1={sx(appB.q1)}
            x2={sx(appB.q1)}
            y1={126}
            y2={136}
            stroke="var(--color-domain-5)"
            strokeWidth="1.4"
          />
          <text
            x={sx(appB.q1) - 4}
            y={131}
            textAnchor="end"
            fontSize="9.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Q1 (25% mark): {appB.q1.toFixed(1)}m
          </text>

          <line
            x1={sx(appB.q3)}
            x2={sx(appB.q3)}
            y1={126}
            y2={136}
            stroke="var(--color-domain-5)"
            strokeWidth="1.4"
          />
          <text
            x={sx(appB.q3) + 4}
            y={131}
            textAnchor="start"
            fontSize="9.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Q3 (75% mark): {appB.q3.toFixed(1)}m
          </text>

          <line
            x1={sx(appB.min)}
            x2={sx(appB.max)}
            y1={148}
            y2={148}
            stroke="var(--color-domain-5)"
            strokeWidth="2"
          />
          <line
            x1={sx(appB.min)}
            x2={sx(appB.min)}
            y1={140}
            y2={156}
            stroke="var(--color-domain-5)"
            strokeWidth="2"
          />
          <line
            x1={sx(appB.max)}
            x2={sx(appB.max)}
            y1={140}
            y2={156}
            stroke="var(--color-domain-5)"
            strokeWidth="2"
          />
          <rect
            x={sx(appB.q1)}
            y={136}
            width={Math.max(4, Number((sx(appB.q3) - sx(appB.q1)).toFixed(1)))}
            height={24}
            rx={4}
            fill="var(--color-domain-5)"
            fillOpacity={0.25}
            stroke="var(--color-domain-5)"
            strokeWidth="2"
          />
          <line
            x1={sx(appB.median)}
            x2={sx(appB.median)}
            y1={136}
            y2={160}
            stroke="var(--color-domain-5)"
            strokeWidth="2.8"
          />
          {appB.sorted.map((v, i) => (
            <circle
              key={`b-${i}`}
              cx={sx(v)}
              cy={172}
              r={3.2}
              fill={v > 35 ? "var(--color-domain-6)" : "var(--color-domain-5)"}
              opacity={0.85}
            />
          ))}

          {/* X Axis */}
          {[0, 10, 20, 30, 40, 50, 60].map((m) => (
            <text
              key={m}
              x={sx(m)}
              y={H - 19}
              textAnchor="middle"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {m}m
            </text>
          ))}
          <text
            x={W / 2}
            y={H - 4}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            Takeaway Delivery Time (Minutes) · Shaded Box = Middle Half (Q1 to Q3 = IQR)
          </text>
        </svg>
      </div>

      {/* Live metric breakdown & Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-[11px]">
            <div className="font-semibold text-[var(--color-domain-4)]">App A (Steady)</div>
            <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[var(--color-text-muted)]">
              <span>Q1 (25%): {appA.q1.toFixed(1)}m</span>
              <span>Q3 (75%): {appA.q3.toFixed(1)}m</span>
              <span>Middle Half (IQR): {appA.iqr.toFixed(1)}m</span>
              <span>SD: {appA.sd.toFixed(1)}m</span>
            </div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-[11px]">
            <div className="font-semibold text-[var(--color-domain-5)]">App B (Your Slider)</div>
            <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[var(--color-text-muted)]">
              <span>Q1 (25%): {appB.q1.toFixed(1)}m</span>
              <span>Q3 (75%): {appB.q3.toFixed(1)}m</span>
              <span>Middle Half (IQR): {appB.iqr.toFixed(1)}m</span>
              <span>SD: {appB.sd.toFixed(1)}m</span>
            </div>
          </div>
        </div>

        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={spreadId} className="font-medium text-[var(--color-text)]">
            App B Unpredictability (Spread)
          </label>
          <span className="font-mono font-semibold text-[var(--color-domain-5)]">
            SD = {appB.sd.toFixed(1)} min
          </span>
        </div>
        <input
          id={spreadId}
          type="range"
          min={2}
          max={12}
          step={1}
          value={appBSpread}
          onChange={(e) => setAppBSpread(Number(e.target.value))}
          style={{ accentColor: 'var(--color-domain-5)' }}
          className="w-full cursor-pointer"
        />

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
