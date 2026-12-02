import { useId, useMemo, useRef, useState } from 'react';
import { BASE_SALARIES_K, computeSummary } from '@lib/utils/descriptiveStats';

const W = 680;
const H = 200;
const PAD = { top: 36, right: 32, bottom: 46, left: 32 };
const PW = W - PAD.left - PAD.right;

const X_MIN = 20;
const X_MAX = 460;

export function MeanVsMedianLab() {
  const [tenthSalary, setTenthSalary] = useState(60);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const salId = useId();

  const salaries = useMemo(() => [...BASE_SALARIES_K, tenthSalary], [tenthSalary]);
  const stats = useMemo(() => computeSummary(salaries), [salaries]);

  const sx = (k: number) => Number((PAD.left + ((k - X_MIN) / (X_MAX - X_MIN)) * PW).toFixed(1));
  const axisY = 128;

  function updateFromPointer(clientX: number) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    const raw = X_MIN + ((px - PAD.left) / PW) * (X_MAX - X_MIN);
    const snapped = Math.round(Math.max(30, Math.min(450, raw)) / 5) * 5;
    setTenthSalary(snapped);
  }

  const gap = Math.round(stats.mean - stats.median);

  const medianPillW = 114;
  const medianPillX = Math.min(W - medianPillW - 10, Math.max(10, sx(stats.median) - medianPillW / 2));

  const meanPillW = 114;
  const meanPillX = Math.min(W - meanPillW - 10, Math.max(10, sx(stats.mean) - meanPillW / 2));

  const reaction =
    tenthSalary <= 80
      ? `When all 10 neighbors earn typical local salaries, Mean (£${stats.mean.toFixed(1)}k) and Median (£${stats.median.toFixed(1)}k) sit almost right on top of each other. Now grab the amber 10th dot and drag it right toward £450k (or click Executive Moves In)!`
      : `Look at that gap (+£${gap}k)! One executive earning £${tenthSalary}k pulled the street's Mean all the way to £${stats.mean.toFixed(1)}k (higher than 9 out of 10 neighbors actually earn!), while the Median stayed calm at £${stats.median.toFixed(1)}k.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full bg-[var(--color-domain-5)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Drag One Extreme Salary (Mean vs. Median)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            aria-pressed={tenthSalary === 60}
            onClick={() => setTenthSalary(60)}
            className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
              tenthSalary === 60
                ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
            }`}
          >
            Normal Street (£60k)
          </button>
          <button
            type="button"
            aria-pressed={tenthSalary === 420}
            onClick={() => setTenthSalary(420)}
            className="min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-semibold text-[var(--color-text)] transition-colors"
            style={{
              borderColor: 'var(--color-domain-5)',
              backgroundColor:
                tenthSalary === 420
                  ? 'color-mix(in srgb, var(--color-domain-5) 28%, var(--color-bg))'
                  : 'color-mix(in srgb, var(--color-domain-5) 14%, var(--color-bg))',
            }}
          >
            Executive Moves In (£420k)
          </button>
        </div>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2 text-[11px] text-[var(--color-text-muted)]">
        <div className="flex flex-wrap items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            9 fixed neighbors (£32k to £56k)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
            10th neighbor (drag dot or slide below)
          </span>
        </div>
        <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
          Gap: <strong className="text-[var(--color-text)]">+£{Math.max(0, gap)}k</strong>
        </span>
      </div>

      {/* Number Line SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Number line of 10 neighborhood salaries showing Mean moving dramatically while Median stays stable"
          onPointerMove={(e) => {
            if (dragging) updateFromPointer(e.clientX);
          }}
          onPointerUp={() => setDragging(false)}
          onPointerCancel={() => setDragging(false)}
          onPointerLeave={() => setDragging(false)}
        >
          {/* Base axis */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={axisY}
            y2={axisY}
            stroke="var(--color-border)"
            strokeWidth="2"
          />

          {[50, 100, 150, 200, 250, 300, 350, 400, 450].map((v) => (
            <g key={v}>
              <line
                x1={sx(v)}
                x2={sx(v)}
                y1={axisY - 4}
                y2={axisY + 6}
                stroke="var(--color-border)"
              />
              <text
                x={sx(v)}
                y={axisY + 22}
                textAnchor="middle"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                £{v}k
              </text>
            </g>
          ))}
          <text
            x={W / 2}
            y={H - 6}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            Annual Salary of 10 Neighbors on One Street (£k)
          </text>

          {/* Median marker (calm!) */}
          <line
            x1={sx(stats.median)}
            x2={sx(stats.median)}
            y1={42}
            y2={axisY}
            stroke="var(--color-domain-4)"
            strokeWidth="2.5"
          />
          <rect
            x={medianPillX}
            y={18}
            width={medianPillW}
            height={24}
            rx={6}
            fill="var(--color-bg)"
            stroke="var(--color-domain-4)"
            strokeWidth="2"
          />
          <circle cx={medianPillX + 12} cy={30} r={3.5} fill="var(--color-domain-4)" />
          <text
            x={medianPillX + 21}
            y={34}
            textAnchor="start"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-text)"
          >
            Median £{stats.median.toFixed(1)}k
          </text>

          {/* Mean marker (pulled away!) */}
          <line
            x1={sx(stats.mean)}
            x2={sx(stats.mean)}
            y1={76}
            y2={axisY}
            stroke="var(--color-domain-6)"
            strokeWidth="2.5"
            strokeDasharray="4 3"
          />
          <rect
            x={meanPillX}
            y={52}
            width={meanPillW}
            height={24}
            rx={6}
            fill="var(--color-bg)"
            stroke="var(--color-domain-6)"
            strokeWidth="2"
          />
          <circle cx={meanPillX + 12} cy={64} r={3.5} fill="var(--color-domain-6)" />
          <text
            x={meanPillX + 21}
            y={68}
            textAnchor="start"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-text)"
          >
            Mean £{stats.mean.toFixed(1)}k
          </text>

          {/* 9 fixed neighbors */}
          {BASE_SALARIES_K.map((s, idx) => (
            <circle
              key={idx}
              cx={sx(s)}
              cy={axisY}
              r={5.5}
              fill="var(--color-accent)"
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />
          ))}

          {/* Draggable 10th neighbor */}
          <g
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
            }}
            style={{ touchAction: 'none' }}
            className="cursor-ew-resize"
          >
            <circle cx={sx(tenthSalary)} cy={axisY} r={20} fill="transparent" />
            <circle
              cx={sx(tenthSalary)}
              cy={axisY}
              r={12}
              fill="var(--color-domain-5)"
              fillOpacity={0.22}
            />
            <circle
              cx={sx(tenthSalary)}
              cy={axisY}
              r={7.5}
              fill="var(--color-domain-5)"
              stroke="var(--color-bg)"
              strokeWidth="2.2"
            />
            <text
              x={sx(tenthSalary)}
              y={axisY - 16}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--color-domain-5)"
            >
              ↔ £{tenthSalary}k
            </text>
          </g>
        </svg>
      </div>

      {/* Slider & Live Metrics */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={salId} className="font-medium text-[var(--color-text)]">
            10th Neighbor&apos;s Salary
          </label>
          <span className="font-mono font-semibold text-[var(--color-domain-5)]">
            £{tenthSalary}k
          </span>
        </div>
        <input
          id={salId}
          type="range"
          min={30}
          max={450}
          step={5}
          value={tenthSalary}
          onChange={(e) => setTenthSalary(Number(e.target.value))}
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
