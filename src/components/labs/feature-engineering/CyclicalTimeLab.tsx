import { useId, useState } from 'react';

export function CyclicalTimeLab() {
  const [tab, setTab] = useState<'clock' | 'area'>('clock');
  const [hourA, setHourA] = useState(23);
  const [hourB, setHourB] = useState(1);
  const [addAreaFeature, setAddAreaFeature] = useState(false);

  const aId = useId();
  const bId = useId();

  // Linear distance vs sin/cos circle coordinates
  const linearDiff = Math.abs(hourA - hourB);
  const angle = (h: number) => (h / 24) * Math.PI * 2 - Math.PI / 2;
  const cx = 500;
  const cy = 115;
  const r = 74;

  const ax = Number((cx + Math.cos(angle(hourA)) * r).toFixed(1));
  const ay = Number((cy + Math.sin(angle(hourA)) * r).toFixed(1));
  const bx = Number((cx + Math.cos(angle(hourB)) * r).toFixed(1));
  const by = Number((cy + Math.sin(angle(hourB)) * r).toFixed(1));

  const circleDist = Number(
    Math.hypot(
      Math.cos((hourA / 24) * Math.PI * 2) - Math.cos((hourB / 24) * Math.PI * 2),
      Math.sin((hourA / 24) * Math.PI * 2) - Math.sin((hourB / 24) * Math.PI * 2),
    ).toFixed(2),
  );

  // Sample room rectangles for interaction clue demo
  const ROOMS = [
    { w: 4, l: 4, truePrice: 160, linPred: 185 },
    { w: 10, l: 2, truePrice: 200, linPred: 245 },
    { w: 6, l: 6, truePrice: 360, linPred: 310 },
    { w: 9, l: 7, truePrice: 630, linPred: 515 },
    { w: 12, l: 8, truePrice: 960, linPred: 790 },
  ];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Crafting High-Signal Clues (Clocks &amp; Interactions)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose feature engineering example">
          <button
            type="button"
            aria-pressed={tab === 'clock'}
            onClick={() => setTab('clock')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'clock' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            1. Cyclical Clock (sin / cos)
          </button>
          <button
            type="button"
            aria-pressed={tab === 'area'}
            onClick={() => setTab('area')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'area' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            2. Width × Length Interaction
          </button>
        </div>
      </div>

      {tab === 'clock' ? (
        <>
          <div className="px-4 pb-2 pt-3">
            <svg viewBox="0 0 680 225" className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Comparing raw 0 to 23 hour line against 24-hour sine cosine circle">
              {/* Left: Broken linear line */}
              <text x={180} y={28} textAnchor="middle" fontSize="11" fontWeight="700" fill="#c45c5c">
                Raw Hour (0 to 23): Gap = {linearDiff} hrs!
              </text>
              <line x1={32} x2={328} y1={115} y2={115} stroke="var(--color-border)" strokeWidth="2.5" />
              {[0, 6, 12, 18, 23].map((h) => {
                const lx = Number((32 + (h / 23) * 296).toFixed(1));
                return (
                  <text key={h} x={lx} y={142} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                    {h}:00
                  </text>
                );
              })}
              <line
                x1={Number((32 + (hourA / 23) * 296).toFixed(1))}
                x2={Number((32 + (hourB / 23) * 296).toFixed(1))}
                y1={115}
                y2={115}
                stroke="#c45c5c"
                strokeWidth="4"
                opacity={0.75}
              />
              <circle cx={Number((32 + (hourA / 23) * 296).toFixed(1))} cy={115} r={7} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
              <circle cx={Number((32 + (hourB / 23) * 296).toFixed(1))} cy={115} r={7} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="2" />

              {/* Divider */}
              <line x1={365} x2={365} y1={20} y2={205} stroke="var(--color-border-subtle)" strokeDasharray="4 4" />

              {/* Right: 24-hour sin/cos clock */}
              <text x={cx} y={24} textAnchor="middle" fontSize="11" fontWeight="700" fill="#4aaa80">
                Clock Circle (sin, cos): Dist = {circleDist}
              </text>
              <circle cx={cx} cy={cy} r={r} fill="none" stroke="var(--color-border)" strokeWidth="2" />
              {[
                { h: 0, lbl: '00:00', x: cx, y: cy - r - 8 },
                { h: 6, lbl: '06:00', x: cx + r + 24, y: cy + 4 },
                { h: 12, lbl: '12:00', x: cx, y: cy + r + 15 },
                { h: 18, lbl: '18:00', x: cx - r - 24, y: cy + 4 },
              ].map((t) => (
                <text key={t.h} x={t.x} y={t.y} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {t.lbl}
                </text>
              ))}
              <line x1={ax} y1={ay} x2={bx} y2={by} stroke="#4aaa80" strokeWidth="3" />
              <circle cx={ax} cy={ay} r={7} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
              <circle cx={bx} cy={by} r={7} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="2" />
            </svg>
          </div>

          <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor={aId} className="font-medium text-[var(--color-text)]">Time A (Purple)</label>
                  <span className="font-mono text-[var(--color-accent-text)]">{String(hourA).padStart(2, '0')}:00</span>
                </div>
                <input id={aId} type="range" min={0} max={23} step={1} value={hourA} onChange={(e) => setHourA(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
              </div>
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor={bId} className="font-medium text-[var(--color-text)]">Time B (Amber)</label>
                  <span className="font-mono text-[#d4904a]">{String(hourB).padStart(2, '0')}:00</span>
                </div>
                <input id={bId} type="range" min={0} max={23} step={1} value={hourB} onChange={(e) => setHourB(Number(e.target.value))} className="w-full accent-[#d4904a]" />
              </div>
            </div>
            <p aria-live="polite" className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
              On a raw 0 to 23 number line, 23:00 and 01:00 sit at opposite ends (gap = 22 hours!). Encoding hour as two features, sin(2π·h/24) and cos(2π·h/24), wraps midnight smoothly together.
            </p>
          </div>
        </>
      ) : (
        <div className="p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <button
              type="button"
              aria-pressed={addAreaFeature}
              onClick={() => setAddAreaFeature((v) => !v)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-4 py-1.5 text-xs font-semibold transition-colors ${
                addAreaFeature
                  ? 'border-[#4aaa80] bg-[#4aaa80] text-[#1c1714]'
                  : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
              }`}
            >
              {addAreaFeature ? '✓ Interaction Added: Area = Width × Length' : '+ Engineer Feature: Area = Width × Length'}
            </button>
            <span className="font-mono text-xs">
              Simple Linear Model Fit:{' '}
              <strong className={addAreaFeature ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
                {addAreaFeature ? 'R² = 1.00 (Exact!)' : 'R² = 0.84 (Misses £110k+)'}
              </strong>
            </span>
          </div>

          <div className="overflow-x-auto rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--color-border)] font-mono text-[10px] uppercase text-[var(--color-text-subtle)]">
                  <th className="px-3 py-2">Width (m)</th>
                  <th className="px-3 py-2">Length (m)</th>
                  {addAreaFeature && <th className="px-3 py-2 text-[var(--color-domain-4)]">Area (W × L)</th>}
                  <th className="px-3 py-2">True Value</th>
                  <th className="px-3 py-2">Linear Prediction</th>
                </tr>
              </thead>
              <tbody>
                {ROOMS.map((rm, i) => (
                  <tr key={i} className="border-b border-[var(--color-border-subtle)] font-mono">
                    <td className="px-3 py-2">{rm.w}m</td>
                    <td className="px-3 py-2">{rm.l}m</td>
                    {addAreaFeature && <td className="px-3 py-2 font-bold text-[var(--color-domain-4)]">{rm.w * rm.l} m²</td>}
                    <td className="px-3 py-2 text-[var(--color-text)]">£{rm.truePrice}k</td>
                    <td className={`px-3 py-2 font-semibold ${addAreaFeature ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}`}>
                      £{addAreaFeature ? rm.truePrice : rm.linPred}k
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
