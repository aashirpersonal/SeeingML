import { useId, useState } from 'react';

const ROOMS = [
  { w: 4, l: 4, truePrice: 160 },
  { w: 10, l: 2, truePrice: 200 },
  { w: 6, l: 6, truePrice: 360 },
  { w: 9, l: 7, truePrice: 630 },
  { w: 12, l: 8, truePrice: 960 },
] as const;

const fmtHour = (h: number) => `${String(h).padStart(2, '0')}:00`;
const fmtSigned = (n: number) => `${n >= 0 ? '+' : ''}${n.toFixed(2)}`;

export function CyclicalTimeLab() {
  const [tab, setTab] = useState<'clock' | 'area'>('clock');
  const [hourA, setHourA] = useState(23);
  const [hourB, setHourB] = useState(1);
  const [addAreaFeature, setAddAreaFeature] = useState(false);

  const aId = useId();
  const bId = useId();

  // Raw linear gap vs true 24-hour clock gap and Clock Rim Coordinates (sin, cos)
  const linearDiff = Math.abs(hourA - hourB);
  const trueClockGap = Math.min(linearDiff, 24 - linearDiff);
  const wrapsMidnight = linearDiff > trueClockGap;

  const thetaA = (hourA / 24) * Math.PI * 2;
  const thetaB = (hourB / 24) * Math.PI * 2;

  // On a 24-hour clock with 00:00 at the top:
  // sin = Horizontal Left/Right (-1 at 18:00, +1 at 06:00)
  // cos = Vertical Top/Bottom (+1 at 00:00, -1 at 12:00)
  const sinA = Math.sin(thetaA);
  const cosA = Math.cos(thetaA);
  const sinB = Math.sin(thetaB);
  const cosB = Math.cos(thetaB);

  const cx = 520;
  const cy = 128;
  const r = 70;

  const ax = Number((cx + sinA * r).toFixed(1));
  const ay = Number((cy - cosA * r).toFixed(1));
  const bx = Number((cx + sinB * r).toFixed(1));
  const by = Number((cy - cosB * r).toFixed(1));

  const lineAx = Number((34 + (hourA / 23) * 292).toFixed(1));
  const lineBx = Number((34 + (hourB / 23) * 292).toFixed(1));

  const circleDist = Number(Math.hypot(sinA - sinB, cosA - cosB).toFixed(2));

  // The additive rule matches the price and both per-metre rates at 8 m × 5 m.
  // Both rules predict in £k using dimensions alone.
  const estimates = ROOMS.map((room) => {
    const { w, l } = room;
    const pred = addAreaFeature ? 10 * w * l : 50 * w + 80 * l - 400;
    return { ...room, pred, diff: pred - room.truePrice };
  });
  const avgMissK = estimates.reduce((sum, room) => sum + Math.abs(room.diff), 0) / estimates.length;

  const clockTakeaway =
    linearDiff === 0
      ? `Both clocks are set to ${fmtHour(hourA)}: raw linear gap is 0 hours and true clock gap is 0 hours. Drag Time A to 23:00 and Time B to 01:00 to trigger the midnight jump!`
      : wrapsMidnight
        ? `Midnight wrap trap! Between ${fmtHour(hourA)} and ${fmtHour(hourB)}, the raw 0 to 23 number line reports a huge ${linearDiff}-hour gap, even though the true clock gap is only ${trueClockGap} hour${trueClockGap === 1 ? '' : 's'}! Using Clock Rim Coordinates (sin, cos) keeps them right next door (rim distance = ${circleDist}).`
        : `Between ${fmtHour(hourA)} and ${fmtHour(hourB)}, the raw number line (${linearDiff} hour${linearDiff === 1 ? '' : 's'}) and the true clock gap (${trueClockGap} hour${trueClockGap === 1 ? '' : 's'}) agree because they do not cross midnight. Drag one slider near 23:00 and the other near 01:00 to see why Clock Rim Coordinates (sin, cos) matter!`;

  const areaTakeaway = addAreaFeature
    ? 'At £10k per square metre, an extra metre of width adds £40k to a 4 m long room and £80k to an 8 m long room. The area rule matches every example because we used that rule to set the prices.'
    : 'The first rule adds £50k for each extra metre of width, whatever the length. Find the largest absolute miss. What should an extra metre of width be worth in that room?';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Crafting Clearer Clues (Clocks &amp; Interactions)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose feature engineering example"
        >
          <button
            type="button"
            aria-pressed={tab === 'clock'}
            onClick={() => setTab('clock')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'clock' ? 'bg-[var(--color-accent)] text-[var(--color-bg)]' : 'text-[var(--color-text-muted)]'
            }`}
          >
            1. Cyclical Clock (sin, cos)
          </button>
          <button
            type="button"
            aria-pressed={tab === 'area'}
            onClick={() => setTab('area')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'area' ? 'bg-[var(--color-accent)] text-[var(--color-bg)]' : 'text-[var(--color-text-muted)]'
            }`}
          >
            2. Combining Clues (Width × Length)
          </button>
        </div>
      </div>

      {tab === 'clock' ? (
        <>
          <div className="px-4 pb-2 pt-3">
            <svg
              viewBox="0 0 680 245"
              className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
              aria-label="Comparing a raw 0 to 23 hour number line against 24-hour Clock Rim Coordinates using sin and cos"
            >
              {/* Left panel: Raw 0 to 23 linear number line */}
              <text
                x={180}
                y={26}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="700"
                fill={wrapsMidnight ? 'var(--color-domain-6)' : 'var(--color-text)'}
              >
                Raw Line (0 to 23): Gap = {linearDiff} hr{linearDiff === 1 ? '' : 's'}
                {wrapsMidnight ? '!' : ''}
              </text>
              <text x={180} y={42} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
                Places midnight edges at opposite ends
              </text>

              <line x1={34} x2={326} y1={128} y2={128} stroke="var(--color-border)" strokeWidth="2.5" />
              {[0, 6, 12, 18, 23].map((h) => {
                const lx = Number((34 + (h / 23) * 292).toFixed(1));
                return (
                  <g key={h}>
                    <line x1={lx} x2={lx} y1={122} y2={134} stroke="var(--color-border)" strokeWidth="1.5" />
                    <text
                      x={lx}
                      y={152}
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="var(--font-mono)"
                      fill="var(--color-text-subtle)"
                    >
                      {h}:00
                    </text>
                  </g>
                );
              })}

              <line
                x1={lineAx}
                x2={lineBx}
                y1={128}
                y2={128}
                stroke={wrapsMidnight ? 'var(--color-domain-6)' : 'var(--color-domain-5)'}
                strokeWidth="4.5"
                opacity={0.8}
              />

              {/* Time A marker on line */}
              <circle cx={lineAx} cy={128} r={7} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
              <text x={lineAx} y={108} textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
                A ({fmtHour(hourA)})
              </text>

              {/* Time B marker on line */}
              <circle cx={lineBx} cy={128} r={7} fill="var(--color-domain-5)" stroke="var(--color-bg)" strokeWidth="2" />
              <text x={lineBx} y={176} textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-5)">
                B ({fmtHour(hourB)})
              </text>

              {/* Center divider */}
              <line x1={362} x2={362} y1={18} y2={228} stroke="var(--color-border-subtle)" strokeDasharray="4 4" />

              {/* Right panel: 24-hour Clock Rim Coordinates (sin, cos) */}
              <text x={cx} y={26} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--color-domain-4)">
                Clock Rim Coordinates (sin, cos): True Gap = {trueClockGap} hr{trueClockGap === 1 ? '' : 's'}
              </text>

              {/* Subtle crosshair axes showing Left/Right (sin) and Top/Bottom (cos) */}
              <line x1={cx - r} x2={cx + r} y1={cy} y2={cy} stroke="var(--color-border-subtle)" strokeDasharray="3 3" />
              <line x1={cx} x2={cx} y1={cy - r} y2={cy + r} stroke="var(--color-border-subtle)" strokeDasharray="3 3" />

              {/* Clock face circle */}
              <circle cx={cx} cy={cy} r={r} fill="none" stroke="var(--color-border)" strokeWidth="2" />

              {/* Subtle 24-hour rim ticks */}
              {Array.from({ length: 24 }, (_, h) => {
                const th = (h / 24) * Math.PI * 2;
                const inner = h % 6 === 0 ? r - 6 : r - 3;
                return (
                  <line
                    key={h}
                    x1={Number((cx + Math.sin(th) * inner).toFixed(1))}
                    y1={Number((cy - Math.cos(th) * inner).toFixed(1))}
                    x2={Number((cx + Math.sin(th) * r).toFixed(1))}
                    y2={Number((cy - Math.cos(th) * r).toFixed(1))}
                    stroke="var(--color-border)"
                    strokeWidth={h % 6 === 0 ? 1.5 : 1}
                  />
                );
              })}

              {/* Cardinal hour labels */}
              {[
                { h: 0, lbl: '00:00', x: cx, y: cy - r - 8 },
                { h: 6, lbl: '06:00', x: cx + r + 25, y: cy + 4 },
                { h: 12, lbl: '12:00', x: cx, y: cy + r + 15 },
                { h: 18, lbl: '18:00', x: cx - r - 25, y: cy + 4 },
              ].map((t) => (
                <text
                  key={t.h}
                  x={t.x}
                  y={t.y}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {t.lbl}
                </text>
              ))}

              {/* Subtle axis hints */}
              <text x={cx + r - 4} y={cy - 5} textAnchor="end" fontSize="8.5" fill="var(--color-text-subtle)">
                sin (L/R)
              </text>
              <text x={cx + 5} y={cy - r + 15} textAnchor="start" fontSize="8.5" fill="var(--color-text-subtle)">
                cos (Top/Bot)
              </text>

              {/* Clock hands from center */}
              <line x1={cx} y1={cy} x2={ax} y2={ay} stroke="var(--color-accent)" strokeWidth="1.5" opacity={0.35} />
              <line x1={cx} y1={cy} x2={bx} y2={by} stroke="var(--color-domain-5)" strokeWidth="1.5" opacity={0.35} />
              <circle cx={cx} cy={cy} r={2.5} fill="var(--color-text-subtle)" />

              {/* True chord distance between A and B */}
              <line x1={ax} y1={ay} x2={bx} y2={by} stroke="var(--color-domain-4)" strokeWidth="3" />
              <circle cx={ax} cy={ay} r={7} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
              <circle cx={bx} cy={by} r={7} fill="var(--color-domain-5)" stroke="var(--color-bg)" strokeWidth="2" />

              <text x={cx} y={234} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Straight Rim Distance = {circleDist}
              </text>
            </svg>
          </div>

          <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor={aId} className="font-medium text-[var(--color-text)]">
                    Time A (Purple)
                  </label>
                  <span className="font-mono font-semibold text-[var(--color-accent-text)]">{fmtHour(hourA)}</span>
                </div>
                <input
                  id={aId}
                  type="range"
                  min={0}
                  max={23}
                  step={1}
                  value={hourA}
                  onChange={(e) => setHourA(Number(e.target.value))}
                  className="w-full accent-[var(--color-accent)]"
                />
                <div className="mt-1 font-mono text-[11px] text-[var(--color-text-subtle)]">
                  Left/Right (sin): {fmtSigned(sinA)} | Top/Bottom (cos): {fmtSigned(cosA)}
                </div>
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor={bId} className="font-medium text-[var(--color-text)]">
                    Time B (Amber)
                  </label>
                  <span className="font-mono font-semibold text-[var(--color-domain-5)]">{fmtHour(hourB)}</span>
                </div>
                <input
                  id={bId}
                  type="range"
                  min={0}
                  max={23}
                  step={1}
                  value={hourB}
                  onChange={(e) => setHourB(Number(e.target.value))}
                  className="w-full accent-[var(--color-domain-5)]"
                />
                <div className="mt-1 font-mono text-[11px] text-[var(--color-text-subtle)]">
                  Left/Right (sin): {fmtSigned(sinB)} | Top/Bottom (cos): {fmtSigned(cosB)}
                </div>
              </div>
            </div>

            {!(hourA === 23 && hourB === 1) && (
              <div className="mt-3">
                <button
                  type="button"
                  onClick={() => {
                    setHourA(23);
                    setHourB(1);
                  }}
                  className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)]"
                >
                  Reset to Midnight Trap (23:00 vs 01:00)
                </button>
              </div>
            )}

            <div
              aria-live="polite"
              className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
            >
              {clockTakeaway}
            </div>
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
                  ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                  : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)] hover:bg-[var(--color-accent-hover)]'
              }`}
            >
              {addAreaFeature
                ? '✓ Combined Clue Active: Area = Width × Length'
                : '+ Add Combined Clue: Area = Width × Length'}
            </button>

            <span className="font-mono text-xs text-[var(--color-text-muted)]">
              Mean absolute miss:{' '}
              <strong className={addAreaFeature ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
                £{avgMissK}k
              </strong>
            </span>
          </div>

          <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
            {addAreaFeature
              ? 'Price in £k = 10 × width × length.'
              : 'Price in £k = 50 × width + 80 × length − 400. This example rule matches an 8 m by 5 m room worth £400k.'}
          </p>
          <div className="overflow-x-auto rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--color-border)] font-mono text-[10px] uppercase text-[var(--color-text-subtle)]">
                  <th className="px-3 py-2">Width (m)</th>
                  <th className="px-3 py-2">Length (m)</th>
                  {addAreaFeature && <th className="px-3 py-2 text-[var(--color-domain-4)]">Area (W × L)</th>}
                  <th className="px-3 py-2">True Price</th>
                  <th className="px-3 py-2">Model Guess</th>
                  <th className="px-3 py-2">Guess − price</th>
                </tr>
              </thead>
              <tbody>
                {estimates.map(({ pred, diff, ...rm }, i) => {
                  return (
                    <tr key={i} className="border-b border-[var(--color-border-subtle)] font-mono last:border-b-0">
                      <td className="px-3 py-2 text-[var(--color-text)]">{rm.w}m</td>
                      <td className="px-3 py-2 text-[var(--color-text)]">{rm.l}m</td>
                      {addAreaFeature && (
                        <td className="px-3 py-2 font-bold text-[var(--color-domain-4)]">{rm.w * rm.l} m²</td>
                      )}
                      <td className="px-3 py-2 text-[var(--color-text)]">£{rm.truePrice}k</td>
                      <td
                        className={`px-3 py-2 font-semibold ${
                          addAreaFeature ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
                        }`}
                      >
                        £{pred}k
                      </td>
                      <td
                        className={`px-3 py-2 font-semibold ${
                          diff === 0 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
                        }`}
                      >
                        {diff === 0 ? '£0 exact' : `${diff > 0 ? '+' : '-'}£${Math.abs(diff)}k`}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div
            aria-live="polite"
            className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
          >
            {areaTakeaway}
          </div>
        </div>
      )}
    </div>
  );
}
