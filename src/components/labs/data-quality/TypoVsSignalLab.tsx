import { useMemo, useState } from 'react';

type CaseId = 'typo' | 'whale' | 'storm';

const W = 680;
const H = 250;

// Case 1: 9 real hospital patients (age -> systolic blood pressure mmHg) + 1 impossible typo
const CLEAN_PATIENTS = [
  { age: 24, bp: 112 },
  { age: 29, bp: 116 },
  { age: 34, bp: 120 },
  { age: 39, bp: 124 },
  { age: 44, bp: 128 },
  { age: 49, bp: 132 },
  { age: 55, bp: 136 },
  { age: 61, bp: 141 },
  { age: 67, bp: 146 },
] as const;

const TYPO_PATIENT = { rawAge: 240, medianAge: 44, bp: 114 };

function fitOLS(pts: readonly { x: number; y: number }[]) {
  const n = pts.length;
  const meanX = pts.reduce((acc, p) => acc + p.x, 0) / n;
  const meanY = pts.reduce((acc, p) => acc + p.y, 0) / n;
  let num = 0;
  let den = 0;
  for (const p of pts) {
    const dx = p.x - meanX;
    num += dx * (p.y - meanY);
    den += dx * dx;
  }
  const slope = den === 0 ? 0 : num / den;
  const intercept = meanY - slope * meanX;
  return { slope, intercept };
}

// Case 2: 8 normal B2B orders + 2 real enterprise VIP whale orders ($)
const CUSTOMER_ORDERS = [
  { id: 'O1', value: 180, vip: false },
  { id: 'O2', value: 260, vip: false },
  { id: 'O3', value: 390, vip: false },
  { id: 'O4', value: 540, vip: false },
  { id: 'O5', value: 820, vip: false },
  { id: 'O6', value: 1350, vip: false },
  { id: 'O7', value: 2100, vip: false },
  { id: 'O8', value: 3400, vip: false },
  { id: 'O9', value: 92000, vip: true },
  { id: 'O10', value: 250000, vip: true },
] as const;

// Case 3: 11 normal lunch deliveries (minutes) + 1 freak snowstorm closure
const NORMAL_DELIVERIES = [22, 24, 25, 26, 27, 28, 29, 30, 32, 34, 36] as const;
const STORM_RAW_MIN = 180;
const STORM_CAP_MIN = 60;

const CASE_TABS: readonly {
  id: CaseId;
  label: string;
  brokenBtn: string;
  fixedBtn: string;
}[] = [
  {
    id: 'typo',
    label: '1. Impossible Typo (Age 240)',
    brokenBtn: 'Keep Raw Value (Age 240)',
    fixedBtn: 'Mark Blank (NaN) & Fill Median',
  },
  {
    id: 'whale',
    label: '2. Real Rare Whale ($250k Order)',
    brokenBtn: 'Delete VIP Outlier ($250k)',
    fixedBtn: 'Keep & Log-Scale',
  },
  {
    id: 'storm',
    label: '3. True Storm Delay (180 min)',
    brokenBtn: 'Keep Raw Value (180 min)',
    fixedBtn: 'Cap Extreme Spike (99th Percentile)',
  },
];

export function TypoVsSignalLab() {
  const [caseId, setCaseId] = useState<CaseId>('typo');
  const [appliedFix, setAppliedFix] = useState(false);

  const activeTab = CASE_TABS.find((t) => t.id === caseId) ?? CASE_TABS[0];

  // Live Case 1 regression math
  const case1Math = useMemo(() => {
    const rawPts = [
      ...CLEAN_PATIENTS.map((p) => ({ x: p.age, y: p.bp })),
      { x: TYPO_PATIENT.rawAge, y: TYPO_PATIENT.bp },
    ];
    const fixedPts = [
      ...CLEAN_PATIENTS.map((p) => ({ x: p.age, y: p.bp })),
      { x: TYPO_PATIENT.medianAge, y: TYPO_PATIENT.bp },
    ];
    const rawLine = fitOLS(rawPts);
    const fixedLine = fitOLS(fixedPts);
    const activeLine = appliedFix ? fixedLine : rawLine;
    const avgErr =
      CLEAN_PATIENTS.reduce(
        (acc, p) => acc + Math.abs(p.bp - (activeLine.intercept + activeLine.slope * p.age)),
        0,
      ) / CLEAN_PATIENTS.length;
    return { activeLine, avgErr };
  }, [appliedFix]);

  // Live Case 2 totals
  const case2Math = useMemo(() => {
    const actualTotal = CUSTOMER_ORDERS.reduce((a, o) => a + o.value, 0);
    const nonVipTotal = CUSTOMER_ORDERS.filter((o) => !o.vip).reduce((a, o) => a + o.value, 0);
    const forecastTotal = appliedFix ? 338000 : nonVipTotal;
    const accuracyPct = Math.round((forecastTotal / actualTotal) * 100);
    return { actualTotal, forecastTotal, accuracyPct };
  }, [appliedFix]);

  // Live Case 3 averages
  const case3Math = useMemo(() => {
    const normalSum = NORMAL_DELIVERIES.reduce((a, m) => a + m, 0);
    const normalAvg = normalSum / NORMAL_DELIVERIES.length;
    const stormVal = appliedFix ? STORM_CAP_MIN : STORM_RAW_MIN;
    const modelEta = (normalSum + stormVal) / (NORMAL_DELIVERIES.length + 1);
    return { normalAvg, stormVal, modelEta };
  }, [appliedFix]);

  const reaction =
    caseId === 'typo'
      ? appliedFix
        ? `Fixed! Replacing the impossible Age 240 typo with NaN (blank) and filling the median age (44) snapped the green trend line straight through every real patient, cutting average prediction error down to ±${case1Math.avgErr.toFixed(1)} mmHg.`
        : `Broken raw value! Because Age 240 sits wildly far to the right, it yanked the red trend line downward (negative slope!), predicting lower blood pressure for older patients and inflating average error to ±${case1Math.avgErr.toFixed(1)} mmHg. Click "Mark Blank (NaN) & Fill Median" above!`
      : caseId === 'whale'
        ? appliedFix
          ? `Fixed! Keeping both real enterprise VIP orders ($92k and $250k) and viewing orders on a log scale (steps of 10x) lets every customer tier fit cleanly on one chart and restores revenue forecast accuracy to ${case2Math.accuracyPct}%. Never delete real rare signals like VIP sales or credit card fraud!`
          : `Costly mistake! Automatically deleting the two real enterprise VIP orders ($92k and $250k) as "outliers" threw away 97% of monthly revenue, collapsing the model forecast from $351k down to just $9k (${case2Math.accuracyPct}% accuracy). Click "Keep & Log-Scale" above!`
        : appliedFix
          ? `Fixed! Capping the freak 180-minute snowstorm at the 99th percentile ceiling (60 min) keeps the row in your table while pulling everyday promised delivery ETA right back to ${case3Math.modelEta.toFixed(0)} min (close to the true ${case3Math.normalAvg.toFixed(0)}-min dry-weather average). Using an outlier-resistant error rule works the same way.`
          : `Broken raw value! One freak 180-minute highway blizzard drags the everyday delivery estimate up to ${case3Math.modelEta.toFixed(0)} min, far slower than every single normal delivery (22 to 36 min). Click "Cap Extreme Spike (99th Percentile)" above to tame it without deleting the row!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Typo vs. Real Signal (Live Mini-Experiments)
          </span>
        </div>

        <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
          Status:{' '}
          <strong className={appliedFix ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
            {appliedFix ? 'Right Fix Applied' : 'Broken / Raw State'}
          </strong>
        </span>
      </div>

      {/* Case Selector */}
      <div className="p-4 sm:p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose real-world outlier case">
          {CASE_TABS.map((tab) => {
            const active = tab.id === caseId;
            return (
              <button
                key={tab.id}
                type="button"
                aria-pressed={active}
                onClick={() => {
                  setCaseId(tab.id);
                  setAppliedFix(false);
                }}
                className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* Interactive Before <-> Fix Toggle Bar */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
          <span className="text-xs font-medium text-[var(--color-text-muted)]">
            Toggle action:
          </span>
          <div
            className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-xs"
            role="group"
            aria-label="Compare raw mistake against right fix"
          >
            <button
              type="button"
              aria-pressed={!appliedFix}
              onClick={() => setAppliedFix(false)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                !appliedFix
                  ? 'bg-[var(--color-domain-6)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {activeTab.brokenBtn}
            </button>
            <button
              type="button"
              aria-pressed={appliedFix}
              onClick={() => setAppliedFix(true)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                appliedFix
                  ? 'bg-[#4aaa80] text-[#1c1714]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {activeTab.fixedBtn}
            </button>
          </div>
        </div>

        {/* Live Visual SVG Stage */}
        <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
          {caseId === 'typo' && (
            <Case1TypoSvg
              appliedFix={appliedFix}
              slope={case1Math.activeLine.slope}
              intercept={case1Math.activeLine.intercept}
            />
          )}
          {caseId === 'whale' && (
            <Case2WhaleSvg
              appliedFix={appliedFix}
              actualTotal={case2Math.actualTotal}
              forecastTotal={case2Math.forecastTotal}
              accuracyPct={case2Math.accuracyPct}
            />
          )}
          {caseId === 'storm' && (
            <Case3StormSvg
              appliedFix={appliedFix}
              modelEta={case3Math.modelEta}
              normalAvg={case3Math.normalAvg}
            />
          )}
        </div>

        {/* Compact Live Readout Strip */}
        <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 font-mono text-xs text-[var(--color-text-muted)]">
          {caseId === 'typo' && (
            <>
              <span>
                Fitted slope:{' '}
                <strong className={appliedFix ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
                  {case1Math.activeLine.slope >= 0 ? '+' : ''}
                  {case1Math.activeLine.slope.toFixed(2)} mmHg/yr
                </strong>
              </span>
              <span>
                Avg error on real patients:{' '}
                <strong className={appliedFix ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
                  ±{case1Math.avgErr.toFixed(1)} mmHg
                </strong>
              </span>
              <span>
                Origin: <strong className="text-[var(--color-text)]">Data-entry typo (impossible age)</strong>
              </span>
            </>
          )}
          {caseId === 'whale' && (
            <>
              <span>
                Actual revenue: <strong className="text-[var(--color-text)]">$351k</strong>
              </span>
              <span>
                Model forecast:{' '}
                <strong className={appliedFix ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
                  ${Math.round(case2Math.forecastTotal / 1000)}k ({case2Math.accuracyPct}% accurate)
                </strong>
              </span>
              <span>
                Origin: <strong className="text-[var(--color-text)]">Genuine rare VIP signal</strong>
              </span>
            </>
          )}
          {caseId === 'storm' && (
            <>
              <span>
                Dry-weather avg: <strong className="text-[var(--color-text)]">{case3Math.normalAvg.toFixed(0)} min</strong>
              </span>
              <span>
                Model everyday ETA:{' '}
                <strong className={appliedFix ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
                  {case3Math.modelEta.toFixed(0)} min
                </strong>
              </span>
              <span>
                Rows kept: <strong className="text-[var(--color-domain-4)]">12/12 (none deleted)</strong>
              </span>
            </>
          )}
        </div>
      </div>

      {/* Reactive Takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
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

function Case1TypoSvg({
  appliedFix,
  slope,
  intercept,
}: {
  appliedFix: boolean;
  slope: number;
  intercept: number;
}) {
  const pad = { top: 28, right: 32, bottom: 44, left: 60 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const xMin = appliedFix ? 18 : 0;
  const xMax = appliedFix ? 74 : 255;
  const yMin = 104;
  const yMax = 154;

  const sx = (age: number) => Number((pad.left + ((age - xMin) / (xMax - xMin)) * pw).toFixed(1));
  const sy = (bp: number) => Number((pad.top + ((yMax - bp) / (yMax - yMin)) * ph).toFixed(1));

  const xTicks = appliedFix ? [20, 30, 40, 50, 60, 70] : [0, 50, 100, 150, 200, 250];
  const yTicks = [110, 120, 130, 140, 150];

  const lineStartAge = appliedFix ? 21 : 12;
  const lineEndAge = appliedFix ? 70 : 244;
  const lineColor = appliedFix ? 'var(--color-domain-4)' : 'var(--color-domain-6)';

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-auto w-full select-none"
      aria-label="Hospital patient age versus blood pressure scatter plot showing how an Age 240 typo pulls the trend line off course until replaced with median"
    >
      {/* Y grid */}
      {yTicks.map((bp) => (
        <g key={bp}>
          <line x1={pad.left} x2={pad.left + pw} y1={sy(bp)} y2={sy(bp)} stroke="var(--color-border-subtle)" />
          <text
            x={pad.left - 8}
            y={sy(bp) + 4}
            textAnchor="end"
            fontSize="10"
            fontFamily="var(--font-mono)"
            fill="var(--color-text-subtle)"
          >
            {bp}
          </text>
        </g>
      ))}

      {/* X ticks */}
      {xTicks.map((age) => (
        <text
          key={age}
          x={sx(age)}
          y={H - 22}
          textAnchor="middle"
          fontSize="10"
          fontFamily="var(--font-mono)"
          fill="var(--color-text-subtle)"
        >
          {age}
        </text>
      ))}

      {/* Axis Titles */}
      <text x={pad.left + pw / 2} y={H - 5} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
        {appliedFix
          ? 'Patient Age (Years) · Clean zoom after replacing Age 240 with NaN & Median (44)'
          : 'Patient Age (Years) · Age 240 typo drags trend line the wrong way!'}
      </text>
      <text
        x={16}
        y={pad.top + ph / 2}
        textAnchor="middle"
        fontSize="10"
        fill="var(--color-text-muted)"
        transform={`rotate(-90 16 ${pad.top + ph / 2})`}
      >
        Blood Pressure (mmHg)
      </text>

      {/* Fitted Regression Line */}
      <line
        x1={sx(lineStartAge)}
        y1={sy(Math.max(yMin, Math.min(yMax, intercept + slope * lineStartAge)))}
        x2={sx(lineEndAge)}
        y2={sy(Math.max(yMin, Math.min(yMax, intercept + slope * lineEndAge)))}
        stroke={lineColor}
        strokeWidth="3"
        strokeDasharray={appliedFix ? undefined : '6 4'}
      />

      {/* Trend Line Label */}
      <text
        x={appliedFix ? sx(43) : sx(155)}
        y={appliedFix ? sy(146) : sy(133)}
        textAnchor="middle"
        fontSize="10.5"
        fontWeight="700"
        fill={lineColor}
      >
        {appliedFix ? 'Clean Trend (+0.78 mmHg/yr)' : 'Warped Trend (Slopes Down!)'}
      </text>

      {/* Clean patient dots */}
      {CLEAN_PATIENTS.map((p, idx) => (
        <circle
          key={idx}
          cx={sx(p.age)}
          cy={sy(p.bp)}
          r={5.5}
          fill="var(--color-accent)"
          stroke="var(--color-bg)"
          strokeWidth="1.8"
        />
      ))}

      {/* Typo or Imputed dot */}
      {!appliedFix ? (
        <g>
          <circle
            cx={sx(TYPO_PATIENT.rawAge)}
            cy={sy(TYPO_PATIENT.bp)}
            r={12}
            fill="none"
            stroke="var(--color-domain-6)"
            strokeWidth="2.2"
          />
          <circle
            cx={sx(TYPO_PATIENT.rawAge)}
            cy={sy(TYPO_PATIENT.bp)}
            r={6.5}
            fill="var(--color-domain-6)"
            stroke="var(--color-bg)"
            strokeWidth="1.8"
          />
          <text
            x={sx(TYPO_PATIENT.rawAge) - 10}
            y={sy(TYPO_PATIENT.bp) - 16}
            textAnchor="end"
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            fontWeight="700"
            fill="var(--color-domain-6)"
          >
            Age 240 (Typo!)
          </text>
        </g>
      ) : (
        <g>
          <circle
            cx={sx(TYPO_PATIENT.medianAge)}
            cy={sy(TYPO_PATIENT.bp)}
            r={10}
            fill="none"
            stroke="var(--color-domain-4)"
            strokeWidth="2"
            strokeDasharray="3 2"
          />
          <circle
            cx={sx(TYPO_PATIENT.medianAge)}
            cy={sy(TYPO_PATIENT.bp)}
            r={6}
            fill="var(--color-domain-4)"
            stroke="var(--color-bg)"
            strokeWidth="1.8"
          />
          <text
            x={sx(TYPO_PATIENT.medianAge) + 12}
            y={sy(TYPO_PATIENT.bp) + 4}
            textAnchor="start"
            fontSize="10"
            fontFamily="var(--font-mono)"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            Was 240 → NaN → Median 44
          </text>
        </g>
      )}
    </svg>
  );
}

function Case2WhaleSvg({
  appliedFix,
  actualTotal,
  forecastTotal,
  accuracyPct,
}: {
  appliedFix: boolean;
  actualTotal: number;
  forecastTotal: number;
  accuracyPct: number;
}) {
  const padL = 44;
  const padR = 36;
  const pw = W - padL - padR;
  const axisY = 86;

  // Linear x for broken ($0..$265k), Log10 x for fixed ($100..$1M => log10 2..6)
  const sx = (val: number) => {
    if (!appliedFix) {
      return Number((padL + (val / 265000) * pw).toFixed(1));
    }
    const logVal = Math.log10(Math.max(100, val));
    return Number((padL + ((logVal - 2) / (6 - 2)) * pw).toFixed(1));
  };

  const ticks = appliedFix
    ? [
        { val: 100, label: '$100' },
        { val: 1000, label: '$1k' },
        { val: 10000, label: '$10k' },
        { val: 100000, label: '$100k' },
        { val: 1000000, label: '$1M' },
      ]
    : [
        { val: 0, label: '$0' },
        { val: 50000, label: '$50k' },
        { val: 100000, label: '$100k' },
        { val: 150000, label: '$150k' },
        { val: 200000, label: '$200k' },
        { val: 250000, label: '$250k' },
      ];

  const barLeft = 148;
  const barMaxW = 335;
  const forecastBarW = Math.max(8, Math.round((forecastTotal / actualTotal) * barMaxW));

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-auto w-full select-none"
      aria-label="Customer order sizes and monthly revenue forecast comparing deleting VIP whale orders against keeping them on a log scale"
    >
      {/* Top header inside SVG */}
      <text x={padL} y={24} fontSize="11" fontWeight="700" fill="var(--color-text)">
        {appliedFix
          ? 'Order Sizes on Log Scale (Each step is 10x larger, all 10 orders kept)'
          : 'Order Sizes on Linear Scale (8 normal orders crushed left, 2 VIPs deleted!)'}
      </text>

      {/* Axis line */}
      <line x1={padL} x2={padL + pw} y1={axisY} y2={axisY} stroke="var(--color-border)" strokeWidth="2" />

      {ticks.map((t) => (
        <g key={t.label}>
          <line x1={sx(t.val)} x2={sx(t.val)} y1={axisY - 4} y2={axisY + 4} stroke="var(--color-border)" />
          <text
            x={sx(t.val)}
            y={axisY + 20}
            textAnchor="middle"
            fontSize="10"
            fontFamily="var(--font-mono)"
            fill="var(--color-text-subtle)"
          >
            {t.label}
          </text>
        </g>
      ))}

      {/* Order dots */}
      {CUSTOMER_ORDERS.map((o) => {
        const cx = sx(o.value);
        const isDeleted = !appliedFix && o.vip;
        return (
          <g key={o.id}>
            {o.vip && appliedFix && (
              <circle cx={cx} cy={axisY} r={11} fill="none" stroke="var(--color-domain-4)" strokeWidth="2" />
            )}
            <circle
              cx={cx}
              cy={axisY}
              r={o.vip ? 6.5 : 4.5}
              fill={
                o.vip
                  ? appliedFix
                    ? 'var(--color-domain-4)'
                    : 'var(--color-domain-6)'
                  : 'var(--color-accent)'
              }
              fillOpacity={isDeleted ? 0.35 : 1}
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
            {isDeleted && (
              <g stroke="var(--color-domain-6)" strokeWidth="2.4" strokeLinecap="round">
                <line x1={cx - 8} y1={axisY - 8} x2={cx + 8} y2={axisY + 8} />
                <line x1={cx + 8} y1={axisY - 8} x2={cx - 8} y2={axisY + 8} />
              </g>
            )}
            {o.vip && (
              <text
                x={
                  appliedFix
                    ? o.value === 250000
                      ? cx - 4
                      : cx - 6
                    : cx
                }
                y={axisY - 17}
                textAnchor={
                  appliedFix
                    ? o.value === 250000
                      ? 'start'
                      : 'end'
                    : 'middle'
                }
                fontSize="10"
                fontFamily="var(--font-mono)"
                fontWeight="700"
                fill={appliedFix ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
              >
                {o.value === 250000
                  ? appliedFix
                    ? '$250k VIP Kept'
                    : '$250k Deleted!'
                  : appliedFix
                    ? '$92k VIP'
                    : '$92k Deleted!'}
              </text>
            )}
          </g>
        );
      })}

      {/* Divider */}
      <line x1={padL} x2={padL + pw} y1={130} y2={130} stroke="var(--color-border-subtle)" strokeDasharray="4 4" />

      {/* Bottom Revenue Forecast Impact Bars */}
      <text x={padL} y={154} fontSize="11" fontWeight="700" fill="var(--color-text)">
        Monthly Revenue Forecast Impact
      </text>

      {/* Bar 1: Actual */}
      <text x={barLeft - 10} y={182} textAnchor="end" fontSize="10.5" fill="var(--color-text-muted)">
        Actual Revenue
      </text>
      <rect x={barLeft} y={168} width={barMaxW} height={20} rx={5} fill="var(--color-accent)" fillOpacity={0.78} />
      <text
        x={barLeft + barMaxW + 8}
        y={182}
        fontSize="11"
        fontFamily="var(--font-mono)"
        fontWeight="700"
        fill="var(--color-text)"
      >
        $351k
      </text>

      {/* Bar 2: Model Forecast */}
      <text x={barLeft - 10} y={216} textAnchor="end" fontSize="10.5" fill="var(--color-text-muted)">
        Model Forecast
      </text>
      <rect
        x={barLeft}
        y={202}
        width={barMaxW}
        height={20}
        rx={5}
        fill="var(--color-bg-elevated)"
        stroke="var(--color-border-subtle)"
      />
      <rect
        x={barLeft}
        y={202}
        width={forecastBarW}
        height={20}
        rx={5}
        fill={appliedFix ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
      />
      <text
        x={Math.min(barLeft + forecastBarW + 10, barLeft + barMaxW + 8)}
        y={216}
        fontSize="11"
        fontFamily="var(--font-mono)"
        fontWeight="700"
        fill={appliedFix ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
      >
        {appliedFix ? `$338k (${accuracyPct}% accurate)` : `$9k (${accuracyPct}%, VIPs wiped out!)`}
      </text>
    </svg>
  );
}

function Case3StormSvg({
  appliedFix,
  modelEta,
  normalAvg,
}: {
  appliedFix: boolean;
  modelEta: number;
  normalAvg: number;
}) {
  const padL = 36;
  const padR = 36;
  const pw = W - padL - padR;
  const axisY = 148;
  const maxMin = 190;

  const sx = (m: number) => Number((padL + (Math.min(maxMin, Math.max(0, m)) / maxMin) * pw).toFixed(1));
  const etaColor = appliedFix ? 'var(--color-domain-4)' : 'var(--color-domain-6)';

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-auto w-full select-none"
      aria-label="Food delivery durations showing how a 180-minute blizzard skews everyday delivery ETA until capped at the 99th percentile ceiling of 60 minutes"
    >
      {/* Shaded normal dry-weather zone (22 to 36 min) */}
      <rect
        x={sx(20)}
        y={104}
        width={sx(38) - sx(20)}
        height={72}
        rx={6}
        fill="var(--color-accent)"
        fillOpacity={0.14}
        stroke="var(--color-accent)"
        strokeOpacity={0.45}
      />
      <text x={sx(29)} y={193} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-accent-text)">
        Normal pack (22 to 36 min)
      </text>

      {/* Cap line when fixed */}
      {appliedFix && (
        <g>
          <line
            x1={sx(STORM_CAP_MIN)}
            x2={sx(STORM_CAP_MIN)}
            y1={84}
            y2={176}
            stroke="var(--color-domain-5)"
            strokeWidth="2"
            strokeDasharray="4 3"
          />
          <text
            x={sx(STORM_CAP_MIN) + 6}
            y={96}
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-5)"
          >
            99th Percentile Cap (60 min)
          </text>
        </g>
      )}

      {/* Predicted Everyday ETA line */}
      <line
        x1={sx(modelEta)}
        x2={sx(modelEta)}
        y1={42}
        y2={178}
        stroke={etaColor}
        strokeWidth="2.8"
        strokeDasharray="5 3"
      />
      <rect
        x={sx(modelEta) + 8}
        y={32}
        width={appliedFix ? 228 : 262}
        height={24}
        rx={5}
        fill="var(--color-bg-elevated)"
        stroke={etaColor}
      />
      <text
        x={sx(modelEta) + 16}
        y={48}
        fontSize="10.5"
        fontFamily="var(--font-mono)"
        fontWeight="700"
        fill={etaColor}
      >
        {appliedFix
          ? `Everyday ETA: ${modelEta.toFixed(0)} min (Honest!)`
          : `Everyday ETA: ${modelEta.toFixed(0)} min (Too slow vs ${normalAvg.toFixed(0)}!)`}
      </text>

      {/* Main axis */}
      <line x1={padL} x2={padL + pw} y1={axisY} y2={axisY} stroke="var(--color-border)" strokeWidth="2" />

      {[0, 30, 60, 90, 120, 150, 180].map((m) => (
        <text
          key={m}
          x={sx(m)}
          y={H - 22}
          textAnchor="middle"
          fontSize="10"
          fontFamily="var(--font-mono)"
          fill="var(--color-text-subtle)"
        >
          {m} min
        </text>
      ))}
      <text x={W / 2} y={H - 5} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
        Delivery Duration (Minutes) · 11 Normal Days + 1 Real Snowstorm
      </text>

      {/* 11 Normal Delivery Dots */}
      {NORMAL_DELIVERIES.map((m, i) => (
        <circle
          key={i}
          cx={sx(m)}
          cy={axisY}
          r={4.8}
          fill="var(--color-accent)"
          stroke="var(--color-bg)"
          strokeWidth="1.5"
        />
      ))}

      {/* Storm dot: Raw vs Capped */}
      {!appliedFix ? (
        <g>
          {/* Pull arrow from storm toward ETA */}
          <line
            x1={sx(STORM_RAW_MIN) - 14}
            y1={axisY - 26}
            x2={sx(modelEta) + 10}
            y2={axisY - 26}
            stroke="var(--color-domain-6)"
            strokeWidth="1.8"
            strokeDasharray="4 3"
          />
          <text
            x={(sx(STORM_RAW_MIN) + sx(modelEta)) / 2}
            y={axisY - 33}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-domain-6)"
          >
            1 freak blizzard pulls average right
          </text>
          <circle cx={sx(STORM_RAW_MIN)} cy={axisY} r={11} fill="none" stroke="var(--color-domain-6)" strokeWidth="2.2" />
          <circle cx={sx(STORM_RAW_MIN)} cy={axisY} r={6.5} fill="var(--color-domain-6)" stroke="var(--color-bg)" strokeWidth="1.8" />
          <text
            x={sx(STORM_RAW_MIN)}
            y={axisY - 17}
            textAnchor="end"
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            fontWeight="700"
            fill="var(--color-domain-6)"
          >
            180 min Blizzard
          </text>
        </g>
      ) : (
        <g>
          {/* Ghost at 180 min */}
          <circle
            cx={sx(STORM_RAW_MIN)}
            cy={axisY}
            r={6}
            fill="none"
            stroke="var(--color-text-subtle)"
            strokeWidth="1.8"
            strokeDasharray="3 2"
          />
          <text
            x={sx(STORM_RAW_MIN)}
            y={axisY - 14}
            textAnchor="end"
            fontSize="9.5"
            fontFamily="var(--font-mono)"
            fill="var(--color-text-subtle)"
          >
            Was 180 min
          </text>

          {/* Dashed green pull arrow from 180 -> 60 */}
          <line
            x1={sx(STORM_RAW_MIN) - 10}
            y1={axisY}
            x2={sx(STORM_CAP_MIN) + 12}
            y2={axisY}
            stroke="var(--color-domain-4)"
            strokeWidth="2.2"
            strokeDasharray="4 3"
          />
          <polygon
            points={`${sx(STORM_CAP_MIN) + 10},${axisY} ${sx(STORM_CAP_MIN) + 18},${axisY - 4.5} ${sx(STORM_CAP_MIN) + 18},${axisY + 4.5}`}
            fill="var(--color-domain-4)"
          />
          <text
            x={(sx(STORM_RAW_MIN) + sx(STORM_CAP_MIN)) / 2}
            y={axisY - 12}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            Capped at 60 min (row kept!)
          </text>

          {/* Capped dot at 60 */}
          <circle cx={sx(STORM_CAP_MIN)} cy={axisY} r={10} fill="none" stroke="var(--color-domain-4)" strokeWidth="2" />
          <circle cx={sx(STORM_CAP_MIN)} cy={axisY} r={6} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="1.8" />
        </g>
      )}
    </svg>
  );
}
