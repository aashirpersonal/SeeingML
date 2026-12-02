import { useState } from 'react';

type EngineId = 'xgboost' | 'lightgbm' | 'catboost';
type GrowthStep = 1 | 2 | 3;

interface EngineInfo {
  readonly id: EngineId;
  readonly name: string;
  readonly subtitle: string;
  readonly colorVar: string;
  readonly howItGrows: string;
  readonly superpower: string;
  readonly bestFor: string;
  readonly speedPct: number;
  readonly catPct: number;
  readonly safePct: number;
  readonly stepNotes: Record<GrowthStep, string>;
}

const ENGINES: readonly EngineInfo[] = [
  {
    id: 'xgboost',
    name: 'XGBoost',
    subtitle: 'Balanced Level-by-Level',
    colorVar: 'var(--color-accent)',
    howItGrows: 'Fills one full horizontal row of branches (#2 and #3 on Row 2) before growing any branch deeper, keeping the whole tree steady and balanced.',
    superpower: 'Built-in safeguards shrink extreme leaf guesses on tiny noisy groups, and it automatically learns the best branch for blank or missing spreadsheet cells.',
    bestFor: 'Reliable all-purpose default on spreadsheets, Kaggle benchmarks, credit scoring, and business tables with missing values.',
    speedPct: 78,
    catPct: 72,
    safePct: 95,
    stepNotes: {
      1: 'XGBoost Split 1: starts at the top root rule (Hour < 16?) to split the table into two halves.',
      2: 'XGBoost Split 2: expands the left branch on Row 2 (Hour < 8?) while waiting to finish the entire row before going deeper.',
      3: 'XGBoost Full Tree: finishes Row 2 evenly with Split #3 (Temp < 65F?), leaving 4 clean, balanced leaves with capped, safe nudges.',
    },
  },
  {
    id: 'lightgbm',
    name: 'LightGBM',
    subtitle: 'Fastest-Error Branch First',
    colorVar: 'var(--color-domain-3)',
    howItGrows: 'Always splits whichever single leaf still has the biggest remaining error next (leaf-wise growth), skipping quiet leaves that are already accurate.',
    superpower: 'Groups numbers into roughly 256 tidy buckets (histogram binning) instead of checking millions of exact decimal cutoffs, running 5x to 15x faster on giant tables.',
    bestFor: 'Massive tables (100,000 to 50 million rows) and fast experiments. Just set a max depth cap on small tables so one branch does not grow too deep!',
    speedPct: 98,
    catPct: 80,
    safePct: 82,
    stepNotes: {
      1: 'LightGBM Split 1: uses fast 256-bucket histograms for the root split. Notice the left box already has small error, while the right box holds the biggest mistake!',
      2: 'LightGBM Split 2: ignores the quiet left leaf and splits ONLY the single biggest-error box on the right (Rush Hour?), saving huge amounts of work.',
      3: 'LightGBM Full Tree: drills straight down one branch again with Split #3 (Rainy Weather?). Super fast and laser-focused, just watch max depth on tiny datasets!',
    },
  },
  {
    id: 'catboost',
    name: 'CatBoost',
    subtitle: 'Mirror-Image Balanced Rows',
    colorVar: 'var(--color-domain-5)',
    howItGrows: 'Forces every box on the same horizontal row to ask the exact same yes-or-no question (mirror-image symmetric rows), acting like built-in overfit protection.',
    superpower: 'Reads raw text categories like "NYC", "Chicago", or "Rain" directly without manual one-hot encoding spreadsheets, and gives strong accuracy with almost no tuning.',
    bestFor: 'Tables full of text labels (cities, store names, product categories, ad clicks) where you want dependable accuracy right out of the box.',
    speedPct: 74,
    catPct: 98,
    safePct: 94,
    stepNotes: {
      1: 'CatBoost Split 1: reads raw text labels directly (City = "NYC"?) with no manual spreadsheet conversion required.',
      2: 'CatBoost Split 2: locks the entire Row 2 to one mirrored rule (Weather = "Rain"?) so both left and right branches stay perfectly balanced.',
      3: 'CatBoost Full Tree: every leaf follows the exact same sequence of row rules, making the tree fast to evaluate and naturally hard to overfit!',
    },
  },
];

function TreeGrowthDiagram({ engineId, step }: { engineId: EngineId; step: GrowthStep }) {
  if (engineId === 'xgboost') {
    return (
      <svg
        viewBox="0 0 640 252"
        className="h-auto w-full select-none rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
        aria-label={`XGBoost balanced level-by-level tree diagram at split step ${step}`}
      >
        {/* Horizontal level guides */}
        {[
          { label: 'Row 1', y: 37 },
          { label: 'Row 2', y: 107 },
          { label: 'Leaves', y: 182 },
        ].map((row) => (
          <g key={row.label}>
            <line x1={58} x2={622} y1={row.y} y2={row.y} stroke="var(--color-border-subtle)" strokeDasharray="4 4" />
            <text x={14} y={row.y + 4} fontSize="9.5" fontWeight="600" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {row.label}
            </text>
          </g>
        ))}

        {/* Connections Row 1 -> Row 2 */}
        <line x1={342} y1={56} x2={202} y2={88} stroke="var(--color-accent)" strokeWidth="2" />
        <line x1={342} y1={56} x2={482} y2={88} stroke="var(--color-accent)" strokeWidth="2" />

        {/* Connections Row 2 Left -> Leaves */}
        {step >= 2 && (
          <>
            <line x1={202} y1={126} x2={130} y2={162} stroke="var(--color-accent)" strokeWidth="2" />
            <line x1={202} y1={126} x2={274} y2={162} stroke="var(--color-accent)" strokeWidth="2" />
          </>
        )}

        {/* Connections Row 2 Right -> Leaves */}
        {step >= 3 && (
          <>
            <line x1={482} y1={126} x2={410} y2={162} stroke="var(--color-accent)" strokeWidth="2" />
            <line x1={482} y1={126} x2={554} y2={162} stroke="var(--color-accent)" strokeWidth="2" />
          </>
        )}

        {/* Root Node (#1) */}
        <rect x={262} y={18} width={160} height={38} rx={8} fill="var(--color-accent-subtle)" stroke="var(--color-accent)" strokeWidth="2" />
        <text x={342} y={34} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
          Hour &lt; 16?
        </text>
        <text x={342} y={48} textAnchor="middle" fontSize="9.5" fill="var(--color-accent-text)">
          Split #1 (Row 1)
        </text>

        {/* Row 2 Left (#2) */}
        <rect
          x={122}
          y={88}
          width={160}
          height={38}
          rx={8}
          fill={step >= 2 ? 'var(--color-accent-subtle)' : 'var(--color-bg-subtle)'}
          stroke={step >= 2 ? 'var(--color-accent)' : 'var(--color-border)'}
          strokeWidth={step >= 2 ? 2 : 1.4}
          strokeDasharray={step >= 2 ? undefined : '4 3'}
        />
        <text x={202} y={104} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
          {step >= 2 ? 'Hour < 8?' : 'Waiting for #2'}
        </text>
        <text x={202} y={118} textAnchor="middle" fontSize="9.5" fill={step >= 2 ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}>
          {step >= 2 ? 'Split #2 (Row 2 left)' : 'Next branch on Row 2'}
        </text>

        {/* Row 2 Right (#3) */}
        <rect
          x={402}
          y={88}
          width={160}
          height={38}
          rx={8}
          fill={step >= 3 ? 'var(--color-accent-subtle)' : 'var(--color-bg-subtle)'}
          stroke={step >= 3 ? 'var(--color-accent)' : 'var(--color-border)'}
          strokeWidth={step >= 3 ? 2 : 1.4}
          strokeDasharray={step >= 3 ? undefined : '4 3'}
        />
        <text x={482} y={104} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
          {step >= 3 ? 'Temp < 65F?' : 'Waiting for #3'}
        </text>
        <text x={482} y={118} textAnchor="middle" fontSize="9.5" fill={step >= 3 ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}>
          {step >= 3 ? 'Split #3 (Row 2 right)' : 'Completes Row 2 evenly'}
        </text>

        {/* Left Leaves */}
        {step >= 2 && (
          <>
            <rect x={68} y={162} width={124} height={40} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
            <text x={130} y={179} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
              Early Morning
            </text>
            <text x={130} y={194} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
              Safe nudge +12
            </text>

            <rect x={212} y={162} width={124} height={40} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
            <text x={274} y={179} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
              Midday Hours
            </text>
            <text x={274} y={194} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
              Safe nudge -8
            </text>
          </>
        )}

        {/* Right Leaves */}
        {step >= 3 && (
          <>
            <rect x={348} y={162} width={124} height={40} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
            <text x={410} y={179} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
              Cool Evening
            </text>
            <text x={410} y={194} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
              Safe nudge +24
            </text>

            <rect x={492} y={162} width={124} height={40} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
            <text x={554} y={179} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
              Warm Evening
            </text>
            <text x={554} y={194} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
              Safe nudge +38
            </text>
          </>
        )}

        <text x={320} y={236} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
          Balanced Level-by-Level: fills one full row before going deeper (steady, reliable default)
        </text>
      </svg>
    );
  }

  if (engineId === 'lightgbm') {
    return (
      <svg
        viewBox="0 0 640 252"
        className="h-auto w-full select-none rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
        aria-label={`LightGBM leaf-wise fastest-error branch first tree diagram at split step ${step}`}
      >
        {/* Connections Row 1 -> Row 2 */}
        <line x1={266} y1={48} x2={136} y2={70} stroke="var(--color-border)" strokeWidth="1.8" />
        <line x1={266} y1={48} x2={396} y2={70} stroke="var(--color-domain-3)" strokeWidth="2.4" />

        {/* Connections Row 2 Right -> Row 3 */}
        {step >= 2 && (
          <>
            <line x1={396} y1={108} x2={284} y2={128} stroke="var(--color-border)" strokeWidth="1.8" />
            <line x1={396} y1={108} x2={500} y2={128} stroke="var(--color-domain-3)" strokeWidth="2.4" />
          </>
        )}

        {/* Connections Row 3 Right -> Row 4 */}
        {step >= 3 && (
          <>
            <line x1={500} y1={164} x2={426} y2={184} stroke="var(--color-domain-3)" strokeWidth="2.2" />
            <line x1={500} y1={164} x2={566} y2={184} stroke="var(--color-domain-3)" strokeWidth="2.2" />
          </>
        )}

        {/* Root Node (#1) */}
        <rect x={182} y={12} width={168} height={36} rx={8} fill="var(--color-bg-elevated)" stroke="var(--color-domain-3)" strokeWidth="2" />
        <text x={266} y={27} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
          Hour &lt; 16?
        </text>
        <text x={266} y={41} textAnchor="middle" fontSize="9.5" fill="var(--color-domain-3)">
          Split #1 (256 buckets)
        </text>

        {/* Row 2 Left: Quiet Leaf (Stopped early!) */}
        <rect x={54} y={70} width={164} height={38} rx={8} fill="var(--color-bg-subtle)" stroke="var(--color-domain-4)" strokeWidth="1.6" strokeDasharray="4 2" />
        <text x={136} y={86} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-domain-4)">
          Small Error: STOP!
        </text>
        <text x={136} y={100} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
          Skips extra splits (+6)
        </text>

        {/* Row 2 Right: Biggest Error -> Split #2 */}
        <rect
          x={310}
          y={70}
          width={172}
          height={38}
          rx={8}
          fill="var(--color-bg-elevated)"
          stroke={step >= 2 ? 'var(--color-domain-3)' : 'var(--color-domain-5)'}
          strokeWidth="2.2"
        />
        <text x={396} y={86} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
          {step >= 2 ? 'Rush Hour (17 to 18)?' : 'Biggest Error Box!'}
        </text>
        <text x={396} y={100} textAnchor="middle" fontSize="9.5" fill={step >= 2 ? 'var(--color-domain-3)' : 'var(--color-domain-5)'}>
          {step >= 2 ? 'Split #2 (fixed biggest miss)' : 'Chosen next by LightGBM'}
        </text>

        {/* Row 3 Nodes */}
        {step >= 2 && (
          <>
            <rect x={208} y={128} width={152} height={36} rx={8} fill="var(--color-bg-subtle)" stroke="var(--color-domain-4)" strokeWidth="1.6" strokeDasharray="4 2" />
            <text x={284} y={143} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-domain-4)">
              Low Error: STOP!
            </text>
            <text x={284} y={157} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
              Quiet leaf (+14)
            </text>

            <rect
              x={418}
              y={128}
              width={164}
              height={36}
              rx={8}
              fill="var(--color-bg-elevated)"
              stroke={step >= 3 ? 'var(--color-domain-3)' : 'var(--color-domain-5)'}
              strokeWidth="2.2"
            />
            <text x={500} y={143} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
              {step >= 3 ? 'Rainy Weather?' : 'Biggest Error Box!'}
            </text>
            <text x={500} y={157} textAnchor="middle" fontSize="9.5" fill={step >= 3 ? 'var(--color-domain-3)' : 'var(--color-domain-5)'}>
              {step >= 3 ? 'Split #3 (drills deeper!)' : 'Chosen next by LightGBM'}
            </text>
          </>
        )}

        {/* Row 4 Deep Focus Leaves */}
        {step >= 3 && (
          <>
            <rect x={364} y={184} width={124} height={36} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-domain-3)" strokeWidth="1.5" />
            <text x={426} y={199} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
              Dry Peak
            </text>
            <text x={426} y={213} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
              Nudge +41
            </text>

            <rect x={504} y={184} width={124} height={36} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-domain-3)" strokeWidth="1.5" />
            <text x={566} y={199} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
              Wet Peak
            </text>
            <text x={566} y={213} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
              Nudge -19
            </text>
          </>
        )}

        <text x={320} y={242} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
          Fastest-Error Branch First: skips quiet leaves for huge speed (watch max depth on small tables!)
        </text>
      </svg>
    );
  }

  // CatBoost: Mirror-Image Balanced Rows
  return (
    <svg
      viewBox="0 0 640 252"
      className="h-auto w-full select-none rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
      aria-label={`CatBoost mirror-image balanced rows tree diagram at split step ${step}`}
    >
      {/* Row 1 Mirror Rule Band */}
      <rect x={28} y={12} width={584} height={46} rx={10} fill="var(--color-bg-subtle)" stroke="var(--color-domain-5)" strokeOpacity={0.55} strokeDasharray="5 3" />
      <text x={42} y={38} fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-5)">
        ROW 1 RULE
      </text>

      {/* Row 2 Mirror-Lock Band */}
      {step >= 2 && (
        <>
          <rect x={28} y={80} width={584} height={52} rx={10} fill="var(--color-bg-subtle)" stroke="var(--color-domain-5)" strokeOpacity={0.75} strokeWidth="1.6" strokeDasharray="5 3" />
          <text x={42} y={109} fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-5)">
            ROW 2 LOCK
          </text>
        </>
      )}

      {/* Connections Row 1 -> Row 2 */}
      {step >= 2 && (
        <>
          <line x1={342} y1={52} x2={208} y2={86} stroke="var(--color-domain-5)" strokeWidth="2" />
          <line x1={342} y1={52} x2={476} y2={86} stroke="var(--color-domain-5)" strokeWidth="2" />
        </>
      )}

      {/* Connections Row 2 -> Row 3 */}
      {step >= 3 && (
        <>
          <line x1={208} y1={126} x2={130} y2={162} stroke="var(--color-domain-5)" strokeWidth="1.9" />
          <line x1={208} y1={126} x2={274} y2={162} stroke="var(--color-domain-5)" strokeWidth="1.9" />
          <line x1={476} y1={126} x2={410} y2={162} stroke="var(--color-domain-5)" strokeWidth="1.9" />
          <line x1={476} y1={126} x2={554} y2={162} stroke="var(--color-domain-5)" strokeWidth="1.9" />
        </>
      )}

      {/* Root Node (#1) */}
      <rect x={246} y={17} width={192} height={36} rx={8} fill="var(--color-bg-elevated)" stroke="var(--color-domain-5)" strokeWidth="2" />
      <text x={342} y={32} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
        City = &quot;NYC&quot;?
      </text>
      <text x={342} y={46} textAnchor="middle" fontSize="9.5" fill="var(--color-domain-5)">
        Reads text category directly
      </text>

      {/* Row 2 Mirrored Pair */}
      {step >= 2 && (
        <>
          <rect x={128} y={86} width={160} height={40} rx={8} fill="var(--color-bg-elevated)" stroke="var(--color-domain-5)" strokeWidth="2" />
          <text x={208} y={103} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
            Weather = &quot;Rain&quot;?
          </text>
          <text x={208} y={118} textAnchor="middle" fontSize="9.5" fill="var(--color-domain-5)">
            Same rule across row
          </text>

          {/* Mirror bridge pill */}
          <line x1={288} y1={106} x2={396} y2={106} stroke="var(--color-domain-5)" strokeWidth="2" strokeDasharray="3 2" />
          <rect x={300} y={96} width={84} height={20} rx={10} fill="var(--color-domain-5)" />
          <text x={342} y={109} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#ffffff">
            SAME RULE
          </text>

          <rect x={396} y={86} width={160} height={40} rx={8} fill="var(--color-bg-elevated)" stroke="var(--color-domain-5)" strokeWidth="2" />
          <text x={476} y={103} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
            Weather = &quot;Rain&quot;?
          </text>
          <text x={476} y={118} textAnchor="middle" fontSize="9.5" fill="var(--color-domain-5)">
            Same rule across row
          </text>
        </>
      )}

      {/* Row 3 Balanced Mirror Leaves */}
      {step >= 3 && (
        <>
          <rect x={68} y={162} width={124} height={40} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
          <text x={130} y={179} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
            NYC + Dry
          </text>
          <text x={130} y={194} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
            Nudge +32
          </text>

          <rect x={212} y={162} width={124} height={40} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
          <text x={274} y={179} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
            NYC + Rain
          </text>
          <text x={274} y={194} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
            Nudge -14
          </text>

          <rect x={348} y={162} width={124} height={40} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
          <text x={410} y={179} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
            Other + Dry
          </text>
          <text x={410} y={194} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
            Nudge +18
          </text>

          <rect x={492} y={162} width={124} height={40} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.4" />
          <text x={554} y={179} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text)">
            Other + Rain
          </text>
          <text x={554} y={194} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
            Nudge -21
          </text>
        </>
      )}

      <text x={320} y={236} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
        Mirror-Image Balanced Rows: same rule across every box on a level (hard to overfit!)
      </text>
    </svg>
  );
}

export function ModernGbdtsLab() {
  const [selected, setSelected] = useState<EngineId>('xgboost');
  const [step, setStep] = useState<GrowthStep>(3);

  const active = ENGINES.find((e) => e.id === selected) ?? ENGINES[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Inside the Big Three (How Each Library Grows Trees)
          </span>
        </div>

        <span className="text-xs font-medium text-[var(--color-text-muted)]">
          Style: <strong style={{ color: active.colorVar }}>{active.subtitle}</strong>
        </span>
      </div>

      <div className="p-4 sm:p-5">
        <div className="mb-3 text-[11px] text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try this:</strong> Switch between XGBoost, LightGBM, and CatBoost to compare their tree shapes, or step through Splits 1 to 3!
        </div>

        {/* Engine selector */}
        <div className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose Gradient Boosting library">
          {ENGINES.map((e) => {
            const isSelected = e.id === selected;
            return (
              <button
                key={e.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => {
                  setSelected(e.id);
                  setStep(3);
                }}
                className={`min-h-[44px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-left transition-colors ${
                  isSelected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                <div className="text-xs font-bold">{e.name}</div>
                <div className={`text-[11px] ${isSelected ? 'text-white/90' : 'text-[var(--color-text-subtle)]'}`}>
                  {e.subtitle}
                </div>
              </button>
            );
          })}
        </div>

        {/* Interactive tree SVG */}
        <TreeGrowthDiagram engineId={active.id} step={step} />

        {/* Step controls */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap items-center gap-1.5" role="group" aria-label="Step through tree splits">
            {([1, 2, 3] as const).map((s) => (
              <button
                key={s}
                type="button"
                aria-pressed={step === s}
                onClick={() => setStep(s)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                  step === s
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {s === 3 ? 'Full Tree (3 Splits)' : `Split ${s}`}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setStep((s) => (s === 3 ? 1 : ((s + 1) as GrowthStep)))}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
          >
            {step === 3 ? 'Replay Split Order' : 'Next Split →'}
          </button>
        </div>

        {/* Plain-English 3 cards */}
        <div className="mt-4 grid grid-cols-1 gap-2.5 text-xs leading-relaxed md:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="mb-1 text-[11px] font-bold uppercase tracking-wider text-[var(--color-text)]">
              How It Grows Trees
            </div>
            <div className="text-[var(--color-text-muted)]">{active.howItGrows}</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="mb-1 text-[11px] font-bold uppercase tracking-wider text-[var(--color-accent-text)]">
              Superpower
            </div>
            <div className="text-[var(--color-text-muted)]">{active.superpower}</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="mb-1 text-[11px] font-bold uppercase tracking-wider text-[var(--color-domain-4)]">
              Best For
            </div>
            <div className="text-[var(--color-text-muted)]">{active.bestFor}</div>
          </div>
        </div>

        {/* Visual comparison bars */}
        <div className="mt-4 grid grid-cols-1 gap-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 sm:grid-cols-3">
          {[
            { label: 'Speed on Huge Tables', pct: active.speedPct },
            { label: 'Built-In Text Categories', pct: active.catPct },
            { label: 'Overfit Resistance Out of the Box', pct: active.safePct },
          ].map((bar) => (
            <div key={bar.label}>
              <div className="mb-1 flex items-center justify-between gap-2 text-[11px]">
                <span className="text-[var(--color-text-muted)]">{bar.label}</span>
                <span className="font-mono font-semibold text-[var(--color-text)]">{bar.pct}/100</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{ width: `${bar.pct}%`, backgroundColor: active.colorVar }}
                />
              </div>
            </div>
          ))}
        </div>

        {/* Reactive bottom takeaway */}
        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {active.stepNotes[step]}
        </div>
      </div>
    </div>
  );
}
