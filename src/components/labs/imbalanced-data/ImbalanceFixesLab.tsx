import { useState } from 'react';

type FixId = 'threshold' | 'weights' | 'smote';

interface FixOption {
  readonly id: FixId;
  readonly label: string;
  readonly recall: number;
  readonly precision: number;
  readonly f1: number;
  readonly riskScoreStatus: string;
  readonly whenToUse: string;
  readonly trapWarning: string;
}

const FIXES: readonly FixOption[] = [
  {
    id: 'threshold',
    label: '1. Threshold Tuning',
    recall: 86,
    precision: 24,
    f1: 38,
    riskScoreStatus: 'Honest (unchanged risk scores)',
    whenToUse:
      'Try this first! Leave training untouched so the model\'s risk percentages stay realistic, then slide the alarm cutoff lower (for example, from 50% down to 15%) so doctors catch more rare cases.',
    trapWarning: 'Choose your alarm cutoff using your validation split, never your sealed test vault.',
  },
  {
    id: 'weights',
    label: '2. Class Weights',
    recall: 88,
    precision: 22,
    f1: 35,
    riskScoreStatus: 'Inflated (pushed upward)',
    whenToUse:
      'During training, tell the model that missing one sick patient counts as a much heavier mistake (such as 10x heavier) than a false alarm on a healthy patient. Fast, clean, and invents zero fake data.',
    trapWarning:
      'Pushes predicted risk percentages higher than reality, so adjust those percentages before showing them directly to doctors.',
  },
  {
    id: 'smote',
    label: '3. SMOTE Oversampling',
    recall: 84,
    precision: 20,
    f1: 32,
    riskScoreStatus: 'Inflated (trained on 50/50 mix)',
    whenToUse:
      'SMOTE (Synthetic Minority Oversampling) picks neighboring rare sick patients during training and blends new synthetic copies in between them so the rare group is harder to ignore.',
    trapWarning:
      'Synthetic copies help only when kept strictly inside your training split, and they still inflate predicted risk percentages because the model practiced on an artificial 50/50 mix.',
  },
];

function ThresholdVisualStrip() {
  const sx = (pct: number) => 50 + (pct / 100) * 540;
  const oldX = sx(50);
  const newX = sx(15);

  const healthyCleared = [6, 10, 12];
  const healthyFlagged = [20, 29, 39];
  const sickNewlyCaught = [24, 34, 45];
  const sickAlreadyCaught = [60, 72, 84];

  return (
    <svg
      viewBox="0 0 640 148"
      className="h-auto w-full select-none"
      aria-label="Diagram showing the alarm cutoff sliding left from 50 percent to 15 percent to catch more rare sick patients without changing training"
    >
      <text x={320} y={17} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--color-text-muted)">
        Leave training untouched · Slide the alarm cutoff left from 50% to 15%
      </text>

      {/* Track regions */}
      <rect x={sx(0)} y={46} width={newX - sx(0)} height={66} rx={4} fill="var(--color-bg-elevated)" />
      <rect x={newX} y={46} width={oldX - newX} height={66} fill="#d4904a" fillOpacity={0.14} />
      <rect x={oldX} y={46} width={sx(100) - oldX} height={66} rx={4} fill="#4aaa80" fillOpacity={0.1} />

      {/* Horizontal score axis */}
      <line x1={sx(0)} x2={sx(100)} y1={112} y2={112} stroke="var(--color-border)" />

      {/* Old 50% cutoff (dashed ghost) */}
      <line x1={oldX} x2={oldX} y1={42} y2={116} stroke="var(--color-text-subtle)" strokeWidth="2" strokeDasharray="5 4" />
      <text x={oldX} y={36} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
        Old 50% cutoff
      </text>

      {/* New 15% cutoff (active amber bar) */}
      <line x1={newX} x2={newX} y1={42} y2={116} stroke="#d4904a" strokeWidth="3" />
      <text x={newX} y={36} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-5)">
        New 15% cutoff
      </text>

      {/* Slide arrow from 50% to 15% */}
      <line x1={oldX - 10} x2={newX + 14} y1={60} y2={60} stroke="#d4904a" strokeWidth="2" />
      <polygon points={`${newX + 8},60 ${newX + 18},55 ${newX + 18},65`} fill="#d4904a" />
      <text x={(oldX + newX) / 2} y={55} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-5)">
        Slide cutoff left
      </text>

      {/* Patient dots */}
      {healthyCleared.map((p) => (
        <circle key={`hc-${p}`} cx={sx(p)} cy={96} r={5} fill="var(--color-text-subtle)" fillOpacity={0.65} />
      ))}
      {healthyFlagged.map((p) => (
        <circle key={`hf-${p}`} cx={sx(p)} cy={98} r={5} fill="#d4904a" fillOpacity={0.85} />
      ))}
      {sickNewlyCaught.map((p) => (
        <g key={`sn-${p}`}>
          <circle cx={sx(p)} cy={78} r={7.5} fill="#4aaa80" fillOpacity={0.22} />
          <circle cx={sx(p)} cy={78} r={5} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="1.5" />
        </g>
      ))}
      {sickAlreadyCaught.map((p) => (
        <circle key={`sa-${p}`} cx={sx(p)} cy={78} r={5} fill="var(--color-domain-4)" />
      ))}

      {/* Zone labels */}
      <text x={(newX + oldX) / 2} y={139} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-domain-4)">
        Newly caught sick patients
      </text>
      <rect x={428} y={51} width={152} height={20} rx={10} fill="var(--color-bg)" stroke="var(--color-domain-4)" strokeWidth="1" />
      <text x={504} y={64} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-4)">
        Risk % stays honest
      </text>

      {/* Axis ticks */}
      {[0, 15, 50, 100].map((v) => (
        <text
          key={v}
          x={sx(v)}
          y={126}
          textAnchor="middle"
          fontSize="9.5"
          fontFamily="var(--font-mono)"
          fill="var(--color-text-subtle)"
        >
          {v}%
        </text>
      ))}
    </svg>
  );
}

function ClassWeightsVisualStrip() {
  return (
    <svg
      viewBox="0 0 640 156"
      className="h-auto w-full select-none"
      aria-label="Diagram comparing a 1x penalty for a false alarm against a 10x heavier penalty for missing a rare sick patient"
    >
      <text x={320} y={18} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--color-text-muted)">
        During training, missing 1 sick patient counts 10× heavier than 1 false alarm
      </text>

      {/* Left Card: 1x False Alarm */}
      <rect x={28} y={32} width={228} height={96} rx={10} fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
      <text x={142} y={53} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
        1 False Alarm (Healthy)
      </text>
      <rect x={131} y={68} width={22} height={28} rx={4} fill="#d4904a" />
      <text x={142} y={86} textAnchor="middle" fontSize="10" fontWeight="700" fill="#1c1714">
        1×
      </text>
      <text x={142} y={115} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-domain-5)">
        Standard mistake weight
      </text>

      {/* Middle comparison */}
      <text x={320} y={76} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text-muted)">
        vs.
      </text>
      <rect x={274} y={85} width={92} height={22} rx={11} fill="var(--color-domain-6)" fillOpacity={0.15} stroke="var(--color-domain-6)" />
      <text x={320} y={99.5} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-6)">
        10× heavier
      </text>

      {/* Right Card: 10x Missed Sick Patient */}
      <rect x={384} y={32} width={228} height={96} rx={10} fill="var(--color-domain-6)" fillOpacity={0.08} stroke="var(--color-domain-6)" />
      <text x={498} y={53} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
        1 Missed Sick Patient
      </text>
      {/* 10 visible weight blocks */}
      {Array.from({ length: 10 }, (_, idx) => (
        <rect
          key={idx}
          x={403 + idx * 19}
          y={68}
          width={15}
          height={28}
          rx={3}
          fill="#c45c5c"
        />
      ))}
      <text x={498} y={115} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-6)">
        10× mistake penalty during training
      </text>

      <text x={320} y={147} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
        Model focuses harder on rare sick clues · Zero synthetic rows invented
      </text>
    </svg>
  );
}

function SmotePipelineVisual({ leaking }: { readonly leaking: boolean }) {
  if (leaking) {
    return (
      <svg
        viewBox="0 0 640 178"
        className="h-auto w-full select-none"
        aria-label="Broken pipeline: running SMOTE before splitting copies near-identical synthetic clones into both Training and Validation, causing a fake 98 percent F1 score"
      >
        {/* Step 1: All 1,000 Scans */}
        <rect x={14} y={40} width={122} height={96} rx={9} fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
        <text x={75} y={60} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text)">
          All 1,000 Scans
        </text>
        {/* Healthy + 3 real sick dots */}
        {[34, 52, 70, 88, 106, 42, 62, 82, 102].map((cx, i) => (
          <circle key={i} cx={cx} cy={i < 5 ? 80 : 96} r={3.5} fill="var(--color-text-subtle)" fillOpacity={0.45} />
        ))}
        <circle cx={46} cy={116} r={4.5} fill="#c45c5c" />
        <circle cx={75} cy={112} r={4.5} fill="#c45c5c" />
        <circle cx={104} cy={118} r={4.5} fill="#c45c5c" />
        <text x={75} y={131} textAnchor="middle" fontSize="9" fill="var(--color-text-subtle)">
          10 real sick
        </text>

        {/* Arrow 1 -> 2 */}
        <line x1={138} x2={166} y1={88} y2={88} stroke="var(--color-domain-6)" strokeWidth="2" />
        <polygon points="170,88 162,83 162,93" fill="var(--color-domain-6)" />

        {/* Step 2: Run SMOTE First (Wrong Order!) */}
        <rect x={172} y={32} width={162} height={112} rx={9} fill="#c45c5c" fillOpacity={0.1} stroke="#c45c5c" strokeWidth="1.5" />
        <text x={253} y={52} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-6)">
          1. Run SMOTE First!
        </text>
        <text x={253} y={66} textAnchor="middle" fontSize="9" fill="var(--color-text-muted)">
          Blends clones between sick dots
        </text>
        {/* Real dots + dashed synthetic clone bridges */}
        <line x1={202} y1={96} x2={253} y2={86} stroke="#d4904a" strokeDasharray="3 2" strokeWidth="1.5" />
        <line x1={253} y1={86} x2={304} y2={102} stroke="#d4904a" strokeDasharray="3 2" strokeWidth="1.5" />
        <line x1={202} y1={96} x2={304} y2={102} stroke="#d4904a" strokeDasharray="3 2" strokeWidth="1.5" />
        <circle cx={202} cy={96} r={5} fill="#c45c5c" />
        <circle cx={253} cy={86} r={5} fill="#c45c5c" />
        <circle cx={304} cy={102} r={5} fill="#c45c5c" />
        {/* Synthetic clones */}
        <circle cx={227} cy={91} r={4.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="1.2" />
        <circle cx={278} cy={94} r={4.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="1.2" />
        <circle cx={253} cy={99} r={4.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="1.2" />
        <text x={253} y={132} textAnchor="middle" fontSize="9" fontWeight="600" fill="var(--color-domain-5)">
          ● Real sick · ● Synthetic clones
        </text>

        {/* Fork arrows to Train and Validation */}
        <path d="M 336 74 L 372 48" fill="none" stroke="#c45c5c" strokeWidth="2" />
        <polygon points="376,45 366,46 372,54" fill="#c45c5c" />
        <path d="M 336 102 L 372 128" fill="none" stroke="#c45c5c" strokeWidth="2" />
        <polygon points="376,131 372,122 366,130" fill="#c45c5c" />

        {/* Step 3a: Training Split */}
        <rect x={378} y={14} width={246} height={64} rx={9} fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
        <text x={392} y={33} textAnchor="start" fontSize="10.5" fontWeight="700" fill="var(--color-text)">
          2a. Training Split (Practice)
        </text>
        <circle cx={402} cy={55} r={4.5} fill="#c45c5c" />
        <circle cx={422} cy={55} r={4.5} fill="#d4904a" />
        <circle cx={442} cy={55} r={4.5} fill="#c45c5c" />
        <circle cx={462} cy={55} r={4.5} fill="#d4904a" />
        <text x={480} y={58} textAnchor="start" fontSize="9.5" fill="var(--color-text-muted)">
          Memorizes synthetic clones
        </text>

        {/* Leak bridge between Train and Validation */}
        <line x1={442} x2={442} y1={78} y2={100} stroke="#c45c5c" strokeWidth="2" strokeDasharray="3 2" />
        <polygon points="442,102 437,94 447,94" fill="#c45c5c" />
        <rect x={456} y={81} width={144} height={18} rx={9} fill="#c45c5c" />
        <text x={528} y={93} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#ffffff">
          LEAK: Clones in both!
        </text>

        {/* Step 3b: Validation Split (LEAKED!) */}
        <rect x={378} y={102} width={246} height={64} rx={9} fill="#c45c5c" fillOpacity={0.12} stroke="#c45c5c" strokeWidth="1.8" strokeDasharray="5 3" />
        <text x={392} y={121} textAnchor="start" fontSize="10.5" fontWeight="700" fill="var(--color-domain-6)">
          2b. Validation Split (Leaked!)
        </text>
        <circle cx={402} cy={144} r={4.5} fill="#d4904a" />
        <circle cx={422} cy={144} r={4.5} fill="#d4904a" />
        <circle cx={442} cy={144} r={4.5} fill="#c45c5c" />
        <rect x={464} y={133} width={146} height={22} rx={6} fill="var(--color-bg)" stroke="#c45c5c" />
        <text x={537} y={147.5} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-6)">
          Fake 98% F1 (True: 32%)
        </text>
      </svg>
    );
  }

  return (
    <svg
      viewBox="0 0 640 178"
      className="h-auto w-full select-none"
      aria-label="Safe pipeline: splitting data first keeps synthetic SMOTE clones strictly inside Training so Validation stays 100 percent real and honest"
    >
      {/* Step 1: All 1,000 Scans */}
      <rect x={14} y={40} width={122} height={96} rx={9} fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
      <text x={75} y={60} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text)">
        All 1,000 Scans
      </text>
      {[34, 52, 70, 88, 106, 42, 62, 82, 102].map((cx, i) => (
        <circle key={i} cx={cx} cy={i < 5 ? 80 : 96} r={3.5} fill="var(--color-text-subtle)" fillOpacity={0.45} />
      ))}
      <circle cx={46} cy={116} r={4.5} fill="#c45c5c" />
      <circle cx={75} cy={112} r={4.5} fill="#c45c5c" />
      <circle cx={104} cy={118} r={4.5} fill="#c45c5c" />
      <text x={75} y={131} textAnchor="middle" fontSize="9" fill="var(--color-text-subtle)">
        10 real sick
      </text>

      {/* Fork: 1. Split First! */}
      <text x={166} y={91} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-4)">
        1. Split
      </text>
      <text x={166} y={102} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-4)">
        First!
      </text>
      <path d="M 138 72 L 192 48" fill="none" stroke="var(--color-domain-4)" strokeWidth="2" />
      <polygon points="196,46 186,46 190,54" fill="var(--color-domain-4)" />
      <path d="M 138 104 L 192 132" fill="none" stroke="var(--color-domain-4)" strokeWidth="2" />
      <polygon points="196,134 190,125 186,134" fill="var(--color-domain-4)" />

      {/* Top Row: Training Split -> SMOTE Inside Training Only */}
      <rect x={198} y={14} width={132} height={66} rx={9} fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
      <text x={264} y={33} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text)">
        Training Split
      </text>
      <circle cx={234} cy={55} r={4.5} fill="#c45c5c" />
      <circle cx={264} cy={55} r={4.5} fill="#c45c5c" />
      <circle cx={294} cy={55} r={4.5} fill="var(--color-text-subtle)" fillOpacity={0.55} />
      <text x={264} y={72} textAnchor="middle" fontSize="9" fill="var(--color-text-subtle)">
        Practice patients
      </text>

      {/* Arrow Train -> SMOTE */}
      <line x1={332} x2={358} y1={47} y2={47} stroke="var(--color-domain-4)" strokeWidth="2" />
      <polygon points="362,47 354,42 354,52" fill="var(--color-domain-4)" />

      {/* Box 3a: SMOTE Inside Training Only */}
      <rect x={364} y={14} width={260} height={66} rx={9} fill="#4aaa80" fillOpacity={0.1} stroke="var(--color-domain-4)" strokeWidth="1.5" />
      <text x={494} y={33} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-4)">
        2. Run SMOTE Inside Training Only
      </text>
      <circle cx={392} cy={55} r={4.5} fill="#c45c5c" />
      <circle cx={412} cy={55} r={4.5} fill="#d4904a" />
      <circle cx={432} cy={55} r={4.5} fill="#c45c5c" />
      <circle cx={452} cy={55} r={4.5} fill="#d4904a" />
      <text x={468} y={58} textAnchor="start" fontSize="9.5" fill="var(--color-text-muted)">
        Clones stay strictly in practice
      </text>

      {/* Clean split barrier line */}
      <line x1={198} x2={624} y1={91} y2={91} stroke="var(--color-domain-4)" strokeDasharray="6 4" strokeWidth="1.5" />
      <rect x={320} y={82} width={188} height={18} rx={9} fill="var(--color-bg)" stroke="var(--color-domain-4)" />
      <text x={414} y={94} textAnchor="middle" fontSize="9" fontWeight="700" fill="var(--color-domain-4)">
        Sealed wall · Zero clones cross
      </text>

      {/* Bottom Row: Clean Validation Split */}
      <rect x={198} y={104} width={426} height={62} rx={9} fill="#4aaa80" fillOpacity={0.12} stroke="var(--color-domain-4)" strokeWidth="1.8" />
      <text x={214} y={124} textAnchor="start" fontSize="10.5" fontWeight="700" fill="var(--color-domain-4)">
        Validation Split (100% Real Unseen Patients · Zero Synthetic Clones)
      </text>
      {[224, 244, 264, 284, 304, 324].map((cx) => (
        <circle key={cx} cx={cx} cy={146} r={4} fill="var(--color-text-subtle)" fillOpacity={0.55} />
      ))}
      <circle cx={348} cy={146} r={4.5} fill="#c45c5c" />
      <text x={364} y={149} textAnchor="start" fontSize="9.5" fill="var(--color-text-muted)">
        Real cases only
      </text>
      <rect x={476} y={134} width={134} height={22} rx={6} fill="var(--color-bg)" stroke="var(--color-domain-4)" />
      <text x={543} y={148.5} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-4)">
        Honest 32% F1
      </text>
    </svg>
  );
}

export function ImbalanceFixesLab() {
  const [activeId, setActiveId] = useState<FixId>('threshold');
  // Starts broken on Tab 3 so students trigger the "aha!" fix themselves
  const [smoteLeak, setSmoteLeak] = useState(true);

  const current = FIXES.find((f) => f.id === activeId) ?? FIXES[0];
  const isLeaking = activeId === 'smote' && smoteLeak;

  const shownRecall = isLeaking ? 99 : current.recall;
  const shownPrec = isLeaking ? 97 : current.precision;
  const shownF1 = isLeaking ? 98 : current.f1;

  const headerStatus = isLeaking ? 'Leaked! (fake clones in validation)' : current.riskScoreStatus;

  const reaction =
    activeId === 'threshold'
      ? 'Best first step! Lowering the alarm cutoff from 50% to 15% lifts Recall to 86% and F1 to 38% while keeping every predicted risk percentage honest.'
      : activeId === 'weights'
        ? 'Extra mistake penalties (10x heavier on missed sick patients) push Recall to 88% without inventing fake patients, though raw risk percentages shift upward.'
        : isLeaking
          ? 'Sneaky leak alert! Running SMOTE before splitting copied synthetic clones into BOTH Training and Validation, faking a 98% F1 score while real unseen F1 is still 32%. Click "Safe: SMOTE Inside Training Only" above to fix it!'
          : 'Fixed! Splitting FIRST and running SMOTE (Synthetic Minority Oversampling) strictly inside Training keeps Validation 100% real, revealing the honest 32% F1 score.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Comparing Real Imbalance Fixes (1% Rare Clinic)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Risk Scores:{' '}
          <strong className={isLeaking ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-text)]'}>
            {headerStatus}
          </strong>
        </span>
      </div>

      {/* Strategy Tabs */}
      <div className="p-4 sm:p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose class imbalance fix">
          {FIXES.map((fix) => {
            const selected = fix.id === activeId;
            return (
              <button
                key={fix.id}
                type="button"
                aria-pressed={selected}
                onClick={() => {
                  setActiveId(fix.id);
                  if (fix.id === 'smote') setSmoteLeak(true);
                }}
                className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                  selected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {fix.label}
              </button>
            );
          })}
        </div>

        {/* SMOTE leak interactive toggle when SMOTE tab active */}
        {activeId === 'smote' && (
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/45 bg-[var(--color-domain-5)]/10 p-3">
            <span className="text-xs font-medium text-[var(--color-text)]">
              Compare SMOTE (Synthetic Minority Oversampling) order:
            </span>
            <div
              className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
              role="group"
              aria-label="Choose SMOTE pipeline order"
            >
              <button
                type="button"
                aria-pressed={smoteLeak}
                onClick={() => setSmoteLeak(true)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  smoteLeak
                    ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Broken: SMOTE Before Split
              </button>
              <button
                type="button"
                aria-pressed={!smoteLeak}
                onClick={() => setSmoteLeak(false)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  !smoteLeak
                    ? 'bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Safe: SMOTE Inside Training Only
              </button>
            </div>
          </div>
        )}

        {/* Crisp Visual Diagram Strip per Tab */}
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          {activeId === 'threshold' && <ThresholdVisualStrip />}
          {activeId === 'weights' && <ClassWeightsVisualStrip />}
          {activeId === 'smote' && <SmotePipelineVisual leaking={smoteLeak} />}
        </div>

        {/* Metric Cards */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Recall (Sick Caught)
            </div>
            <div className="mt-0.5 font-mono text-xl font-bold text-[var(--color-domain-4)]">
              {shownRecall}%
            </div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Precision (Alarm Accuracy)
            </div>
            <div className="mt-0.5 font-mono text-xl font-bold text-[var(--color-domain-5)]">{shownPrec}%</div>
          </div>
          <div
            className={`rounded-[var(--radius-md)] border p-3 ${
              isLeaking
                ? 'border-[var(--color-domain-6)]/60 bg-[var(--color-domain-6)]/10'
                : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)]'
            }`}
          >
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Validation F1 Score
            </div>
            <div
              className={`mt-0.5 font-mono text-xl font-bold ${
                isLeaking ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-accent-text)]'
              }`}
            >
              {shownF1}%{isLeaking ? ' (Fake!)' : ''}
            </div>
            {isLeaking && (
              <div className="mt-0.5 text-[10.5px] font-medium text-[var(--color-domain-6)]">
                True unseen F1 is still only 32%
              </div>
            )}
          </div>
        </div>

        {/* Plain-English Details */}
        <div className="mt-4 space-y-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="text-[var(--color-text)]">
            <strong>How it works:</strong> {current.whenToUse}
          </div>
          <div className="text-[var(--color-text-muted)]">
            <strong className={isLeaking ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-5)]'}>
              Watch out:
            </strong>{' '}
            {isLeaking
              ? 'Running SMOTE before splitting copied near-identical synthetic clones of the same 10 rare patients into BOTH Training and Validation, inflating validation F1 to a fake 98% while true unseen F1 stays stuck at 32%!'
              : current.trapWarning}
          </div>
        </div>
      </div>

      {/* Reactive Takeaway Banner */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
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
