import { useState } from 'react';

type SymptomId = 'gap' | 'spiky' | 'tiny' | 'evalbug';

interface SymptomSpec {
  id: SymptomId;
  buttonTitle: string;
  diagramTitle: string;
  warningBadge: string;
  fixedBadge: string;
  whatIsHappening: string;
  firstLineFixTitle: string;
  firstLineFixBody: string;
  warningTakeaway: string;
  fixedTakeaway: string;
}

const SYMPTOMS: readonly SymptomSpec[] = [
  {
    id: 'gap',
    buttonTitle: '1. Memorizing Practice Data',
    diagramTitle: 'Practice vs. Validation Exam Error',
    warningBadge: 'Warning: Gap Widening',
    fixedBadge: 'Recovered: Smooth Fit',
    whatIsHappening:
      'Practice accuracy reaches 99%, yet the held-out validation exam stalls at 71%. Oversized weights and cozy neuron cliques memorized practice quirks instead of learning real patterns.',
    firstLineFixTitle: 'Dropout + Weight Decay + Early Stopping',
    firstLineFixBody:
      'Bench random hidden neurons during practice (Dropout), keep weights calm with a gentle brake (Weight Decay), and save the best snapshot as soon as the validation exam stops improving (Early Stopping).',
    warningTakeaway:
      'Warning state (Memorizing Practice Data): practice error drops near zero while validation exam error bends back upward. Click Apply First-Line Fix to watch Dropout, Weight Decay, and Early Stopping pull both curves back together.',
    fixedTakeaway:
      'Recovered with Dropout + Weight Decay + Early Stopping: both curves stay close together, and Early Stopping saves the best validation snapshot (91% exam accuracy) before memorization begins.',
  },
  {
    id: 'spiky',
    buttonTitle: '2. Wild Exploding Signals',
    diagramTitle: 'Signal Strength Across Hidden Layers',
    warningBadge: 'Warning: Signals Spiking',
    fixedBadge: 'Recovered: Centered Near 0',
    whatIsHappening:
      'Small shifts in Layer 1 snowball through deeper layers until hidden signals spike wildly off-center (+11.5, -16.2). Later layers slam into extreme zones and learning stalls.',
    firstLineFixTitle: 'BatchNorm / LayerNorm',
    firstLineFixBody:
      'Insert an automatic volume leveler after each layer to pull signals back to mean 0 and spread 1. Use BatchNorm across image batches, or LayerNorm / RMSNorm inside each single word or token.',
    warningTakeaway:
      'Warning state (Wild Exploding Signals): layer signals swing wildly outside the healthy zone as depth grows from L1 to L6. Click Apply First-Line Fix to place volume levelers between layers.',
    fixedTakeaway:
      'Recovered with BatchNorm / LayerNorm: every hidden layer stays centered cleanly inside the healthy zone around 0, keeping training smooth and steady from Layer 1 to Layer 6.',
  },
  {
    id: 'tiny',
    buttonTitle: '3. Tiny Image Dataset',
    diagramTitle: 'Training Variety from 1 Photo',
    warningBadge: 'Warning: Too Few Examples',
    fixedBadge: 'Recovered: 6x Free Variety',
    whatIsHappening:
      'With only 800 training photos, the network sees the exact same fixed pixel layout over and over, making it far too easy to memorize exact corners and lighting instead of the true object.',
    firstLineFixTitle: 'Data Augmentation',
    firstLineFixBody:
      'Multiply training variety for free by lightly flipping, cropping, tilting, and adding gentle color shifts during practice so the network learns the actual shape from every angle.',
    warningTakeaway:
      'Warning state (Tiny Image Dataset): the network only sees one fixed layout per photo, leaving 5 missing variety slots. Click Apply First-Line Fix to watch Data Augmentation multiply training variety for free.',
    fixedTakeaway:
      'Recovered with Data Augmentation: flips, zoomed crops, gentle tilts, and subtle color shifts turn every single training photo into 6 fresh practice examples without gathering a single new picture.',
  },
  {
    id: 'evalbug',
    buttonTitle: '4. Test Score Suddenly Worse',
    diagramTitle: 'Practice vs. Real Test Mode Switch',
    warningBadge: 'Warning: Still in Practice Mode',
    fixedBadge: 'Recovered: Real Test Mode ON',
    whatIsHappening:
      'Sending the exact same test photo three times gives three jumpy, weaker scores (82%, 54%, 71%). The network was left in practice mode, so Dropout keeps randomly benching neurons during real tests.',
    firstLineFixTitle: 'Turn Off Dropout in Test Mode',
    firstLineFixBody:
      'Switch the trained network into real test mode before deployment. Dropout shuts off so the full squad plays steadily at 1.00x strength, and Batch Normalization switches to its saved running averages.',
    warningTakeaway:
      'Warning state (Test Score Suddenly Worse): leaving Dropout turned on during testing benches different random neurons on every pass, causing identical photos to return noisy scores. Click Apply First-Line Fix to switch into Real Test Mode.',
    fixedTakeaway:
      'Recovered by Turning Off Dropout in Test Mode: all hidden neurons play together steadily and BatchNorm uses its saved running averages, locking onto the exact same confident 94% score every time.',
  },
];

function GapCurveDiagram({ fixed }: { fixed: boolean }) {
  const valColor = fixed ? 'var(--color-domain-4)' : 'var(--color-domain-6)';
  return (
    <svg
      viewBox="0 0 400 226"
      className="h-auto w-full select-none"
      aria-label={
        fixed
          ? 'Line chart after fix showing practice error and validation exam error both staying low together, with an Early Stopping marker at the best snapshot'
          : 'Line chart before fix showing practice error dropping near zero while validation exam error climbs upward, widening the overfitting gap'
      }
    >
      {/* Top legend */}
      <line x1={48} x2={66} y1={17} y2={17} stroke="var(--color-domain-3)" strokeWidth="2.8" strokeLinecap="round" />
      <text x={72} y={20.5} fontSize="10" fontWeight="600" fill="var(--color-text-muted)">
        Practice Error
      </text>

      <line x1={172} x2={190} y1={17} y2={17} stroke={valColor} strokeWidth="2.8" strokeLinecap="round" />
      <text x={196} y={20.5} fontSize="10" fontWeight="600" fill="var(--color-text-muted)">
        Validation Exam
      </text>

      {/* Grid lines */}
      {[70, 110, 150].map((y) => (
        <line
          key={y}
          x1={48}
          x2={382}
          y1={y}
          y2={y}
          stroke="var(--color-border-subtle)"
          strokeDasharray="3 3"
        />
      ))}

      {/* Axes */}
      <line x1={48} x2={382} y1={186} y2={186} stroke="var(--color-border)" />
      <line x1={48} x2={48} y1={34} y2={186} stroke="var(--color-border)" />

      {/* Shaded overfitting gap when unfixed */}
      {!fixed && (
        <path
          d="M 190 120 Q 282 108 374 72 L 374 176 Q 282 172 190 156 Z"
          fill="var(--color-domain-6)"
          fillOpacity={0.14}
        />
      )}

      {/* Practice error curve */}
      <path
        d={
          fixed
            ? 'M 54 56 Q 150 126 248 148 T 374 154'
            : 'M 54 56 Q 140 132 228 164 T 374 176'
        }
        fill="none"
        stroke="var(--color-domain-3)"
        strokeWidth="2.8"
        strokeLinecap="round"
      />

      {/* Validation exam curve */}
      <path
        d={
          fixed
            ? 'M 54 62 Q 150 122 248 139 T 374 142'
            : 'M 54 62 Q 130 126 190 120 Q 282 108 374 72'
        }
        fill="none"
        stroke={valColor}
        strokeWidth="3"
        strokeLinecap="round"
      />

      {/* Early stopping line when fixed */}
      {fixed && (
        <g>
          <line
            x1={276}
            x2={276}
            y1={62}
            y2={186}
            stroke="var(--color-domain-4)"
            strokeWidth="1.6"
            strokeDasharray="4 3"
          />
          <circle cx={276} cy={140} r={5} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="1.8" />
        </g>
      )}

      {/* Callout badge */}
      <rect
        x={fixed ? 192 : 204}
        y={38}
        width={fixed ? 182 : 170}
        height={22}
        rx={6}
        fill="var(--color-bg-elevated)"
        stroke={valColor}
        strokeWidth="1"
      />
      <text
        x={fixed ? 283 : 289}
        y={52.5}
        textAnchor="middle"
        fontSize="10"
        fontWeight="700"
        fill={valColor}
      >
        {fixed ? 'Early Stop: Exam 91% (Best)' : 'Practice 99% vs. Exam 71%'}
      </text>

      {/* Tick labels and axis titles */}
      <text x={58} y={200} textAnchor="start" fontSize="9.5" fill="var(--color-text-subtle)">
        Start
      </text>
      <text x={215} y={200} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
        Mid Training
      </text>
      <text x={374} y={200} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
        Late
      </text>
      <text x={215} y={217} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
        Training Rounds
      </text>
      <text
        x={15}
        y={110}
        textAnchor="middle"
        fontSize="10"
        fontWeight="600"
        fill="var(--color-text-subtle)"
        transform="rotate(-90 15 110)"
      >
        Error Rate
      </text>
    </svg>
  );
}

const SPIKY_RAW = [
  { layer: 'L1', val: '+0.8', h: 9, dir: 1 },
  { layer: 'L2', val: '-1.9', h: 16, dir: -1 },
  { layer: 'L3', val: '+4.2', h: 28, dir: 1 },
  { layer: 'L4', val: '-7.8', h: 40, dir: -1 },
  { layer: 'L5', val: '+11.5', h: 50, dir: 1 },
  { layer: 'L6', val: '-16.2', h: 56, dir: -1 },
] as const;

const SPIKY_FIXED = [
  { layer: 'L1', val: '+0.4', h: 10, dir: 1 },
  { layer: 'L2', val: '-0.3', h: 8, dir: -1 },
  { layer: 'L3', val: '+0.5', h: 12, dir: 1 },
  { layer: 'L4', val: '-0.2', h: 7, dir: -1 },
  { layer: 'L5', val: '+0.3', h: 9, dir: 1 },
  { layer: 'L6', val: '-0.4', h: 10, dir: -1 },
] as const;

function SpikySignalsDiagram({ fixed }: { fixed: boolean }) {
  const y0 = 110;
  const bars = fixed ? SPIKY_FIXED : SPIKY_RAW;
  const barColor = fixed ? 'var(--color-domain-4)' : 'var(--color-domain-6)';
  const xs = [78, 130, 182, 234, 286, 338];

  return (
    <svg
      viewBox="0 0 400 226"
      className="h-auto w-full select-none"
      aria-label={
        fixed
          ? 'Bar chart showing hidden layer signals from L1 to L6 all leveled cleanly near zero inside the healthy zone'
          : 'Bar chart showing hidden layer signals exploding wildly from +0.8 in L1 to -16.2 in L6 outside the healthy zone'
      }
    >
      {/* Top status badge */}
      <rect
        x={48}
        y={8}
        width={fixed ? 222 : 216}
        height={21}
        rx={6}
        fill="var(--color-bg-elevated)"
        stroke={barColor}
        strokeWidth="1"
      />
      <text x={58} y={22} fontSize="10" fontWeight="700" fill={barColor}>
        {fixed ? 'Volume Levelers ON (Mean 0, Spread 1)' : 'Unleveled Signals Exploding by L6!'}
      </text>

      {/* Danger zones when unfixed */}
      {!fixed && (
        <>
          <rect x={48} y={36} width={334} height={24} fill="var(--color-domain-6)" fillOpacity={0.09} />
          <rect x={48} y={160} width={334} height={24} fill="var(--color-domain-6)" fillOpacity={0.09} />
          <text x={376} y={51} textAnchor="end" fontSize="9" fontWeight="700" fill="var(--color-domain-6)">
            Danger Zone
          </text>
        </>
      )}

      {/* Healthy band centered on 0 */}
      <rect x={48} y={88} width={334} height={44} fill="var(--color-domain-4)" fillOpacity={0.13} />
      <text x={376} y={100} textAnchor="end" fontSize="9" fontWeight="700" fill="var(--color-domain-4)">
        Healthy Zone
      </text>

      {/* Zero line and axes */}
      <line x1={48} x2={382} y1={y0} y2={y0} stroke="var(--color-border)" strokeDasharray="3 3" />
      <line x1={48} x2={382} y1={184} y2={184} stroke="var(--color-border)" />
      <line x1={48} x2={48} y1={36} y2={184} stroke="var(--color-border)" />

      <text x={41} y={y0 + 3.5} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
        0
      </text>

      {/* Leveler dividers between layers when fixed */}
      {fixed &&
        [104, 156, 208, 260, 312].map((mx) => (
          <line
            key={mx}
            x1={mx}
            x2={mx}
            y1={76}
            y2={144}
            stroke="var(--color-domain-4)"
            strokeWidth="1.2"
            strokeDasharray="2 3"
            opacity={0.55}
          />
        ))}

      {/* Layer signal bars */}
      {bars.map((b, idx) => {
        const cx = xs[idx];
        const yRect = b.dir > 0 ? y0 - b.h : y0;
        const labelY = b.dir > 0 ? yRect - 5 : yRect + b.h + 11;
        return (
          <g key={b.layer}>
            <rect
              x={cx - 14}
              y={yRect}
              width={28}
              height={b.h}
              rx={3}
              fill={barColor}
              fillOpacity={0.85}
            />
            <text
              x={cx}
              y={labelY}
              textAnchor="middle"
              fontSize="9"
              fontFamily="var(--font-mono)"
              fontWeight="700"
              fill={barColor}
            >
              {b.val}
            </text>
            <text
              x={cx}
              y={199}
              textAnchor="middle"
              fontSize="9.5"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {b.layer}
            </text>
          </g>
        );
      })}

      {/* Axis titles */}
      <text x={215} y={217} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
        Hidden Layers (L1 to L6)
      </text>
      <text
        x={15}
        y={110}
        textAnchor="middle"
        fontSize="10"
        fontWeight="600"
        fill="var(--color-text-subtle)"
        transform="rotate(-90 15 110)"
      >
        Signal Strength
      </text>
    </svg>
  );
}

function SailboatArt({
  skyColor = 'var(--color-domain-3)',
  sailColor = 'var(--color-accent)',
  sunColor = 'var(--color-domain-5)',
}: {
  skyColor?: string;
  sailColor?: string;
  sunColor?: string;
}) {
  return (
    <g>
      <rect x={0} y={0} width={108} height={38} fill={skyColor} fillOpacity={0.22} />
      <rect x={0} y={38} width={108} height={18} fill={skyColor} fillOpacity={0.42} />
      {/* Sun on top-left */}
      <circle cx={20} cy={13} r={6} fill={sunColor} />
      {/* Mast */}
      <line x1={55} y1={9} x2={55} y2={38} stroke="var(--color-text)" strokeWidth="2" />
      {/* Main sail pointing right */}
      <polygon points="57,10 83,35 57,35" fill={sailColor} />
      {/* Small front sail pointing left */}
      <polygon points="53,17 40,35 53,35" fill={sunColor} fillOpacity={0.9} />
      {/* Hull */}
      <polygon points="34,38 82,38 74,47 42,47" fill="var(--color-text)" />
    </g>
  );
}

const AUG_TILES = [
  { label: 'Original', x: 22, y: 34, mode: 'orig' },
  { label: 'Flipped', x: 146, y: 34, mode: 'flip' },
  { label: 'Zoomed Crop', x: 270, y: 34, mode: 'crop' },
  { label: 'Color Shift', x: 22, y: 124, mode: 'color' },
  { label: 'Slight Tilt', x: 146, y: 124, mode: 'tilt' },
  { label: 'Flip + Crop', x: 270, y: 124, mode: 'flipcrop' },
] as const;

function TinyDatasetDiagram({ fixed }: { fixed: boolean }) {
  const statusColor = fixed ? 'var(--color-domain-4)' : 'var(--color-domain-6)';

  return (
    <svg
      viewBox="0 0 400 226"
      className="h-auto w-full select-none"
      aria-label={
        fixed
          ? 'Six photo tiles showing one training image turned into flipped, cropped, color-shifted, tilted, and combined variations through Data Augmentation'
          : 'Grid showing only one fixed training photo tile with five empty missing variety slots'
      }
    >
      <defs>
        {AUG_TILES.map((t, i) => (
          <clipPath key={t.label} id={`reg-aug-clip-${i}`}>
            <rect x={0} y={0} width={108} height={56} rx={5} />
          </clipPath>
        ))}
      </defs>

      {/* Top status bar */}
      <text x={22} y={20} fontSize="10.5" fontWeight="700" fill={statusColor}>
        {fixed
          ? 'After Data Augmentation: 6x Free Practice Variety!'
          : 'Before: 1 Fixed Layout (5 Empty Variety Slots)'}
      </text>

      {AUG_TILES.map((tile, idx) => {
        const showPhoto = fixed || idx === 0;
        return (
          <g key={tile.label} transform={`translate(${tile.x}, ${tile.y})`}>
            <rect
              x={0}
              y={0}
              width={108}
              height={76}
              rx={7}
              fill={showPhoto ? 'var(--color-bg-elevated)' : 'var(--color-bg-subtle)'}
              stroke={showPhoto ? (fixed ? 'var(--color-domain-4)' : 'var(--color-border)') : 'var(--color-border)'}
              strokeWidth={showPhoto ? '1.3' : '1.2'}
              strokeDasharray={showPhoto ? undefined : '4 3'}
            />

            {showPhoto ? (
              <g clipPath={`url(#reg-aug-clip-${idx})`}>
                {tile.mode === 'orig' && <SailboatArt />}
                {tile.mode === 'flip' && (
                  <g transform="translate(108, 0) scale(-1, 1)">
                    <SailboatArt />
                  </g>
                )}
                {tile.mode === 'crop' && (
                  <g transform="translate(-28, -14) scale(1.45)">
                    <SailboatArt />
                  </g>
                )}
                {tile.mode === 'color' && (
                  <SailboatArt
                    skyColor="var(--color-domain-5)"
                    sailColor="var(--color-domain-7)"
                    sunColor="var(--color-domain-4)"
                  />
                )}
                {tile.mode === 'tilt' && (
                  <g transform="rotate(-11 54 28)">
                    <SailboatArt />
                  </g>
                )}
                {tile.mode === 'flipcrop' && (
                  <g transform="translate(124, -10) scale(-1.32, 1.32)">
                    <SailboatArt />
                  </g>
                )}
              </g>
            ) : (
              <g>
                <text
                  x={54}
                  y={34}
                  textAnchor="middle"
                  fontSize="16"
                  fontWeight="700"
                  fill="var(--color-text-subtle)"
                  opacity={0.55}
                >
                  ?
                </text>
              </g>
            )}

            <text
              x={54}
              y={69.5}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="600"
              fill={showPhoto ? 'var(--color-text)' : 'var(--color-text-subtle)'}
            >
              {showPhoto ? tile.label : 'Missing Variety'}
            </text>
          </g>
        );
      })}

      {/* Bottom caption */}
      <text x={200} y={217} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
        {fixed
          ? 'Flips, crops, tilts, and color shifts stop pixel-spot memorization'
          : 'Only 800 fixed photos makes memorizing background pixels too easy'}
      </text>
    </svg>
  );
}

function EvalModeDiagram({ fixed }: { fixed: boolean }) {
  const statusColor = fixed ? 'var(--color-domain-4)' : 'var(--color-domain-6)';
  const runs = fixed
    ? [
        { label: 'Pass #1', score: 94 },
        { label: 'Pass #2', score: 94 },
        { label: 'Pass #3', score: 94 },
      ]
    : [
        { label: 'Pass #1', score: 82 },
        { label: 'Pass #2', score: 54 },
        { label: 'Pass #3', score: 71 },
      ];

  const benched = fixed ? new Set<number>() : new Set<number>([0, 2]);

  return (
    <svg
      viewBox="0 0 400 226"
      className="h-auto w-full select-none"
      aria-label={
        fixed
          ? 'Diagram showing Real Test Mode enabled with Dropout turned off, all 4 neurons active, and the same test photo returning a steady 94% score across all three passes'
          : 'Diagram showing Practice Mode left on during testing with Dropout benching 2 of 4 neurons and the same test photo returning jumpy scores of 82%, 54%, and 71%'
      }
    >
      {/* Top-left: Mode switch panel */}
      <rect
        x={16}
        y={14}
        width={178}
        height={78}
        rx={8}
        fill="var(--color-bg-elevated)"
        stroke={statusColor}
        strokeWidth="1.2"
      />
      <text x={28} y={31} fontSize="9" fontWeight="700" fill="var(--color-text-subtle)">
        MODE SWITCH
      </text>

      {/* Switch track */}
      <rect x={28} y={42} width={48} height={24} rx={12} fill={statusColor} />
      <circle cx={fixed ? 64 : 40} cy={54} r={9} fill="#ffffff" />

      <text x={85} y={51} fontSize="10.5" fontWeight="700" fill={statusColor}>
        {fixed ? 'Real Test Mode' : 'Practice Mode'}
      </text>
      <text x={85} y={66} fontSize="9.5" fill="var(--color-text-muted)">
        {fixed ? 'Dropout OFF' : 'Dropout STILL ON!'}
      </text>

      {/* Top-right: 4 Hidden neurons */}
      <rect
        x={206}
        y={14}
        width={178}
        height={78}
        rx={8}
        fill="var(--color-bg-elevated)"
        stroke="var(--color-border-subtle)"
      />
      <text x={218} y={31} fontSize="9" fontWeight="700" fill="var(--color-text-subtle)">
        HIDDEN NEURONS
      </text>

      {[0, 1, 2, 3].map((i) => {
        const cx = 238 + i * 38;
        const isOff = benched.has(i);
        return (
          <g key={i}>
            <circle
              cx={cx}
              cy={54}
              r={12}
              fill={isOff ? 'var(--color-bg)' : statusColor}
              stroke={isOff ? 'var(--color-domain-6)' : 'var(--color-bg)'}
              strokeWidth="2"
              strokeDasharray={isOff ? '3 2' : undefined}
            />
            {isOff && (
              <text
                x={cx}
                y={58.5}
                textAnchor="middle"
                fontSize="13"
                fontWeight="700"
                fill="var(--color-domain-6)"
              >
                ×
              </text>
            )}
          </g>
        );
      })}
      <text x={295} y={82} textAnchor="middle" fontSize="9" fill="var(--color-text-subtle)">
        {fixed ? '4/4 Full Team + Saved Averages' : 'Randomly Benched on Every Pass'}
      </text>

      {/* Bottom panel: Same test photo sent 3 times */}
      <rect
        x={16}
        y={104}
        width={368}
        height={110}
        rx={8}
        fill="var(--color-bg-elevated)"
        stroke="var(--color-border-subtle)"
      />
      <text x={28} y={123} fontSize="10" fontWeight="700" fill="var(--color-text)">
        Same Test Photo Sent 3 Times
      </text>
      <text x={372} y={123} textAnchor="end" fontSize="10" fontWeight="700" fill={statusColor}>
        {fixed ? 'Steady & Reliable!' : 'Random & Jumpy!'}
      </text>

      {runs.map((r, idx) => {
        const y = 136 + idx * 24;
        const trackW = 228;
        const fillW = Math.round((r.score / 100) * trackW);
        return (
          <g key={r.label}>
            <text x={28} y={y + 11} fontSize="10" fontWeight="600" fill="var(--color-text-muted)">
              {r.label}
            </text>
            <rect x={86} y={y} width={trackW} height={15} rx={4} fill="var(--color-bg)" />
            <rect x={86} y={y} width={fillW} height={15} rx={4} fill={statusColor} fillOpacity={0.85} />
            <text
              x={372}
              y={y + 11.5}
              textAnchor="end"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
              fontWeight="700"
              fill={statusColor}
            >
              {r.score}%
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function RegularisationToolkitLab() {
  const [selected, setSelected] = useState<SymptomId>('gap');
  const [fixed, setFixed] = useState<boolean>(false);

  const active = SYMPTOMS.find((s) => s.id === selected) ?? SYMPTOMS[0];
  const stateColor = fixed ? 'var(--color-domain-4)' : 'var(--color-domain-6)';

  const handleSelectSymptom = (id: SymptomId) => {
    setSelected(id);
    setFixed(false);
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: stateColor }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Diagnose the Training Symptom
          </span>
        </div>

        <div
          className="inline-flex flex-wrap gap-0.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Switch between warning symptom and applied fix"
        >
          <button
            type="button"
            aria-pressed={!fixed}
            onClick={() => setFixed(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              !fixed
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Warning Symptom
          </button>
          <button
            type="button"
            aria-pressed={fixed}
            onClick={() => setFixed(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              fixed
                ? 'bg-[var(--color-domain-4)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Apply Fix
          </button>
        </div>
      </div>

      {/* Body */}
      <div className="p-4 sm:p-5">
        {/* Step 1: 4 Symptom Selector Buttons */}
        <div className="mb-2 text-[11px] font-semibold text-[var(--color-text-subtle)]">
          Step 1: Pick a training symptom, then click Apply First-Line Fix to watch it recover.
        </div>

        <div
          className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-2"
          role="group"
          aria-label="Choose a training symptom to diagnose"
        >
          {SYMPTOMS.map((s) => {
            const isSelected = s.id === selected;
            return (
              <button
                key={s.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => handleSelectSymptom(s.id)}
                className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-left text-xs font-semibold transition-colors ${
                  isSelected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {s.buttonTitle}
              </button>
            );
          })}
        </div>

        {/* Interactive Visual Stage: Mini SVG Diagram + Plain-English Diagnostic Cards */}
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-[1.22fr_1fr]">
          {/* Left: Live SVG Symptom/Fix Diagram */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold text-[var(--color-text)]">{active.diagramTitle}</span>
              <span
                className="rounded px-2 py-0.5 font-mono text-[10px] font-semibold"
                style={{
                  background: 'var(--color-bg-elevated)',
                  color: stateColor,
                }}
              >
                {fixed ? active.fixedBadge : active.warningBadge}
              </span>
            </div>

            {active.id === 'gap' && <GapCurveDiagram fixed={fixed} />}
            {active.id === 'spiky' && <SpikySignalsDiagram fixed={fixed} />}
            {active.id === 'tiny' && <TinyDatasetDiagram fixed={fixed} />}
            {active.id === 'evalbug' && <EvalModeDiagram fixed={fixed} />}
          </div>

          {/* Right: Plain-English What Is Happening + First-Line Fix Cards */}
          <div className="flex flex-col justify-between gap-3">
            <div className="space-y-2.5">
              <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs leading-relaxed">
                <div className="mb-1 text-[11px] font-bold uppercase tracking-wider text-[var(--color-domain-6)]">
                  What Is Happening
                </div>
                <div className="text-[var(--color-text-muted)]">{active.whatIsHappening}</div>
              </div>

              <div
                className="rounded-[var(--radius-lg)] border bg-[var(--color-bg)] p-3.5 text-xs leading-relaxed transition-colors"
                style={{
                  borderColor: fixed ? 'var(--color-domain-4)' : 'var(--color-border-subtle)',
                }}
              >
                <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-[var(--color-domain-4)]">
                    First-Line Fix
                  </span>
                  {fixed && (
                    <span className="rounded bg-[var(--color-bg-elevated)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-domain-4)]">
                      Applied
                    </span>
                  )}
                </div>
                <div className="mb-1 font-semibold text-[var(--color-text)]">
                  {active.firstLineFixTitle}
                </div>
                <div className="text-[var(--color-text-muted)]">{active.firstLineFixBody}</div>
              </div>
            </div>

            <button
              type="button"
              onClick={() => setFixed((prev) => !prev)}
              className={`min-h-[38px] w-full cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                fixed
                  ? 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)] hover:bg-[var(--color-bg-elevated)]'
                  : 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white hover:opacity-90'
              }`}
            >
              {fixed ? 'View Warning Symptom Again' : 'Apply First-Line Fix →'}
            </button>
          </div>
        </div>
      </div>

      {/* Reactive Bottom Takeaway Banner */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {fixed ? active.fixedTakeaway : active.warningTakeaway}
        </div>
      </div>
    </div>
  );
}
