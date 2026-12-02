import { useMemo, useState } from 'react';

type LayerId = 'pixels' | 'edges' | 'parts' | 'concept';

interface LayerInfo {
  readonly id: LayerId;
  readonly stageNum: 1 | 2 | 3 | 4;
  readonly stepLabel: string;
  readonly title: string;
  readonly shortLabel: string;
  readonly what: string;
  readonly analogy: string;
  readonly whyDepthWins: string;
  readonly takeaway: string;
}

const LAYERS: readonly LayerInfo[] = [
  {
    id: 'pixels',
    stageNum: 1,
    stepLabel: 'Layer 1',
    title: 'Raw Pixels',
    shortLabel: 'Pixels',
    what: 'Hundreds of tiny color and brightness squares (numbers from 0 to 255). Looking at one square alone gives zero clue whether this photo shows a bicycle or a cat.',
    analogy: 'Individual alphabet letters scattered across a table.',
    whyDepthWins: 'Trying to jump straight from messy pixels to "bicycle" in one flat layer would force the network to memorize every camera angle and lighting change from scratch.',
    takeaway:
      'Layer 1 only sees raw brightness squares. Click Layer 2 (Simple Edges) to watch neighboring squares combine into tiny slanted and curved strokes!',
  },
  {
    id: 'edges',
    stageNum: 2,
    stepLabel: 'Layer 2',
    title: 'Simple Edges',
    shortLabel: 'Edges',
    what: 'Neurons compare neighboring pixels to spot short curved arcs, slanted diagonal strokes, and flat horizontal lines wherever brightness jumps.',
    analogy: 'Short two-letter chunks ("wh", "ee", "ls").',
    whyDepthWins: 'These simple edge detectors are reusable everywhere: the exact same slanted-line detector helps spot bicycles, street signs, buildings, and trees.',
    takeaway:
      'Layer 2 turns noisy pixels into short curved, slanted, and flat edge strokes. Click Layer 3 (Object Parts) to see edges snap together into recognizable parts!',
  },
  {
    id: 'parts',
    stageNum: 3,
    stepLabel: 'Layer 3',
    title: 'Object Parts',
    shortLabel: 'Parts',
    what: 'Middle neurons group nearby arcs and strokes into complete building blocks: two circular wheels, a triangular metal frame, and curved handlebars.',
    analogy: 'Full meaningful words ("wheel", "frame", "handlebar").',
    whyDepthWins: 'Once this layer learns what a round "wheel" looks like, it reuses that exact same detector for bicycles, scooters, cars, and buses using far fewer weights!',
    takeaway:
      'Layer 3 assembles simple edges into reusable parts (two wheels, a triangular frame, and handlebars). Click Layer 4 (Whole Concept) for the final recognition!',
  },
  {
    id: 'concept',
    stageNum: 4,
    stepLabel: 'Layer 4',
    title: 'Whole Concept',
    shortLabel: 'Bicycle',
    what: 'The final layer simply checks which high-level parts lit up together: 2 circular wheels + a triangular frame + handlebars = Bicycle (98% confident!).',
    analogy: 'Reading the complete sentence ("That is a bicycle!").',
    whyDepthWins: 'Because earlier layers already built clean reusable parts step by step, the top layer can make an easy, accurate decision without memorizing raw pixels.',
    takeaway:
      'Layer 4 combines the detected parts into a glowing "Bicycle (98% confident!)" answer. Stacking layers turns raw pixels into reusable shapes step by step!',
  },
] as const;

// Shared bicycle geometry inside viewBox="0 0 440 248" so all 4 layers align perfectly
const REAR_WHEEL = { cx: 138, cy: 158, r: 42 };
const FRONT_WHEEL = { cx: 302, cy: 158, r: 42 };

function pointToSegDist(px: number, py: number, x1: number, y1: number, x2: number, y2: number): number {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(px - x1, py - y1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function arcPath(cx: number, cy: number, r: number, startDeg: number, endDeg: number): string {
  const rad1 = (startDeg * Math.PI) / 180;
  const rad2 = (endDeg * Math.PI) / 180;
  const x1 = Number((cx + r * Math.cos(rad1)).toFixed(1));
  const y1 = Number((cy + r * Math.sin(rad1)).toFixed(1));
  const x2 = Number((cx + r * Math.cos(rad2)).toFixed(1));
  const y2 = Number((cy + r * Math.sin(rad2)).toFixed(1));
  const largeArc = Math.abs(endDeg - startDeg) > 180 ? 1 : 0;
  return `M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}`;
}

interface PixelCell {
  key: string;
  x: number;
  y: number;
  fill: string;
  opacity: number;
  highlighted: boolean;
}

const FRAME_SEGMENTS: readonly [number, number, number, number][] = [
  [178, 102, 274, 98], // top tube
  [206, 160, 276, 104], // down tube
  [206, 160, 174, 88], // seat tube
  [138, 158, 178, 102], // seatstay
  [138, 158, 206, 160], // chainstay
  [272, 92, 302, 158], // front fork
];

const BAR_SEGMENTS: readonly [number, number, number, number][] = [
  [156, 86, 192, 86], // saddle
  [272, 92, 268, 76], // stem
  [268, 76, 298, 76], // handlebar top
  [298, 76, 302, 92], // handlebar drop
];

const BG_PALETTE = [
  'var(--color-domain-1)',
  'var(--color-domain-3)',
  'var(--color-domain-4)',
  'var(--color-domain-5)',
  'var(--color-domain-2)',
] as const;

const EDGE_ARC_RANGES: readonly [number, number][] = [
  [-155, -118],
  [-92, -55],
  [-28, 10],
  [35, 72],
  [98, 136],
  [160, 194],
];

const SPOKE_ANGLES = [0, 60, 120, 180, 240, 300] as const;

function buildPixelGrid(): PixelCell[] {
  const cells: PixelCell[] = [];
  const cols = 22;
  const rows = 11;
  const x0 = 23;
  const y0 = 28;
  const pitch = 18;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = x0 + c * pitch;
      const y = y0 + r * pitch;
      const cx = x + 8;
      const cy = y + 8;

      const dRear = Math.abs(Math.hypot(cx - REAR_WHEEL.cx, cy - REAR_WHEEL.cy) - REAR_WHEEL.r);
      const dFront = Math.abs(Math.hypot(cx - FRONT_WHEEL.cx, cy - FRONT_WHEEL.cy) - FRONT_WHEEL.r);
      const dWheel = Math.min(dRear, dFront);

      let dFrame = Infinity;
      for (const [x1, y1, x2, y2] of FRAME_SEGMENTS) {
        dFrame = Math.min(dFrame, pointToSegDist(cx, cy, x1, y1, x2, y2));
      }

      let dBar = Infinity;
      for (const [x1, y1, x2, y2] of BAR_SEGMENTS) {
        dBar = Math.min(dBar, pointToSegDist(cx, cy, x1, y1, x2, y2));
      }

      const hash = (c * 7 + r * 13) % 5;
      let fill: string = BG_PALETTE[hash];
      let opacity = r >= 9 ? 0.24 + (hash % 3) * 0.05 : 0.14 + (hash % 3) * 0.05;

      if (dWheel < 10.5) {
        fill = hash % 2 === 0 ? 'var(--color-domain-3)' : 'var(--color-domain-1)';
        opacity = Number((0.92 - dWheel * 0.03).toFixed(2));
      } else if (dBar < 9.5) {
        fill = hash % 2 === 0 ? 'var(--color-accent)' : 'var(--color-domain-7)';
        opacity = Number((0.92 - dBar * 0.03).toFixed(2));
      } else if (dFrame < 9.5) {
        fill = hash % 2 === 0 ? 'var(--color-domain-5)' : 'var(--color-domain-6)';
        opacity = Number((0.92 - dFrame * 0.03).toFixed(2));
      }

      cells.push({
        key: `${c}-${r}`,
        x,
        y,
        fill,
        opacity,
        highlighted: c === 11 && r === 4,
      });
    }
  }
  return cells;
}

export function DeepFeaturesLab() {
  const [selected, setSelected] = useState<LayerId>('pixels');
  const active = LAYERS.find((l) => l.id === selected) ?? LAYERS[0];

  const pixelCells = useMemo(() => buildPixelGrid(), []);

  const badgeTone =
    active.id === 'concept'
      ? 'bg-[var(--color-domain-4)]/20 text-[var(--color-domain-4)]'
      : active.id === 'parts'
        ? 'bg-[var(--color-domain-5)]/20 text-[var(--color-domain-5)]'
        : active.id === 'edges'
          ? 'bg-[var(--color-domain-3)]/20 text-[var(--color-domain-3)]'
          : 'bg-[var(--color-accent)]/20 text-[var(--color-accent-text)]';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Stacking Simple Shapes Into Whole Objects (Deep Layers)
          </span>
        </div>

        <span className={`rounded-full px-3 py-0.5 font-mono text-xs font-semibold ${badgeTone}`}>
          Stage {active.stageNum} of 4: {active.title}
        </span>
      </div>

      <div className="p-4 sm:p-5">
        {/* Guided 4-layer selector */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--color-text-muted)]">
          <span>
            Click from <strong>Layer 1</strong> to <strong>Layer 4</strong> to watch raw pixels build into a full
            bicycle:
          </span>
        </div>

        <div
          className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4"
          role="group"
          aria-label="Choose neural network depth layer"
        >
          {LAYERS.map((l) => {
            const isSelected = l.id === selected;
            return (
              <button
                key={l.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setSelected(l.id)}
                className={`min-h-[48px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-left text-xs transition-colors ${
                  isSelected
                    ? l.id === 'concept'
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                      : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                <span className="block font-mono text-[10px] opacity-85">{l.stepLabel}</span>
                <span className="font-semibold">{l.title}</span>
              </button>
            );
          })}
        </div>

        {/* Visual SVG stage + Plain-English layer breakdown */}
        <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
          {/* Crisp 4-stage visual SVG progression panel */}
          <div className="md:col-span-7">
            <svg
              viewBox="0 0 440 248"
              className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
              aria-label={`Visual diagram of ${active.stepLabel} (${active.title}): ${active.what}`}
            >
              {/* LAYER 1: RAW PIXELS */}
              {active.id === 'pixels' && (
                <g>
                  <text
                    x={220}
                    y={18}
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="600"
                    fill="var(--color-text-muted)"
                  >
                    Camera Grid: 242 Tiny Brightness Squares (0 to 255)
                  </text>

                  {pixelCells.map((cell) => (
                    <rect
                      key={cell.key}
                      x={cell.x}
                      y={cell.y}
                      width={16}
                      height={16}
                      rx={2.5}
                      fill={cell.fill}
                      fillOpacity={cell.opacity}
                      stroke={cell.highlighted ? 'var(--color-text)' : 'none'}
                      strokeWidth={cell.highlighted ? 2 : 0}
                    />
                  ))}

                  <text
                    x={220}
                    y={240}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-subtle)"
                  >
                    Outlined square = just one pixel value (brightness 214)
                  </text>
                </g>
              )}

              {/* LAYER 2: SIMPLE EDGES */}
              {active.id === 'edges' && (
                <g>
                  {/* Very faint pixel grid backdrop to show continuity */}
                  <g opacity={0.14}>
                    {pixelCells.map((cell) => (
                      <rect
                        key={cell.key}
                        x={cell.x}
                        y={cell.y}
                        width={16}
                        height={16}
                        rx={2}
                        fill={cell.fill}
                        fillOpacity={cell.opacity}
                      />
                    ))}
                  </g>

                  {/* Top mini edge-detector key */}
                  <g>
                    <line
                      x1={54}
                      y1={16}
                      x2={70}
                      y2={16}
                      stroke="var(--color-domain-3)"
                      strokeWidth="3"
                      strokeLinecap="round"
                    />
                    <text x={76} y={20} fontSize="10.5" fontWeight="600" fill="var(--color-domain-3)">
                      Curved arcs
                    </text>

                    <line
                      x1={166}
                      y1={20}
                      x2={180}
                      y2={12}
                      stroke="var(--color-domain-5)"
                      strokeWidth="3"
                      strokeLinecap="round"
                    />
                    <text x={186} y={20} fontSize="10.5" fontWeight="600" fill="var(--color-domain-5)">
                      Slanted lines
                    </text>

                    <line
                      x1={288}
                      y1={16}
                      x2={304}
                      y2={16}
                      stroke="var(--color-domain-7)"
                      strokeWidth="3"
                      strokeLinecap="round"
                    />
                    <text x={310} y={20} fontSize="10.5" fontWeight="600" fill="var(--color-domain-7)">
                      Flat edges
                    </text>
                  </g>

                  {/* Broken curved arc detectors around both wheels */}
                  {[REAR_WHEEL, FRONT_WHEEL].map((wheel, wIdx) => (
                    <g key={wIdx}>
                      {EDGE_ARC_RANGES.map(([sDeg, eDeg], idx) => (
                        <path
                          key={idx}
                          d={arcPath(wheel.cx, wheel.cy, wheel.r, sDeg, eDeg)}
                          fill="none"
                          stroke="var(--color-domain-3)"
                          strokeWidth="3.4"
                          strokeLinecap="round"
                        />
                      ))}
                    </g>
                  ))}

                  {/* Disconnected slanted edge detectors along frame struts */}
                  <g stroke="var(--color-domain-5)" strokeWidth="3.4" strokeLinecap="round">
                    {/* Seatstay segments */}
                    <line x1={144} y1={150} x2={157} y2={132} />
                    <line x1={163} y1={123} x2={175} y2={106} />
                    {/* Seat tube segments */}
                    <line x1={201} y1={149} x2={191} y2={126} />
                    <line x1={186} y1={115} x2={177} y2={94} />
                    {/* Down tube segments */}
                    <line x1={214} y1={154} x2={236} y2={136} />
                    <line x1={246} y1={128} x2={268} y2={110} />
                    {/* Front fork segments */}
                    <line x1={276} y1={101} x2={286} y2={123} />
                    <line x1={291} y1={134} x2={299} y2={152} />
                  </g>

                  {/* Disconnected flat horizontal edge detectors */}
                  <g stroke="var(--color-domain-7)" strokeWidth="3.4" strokeLinecap="round">
                    {/* Top tube segments */}
                    <line x1={186} y1={101} x2={216} y2={100} />
                    <line x1={232} y1={99} x2={264} y2={98} />
                    {/* Chainstay segments */}
                    <line x1={152} y1={158} x2={174} y2={159} />
                    <line x1={184} y1={159} x2={200} y2={160} />
                    {/* Saddle + handlebar flat tops */}
                    <line x1={160} y1={86} x2={188} y2={86} />
                    <line x1={272} y1={76} x2={296} y2={76} />
                  </g>

                  {/* Subtle local detector boxes highlighting 3 edge patches */}
                  <g fill="none" stroke="var(--color-text-subtle)" strokeWidth="1" strokeDasharray="3 2" opacity={0.7}>
                    <rect x={100} y={108} width={30} height={30} rx={4} />
                    <rect x={228} y={118} width={32} height={32} rx={4} />
                    <rect x={264} y={64} width={40} height={24} rx={4} />
                  </g>

                  <text
                    x={220}
                    y={236}
                    textAnchor="middle"
                    fontSize="10.5"
                    fill="var(--color-text-muted)"
                  >
                    Edge neurons only spot short local strokes, not full wheels yet
                  </text>
                </g>
              )}

              {/* LAYER 3: OBJECT PARTS */}
              {active.id === 'parts' && (
                <g>
                  {/* Part 1: Two Circular Wheels (Cyan) */}
                  {[REAR_WHEEL, FRONT_WHEEL].map((w, idx) => (
                    <g key={idx}>
                      <circle
                        cx={w.cx}
                        cy={w.cy}
                        r={w.r + 7}
                        fill="var(--color-domain-3)"
                        fillOpacity={0.08}
                        stroke="var(--color-domain-3)"
                        strokeWidth="1.2"
                        strokeDasharray="4 3"
                      />
                      {SPOKE_ANGLES.map((deg) => {
                        const rad = (deg * Math.PI) / 180;
                        return (
                          <line
                            key={deg}
                            x1={w.cx}
                            y1={w.cy}
                            x2={Number((w.cx + w.r * Math.cos(rad)).toFixed(1))}
                            y2={Number((w.cy + w.r * Math.sin(rad)).toFixed(1))}
                            stroke="var(--color-domain-3)"
                            strokeWidth="1.2"
                            strokeOpacity={0.55}
                          />
                        );
                      })}
                      <circle
                        cx={w.cx}
                        cy={w.cy}
                        r={w.r}
                        fill="none"
                        stroke="var(--color-domain-3)"
                        strokeWidth="4"
                      />
                      <circle cx={w.cx} cy={w.cy} r={4.5} fill="var(--color-domain-3)" />
                    </g>
                  ))}

                  {/* Part 2: Triangular Frame (Amber) */}
                  <g>
                    <polygon
                      points="178,102 274,98 206,160"
                      fill="var(--color-domain-5)"
                      fillOpacity={0.18}
                    />
                    <polygon
                      points="138,158 178,102 206,160"
                      fill="var(--color-domain-5)"
                      fillOpacity={0.12}
                    />
                    <g stroke="var(--color-domain-5)" strokeWidth="4.2" strokeLinecap="round" strokeLinejoin="round">
                      <line x1={178} y1={102} x2={274} y2={98} />
                      <line x1={206} y1={160} x2={276} y2={104} />
                      <line x1={206} y1={160} x2={178} y2={102} />
                      <line x1={138} y1={158} x2={178} y2={102} />
                      <line x1={138} y1={158} x2={206} y2={160} />
                    </g>
                    <circle cx={206} cy={160} r={6} fill="var(--color-bg)" stroke="var(--color-domain-5)" strokeWidth="3" />
                  </g>

                  {/* Part 3: Handlebars & Seat (Accent Purple) */}
                  <g stroke="var(--color-accent)" strokeWidth="4.2" strokeLinecap="round" strokeLinejoin="round" fill="none">
                    <line x1={178} y1={102} x2={174} y2={86} />
                    <line x1={156} y1={86} x2={192} y2={86} strokeWidth="5.2" />
                    <line x1={274} y1={98} x2={302} y2={158} strokeWidth="3.6" />
                    <path d="M 274 98 L 268 76 L 292 76 Q 306 76 304 88 Q 302 96 292 96" />
                  </g>

                  {/* Callout badge: 2 Circular Wheels */}
                  <g>
                    <line
                      x1={88}
                      y1={48}
                      x2={116}
                      y2={114}
                      stroke="var(--color-domain-3)"
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                    />
                    <rect
                      x={16}
                      y={24}
                      width={130}
                      height={24}
                      rx={6}
                      fill="var(--color-bg)"
                      stroke="var(--color-domain-3)"
                      strokeWidth="1.5"
                    />
                    <text
                      x={81}
                      y={40}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="700"
                      fill="var(--color-domain-3)"
                    >
                      2 Circular Wheels
                    </text>
                  </g>

                  {/* Callout badge: Handlebars & Seat */}
                  <g>
                    <line
                      x1={342}
                      y1={48}
                      x2={296}
                      y2={72}
                      stroke="var(--color-accent)"
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                    />
                    <rect
                      x={286}
                      y={24}
                      width={136}
                      height={24}
                      rx={6}
                      fill="var(--color-bg)"
                      stroke="var(--color-accent)"
                      strokeWidth="1.5"
                    />
                    <text
                      x={354}
                      y={40}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="700"
                      fill="var(--color-accent-text)"
                    >
                      Handlebars &amp; Seat
                    </text>
                  </g>

                  {/* Callout badge: Triangular Frame */}
                  <g>
                    <line
                      x1={220}
                      y1={214}
                      x2={208}
                      y2={168}
                      stroke="var(--color-domain-5)"
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                    />
                    <rect
                      x={156}
                      y={214}
                      width={128}
                      height={24}
                      rx={6}
                      fill="var(--color-bg)"
                      stroke="var(--color-domain-5)"
                      strokeWidth="1.5"
                    />
                    <text
                      x={220}
                      y={230}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="700"
                      fill="var(--color-domain-5)"
                    >
                      Triangular Frame
                    </text>
                  </g>
                </g>
              )}

              {/* LAYER 4: WHOLE CONCEPT */}
              {active.id === 'concept' && (
                <g>
                  {/* Soft emerald recognition aura behind complete bicycle */}
                  <ellipse cx={220} cy={146} rx={154} ry={74} fill="var(--color-domain-4)" fillOpacity={0.11} />
                  <line
                    x1={76}
                    y1={203}
                    x2={364}
                    y2={203}
                    stroke="var(--color-domain-4)"
                    strokeWidth="2"
                    strokeOpacity={0.3}
                    strokeLinecap="round"
                  />

                  {/* Outer soft glow layer of complete silhouette */}
                  <g
                    fill="none"
                    stroke="var(--color-domain-4)"
                    strokeOpacity={0.25}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <circle cx={REAR_WHEEL.cx} cy={REAR_WHEEL.cy} r={REAR_WHEEL.r} strokeWidth="11" />
                    <circle cx={FRONT_WHEEL.cx} cy={FRONT_WHEEL.cy} r={FRONT_WHEEL.r} strokeWidth="11" />
                    <path
                      d="M 138 158 L 178 102 L 274 98 L 206 160 Z M 206 160 L 174 86 M 274 98 L 302 158 M 274 98 L 268 76 L 292 76 Q 306 76 304 88 Q 302 96 292 96"
                      strokeWidth="10"
                    />
                  </g>

                  {/* Crisp glowing bicycle silhouette */}
                  {[REAR_WHEEL, FRONT_WHEEL].map((w, idx) => (
                    <g key={idx}>
                      {SPOKE_ANGLES.map((deg) => {
                        const rad = (deg * Math.PI) / 180;
                        return (
                          <line
                            key={deg}
                            x1={w.cx}
                            y1={w.cy}
                            x2={Number((w.cx + w.r * Math.cos(rad)).toFixed(1))}
                            y2={Number((w.cy + w.r * Math.sin(rad)).toFixed(1))}
                            stroke="var(--color-domain-4)"
                            strokeWidth="1.4"
                            strokeOpacity={0.65}
                          />
                        );
                      })}
                      <circle
                        cx={w.cx}
                        cy={w.cy}
                        r={w.r}
                        fill="none"
                        stroke="var(--color-domain-4)"
                        strokeWidth="4.6"
                      />
                      <circle cx={w.cx} cy={w.cy} r={5} fill="var(--color-domain-4)" />
                    </g>
                  ))}

                  <g
                    fill="none"
                    stroke="var(--color-domain-4)"
                    strokeWidth="4.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <line x1={178} y1={102} x2={274} y2={98} />
                    <line x1={206} y1={160} x2={276} y2={104} />
                    <line x1={206} y1={160} x2={174} y2={86} />
                    <line x1={138} y1={158} x2={178} y2={102} />
                    <line x1={138} y1={158} x2={206} y2={160} />
                    <line x1={274} y1={98} x2={302} y2={158} />
                    <line x1={156} y1={86} x2={192} y2={86} strokeWidth="6" />
                    <path d="M 274 98 L 268 76 L 292 76 Q 306 76 304 88 Q 302 96 292 96" />
                  </g>
                  <circle cx={206} cy={160} r={7.5} fill="var(--color-bg)" stroke="var(--color-domain-4)" strokeWidth="3.5" />

                  {/* Glowing top recognition pill */}
                  <g>
                    <rect
                      x={104}
                      y={14}
                      width={232}
                      height={30}
                      rx={15}
                      fill="var(--color-bg)"
                      stroke="var(--color-domain-4)"
                      strokeWidth="2"
                    />
                    <circle cx={123} cy={29} r={6} fill="var(--color-domain-4)" />
                    <path
                      d="M 120 29 L 122.2 31.3 L 126.2 26.8"
                      fill="none"
                      stroke="#ffffff"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    <text
                      x={228}
                      y={33}
                      textAnchor="middle"
                      fontSize="12.5"
                      fontWeight="700"
                      fill="var(--color-domain-4)"
                    >
                      Bicycle (98% confident!)
                    </text>
                  </g>

                  {/* Part checklist summary along bottom */}
                  <text
                    x={220}
                    y={230}
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="600"
                    fill="var(--color-domain-4)"
                  >
                    2 Wheels + Triangular Frame + Handlebars = Bicycle!
                  </text>
                </g>
              )}
            </svg>
          </div>

          {/* Plain-English side panel */}
          <div className="flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed md:col-span-5">
            <div className="space-y-2.5">
              <div className="text-[var(--color-text)]">
                <strong>What this layer sees:</strong> {active.what}
              </div>
              <div className="text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-accent-text)]">Everyday analogy:</strong> {active.analogy}
              </div>
              <div className="text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-domain-4)]">Why stacking layers wins:</strong>{' '}
                {active.whyDepthWins}
              </div>
            </div>

            {/* Clean 4-step visual progression bar */}
            <div className="mt-4 border-t border-[var(--color-border-subtle)] pt-3">
              <div className="mb-2 flex items-center justify-between text-[11px]">
                <span className="font-medium text-[var(--color-text-subtle)]">Building Blocks Stacked</span>
                <span className="font-mono font-semibold text-[var(--color-accent-text)]">
                  Step {active.stageNum} of 4
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {LAYERS.map((l) => {
                  const reached = l.stageNum <= active.stageNum;
                  return (
                    <div key={l.id} className="text-center">
                      <div
                        className={`mb-1 h-1.5 w-full rounded-full transition-colors ${
                          reached
                            ? active.id === 'concept'
                              ? 'bg-[var(--color-domain-4)]'
                              : 'bg-[var(--color-accent)]'
                            : 'bg-[var(--color-bg-elevated)]'
                        }`}
                      />
                      <span
                        className={`block text-[10px] font-medium ${
                          l.id === active.id ? 'text-[var(--color-text)]' : 'text-[var(--color-text-subtle)]'
                        }`}
                      >
                        {l.shortLabel}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Reactive plain-English takeaway banner */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div
          aria-live="polite"
          className={`rounded-[var(--radius-md)] border px-3.5 py-2.5 text-xs leading-relaxed ${
            active.id === 'concept'
              ? 'border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/10 text-[var(--color-text)]'
              : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
          }`}
        >
          <span>
            <strong
              className={
                active.id === 'concept' ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-accent-text)]'
              }
            >
              {active.stepLabel} ({active.title}):
            </strong>{' '}
            {active.takeaway}
          </span>
        </div>
      </div>
    </div>
  );
}
