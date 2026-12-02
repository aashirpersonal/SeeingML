import { useId, useState } from 'react';

const W = 560;
const H = 304;
const CX = 280;
const CY = 166;
const SCALE = 27; // 27px per grid unit (unit circle diameter = 54px)

type VectorPresetId = '3_4' | '3_-4' | '-2_5';
type RulerId = 'l2' | 'l1' | 'unit';

interface VectorPreset {
  id: VectorPresetId;
  label: string;
  x: number;
  y: number;
}

const VECTORS: readonly VectorPreset[] = [
  { id: '3_4', label: 'v = [3, 4]', x: 3, y: 4 },
  { id: '3_-4', label: 'v = [3, -4]', x: 3, y: -4 },
  { id: '-2_5', label: 'v = [-2, 5]', x: -2, y: 5 },
] as const;

const RULERS: readonly {
  id: RulerId;
  label: string;
  mlTitle: string;
  mlUse: string;
}[] = [
  {
    id: 'l2',
    label: '1. Straight-Line (L2)',
    mlTitle: 'Measuring distance',
    mlUse: 'Finding straight-line closeness between data points or checking how far a prediction is from the true answer.',
  },
  {
    id: 'l1',
    label: '2. City-Block (L1)',
    mlTitle: 'Keeping numbers simple',
    mlUse: 'Counting total grid steps cleanly and encouraging a model to shrink unneeded weights all the way down to zero.',
  },
  {
    id: 'unit',
    label: '3. Unit Vector (Length = 1)',
    mlTitle: 'Comparing direction only',
    mlUse: 'Matching items by direction alone (like a short review and a long article on the same topic), turning their Dot Product into Cosine Similarity.',
  },
] as const;

function shortenEnd(x1: number, y1: number, x2: number, y2: number, trim: number) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len <= trim) return { x: x1, y: y1, len };
  const ratio = (len - trim) / len;
  return {
    x: Number((x1 + dx * ratio).toFixed(1)),
    y: Number((y1 + dy * ratio).toFixed(1)),
    len,
  };
}

function fmtSq(n: number) {
  return n < 0 ? `(${n})^2` : `${n}^2`;
}

export function VectorNormsMlLab() {
  const [vecId, setVecId] = useState<VectorPresetId>('3_4');
  const [ruler, setRuler] = useState<RulerId>('l2');

  const uid = useId().replace(/:/g, '');
  const arrowL2Id = `norm-l2-${uid}`;
  const arrowL1Id = `norm-l1-${uid}`;
  const arrowUnitId = `norm-unit-${uid}`;
  const arrowRefId = `norm-ref-${uid}`;

  const vec = VECTORS.find((item) => item.id === vecId) ?? VECTORS[0];
  const activeRuler = RULERS.find((r) => r.id === ruler) ?? RULERS[0];

  const sqSum = vec.x * vec.x + vec.y * vec.y;
  const l2 = Math.hypot(vec.x, vec.y);
  const l1 = Math.abs(vec.x) + Math.abs(vec.y);
  const ux = vec.x / l2;
  const uy = vec.y / l2;

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const tipX = sx(vec.x);
  const tipY = sy(vec.y);
  const unitTipX = sx(ux);
  const unitTipY = sy(uy);

  const diagShaft = shortenEnd(CX, CY, tipX, tipY, 7.5);
  const l1HorizShaft = shortenEnd(CX, CY, tipX, CY, 7.5);
  const l1VertShaft = shortenEnd(tipX, CY, tipX, tipY, 7.5);
  const unitShaft = shortenEnd(CX, CY, unitTipX, unitTipY, 6.5);

  const cornerSize = 8;
  const cornerX = vec.x > 0 ? tipX - cornerSize : tipX;
  const cornerY = vec.y > 0 ? CY - cornerSize : CY;

  // Collision-free label coordinates tailored to each quadrant
  const isRight = vec.x > 0;
  const isUp = vec.y > 0;

  const tipLabelX = isRight ? tipX + 12 : tipX - 12;
  const tipLabelY = vec.y >= 5 ? tipY + 8 : vec.y <= -4 ? tipY + 2 : tipY + 4;
  const tipAnchor = isRight ? 'start' : 'end';

  const midDiagX = (CX + tipX) / 2;
  const midDiagY = (CY + tipY) / 2;
  const l2LabelX = isRight ? midDiagX - 14 : midDiagX + 14;
  const l2LabelY = isUp ? midDiagY - 6 : midDiagY + 12;
  const l2Anchor = isRight ? 'end' : 'start';

  const unitCalloutX = isRight ? unitTipX + 28 : unitTipX - 28;
  const unitCalloutY = isUp ? unitTipY - 12 : unitTipY + 16;
  const unitCalloutAnchor = isRight ? 'start' : 'end';

  const circleLabelX = isRight ? CX - SCALE - 8 : CX + SCALE + 8;
  const circleLabelY = isUp ? CY + SCALE + 8 : CY - SCALE - 4;
  const circleLabelAnchor = isRight ? 'end' : 'start';

  const formulaText =
    ruler === 'l2'
      ? `sqrt(${fmtSq(vec.x)} + ${fmtSq(vec.y)}) = sqrt(${sqSum}) = ${l2.toFixed(2)}`
      : ruler === 'l1'
        ? `|${vec.x}| + |${vec.y}| = ${Math.abs(vec.x)} + ${Math.abs(vec.y)} = ${l1.toFixed(2)}`
        : `[${vec.x} / ${l2.toFixed(2)}, ${vec.y} / ${l2.toFixed(2)}] = [${ux.toFixed(2)}, ${uy.toFixed(2)}]`;

  const takeaway = (() => {
    if (vec.id === '3_-4') {
      if (ruler === 'l2') {
        return 'Even though -4 walks South, squaring (-4)^2 gives +16. So Straight-Line length L2 = sqrt(9 + 16) = 5.00, the exact same crow-flies distance as [3, 4].';
      }
      if (ruler === 'l1') {
        return 'A city taxi cannot travel negative distance: walking 4 blocks South still counts as 4 full blocks! Adding absolute steps gives City-Block length L1 = |3| + |-4| = 3 + 4 = 7.00, longer than the 5.00 straight shortcut.';
      }
      return 'Dividing [3, -4] by its straight-line length 5.00 shrinks it onto the green Unit Circle at [0.60, -0.80]. It keeps the exact same South-East direction while setting its length to 1.00.';
    }
    if (vec.id === '3_4') {
      if (ruler === 'l2') {
        return 'Straight-Line (L2) measures the direct crow-flies shortcut from [0, 0] to [3, 4]: sqrt(3^2 + 4^2) = sqrt(25) = 5.00 blocks.';
      }
      if (ruler === 'l1') {
        return 'City-Block (L1) follows the street grid East then North: |3| + |4| = 7.00 blocks, always at least as long as the 5.00 diagonal shortcut.';
      }
      return 'Dividing every slot of [3, 4] by its L2 length 5.00 lands on the green Unit Circle at [0.60, 0.80] with length 1.00, pointing the exact same way. Even a doubled arrow [6, 8] shrinks to the exact same [0.60, 0.80]!';
    }
    if (ruler === 'l2') {
      return 'Straight-Line (L2) squares both coordinates (turning (-2)^2 into +4): sqrt(4 + 25) = sqrt(29) = 5.39 blocks straight from [0, 0] to [-2, 5].';
    }
    if (ruler === 'l1') {
      return 'City-Block (L1) adds absolute street steps: |-2| + |5| = 2 + 5 = 7.00 blocks. Notice [3, 4], [3, -4], and [-2, 5] all share City-Block length 7.00 even though [-2, 5] has a longer straight-line length (5.39).';
    }
    return 'Dividing [-2, 5] by its straight-line length 5.39 lands on the green Unit Circle at [-0.37, 0.93]. Its length is now exact 1.00, keeping only the direction of [-2, 5].';
  })();

  const rulerAccent =
    ruler === 'l2'
      ? 'var(--color-accent-text)'
      : ruler === 'l1'
        ? 'var(--color-domain-5)'
        : 'var(--color-domain-4)';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Compare All Three Rulers
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-[var(--color-text-muted)]">
          <span>
            L2: <strong className="text-[var(--color-accent-text)]">{l2.toFixed(2)}</strong>
          </span>
          <span>
            L1: <strong className="text-[var(--color-domain-5)]">{l1.toFixed(2)}</strong>
          </span>
          <span>
            Unit: <strong className="text-[var(--color-domain-4)]">1.00</strong>
          </span>
        </div>
      </div>

      {/* Step 1 (Pick a vector) + Step 2 (Pick a ruler) */}
      <div className="space-y-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Step 1: Choose a vector">
          <span className="text-xs font-semibold text-[var(--color-text-subtle)]">Step 1, pick a vector:</span>
          {VECTORS.map((item) => {
            const active = item.id === vecId;
            return (
              <button
                key={item.id}
                type="button"
                aria-pressed={active}
                onClick={() => setVecId(item.id)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 font-mono text-xs font-semibold transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Step 2: Choose a ruler">
          {RULERS.map((r) => {
            const active = r.id === ruler;
            return (
              <button
                key={r.id}
                type="button"
                aria-pressed={active}
                onClick={() => setRuler(r.id)}
                className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {r.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Live 2D Coordinate SVG */}
      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Coordinate grid comparing ${activeRuler.label} on vector [${vec.x}, ${vec.y}]`}
        >
          <defs>
            <marker id={arrowL2Id} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill="var(--color-accent)" />
            </marker>
            <marker id={arrowL1Id} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill="var(--color-domain-5)" />
            </marker>
            <marker id={arrowUnitId} viewBox="0 0 10 10" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" refX="3" refY="5" orient="auto">
              <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="var(--color-domain-4)" />
            </marker>
            <marker id={arrowRefId} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.5 L 10.5 6 L 0 10.5 z" fill="var(--color-text-subtle)" />
            </marker>
          </defs>

          {/* 1-unit street grid so students can count blocks */}
          {[-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7].map((gx) => (
            <line
              key={`gx-${gx}`}
              x1={sx(gx)}
              x2={sx(gx)}
              y1={16}
              y2={H - 16}
              stroke="var(--color-border-subtle)"
            />
          ))}
          {[-4, -3, -2, -1, 1, 2, 3, 4, 5].map((gy) => (
            <line
              key={`gy-${gy}`}
              x1={32}
              x2={W - 32}
              y1={sy(gy)}
              y2={sy(gy)}
              stroke="var(--color-border-subtle)"
            />
          ))}

          {/* Main axes */}
          <line x1={32} x2={W - 32} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.5" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border)" strokeWidth="1.5" />

          {/* Green Unit Circle (subtle in L2/L1, bright & filled in Unit mode) */}
          <circle
            cx={CX}
            cy={CY}
            r={SCALE}
            fill={ruler === 'unit' ? 'var(--color-domain-4)' : 'none'}
            fillOpacity={ruler === 'unit' ? 0.12 : 0}
            stroke="var(--color-domain-4)"
            strokeWidth={ruler === 'unit' ? 2.2 : 1.3}
            strokeDasharray={ruler === 'unit' ? undefined : '4 3'}
            opacity={ruler === 'unit' ? 0.95 : 0.32}
          />

          {ruler === 'l2' && (
            <>
              {/* Subtle right-triangle reference legs */}
              <line
                x1={CX}
                y1={CY}
                x2={tipX}
                y2={CY}
                stroke="var(--color-border)"
                strokeWidth="1.6"
                strokeDasharray="4 3"
              />
              <line
                x1={tipX}
                y1={CY}
                x2={tipX}
                y2={tipY}
                stroke="var(--color-border)"
                strokeWidth="1.6"
                strokeDasharray="4 3"
              />
              <rect
                x={cornerX}
                y={cornerY}
                width={cornerSize}
                height={cornerSize}
                fill="none"
                stroke="var(--color-border)"
                strokeWidth="1.3"
              />

              {/* Bold crow-flies diagonal arrow */}
              <line
                x1={CX}
                y1={CY}
                x2={diagShaft.x}
                y2={diagShaft.y}
                stroke="var(--color-accent)"
                strokeWidth="3.6"
                strokeLinecap="butt"
                markerEnd={`url(#${arrowL2Id})`}
              />

              <text
                x={l2LabelX}
                y={l2LabelY}
                textAnchor={l2Anchor}
                fontSize="12"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-accent-text)"
              >
                L2 = {l2.toFixed(2)}
              </text>
              <text
                x={tipLabelX}
                y={tipLabelY}
                textAnchor={tipAnchor}
                fontSize="11.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-text)"
              >
                {vec.label}
              </text>
            </>
          )}

          {ruler === 'l1' && (
            <>
              {/* Faint straight shortcut for visual comparison */}
              <line
                x1={CX}
                y1={CY}
                x2={tipX}
                y2={tipY}
                stroke="var(--color-border)"
                strokeWidth="1.8"
                strokeDasharray="4 3"
                opacity={0.75}
              />

              {/* City-block L-path: horizontal street then vertical street */}
              <line
                x1={CX}
                y1={CY}
                x2={l1HorizShaft.x}
                y2={l1HorizShaft.y}
                stroke="var(--color-domain-5)"
                strokeWidth="3.6"
                strokeLinecap="butt"
                markerEnd={`url(#${arrowL1Id})`}
              />
              <line
                x1={tipX}
                y1={CY}
                x2={l1VertShaft.x}
                y2={l1VertShaft.y}
                stroke="var(--color-domain-5)"
                strokeWidth="3.6"
                strokeLinecap="butt"
                markerEnd={`url(#${arrowL1Id})`}
              />
              <circle cx={tipX} cy={CY} r={4} fill="var(--color-domain-5)" />

              {/* Leg step labels */}
              <text
                x={(CX + tipX) / 2}
                y={isUp ? CY + 17 : CY - 9}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-5)"
              >
                |{vec.x}| = {Math.abs(vec.x)}
              </text>
              <text
                x={isRight ? tipX + 12 : tipX - 12}
                y={(CY + tipY) / 2 + 4}
                textAnchor={tipAnchor}
                fontSize="11.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-5)"
              >
                |{vec.y}| = {Math.abs(vec.y)}
              </text>
              <text
                x={tipLabelX}
                y={tipLabelY}
                textAnchor={tipAnchor}
                fontSize="12"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-5)"
              >
                L1 = {Math.abs(vec.x)} + {Math.abs(vec.y)} = {l1.toFixed(1)}
              </text>
            </>
          )}

          {ruler === 'unit' && (
            <>
              {/* Dashed original vector v */}
              <line
                x1={CX}
                y1={CY}
                x2={diagShaft.x}
                y2={diagShaft.y}
                stroke="var(--color-text-subtle)"
                strokeWidth="2.3"
                strokeDasharray="5 3"
                strokeLinecap="butt"
                opacity={0.75}
                markerEnd={`url(#${arrowRefId})`}
              />

              {/* Shrunk green Unit Arrow stopping right on the Unit Circle */}
              <line
                x1={CX}
                y1={CY}
                x2={unitShaft.x}
                y2={unitShaft.y}
                stroke="var(--color-domain-4)"
                strokeWidth="3.8"
                strokeLinecap="butt"
                markerEnd={`url(#${arrowUnitId})`}
              />
              <circle
                cx={unitTipX}
                cy={unitTipY}
                r={3.5}
                fill="var(--color-domain-4)"
                stroke="var(--color-bg)"
                strokeWidth="1.4"
              />

              {/* Leader line & clean Unit Vector label */}
              <line
                x1={unitTipX}
                y1={unitTipY}
                x2={isRight ? unitCalloutX - 4 : unitCalloutX + 4}
                y2={unitCalloutY - 3}
                stroke="var(--color-domain-4)"
                strokeWidth="1.2"
                strokeDasharray="2 2"
              />
              <text
                x={unitCalloutX}
                y={unitCalloutY}
                textAnchor={unitCalloutAnchor}
                fontSize="11.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                Unit [{ux.toFixed(2)}, {uy.toFixed(2)}]
              </text>

              <text
                x={circleLabelX}
                y={circleLabelY}
                textAnchor={circleLabelAnchor}
                fontSize="10.5"
                fontWeight="600"
                fill="var(--color-domain-4)"
              >
                Unit Circle (radius = 1)
              </text>

              <text
                x={tipLabelX}
                y={tipLabelY}
                textAnchor={tipAnchor}
                fontSize="11"
                fontWeight="600"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {vec.label} (len {l2.toFixed(2)})
              </text>
            </>
          )}

          {/* Origin dot */}
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" />
        </svg>
      </div>

      {/* Formula + Everyday ML Use + Reactive Takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Step-by-Step Math on {vec.label}
            </div>
            <div className="mt-1 font-mono font-semibold" style={{ color: rulerAccent }}>
              {formulaText}
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Everyday ML Use
            </div>
            <div className="mt-1 text-[var(--color-text-muted)]">
              <strong className="text-[var(--color-text)]">{activeRuler.mlTitle}:</strong> {activeRuler.mlUse}
            </div>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
