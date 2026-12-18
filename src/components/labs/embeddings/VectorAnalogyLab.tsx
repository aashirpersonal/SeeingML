import { useState } from 'react';

const W = 680;
const H = 256;
const PAD = { top: 34, right: 36, bottom: 46, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

interface Point {
  readonly word: string;
  readonly x: number;
  readonly y: number;
  readonly labelBelow?: boolean;
}

interface AnalogyCase {
  readonly id: string;
  readonly shortLabel: string;
  readonly equation: string;
  readonly shiftName: string;
  readonly xAxisLabel: string;
  readonly yAxisLabel: string;
  readonly refFrom: Point;
  readonly refTo: Point;
  readonly start: Point;
  readonly target: Point;
  readonly refLabelOffset: { readonly dx: number; readonly dy: number; readonly anchor: 'start' | 'middle' | 'end' };
  readonly applyLabelOffset: { readonly dx: number; readonly dy: number; readonly anchor: 'start' | 'middle' | 'end' };
  readonly stepNotes: {
    readonly 1: string;
    readonly 2: string;
    readonly 3: string;
  };
}

const ANALOGIES: readonly AnalogyCase[] = [
  {
    id: 'royalty',
    shortLabel: 'Royalty',
    equation: 'King - Man + Woman = Queen',
    shiftName: 'Male to Female',
    xAxisLabel: 'Gender direction (Male to Female)',
    yAxisLabel: 'Royalty level',
    refFrom: { word: 'Man', x: 22, y: 24, labelBelow: true },
    refTo: { word: 'Woman', x: 78, y: 24, labelBelow: true },
    start: { word: 'King', x: 22, y: 76 },
    target: { word: 'Queen', x: 78, y: 76 },
    refLabelOffset: { dx: 0, dy: -12, anchor: 'middle' },
    applyLabelOffset: { dx: 0, dy: 18, anchor: 'middle' },
    stepNotes: {
      1: 'Step 1: Look at the green reference arrow from "Man" to "Woman". We use the displacement between these two points as an example offset. Now pick "King" as our starting point.',
      2: 'Step 2: Copy the exact same "Male to Female" arrow (same length, same rightward direction) and attach its tail to "King". In equation form, this is King + (Woman - Man), the same as King - Man + Woman.',
      3: 'Step 3: Match found! Following that copied arrow from "King" lands right on "Queen". Notice that "Man -> Woman" and "King -> Queen" form two perfectly parallel arrows.',
    },
  },
  {
    id: 'capitals',
    shortLabel: 'Capital Cities',
    equation: 'Paris - France + Japan = Tokyo',
    shiftName: 'Country to Capital',
    xAxisLabel: 'Geography / Capital direction',
    yAxisLabel: 'Capital city axis',
    refFrom: { word: 'France', x: 18, y: 26, labelBelow: true },
    refTo: { word: 'Paris', x: 58, y: 74 },
    start: { word: 'Japan', x: 44, y: 22, labelBelow: true },
    target: { word: 'Tokyo', x: 84, y: 70 },
    refLabelOffset: { dx: -14, dy: -6, anchor: 'end' },
    applyLabelOffset: { dx: 14, dy: 10, anchor: 'start' },
    stepNotes: {
      1: 'Step 1: The green reference arrow from "France" to "Paris" measures the "Country to Capital" direction on the map. Now pick "Japan" as our starting point.',
      2: 'Step 2: Copy that exact same "Country to Capital" arrow (same upward-right angle and distance) and place it on "Japan". This matches Japan + (Paris - France).',
      3: 'Step 3: Match found! Sliding along the exact same arrow from "Japan" lands straight on "Tokyo". This example makes the capital-city displacement identical for the two countries.',
    },
  },
  {
    id: 'tense',
    shortLabel: 'Verb Tenses',
    equation: 'Walked - Walk + Swim = Swam',
    shiftName: 'Present to Past',
    xAxisLabel: 'Time direction (Present to Past)',
    yAxisLabel: 'Action verb family',
    refFrom: { word: 'Walk', x: 22, y: 76 },
    refTo: { word: 'Walked', x: 78, y: 76 },
    start: { word: 'Swim', x: 22, y: 24, labelBelow: true },
    target: { word: 'Swam', x: 78, y: 24, labelBelow: true },
    refLabelOffset: { dx: 0, dy: 18, anchor: 'middle' },
    applyLabelOffset: { dx: 0, dy: -12, anchor: 'middle' },
    stepNotes: {
      1: 'Step 1: The green reference arrow from "Walk" to "Walked" measures the "Present to Past" tense direction. Now pick "Swim" as our starting word.',
      2: 'Step 2: Copy that exact "Present to Past" arrow and attach it to "Swim" (representing Swim + (Walked - Walk)). Watch where the arrowhead points!',
      3: 'Step 3: Match found! Following the exact same rightward shift lands right on "Swam". Can you draw a different set of points where this regular-verb shift would miss the irregular past tense?',
    },
  },
];

const STEPS: readonly { id: 1 | 2 | 3; label: string }[] = [
  { id: 1, label: '1. Start Word' },
  { id: 2, label: '2. Apply Meaning Step' },
  { id: 3, label: '3. Land on Match!' },
];

function arrowEndpoints(x1: number, y1: number, x2: number, y2: number, startPad = 11, endPad = 13) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  return {
    x1: Number((x1 + ux * startPad).toFixed(1)),
    y1: Number((y1 + uy * startPad).toFixed(1)),
    x2: Number((x2 - ux * endPad).toFixed(1)),
    y2: Number((y2 - uy * endPad).toFixed(1)),
  };
}

export function VectorAnalogyLab() {
  const [selected, setSelected] = useState<string>('royalty');
  const [step, setStep] = useState<1 | 2 | 3>(1);

  const active = ANALOGIES.find((a) => a.id === selected) ?? ANALOGIES[0];

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const refArrow = arrowEndpoints(sx(active.refFrom.x), sy(active.refFrom.y), sx(active.refTo.x), sy(active.refTo.y));
  const applyArrow = arrowEndpoints(sx(active.start.x), sy(active.start.y), sx(active.target.x), sy(active.target.y));

  const refMidX = Number(((sx(active.refFrom.x) + sx(active.refTo.x)) / 2).toFixed(1));
  const refMidY = Number(((sy(active.refFrom.y) + sy(active.refTo.y)) / 2).toFixed(1));
  const applyMidX = Number(((sx(active.start.x) + sx(active.target.x)) / 2).toFixed(1));
  const applyMidY = Number(((sy(active.start.y) + sy(active.target.y)) / 2).toFixed(1));

  const handleSelectAnalogy = (id: string) => {
    setSelected(id);
    setStep(1);
  };

  const handleAdvanceStep = () => {
    setStep((prev) => (prev === 3 ? 1 : ((prev + 1) as 1 | 2 | 3)));
  };

  const labelY = (pt: Point) => Number((sy(pt.y) + (pt.labelBelow ? 21 : -14)).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Doing Math With Meaning (Parallel Arrows)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold text-[var(--color-accent-text)]">
          {step === 3 ? active.equation : `${active.start.word} + (${active.shiftName}) = ?`}
        </span>
      </div>

      <div className="px-4 pb-3 pt-3">
        <p className="mb-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
          These positions were chosen to make the arrows line up. In a learned embedding the closest word can differ from the expected answer.
        </p>
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Choose vector analogy">
            {ANALOGIES.map((a) => (
              <button
                key={a.id}
                type="button"
                aria-pressed={a.id === selected}
                onClick={() => handleSelectAnalogy(a.id)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
                  a.id === selected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {a.shortLabel}: {a.equation}
              </button>
            ))}
          </div>
        </div>

        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Step through analogy">
            {STEPS.map((s) => (
              <button
                key={s.id}
                type="button"
                aria-pressed={step === s.id}
                onClick={() => setStep(s.id)}
                className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
                  step === s.id
                    ? 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)]/20 text-[var(--color-text)]'
                    : step > s.id
                      ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/10 text-[var(--color-domain-4)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleAdvanceStep}
            className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
          >
            {step === 3 ? 'Replay Step 1' : `Next: Step ${step + 1} ->`}
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Step ${step} of 3 for ${active.equation}`}
        >
          <defs>
            <marker
              id="va-arrow-ref"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6.5"
              markerHeight="6.5"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--color-domain-4)" />
            </marker>
            <marker
              id="va-arrow-apply"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6.5"
              markerHeight="6.5"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--color-accent)" />
            </marker>
          </defs>

          {/* Subtle plot axes */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={PAD.top + PH}
            y2={PAD.top + PH}
            stroke="var(--color-border-subtle)"
            strokeWidth="1.2"
          />
          <line
            x1={PAD.left}
            x2={PAD.left}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-border-subtle)"
            strokeWidth="1.2"
          />

          {/* Parallelogram guide lines revealed on Step 3 */}
          {step === 3 && (
            <g opacity={0.55}>
              <line
                x1={sx(active.refFrom.x)}
                y1={sy(active.refFrom.y)}
                x2={sx(active.start.x)}
                y2={sy(active.start.y)}
                stroke="var(--color-border)"
                strokeDasharray="3 3"
              />
              <line
                x1={sx(active.refTo.x)}
                y1={sy(active.refTo.y)}
                x2={sx(active.target.x)}
                y2={sy(active.target.y)}
                stroke="var(--color-border)"
                strokeDasharray="3 3"
              />
            </g>
          )}

          {/* Reference shift arrow: refFrom -> refTo (always visible) */}
          <line
            x1={refArrow.x1}
            y1={refArrow.y1}
            x2={refArrow.x2}
            y2={refArrow.y2}
            stroke="var(--color-domain-4)"
            strokeWidth="2.6"
            strokeDasharray="5 3"
            markerEnd="url(#va-arrow-ref)"
          />
          <text
            x={refMidX + active.refLabelOffset.dx}
            y={refMidY + active.refLabelOffset.dy}
            textAnchor={active.refLabelOffset.anchor}
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            {active.shiftName} step
          </text>

          {/* Applied shift arrow: start -> target (Steps 2 & 3) */}
          {step >= 2 && (
            <g>
              <line
                x1={applyArrow.x1}
                y1={applyArrow.y1}
                x2={applyArrow.x2}
                y2={applyArrow.y2}
                stroke="var(--color-accent)"
                strokeWidth="3"
                markerEnd="url(#va-arrow-apply)"
              />
              <text
                x={applyMidX + active.applyLabelOffset.dx}
                y={applyMidY + active.applyLabelOffset.dy}
                textAnchor={active.applyLabelOffset.anchor}
                fontSize="10.5"
                fontWeight="700"
                fill="var(--color-accent-text)"
              >
                Same &quot;{active.shiftName}&quot;
              </text>
            </g>
          )}

          {/* Reference pair dots */}
          {[active.refFrom, active.refTo].map((pt) => (
            <g key={pt.word}>
              <circle
                cx={sx(pt.x)}
                cy={sy(pt.y)}
                r={7}
                fill="var(--color-domain-4)"
                stroke="var(--color-bg)"
                strokeWidth="2.2"
              />
              <text
                x={sx(pt.x)}
                y={labelY(pt)}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="700"
                fill="var(--color-text)"
              >
                {pt.word}
              </text>
            </g>
          ))}

          {/* Start word dot */}
          <g>
            {step === 1 && (
              <circle
                cx={sx(active.start.x)}
                cy={sy(active.start.y)}
                r={13}
                fill="none"
                stroke="var(--color-accent)"
                strokeWidth="2"
                strokeDasharray="3 2"
              />
            )}
            <circle
              cx={sx(active.start.x)}
              cy={sy(active.start.y)}
              r={8}
              fill="var(--color-accent)"
              stroke="var(--color-bg)"
              strokeWidth="2.2"
            />
            <text
              x={sx(active.start.x)}
              y={labelY(active.start)}
              textAnchor="middle"
              fontSize="12"
              fontWeight="800"
              fill="var(--color-accent-text)"
            >
              {active.start.word} {step === 1 ? '(start)' : ''}
            </text>
          </g>

          {/* Target landing dot (Step 2 shows "?" target; Step 3 reveals match!) */}
          {step === 2 && (
            <g>
              <circle
                cx={sx(active.target.x)}
                cy={sy(active.target.y)}
                r={11}
                fill="var(--color-domain-5)"
                fillOpacity={0.14}
                stroke="var(--color-domain-5)"
                strokeWidth="2"
                strokeDasharray="3 2"
              />
              <text
                x={sx(active.target.x)}
                y={Number((sy(active.target.y) + 4).toFixed(1))}
                textAnchor="middle"
                fontSize="12"
                fontWeight="800"
                fill="var(--color-domain-5)"
              >
                ?
              </text>
              <text
                x={sx(active.target.x)}
                y={labelY(active.target)}
                textAnchor="middle"
                fontSize="11"
                fontWeight="600"
                fill="var(--color-text-muted)"
              >
                Landing spot
              </text>
            </g>
          )}

          {step === 3 && (
            <g>
              <circle
                cx={sx(active.target.x)}
                cy={sy(active.target.y)}
                r={14}
                fill="var(--color-domain-5)"
                fillOpacity={0.18}
                stroke="var(--color-domain-5)"
                strokeWidth="2"
              />
              <circle
                cx={sx(active.target.x)}
                cy={sy(active.target.y)}
                r={8}
                fill="var(--color-domain-5)"
                stroke="var(--color-bg)"
                strokeWidth="2.2"
              />
              <text
                x={sx(active.target.x)}
                y={labelY(active.target)}
                textAnchor="middle"
                fontSize="12.5"
                fontWeight="800"
                fill="var(--color-domain-5)"
              >
                {active.target.word} (match!)
              </text>
            </g>
          )}

          {/* Plain-English axis labels */}
          <text x={PAD.left + PW / 2} y={H - 12} textAnchor="middle" fontSize="10.5" fill="var(--color-text-subtle)">
            {active.xAxisLabel}
          </text>
          <text
            x={18}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 18 ${PAD.top + PH / 2})`}
          >
            {active.yAxisLabel}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">What is happening: </strong>
          {active.stepNotes[step]}
        </div>
      </div>
    </div>
  );
}
