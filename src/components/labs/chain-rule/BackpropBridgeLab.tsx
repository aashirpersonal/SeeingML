import { useId, useState } from 'react';

type PassMode = 'forward' | 'reverse';

interface WeightNode {
  id: number;
  label: string;
  y: number;
  hiddenIdx: 0 | 1;
  localSlope: number;
  finalGrad: number;
}

const WEIGHTS: WeightNode[] = [
  { id: 1, label: 'w₁', y: 46, hiddenIdx: 0, localSlope: 2.0, finalGrad: 1.0 },
  { id: 2, label: 'w₂', y: 104, hiddenIdx: 0, localSlope: 1.5, finalGrad: 0.75 },
  { id: 3, label: 'w₃', y: 162, hiddenIdx: 1, localSlope: 1.0, finalGrad: 0.4 },
  { id: 4, label: 'w₄', y: 220, hiddenIdx: 1, localSlope: 3.0, finalGrad: 1.2 },
];

const HIDDEN = [
  { id: 0, label: 'h₁', y: 75, toLossSlope: 0.5 },
  { id: 1, label: 'h₂', y: 191, toLossSlope: 0.4 },
];

const LOSS_Y = 133;

interface ScalePreset {
  id: string;
  label: string;
  params: string;
  forwardPasses: string;
  reversePasses: string;
  speedup: string;
  barPct: number;
}

const SCALES: ScalePreset[] = [
  {
    id: 'mini',
    label: '4-Weight Demo',
    params: '4',
    forwardPasses: '4 separate passes',
    reversePasses: '1 sweep',
    speedup: '4× faster',
    barPct: 24,
  },
  {
    id: 'million',
    label: 'Medium Net (1,000,000 weights)',
    params: '1,000,000',
    forwardPasses: '1,000,000 passes',
    reversePasses: '1 sweep',
    speedup: '1,000,000× faster',
    barPct: 84,
  },
  {
    id: 'llm',
    label: 'Frontier LLM (175B weights)',
    params: '175,000,000,000',
    forwardPasses: '175 Billion passes',
    reversePasses: '1 sweep',
    speedup: '175B× faster',
    barPct: 100,
  },
];

export function BackpropBridgeLab() {
  const [mode, setMode] = useState<PassMode>('forward');
  const [activePass, setActivePass] = useState<number>(1);
  const [solvedForward, setSolvedForward] = useState<number[]>([1]);
  const [reverseStage, setReverseStage] = useState<1 | 2 | 3>(3);
  const [scaleId, setScaleId] = useState<string>('million');

  const uid = useId();
  const fwdArrowId = `${uid}-fwd-arrow`;
  const revArrowId = `${uid}-rev-arrow`;
  const dimArrowId = `${uid}-dim-arrow`;

  const scale = SCALES.find((s) => s.id === scaleId) ?? SCALES[1];
  const activeWeight = WEIGHTS[activePass - 1];
  const activeHidden = HIDDEN[activeWeight.hiddenIdx];

  const selectForwardPass = (passNum: number) => {
    setMode('forward');
    setActivePass(passNum);
    setSolvedForward((prev) => (prev.includes(passNum) ? prev : [...prev, passNum]));
  };

  const runNextForwardPass = () => {
    const next = activePass >= 4 ? 1 : activePass + 1;
    selectForwardPass(next);
  };

  const switchToReverse = () => {
    setMode('reverse');
    setReverseStage(3);
  };

  const stepReverseWave = () => {
    setMode('reverse');
    setReverseStage((prev) => (prev === 3 ? 1 : ((prev + 1) as 1 | 2 | 3)));
  };

  const forwardAllDone = solvedForward.length === 4;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Forward Mode (4 Passes) vs. Backprop (1 Sweep)
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
          style={{
            backgroundColor:
              mode === 'reverse'
                ? 'color-mix(in srgb, var(--color-domain-4) 15%, transparent)'
                : 'color-mix(in srgb, var(--color-domain-5) 15%, transparent)',
            color: mode === 'reverse' ? 'var(--color-domain-4)' : 'var(--color-domain-5)',
          }}
        >
          {mode === 'reverse'
            ? 'Reverse Mode: 1 sweep solves all 4!'
            : `Forward Mode: Pass ${activePass} of 4 (${solvedForward.length}/4 solved)`}
        </span>
      </div>

      <div className="px-4 py-4 sm:px-5">
        {/* Step 1 -> Step 2 Mode Switcher */}
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            aria-pressed={mode === 'forward'}
            onClick={() => setMode('forward')}
            className={`min-h-[32px] rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
              mode === 'forward'
                ? 'border-[var(--color-domain-5)] text-[var(--color-domain-5)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={
              mode === 'forward'
                ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-5) 14%, transparent)' }
                : undefined
            }
          >
            1. Forward Mode (4 Left → Right Passes)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'reverse'}
            onClick={switchToReverse}
            className={`min-h-[32px] rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
              mode === 'reverse'
                ? 'border-[var(--color-domain-4)] text-[var(--color-domain-4)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={
              mode === 'reverse'
                ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 14%, transparent)' }
                : undefined
            }
          >
            2. Reverse Mode: Backprop (1 Right → Left Sweep)
          </button>
        </div>

        {/* Sub-controls specific to active mode */}
        {mode === 'forward' ? (
          <div className="mb-3 flex flex-wrap items-center gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <button
              type="button"
              onClick={runNextForwardPass}
              className="min-h-[30px] rounded-[var(--radius-md)] border border-[var(--color-domain-5)] px-3 py-1 text-xs font-semibold text-[var(--color-domain-5)] transition-colors"
              style={{
                backgroundColor: 'color-mix(in srgb, var(--color-domain-5) 14%, transparent)',
              }}
            >
              Run Next Pass ({activePass >= 4 ? 'Pass 1' : `Pass ${activePass + 1}`})
            </button>
            <div className="flex flex-wrap items-center gap-1.5">
              {WEIGHTS.map((w) => {
                const isActive = activePass === w.id;
                const isSolved = solvedForward.includes(w.id);
                return (
                  <button
                    key={w.id}
                    type="button"
                    aria-pressed={isActive}
                    onClick={() => selectForwardPass(w.id)}
                    className={`min-h-[28px] rounded-[var(--radius-sm)] border px-2 py-0.5 font-mono text-[11px] transition-colors ${
                      isActive
                        ? 'border-[var(--color-domain-5)] font-bold text-[var(--color-domain-5)]'
                        : isSolved
                          ? 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)]'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                    }`}
                  >
                    Pass {w.id}: {w.label}
                  </button>
                );
              })}
            </div>
            {forwardAllDone && (
              <button
                type="button"
                onClick={switchToReverse}
                className="min-h-[28px] rounded-[var(--radius-md)] border border-[var(--color-domain-4)] px-2.5 py-0.5 text-xs font-semibold text-[var(--color-domain-4)] sm:ml-auto"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 14%, transparent)',
                }}
              >
                Now see 1-Sweep Backprop →
              </button>
            )}
          </div>
        ) : (
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <div className="flex flex-wrap items-center gap-1.5 text-xs text-[var(--color-text-muted)]">
              <span className="font-semibold text-[var(--color-domain-4)]">
                Single Backward Wave:
              </span>
              <span
                className={
                  reverseStage >= 1 ? 'font-semibold text-[var(--color-text)]' : undefined
                }
              >
                Loss (1.0)
              </span>
              <span>→</span>
              <span
                className={
                  reverseStage >= 2 ? 'font-semibold text-[var(--color-text)]' : undefined
                }
              >
                Hidden (h₁, h₂)
              </span>
              <span>→</span>
              <span
                className={
                  reverseStage >= 3 ? 'font-semibold text-[var(--color-domain-4)]' : undefined
                }
              >
                All 4 weights solved!
              </span>
            </div>
            <button
              type="button"
              onClick={stepReverseWave}
              className="min-h-[30px] rounded-[var(--radius-md)] border border-[var(--color-domain-4)] px-3 py-1 text-xs font-semibold text-[var(--color-domain-4)]"
              style={{
                backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 14%, transparent)',
              }}
            >
              {reverseStage === 3 ? 'Step Wave From Loss' : `Next Wave Step (${reverseStage + 1}/3)`}
            </button>
          </div>
        )}

        {/* 4-Weight -> 1-Loss SVG Pass Visualizer */}
        <svg
          viewBox="0 0 680 264"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={
            mode === 'forward'
              ? `Forward mode pass ${activePass} of 4 tracing weight ${activeWeight.label} through ${activeHidden.label} to the single Loss node, solving 1 weight per pass`
              : `Reverse mode backpropagation sweeping backward from the single Loss node through h1 and h2 to solve all 4 weights w1, w2, w3, and w4 in 1 single sweep`
          }
        >
          <defs>
            <marker
              id={fwdArrowId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-domain-5)" />
            </marker>
            <marker
              id={revArrowId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-domain-4)" />
            </marker>
            <marker
              id={dimArrowId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="5"
              markerHeight="5"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-text-subtle)" fillOpacity="0.35" />
            </marker>
          </defs>

          {/* Column titles */}
          <text
            x={106}
            y={18}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-text-muted)"
          >
            4 WEIGHTS (KNOBS)
          </text>
          <text
            x={354}
            y={18}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-text-muted)"
          >
            HIDDEN LAYER
          </text>
          <text
            x={584}
            y={18}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-text-muted)"
          >
            1 SINGLE LOSS
          </text>

          {/* Wires: Weights <-> Hidden */}
          {WEIGHTS.map((w) => {
            const h = HIDDEN[w.hiddenIdx];
            const isFwdActive = mode === 'forward' && activePass === w.id;
            const isRevActive = mode === 'reverse' && reverseStage >= 3;
            const xLeft = 178;
            const xRight = 318;
            const midX = (xLeft + xRight) / 2;
            const midY = (w.y + h.y) / 2;

            if (mode === 'reverse') {
              return (
                <g key={`wire-wh-${w.id}`}>
                  <line
                    x1={xRight}
                    y1={h.y}
                    x2={xLeft + 5}
                    y2={w.y}
                    stroke={isRevActive ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
                    strokeWidth={isRevActive ? 2.8 : 1.4}
                    strokeOpacity={isRevActive ? 1 : 0.25}
                    strokeDasharray={isRevActive ? undefined : '4 4'}
                    markerEnd={`url(#${isRevActive ? revArrowId : dimArrowId})`}
                  />
                  <rect
                    x={midX - 22}
                    y={midY - 9}
                    width={44}
                    height={18}
                    rx={5}
                    fill="var(--color-bg)"
                    stroke={isRevActive ? 'var(--color-domain-4)' : 'var(--color-border-subtle)'}
                    strokeWidth="1"
                  />
                  <text
                    x={midX}
                    y={midY + 3.5}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight="700"
                    fontFamily="var(--font-mono)"
                    fill={isRevActive ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
                  >
                    × {w.localSlope.toFixed(1)}
                  </text>
                </g>
              );
            }

            return (
              <g key={`wire-wh-${w.id}`}>
                <line
                  x1={xLeft}
                  y1={w.y}
                  x2={xRight - 5}
                  y2={h.y}
                  stroke={isFwdActive ? 'var(--color-domain-5)' : 'var(--color-text-subtle)'}
                  strokeWidth={isFwdActive ? 3 : 1.4}
                  strokeOpacity={isFwdActive ? 1 : 0.22}
                  strokeDasharray={isFwdActive ? undefined : '4 4'}
                  markerEnd={`url(#${isFwdActive ? fwdArrowId : dimArrowId})`}
                />
                <rect
                  x={midX - 22}
                  y={midY - 9}
                  width={44}
                  height={18}
                  rx={5}
                  fill="var(--color-bg)"
                  stroke={isFwdActive ? 'var(--color-domain-5)' : 'var(--color-border-subtle)'}
                  strokeWidth="1"
                />
                <text
                  x={midX}
                  y={midY + 3.5}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                  fill={isFwdActive ? 'var(--color-domain-5)' : 'var(--color-text-subtle)'}
                >
                  × {w.localSlope.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Wires: Hidden <-> Loss */}
          {HIDDEN.map((h) => {
            const isFwdActive = mode === 'forward' && activeWeight.hiddenIdx === h.id;
            const isRevActive = mode === 'reverse' && reverseStage >= 2;
            const xLeft = 390;
            const xRight = 532;
            const midX = (xLeft + xRight) / 2;
            const midY = (h.y + LOSS_Y) / 2;

            if (mode === 'reverse') {
              return (
                <g key={`wire-hl-${h.id}`}>
                  <line
                    x1={xRight}
                    y1={LOSS_Y}
                    x2={xLeft + 5}
                    y2={h.y}
                    stroke={isRevActive ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
                    strokeWidth={isRevActive ? 3 : 1.4}
                    strokeOpacity={isRevActive ? 1 : 0.25}
                    strokeDasharray={isRevActive ? undefined : '4 4'}
                    markerEnd={`url(#${isRevActive ? revArrowId : dimArrowId})`}
                  />
                  <rect
                    x={midX - 22}
                    y={midY - 10}
                    width={44}
                    height={19}
                    rx={5}
                    fill="var(--color-bg)"
                    stroke={isRevActive ? 'var(--color-domain-4)' : 'var(--color-border-subtle)'}
                    strokeWidth="1"
                  />
                  <text
                    x={midX}
                    y={midY + 3}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="700"
                    fontFamily="var(--font-mono)"
                    fill={isRevActive ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
                  >
                    × {h.toLossSlope.toFixed(1)}
                  </text>
                </g>
              );
            }

            return (
              <g key={`wire-hl-${h.id}`}>
                <line
                  x1={xLeft}
                  y1={h.y}
                  x2={xRight - 5}
                  y2={LOSS_Y}
                  stroke={isFwdActive ? 'var(--color-domain-5)' : 'var(--color-text-subtle)'}
                  strokeWidth={isFwdActive ? 3 : 1.4}
                  strokeOpacity={isFwdActive ? 1 : 0.22}
                  strokeDasharray={isFwdActive ? undefined : '4 4'}
                  markerEnd={`url(#${isFwdActive ? fwdArrowId : dimArrowId})`}
                />
                <rect
                  x={midX - 22}
                  y={midY - 10}
                  width={44}
                  height={19}
                  rx={5}
                  fill="var(--color-bg)"
                  stroke={isFwdActive ? 'var(--color-domain-5)' : 'var(--color-border-subtle)'}
                  strokeWidth="1"
                />
                <text
                  x={midX}
                  y={midY + 3}
                  textAnchor="middle"
                  fontSize="10"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                  fill={isFwdActive ? 'var(--color-domain-5)' : 'var(--color-text-subtle)'}
                >
                  × {h.toLossSlope.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* 4 Weight nodes */}
          {WEIGHTS.map((w) => {
            const isFwdActive = mode === 'forward' && activePass === w.id;
            const isFwdSolved = mode === 'forward' && solvedForward.includes(w.id);
            const isRevSolved = mode === 'reverse' && reverseStage >= 3;
            const showGrad = isRevSolved || isFwdSolved;
            const strokeColor = isRevSolved
              ? 'var(--color-domain-4)'
              : isFwdActive
                ? 'var(--color-domain-5)'
                : isFwdSolved
                  ? 'var(--color-border)'
                  : 'var(--color-border-subtle)';

            return (
              <g key={`node-w-${w.id}`}>
                <rect
                  x={22}
                  y={w.y - 19}
                  width={156}
                  height={38}
                  rx={9}
                  fill={
                    isRevSolved
                      ? 'var(--color-domain-4)'
                      : isFwdActive
                        ? 'var(--color-domain-5)'
                        : 'var(--color-bg-elevated)'
                  }
                  fillOpacity={isRevSolved || isFwdActive ? 0.14 : 1}
                  stroke={strokeColor}
                  strokeWidth={isRevSolved || isFwdActive ? 2.2 : 1.4}
                />
                <text
                  x={44}
                  y={w.y + 4.5}
                  textAnchor="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                  fill={
                    isRevSolved
                      ? 'var(--color-domain-4)'
                      : isFwdActive
                        ? 'var(--color-domain-5)'
                        : 'var(--color-text)'
                  }
                >
                  {w.label}
                </text>
                <text
                  x={116}
                  y={w.y + 4}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                  fill={
                    isRevSolved
                      ? 'var(--color-domain-4)'
                      : isFwdActive
                        ? 'var(--color-domain-5)'
                        : showGrad
                          ? 'var(--color-text-muted)'
                          : 'var(--color-text-subtle)'
                  }
                >
                  {showGrad ? `slope = ${w.finalGrad.toFixed(2)}` : 'waiting...'}
                </text>
              </g>
            );
          })}

          {/* 2 Hidden nodes */}
          {HIDDEN.map((h) => {
            const isFwdActive = mode === 'forward' && activeWeight.hiddenIdx === h.id;
            const isRevActive = mode === 'reverse' && reverseStage >= 2;
            const strokeColor = isRevActive
              ? 'var(--color-domain-4)'
              : isFwdActive
                ? 'var(--color-domain-5)'
                : 'var(--color-border)';
            return (
              <g key={`node-h-${h.id}`}>
                <rect
                  x={318}
                  y={h.y - 24}
                  width={72}
                  height={48}
                  rx={10}
                  fill={
                    isRevActive
                      ? 'var(--color-domain-4)'
                      : isFwdActive
                        ? 'var(--color-domain-5)'
                        : 'var(--color-bg-elevated)'
                  }
                  fillOpacity={isRevActive || isFwdActive ? 0.14 : 1}
                  stroke={strokeColor}
                  strokeWidth={isRevActive || isFwdActive ? 2.2 : 1.5}
                />
                <text
                  x={354}
                  y={h.y - 2}
                  textAnchor="middle"
                  fontSize="12.5"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text)"
                >
                  {h.label}
                </text>
                <text
                  x={354}
                  y={h.y + 15}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="600"
                  fontFamily="var(--font-mono)"
                  fill={
                    isRevActive
                      ? 'var(--color-domain-4)'
                      : isFwdActive
                        ? 'var(--color-domain-5)'
                        : 'var(--color-text-subtle)'
                  }
                >
                  {isRevActive
                    ? `dL/dh=${h.toLossSlope.toFixed(1)}`
                    : isFwdActive
                      ? `active`
                      : 'hidden'}
                </text>
              </g>
            );
          })}

          {/* 1 Loss node */}
          <rect
            x={532}
            y={LOSS_Y - 34}
            width={126}
            height={68}
            rx={14}
            fill={
              mode === 'reverse'
                ? 'var(--color-domain-4)'
                : 'var(--color-domain-5)'
            }
            fillOpacity={0.14}
            stroke={mode === 'reverse' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
            strokeWidth="2.4"
          />
          <text
            x={595}
            y={LOSS_Y - 8}
            textAnchor="middle"
            fontSize="12.5"
            fontWeight="700"
            fill="var(--color-text)"
          >
            Loss (L)
          </text>
          <text
            x={595}
            y={LOSS_Y + 9}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={mode === 'reverse' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
          >
            {mode === 'reverse'
              ? 'Start here (1.0)'
              : `dL/d${activeWeight.label} = ${activeWeight.finalGrad.toFixed(2)}`}
          </text>
          <text
            x={595}
            y={LOSS_Y + 24}
            textAnchor="middle"
            fontSize="9"
            fontWeight="500"
            fill="var(--color-text-muted)"
          >
            {mode === 'reverse' ? 'Sweeps to ALL 4' : '1 weight per pass'}
          </text>

          {/* Bottom direction banner inside SVG */}
          <text
            x={340}
            y={254}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fill={mode === 'reverse' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
          >
            {mode === 'reverse'
              ? '← ← ← 1 backward sweep shares h₁ and h₂ to solve w₁, w₂, w₃, w₄ together ← ← ←'
              : `→ → → Pass ${activePass} of 4 only solves ${activeWeight.label} (${activeWeight.localSlope.toFixed(1)} × ${activeHidden.toLossSlope.toFixed(1)} = ${activeWeight.finalGrad.toFixed(2)}) → → →`}
          </text>
        </svg>

        {/* Scale comparison section underneath */}
        <div className="mt-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
              Now Scale That Up to Real AI Models:
            </span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-domain-4)]"
              style={{
                backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 14%, transparent)',
              }}
            >
              {scale.speedup}
            </span>
          </div>

          <div className="mb-3 flex flex-wrap gap-2">
            {SCALES.map((s) => (
              <button
                key={s.id}
                type="button"
                aria-pressed={s.id === scale.id}
                onClick={() => setScaleId(s.id)}
                className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                  s.id === scale.id
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div
              className="rounded-[var(--radius-md)] border p-3"
              style={{
                borderColor: 'color-mix(in srgb, var(--color-domain-6) 40%, transparent)',
                backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 7%, transparent)',
              }}
            >
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-6)]">
                Forward Mode (Left → Right)
              </span>
              <span className="mt-1 block font-mono text-base font-bold text-[var(--color-text)]">
                {scale.forwardPasses}
              </span>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full bg-[var(--color-domain-6)] transition-all duration-300"
                  style={{ width: `${scale.barPct}%` }}
                />
              </div>
              <span className="mt-1.5 block text-[11px] leading-relaxed text-[var(--color-text-muted)]">
                Must run one separate pass for each of the {scale.params} weights.
              </span>
            </div>

            <div
              className="rounded-[var(--radius-md)] border p-3"
              style={{
                borderColor: 'color-mix(in srgb, var(--color-domain-4) 45%, transparent)',
                backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 9%, transparent)',
              }}
            >
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
                Reverse Mode = Backpropagation
              </span>
              <span className="mt-1 block font-mono text-base font-bold text-[var(--color-domain-4)]">
                {scale.reversePasses}
              </span>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full bg-[var(--color-domain-4)] transition-all duration-300"
                  style={{ width: '4%' }}
                />
              </div>
              <span className="mt-1.5 block text-[11px] leading-relaxed text-[var(--color-text-muted)]">
                Starts at 1 Loss score and computes all {scale.params} weight slopes together!
              </span>
            </div>
          </div>
        </div>

        {/* Dynamic aria-live takeaway */}
        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {mode === 'forward' ? (
            <>
              <strong className="text-[var(--color-domain-5)]">
                Forward Mode (Pass {activePass} of 4):
              </strong>{' '}
              This single pass only computed the slope for{' '}
              <strong>
                {activeWeight.label} ({activeWeight.finalGrad.toFixed(2)})
              </strong>
              . Finishing all 4 weights takes <strong>4 separate passes vs. 1 sweep</strong> in
              Backprop. At <strong>{scale.label}</strong> scale ({scale.params} weights), Forward
              Mode demands <strong>{scale.forwardPasses}</strong> while Reverse Mode still takes
              just <strong>1 single sweep</strong>!
            </>
          ) : (
            <>
              <strong className="text-[var(--color-domain-4)]">
                Reverse Mode (Backpropagation):
              </strong>{' '}
              Starting from the single Loss node, <strong>1 single right-to-left sweep</strong>{' '}
              multiplies through h₁ and h₂ once and solves all 4 weights simultaneously (
              <strong>4 passes cut down to 1 sweep</strong>). For a <strong>{scale.label}</strong>,
              that exact same trick shrinks <strong>{scale.forwardPasses}</strong> down to{' '}
              <strong>1 single backward sweep</strong>!
            </>
          )}
        </div>
      </div>
    </div>
  );
}
