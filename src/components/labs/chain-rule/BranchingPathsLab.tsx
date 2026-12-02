import { useId, useState } from 'react';

type GraphMode = 'general' | 'resnet';

export function BranchingPathsLab() {
  const [mode, setMode] = useState<GraphMode>('general');
  const [topOn, setTopOn] = useState(true);
  const [botOn, setBotOn] = useState(true);
  const uid = useId();
  const topArrowId = `${uid}-top-arrow`;
  const topArrowDimId = `${uid}-top-arrow-dim`;
  const botArrowId = `${uid}-bot-arrow`;
  const botArrowDimId = `${uid}-bot-arrow-dim`;

  const cfg =
    mode === 'general'
      ? {
          topName: 'Path A',
          botName: 'Path B',
          topBox: 'Step 1: × 3',
          topEdge2: '× 2',
          topVal: 6,
          topSummary: 'Path A: 3 × 2 = +6.00',
          botBox: 'Step 1: × 4',
          botEdge2: '× (-1)',
          botVal: -4,
          botSummary: 'Path B: 4 × (-1) = -4.00',
        }
      : {
          topName: 'Deep Block F(x)',
          botName: 'Skip Path (+x)',
          topBox: 'Deep F(x): × 0.05',
          topEdge2: '× 1.0',
          topVal: 0.05,
          topSummary: 'Deep Block F(x): +0.05 (shrinking!)',
          botBox: 'Skip Highway: +x',
          botEdge2: '× 1.0',
          botVal: 1.0,
          botSummary: 'Direct Skip (+x): +1.00 (steady!)',
        };

  const activeTop = topOn ? cfg.topVal : 0;
  const activeBot = botOn ? cfg.botVal : 0;
  const total = Number((activeTop + activeBot).toFixed(2));

  const formatSigned = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;

  const isCollapsed = mode === 'resnet' && topOn && !botOn;
  const isAllOff = !topOn && !botOn;
  const totalColor =
    isCollapsed || isAllOff
      ? 'var(--color-domain-6)'
      : total < 0
        ? 'var(--color-domain-5)'
        : 'var(--color-domain-4)';

  const renderTakeaway = () => {
    if (isAllOff) {
      return (
        <>
          <strong className="text-[var(--color-domain-6)]">Signal disconnected!</strong> Both
          parallel paths are turned OFF, so nudging input <strong>x</strong> cannot reach the
          output at all. Combined slope is <strong>dy/dx = 0.00</strong>. Turn on either branch to
          reconnect the flow.
        </>
      );
    }

    if (mode === 'general') {
      if (topOn && botOn) {
        return (
          <>
            <strong className="text-[var(--color-text)]">Parallel paths add together:</strong>{' '}
            Path A multiplies along its chain to push the output up by <strong>+6.00</strong>, while
            Path B pulls it back down by <strong>-4.00</strong>. Adding both branches lets them
            partially cancel to a combined slope of <strong>(+6.00) + (-4.00) = +2.00</strong>. Try
            turning Path B OFF, or switch to <strong>Skip Connection (ResNet)</strong>!
          </>
        );
      }
      if (topOn && !botOn) {
        return (
          <>
            <strong className="text-[var(--color-domain-5)]">Only Path A is active:</strong> With
            Path B turned OFF, nothing pulls against Path A. The full chain slope of{' '}
            <strong>3 × 2 = +6.00</strong> reaches the output untouched. Turn Path B back ON to see
            parallel paths combine!
          </>
        );
      }
      return (
        <>
          <strong className="text-[var(--color-domain-4)]">Only Path B is active:</strong> With
          Path A turned OFF, only Path B carries the nudge, giving a negative combined slope of{' '}
          <strong>4 × (-1) = -4.00</strong> (raising x actually lowers the output). Turn Path A back
          ON to add both paths together.
        </>
      );
    }

    // ResNet / Skip Connection mode
    if (topOn && botOn) {
      return (
        <>
          <strong className="text-[var(--color-domain-4)]">Skip highway saves the gradient!</strong>{' '}
          Even though the deep neural block F(x) shrinks its slope down to <strong>+0.05</strong>,
          adding the parallel skip connection (<strong>+1.00</strong>) keeps the combined slope
          strong at <strong>+1.05</strong>. Toggle <strong>Bottom Skip Path OFF</strong> to watch
          the gradient collapse!
        </>
      );
    }
    if (topOn && !botOn) {
      return (
        <>
          <strong className="text-[var(--color-domain-6)]">Gradient collapsed!</strong> Without the
          bottom skip highway, the learning signal has to squeeze through the deep neural block
          alone, crashing from <strong>+1.05</strong> down to just <strong>+0.05</strong>. Turn the{' '}
          <strong>Bottom Skip Path back ON</strong> to see how ResNets and Transformers rescue deep
          training!
        </>
      );
    }
    return (
      <>
        <strong className="text-[var(--color-domain-4)]">Pure skip highway:</strong> With the deep
        neural block OFF, input x flows straight through the direct skip path with an exact slope of{' '}
        <strong>+1.00</strong>. Turn the top block back ON to add both branches together (
        <strong>+1.05</strong>).
      </>
    );
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Splitting Paths (Parallel Slopes Add Together)
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-xs font-semibold"
          style={{
            backgroundColor: `color-mix(in srgb, ${totalColor} 14%, transparent)`,
            color: totalColor,
          }}
        >
          Combined slope (dy/dx) = {formatSigned(total)}
        </span>
      </div>

      <div className="px-4 pb-3 pt-3">
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            aria-pressed={mode === 'general'}
            onClick={() => {
              setMode('general');
              setTopOn(true);
              setBotOn(true);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              mode === 'general'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Simple 2-Path Split (+6 and -4)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'resnet'}
            onClick={() => {
              setMode('resnet');
              setTopOn(true);
              setBotOn(true);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              mode === 'resnet'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Skip Connection (ResNet / Transformer)
          </button>

          <div className="flex flex-wrap items-center gap-2 sm:ml-auto">
            <button
              type="button"
              aria-pressed={topOn}
              onClick={() => setTopOn((v) => !v)}
              className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs transition-colors ${
                topOn
                  ? 'border-[var(--color-domain-5)] text-[var(--color-domain-5)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] line-through'
              }`}
              style={
                topOn
                  ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-5) 14%, transparent)' }
                  : undefined
              }
            >
              {mode === 'general' ? 'Path A' : 'Deep Block'}: {topOn ? 'ON' : 'OFF'}
            </button>
            <button
              type="button"
              aria-pressed={botOn}
              onClick={() => setBotOn((v) => !v)}
              className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs transition-colors ${
                botOn
                  ? 'border-[var(--color-domain-4)] text-[var(--color-domain-4)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] line-through'
              }`}
              style={
                botOn
                  ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 14%, transparent)' }
                  : undefined
              }
            >
              {mode === 'general' ? 'Path B' : 'Bottom Skip Path'}: {botOn ? 'ON' : 'OFF'}
            </button>
          </div>
        </div>

        <svg
          viewBox="0 0 680 220"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Branching two-path chain rule diagram showing ${cfg.topName} (${topOn ? formatSigned(cfg.topVal) : 'OFF'}) plus ${cfg.botName} (${botOn ? formatSigned(cfg.botVal) : 'OFF'}) equals total effect dy/dx = ${formatSigned(total)}`}
        >
          <defs>
            <marker
              id={topArrowId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-domain-5)" />
            </marker>
            <marker
              id={topArrowDimId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-text-subtle)" fillOpacity="0.4" />
            </marker>
            <marker
              id={botArrowId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-domain-4)" />
            </marker>
            <marker
              id={botArrowDimId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-text-subtle)" fillOpacity="0.4" />
            </marker>
          </defs>

          {/* Top branch Bezier wires with arrowheads */}
          <path
            d="M 92 104 C 145 104, 165 54, 240 54"
            fill="none"
            stroke={topOn ? 'var(--color-domain-5)' : 'var(--color-text-subtle)'}
            strokeWidth={topOn ? 2.8 : 1.5}
            strokeOpacity={topOn ? 1 : 0.3}
            strokeDasharray={topOn ? undefined : '4 4'}
            markerEnd={`url(#${topOn ? topArrowId : topArrowDimId})`}
          />
          <path
            d="M 380 54 C 446 54, 456 96, 510 96"
            fill="none"
            stroke={topOn ? 'var(--color-domain-5)' : 'var(--color-text-subtle)'}
            strokeWidth={topOn ? 2.8 : 1.5}
            strokeOpacity={topOn ? 1 : 0.3}
            strokeDasharray={topOn ? undefined : '4 4'}
            markerEnd={`url(#${topOn ? topArrowId : topArrowDimId})`}
          />

          {/* Bottom branch Bezier wires with arrowheads */}
          <path
            d="M 92 116 C 145 116, 165 166, 240 166"
            fill="none"
            stroke={botOn ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
            strokeWidth={botOn ? 2.8 : 1.5}
            strokeOpacity={botOn ? 1 : 0.3}
            strokeDasharray={botOn ? undefined : '4 4'}
            markerEnd={`url(#${botOn ? botArrowId : botArrowDimId})`}
          />
          <path
            d="M 380 166 C 446 166, 456 124, 510 124"
            fill="none"
            stroke={botOn ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
            strokeWidth={botOn ? 2.8 : 1.5}
            strokeOpacity={botOn ? 1 : 0.3}
            strokeDasharray={botOn ? undefined : '4 4'}
            markerEnd={`url(#${botOn ? botArrowId : botArrowDimId})`}
          />

          {/* Input x node */}
          <circle
            cx={64}
            cy={110}
            r={27}
            fill="var(--color-bg-elevated)"
            stroke="var(--color-accent)"
            strokeWidth="2.4"
          />
          <text
            x={64}
            y={106}
            textAnchor="middle"
            fontSize="9.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Input
          </text>
          <text
            x={64}
            y={121}
            textAnchor="middle"
            fontSize="13.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            x
          </text>

          {/* Top node */}
          <rect
            x={244}
            y={33}
            width={136}
            height={42}
            rx={10}
            fill="var(--color-domain-5)"
            fillOpacity={topOn ? 0.14 : 0.04}
            stroke="var(--color-domain-5)"
            strokeOpacity={topOn ? 0.9 : 0.25}
            strokeWidth="2"
          />
          <text
            x={312}
            y={58}
            textAnchor="middle"
            fontSize="11.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-5)"
            fillOpacity={topOn ? 1 : 0.4}
          >
            {cfg.topBox}
          </text>
          <text
            x={312}
            y={22}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-domain-5)"
            fillOpacity={topOn ? 1 : 0.45}
          >
            {topOn ? cfg.topSummary : `${cfg.topName}: OFF (0.00)`}
          </text>

          {/* Bottom node */}
          <rect
            x={244}
            y={145}
            width={136}
            height={42}
            rx={10}
            fill="var(--color-domain-4)"
            fillOpacity={botOn ? 0.14 : 0.04}
            stroke="var(--color-domain-4)"
            strokeOpacity={botOn ? 0.9 : 0.25}
            strokeWidth="2"
          />
          <text
            x={312}
            y={170}
            textAnchor="middle"
            fontSize="11.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-4)"
            fillOpacity={botOn ? 1 : 0.4}
          >
            {cfg.botBox}
          </text>
          <text
            x={312}
            y={204}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-domain-4)"
            fillOpacity={botOn ? 1 : 0.45}
          >
            {botOn ? cfg.botSummary : `${cfg.botName}: OFF (0.00)`}
          </text>

          {/* Outgoing step-2 multiplier badges */}
          <rect
            x={424}
            y={38}
            width={52}
            height={22}
            rx={6}
            fill="var(--color-bg-elevated)"
            stroke="var(--color-domain-5)"
            strokeOpacity={topOn ? 0.7 : 0.2}
            strokeWidth="1.2"
          />
          <text
            x={450}
            y={53}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-5)"
            fillOpacity={topOn ? 1 : 0.35}
          >
            {cfg.topEdge2}
          </text>

          <rect
            x={424}
            y={162}
            width={52}
            height={22}
            rx={6}
            fill="var(--color-bg-elevated)"
            stroke="var(--color-domain-4)"
            strokeOpacity={botOn ? 0.7 : 0.2}
            strokeWidth="1.2"
          />
          <text
            x={450}
            y={177}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-4)"
            fillOpacity={botOn ? 1 : 0.35}
          >
            {cfg.botEdge2}
          </text>

          {/* Right output sum node: Total effect */}
          <rect
            x={516}
            y={74}
            width={146}
            height={72}
            rx={14}
            fill="var(--color-bg-elevated)"
            stroke={totalColor}
            strokeWidth="2.4"
          />
          <text
            x={589}
            y={96}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-text-muted)"
          >
            Total effect (ADD)
          </text>
          <text
            x={589}
            y={116}
            textAnchor="middle"
            fontSize="13"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={totalColor}
          >
            dy/dx = {formatSigned(total)}
          </text>
          <text
            x={589}
            y={134}
            textAnchor="middle"
            fontSize="9.5"
            fontWeight="500"
            fill="var(--color-text-subtle)"
          >
            Combined slope
          </text>
        </svg>

        {/* Live additive sum readout */}
        <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 text-center font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">Combined slope: </span>
          <span
            className={
              topOn ? 'font-semibold text-[var(--color-domain-5)]' : 'text-[var(--color-text-subtle)] line-through'
            }
          >
            {formatSigned(cfg.topVal)}
          </span>{' '}
          <span className="text-[var(--color-text-muted)]">+</span>{' '}
          <span
            className={
              botOn ? 'font-semibold text-[var(--color-domain-4)]' : 'text-[var(--color-text-subtle)] line-through'
            }
          >
            ({formatSigned(cfg.botVal)})
          </span>{' '}
          <span className="text-[var(--color-text-muted)]">=</span>{' '}
          <strong style={{ color: totalColor }}>{formatSigned(total)}</strong>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {renderTakeaway()}
        </div>
      </div>
    </div>
  );
}
