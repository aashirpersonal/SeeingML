import { useMemo, useState } from 'react';
import {
  CAUSAL_TOKENS,
  buildCausalDependencyMatrix,
  type CausalCellState,
} from '@lib/utils/promptCachingEngine';

function cellAppearance(state: CausalCellState): {
  fill: string;
  fillOpacity: number;
  stroke: string;
  strokeWidth: number;
  glyph: string;
  glyphFill: string;
} {
  switch (state) {
    case 'frozen':
      return {
        fill: 'var(--color-domain-4)',
        fillOpacity: 0.28,
        stroke: 'var(--color-domain-4)',
        strokeWidth: 1.4,
        glyph: 'OK',
        glyphFill: 'var(--color-text)',
      };
    case 'mutated-origin':
      return {
        fill: 'var(--color-domain-6)',
        fillOpacity: 0.92,
        stroke: 'var(--color-text)',
        strokeWidth: 2,
        glyph: 'EDIT',
        glyphFill: 'var(--color-bg)',
      };
    case 'direct-dependency':
      return {
        fill: 'var(--color-domain-6)',
        fillOpacity: 0.56,
        stroke: 'var(--color-domain-6)',
        strokeWidth: 1.5,
        glyph: '<-',
        glyphFill: 'var(--color-bg)',
      };
    case 'cascade-invalidated':
      return {
        fill: 'var(--color-domain-6)',
        fillOpacity: 0.18,
        stroke: 'var(--color-domain-6)',
        strokeWidth: 1,
        glyph: 'x',
        glyphFill: 'var(--color-domain-6)',
      };
    case 'masked':
    default:
      return {
        fill: 'var(--color-bg-elevated)',
        fillOpacity: 0.35,
        stroke: 'var(--color-border-subtle)',
        strokeWidth: 0.8,
        glyph: '',
        glyphFill: 'var(--color-text-subtle)',
      };
  }
}

export function CausalPrefixWhyLab() {
  // Default to Token 2 ("Time") so users immediately see how an early edit cascades down
  const [mutatedIndex, setMutatedIndex] = useState<number>(1);

  const matrix = useMemo(() => buildCausalDependencyMatrix(mutatedIndex), [mutatedIndex]);

  const CELL = 36;
  const GAP = 4;
  const STEP = CELL + GAP;
  const GRID_X = 92;
  const GRID_Y = 56;
  const RIGHT_X = 408;

  return (
    <section
      aria-label="Causal Self-Attention Prefix Dependency Interactive Lab"
      className="not-prose my-6 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] shadow-sm"
    >
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-domain-7)]/40 bg-[var(--color-domain-7)]/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-text)]">
            LAB 2 · CAUSAL ATTENTION LAW
          </span>
          <h3 className="m-0 text-sm font-bold text-[var(--color-text)]">
            Click Any Token to Mutate It
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Quick comparison presets">
          {[
            { idx: 0, label: 'Edit Token 1 (0% reused)' },
            { idx: 5, label: 'Edit Token 6 (71% reused)' },
          ].map((preset) => (
            <button
              key={preset.idx}
              type="button"
              aria-pressed={mutatedIndex === preset.idx}
              onClick={() => setMutatedIndex(preset.idx)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                mutatedIndex === preset.idx
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* 7 Clickable Token Chips */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3 sm:px-5">
        <div className="mb-2 text-xs text-[var(--color-text-muted)]">
          Choose which single token changes between Turn 1 and Turn 2:
        </div>
        <div className="flex flex-wrap gap-2" role="group" aria-label="Select mutated token">
          {CAUSAL_TOKENS.map((tok) => {
            const isMutated = tok.index === mutatedIndex;
            const isFrozen = tok.index < mutatedIndex;
            return (
              <button
                key={tok.chip}
                type="button"
                aria-pressed={isMutated}
                onClick={() => setMutatedIndex(tok.index)}
                style={{
                  borderColor: isMutated
                    ? 'var(--color-domain-6)'
                    : isFrozen
                      ? 'var(--color-domain-4)'
                      : 'color-mix(in srgb, var(--color-domain-6) 50%, var(--color-border))',
                  backgroundColor: isMutated
                    ? 'var(--color-domain-6)'
                    : isFrozen
                      ? 'color-mix(in srgb, var(--color-domain-4) 14%, var(--color-bg-subtle))'
                      : 'color-mix(in srgb, var(--color-domain-6) 9%, var(--color-bg-subtle))',
                  color: isMutated ? 'var(--color-bg)' : 'var(--color-text)',
                }}
                className="flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border px-3 py-1.5 font-mono text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                <span>{tok.tokenNumber}.</span>
                <span>[{tok.chip}]</span>
                <span className="text-[10px]">
                  {isMutated ? 'EDIT' : isFrozen ? 'HIT' : 'MISS'}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Declarative React SVG: 7x7 Causal Attention Triangle + KV Vector Reuse Summary */}
      <div className="p-4 sm:p-5">
        <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-2 sm:p-3">
          <svg
            role="img"
            aria-label={`Causal attention matrix when Token ${matrix.mutatedToken.tokenNumber} (${matrix.mutatedToken.chip}) changes: ${matrix.reusedTokens} of 7 tokens (${matrix.reusedTokenPct}%) stay frozen and reusable, while ${matrix.invalidatedTokens} tokens must recompute.`}
            viewBox="0 0 680 356"
            className="h-auto w-full"
          >
            {/* Section headings inside SVG */}
            <text
              x={GRID_X + (7 * STEP) / 2}
              y="20"
              textAnchor="middle"
              fontSize="11.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-text)"
            >
              CAUSAL ATTENTION TRIANGLE (KEYS = COLUMNS)
            </text>
            <text
              x={RIGHT_X + 125}
              y="20"
              textAnchor="middle"
              fontSize="11.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-text)"
            >
              KV CACHE STATE PER TOKEN
            </text>

            {/* Column headers (Keys) */}
            {CAUSAL_TOKENS.map((tok) => {
              const cx = GRID_X + tok.index * STEP + CELL / 2;
              const isMut = tok.index === mutatedIndex;
              return (
                <text
                  key={`col-${tok.chip}`}
                  x={cx}
                  y="44"
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight={isMut ? '800' : '600'}
                  fontFamily="var(--font-mono)"
                  fill={
                    isMut
                      ? 'var(--color-domain-6)'
                      : tok.index < mutatedIndex
                        ? 'var(--color-domain-4)'
                        : 'var(--color-text-muted)'
                  }
                >
                  {tok.chip}
                </text>
              );
            })}

            {/* Row labels (Queries) + Right-side KV Vector Cards */}
            {CAUSAL_TOKENS.map((tok) => {
              const y = GRID_Y + tok.index * STEP;
              const isFrozen = tok.index < mutatedIndex;
              const isMut = tok.index === mutatedIndex;

              return (
                <g key={`row-${tok.chip}`}>
                  {/* Left Row Label */}
                  <text
                    x={GRID_X - 10}
                    y={y + CELL / 2 + 4}
                    textAnchor="end"
                    fontSize="11"
                    fontWeight={isMut ? '800' : '600'}
                    fontFamily="var(--font-mono)"
                    fill={
                      isMut
                        ? 'var(--color-domain-6)'
                        : isFrozen
                          ? 'var(--color-domain-4)'
                          : 'var(--color-text-muted)'
                    }
                  >
                    {tok.tokenNumber}. {tok.chip}
                  </text>

                  {/* Right KV Status Bar */}
                  <rect
                    x={RIGHT_X}
                    y={y + 2}
                    width="252"
                    height={CELL - 4}
                    rx="7"
                    fill={isFrozen ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                    fillOpacity={isMut ? 0.28 : isFrozen ? 0.16 : 0.12}
                    stroke={isFrozen ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                    strokeWidth={isMut ? 2 : 1.2}
                  />
                  <text
                    x={RIGHT_X + 12}
                    y={y + CELL / 2 + 4}
                    fontSize="11"
                    fontWeight="700"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text)"
                  >
                    K{tok.tokenNumber}, V{tok.tokenNumber} [{tok.chip}]
                  </text>
                  <text
                    x={RIGHT_X + 240}
                    y={y + CELL / 2 + 4}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight="700"
                    fontFamily="var(--font-mono)"
                    fill={isFrozen ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                  >
                    {isFrozen ? 'FROZEN HIT' : isMut ? 'CHANGED ORIGIN' : 'INVALIDATED'}
                  </text>
                </g>
              );
            })}

            {/* 7x7 Attention Cells */}
            {matrix.cells.map((cell) => {
              const x = GRID_X + cell.col * STEP;
              const y = GRID_Y + cell.row * STEP;
              const app = cellAppearance(cell.state);

              return (
                <g key={`c-${cell.row}-${cell.col}`}>
                  <rect
                    x={x}
                    y={y}
                    width={CELL}
                    height={CELL}
                    rx="6"
                    fill={app.fill}
                    fillOpacity={app.fillOpacity}
                    stroke={app.stroke}
                    strokeWidth={app.strokeWidth}
                    strokeDasharray={cell.state === 'masked' ? '2 2' : undefined}
                  />
                  {app.glyph && (
                    <text
                      x={x + CELL / 2}
                      y={y + CELL / 2 + 4}
                      textAnchor="middle"
                      fontSize={app.glyph.length > 2 ? '8.5' : '10'}
                      fontWeight="700"
                      fontFamily="var(--font-mono)"
                      fill={app.glyphFill}
                    >
                      {app.glyph}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Horizontal prefix boundary line separating Frozen vs Cascade rows */}
            {mutatedIndex > 0 && (
              <g>
                <line
                  x1="22"
                  y1={GRID_Y + mutatedIndex * STEP - 2}
                  x2="660"
                  y2={GRID_Y + mutatedIndex * STEP - 2}
                  stroke="var(--color-domain-5)"
                  strokeWidth="1.8"
                  strokeDasharray="5 4"
                />
              </g>
            )}

            {/* Legend Row at Bottom */}
            <g transform="translate(26, 342)">
              <rect x="0" y="-10" width="12" height="12" rx="3" fill="var(--color-domain-4)" fillOpacity="0.35" stroke="var(--color-domain-4)" />
              <text x="18" y="0" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Frozen KV (Reused)
              </text>

              <rect x="160" y="-10" width="12" height="12" rx="3" fill="var(--color-domain-6)" fillOpacity="0.9" />
              <text x="178" y="0" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Edited Token
              </text>

              <rect x="282" y="-10" width="12" height="12" rx="3" fill="var(--color-domain-6)" fillOpacity="0.55" stroke="var(--color-domain-6)" />
              <text x="300" y="0" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Attends Back to Edit
              </text>

              <rect x="462" y="-10" width="12" height="12" rx="3" fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeDasharray="2 2" />
              <text x="480" y="0" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Masked Future
              </text>
            </g>
          </svg>
        </div>

        {/* Crisp 1-Line Comparison Strip */}
        <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              KV Prefix Reused
            </span>
            <span
              className="font-mono text-base font-bold"
              style={{
                color: matrix.reusedTokenPct >= 50 ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
              }}
            >
              {matrix.reusedTokenPct}% ({matrix.reusedTokens} of 7 tokens)
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Attention Math Saved
            </span>
            <span className="font-mono text-base font-bold text-[var(--color-text)]">
              {matrix.reusedAttentionPct}% ({matrix.reusedCausalCells}/{matrix.totalCausalCells} cells)
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Benchmark Contrast
            </span>
            <span className="font-mono text-xs font-semibold text-[var(--color-text-muted)]">
              Token 1 edit: 0% | Token 6 edit: 71%
            </span>
          </div>
        </div>
      </div>

      {/* Live Coach Explanation Bar */}
      <div
        aria-live="polite"
        style={{
          borderTopColor: matrix.reusedTokenPct >= 50 ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
          backgroundColor:
            matrix.reusedTokenPct >= 50
              ? 'color-mix(in srgb, var(--color-domain-4) 9%, var(--color-bg-elevated))'
              : 'color-mix(in srgb, var(--color-domain-6) 9%, var(--color-bg-elevated))',
        }}
        className="flex items-start gap-2.5 border-t px-4 py-3 sm:px-5"
      >
        <span
          aria-hidden="true"
          style={{
            backgroundColor: matrix.reusedTokenPct >= 50 ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
          }}
          className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full"
        />
        <div className="m-0 text-xs leading-relaxed font-medium text-[var(--color-text)] sm:text-sm">
          {matrix.explanation}
        </div>
      </div>
    </section>
  );
}
