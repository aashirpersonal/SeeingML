import { useId, useMemo, useState } from 'react';
import { entropyFromP, giniFromP } from '@lib/utils/decisionTree';

const W = 680;
const H = 256;
const PAD = { top: 40, right: 24, bottom: 46, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;
const JAR_SLOTS = Array.from({ length: 20 }, (_, idx) => idx);

export function GiniVsEntropyLab() {
  const [pct, setPct] = useState(50); // integer 0..100
  const sliderId = useId();
  const p = pct / 100;

  const sx = (v: number) => Number((PAD.left + v * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + (1 - v) * PH).toFixed(1));

  const paths = useMemo(() => {
    const giniPts: string[] = [];
    const entPts: string[] = [];
    const halfEntPts: string[] = [];
    for (let i = 0; i <= 100; i += 2) {
      const x = i / 100;
      const g = giniFromP(x);
      const e = entropyFromP(x);
      giniPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(g)}`);
      entPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(e)}`);
      halfEntPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(e / 2)}`);
    }
    return {
      gini: giniPts.join(' '),
      entropy: entPts.join(' '),
      halfEntropy: halfEntPts.join(' '),
    };
  }, []);

  const curGini = giniFromP(p);
  const curEnt = entropyFromP(p);
  const curHalfEnt = curEnt / 2;
  const greenDots = Math.round(p * 20);
  const coralDots = 20 - greenDots;

  const jarStatus =
    pct === 0 || pct === 100
      ? { text: 'Pure Jar (0 Mess)', tone: 'border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]' }
      : pct >= 42 && pct <= 58
        ? { text: 'Max Mess (50/50 Mix)', tone: 'border-[var(--color-domain-5)]/50 bg-[var(--color-domain-5)]/15 text-[var(--color-domain-5)]' }
        : { text: 'Partially Mixed', tone: 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]' };

  const label =
    pct === 0 || pct === 100
      ? 'Pure bucket (0% messiness)! Every marble in the jar is the exact same color, so both Gini Impurity and Shannon Entropy drop to 0.00 and the tree stops splitting here.'
      : pct >= 42 && pct <= 58
        ? 'Maximum messiness (near 50/50 coin flip)! With an even mix of green and coral marbles, both Gini Impurity (0.50) and Shannon Entropy (1.00) peak right at the center.'
        : 'Half the entropy and Gini have similar shapes. Compare the gap near the ends. The two criteria can rank candidate splits differently.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Gini Impurity vs. Shannon Entropy (Same Shape!)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Gini: <strong className="text-[var(--color-accent-text)]">{curGini.toFixed(3)}</strong> · Entropy:{' '}
          <strong className="text-[var(--color-domain-5)]">{curEnt.toFixed(3)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        {/* Visual 20-dot Mix Jar */}
        <div className="mb-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="font-semibold text-[var(--color-text)]">
              20-Marble Bucket Mix Jar:{' '}
              <span className="font-mono text-[var(--color-domain-4)]">{greenDots} Approved</span> ·{' '}
              <span className="font-mono text-[var(--color-domain-6)]">{coralDots} Rejected</span>
            </div>
            <span className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${jarStatus.tone}`}>
              {jarStatus.text}
            </span>
          </div>

          <div
            className="grid grid-cols-10 gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 sm:grid-cols-[repeat(20,minmax(0,1fr))] sm:gap-1.5"
            role="img"
            aria-label={`Mix jar showing ${greenDots} green approved marbles and ${coralDots} coral rejected marbles`}
          >
            {JAR_SLOTS.map((slot) => {
              const isGreen = slot < greenDots;
              return (
                <div key={slot} className="flex items-center justify-center">
                  <span
                    className={`block h-4 w-4 rounded-full border border-[var(--color-bg)] shadow-sm transition-colors duration-150 ${
                      isGreen ? 'bg-[var(--color-domain-4)]' : 'bg-[var(--color-domain-6)]'
                    }`}
                  />
                </div>
              );
            })}
          </div>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Comparison curve of Gini Impurity, Shannon Entropy, and Half-Entropy across share of green approvals"
        >
          {/* Top Legend Band (no curve overlap!) */}
          <g>
            <line x1={66} x2={84} y1={18} y2={18} stroke="var(--color-domain-5)" strokeWidth="2.6" strokeLinecap="round" />
            <circle cx={75} cy={18} r={3.2} fill="var(--color-domain-5)" />
            <text x={90} y={22} fontSize="10.5" fontWeight="600" fill="var(--color-domain-5)">
              Shannon Entropy (0 to 1.00)
            </text>

            <line
              x1={276}
              x2={298}
              y1={18}
              y2={18}
              stroke="var(--color-domain-5)"
              strokeWidth="1.8"
              strokeDasharray="4 3"
              opacity={0.9}
            />
            <text x={304} y={22} fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
              Half-Entropy (dashed)
            </text>

            <line x1={454} x2={472} y1={18} y2={18} stroke="var(--color-accent)" strokeWidth="2.8" strokeLinecap="round" />
            <circle cx={463} cy={18} r={3.2} fill="var(--color-accent)" />
            <text x={478} y={22} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
              Gini Impurity (0 to 0.50)
            </text>
          </g>

          {/* Grid & axes */}
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text
                x={PAD.left - 8}
                y={sy(v) + 4}
                textAnchor="end"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {v.toFixed(2)}
              </text>
            </g>
          ))}
          {[0, 25, 50, 75, 100].map((v) => (
            <text
              key={v}
              x={sx(v / 100)}
              y={PAD.top + PH + 16}
              textAnchor="middle"
              fontSize="10"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {v}%
            </text>
          ))}

          {/* Curves */}
          <path d={paths.entropy} fill="none" stroke="var(--color-domain-5)" strokeWidth="2.5" strokeLinecap="round" />
          <path
            d={paths.halfEntropy}
            fill="none"
            stroke="var(--color-domain-5)"
            strokeWidth="1.6"
            strokeDasharray="4 3"
            opacity={0.85}
          />
          <path d={paths.gini} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" strokeLinecap="round" />

          {/* Current vertical probe */}
          <line
            x1={sx(p)}
            x2={sx(p)}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-text-subtle)"
            strokeDasharray="3 3"
          />
          <circle cx={sx(p)} cy={sy(curEnt)} r={5.5} fill="var(--color-domain-5)" stroke="var(--color-bg)" strokeWidth="1.8" />
          <circle cx={sx(p)} cy={sy(curHalfEnt)} r={4} fill="var(--color-bg)" stroke="var(--color-domain-5)" strokeWidth="1.8" />
          <circle cx={sx(p)} cy={sy(curGini)} r={5.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="1.8" />

          {/* Axis labels */}
          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Share of Green Approvals
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Messiness Score
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Share of Green Approvals: {pct}% ({100 - pct}% Coral Rejections)
          </label>
          <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
            Gini {curGini.toFixed(3)} · Half-Entropy {curHalfEnt.toFixed(3)}
          </span>
        </div>
        <input
          id={sliderId}
          type="range"
          min={0}
          max={100}
          step={1}
          value={pct}
          onChange={(e) => setPct(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {label}
        </div>
      </div>
    </div>
  );
}
