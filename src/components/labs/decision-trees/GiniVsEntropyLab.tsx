import { useId, useMemo, useState } from 'react';
import { entropyFromP, giniFromP } from '@lib/utils/decisionTree';

const W = 680;
const H = 230;
const PAD = { top: 24, right: 28, bottom: 42, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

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

  const label =
    pct === 0 || pct === 100
      ? 'Pure bucket (0% messiness)! Every row has the exact same class, so both Gini and Entropy equal 0 and the tree stops splitting here.'
      : pct >= 42 && pct <= 58
        ? 'Maximum uncertainty (near 50/50 coin flip)! Both Gini (0.50) and Shannon Entropy (1.00 bit) peak right at the centre.'
        : 'Partially sorted bucket: notice how the dashed half-Entropy curve sits almost on top of Gini everywhere. That is why Gini and Entropy pick the exact same split roughly 98% of the time!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Gini Impurity vs. Shannon Entropy (Same Shape!)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Gini: <strong className="text-[var(--color-accent-text)]">{curGini.toFixed(3)}</strong> · Entropy:{' '}
          <strong className="text-[#d4904a]">{curEnt.toFixed(3)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label="Comparison curve of Gini Impurity and Shannon Entropy across class probability p">
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v.toFixed(2)}</text>
            </g>
          ))}
          {[0, 25, 50, 75, 100].map((v) => (
            <text key={v} x={sx(v / 100)} y={H - 20} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}%</text>
          ))}

          {/* Curves */}
          <path d={paths.entropy} fill="none" stroke="#d4904a" strokeWidth="2.5" strokeLinecap="round" />
          <path d={paths.halfEntropy} fill="none" stroke="#d4904a" strokeWidth="1.4" strokeDasharray="4 3" opacity={0.75} />
          <path d={paths.gini} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" strokeLinecap="round" />

          {/* Current vertical probe */}
          <line x1={sx(p)} x2={sx(p)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-text-subtle)" strokeDasharray="3 3" />
          <circle cx={sx(p)} cy={sy(curEnt)} r={5.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="1.8" />
          <circle cx={sx(p)} cy={sy(curGini)} r={5.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="1.8" />

          <text x={PAD.left + 10} y={PAD.top + 14} fontSize="10.5" fontWeight="600" fill="#d4904a">● Shannon Entropy (0 to 1 bit)</text>
          <text x={PAD.left + 10} y={PAD.top + 29} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">● Gini Impurity (0 to 0.50, faster: no logs!)</text>
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Share of Approved Loans Inside Bucket (p)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Bucket Mix ({pct}% Approved / {100 - pct}% Rejected)
          </label>
          <span className="font-mono text-[var(--color-text-muted)]">p = {p.toFixed(2)}</span>
        </div>
        <input id={sliderId} type="range" min={0} max={100} step={1} value={pct} onChange={(e) => setPct(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {label}
        </p>
      </div>
    </div>
  );
}
