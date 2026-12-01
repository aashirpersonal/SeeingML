import { useMemo, useState } from 'react';
import { reluApprox, targetWave } from '@lib/utils/neuralNetworks';

const W = 680;
const H = 236;
const PAD = { top: 22, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function ReluHingeApproximatorLab() {
  const [nUnits, setNUnits] = useState<1 | 2 | 4 | 8>(1);

  const sx = (x: number) => Number((PAD.left + (x / 10) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((100 - y) / 100) * PH).toFixed(1));

  const data = useMemo(() => {
    const truePts: string[] = [];
    const approxPts: string[] = [];
    let sqErr = 0;
    const N = 80;
    for (let i = 0; i <= N; i++) {
      const x = (i / N) * 10;
      const yt = targetWave(x);
      const ya = reluApprox(x, nUnits);
      truePts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(yt)}`);
      approxPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(ya)}`);
      sqErr += (yt - ya) * (yt - ya);
    }
    const rmse = Number(Math.sqrt(sqErr / (N + 1)).toFixed(1));
    return { truePath: truePts.join(' '), approxPath: approxPts.join(' '), rmse };
  }, [nUnits]);

  const explain =
    nUnits === 1
      ? '1 ReLU Neuron: just a plain straight plank! It misses both the morning climb and afternoon dip completely (RMSE is huge).'
      : nUnits === 2
        ? '2 Hidden ReLU Neurons: adding one hinge bends the straight wire into a tent shape, already slicing error in half!'
        : nUnits === 4
          ? '4 Hidden ReLU Neurons: four simple hinges fold neatly over the peaks and valleys of the curve.'
          : '8 Hidden ReLU Neurons: practically indistinguishable from the true smooth wave (RMSE ~0.4)! This is the visual heart of the Universal Approximation Theorem: stacking tiny hinged neurons can trace ANY continuous function.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Universal Approximation (Bending ReLU Hinges Onto Any Curve)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Hidden Units: <strong className="text-[var(--color-accent-text)]">{nUnits}</strong> · RMSE:{' '}
          <strong className={data.rmse <= 3 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-text)]'}>
            {data.rmse}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Universal approximation of a curved wave using ${nUnits} ReLU hidden neurons`}>
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}

          {/* Target smooth wave */}
          <path d={data.truePath} fill="none" stroke="#4aaa80" strokeWidth="2.4" strokeDasharray="6 4" />
          {/* Piecewise-linear ReLU sum */}
          <path d={data.approxPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" strokeLinejoin="round" />

          <text x={PAD.left + 10} y={PAD.top + 14} fontSize="10.5" fontWeight="600" fill="#4aaa80">Dashed Green: True Curved Pattern</text>
          <text x={PAD.left + 10} y={PAD.top + 29} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">Solid Purple: Neural Network ({nUnits} ReLU Hinges)</text>
          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Each extra hidden neuron inserts one new bendable joint into the curve
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose hidden layer width">
          {([1, 2, 4, 8] as const).map((n) => (
            <button
              key={n}
              type="button"
              aria-pressed={nUnits === n}
              onClick={() => setNUnits(n)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 font-mono text-xs font-medium transition-colors ${
                nUnits === n
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {n === 1 ? '1 Neuron (Flat)' : `${n} Hidden Neurons`}
            </button>
          ))}
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {explain}
        </p>
      </div>
    </div>
  );
}
