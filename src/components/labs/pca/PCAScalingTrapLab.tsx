import { useState } from 'react';

const HOMES = [
  [25000, 35, 1], [42000, 55, 1], [44000, 78, 3], [56000, 66, 2],
  [72000, 95, 3], [93000, 77, 2], [96000, 140, 4], [120000, 116, 3],
];
const NAMES = ['Annual income (£)', 'Floor area (m²)', 'Bedrooms'];
const COLORS = ['var(--color-accent)', 'var(--color-domain-4)', 'var(--color-domain-5)'];

function firstDirection(standardize:boolean) {
  const cols = NAMES.map((name,i) => {
    const values = HOMES.map(row=>row[i]);
    const mean = values.reduce((a,b)=>a+b,0)/values.length;
    const centered = values.map(x=>x-mean);
    const sd = Math.hypot(...centered)/Math.sqrt(values.length);
    return {name,sd,values:standardize?centered.map(v=>v/sd):centered};
  });
  const dot = (a:number[], b:number[])=>a.reduce((sum,x,i)=>sum+x*b[i],0);
  const gram = cols.map(c=>cols.map(other=>dot(c.values,other.values)));
  // Power iteration on XᵀX. The leading eigenvalue is isolated in both small examples.
  let axis = [1,1,1];
  for(let iteration=0; iteration<32;iteration++){
    const next = gram.map(row=>dot(row,axis));
    const norm = Math.hypot(...next);
    axis = next.map(value=>value/norm);
  }
  return cols.map(({name,sd},i)=>({
    name, scaleNote:standardize?'Standard deviation · 1':`Standard deviation · ${sd.toFixed(1)}`,
    color:COLORS[i],share:100*axis[i]**2
  }));
}

export function PCAScalingTrapLab() {
  const [scaled, setScaled] = useState(false);
  const loadings=firstDirection(scaled);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: scaled ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            How units change the first principal direction
          </span>
        </div>

        <div
          className="flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Toggle feature rescaling before PCA"
        >
          <button
            type="button"
            aria-pressed={!scaled}
            onClick={() => setScaled(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !scaled
                ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Raw Unscaled Units
          </button>
          <button
            type="button"
            aria-pressed={scaled}
            onClick={() => setScaled(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scaled
                ? 'bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Rescaled to Equal Spread (SD = 1)
          </button>
        </div>
      </div>

      <div className="space-y-3 p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-medium text-[var(--color-text)]">
            Squared coefficients of the PC1 direction
          </span>
          <span className="font-mono text-[var(--color-text-subtle)]">
            Eight example homes
          </span>
        </div>

        {loadings.map((l) => (
          <div
            key={l.name}
            className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3"
          >
            <div className="mb-0.5 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-[var(--color-text)]">{l.name}</span>
              <span className="font-mono font-bold text-[var(--color-text)]">{l.share > 99.99 ? '>99.99%' : l.share < 0.01 ? '<0.01%' : l.share.toFixed(1)+'%'}</span>
            </div>
            <div className="mb-2 text-[11px] text-[var(--color-text-subtle)]">{l.scaleNote}</div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full transition-all duration-200"
                style={{ width: `${l.share}%`, backgroundColor: l.color }}
              />
            </div>
          </div>
        ))}

        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {scaled ? 'All three columns now have unit spread. Their correlations determine the direction. Equal spread does not imply equal coefficients.'
            : 'In pounds the income column varies on a much larger numerical scale. Try rescaling before comparing the three coefficients.'}
          {' '}Each bar is the squared coefficient of a unit vector. The three values add to 100%. Prediction accuracy needs a separate test.
        </div>
        <details className="text-xs">
          <summary className="cursor-pointer">Inspect the example homes and method</summary>
          <p className="my-2">Subtract each column’s mean. In the scaled view divide by its population standard deviation. Power iteration on the resulting cross-product matrix estimates the first principal direction.</p>
          <table className="w-full text-right"><thead><tr>{NAMES.map(name=><th key={name}>{name}</th>)}</tr></thead>
            <tbody>{HOMES.map(row=><tr key={row[0]}>{row.map((x,i)=><td key={i}>{x}</td>)}</tr>)}</tbody>
          </table>
        </details>
      </div>
    </div>
  );
}
