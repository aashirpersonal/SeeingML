import { useState } from 'react';
import './lora-matrix.css';

const startA = [2, -1, 1];
const startB = [1, 0, -1];
const base = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];
const input = [1, 1, 1];
const width = 4096;
const count = (n: number) => n.toLocaleString('en-US');
const signed = (n: number) => String(n).replace('-', '−');
const vector = (values: number[]) => `[${values.map(signed).join(', ')}]`;
const dot = (row: number[]) => row.reduce((total, v, i) => total + v * input[i], 0);

type Edit = { factor: 'A' | 'B'; index: number };

function Entry({
  name,
  value,
  onChange,
}: {
  name: string;
  value: number;
  onChange: (n: number) => void;
}) {
  return (
    <label>
      {name}
      <select value={value} onChange={(e) => onChange(Number(e.target.value))}>
        {[-2, -1, 0, 1, 2].map((n) => (
          <option key={n} value={n}>
            {signed(n)}
          </option>
        ))}
      </select>
    </label>
  );
}

export function LoraMatrixLab() {
  const [a, setA] = useState(startA);
  const [b, setB] = useState(startB);
  const [edit, setEdit] = useState<Edit | null>(null);
  const [scale, setScale] = useState(1);
  const [merged, setMerged] = useState(false);
  const [rank, setRank] = useState(8);

  const product = b.map((v) => a.map((u) => v * u));
  const weights = base.map((row, i) => row.map((v, j) => v + scale * product[i][j]));
  // Evaluate the two paths independently. The separate branch first computes Ax.
  const ax = dot(a);
  const separate = base.map((row, i) => dot(row) + scale * b[i] * ax);
  const combined = weights.map(dot);
  const difference = Math.max(...combined.map((v, i) => Math.abs(v - separate[i])));
  const trainable = 2 * width * rank;

  function change(factor: Edit['factor'], index: number, value: number) {
    const setFactor = factor === 'A' ? setA : setB;
    setFactor((values) => values.map((v, i) => (i === index ? value : v)));
    setEdit({ factor, index });
  }

  function reset() {
    setA(startA);
    setB(startB);
    setEdit(null);
    setScale(1);
    setMerged(false);
    setRank(8);
  }

  return (
    <section className="lora-lab" aria-label="Edit a rank-one LoRA update">
      <div className="lora-line lora-heading">
        <strong>A rank-one update</strong>
        <button type="button" className="lora-reset" onClick={reset}>
          Reset
        </button>
      </div>
      <div className="lora-stage">
        <div className="lora-product">
          <strong>Multiply B by A</strong>
          <div className="lora-hint" role="status">
            {edit ? (
              <>
                Only {edit.factor === 'B' ? 'row' : 'column'} {edit.index + 1} uses {edit.factor}
                {'₁₂₃'[edit.index]}. Multiply it by each entry of {edit.factor === 'B' ? 'A' : 'B'}.
              </>
            ) : (
              <>If you change B₂ from 0 to 2, which row of BA will change?</>
            )}
          </div>
          <table aria-label="B times A, with a product at each intersection">
            <thead>
              <tr>
                <th scope="col">BA</th>
                {a.map((v, j) => (
                  <th key={j} scope="col">
                    <Entry name={'A' + '₁₂₃'[j]} value={v} onChange={(n) => change('A', j, n)} />
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {b.map((v, i) => (
                <tr key={i}>
                  <th scope="row">
                    <Entry name={'B' + '₁₂₃'[i]} value={v} onChange={(n) => change('B', i, n)} />
                  </th>
                  {product[i].map((p, j) => (
                    <td
                      key={j}
                      data-active={edit && (edit.factor === 'B' ? i : j) === edit.index}
                      data-sign={Math.sign(p)}
                    >
                      <span>
                        {signed(v)} × {signed(a[j])}
                      </span>
                      <b>{signed(p)}</b>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="lora-merge">
          <div className="lora-line">
            <strong>Full-precision merge</strong>
            <label>
              Scale α/r
              <select value={scale} onChange={(e) => setScale(Number(e.target.value))}>
                <option value="1">1</option>
                <option value="2">2</option>
              </select>
            </label>
          </div>
          <div className="lora-line lora-weights">
            <div>
              <b>{merged ? `W₀ + ${scale} × BA` : 'Frozen W₀'}</b>
              <div>Input x = {vector(input)}</div>
              <div>Ax = {signed(ax)}</div>
            </div>
            <div
              className="lora-grid"
              aria-label={`${merged ? 'Merged' : 'Base'} matrix ${(merged ? weights : base).map(vector).join(', ')}`}
              role="img"
            >
              {(merged ? weights : base).flat().map((v, i) => (
                <span key={i} data-sign={Math.sign(v)}>
                  {signed(v)}
                </span>
              ))}
            </div>
          </div>
          <div className="lora-check" role="status" aria-atomic="true">
            <div className="lora-line">
              <span>
                Before merge<small>W₀x + {scale} × B(Ax)</small>
              </span>
              <b>{vector(separate)}</b>
            </div>
            <div className="lora-line">
              <span>
                After merge<small>(W₀ + {scale} × BA)x</small>
              </span>
              <b>{merged ? vector(combined) : '—'}</b>
            </div>
            <div className="lora-line">
              Max. difference <b>{merged ? difference : '—'}</b>
            </div>
          </div>
          <button type="button" className="lora-action" onClick={() => setMerged(!merged)}>
            {merged ? 'Separate adapter' : 'Merge adapter'}
          </button>
        </div>
      </div>
      <div className="lora-count">
        <div className="lora-line">
          <strong>4,096 × 4,096 layer</strong>
          <div role="group" aria-label="Rank of the large adapter">
            Rank
            {[4, 8, 16, 64].map((r) => (
              <button type="button" key={r} aria-pressed={r === rank} onClick={() => setRank(r)}>
                {r}
              </button>
            ))}
          </div>
        </div>
        <div className="lora-line lora-totals" role="status" aria-atomic="true">
          <span>
            Frozen <b>{count(width * width)}</b>
          </span>
          <span>
            Trainable{' '}
            <b>
              2 × 4,096 × {rank} = {count(trainable)}
            </b>
          </span>
          <span>{((trainable / (width * width)) * 100).toFixed(2)}% of base</span>
        </div>
      </div>
    </section>
  );
}
