import { useMemo, useState } from 'react';
import { runPermutation, type Column } from './forestPermutation';
import './forest-importance.css';

const columns = { tickets: 'Tickets', tenure: 'Tenure' };
const decision = (stay: boolean) => (stay ? 'Stay' : 'Leave');

function VoteGrid({ votes, tree }: { votes: boolean[]; tree: number }) {
  // Round line caps form dots, square caps form squares. Group the marks by
  // outcome to avoid sending hundreds of extra elements down to the reader.
  const x = (i: number) => (i % 10) * 14 + 7;
  const y = (i: number) => Math.floor(i / 10) * 14 + 7;
  let stay = '',
    leave = '';
  votes.forEach((vote, i) => {
    const mark = `M${x(i)} ${y(i)}h0`;
    if (vote) stay += mark;
    else leave += mark;
  });
  return (
    <svg viewBox="0 0 140 140" aria-hidden="true" fill="none">
      <path d={stay} stroke="var(--color-domain-4)" strokeWidth="9.2" strokeLinecap="round" />
      <path d={leave} stroke="var(--color-domain-6)" strokeWidth="8" strokeLinecap="square" />
      <rect
        x={x(tree) - 6}
        y={y(tree) - 6}
        width="12"
        height="12"
        rx="2"
        stroke="var(--color-text)"
        strokeWidth="1.6"
      />
    </svg>
  );
}

export function ForestImportanceLab() {
  const [column, setColumn] = useState<Column>('tickets');
  const [seed, setSeed] = useState<number | null>(null);
  const [selected, setSelected] = useState(5);
  const [tree, setTree] = useState(0);
  const { rows, original, correct, drop } = useMemo(
    () => runPermutation(column, seed),
    [column, seed],
  );
  const { customer, donor, value, before, after, changed, toStay } = rows[selected];
  const other = column === 'tickets' ? 'tenure' : 'tickets';
  const treeVote = `${decision(before.votes[tree])} → ${decision(after.votes[tree])}`;

  function reset() {
    setColumn('tickets');
    setSeed(null);
    setSelected(5);
    setTree(0);
  }

  return (
    <section className="forest-test" aria-label="Permutation importance with 100 trees">
      <div className="forest-heading">
        <strong>Shuffle one column</strong>
        <div className="forest-controls">
          <div role="group" aria-label="Column to move">
            {(['tickets', 'tenure'] as const).map((key) => (
              <button
                key={key}
                type="button"
                aria-pressed={column === key}
                onClick={() => setColumn(key)}
              >
                {columns[key]}
              </button>
            ))}
          </div>
          <div role="group" aria-label="Order of values">
            <button type="button" aria-pressed={seed === null} onClick={() => setSeed(null)}>
              Shift up one
            </button>
            <button
              type="button"
              aria-pressed={seed !== null}
              onClick={() => setSeed((s) => (s ?? 0) + 1)}
            >
              Shuffle ↻
            </button>
          </div>
        </div>
        <button type="button" onClick={reset}>
          Reset
        </button>
      </div>
      <div className="forest-results">
        <div className="forest-score" role="status" aria-atomic="true">
          <div>
            <span>Correct predictions</span>
            <b>
              {original}/{rows.length} → {correct}/{rows.length}
            </b>
          </div>
          <div>
            <span>Accuracy drop</span>
            <b>
              {drop} <span>points</span>
            </b>
          </div>
          <span className="sr-only">
            {columns[column]}, {seed === null ? 'shift up one' : `shuffle seed ${seed}`}.
          </span>
        </div>
        <div className="forest-key">
          <span>Pick a customer</span>
          <span>
            <b>×</b> Prediction flipped
          </span>
        </div>
        <div role="group" className="forest-customers" aria-label="Validation customers">
          {rows.map((row, i) => (
            <button
              type="button"
              key={row.customer.id}
              aria-pressed={selected === i}
              aria-label={`Customer ${i + 1}, ${decision(row.before.retained)} to ${decision(row.after.retained)}, ${row.flipped ? 'flipped' : 'unchanged'}`}
              onClick={() => setSelected(i)}
            >
              {i + 1}
              <span aria-hidden="true">{row.flipped ? <b>×</b> : '='}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="forest-detail">
        <div className="forest-key">
          <strong>
            Customer {selected + 1} {customer.retained ? 'stayed' : 'left'}
          </strong>
          <span>{seed === null ? 'Shift up one' : `Seed ${seed}`}</span>
        </div>
        <div className="forest-inputs">
          {columns[column]}{' '}
          <b>
            {customer[column]} → {value}
          </b>{' '}
          from customer {donor + 1}
          <span>
            {columns[other]} stays at {customer[other]}
          </span>
        </div>
        <div className="forest-compare" aria-live="polite" aria-atomic="true">
          {[before, after].map((result, i) => (
            <div key={i}>
              <div>
                {i === 0 ? 'Before' : 'After'} <strong>{decision(result.retained)}</strong>
              </div>
              <VoteGrid votes={result.votes} tree={tree} />
              <span>
                <i />
                {result.stay} stay
              </span>
              <span>
                <i />
                {result.votes.length - result.stay} leave
              </span>
            </div>
          ))}
          <span className="sr-only">
            Customer {selected + 1}. {changed} trees changed votes.
          </span>
        </div>
        <div className="forest-changes">
          <strong>
            {changed} of {before.votes.length} trees switched
          </strong>
          <span>
            {toStay} to stay · {changed - toStay} to leave
          </span>
        </div>
        <label className="forest-tree">
          <span>Tree {tree + 1}</span>
          <input
            type="range"
            min={1}
            max={before.votes.length}
            value={tree + 1}
            aria-label="Inspect a tree"
            aria-valuetext={`Tree ${tree + 1}, ${decision(before.votes[tree])} before, ${decision(after.votes[tree])} after`}
            onChange={(event) => setTree(Number(event.target.value) - 1)}
          />
          <span>{treeVote}</span>
        </label>
      </div>
    </section>
  );
}
