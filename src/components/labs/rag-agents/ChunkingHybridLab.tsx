import { useState } from 'react';
import { fuse, policy, queries, refundTerms, retrieve, type Query } from './retrieval';
import './chunking.css';

function Passage({ text }: { text: string }) {
  return (
    <>
      {text.split(/(48 hours|[a-z0-9]+(?:-[a-z0-9]+)*)/gi).map((part, i) => {
        if (part === '48 hours') return <mark key={i}>{part}</mark>;
        if (refundTerms.includes(part.toLowerCase())) return <b key={i}>{part}</b>;
        return part;
      })}
    </>
  );
}

function BoundaryExperiment() {
  const [cut, setCut] = useState(5);
  const [overlap, setOverlap] = useState(0);
  const { ranked, evidence, wordCount, duplicates } = retrieve(cut, overlap);

  return (
    <>
      <div className="retrieval-question">
        Does the 14-day Pro refund window cover a monthly renewal?
      </div>
      <p>
        Drag the cut or use ↑ and ↓. Can you get the monthly deadline into the first two results?
      </p>
      <div className="retrieval-comparison">
        <div>
          <div className="retrieval-label">
            <strong>Handbook · p. 4</strong>
            <span className="font-mono">Cut after {cut}</span>
          </div>
          <div className="retrieval-page">
            <div className="retrieval-line retrieval-columns" aria-hidden="true">
              <span />
              <span>Policy text</span>
              <span className="retrieval-a">A</span>
              <span className="retrieval-b">B</span>
            </div>
            <div className="relative">
              {policy.map((line, i) => (
                <div className="retrieval-line" key={line}>
                  <span className="retrieval-number" aria-hidden="true">
                    {i + 1}
                  </span>
                  <span>{line}</span>
                  <span aria-hidden="true" className={i < cut ? 'retrieval-a' : ''} />
                  <span aria-hidden="true" className={i >= cut - overlap ? 'retrieval-b' : ''} />
                </div>
              ))}
              <input
                className="retrieval-cut"
                type="range"
                min={3}
                max={7}
                value={cut}
                aria-label="Cut the policy after line"
                aria-orientation="vertical"
                aria-valuetext={`After line ${cut}, ${policy[cut - 1]}`}
                onChange={(e) => setCut(e.currentTarget.valueAsNumber)}
              />
              <span
                aria-hidden="true"
                className="retrieval-handle"
                style={{ top: `${(cut / policy.length) * 100}%` }}
              >
                <svg viewBox="0 0 28 18" width="28" height="18">
                  <path
                    d="M8 7h12M8 11h12"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                </svg>
              </span>
            </div>
          </div>
          <label className="retrieval-overlap">
            <span className="retrieval-label">
              <strong>Overlap</strong>
              <span className="font-mono">
                {overlap} {overlap === 1 ? 'line' : 'lines'}
              </span>
            </span>
            <input
              type="range"
              min={0}
              max={3}
              value={overlap}
              aria-label="Overlap in lines"
              onChange={(e) => setOverlap(e.currentTarget.valueAsNumber)}
            />
          </label>
          <p>Copy lines from the end of A into B.</p>
        </div>
        <div className="retrieval-ranks">
          <div className="retrieval-label">
            <strong>Search results</strong>
            <span>Two slots</span>
          </div>
          <ol>
            {ranked.map(({ id, hits, text }, i) => (
              <li key={id}>
                <div className="retrieval-label">
                  <strong>
                    <span className={`retrieval-id retrieval-${id.toLowerCase()}`}>{id}</span>
                    {i === 2 ? 'Left out' : `Kept · #${i + 1}`}
                  </strong>
                  <span className="retrieval-score">
                    {hits.length}/{refundTerms.length}
                    <span aria-hidden="true">
                      {refundTerms.map((term, j) => (
                        <i key={term} className={j < hits.length ? 'hit' : ''} />
                      ))}
                    </span>
                  </span>
                </div>
                <Passage text={text} />
              </li>
            ))}
          </ol>
          <p>
            One point per distinct <b>bold</b> term. Ties go in A, B, C order. C is a separate FAQ.
          </p>
        </div>
        <div className="retrieval-verdict" role="status">
          <div className="retrieval-label">
            <strong style={{ color: evidence ? 'var(--color-domain-4)' : 'var(--color-domain-5)' }}>
              {evidence ? `48 hours in ${evidence.id}` : 'Monthly deadline missing'}
            </strong>
            <span className="font-mono">
              {wordCount} words · {duplicates} duplicates
            </span>
          </div>
          {evidence
            ? 'After three days, a monthly renewal is already past the deadline.'
            : 'B ranks third. Move the cut to line 7 or add more overlap.'}
        </div>
      </div>
    </>
  );
}

function HybridExperiment() {
  const [query, setQuery] = useState<Query>('invoice');
  const [depth, setDepth] = useState(2);
  const { terms, tags, question, relevant } = queries[query];
  const results = fuse(query, depth);
  const position = results.findIndex((p) => p.id === relevant) + 1;

  return (
    <>
      <div className="retrieval-tools">
        <div role="group" aria-label="Example question">
          <button
            type="button"
            aria-pressed={query === 'invoice'}
            onClick={() => setQuery('invoice')}
          >
            INV-402
          </button>
          <button
            type="button"
            aria-pressed={query === 'paraphrase'}
            onClick={() => setQuery('paraphrase')}
          >
            Money back
          </button>
        </div>
        <div className="flex items-center gap-2">
          <strong>Keep per list</strong>
          <div role="group" aria-label="Candidates per list">
            {[1, 2].map((n) => (
              <button key={n} type="button" aria-pressed={depth === n} onClick={() => setDepth(n)}>
                {n}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="retrieval-question">{question}</div>
      <p>
        Rank six passages twice. Count distinct matching words, then count matching topic tags.
        Hand-picked tags stand in for meaning search. Only matches appear.
      </p>
      <div className="retrieval-signals">
        <span>
          <b>Words</b> {terms.join(' · ')}
        </span>
        <span>
          <b>Topics</b> {tags.join(' · ')}
        </span>
      </div>
      <ol className="retrieval-fusion">
        {results.map(({ id, text, words, topics, wordRank, topicRank, score }, i) => (
          <li key={id}>
            <div className="retrieval-label">
              <strong>
                {score ? `#${i + 1}` : 'Out'} · {id}
              </strong>
              <span className="font-mono">RRF {score.toFixed(4)}</span>
            </div>
            {text}
            <div className="retrieval-signals">
              <span data-discarded={wordRank > depth}>
                <b>Words {wordRank ? `#${wordRank}` : '–'}</b> {words.join(' · ')}
              </span>
              <span data-discarded={topicRank > depth}>
                <b>Topics {topicRank ? `#${topicRank}` : '–'}</b> {topics.join(' · ')}
              </span>
            </div>
          </li>
        ))}
      </ol>
      <div className="retrieval-verdict" role="status">
        <strong>
          {query === 'invoice' ? 'The tax ID rule' : 'The refund policy'} ({relevant}) ranks #
          {position}.
        </strong>{' '}
        {depth === 1
          ? 'Each first pick earns 1/61. Keywords break the tie. Keep two per list to see what changes.'
          : 'Both lists contribute to its score of 1/61 + 1/62. Try keeping only the first pick from each list.'}
      </div>
      <p className="mt-3">
        Each kept rank adds 1 / (60 + rank). A crossed-out rank adds zero. Exact ties favor the
        keyword list.
      </p>
    </>
  );
}

export function ChunkingHybridLab() {
  const [part, setPart] = useState<'chunking' | 'hybrid'>('chunking');
  return (
    <div className="retrieval-lab">
      <div className="retrieval-tools">
        <strong>Lab 2 · Retrieval</strong>
        <div role="group" aria-label="Choose lab part">
          <button
            type="button"
            aria-pressed={part === 'chunking'}
            onClick={() => setPart('chunking')}
          >
            1 · Chunking
          </button>
          <button type="button" aria-pressed={part === 'hybrid'} onClick={() => setPart('hybrid')}>
            2 · Hybrid search
          </button>
        </div>
      </div>
      <div hidden={part !== 'chunking'}>
        <BoundaryExperiment />
      </div>
      <div hidden={part !== 'hybrid'}>
        <HybridExperiment />
      </div>
    </div>
  );
}
