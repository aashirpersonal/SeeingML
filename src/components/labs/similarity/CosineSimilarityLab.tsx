import { useId, useState } from 'react';

const W = 680;
const H = 235;
const PAD = { top: 24, right: 32, bottom: 44, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function CosineSimilarityLab() {
  const [reportScale, setReportScale] = useState(4); // 1x..5x length multiplier for long football article
  const scaleId = useId();

  // Word counts: [mentions of "Football", mentions of "Goals"]
  const tweetA = { x: 3, y: 2, label: 'Short Match Tweet [3, 2]' };
  const reportB = {
    x: 3 * reportScale,
    y: 2 * reportScale,
    label: `Long Match Report [${3 * reportScale}, ${2 * reportScale}]`,
  };
  const recipeC = { x: 1, y: 8, label: 'Cooking Blog [1, 8]' };

  const sx = (v: number) => Number((PAD.left + (v / 18) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((12 - v) / 12) * PH).toFixed(1));

  const eucAB = Number(Math.hypot(reportB.x - tweetA.x, reportB.y - tweetA.y).toFixed(1));
  const eucAC = Number(Math.hypot(recipeC.x - tweetA.x, recipeC.y - tweetA.y).toFixed(1));

  const cosSim = (a: { x: number; y: number }, b: { x: number; y: number }) =>
    Number(((a.x * b.x + a.y * b.y) / (Math.hypot(a.x, a.y) * Math.hypot(b.x, b.y))).toFixed(2));

  const cosAB = cosSim(tweetA, reportB);
  const cosAC = cosSim(tweetA, recipeC);

  const reaction =
    eucAC < eucAB
      ? `Look at that Euclidean failure! Because the Long Match Report is ${reportScale}x longer, Euclidean distance says the Short Match Tweet is closer to the unrelated Cooking Blog (${eucAC}) than to the Match Report about the exact same game (${eucAB})! Meanwhile Cosine Similarity scores A & B at a perfect ${cosAB.toFixed(2)} (0° angle!).`
      : `At 1x length, both Euclidean and Cosine agree. Now slide Report Length up to 4x or 5x to watch Euclidean get fooled by document length while Cosine stays locked at 1.00!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why Text Search &amp; AI Embeddings Use Cosine Similarity
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-domain-4)]">
          Cosine(Tweet, Report) = <strong>{cosAB.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label="Word-count vectors comparing Euclidean distance versus Cosine angle for short versus long football articles and a cooking blog">
          {[0, 4, 8, 12].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}
          {[0, 3, 6, 9, 12, 15, 18].map((v) => (
            <text key={v} x={sx(v)} y={H - 20} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
          ))}
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Mentions of &quot;Football&quot; (X) vs. &quot;Goals / Kitchen&quot; (Y)
          </text>

          {/* Origin vectors */}
          <line x1={sx(0)} y1={sy(0)} x2={sx(reportB.x)} y2={sy(reportB.y)} stroke="#4aaa80" strokeWidth="3" />
          <line x1={sx(0)} y1={sy(0)} x2={sx(tweetA.x)} y2={sy(tweetA.y)} stroke="var(--color-accent)" strokeWidth="3.5" />
          <line x1={sx(0)} y1={sy(0)} x2={sx(recipeC.x)} y2={sy(recipeC.y)} stroke="#c45c5c" strokeWidth="2.6" />

          {/* Euclidean chords */}
          <line x1={sx(tweetA.x)} y1={sy(tweetA.y)} x2={sx(recipeC.x)} y2={sy(recipeC.y)} stroke="#d4904a" strokeWidth="1.6" strokeDasharray="4 4" />

          <circle cx={sx(tweetA.x)} cy={sy(tweetA.y)} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <text x={sx(tweetA.x) + 10} y={sy(tweetA.y) + 16} fontSize="10.5" fontWeight="700" fill="var(--color-accent-text)">{tweetA.label}</text>

          <circle cx={sx(reportB.x)} cy={sy(reportB.y)} r={6.5} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="2" />
          <text x={sx(reportB.x) - 6} y={sy(reportB.y) - 10} textAnchor={reportScale >= 4 ? 'end' : 'start'} fontSize="10.5" fontWeight="700" fill="#4aaa80">
            {reportB.label}
          </text>

          <circle cx={sx(recipeC.x)} cy={sy(recipeC.y)} r={6.5} fill="#c45c5c" stroke="var(--color-bg)" strokeWidth="2" />
          <text x={sx(recipeC.x) + 10} y={sy(recipeC.y) + 4} fontSize="10.5" fontWeight="700" fill="#c45c5c">{recipeC.label}</text>
        </svg>
      </div>

      {/* Comparison strip + slider */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-2 gap-3 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 font-mono">
            <p className="text-[10px] uppercase text-[var(--color-text-subtle)]">Euclidean Distance (Smaller = closer)</p>
            <p className="mt-1 text-[var(--color-text)]">
              Tweet ↔ Report: <strong>{eucAB}</strong> | Tweet ↔ Cooking: <strong className={eucAC < eucAB ? 'text-[var(--color-domain-6)]' : ''}>{eucAC}</strong>
            </p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[#4aaa80]/45 bg-[#4aaa80]/10 p-2.5 font-mono">
            <p className="text-[10px] uppercase text-[var(--color-domain-4)]">Cosine Similarity (1.00 = identical topic)</p>
            <p className="mt-1 text-[var(--color-text)]">
              Tweet ↔ Report: <strong className="text-[var(--color-domain-4)]">{cosAB.toFixed(2)}</strong> | Tweet ↔ Cooking: <strong>{cosAC.toFixed(2)}</strong>
            </p>
          </div>
        </div>

        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={scaleId} className="font-medium text-[var(--color-text)]">
            Long Match Report Length Multiplier
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">{reportScale}x longer</span>
        </div>
        <input id={scaleId} type="range" min={1} max={5} step={1} value={reportScale} onChange={(e) => setReportScale(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {reaction}
        </p>
      </div>
    </div>
  );
}
