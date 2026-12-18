import { useEffect, useMemo, useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

type Workload = 'code' | 'prose';
type TokenSpec = readonly [target: string, wrongDraft?: string];

interface Bubble {
  readonly draft: string;
  readonly target: string;
  readonly status: 'ok' | 'fix' | 'skip';
}

interface PassLog {
  readonly start: number;
  readonly bubbles: readonly Bubble[];
  readonly bonus?: string;
  readonly end: number;
}

const STREAMS: Record<Workload, readonly TokenSpec[]> = {
  code: [
    ['def'], ['get'], ['User'], ['(id):'], ['row'], ['='],
    ['db'], ['.find', '.load'], ['(id)'], ['if'], ['row:'], ['ret', 'exit'],
  ],
  prose: [
    ['Warm'], ['mist', 'rain'], ['rose'], ['over'], ['calm', 'dark'], ['blue'],
    ['tide', 'sea'], ['as'], ['gold', 'pale'], ['sails'], ['fade'], ['away'],
  ],
};

function buildPasses(stream: readonly TokenSpec[]): PassLog[] {
  const out: PassLog[] = [];
  let cursor = 0;
  while (cursor < stream.length) {
    const count = Math.min(4, stream.length - cursor);
    const bubbles: Bubble[] = [];
    let missAt = -1;
    for (let j = 0; j < count; j++) {
      const [target, wrong] = stream[cursor + j];
      if (missAt !== -1) {
        bubbles.push({ draft: wrong ?? target, target, status: 'skip' });
      } else if (wrong) {
        missAt = j;
        bubbles.push({ draft: wrong, target, status: 'fix' });
      } else {
        bubbles.push({ draft: target, target, status: 'ok' });
      }
    }
    if (missAt !== -1) {
      const end = cursor + missAt + 1;
      out.push({ start: cursor, bubbles, end });
      cursor = end;
    } else {
      const bonus = cursor + count < stream.length ? stream[cursor + count][0] : undefined;
      const end = cursor + count + (bonus ? 1 : 0);
      out.push({ start: cursor, bubbles, bonus, end });
      cursor = end;
    }
  }
  return out;
}

const SLOT_X = 152;
const SLOT_STEP = 45;

export function SpeculativeDecodingRaceLab() {
  const [workload, setWorkload] = useState<Workload>('code');
  const [step, setStep] = useState<number>(3); // Pass 2 Verified on load
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  const stream = STREAMS[workload];
  const passes = useMemo(() => buildPasses(stream), [stream]);
  const maxStep = passes.length * 2 - 1;
  const clampedStep = Math.min(step, maxStep);
  const passIdx = Math.floor(clampedStep / 2);
  const isDrafting = clampedStep % 2 === 0;
  const activePass = passes[passIdx];
  const verifiedPasses = isDrafting ? passIdx : passIdx + 1;
  const stdCount = Math.min(stream.length, verifiedPasses);
  const specCount = isDrafting ? activePass.start : activePass.end;

  useEffect(() => {
    if (!isPlaying) return;
    if (clampedStep >= maxStep) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setInterval(() => {
      setStep((prev) => (prev >= maxStep ? maxStep : prev + 1));
    }, 760);
    return () => window.clearInterval(timer);
  }, [isPlaying, clampedStep, maxStep]);

  const correction = activePass.bubbles.find(b => b.status === 'fix');
  const caption = isDrafting
    ? `Pass ${passIdx + 1} proposes ${activePass.bubbles.length} draft tokens. Look for the first disagreement in the next step.`
    : correction
      ? `Replace “${correction.draft}” with “${correction.target}”. Keep any earlier matches and discard any later guesses in this pass.`
      : activePass.bonus
        ? `All four guesses match. The target can also emit its next prediction, “${activePass.bonus}”.`
        : 'All remaining guesses match and the example is complete.';

  return (
    <section
      aria-label="Standard versus Speculative Decoding Race Lab"
      className={s.frame}
    >

      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-sm font-semibold text-[var(--color-text)]">
            Speculative decoding
          </span>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-domain-4)]/45 bg-[var(--color-domain-4)]/12 px-2.5 py-0.5 font-mono text-[10.5px] font-bold text-[var(--color-domain-4)]">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M12 3l7 3v5c0 5-3.2 8.4-7 10-3.8-1.6-7-5-7-10V6l7-3z" />
            <path d="M9 12l2 2 4-4" />
          </svg>
          Greedy verification
        </span>
      </div>

      {/* Body */}
      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Step through two scripted examples. The target checks up to four guesses per pass. A higher token count per pass can help, but drafting and verification also take time.
        </p>

        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap gap-2" role="group" aria-label="Workload type">
            {([
              ['code', 'Code'],
              ['prose', 'Prose'],
            ] as const).map(([w, label]) => (
              <button
                key={w}
                type="button"
                aria-pressed={workload === w}
                onClick={() => { setWorkload(w); setIsPlaying(false); setStep(3); }}
                className={s.option}
              >
                {label}
              </button>
            ))}
          </div>

          <div className={s.row}>
            <button
              type="button"
              disabled={clampedStep >= maxStep}
              onClick={() => { setIsPlaying(false); setStep((s) => Math.min(maxStep, s + 1)); }}
              className={s.option}
            >
              Step
            </button>
            <button
              type="button"
              aria-pressed={isPlaying}
              onClick={() => { if (clampedStep >= maxStep) setStep(0); setIsPlaying((p) => !p); }}
              className={s.option}
            >
              {isPlaying ? 'Pause' : clampedStep >= maxStep ? 'Replay' : 'Play'}
            </button>
            <button
              type="button"
              onClick={() => { setIsPlaying(false); setStep(0); }}
              className={s.option}
            >
              Reset
            </button>
          </div>
        </div>

        {/* Illustrated 2-Track Race SVG */}
        <div className="sm:hidden space-y-2">
          <div className={s.note}>Output after {verifiedPasses} target passes</div>
          <div className="rounded-md border border-[var(--color-border)] p-2 text-xs">
            Standard · {stream.slice(0,stdCount).map(([value])=>value).join(' ') || 'Waiting'}
          </div>
          <div className="rounded-md border border-[var(--color-domain-4)] p-2 text-xs">
            Speculative · {stream.slice(0,specCount).map(([value])=>value).join(' ') || 'Waiting'}
          </div>
          <div className={s.note}>Pass {passIdx+1} · {isDrafting ? 'Draft' : 'Verify'}</div>
          <div className="grid grid-cols-4 gap-1">
            {activePass.bubbles.map((b,i)=>(
              <span key={i} className="grid place-items-center gap-1 rounded-md border border-[var(--color-border)] bg-[var(--color-bg)] py-2 font-mono text-xs">
                <span className={!isDrafting && b.status!=='ok'?'line-through':''}>{b.draft}</span>
                <strong>{isDrafting?'Guess':b.status==='fix'?b.target:b.status==='skip'?'Drop':'Keep'}</strong>
              </span>
            ))}
          </div>
        </div>
        <svg
          viewBox="0 0 720 215"
          className="hidden sm:block h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Two-track token race after ${verifiedPasses} passes: Standard emitted ${stdCount} tokens while Speculative emitted ${specCount} tokens.`}
        >
          {/* Top Track: Standard (1 word per pass) */}
          <rect x="14" y="14" width="692" height="74" rx="12" fill="var(--color-bg-subtle)" stroke="var(--color-border)" strokeWidth="1.2" />
          <text x="28" y="39" fontSize="11" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">STANDARD</text>
          <text x="28" y="55" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">1 token / pass</text>
          <text x="28" y="74" fontSize="11" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">{stdCount} / 12 tok</text>

          {stream.map(([tok], i) => {
            const x = SLOT_X + i * SLOT_STEP;
            const done = i < stdCount;
            return (
              <g key={`std-${i}`}>
                <rect x={x} y="37" width="41" height="28" rx="6" fill={done ? 'var(--color-bg-elevated)' : 'var(--color-bg)'} stroke={done ? 'var(--color-text-muted)' : 'var(--color-border-subtle)'} strokeWidth={done ? 1.4 : 1} />
                {done && (
                  <text x={x + 20.5} y="54" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">{tok}</text>
                )}
              </g>
            );
          })}

          {/* Bottom Track: Speculative / MTP */}
          <rect x="14" y="100" width="692" height="101" rx="12" fill="var(--color-bg-subtle)" stroke="var(--color-domain-4)" strokeWidth="1.8" />
          <text x="28" y="125" fontSize="11" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">SPECULATIVE</text>
          <text x="28" y="141" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">Up to 4 guesses</text>
          <text x="28" y="162" fontSize="11.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">{specCount} / 12 tok</text>
          <text x="28" y="182" fontSize="9" fontWeight="700" fontFamily="var(--font-mono)" fill={isDrafting ? 'var(--color-domain-5)' : 'var(--color-accent-text)'}>
            {isDrafting ? `PASS ${passIdx + 1}: DRAFT` : `PASS ${passIdx + 1}: VERIFY`}
          </text>

          {/* Base Empty Slots + Committed Emerald Pills */}
          {stream.map(([tok], i) => {
            const x = SLOT_X + i * SLOT_STEP;
            const committed = i < activePass.start;
            return (
              <g key={`slot-${i}`}>
                <rect x={x} y="135" width="41" height="28" rx="6" fill={committed ? 'color-mix(in srgb, var(--color-domain-4) 22%, var(--color-bg))' : 'var(--color-bg)'} stroke={committed ? 'var(--color-domain-4)' : 'var(--color-border-subtle)'} strokeWidth={committed ? 1.4 : 1} />
                {committed && (
                  <text x={x + 20.5} y="152" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">{tok}</text>
                )}
              </g>
            );
          })}

          {/* Active Pass: 4 Amber Dashed Draft Bubbles -> Emerald Accepted / Coral Corrected */}
          {activePass.bubbles.map((b, j) => {
            const slotIdx = activePass.start + j;
            if (slotIdx >= stream.length) return null;
            const x = SLOT_X + slotIdx * SLOT_STEP;
            const isOk = !isDrafting && b.status === 'ok';
            const isFix = !isDrafting && b.status === 'fix';
            const isSkip = !isDrafting && b.status === 'skip';
            const stroke = isDrafting ? 'var(--color-domain-5)' : isOk ? 'var(--color-domain-4)' : isFix ? 'var(--color-domain-6)' : 'var(--color-border)';
            const fill = isDrafting
              ? 'color-mix(in srgb, var(--color-domain-5) 16%, var(--color-bg))'
              : isOk
                ? 'color-mix(in srgb, var(--color-domain-4) 24%, var(--color-bg))'
                : isFix
                  ? 'color-mix(in srgb, var(--color-domain-6) 24%, var(--color-bg))'
                  : 'var(--color-bg-elevated)';
            return (
              <g key={`b-${slotIdx}`} opacity={isSkip ? 0.35 : 1}>
                {isFix && (
                  <text x={x + 20.5} y="128" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)" textDecoration="line-through">{b.draft}</text>
                )}
                <rect x={x} y="135" width="41" height="28" rx="6" fill={fill} stroke={stroke} strokeWidth={isDrafting ? 1.8 : 1.7} strokeDasharray={isDrafting ? '4 2.5' : 'none'} />
                <text x={x + 20.5} y="152" textAnchor="middle" fontSize="9.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">
                  {isDrafting ? b.draft : isFix ? b.target : b.draft}
                </text>
                <text x={x + 20.5} y="178" textAnchor="middle" fontSize="8" fontWeight="800" fontFamily="var(--font-mono)" fill={stroke}>
                  {isDrafting ? 'DRAFT' : isOk ? 'OK' : isFix ? 'FIX' : 'DROP'}
                </text>
              </g>
            );
          })}

          {/* Free Bonus Token when all 4 drafts match */}
          {!isDrafting && activePass.bonus && (
            <g>
              <rect x={SLOT_X + (activePass.end - 1) * SLOT_STEP} y="135" width="41" height="28" rx="6" fill="color-mix(in srgb, var(--color-domain-1) 24%, var(--color-bg))" stroke="var(--color-domain-1)" strokeWidth="1.8" />
              <text x={SLOT_X + (activePass.end - 1) * SLOT_STEP + 20.5} y="152" textAnchor="middle" fontSize="9.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">{activePass.bonus}</text>
              <text x={SLOT_X + (activePass.end - 1) * SLOT_STEP + 20.5} y="178" textAnchor="middle" fontSize="8" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">+BONUS</text>
            </g>
          )}
        </svg>

        <div className="mt-3 grid grid-cols-2 gap-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
            <span className="font-mono text-[11px] font-semibold uppercase text-[var(--color-text-muted)]">
              After {verifiedPasses} {verifiedPasses === 1 ? 'Pass' : 'Passes'}
            </span>
            <span className="font-mono text-xl font-extrabold text-[var(--color-domain-4)] sm:text-2xl">
              {specCount} <span className="text-xs font-semibold text-[var(--color-text-muted)]">vs {stdCount}</span>
            </span>
          </div>
          <div className="flex flex-wrap items-baseline justify-between gap-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
            <span className="font-mono text-[11px] font-semibold uppercase text-[var(--color-text-muted)]">Tokens per check</span>
            <span className="font-mono text-xl font-extrabold text-[var(--color-accent-text)] sm:text-2xl">
              {verifiedPasses ? (specCount / verifiedPasses).toFixed(1) : '…'}
            </span>
          </div>
        </div>
      </div>

      <div className="flex min-h-[56px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {caption}
        </p>
      </div>
    </section>
  );
}
