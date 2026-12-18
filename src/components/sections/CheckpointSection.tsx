import { useRef, useState } from 'react';
import type {
  CheckpointContent,
  CheckpointQuestion,
  MultipleChoiceQuestion,
  TrueOrFalseQuestion,
  OrderingQuestion,
} from '@lib/types';

interface CheckpointSectionProps {
  checkpoint: CheckpointContent;
  sectionIcon: string;
}

export function CheckpointSection({ checkpoint, sectionIcon }: CheckpointSectionProps) {
  const [selections, setSelections] = useState<Record<string, number | boolean | number[]>>({});
  const [revealed, setRevealed] = useState<Set<string>>(new Set());

  const [index, setIndex] = useState(0);
  const panel = useRef<HTMLDivElement>(null);
  const question = checkpoint.questions[index];

  function moveTo(next: number) {
    setIndex(next);
    requestAnimationFrame(() => {
      panel.current?.focus({ preventScroll: true });
      panel.current?.scrollIntoView({ block: 'start' });
    });
  }

  function handleSelect(questionId: string, value: number | boolean | number[]) {
    if (revealed.has(questionId)) return;
    setSelections((prev) => ({ ...prev, [questionId]: value }));
  }

  function handleReveal(questionId: string) {
    setRevealed((prev) => new Set([...prev, questionId]));
  }

  function handleResetAll() {
    moveTo(0);
    setSelections({});
    setRevealed(new Set());
  }

  return (
    <div className="mx-auto max-w-4xl px-6 py-12 lg:px-10">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
            {sectionIcon} Self-Check
          </span>
          <h2 className="mt-1.5 text-xl font-semibold text-[var(--color-text)]">{checkpoint.title}</h2>
          <p className="mt-1 text-sm text-[var(--color-text-muted)]">{checkpoint.instructions}</p>
        </div>

        {revealed.size > 0 && (
          <button
            type="button"
            onClick={handleResetAll}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            Reset check
          </button>
        )}
      </div>

      <div className="mt-6 scroll-mt-20" ref={panel} tabIndex={-1}
        role="group" aria-label={`Question ${index + 1} of ${checkpoint.questions.length}`}>
        <QuestionBlock
          key={question.id}
          question={question}
          index={index}
          selection={selections[question.id]}
          isRevealed={revealed.has(question.id)}
          onSelect={(val) => handleSelect(question.id, val)}
          onReveal={() => handleReveal(question.id)}
        />
        <div className="mt-3 flex items-center justify-between gap-2 text-sm">
          <button type="button" className="min-h-11 cursor-pointer text-[var(--ink-accent)] disabled:cursor-default disabled:opacity-50"
            disabled={index === 0} onClick={() => moveTo(index - 1)}>← Previous</button>
          <span aria-live="polite">{index + 1} of {checkpoint.questions.length}</span>
          {index < checkpoint.questions.length - 1 ? (
            <button type="button" className="min-h-11 cursor-pointer text-[var(--ink-accent)]"
              onClick={() => moveTo(index + 1)}>Next →</button>
          ) : (
            <button type="button" className="min-h-11 cursor-pointer text-[var(--ink-accent)]"
              onClick={handleResetAll}>Start again</button>
          )}
        </div>
      </div>
    </div>
  );
}

// ── Internal QuestionBlock ────────────────────────────────────────────────────

interface QuestionBlockProps {
  question: CheckpointQuestion;
  index: number;
  selection: number | boolean | number[] | undefined;
  isRevealed: boolean;
  onSelect: (value: number | boolean | number[]) => void;
  onReveal: () => void;
}

function QuestionBlock({
  question,
  index,
  selection,
  isRevealed,
  onSelect,
  onReveal,
}: QuestionBlockProps) {
  const hasSelection = selection !== undefined;

  const isCorrect = (() => {
    if (!isRevealed) return null;
    if (question.type === 'multiple-choice' && typeof selection === 'number') {
      return selection === question.correct;
    }
    if (question.type === 'true-or-false' && typeof selection === 'boolean') {
      return selection === question.correct;
    }
    if (question.type === 'ordering' && Array.isArray(selection)) {
      return (
        selection.length === question.correctOrder.length &&
        selection.every((v, idx) => v === question.correctOrder[idx])
      );
    }
    return null;
  })();

  return (
    <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-3.5 sm:p-6">
      <div className="flex items-start gap-3.5">
        <span className="hidden sm:flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] font-mono text-xs font-semibold text-[var(--color-text-muted)]">
          {index + 1}
        </span>

        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold leading-relaxed text-[var(--color-text)] sm:text-[0.95rem]">
            {question.type === 'true-or-false' ? question.statement : question.question}
          </p>

          {question.type === 'multiple-choice' && (
            <MCOptions
              q={question}
              selection={typeof selection === 'number' ? selection : undefined}
              isRevealed={isRevealed}
              onSelect={onSelect}
            />
          )}

          {question.type === 'true-or-false' && (
            <TFOptions
              q={question}
              selection={typeof selection === 'boolean' ? selection : undefined}
              isRevealed={isRevealed}
              onSelect={onSelect}
            />
          )}

          {question.type === 'ordering' && (
            <OrderingOptions
              q={question}
              order={
                Array.isArray(selection)
                  ? selection
                  : question.items.map((_, idx) => idx)
              }
              isRevealed={isRevealed}
              onChange={onSelect}
            />
          )}

          {/* Check / Reveal action bar */}
          {!isRevealed ? (
            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={onReveal}
                className={`min-h-[44px] cursor-pointer rounded-[var(--radius-md)] px-4 py-2 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  hasSelection || question.type === 'ordering'
                    ? 'bg-[var(--ink-accent)] text-[var(--action-ink)] hover:opacity-90'
                    : 'border border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {hasSelection || question.type === 'ordering' ? 'Check Answer' : 'Show Answer'}
              </button>
            </div>
          ) : (
            <div
              aria-live="polite"
              className="mt-4 rounded-[var(--radius-md)] border bg-[var(--color-bg)] p-4"
              style={{
                borderColor:
                  isCorrect === true
                    ? 'var(--color-domain-4)'
                    : isCorrect === false
                      ? 'var(--color-domain-6)'
                      : 'var(--color-border)',
              }}
            >
              {isCorrect !== null && (
                <p
                  className="mb-1.5 text-xs font-bold uppercase tracking-wider"
                  style={{
                    color: isCorrect ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
                  }}
                >
                  {isCorrect ? 'Correct' : 'Try another approach'}
                </p>
              )}
              <p className="text-sm leading-relaxed text-[var(--color-text-muted)]">
                {question.type === 'multiple-choice' && <strong>Answer {String.fromCharCode(65 + question.correct)}. </strong>}
                {question.type === 'true-or-false' && <strong>{question.correct ? 'True. ' : 'False. '}</strong>}
                {question.explanation}
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ── Multiple choice options ───────────────────────────────────────────────────

function MCOptions({
  q,
  selection,
  isRevealed,
  onSelect,
}: {
  q: MultipleChoiceQuestion;
  selection: number | undefined;
  isRevealed: boolean;
  onSelect: (val: number) => void;
}) {
  return (
    <ul className="mt-4 flex flex-col gap-2">
      {q.options.map((opt, j) => {
        const isSelected = selection === j;
        const isThisCorrect = isRevealed && j === q.correct;
        const isThisWrong = isRevealed && isSelected && j !== q.correct;

        return (
          <li key={j}>
            <button
              type="button"
              onClick={() => onSelect(j)}
              disabled={isRevealed}
              aria-pressed={isSelected}
              style={
                isThisCorrect
                  ? {
                      borderColor: 'var(--color-domain-4)',
                      backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 12%, transparent)',
                    }
                  : isThisWrong
                    ? {
                        borderColor: 'var(--color-domain-6)',
                        backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 12%, transparent)',
                      }
                    : undefined
              }
              className={[
                'flex min-h-[44px] w-full cursor-pointer items-center gap-3 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-left text-sm transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] disabled:cursor-default',
                isThisCorrect || isThisWrong
                  ? 'font-medium text-[var(--color-text)]'
                  : isSelected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] font-medium text-[var(--color-text)]'
                    : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]/70 hover:text-[var(--color-text)]',
              ].join(' ')}
            >
              <span className="shrink-0 font-mono text-xs font-semibold text-[var(--color-text-subtle)]">
                {String.fromCharCode(65 + j)}.
              </span>
              <span className="flex-1 leading-snug">{opt}</span>
              {isThisCorrect && (
                <span className="ml-auto shrink-0 font-bold" style={{ color: 'var(--color-domain-4)' }}>
                  ✓
                </span>
              )}
              {isThisWrong && (
                <span className="ml-auto shrink-0 font-bold" style={{ color: 'var(--color-domain-6)' }}>
                  ✗
                </span>
              )}
            </button>
          </li>
        );
      })}
    </ul>
  );
}

// ── True / False options ──────────────────────────────────────────────────────

function TFOptions({
  q,
  selection,
  isRevealed,
  onSelect,
}: {
  q: TrueOrFalseQuestion;
  selection: boolean | undefined;
  isRevealed: boolean;
  onSelect: (val: boolean) => void;
}) {
  return (
    <div className="mt-4 flex flex-wrap gap-3">
      {([true, false] as const).map((val) => {
        const label = val ? 'True' : 'False';
        const isSelected = selection === val;
        const isThisCorrect = isRevealed && val === q.correct;
        const isThisWrong = isRevealed && isSelected && val !== q.correct;

        return (
          <button
            key={label}
            type="button"
            onClick={() => onSelect(val)}
            disabled={isRevealed}
            aria-pressed={isSelected}
            style={
              isThisCorrect
                ? {
                    borderColor: 'var(--color-domain-4)',
                    backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 12%, transparent)',
                  }
                : isThisWrong
                  ? {
                      borderColor: 'var(--color-domain-6)',
                      backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 12%, transparent)',
                    }
                  : undefined
            }
            className={[
              'min-h-[44px] cursor-pointer rounded-[var(--radius-md)] border px-6 py-2 text-sm font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] disabled:cursor-default',
              isThisCorrect || isThisWrong
                ? 'text-[var(--color-text)]'
                : isSelected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]',
            ].join(' ')}
          >
            {label}
            {isThisCorrect && (
              <span className="ml-1.5 font-bold" style={{ color: 'var(--color-domain-4)' }}>
                ✓
              </span>
            )}
            {isThisWrong && (
              <span className="ml-1.5 font-bold" style={{ color: 'var(--color-domain-6)' }}>
                ✗
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

// ── Interactive Ordering options ──────────────────────────────────────────────

function OrderingOptions({
  q,
  order,
  isRevealed,
  onChange,
}: {
  q: OrderingQuestion;
  order: number[];
  isRevealed: boolean;
  onChange: (next: number[]) => void;
}) {
  function swap(i: number, j: number) {
    if (isRevealed || j < 0 || j >= order.length) return;
    const next = [...order];
    [next[i], next[j]] = [next[j], next[i]];
    onChange(next);
  }

  return (
    <ol className="mt-4 flex flex-col gap-2">
      {order.map((itemIdx, pos) => {
        const isRightSpot = isRevealed && q.correctOrder[pos] === itemIdx;
        return (
          <li
            key={itemIdx}
            style={
              isRevealed
                ? {
                    borderColor: isRightSpot ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
                  }
                : undefined
            }
            className="flex items-center gap-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-sm text-[var(--color-text-muted)]"
          >
            <span className="font-mono text-xs font-semibold text-[var(--color-text-subtle)]">
              {pos + 1}.
            </span>
            <span className="flex-1 text-[var(--color-text)]">{q.items[itemIdx]}</span>
            {!isRevealed && (
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => swap(pos, pos - 1)}
                  disabled={pos === 0}
                  aria-label={`Move "${q.items[itemIdx]}" up`}
                  className="flex h-7 w-7 cursor-pointer items-center justify-center rounded border border-[var(--color-border)] text-xs text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:opacity-30"
                >
                  ↑
                </button>
                <button
                  type="button"
                  onClick={() => swap(pos, pos + 1)}
                  disabled={pos === order.length - 1}
                  aria-label={`Move "${q.items[itemIdx]}" down`}
                  className="flex h-7 w-7 cursor-pointer items-center justify-center rounded border border-[var(--color-border)] text-xs text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:opacity-30"
                >
                  ↓
                </button>
              </div>
            )}
          </li>
        );
      })}
    </ol>
  );
}
