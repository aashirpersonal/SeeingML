import { useState } from 'react';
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
  // selections: question id → chosen option index (MC) or boolean (T/F)
  const [selections, setSelections] = useState<Record<string, number | boolean>>({});
  // revealed: set of question ids whose answer has been shown
  const [revealed, setRevealed] = useState<Set<string>>(new Set());

  function handleSelect(questionId: string, value: number | boolean) {
    if (revealed.has(questionId)) return;
    setSelections((prev) => ({ ...prev, [questionId]: value }));
  }

  function handleReveal(questionId: string) {
    setRevealed((prev) => new Set([...prev, questionId]));
  }

  return (
    <div className="mx-auto max-w-3xl px-8 py-12">
      <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
        {sectionIcon} Checkpoint
      </span>
      <h2 className="mt-2 font-semibold text-[var(--color-text)]">{checkpoint.title}</h2>
      <p className="mt-1 text-sm text-[var(--color-text-muted)]">{checkpoint.instructions}</p>

      <div className="mt-8 flex flex-col">
        {checkpoint.questions.map((q, i) => (
          <QuestionBlock
            key={q.id}
            question={q}
            index={i}
            selection={selections[q.id]}
            isRevealed={revealed.has(q.id)}
            onSelect={(val) => handleSelect(q.id, val)}
            onReveal={() => handleReveal(q.id)}
          />
        ))}
      </div>
    </div>
  );
}

// ── Internal QuestionBlock ────────────────────────────────────────────────────

interface QuestionBlockProps {
  question: CheckpointQuestion;
  index: number;
  selection: number | boolean | undefined;
  isRevealed: boolean;
  onSelect: (value: number | boolean) => void;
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
  const isCorrect = (() => {
    if (!isRevealed || selection === undefined) return null;
    if (question.type === 'multiple-choice')
      return (selection as number) === question.correct;
    if (question.type === 'true-or-false')
      return (selection as boolean) === question.correct;
    return null;
  })();

  return (
    <div className="border-t border-[var(--color-border-subtle)] py-6">
      <div className="flex items-start gap-4">
        {/* Number badge */}
        <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-[var(--color-border)] font-mono text-xs text-[var(--color-text-subtle)]">
          {index + 1}
        </span>

        <div className="min-w-0 flex-1">
          {/* Question / Statement text */}
          <p className="text-sm font-medium text-[var(--color-text)]">
            {question.type === 'true-or-false' ? question.statement : question.question}
          </p>

          {/* ── Multiple choice ─────────────────────────────────────────────── */}
          {question.type === 'multiple-choice' && (
            <MCOptions
              q={question}
              selection={selection as number | undefined}
              isRevealed={isRevealed}
              onSelect={onSelect}
            />
          )}

          {/* ── True / False ─────────────────────────────────────────────────── */}
          {question.type === 'true-or-false' && (
            <TFOptions
              q={question}
              selection={selection as boolean | undefined}
              isRevealed={isRevealed}
              onSelect={onSelect}
            />
          )}

          {/* ── Ordering (display only) ──────────────────────────────────────── */}
          {question.type === 'ordering' && (
            <ol className="mt-3 flex flex-col gap-2">
              {(question as OrderingQuestion).items.map((item, j) => (
                <li key={j} className="flex items-start gap-2 text-sm text-[var(--color-text-muted)]">
                  <span className="mt-0.5 font-mono text-xs text-[var(--color-text-subtle)]">
                    {j + 1}.
                  </span>
                  {item}
                </li>
              ))}
            </ol>
          )}

          {/* ── Reveal / Answer area ─────────────────────────────────────────── */}
          {!isRevealed ? (
            <button
              type="button"
              onClick={onReveal}
              className="mt-4 cursor-pointer text-xs font-medium text-[var(--color-accent-text)] hover:underline"
            >
              Reveal answer →
            </button>
          ) : (
            <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
              {isCorrect !== null && (
                <p
                  className={`mb-2 text-xs font-semibold ${
                    isCorrect ? 'text-green-400' : 'text-red-400'
                  }`}
                >
                  {isCorrect ? '✓ Correct' : '✗ Incorrect'}
                </p>
              )}
              <p className="text-sm text-[var(--color-text-muted)]">{question.explanation}</p>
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
    <ul className="mt-3 flex flex-col gap-1.5">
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
              className={[
                'flex w-full items-center gap-2 rounded-[var(--radius-sm)] border px-3 py-2 text-left text-sm transition-colors disabled:cursor-default',
                isThisCorrect
                  ? 'border-green-500/40 bg-green-500/10 text-green-400'
                  : isThisWrong
                    ? 'border-red-500/40 bg-red-500/10 text-red-400'
                    : isSelected
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                      : 'border-transparent text-[var(--color-text-muted)] hover:border-[var(--color-border)] hover:bg-[var(--color-bg-elevated)]',
              ].join(' ')}
            >
              <span className="shrink-0 font-mono text-xs text-[var(--color-text-subtle)]">
                {String.fromCharCode(65 + j)}.
              </span>
              <span className="flex-1">{opt}</span>
              {isThisCorrect && <span className="ml-auto shrink-0 text-green-400">✓</span>}
              {isThisWrong && <span className="ml-auto shrink-0 text-red-400">✗</span>}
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
    <div className="mt-3 flex gap-3">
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
            className={[
              'rounded-[var(--radius-md)] border px-6 py-2 text-sm font-medium transition-colors disabled:cursor-default',
              isThisCorrect
                ? 'border-green-500/40 bg-green-500/10 text-green-400'
                : isThisWrong
                  ? 'border-red-500/40 bg-red-500/10 text-red-400'
                  : isSelected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                    : 'border-[var(--color-border)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]',
            ].join(' ')}
          >
            {label}
            {isThisCorrect && ' ✓'}
            {isThisWrong && ' ✗'}
          </button>
        );
      })}
    </div>
  );
}
