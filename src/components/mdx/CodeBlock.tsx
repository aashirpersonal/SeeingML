import type { ReactNode } from 'react';

// Copy button is handled by vanilla JS in the chapter page script so that
// it works without React hydration. This component renders static HTML only.

interface CodeBlockProps {
  language: string;
  filename?: string;
  children: ReactNode;
}

export function CodeBlock({ language, filename, children }: CodeBlockProps) {
  return (
    <div className="code-block-wrapper my-6 overflow-hidden rounded-[var(--radius-md)] border border-[var(--color-border)]">
      <div className="flex items-center justify-between border-b border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-4 py-2">
        <span className="font-[var(--font-mono)] text-xs text-[var(--color-text-subtle)]">
          {filename ?? ''}
        </span>
        <div className="flex items-center gap-3">
          <span className="text-xs uppercase tracking-wide text-[var(--color-text-subtle)]">
            {language}
          </span>
          <button
            type="button"
            className="code-block-copy-btn cursor-pointer rounded-[var(--radius-sm)] bg-[var(--color-bg-elevated)] px-2 py-1 text-xs text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)]"
          >
            Copy
          </button>
        </div>
      </div>
      <div className="overflow-x-auto bg-[var(--color-bg-elevated)]">
        <pre className="m-0 px-4 py-4 font-[var(--font-mono)] text-sm text-[var(--color-text)]">
          <code>{children}</code>
        </pre>
      </div>
    </div>
  );
}
