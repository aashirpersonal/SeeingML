import katex from 'katex';

interface MathBlockProps {
  latex: string;
  label?: string;
}

export function MathBlock({ latex, label }: MathBlockProps) {
  const html = katex.renderToString(latex, {
    throwOnError: false,
    displayMode: true,
    output: 'html',
  });

  return (
    <div className="relative my-6 overflow-x-auto rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]">
      {label !== undefined && (
        <span className="absolute right-3 top-2 font-[var(--font-mono)] text-xs text-[var(--color-text-subtle)]">
          {label}
        </span>
      )}
      <div
        className="katex-display-wrapper px-6 py-5"
        dangerouslySetInnerHTML={{ __html: html }}
      />
    </div>
  );
}
