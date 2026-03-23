import katex from 'katex';

interface InlineMathProps {
  latex: string;
}

export function InlineMath({ latex }: InlineMathProps) {
  const html = katex.renderToString(latex, {
    throwOnError: false,
    displayMode: false,
    output: 'html',
  });

  return (
    <span
      className="rounded-[var(--radius-sm)] bg-[var(--color-bg-elevated)] px-1 py-0.5"
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
