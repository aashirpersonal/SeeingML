import { useState, useRef } from 'react';
import type { ReactNode } from 'react';

// DRY: CodeHeader is a single component that owns the filename slot, language badge,
// and copy button — one header row, not two separate styled elements.

interface CodeHeaderProps {
  filename: string | undefined;
  language: string;
  copied: boolean;
  onCopy: () => void;
}

function CodeHeader({ filename, language, copied, onCopy }: CodeHeaderProps) {
  return (
    <div className="flex items-center justify-between border-b border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-4 py-2">
      <span className="font-[var(--font-mono)] text-xs text-[var(--color-text-subtle)]">
        {filename ?? ''}
      </span>
      <div className="flex items-center gap-3">
        <span className="text-xs uppercase tracking-wide text-[var(--color-text-subtle)]">
          {language}
        </span>
        <button
          onClick={onCopy}
          className="cursor-pointer rounded-[var(--radius-sm)] bg-[var(--color-bg-elevated)] px-2 py-1 text-xs text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)]"
        >
          {copied ? 'Copied!' : 'Copy'}
        </button>
      </div>
    </div>
  );
}

interface CodeBlockProps {
  language: string;
  filename?: string;
  children: ReactNode;
}

export function CodeBlock({ language, filename, children }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);
  const preRef = useRef<HTMLPreElement>(null);

  const handleCopy = () => {
    const text = preRef.current?.textContent ?? '';
    void navigator.clipboard.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };

  return (
    <div className="my-6 overflow-hidden rounded-[var(--radius-md)] border border-[var(--color-border)]">
      <CodeHeader filename={filename} language={language} copied={copied} onCopy={handleCopy} />
      <div className="overflow-x-auto bg-[var(--color-bg-elevated)]">
        <pre
          ref={preRef}
          className="m-0 px-4 py-4 font-[var(--font-mono)] text-sm text-[var(--color-text)]"
        >
          <code>{children}</code>
        </pre>
      </div>
    </div>
  );
}
