// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useEffect, useId, useRef, useState } from 'react';

interface InfoTipProps {
  label: string;
  body: string;
  align?: 'left' | 'right';
}

// Accessible click/tap/keyboard info popover ("i" badge). Works on touchscreens,
// desktop pointers, and keyboards without relying on invisible browser title tooltips.
export function InfoTip({ label, body, align = 'left' }: InfoTipProps) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLSpanElement | null>(null);
  const popoverId = useId();

  useEffect(() => {
    if (!open) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    const onPointerDown = (e: PointerEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };

    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('pointerdown', onPointerDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('pointerdown', onPointerDown);
    };
  }, [open]);

  return (
    <span ref={containerRef} className="relative inline-flex items-center align-middle">
      <button
        type="button"
        aria-label={`Explain ${label}`}
        aria-expanded={open}
        aria-controls={popoverId}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-[11px] font-bold text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      >
        i
      </button>

      {open && (
        <span
          id={popoverId}
          role="tooltip"
          className={`absolute top-full z-40 mt-2 block w-64 max-w-[82vw] rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] p-3 text-left text-xs font-normal normal-case tracking-normal leading-relaxed text-[var(--color-text-muted)] shadow-xl ${
            align === 'right' ? 'right-0' : 'left-0'
          }`}
        >
          <span className="mb-1 block font-semibold text-[var(--color-text)]">{label}</span>
          <span>{body}</span>
        </span>
      )}
    </span>
  );
}
