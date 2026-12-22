// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useId, useLayoutEffect, useRef, useState } from 'react';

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
  const tipRef = useRef<HTMLSpanElement | null>(null);
  const popoverId = useId();

  useLayoutEffect(() => {
    const anchor = containerRef.current;
    const tip = tipRef.current;
    if (!open || !anchor || !tip) return;

    // A right-aligned label can be anywhere in a wrapped line. Position the
    // actual box after layout, keeping both edges inside the viewport.
    const position = () => {
      const rect = anchor.getBoundingClientRect();
      const gap = 8;
      const edge = 12;
      const width = document.documentElement.clientWidth;
      const left = align === 'right' ? rect.right - tip.offsetWidth : rect.left;
      const x = Math.max(edge, Math.min(left, width - tip.offsetWidth - edge));
      const below = window.innerHeight - rect.bottom - gap - edge;
      const above = rect.top - gap - edge;
      const flip = below < tip.scrollHeight + 2 && above > below;
      tip.style.left = x - rect.left + 'px';
      tip.style.maxHeight = Math.max(0, flip ? above : below) + 'px';
      tip.style.top = (flip ? -tip.offsetHeight - gap : rect.height + gap) + 'px';
    };
    position();
    window.addEventListener('resize', position);
    window.addEventListener('scroll', position, true);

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
      window.removeEventListener('resize', position);
      window.removeEventListener('scroll', position, true);
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('pointerdown', onPointerDown);
    };
  }, [open, align, label, body]);

  return (
    <span ref={containerRef} className="relative inline-flex items-center align-middle">
      <button
        type="button"
        aria-label={`Explain ${label}`}
        aria-expanded={open}
        aria-controls={open ? popoverId : undefined}
        aria-describedby={open ? popoverId : undefined}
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
          ref={tipRef}
          id={popoverId}
          role="tooltip"
          className="absolute z-40 block w-64 max-w-[82vw] overflow-y-auto rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] p-3 text-left text-xs font-normal normal-case tracking-normal leading-relaxed whitespace-normal text-[var(--color-text-muted)] shadow-xl"
        >
          <span className="mb-1 block font-semibold text-[var(--color-text)]">{label}</span>
          <span>{body}</span>
        </span>
      )}
    </span>
  );
}
