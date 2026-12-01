import { useState, useRef, useEffect } from 'react';
import { createPortal } from 'react-dom';

interface ParameterTooltipProps {
  tooltip: string;
}

interface TooltipPos {
  top?: number;
  bottom?: number;
  left: number;
}

const TOOLTIP_WIDTH = 280;
// Flip to below-icon if the button is this close to the top of the viewport.
// Prevents the popover rendering above the visible area before we know its height.
const FLIP_THRESHOLD_PX = 120;

export function ParameterTooltip({ tooltip }: ParameterTooltipProps) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<TooltipPos | null>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  function computeAndOpen() {
    if (!buttonRef.current) return;
    const rect = buttonRef.current.getBoundingClientRect();

    // Prefer above the icon; flip to below if too close to viewport top.
    const vertPos: Pick<TooltipPos, 'top' | 'bottom'> =
      rect.top < FLIP_THRESHOLD_PX
        ? { top: rect.bottom + 8 }
        : { bottom: window.innerHeight - rect.top + 8 };

    // Clamp left so the popover doesn't overflow the right edge.
    let left = rect.left;
    if (left + TOOLTIP_WIDTH > window.innerWidth) {
      left = window.innerWidth - TOOLTIP_WIDTH - 12;
    }

    setPos({ ...vertPos, left });
    setOpen(true);
  }

  // Close on any scroll or window resize to prevent floating-detached popovers.
  // Escape closes and returns focus to the button (keyboard a11y).
  useEffect(() => {
    if (!open) return;
    function close() {
      setOpen(false);
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        setOpen(false);
        buttonRef.current?.focus();
      }
    }
    window.addEventListener('scroll', close, { passive: true, capture: true });
    window.addEventListener('resize', close, { passive: true });
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('scroll', close, { capture: true });
      window.removeEventListener('resize', close);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const popover =
    open && pos
      ? createPortal(
          <>
            <div
              role="tooltip"
              style={{ position: 'fixed', zIndex: 9999, width: TOOLTIP_WIDTH, ...pos }}
              className="rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-overlay)] p-3 shadow-lg"
            >
              <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">{tooltip}</p>
            </div>
            <div
              style={{ position: 'fixed', inset: 0, zIndex: 9998 }}
              aria-hidden="true"
              onClick={() => setOpen(false)}
            />
          </>,
          document.body,
        )
      : null;

  return (
    <span className="relative ml-1.5 inline-flex shrink-0 items-center">
      <button
        ref={buttonRef}
        type="button"
        aria-label="More information"
        aria-expanded={open}
        onClick={() => (open ? setOpen(false) : computeAndOpen())}
        className="flex h-3.5 w-3.5 items-center justify-center rounded-full text-[9px] font-semibold leading-none text-[var(--color-text-subtle)] ring-1 ring-[var(--color-border)] hover:text-[var(--color-text-muted)] hover:ring-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      >
        i
      </button>
      {popover}
    </span>
  );
}
