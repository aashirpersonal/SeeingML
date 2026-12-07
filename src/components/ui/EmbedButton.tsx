import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import type { EmbedId } from '@lib/data/embeds';

interface EmbedButtonProps {
  embedId: EmbedId;
  title: string;
  canonicalUrl: string;
  compactHeight?: number;
  standardHeight?: number;
  tallHeight?: number;
  className?: string;
  size?: 'sm' | 'md';
}

type EmbedTheme = 'dark' | 'light';
type HeightPreset = 'compact' | 'standard' | 'tall';

let lastAnnouncedCopy = '';

function legacyCopyText(text: string, container?: HTMLElement | null): boolean {
  const previousFocus = document.activeElement as HTMLElement | null;
  const field = document.createElement('textarea');
  field.value = text;
  field.setAttribute('readonly', '');
  field.style.cssText = 'position:fixed;inset-block-start:0;opacity:0;pointer-events:none';
  try {
    (container ?? document.body).append(field);
    field.focus({ preventScroll: true });
    field.select();
    field.setSelectionRange(0, text.length);
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    field.remove();
    previousFocus?.focus?.({ preventScroll: true });
  }
}

export function EmbedButton({
  embedId,
  title,
  canonicalUrl,
  compactHeight = 640,
  standardHeight = 780,
  tallHeight = 940,
  className = '',
  size = 'sm',
}: EmbedButtonProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const copyBtnRef = useRef<HTMLButtonElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const pressedOutsideRef = useRef(false);

  const titleId = useId();
  const snippetId = useId();

  const [theme, setTheme] = useState<EmbedTheme>('dark');
  const [heightPreset, setHeightPreset] = useState<HeightPreset>('standard');
  const [copyStatus, setCopyStatus] = useState('');
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle');

  const heightMap = useMemo(
    () => ({
      compact: compactHeight,
      standard: standardHeight,
      tall: tallHeight,
    }),
    [compactHeight, standardHeight, tallHeight],
  );

  const iframeHeight = heightMap[heightPreset];
  const previewPath = `/embed/${embedId}/?theme=${theme}`;
  const iframeSrc = `https://seeingml.com${previewPath}`;
  const borderColor = theme === 'light' ? '#cec5ba' : '#3d3530';

  const embedSnippet = useMemo(() => {
    const safeTitle = title.replace(/"/g, '&quot;');
    return [
      `<iframe src="${iframeSrc}" title="${safeTitle} | SeeingML" width="100%" height="${iframeHeight}" style="border:1px solid ${borderColor};border-radius:12px;overflow:hidden" loading="lazy"></iframe>`,
      `<p style="font-size:12px;margin:6px 0 0"><a href="${canonicalUrl}" target="_blank" rel="noopener">Interactive visual by SeeingML: ${safeTitle}</a></p>`,
    ].join('\n');
  }, [iframeSrc, title, iframeHeight, borderColor, canonicalUrl]);

  // Fallback for browsers without native <dialog closedby="any"> support (e.g. Safari)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if ('closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    const onPointerDown = (e: PointerEvent) => {
      pressedOutsideRef.current = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutsideRef.current && isOutside(e)) {
        dialog.close();
      }
      pressedOutsideRef.current = false;
    };

    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const openModal = useCallback(() => {
    // Match current site theme when opening for convenience
    if (typeof document !== 'undefined') {
      const isCurrentlyLight = document.documentElement.classList.contains('light-theme');
      setTheme(isCurrentlyLight ? 'light' : 'dark');
    }
    const dialog = dialogRef.current;
    if (dialog && !dialog.open) {
      dialog.showModal();
    }
  }, []);

  const closeModal = useCallback(() => {
    const dialog = dialogRef.current;
    if (dialog && dialog.open) {
      dialog.close();
    }
  }, []);

  const handleCopy = useCallback(async () => {
    const btn = copyBtnRef.current;
    let ok = false;
    try {
      await navigator.clipboard.writeText(embedSnippet);
      ok = true;
    } catch {
      ok = legacyCopyText(embedSnippet, dialogRef.current);
    }

    if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    if (btn) {
      btn.removeAttribute('data-copied');
      btn.removeAttribute('data-failed');
      void btn.offsetWidth;
      btn.setAttribute(ok ? 'data-copied' : 'data-failed', '');
    }

    let message = ok ? 'Copied embed code' : 'Copy failed';
    if (message === lastAnnouncedCopy) message += '\u00A0';
    lastAnnouncedCopy = message;
    setCopyStatus(message);
    setCopyState(ok ? 'copied' : 'failed');

    copyTimerRef.current = window.setTimeout(() => {
      if (btn) {
        btn.removeAttribute('data-copied');
        btn.removeAttribute('data-failed');
      }
      setCopyStatus('');
      setCopyState('idle');
    }, 2200);
  }, [embedSnippet]);

  const btnPadding = size === 'sm' ? 'px-3 py-1.5 text-xs' : 'px-3.5 py-2 text-sm';

  return (
    <>
      <button
        type="button"
        onClick={openModal}
        className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${btnPadding} ${className}`}
      >
        <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path
            d="M5.5 4.25L2 8l3.5 3.75M10.5 4.25L14 8l-3.5 3.75M9 2.75l-2 10.5"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
        <span>Embed</span>
      </button>

      <dialog
        ref={dialogRef}
        aria-labelledby={titleId}
        {...({ closedby: 'any' } as Record<string, string>)}
        className="m-auto w-[min(94vw,38rem)] rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0 text-[var(--color-text)] shadow-2xl"
      >
        <div className="flex items-start justify-between gap-4 border-b border-[var(--color-border-subtle)] px-5 py-4">
          <div className="min-w-0">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              Free Interactive Embed
            </span>
            <h2 id={titleId} className="mt-1 text-base font-bold leading-snug text-[var(--color-text)] sm:text-lg">
              Embed {title}
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)]">
              Drop this interactive visual into blogs, Substacks, Notion, GitHub docs, or course pages.
            </p>
          </div>

          <button
            type="button"
            onClick={closeModal}
            aria-label="Close embed dialog"
            className="flex min-h-[36px] min-w-[36px] shrink-0 cursor-pointer items-center justify-center rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
          </button>
        </div>

        <div className="flex flex-col gap-4 px-5 py-4">
          {/* Controls row: Theme + Height presets */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <span className="block text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Theme
              </span>
              <div className="mt-1.5 flex gap-2" role="group" aria-label="Embed theme">
                {([
                  { id: 'dark', label: 'Match dark' },
                  { id: 'light', label: 'Match light' },
                ] as const).map((opt) => {
                  const active = theme === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setTheme(opt.id)}
                      className={`min-h-[36px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <span className="block text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Frame Height
              </span>
              <div className="mt-1.5 flex gap-1.5" role="group" aria-label="Embed height preset">
                {([
                  { id: 'compact', label: 'Compact' },
                  { id: 'standard', label: 'Standard' },
                  { id: 'tall', label: 'Tall' },
                ] as const).map((opt) => {
                  const active = heightPreset === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setHeightPreset(opt.id)}
                      className={`min-h-[36px] flex-1 cursor-pointer rounded-[var(--radius-md)] border px-2 py-1.5 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Code preview */}
          <div>
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={snippetId}
                className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]"
              >
                HTML Embed Code ({iframeHeight}px)
              </label>
              <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                Zero cookies · Responsive width
              </span>
            </div>
            <textarea
              id={snippetId}
              readOnly
              rows={5}
              value={embedSnippet}
              onFocus={(e) => e.currentTarget.select()}
              className="mt-1.5 w-full resize-none rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3 font-mono text-xs leading-relaxed text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            />
          </div>

          {/* Action footer */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--color-border-subtle)] pt-3">
            <div className="copy-control">
              <button
                ref={copyBtnRef}
                type="button"
                onClick={handleCopy}
                autoFocus
                className="inline-flex min-h-[38px] cursor-pointer items-center gap-2 rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-4 py-2 text-xs font-semibold text-white transition-opacity hover:opacity-90 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                {copyState === 'copied' ? (
                  <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                    <path d="M3 8.5l3 3 7-7" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                ) : (
                  <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                    <rect x="5" y="5" width="8" height="8" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
                    <path d="M3 10.5V3.5A1.5 1.5 0 0 1 4.5 2h7" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
                  </svg>
                )}
                <span>{copyState === 'copied' ? 'Copied!' : 'Copy embed code'}</span>
              </button>
              <span
                className={`text-xs font-medium transition-opacity ${
                  copyState === 'failed'
                    ? 'text-[var(--color-domain-6)] opacity-100'
                    : copyState === 'copied'
                      ? 'text-[var(--color-domain-4)] opacity-100'
                      : 'opacity-0'
                }`}
                role="status"
              >
                {copyStatus}
              </span>
            </div>

            <a
              href={previewPath}
              target="_blank"
              rel="noopener"
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-accent-text)] no-underline transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span>Open standalone preview</span>
              <span aria-hidden="true">↗</span>
            </a>
          </div>
        </div>
      </dialog>
    </>
  );
}
