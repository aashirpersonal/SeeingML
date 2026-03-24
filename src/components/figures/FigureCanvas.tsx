import { useEffect, useRef, useState } from 'react';
import type { ComponentType } from 'react';
import { figureRegistry } from './registry';
import type { FigureColors, FigureComponentProps } from './types';

// Re-export FigureColors so MDX components can import it from one place if needed
export type { FigureColors };

function getColors(): FigureColors {
  const s = getComputedStyle(document.documentElement);
  return {
    bg:         s.getPropertyValue('--color-bg').trim(),
    bgSubtle:   s.getPropertyValue('--color-bg-subtle').trim(),
    bgElevated: s.getPropertyValue('--color-bg-elevated').trim(),
    border:     s.getPropertyValue('--color-border').trim(),
    text:       s.getPropertyValue('--color-text').trim(),
    textMuted:  s.getPropertyValue('--color-text-muted').trim(),
    textSubtle: s.getPropertyValue('--color-text-subtle').trim(),
    accent:     s.getPropertyValue('--color-accent').trim(),
  };
}

interface FigureCanvasProps {
  figureId: string;     // key in figureRegistry — strings are Astro-serializable
  caption?: string;
  alt?: string;         // required for screen readers
  aspectRatio?: number; // height / width, default 0.5
  className?: string;
}

export default function FigureCanvas({
  figureId,
  caption,
  alt,
  aspectRatio = 0.5,
  className = '',
}: FigureCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const [colors, setColors] = useState<FigureColors | null>(null);
  const [hasEntered, setHasEntered] = useState(false);

  const FigureComponent = figureRegistry[figureId] as
    | ComponentType<FigureComponentProps>
    | undefined;

  // Read colors on mount; update on theme change (class change on <html>)
  useEffect(() => {
    setColors(getColors());
    const observer = new MutationObserver(() => setColors(getColors()));
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['class'],
    });
    return () => observer.disconnect();
  }, []);

  // Measure container, recompute on resize
  useEffect(() => {
    if (!containerRef.current) return;
    const measure = () => {
      const el = containerRef.current;
      if (!el) return;
      setDimensions({ width: el.offsetWidth, height: el.offsetHeight });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  // Trigger animation once on first intersection (threshold 0.2)
  useEffect(() => {
    if (!containerRef.current || hasEntered) return;
    const io = new IntersectionObserver(
      (entries) => {
        if (entries[0].isIntersecting) setHasEntered(true);
      },
      { threshold: 0.2 },
    );
    io.observe(containerRef.current);
    return () => io.disconnect();
  }, [hasEntered]);

  if (!FigureComponent) {
    if (import.meta.env.DEV) {
      return (
        <div
          style={{
            border: '2px dashed var(--color-accent)',
            borderRadius: '6px',
            padding: '1rem 1.25rem',
            margin: '1.5rem 0',
            color: 'var(--color-accent)',
            fontFamily: 'var(--font-mono)',
            fontSize: '0.8rem',
            lineHeight: 1.5,
          }}
        >
          <strong>FigureCanvas</strong>: no registry entry for figureId &ldquo;{figureId}&rdquo;
          <br />
          Add it to <code>src/components/figures/registry.ts</code> and verify the filename matches.
        </div>
      );
    }
    console.error(`FigureCanvas: no figure found for id "${figureId}"`);
    return null;
  }

  return (
    <figure className={`my-8 ${className}`}>
      <div
        ref={containerRef}
        role="img"
        aria-label={alt ?? caption ?? `Figure: ${figureId}`}
        style={{
          width: '100%',
          aspectRatio: `${1 / aspectRatio}`,
          borderRadius: '8px',
          overflow: 'hidden',
          background: 'var(--color-bg-subtle)',
        }}
      >
        {dimensions.width > 0 && colors && (
          <FigureComponent
            width={dimensions.width}
            height={dimensions.height}
            colors={colors}
            animate={hasEntered}
          />
        )}
      </div>
      {caption && (
        <figcaption
          style={{
            marginTop: '0.75rem',
            fontSize: '0.875rem',
            color: 'var(--color-text-muted)',
            fontStyle: 'italic',
            lineHeight: 1.5,
          }}
        >
          {caption}
        </figcaption>
      )}
    </figure>
  );
}
