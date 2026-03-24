import { useEffect, useRef } from 'react';
import type p5Type from 'p5';
import { sketchRegistry } from './sketches/registry';

export type SketchColors = {
  bg: string;
  bgSubtle: string;
  bgElevated: string;
  border: string;
  text: string;
  textMuted: string;
  textSubtle: string;
  accent: string;
};

export type SketchFactory = (p: p5Type, getColors: () => SketchColors) => void;

export function getColors(): SketchColors {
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

interface P5FigureProps {
  sketchId: string;       // key in sketchRegistry — strings ARE serializable
  caption?: string;
  aspectRatio?: number;
  className?: string;
}

export default function P5Figure({
  sketchId,
  caption,
  aspectRatio = 0.5,
  className = '',
}: P5FigureProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const p5Ref = useRef<p5Type | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const sketchFn = sketchRegistry[sketchId];
    if (!sketchFn) {
      console.error(`P5Figure: no sketch found for id "${sketchId}"`);
      return;
    }

    let p5Instance: p5Type | null = null;

    const initP5 = async () => {
      const P5 = (await import('p5')).default;
      p5Instance = new P5((p: p5Type) => {
        sketchFn(p, getColors);
      }, containerRef.current!);
      p5Ref.current = p5Instance;
    };

    const themeObserver = new MutationObserver(() => {
      p5Ref.current?.redraw();
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['class'],
    });

    const intersectionObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            p5Ref.current?.loop();
          } else {
            p5Ref.current?.noLoop();
          }
        });
      },
      { threshold: 0.1 }
    );
    intersectionObserver.observe(containerRef.current);

    initP5();

    return () => {
      p5Instance?.remove();
      themeObserver.disconnect();
      intersectionObserver.disconnect();
    };
  }, [sketchId]);

  return (
    <figure className={`my-8 ${className}`}>
      <div
        ref={containerRef}
        style={{
          width: '100%',
          aspectRatio: `${1 / aspectRatio}`,
          borderRadius: '8px',
          overflow: 'hidden',
          background: 'var(--color-bg-subtle)',
        }}
      />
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
