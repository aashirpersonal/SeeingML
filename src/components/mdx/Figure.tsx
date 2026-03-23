// Eagerly load every SVG under public/images/ as a raw string at build time.
// This lets Figure inline SVG markup directly into the DOM so elements
// inherit CSS custom properties from the document — <img> tags cannot do this.
const rawSvgMap = import.meta.glob('/public/images/**/*.svg', {
  eager: true,
  query: '?raw',
  import: 'default',
}) as Record<string, string>;

function prepareInlineSvg(raw: string): string {
  return (
    raw
      // Strip internal <style> blocks — when a SVG is inlined, any :root rules
      // inside its <style> would override the document's theme vars globally.
      .replace(/<style>[\s\S]*?<\/style>\s*/g, '')
      // Remove fixed width/height from the root <svg> opening tag so CSS
      // controls sizing (viewBox is kept for the correct aspect ratio).
      .replace(/(<svg[^>]*)\s+width="[^"]*"/, '$1')
      .replace(/(<svg[^>]*)\s+height="[^"]*"/, '$1')
  );
}

interface FigureProps {
  src: string;
  alt: string;
  caption: string;
  width?: number;
  className?: string;
}

export function Figure({ src, alt, caption, width, className }: FigureProps) {
  // src comes in as a web-root-relative path like "/images/…/foo.svg"
  const rawSvg = rawSvgMap[`/public${src}`];

  return (
    <figure
      className={`my-6 ${className ?? ''}`}
      style={width ? { maxWidth: `${width}px` } : undefined}
    >
      {rawSvg ? (
        <div
          className="w-full overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] [&>svg]:block [&>svg]:h-auto [&>svg]:w-full"
          dangerouslySetInnerHTML={{ __html: prepareInlineSvg(rawSvg) }}
          role="img"
          aria-label={alt}
        />
      ) : (
        <img
          src={src}
          alt={alt}
          width={width}
          className="w-full rounded-[var(--radius-lg)] border border-[var(--color-border)] object-cover"
        />
      )}
      <figcaption className="mt-2 text-center text-sm text-[var(--color-text-subtle)]">
        {caption}
      </figcaption>
    </figure>
  );
}
