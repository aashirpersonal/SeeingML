// Public MDX component library — 11 named/default exports.
// BlockNote is internal and intentionally omitted.
export { KeyTerm } from './KeyTerm';
export { MathBlock } from './MathBlock';
export { InlineMath } from './InlineMath';
export { Callout } from './Callout';
export { Figure } from './Figure';
export { CodeBlock } from './CodeBlock';
export { ComparisonTable } from './ComparisonTable';
export { RealWorldNote } from './RealWorldNote';
export { CommonMistake } from './CommonMistake';
export { QuickRecap } from './QuickRecap';
// P5Figure is the universal animated figure wrapper (React island, use client:visible in MDX).
// Import directly in MDX files: import P5Figure from '@components/mdx/P5Figure'
export { default as P5Figure } from './P5Figure';
export type { SketchFactory, SketchColors } from './P5Figure';
