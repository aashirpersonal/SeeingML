// Pure deterministic tokenisation presets and 2D semantic word embedding map
// for Tokenisation & Embeddings (/learn/tokenisation-embeddings).

export interface WordVec {
  readonly word: string;
  readonly group: 'Royalty' | 'Animals' | 'Cities' | 'Tech';
  readonly x: number; // -10..10
  readonly y: number; // -10..10
}

export const WORD_MAP: readonly WordVec[] = [
  // Royalty cluster (top-right)
  { word: 'king', group: 'Royalty', x: 6.2, y: 7.4 },
  { word: 'queen', group: 'Royalty', x: 7.8, y: 6.6 },
  { word: 'prince', group: 'Royalty', x: 5.4, y: 5.8 },
  { word: 'crown', group: 'Royalty', x: 7.2, y: 8.4 },
  // Animals cluster (top-left)
  { word: 'cat', group: 'Animals', x: -7.4, y: 6.8 },
  { word: 'kitten', group: 'Animals', x: -6.8, y: 7.8 },
  { word: 'dog', group: 'Animals', x: -5.8, y: 5.6 },
  { word: 'puppy', group: 'Animals', x: -5.0, y: 6.6 },
  // Cities cluster (bottom-left)
  { word: 'London', group: 'Cities', x: -6.6, y: -5.6 },
  { word: 'Paris', group: 'Cities', x: -7.6, y: -6.8 },
  { word: 'Tokyo', group: 'Cities', x: -5.2, y: -7.2 },
  // Tech cluster (bottom-right)
  { word: 'Python', group: 'Tech', x: 6.4, y: -5.8 },
  { word: 'neural', group: 'Tech', x: 7.6, y: -6.8 },
  { word: 'GPU', group: 'Tech', x: 5.4, y: -7.4 },
];

export function cosineSim(a: { x: number; y: number }, b: { x: number; y: number }): number {
  const dot = a.x * b.x + a.y * b.y;
  const na = Math.hypot(a.x, a.y);
  const nb = Math.hypot(b.x, b.y);
  if (na === 0 || nb === 0) return 0;
  return Number((dot / (na * nb)).toFixed(2));
}
