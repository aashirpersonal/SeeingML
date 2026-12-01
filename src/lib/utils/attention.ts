// Pure deterministic Scaled Dot-Product Attention helpers for
// Self-Attention Explained (/learn/self-attention).

export function softmax(scores: readonly number[]): number[] {
  const maxS = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(Math.max(-40, s - maxS)));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => Number((e / sum).toFixed(3)));
}

export interface TinyTokenQKV {
  readonly word: string;
  readonly role: string;
  readonly q: readonly [number, number, number, number];
  readonly k: readonly [number, number, number, number];
  readonly v: readonly [number, number];
}

// 4-token sentence: "The" "tired" "cat" "slept" with d_k = 4 (sqrt(d_k) = 2)
export const TINY_QKV_TOKENS: readonly TinyTokenQKV[] = [
  { word: 'The', role: 'Article', q: [0.4, 0.2, 1.0, 0.1], k: [1.2, 0.1, 0.2, 0.1], v: [0.2, 0.1] },
  { word: 'tired', role: 'Adjective', q: [0.1, 0.6, 1.8, 0.3], k: [0.1, 1.6, 0.4, 0.8], v: [0.9, 0.2] },
  { word: 'cat', role: 'Noun / Subject', q: [0.2, 1.8, 0.4, 1.2], k: [0.3, 0.5, 2.0, 0.6], v: [0.3, 0.95] },
  { word: 'slept', role: 'Verb / Action', q: [0.1, 0.8, 1.9, 1.1], k: [0.1, 0.9, 0.4, 1.8], v: [0.7, 0.8] },
];

export function computeAttentionForQuery(qIdx: number) {
  const query = TINY_QKV_TOKENS[qIdx];
  const rawDots = TINY_QKV_TOKENS.map((tok) => {
    let s = 0;
    for (let i = 0; i < 4; i++) s += query.q[i] * tok.k[i];
    return Number(s.toFixed(2));
  });
  const scaled = rawDots.map((d) => Number((d / 2).toFixed(2))); // sqrt(4) = 2
  const weights = softmax(scaled);

  let out0 = 0;
  let out1 = 0;
  for (let i = 0; i < TINY_QKV_TOKENS.length; i++) {
    out0 += weights[i] * TINY_QKV_TOKENS[i].v[0];
    out1 += weights[i] * TINY_QKV_TOKENS[i].v[1];
  }

  return {
    rawDots,
    scaled,
    weights,
    output: [Number(out0.toFixed(2)), Number(out1.toFixed(2))] as const,
  };
}
