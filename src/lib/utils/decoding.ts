// Pure deterministic Temperature Softmax, Top-K, and Top-P (Nucleus) decoding helpers
// for How LLMs Generate Text (/learn/llm-text-generation).

export interface CandidateToken {
  readonly word: string;
  readonly logit: number;
  readonly isWeird?: boolean;
}

export const CAFE_CANDIDATES: readonly CandidateToken[] = [
  { word: 'espresso', logit: 4.8 },
  { word: 'latte', logit: 4.1 },
  { word: 'croissants', logit: 3.5 },
  { word: 'matcha', logit: 2.7 },
  { word: 'gravity', logit: 0.9, isWeird: true },
  { word: 'purple', logit: 0.6, isWeird: true },
];

export function softmaxTemperature(logits: readonly number[], temp: number): number[] {
  if (temp <= 0.01) {
    const maxV = Math.max(...logits);
    const idx = logits.indexOf(maxV);
    return logits.map((_, i) => (i === idx ? 1 : 0));
  }
  const scaled = logits.map((z) => z / temp);
  const maxS = Math.max(...scaled);
  const exps = scaled.map((s) => Math.exp(Math.max(-40, s - maxS)));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => Number((e / sum).toFixed(4)));
}

export function filterTopK(probs: readonly number[], k: number): { kept: boolean[]; renorm: number[] } {
  const kept = probs.map((_, i) => i < k);
  const keptSum = probs.reduce((acc, p, i) => (kept[i] ? acc + p : acc), 0);
  const renorm = probs.map((p, i) => (kept[i] && keptSum > 0 ? Number((p / keptSum).toFixed(3)) : 0));
  return { kept, renorm };
}

// Assumes probs are already sorted highest -> lowest
export function filterTopP(probs: readonly number[], pThresh: number): { kept: boolean[]; renorm: number[] } {
  const kept: boolean[] = [];
  let cum = 0;
  for (let i = 0; i < probs.length; i++) {
    if (i === 0 || cum < pThresh) {
      kept.push(true);
      cum += probs[i];
    } else {
      kept.push(false);
    }
  }
  const keptSum = probs.reduce((acc, p, i) => (kept[i] ? acc + p : acc), 0);
  const renorm = probs.map((p, i) => (kept[i] && keptSum > 0 ? Number((p / keptSum).toFixed(3)) : 0));
  return { kept, renorm };
}
