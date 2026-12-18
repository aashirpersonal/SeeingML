import { SVM_RINGS } from '@lib/utils/svm';

export const DIVISOR = 18;
export const MAX_HEIGHT = 90;

export const chips = SVM_RINGS.map((p) => {
  const distanceSquared = (p.x - 50) ** 2 + (p.y - 50) ** 2;
  return {
    ...p,
    name: p.label === 1 ? 'Pass' : 'Defect',
    height: distanceSquared / DIVISOR,
  };
});
export type Chip = (typeof chips)[number];

export const cutRadius = (height: number) => Math.sqrt(height * DIVISOR);
export const predictsPass = (chip: Chip, height: number) => chip.height <= height;
export const isCorrect = (chip: Chip, height: number) =>
  predictsPass(chip, height) === (chip.label === 1);

export function scoreAt(height: number) {
  const passed = chips.filter((chip) => predictsPass(chip, height));
  const correct = chips.filter((chip) => isCorrect(chip, height));
  return { passed: passed.length, correct: correct.length };
}

// Use the slider's integer steps. Several chips can cross in a single step.
// At either end, reverse direction so the next challenge still changes the score.
export function nextCrossing(height: number, descending: boolean) {
  const thresholds = chips.map((chip) => Math.ceil(chip.height));
  const above = thresholds.filter((h) => h > height);
  const below = thresholds.filter((h) => h <= height);
  const lower = above.length === 0 || (descending && below.length > 0);
  const next = lower ? Math.max(...below) - 1 : Math.min(...above);
  const crossed = chips.filter((chip) => predictsPass(chip, height) !== predictsPass(chip, next));
  return { next, crossed, score: scoreAt(next) };
}
