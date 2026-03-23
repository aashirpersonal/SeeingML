import type { Parameter, ParameterCondition } from '@lib/types';

// Pure function — no React, no side effects.
// Evaluates every condition in param.validWhen against the current values snapshot.
// Returns the first violated condition's message, or null if all conditions pass.

function evaluateCondition(
  condition: ParameterCondition,
  values: Record<string, unknown>,
): boolean {
  const subject = values[condition.param];

  // divisibleBy — supports both static divisor and paramRef divisor
  // e.g. hiddenDim % numHeads === 0 → { param: 'hiddenDim', divisibleBy: 1, paramRef: 'numHeads' }
  if (condition.divisibleBy !== undefined || condition.paramRef !== undefined) {
    if (condition.divisibleBy !== undefined && condition.paramRef === undefined) {
      // Static divisor: values[param] % divisibleBy === 0
      if (typeof subject !== 'number') return false;
      return subject % condition.divisibleBy === 0;
    }
    if (condition.paramRef !== undefined && condition.divisibleBy !== undefined) {
      // Dynamic divisor via paramRef: values[param] % values[paramRef] === 0
      const divisor = values[condition.paramRef];
      if (typeof subject !== 'number' || typeof divisor !== 'number' || divisor === 0) return false;
      return subject % divisor === 0;
    }
  }

  // Standard operator comparison: values[param] op (value | values[paramRef])
  const ref =
    condition.paramRef !== undefined ? values[condition.paramRef] : condition.value;

  switch (condition.operator) {
    case '>':  return (subject as number) > (ref as number);
    case '<':  return (subject as number) < (ref as number);
    case '>=': return (subject as number) >= (ref as number);
    case '<=': return (subject as number) <= (ref as number);
    case '==': return subject === ref;
    case '!=': return subject !== ref;
  }
}

export function validateParameter(
  param: Parameter,
  values: Record<string, unknown>,
): string | null {
  if (!param.validWhen || param.validWhen.length === 0) return null;

  for (const condition of param.validWhen) {
    if (!evaluateCondition(condition, values)) {
      return condition.message;
    }
  }

  return null;
}
