import type { ParameterCondition } from '@lib/types';

/**
 * Returns true when ALL conditions pass for the given values record.
 * Used for showWhen (conditional visibility) and validWhen (validation).
 * Handles paramRef (compare against another param's value) and divisibleBy.
 */
export function evaluateConditions(
  conditions: readonly ParameterCondition[],
  values: Record<string, unknown>,
): boolean {
  return conditions.every((c) => {
    const raw = values[c.param];
    const compareValue = c.paramRef !== undefined ? values[c.paramRef] : c.value;
    const useNumeric = typeof compareValue === 'number' || typeof raw === 'number';
    const actual = useNumeric ? Number(raw) : raw;
    const compare = useNumeric ? Number(compareValue) : compareValue;

    if (c.divisibleBy !== undefined && Number(raw) % c.divisibleBy !== 0) return false;

    switch (c.operator) {
      case '>':  return (actual as number) >  (compare as number);
      case '<':  return (actual as number) <  (compare as number);
      case '>=': return (actual as number) >= (compare as number);
      case '<=': return (actual as number) <= (compare as number);
      case '==': return actual == compare;   // intentional loose equality for select (string "2" == 2)
      case '!=': return actual != compare;
    }
  });
}
