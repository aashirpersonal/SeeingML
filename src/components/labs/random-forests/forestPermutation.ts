import { shuffleDeterministic } from '@lib/utils/dataSplits';
import { forestVotes, RF_TEST, type CustomerRow } from '@lib/utils/randomForest';

export type Column = 'tickets' | 'tenure';

function predict({ tenure, tickets }: CustomerRow) {
  const votes = forestVotes(tenure, tickets);
  const stay = votes.filter(Boolean).length;
  return { votes, stay, retained: stay * 2 >= votes.length };
}

const baseline = RF_TEST.map(predict);
const indices = RF_TEST.map((_, i) => i);

// null is the worked example. Reuse the same donor order for either column.
export function runPermutation(column: Column, seed: number | null) {
  const donors =
    seed === null
      ? indices.map((i) => (i + 1) % indices.length)
      : shuffleDeterministic(indices, seed);
  const rows = RF_TEST.map((customer, i) => {
    const donor = donors[i];
    const value = RF_TEST[donor][column];
    const before = baseline[i];
    const after = predict({ ...customer, [column]: value });
    const changed = after.votes.filter((vote, t) => vote !== before.votes[t]);
    return {
      customer,
      donor,
      value,
      before,
      after,
      flipped: before.retained !== after.retained,
      changed: changed.length,
      toStay: changed.filter(Boolean).length,
    };
  });
  const original = rows.filter(
    ({ before, customer }) => before.retained === customer.retained,
  ).length;
  const correct = rows.filter(({ after, customer }) => after.retained === customer.retained).length;
  const drop = Number(((100 * (original - correct)) / rows.length).toFixed(1));
  return { rows, original, correct, drop };
}
