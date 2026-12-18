import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CLINIC_PATIENTS_40, fitAndScoreThreshold, runKFoldCV } from '../crossValidation';

test('Each mark belongs to a patient held out exactly once and scored from the other folds', () => {
  for (const seed of [17, 14, 5, 31, 9]) {
    for (const k of [2, 5, 10, 40]) {
      const { predictions, mean } = runKFoldCV(k, seed);
      assert.deepEqual(
        predictions.map((p) => p.patient.id),
        CLINIC_PATIENTS_40.map((p) => p.id),
      );
      assert.equal(predictions.filter((p) => p.correct).length, Math.round(mean * 40));
      for (const p of predictions) {
        const training = predictions.filter((row) => row.fold !== p.fold).map((row) => row.patient);
        assert.equal(training.length, 40 - 40 / k);
        assert.equal(fitAndScoreThreshold(training, [p.patient]), Number(p.correct));
      }
    }
  }
});

test('The worked example changes with the split but leave-one-out always uses the same 39 training rows', () => {
  const hits = (seed: number) =>
    [2, 5, 10, 40].map((k) => Math.round(runKFoldCV(k, seed).mean * 40));
  assert.deepEqual(hits(17), [29, 28, 28, 30]);
  assert.deepEqual(hits(14), [33, 33, 29, 30]);
  const loo = (seed: number) =>
    runKFoldCV(40, seed).predictions.map((p) => [p.patient.id, p.threshold, p.correct]);
  assert.deepEqual(loo(17), loo(14));
});
