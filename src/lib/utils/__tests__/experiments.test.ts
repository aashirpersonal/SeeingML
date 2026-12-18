import songs from '../../../components/labs/pca/song-maps.json';
import { convolveValid, IMAGE_PRESETS, KERNEL_PRESETS } from '../cnn';
import { runPermutation } from '../../../components/labs/random-forests/forestPermutation';
import { trace, BINS, SPREAD, CROWDED } from '../../../components/labs/k-means/warehouse';
import { evaluate } from '../../../components/labs/neural-networks/xorSurface';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  chips,
  cutRadius,
  nextCrossing,
  scoreAt,
  predictsPass,
} from '../../../components/labs/svm/kernelSlice';
import { project, plane, space } from '../../../components/labs/pca/projection';
import { retrieve, fuse, queries, type Query } from '../../../components/labs/rag-agents/retrieval';

test('The circular classifier is the same cut as the 3D plane at every height', () => {
  assert.deepEqual(
    [12, 42, 70].map((h) => scoreAt(h).correct),
    [19, 24, 17],
  );
  for (let h = 0; h <= 90; h++) {
    for (const p of chips) {
      const radius = Math.hypot(p.x - 50, p.y - 50);
      assert.equal(predictsPass(p, h), radius <= cutRadius(h) + 1e-10);
    }
    for (const down of [false, true]) {
      const { next, crossed } = nextCrossing(h, down);
      assert.ok(next >= 0 && next <= 90 && crossed.length > 0);
      for (let i = Math.min(h, next) + 1; i < Math.max(h, next); i++)
        assert.deepEqual(scoreAt(i), scoreAt(h));
      assert.ok(crossed.every((p) => predictsPass(p, h) !== predictsPass(p, next)));
    }
  }
});

test('PCA projections retain the advertised variance and account for every squared residual', () => {
  for (const [cloud, turn, tilt, pct] of [
    [plane, 37, 0, 99],
    [space, 36, 31, 92],
  ] as const) {
    assert.deepEqual([cloud.turn, cloud.tilt], [turn, tilt]);
    assert.equal(project(cloud, turn, tilt).pct, pct);
    for (const a of [0, turn, 90, 137]) {
      const { rows, misses, variance, totalVariance } = project(cloud, a, tilt);
      const residual = rows.reduce(
        (sum, { point, shadow }) => sum + point.reduce((s, v, i) => s + (v - shadow[i]) ** 2, 0),
        0,
      );
      assert.ok(Math.abs(residual - misses) < 1e-9);
      assert.ok(Math.abs((totalVariance - variance) * (rows.length - 1) - misses) < 1e-9);
    }
  }
});

test('Moving a boundary and adding overlap recover the same deadline at different cost', () => {
  const summarize = (cut: number, overlap: number) => {
    const r = retrieve(cut, overlap);
    return [
      r.ranked
        .slice(0, 2)
        .map((p) => p.id)
        .join(''),
      r.wordCount,
      r.duplicates,
      r.evidence?.id,
    ];
  };
  assert.deepEqual(summarize(5, 0), ['AC', 21, 0, undefined]);
  assert.deepEqual(summarize(5, 2), ['AB', 31, 6, 'B']);
  assert.deepEqual(summarize(7, 0), ['AC', 29, 0, 'A']);
  for (const q of Object.keys(queries) as Query[])
    for (const depth of [1, 2]) {
      const list = fuse(q, depth);
      const count = (rank: number) => (rank > 0 && rank <= depth ? 1 / (60 + rank) : 0);
      for (const [i, p] of list.entries()) {
        assert.equal(p.score, count(p.wordRank) + count(p.topicRank));
        if (i) assert.ok(list[i - 1].score >= p.score);
      }
    }
});

test('Shifting the same column across the fixed forest changes identifiable votes and customers', () => {
  const tickets = runPermutation('tickets', null);
  const tenure = runPermutation('tenure', null);
  assert.deepEqual([tickets.original, tickets.correct, tenure.correct], [12, 9, 11]);
  const sixth = tickets.rows[5];
  assert.deepEqual(
    [sixth.before.stay, sixth.after.stay, sixth.changed, sixth.toStay],
    [93, 23, 74, 2],
  );
  for (const seed of [1, 2, 17, 93]) {
    const a = runPermutation('tenure', seed);
    const b = runPermutation('tickets', seed);
    assert.deepEqual(
      a.rows.map((r) => r.donor),
      b.rows.map((r) => r.donor),
    );
    assert.equal(new Set(a.rows.map((r) => r.donor)).size, a.rows.length);
    for (const r of b.rows) {
      assert.equal(r.before.votes.length, 100);
      assert.equal(r.after.stay - r.before.stay, 2 * r.toStay - r.changed);
    }
  }
});

test('The same 32 bins converge to different costs when only the starting hubs change', () => {
  assert.ok(SPREAD.every((h) => BINS.includes(h)));
  const moved = CROWDED.map((p, i) => (i === 1 ? { ...p, x: 9 } : p));
  for (const [start, cost] of [
    [CROWDED, 232],
    [SPREAD, 96],
    [moved, 96],
  ] as const) {
    const frames = trace(start);
    assert.equal(frames.at(-1)?.cost, cost);
    for (const [i, f] of frames.entries()) {
      if (i) assert.ok(f.cost <= frames[i - 1].cost + 1e-9);
      assert.equal(f.assigned.length, 32);
    }
  }
});

test('XOR folds back at the second hinge and a score right on the threshold predicts ON', () => {
  const inputs = [0, 10, 10, 20];
  assert.deepEqual(
    inputs.map((s) => evaluate(s, false).on),
    [false, true, true, true],
  );
  assert.deepEqual(
    inputs.map((s) => evaluate(s, true).on),
    [false, true, true, false],
  );
  for (const h of [true, false]) {
    assert.equal(evaluate(5, h).on, true);
    assert.equal(evaluate(4, h).on, false);
  }
  assert.equal(evaluate(15, true).on, true);
  assert.equal(evaluate(16, true).on, false);
});

test('Both convolution passes use the same filter and preserve the signed edge strengths', () => {
  const k = KERNEL_PRESETS.vertEdge.weights;
  const first = convolveValid(IMAGE_PRESETS.vertical.grid, k);
  assert.deepEqual(first[1], [0, 21, 21, 0]);
  assert.deepEqual(convolveValid(first, k), [
    [63, -63],
    [63, -63],
  ]);
  assert.equal(convolveValid(IMAGE_PRESETS.horizontal.grid, k)[1][1], 0);
});

test('The neighbourhood comparison uses the same song IDs and distances across all five maps', () => {
  const { songs: tracks, maps } = songs;
  const index = tracks.findIndex((t) => t.name === 'Pulse');
  const nearest = (points: number[][]) => {
    assert.equal(points.length, tracks.length);
    return points
      .map((point, i) => ({
        id: tracks[i].name,
        distance: Math.hypot(...point.map((v, j) => v - points[index][j])),
      }))
      .sort((a, b) => a.distance - b.distance)
      .slice(1, 4)
      .map((t) => t.id);
  };
  const original = nearest(tracks.map((t) => t.features));
  assert.deepEqual(original, ['Rush', 'Drift', 'Steps']);
  for (const rows of Object.values(maps))
    assert.ok(rows.every((p) => p.length === 2 && p.every(Number.isFinite)));
  assert.deepEqual(
    [maps.pca, maps.tsne17, maps.tsne42].map(
      (rows) => nearest(rows).filter((n) => original.includes(n)).length,
    ),
    [3, 1, 2],
  );
});
