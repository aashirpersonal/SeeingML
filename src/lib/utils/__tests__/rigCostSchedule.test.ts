// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import assert from 'node:assert/strict';
import test from 'node:test';
import { MODEL_PRESETS } from '../llmVramEngine';
import { compareVpsVsBuyNew, findCostCandidates, priceCostCandidates } from '../rigCostSolver';
import { compareCostSchedules, rentalSchedule } from '../../inference/costSchedule';
import { computeVpsEffectiveMonthlyUsd, VPS_CATALOG } from '../../data/vpsCatalog';

const gemma = MODEL_PRESETS.find((m) => m.id === 'gemma-3-27b')!;
const workload = { targetContext: 16384, promptTokens: 2048, batchSize: 1, minTokPerSec: 15 };
const prices = {
  pricingMode: 'promo',
  electricityUsdPerKwh: 0.38,
  dutyCycleFraction: 0.75,
  includeElectricity: true,
} as const;

test('Gemma 3 27B headline agrees with the first crossing after the 24-month promo', () => {
  const comparison = compareVpsVsBuyNew(gemma, { ...workload, ...prices });
  const { tcoCurve, breakEvenMonths } = comparison;
  assert.equal(comparison.bestVps?.plan.id, 'dbm-gpu-vps-a4000');
  assert.equal(comparison.bestRetail?.build.id, 'retail-rtx5060ti-16-desktop');
  // Independent ledger: 24 x $89.40 then $149, against $1,349 + $65.19 per month.
  assert.equal(tcoCurve[24].vpsCumulativeUsd, 2145.6);
  assert.equal(tcoCurve[24].retailCumulativeUsd, 2913.56);
  assert.equal(tcoCurve[25].vpsCumulativeUsd, 2294.6);
  assert.equal(tcoCurve[33].vpsCumulativeUsd, 3486.6);
  assert.equal(tcoCurve[33].retailCumulativeUsd, 3500.27);
  assert.equal(tcoCurve[34].vpsCumulativeUsd, 3635.6);
  assert.equal(tcoCurve[34].retailCumulativeUsd, 3565.46);
  assert.equal(comparison.options.horizonMonths, 24);
  assert.equal(comparison.bestVps?.prepaidUsd, 2145.6);
  assert.equal(comparison.bestVps?.effectiveMonthlyUsd, 89.4);
  assert.equal(tcoCurve[0].vpsCumulativeUsd, 0);
  assert.equal(tcoCurve[1].vpsCumulativeUsd, 89.4);
  assert.ok(comparison.crossover);
  assert.ok(Math.abs(comparison.crossover.month - 33.1631070278) < 1e-9);
  assert.equal(breakEvenMonths, 33.2);
  assert.match(comparison.verdictSummary, /33\.2 months/);
});

test('Setup is charged once, with prepaid cash separated from equivalent monthly cost', () => {
  const rates = {
    setupFeeUsd: 25,
    monthlyUsd: 110,
    promoMonthlyUsd: 70,
    promoTermMonths: 12,
    renewalMonthlyUsd: 100,
  };
  const promo = rentalSchedule(rates, true, 24);
  assert.equal(promo.prepaidUsd, 865);
  assert.equal(promo.horizonCostUsd, 2065);
  assert.equal(promo.effectiveMonthlyUsd, 86.04);
  const { tcoCurve, crossover } = compareCostSchedules(promo.billing, {
    totalUpfrontUsd: 625,
    monthlyElectricityUsd: 20,
  });
  assert.equal(tcoCurve[0].vpsCumulativeUsd, 25);
  assert.equal(tcoCurve[12].vpsCumulativeUsd, 865);
  assert.equal(tcoCurve[13].vpsCumulativeUsd, 965);
  assert.deepEqual(crossover, { month: 12, usd: 865 });
  const short = rentalSchedule(rates, true, 6);
  assert.equal(short.prepaidUsd, null);
  assert.equal(short.horizonCostUsd, 685);
  assert.equal(rentalSchedule(rates, false, 24).horizonCostUsd, 2665);
});

test('No extrapolation beyond 36 months, even when monthly rates differ by a cent', () => {
  const { billing } = rentalSchedule(
    { monthlyUsd: 10.01, setupFeeUsd: 0, renewalMonthlyUsd: 10.01 },
    false,
    24,
  );
  const crossing = (totalUpfrontUsd: number, monthlyElectricityUsd: number) =>
    compareCostSchedules(billing, { totalUpfrontUsd, monthlyElectricityUsd }).crossover;
  assert.equal(crossing(1, 10.01), null);
  assert.equal(crossing(1, 11), null);
  assert.equal(crossing(0.37, 10), null);
  assert.deepEqual(crossing(0.36, 10), { month: 36, usd: 360.36 });
  assert.deepEqual(crossing(0, 10.01), { month: 0, usd: 0 });
});

test('Repricing reuses solved recipes even when power, billing, region and period all change', () => {
  const solved = findCostCandidates(gemma, workload);
  // Reading the rig would be required to run its physics again.
  function withoutRigAccess<T extends object>(item: T): T {
    return new Proxy(item, {
      get(target, key, receiver) {
        assert.notEqual(key, 'rig');
        return Reflect.get(target, key, receiver);
      },
    });
  }
  const candidates = {
    ...solved,
    rentals: solved.rentals.map(({ plan, winningRecipe }) => ({
      plan: withoutRigAccess(plan),
      winningRecipe,
    })),
    purchases: solved.purchases.map(({ build, winningRecipe }) => ({
      build: withoutRigAccess(build),
      winningRecipe,
    })),
  };
  const initial = priceCostCandidates(candidates, {
    includeElectricity: false,
    amazonRegion: 'us',
  });
  const twoYears = priceCostCandidates(candidates, prices);
  const threeYears = priceCostCandidates(candidates, {
    ...prices,
    horizonMonths: 36,
    amazonRegion: 'uk',
  });
  assert.equal(initial.bestRetail?.monthlyElectricityUsd, 0);
  assert.equal(twoYears.tcoCurve[24].savingsFromBuyingUsd, -767.96);
  assert.equal(threeYears.tcoCurve[36].savingsFromBuyingUsd, 237.76);
  assert.equal(threeYears.bestVps?.horizonCostUsd, 3933.6);
  assert.equal(threeYears.bestRetail?.horizonCostUsd, 3695.84);
  assert.equal(threeYears.bestRetail?.winningRecipe, twoYears.bestRetail?.winningRecipe);
  assert.equal(threeYears.bestVps?.winningRecipe, twoYears.bestVps?.winningRecipe);
  assert.match(threeYears.bestRetail!.amazonUrl, /amazon\.co\.uk/);
  assert.deepEqual(threeYears.tcoCurve, twoYears.tcoCurve);

  for (const horizonMonths of [6, 12, 24, 36]) {
    const result = priceCostCandidates(candidates, { ...prices, horizonMonths });
    const { bestRetail, bestVps, tcoCurve } = result;
    assert.equal(bestVps?.horizonCostUsd, tcoCurve[horizonMonths].vpsCumulativeUsd);
    assert.equal(bestRetail?.horizonCostUsd, tcoCurve[horizonMonths].retailCumulativeUsd);
    for (const options of [result.qualifyingVpsOptions, result.qualifyingRetailOptions]) {
      assert.ok(
        options.every(
          (option, i) => i === 0 || options[i - 1].horizonCostUsd <= option.horizonCostUsd,
        ),
      );
    }
  }
});

test('Catalog adapter follows the same selected term and rounds half cents up', () => {
  for (const plan of VPS_CATALOG) {
    for (const horizon of [6, 12, 24, 36]) {
      const actual = rentalSchedule(plan, true, horizon).effectiveMonthlyUsd;
      const expected = computeVpsEffectiveMonthlyUsd(plan, horizon);
      assert.equal(actual, expected, plan.id);
    }
  }
  // Independent totals for two real half-cent boundaries in the dated catalog.
  const sixteen = VPS_CATALOG.find((plan) => plan.id === 'alphavps-epyc-p16g')!;
  const thirtyTwo = VPS_CATALOG.find((plan) => plan.id === 'alphavps-epyc-p32g')!;
  assert.equal(computeVpsEffectiveMonthlyUsd(sixteen, 24), 14.08); // $337.80 / 24
  assert.equal(computeVpsEffectiveMonthlyUsd(thirtyTwo, 24), 28.18); // $676.20 / 24
});

test('Crossing coordinates use the same posted cents as the chart', () => {
  const { billing } = rentalSchedule(
    { monthlyUsd: 6, setupFeeUsd: 0, renewalMonthlyUsd: 6 },
    false,
    12,
  );
  const { crossover } = compareCostSchedules(billing, {
    totalUpfrontUsd: 2,
    monthlyElectricityUsd: 2.004,
  });
  assert.deepEqual(crossover, { month: 0.5, usd: 3 });
});
