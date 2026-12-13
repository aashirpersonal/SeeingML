// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Pure deterministic Mode 3 Cost Comparison & Rent-vs-Buy TCO Solver for the
// SeeingML LLM Simulation Lab.
// Isolated from rigSolver.ts so Rollup keeps vpsCatalog.ts strictly inside the
// lazy Mode3CostComparisonView chunk rather than hoisting it into LlmRigLab.
// Zero React or DOM imports so Node SSR, tests, and browser hydration stay identical.

import {
  formatContextLabel,
  getGpuPreset,
  round1,
  round2,
  round3,
  type ModelPreset,
} from './llmVramEngine';
import type {
  RigSimulationResult,
  SpeculativeWorkload,
} from './rigPhysicsEngine';
import {
  buildWhyItWon,
  getQualityTierLabel,
  meetsSpeedQualityFloor,
  solveOptimalRecipes,
  type Mode1SolveResult,
  type Mode2SpeculativePreference,
  type OptimalRecipe,
} from './rigSolver';
import {
  RETAIL_HARDWARE_BUILDS,
  VPS_CATALOG,
  VPS_PROVIDERS,
  computeVpsEffectiveMonthlyUsd,
  getRetailBuildAmazonUrl,
  getVpsPlanUrl,
  getVpsProvider,
  type RetailHardwareBuild,
  type VpsPlan,
  type VpsProviderMeta,
} from '../data/vpsCatalog';
import type { AmazonRegionId, VpsProviderId } from '../data/affiliateConfig';

// -----------------------------------------------------------------------------
// Mode 3 Types & Constants
// -----------------------------------------------------------------------------

export type VpsPricingMode = 'standard' | 'promo';
export type CostQualityFloor = '4bit' | 'any';

export interface Mode3CostOptions {
  readonly targetContext?: number;
  readonly minTokPerSec?: number;
  readonly promptTokens?: number;
  readonly batchSize?: number;
  readonly electricityUsdPerKwh?: number;
  readonly dutyCycleFraction?: number;
  readonly includeElectricity?: boolean;
  readonly pricingMode?: VpsPricingMode;
  readonly amazonRegion?: AmazonRegionId;
  readonly speculativePreference?: Mode2SpeculativePreference;
  readonly speculativeWorkload?: SpeculativeWorkload;
  readonly minQualityFloor?: CostQualityFloor;
}

export interface ResolvedMode3Options {
  readonly targetContext: number;
  readonly minTokPerSec: number;
  readonly promptTokens: number;
  readonly batchSize: number;
  readonly electricityUsdPerKwh: number;
  readonly dutyCycleFraction: number;
  readonly includeElectricity: boolean;
  readonly pricingMode: VpsPricingMode;
  readonly amazonRegion: AmazonRegionId;
  readonly speculativePreference: Mode2SpeculativePreference;
  readonly speculativeWorkload: SpeculativeWorkload;
  readonly minQualityFloor: CostQualityFloor;
}

export interface QualifyingVpsOption {
  readonly plan: VpsPlan;
  readonly provider: VpsProviderMeta;
  readonly effectiveMonthlyUsd: number;
  readonly standardMonthlyUsd: number;
  readonly promoMonthlyUsd: number | null;
  readonly promoTermMonths: number | null;
  readonly minTermMonths: number;
  readonly isDedicatedCpu: boolean;
  readonly caveat: string;
  readonly providerUrl: string;
  readonly winningRecipe: OptimalRecipe;
  readonly costPerMillionTokensApprox: number | null;
}

export interface QualifyingRetailOption {
  readonly build: RetailHardwareBuild;
  readonly totalUpfrontUsd: number;
  readonly monthlyElectricityUsd: number;
  readonly tco24MonthUsd: number;
  readonly tco36MonthUsd: number;
  readonly amazonUrl: string;
  readonly winningRecipe: OptimalRecipe;
  readonly costPerMillionTokens24MoApprox: number | null;
}

export interface TcoCurvePoint {
  readonly month: number;
  readonly vpsCumulativeUsd: number;
  readonly retailCumulativeUsd: number;
}

export interface Mode3CostResult {
  readonly model: ModelPreset;
  readonly options: ResolvedMode3Options;
  readonly bestVps: QualifyingVpsOption | null;
  readonly fastestVps: QualifyingVpsOption | null;
  readonly bestRetail: QualifyingRetailOption | null;
  readonly breakEvenMonths: number | null;
  readonly tcoCurve: readonly TcoCurvePoint[];
  readonly qualifyingVpsOptions: readonly QualifyingVpsOption[];
  readonly qualifyingRetailOptions: readonly QualifyingRetailOption[];
  readonly verdictSummary: string;
}

const HOURS_PER_MONTH = 730;
const APPROVED_VPS_PROVIDER_IDS = new Set<VpsProviderId>([
  'databasemart',
  'contabo',
  'hostinger',
  'cherryservers',
  'alphavps',
]);

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// -----------------------------------------------------------------------------
// Mode 3: compareVpsVsBuyNew (5-Provider Monthly VPS vs New-Retail Hardware)
// -----------------------------------------------------------------------------

function pickQualifyingRecipeForCost(
  solveResult: Mode1SolveResult,
  targetContext: number,
  minTokPerSec: number,
  minQualityFloor: CostQualityFloor,
): OptimalRecipe | null {
  const meetsQuality = (sim: RigSimulationResult): boolean =>
    minQualityFloor === 'any' || meetsSpeedQualityFloor(sim);

  // Prefer the fastest recipe among top Pareto recipes meeting speed, context, and quality floor
  const qualifyingTop = solveResult.recipes.filter(
    (r) =>
      meetsQuality(r.simulation) &&
      r.simulation.estimatedTokPerSec >= minTokPerSec &&
      r.simulation.maxSafeContextTokens >= targetContext,
  );
  if (qualifyingTop.length > 0) {
    qualifyingTop.sort(
      (a, b) => b.simulation.estimatedTokPerSec - a.simulation.estimatedTokPerSec,
    );
    return qualifyingTop[0];
  }

  // Fallback: check allCandidates meeting speed, context, and quality floor
  const qualifyingAny = solveResult.allCandidates.filter(
    (sim) =>
      meetsQuality(sim) &&
      sim.estimatedTokPerSec >= minTokPerSec &&
      sim.maxSafeContextTokens >= targetContext,
  );
  if (qualifyingAny.length === 0) return null;

  qualifyingAny.sort((a, b) => {
    const accA = meetsSpeedQualityFloor(a) ? 1 : 0;
    const accB = meetsSpeedQualityFloor(b) ? 1 : 0;
    if (accB !== accA) return accB - accA;
    return b.estimatedTokPerSec - a.estimatedTokPerSec;
  });
  const bestSim = qualifyingAny[0];
  return {
    role: 'max_speed',
    title: 'Fastest Qualifying',
    qualityTierLabel: getQualityTierLabel(bestSim.config.quantId, solveResult.model),
    whyItWon: buildWhyItWon('max_speed', bestSim, {
      minUsableTokPerSec: minTokPerSec,
      qualityFloorRelaxed: !meetsSpeedQualityFloor(bestSim),
      speedFloorRelaxed: false,
    }),
    qualityFloorRelaxed: !meetsSpeedQualityFloor(bestSim),
    speedFloorRelaxed: false,
    simulation: bestSim,
  };
}

function computeVpsCumulativeAtMonth(
  plan: VpsPlan,
  month: number,
  pricingMode: VpsPricingMode,
): number {
  if (month <= 0) return round2(plan.setupFeeUsd);
  if (
    pricingMode === 'promo' &&
    plan.promoMonthlyUsd !== undefined &&
    plan.promoTermMonths !== undefined &&
    plan.promoTermMonths > 0
  ) {
    const promoMonths = Math.min(month, plan.promoTermMonths);
    const renewalMonths = Math.max(0, month - promoMonths);
    return round2(
      plan.setupFeeUsd +
        promoMonths * plan.promoMonthlyUsd +
        renewalMonths * plan.renewalMonthlyUsd,
    );
  }
  return round2(plan.setupFeeUsd + month * plan.monthlyUsd);
}

export function compareVpsVsBuyNew(
  model: ModelPreset,
  opts?: Mode3CostOptions,
): Mode3CostResult {
  const targetContext = Math.max(
    512,
    Math.min(model.maxContext, Math.round(opts?.targetContext ?? 16384)),
  );
  const minTokPerSec = Math.max(0.5, opts?.minTokPerSec ?? 15);
  const promptTokens = Math.max(
    1,
    Math.min(targetContext, Math.round(opts?.promptTokens ?? Math.min(2048, targetContext))),
  );
  const batchSize = Math.max(1, Math.round(opts?.batchSize ?? 1));
  const electricityUsdPerKwh = Math.max(0, opts?.electricityUsdPerKwh ?? 0.16);
  const dutyCycleFraction = clamp(opts?.dutyCycleFraction ?? 0.25, 0, 1);
  const includeElectricity = opts?.includeElectricity ?? true;
  const pricingMode: VpsPricingMode = opts?.pricingMode ?? 'standard';
  const amazonRegion: AmazonRegionId = opts?.amazonRegion ?? 'us';
  const speculativePreference: Mode2SpeculativePreference = opts?.speculativePreference ?? 'auto';
  const speculativeWorkload: SpeculativeWorkload = opts?.speculativeWorkload ?? 'code';
  const minQualityFloor: CostQualityFloor = opts?.minQualityFloor ?? '4bit';

  const resolvedOpts: ResolvedMode3Options = {
    targetContext,
    minTokPerSec,
    promptTokens,
    batchSize,
    electricityUsdPerKwh,
    dutyCycleFraction,
    includeElectricity,
    pricingMode,
    amazonRegion,
    speculativePreference,
    speculativeWorkload,
    minQualityFloor,
  };

  const activeSecondsPerMonth = HOURS_PER_MONTH * 3600 * Math.max(0.01, dutyCycleFraction);

  // 1. Evaluate every plan in VPS_CATALOG (strictly our 5 approved providers)
  const qualifyingVpsOptions: QualifyingVpsOption[] = [];
  for (const plan of VPS_CATALOG) {
    if (!APPROVED_VPS_PROVIDER_IDS.has(plan.providerId)) continue;

    const solve = solveOptimalRecipes(plan.rig, model, {
      targetContext,
      promptTokens,
      batchSize,
      minUsableTokPerSec: minTokPerSec,
      speculativePreference,
      speculativeWorkload,
      includeAllCandidates: true,
    });
    const winningRecipe = pickQualifyingRecipeForCost(
      solve,
      targetContext,
      minTokPerSec,
      minQualityFloor,
    );
    if (!winningRecipe) continue;

    const standardMonthlyUsd = computeVpsEffectiveMonthlyUsd(plan, 1);
    const hasPromo =
      plan.promoMonthlyUsd !== undefined &&
      plan.promoTermMonths !== undefined &&
      plan.promoTermMonths > 0;
    const effectiveMonthlyUsd =
      pricingMode === 'promo' && hasPromo
        ? computeVpsEffectiveMonthlyUsd(plan, plan.promoTermMonths!)
        : standardMonthlyUsd;

    const monthlyTokens = winningRecipe.simulation.batchedTokPerSec * activeSecondsPerMonth;
    const costPerMillionTokensApprox =
      monthlyTokens > 0 ? round3((effectiveMonthlyUsd / monthlyTokens) * 1_000_000) : null;

    qualifyingVpsOptions.push({
      plan,
      provider: getVpsProvider(plan.providerId),
      effectiveMonthlyUsd,
      standardMonthlyUsd,
      promoMonthlyUsd: plan.promoMonthlyUsd ?? null,
      promoTermMonths: plan.promoTermMonths ?? null,
      minTermMonths: plan.minTermMonths,
      isDedicatedCpu: plan.isDedicatedCpu,
      caveat: plan.caveat,
      providerUrl: getVpsPlanUrl(plan),
      winningRecipe,
      costPerMillionTokensApprox,
    });
  }

  qualifyingVpsOptions.sort((a, b) => {
    if (a.effectiveMonthlyUsd !== b.effectiveMonthlyUsd) {
      return a.effectiveMonthlyUsd - b.effectiveMonthlyUsd;
    }
    if (b.winningRecipe.simulation.estimatedTokPerSec !== a.winningRecipe.simulation.estimatedTokPerSec) {
      return b.winningRecipe.simulation.estimatedTokPerSec - a.winningRecipe.simulation.estimatedTokPerSec;
    }
    return Number(b.isDedicatedCpu) - Number(a.isDedicatedCpu);
  });

  // 2. Evaluate every build in RETAIL_HARDWARE_BUILDS (strictly isNewRetailAvailable === true)
  const qualifyingRetailOptions: QualifyingRetailOption[] = [];
  for (const build of RETAIL_HARDWARE_BUILDS) {
    const allGpusNewRetail = build.rig.gpus.every(
      (slot) => getGpuPreset(slot.gpuId).isNewRetailAvailable === true,
    );
    if (!allGpusNewRetail) continue;

    const solve = solveOptimalRecipes(build.rig, model, {
      targetContext,
      promptTokens,
      batchSize,
      minUsableTokPerSec: minTokPerSec,
      speculativePreference,
      speculativeWorkload,
      includeAllCandidates: true,
    });
    const winningRecipe = pickQualifyingRecipeForCost(
      solve,
      targetContext,
      minTokPerSec,
      minQualityFloor,
    );
    if (!winningRecipe) continue;

    const blendedWatts =
      dutyCycleFraction * build.loadWatts + (1 - dutyCycleFraction) * build.idleWatts;
    const monthlyElectricityUsd = includeElectricity
      ? round2(HOURS_PER_MONTH * (blendedWatts / 1000) * electricityUsdPerKwh)
      : 0;
    const tco24MonthUsd = round2(build.totalUpfrontUsd + 24 * monthlyElectricityUsd);
    const tco36MonthUsd = round2(build.totalUpfrontUsd + 36 * monthlyElectricityUsd);

    const monthlyTokens = winningRecipe.simulation.batchedTokPerSec * activeSecondsPerMonth;
    const amortizedMonthly24 = tco24MonthUsd / 24;
    const costPerMillionTokens24MoApprox =
      monthlyTokens > 0 ? round3((amortizedMonthly24 / monthlyTokens) * 1_000_000) : null;

    qualifyingRetailOptions.push({
      build,
      totalUpfrontUsd: build.totalUpfrontUsd,
      monthlyElectricityUsd,
      tco24MonthUsd,
      tco36MonthUsd,
      amazonUrl: getRetailBuildAmazonUrl(build, amazonRegion),
      winningRecipe,
      costPerMillionTokens24MoApprox,
    });
  }

  qualifyingRetailOptions.sort((a, b) => {
    if (a.totalUpfrontUsd !== b.totalUpfrontUsd) {
      return a.totalUpfrontUsd - b.totalUpfrontUsd;
    }
    if (a.tco24MonthUsd !== b.tco24MonthUsd) {
      return a.tco24MonthUsd - b.tco24MonthUsd;
    }
    return b.winningRecipe.simulation.estimatedTokPerSec - a.winningRecipe.simulation.estimatedTokPerSec;
  });

  // 3. Side-by-side winners, break-even math & 0..36 month TCO crossover series
  const bestVps = qualifyingVpsOptions[0] ?? null;

  let fastestVps: QualifyingVpsOption | null = null;
  if (qualifyingVpsOptions.length > 1) {
    const bySpeed = [...qualifyingVpsOptions].sort(
      (a, b) =>
        b.winningRecipe.simulation.estimatedTokPerSec -
        a.winningRecipe.simulation.estimatedTokPerSec,
    );
    fastestVps =
      bySpeed[0].plan.id !== bestVps?.plan.id ? bySpeed[0] : (qualifyingVpsOptions[1] ?? null);
  }

  let bestRetail: QualifyingRetailOption | null = null;
  if (qualifyingRetailOptions.length > 0) {
    const by24MoTco = [...qualifyingRetailOptions].sort((a, b) => {
      if (a.tco24MonthUsd !== b.tco24MonthUsd) return a.tco24MonthUsd - b.tco24MonthUsd;
      if (a.totalUpfrontUsd !== b.totalUpfrontUsd) return a.totalUpfrontUsd - b.totalUpfrontUsd;
      return b.winningRecipe.simulation.estimatedTokPerSec - a.winningRecipe.simulation.estimatedTokPerSec;
    });
    bestRetail = by24MoTco[0];
  }

  const breakEvenMonths =
    bestVps && bestRetail && bestVps.effectiveMonthlyUsd > bestRetail.monthlyElectricityUsd
      ? round1(
          bestRetail.totalUpfrontUsd /
            (bestVps.effectiveMonthlyUsd - bestRetail.monthlyElectricityUsd),
        )
      : null;

  const tcoCurve: TcoCurvePoint[] = [];
  if (bestVps && bestRetail) {
    for (let month = 0; month <= 36; month++) {
      const vpsCumulativeUsd = computeVpsCumulativeAtMonth(bestVps.plan, month, pricingMode);
      const retailCumulativeUsd = round2(
        bestRetail.totalUpfrontUsd + month * bestRetail.monthlyElectricityUsd,
      );
      tcoCurve.push({
        month,
        vpsCumulativeUsd,
        retailCumulativeUsd,
      });
    }
  }

  let verdictSummary: string;
  if (bestVps && bestRetail) {
    if (breakEvenMonths !== null) {
      verdictSummary = `Buying ${bestRetail.build.shortName} ($${bestRetail.totalUpfrontUsd.toLocaleString('en-US')} upfront + $${bestRetail.monthlyElectricityUsd.toFixed(2)}/mo power) breaks even in ${breakEvenMonths} months against renting ${bestVps.provider.shortName} ${bestVps.plan.planName} ($${bestVps.effectiveMonthlyUsd.toFixed(2)}/mo).`;
    } else {
      verdictSummary = `Renting ${bestVps.provider.shortName} ${bestVps.plan.planName} ($${bestVps.effectiveMonthlyUsd.toFixed(2)}/mo) stays cheaper than local electricity alone ($${bestRetail.monthlyElectricityUsd.toFixed(2)}/mo) on ${bestRetail.build.shortName}.`;
    }
  } else if (bestRetail) {
    verdictSummary = `No monthly VPS plan in the 5-provider catalog reached ${minTokPerSec} tok/s at ${formatContextLabel(targetContext)}; buying new hardware starts with ${bestRetail.build.shortName} at $${bestRetail.totalUpfrontUsd.toLocaleString('en-US')}.`;
  } else if (bestVps) {
    verdictSummary = `No single new-retail desktop build met ${minTokPerSec} tok/s at ${formatContextLabel(targetContext)}; monthly hosting starts with ${bestVps.provider.shortName} ${bestVps.plan.planName} at $${bestVps.effectiveMonthlyUsd.toFixed(2)}/mo.`;
  } else {
    verdictSummary = `Neither single-node monthly VPS plans nor new-retail desktop builds met ${minTokPerSec} tok/s for ${model.shortName} at ${formatContextLabel(targetContext)}; lower the target speed or context length to see qualifying options.`;
  }

  return {
    model,
    options: resolvedOpts,
    bestVps,
    fastestVps,
    bestRetail,
    breakEvenMonths,
    tcoCurve,
    qualifyingVpsOptions,
    qualifyingRetailOptions,
    verdictSummary,
  };
}

// Re-export key catalogs & types for ergonomic Mode 3 UI consumption
export {
  VPS_CATALOG,
  VPS_PROVIDERS,
  RETAIL_HARDWARE_BUILDS,
  type AmazonRegionId,
  type VpsProviderId,
  type VpsPlan,
  type VpsProviderMeta,
  type RetailHardwareBuild,
};
