// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Pure deterministic Mode 3 Cost Comparison & Rent-vs-Buy TCO Solver for the
// SeeingML LLM Simulation Lab.
// Isolated from rigSolver.ts so Rollup keeps vpsCatalog.ts strictly inside the
// lazy Mode3CostComparisonView chunk rather than hoisting it into LlmRigLab.
// Zero React or DOM imports so Node SSR, tests, and browser hydration stay identical.

import {
  compareCostSchedules,
  HOURS_PER_MONTH,
  PROJECTION_MONTHS,
  purchaseCostAtMonth,
  rentalSchedule,
  type CostCrossing,
  type TcoCurvePoint,
} from '../inference/costSchedule';
export type { TcoCurvePoint } from '../inference/costSchedule';
import {
  formatContextLabel,
  getGpuPreset,
  round1,
  round2,
  round3,
  type ModelPreset,
} from './llmVramEngine';
import type { LabMemoryPreference } from './labMemory';
import type { RigSimulationResult, SpeculativeWorkload } from './rigPhysicsEngine';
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
  readonly memoryPreference?: LabMemoryPreference;
  readonly targetContext?: number;
  readonly minTokPerSec?: number;
  readonly promptTokens?: number;
  readonly batchSize?: number;
  readonly electricityUsdPerKwh?: number;
  readonly dutyCycleFraction?: number;
  readonly includeElectricity?: boolean;
  readonly pricingMode?: VpsPricingMode;
  readonly horizonMonths?: number;
  readonly amazonRegion?: AmazonRegionId;
  readonly speculativePreference?: Mode2SpeculativePreference;
  readonly speculativeWorkload?: SpeculativeWorkload;
  readonly minQualityFloor?: CostQualityFloor;
}

export interface ResolvedMode3Options {
  readonly memoryPreference: LabMemoryPreference;
  readonly targetContext: number;
  readonly minTokPerSec: number;
  readonly promptTokens: number;
  readonly batchSize: number;
  readonly electricityUsdPerKwh: number;
  readonly dutyCycleFraction: number;
  readonly includeElectricity: boolean;
  readonly pricingMode: VpsPricingMode;
  readonly horizonMonths: number;
  readonly amazonRegion: AmazonRegionId;
  readonly speculativePreference: Mode2SpeculativePreference;
  readonly speculativeWorkload: SpeculativeWorkload;
  readonly minQualityFloor: CostQualityFloor;
}

type PricingKeys =
  | 'electricityUsdPerKwh'
  | 'dutyCycleFraction'
  | 'includeElectricity'
  | 'pricingMode'
  | 'amazonRegion'
  | 'horizonMonths';

interface CostCandidates {
  readonly model: ModelPreset;
  readonly workload: Omit<ResolvedMode3Options, PricingKeys>;
  readonly rentals: readonly { plan: VpsPlan; winningRecipe: OptimalRecipe }[];
  readonly purchases: readonly { build: RetailHardwareBuild; winningRecipe: OptimalRecipe }[];
}

export interface QualifyingVpsOption extends ReturnType<typeof rentalSchedule> {
  readonly plan: VpsPlan;
  readonly provider: VpsProviderMeta;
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
  readonly horizonCostUsd: number;
  readonly tco24MonthUsd: number;
  readonly tco36MonthUsd: number;
  readonly amazonUrl: string;
  readonly winningRecipe: OptimalRecipe;
  readonly costPerMillionTokens24MoApprox: number | null;
}

export interface Mode3CostResult {
  readonly model: ModelPreset;
  readonly options: ResolvedMode3Options;
  readonly bestVps: QualifyingVpsOption | null;
  readonly fastestVps: QualifyingVpsOption | null;
  readonly bestRetail: QualifyingRetailOption | null;
  readonly breakEvenMonths: number | null;
  readonly crossover: CostCrossing | null;
  readonly tcoCurve: readonly TcoCurvePoint[];
  readonly qualifyingVpsOptions: readonly QualifyingVpsOption[];
  readonly qualifyingRetailOptions: readonly QualifyingRetailOption[];
  readonly verdictSummary: string;
}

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
    qualifyingTop.sort((a, b) => b.simulation.estimatedTokPerSec - a.simulation.estimatedTokPerSec);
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

/** The expensive search depends on workload and hardware, never on prices. */
export function findCostCandidates(
  model: ModelPreset,
  opts?: Omit<Mode3CostOptions, PricingKeys>,
): CostCandidates {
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
  const speculativePreference: Mode2SpeculativePreference = opts?.speculativePreference ?? 'auto';
  const speculativeWorkload: SpeculativeWorkload = opts?.speculativeWorkload ?? 'code';
  const minQualityFloor: CostQualityFloor = opts?.minQualityFloor ?? '4bit';

  const memoryPreference = opts?.memoryPreference ?? 'ssd';
  const workload = {
    memoryPreference,
    targetContext,
    minTokPerSec,
    promptTokens,
    batchSize,
    speculativePreference,
    speculativeWorkload,
    minQualityFloor,
  };
  function qualify(rig: VpsPlan['rig']): OptimalRecipe | null {
    const solve = solveOptimalRecipes(rig, model, {
      memoryPreference,
      targetContext,
      promptTokens,
      batchSize,
      minUsableTokPerSec: minTokPerSec,
      speculativePreference,
      speculativeWorkload,
      includeAllCandidates: true,
    });
    return pickQualifyingRecipeForCost(solve, targetContext, minTokPerSec, minQualityFloor);
  }

  const rentals = VPS_CATALOG.flatMap((plan) => {
    if (!APPROVED_VPS_PROVIDER_IDS.has(plan.providerId)) return [];
    const winningRecipe = qualify(plan.rig);
    return winningRecipe ? [{ plan, winningRecipe }] : [];
  });
  const purchases = RETAIL_HARDWARE_BUILDS.flatMap((build) => {
    if (!build.rig.gpus.every((slot) => getGpuPreset(slot.gpuId).isNewRetailAvailable === true)) {
      return [];
    }
    const winningRecipe = qualify(build.rig);
    return winningRecipe ? [{ build, winningRecipe }] : [];
  });
  return { model, workload, rentals, purchases };
}

/** Reprice qualified recipes without running new simulations. */
export function priceCostCandidates(
  candidates: CostCandidates,
  opts?: Pick<Mode3CostOptions, PricingKeys>,
): Mode3CostResult {
  const { model, workload, rentals, purchases } = candidates;
  const { targetContext, minTokPerSec } = workload;
  const electricityUsdPerKwh = Math.max(0, opts?.electricityUsdPerKwh ?? 0.16);
  const dutyCycleFraction = clamp(opts?.dutyCycleFraction ?? 0.25, 0, 1);
  const includeElectricity = opts?.includeElectricity ?? true;
  const pricingMode: VpsPricingMode = opts?.pricingMode ?? 'standard';
  const amazonRegion: AmazonRegionId = opts?.amazonRegion ?? 'us';
  const horizonMonths = clamp(Math.round(opts?.horizonMonths ?? 24), 1, PROJECTION_MONTHS);
  const resolvedOpts: ResolvedMode3Options = {
    ...workload,
    electricityUsdPerKwh,
    dutyCycleFraction,
    includeElectricity,
    pricingMode,
    horizonMonths,
    amazonRegion,
  };
  const activeSecondsPerMonth = HOURS_PER_MONTH * 3600 * dutyCycleFraction;
  const qualifyingVpsOptions: QualifyingVpsOption[] = [];
  for (const { plan, winningRecipe } of rentals) {
    const schedule = rentalSchedule(plan, pricingMode === 'promo', horizonMonths);
    const monthlyTokens = winningRecipe.simulation.batchedTokPerSec * activeSecondsPerMonth;
    const costPerMillionTokensApprox =
      monthlyTokens > 0
        ? round3((schedule.horizonCostUsd / horizonMonths / monthlyTokens) * 1_000_000)
        : null;

    qualifyingVpsOptions.push({
      plan,
      provider: getVpsProvider(plan.providerId),
      ...schedule,
      standardMonthlyUsd: plan.monthlyUsd,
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
    if (a.horizonCostUsd !== b.horizonCostUsd) {
      return a.horizonCostUsd - b.horizonCostUsd;
    }
    if (
      b.winningRecipe.simulation.estimatedTokPerSec !==
      a.winningRecipe.simulation.estimatedTokPerSec
    ) {
      return (
        b.winningRecipe.simulation.estimatedTokPerSec -
        a.winningRecipe.simulation.estimatedTokPerSec
      );
    }
    return Number(b.isDedicatedCpu) - Number(a.isDedicatedCpu);
  });

  const qualifyingRetailOptions: QualifyingRetailOption[] = [];
  for (const { build, winningRecipe } of purchases) {
    const blendedWatts =
      dutyCycleFraction * build.loadWatts + (1 - dutyCycleFraction) * build.idleWatts;
    const monthlyElectricityUsd = includeElectricity
      ? round2(HOURS_PER_MONTH * (blendedWatts / 1000) * electricityUsdPerKwh)
      : 0;
    const purchase = { totalUpfrontUsd: build.totalUpfrontUsd, monthlyElectricityUsd };
    const tco24MonthUsd = purchaseCostAtMonth(purchase, 24);
    const tco36MonthUsd = purchaseCostAtMonth(purchase, 36);

    const monthlyTokens = winningRecipe.simulation.batchedTokPerSec * activeSecondsPerMonth;
    const amortizedMonthly24 = tco24MonthUsd / 24;
    const costPerMillionTokens24MoApprox =
      monthlyTokens > 0 ? round3((amortizedMonthly24 / monthlyTokens) * 1_000_000) : null;

    qualifyingRetailOptions.push({
      build,
      ...purchase,
      horizonCostUsd: purchaseCostAtMonth(purchase, horizonMonths),
      tco24MonthUsd,
      tco36MonthUsd,
      amazonUrl: getRetailBuildAmazonUrl(build, amazonRegion),
      winningRecipe,
      costPerMillionTokens24MoApprox,
    });
  }

  qualifyingRetailOptions.sort((a, b) => {
    if (a.horizonCostUsd !== b.horizonCostUsd) return a.horizonCostUsd - b.horizonCostUsd;
    if (a.totalUpfrontUsd !== b.totalUpfrontUsd) {
      return a.totalUpfrontUsd - b.totalUpfrontUsd;
    }
    return (
      b.winningRecipe.simulation.estimatedTokPerSec - a.winningRecipe.simulation.estimatedTokPerSec
    );
  });

  const bestVps = qualifyingVpsOptions[0] ?? null;
  const bestRetail = qualifyingRetailOptions[0] ?? null;
  const fastestVps = qualifyingVpsOptions.reduce<QualifyingVpsOption | null>((fastest, option) => {
    if (option === bestVps) return fastest;
    return !fastest ||
      option.winningRecipe.simulation.estimatedTokPerSec >
        fastest.winningRecipe.simulation.estimatedTokPerSec
      ? option
      : fastest;
  }, null);

  const { crossover, tcoCurve } =
    bestVps && bestRetail
      ? compareCostSchedules(bestVps.billing, bestRetail)
      : { crossover: null, tcoCurve: [] };
  const breakEvenMonths = crossover ? round1(crossover.month) : null;

  let verdictSummary: string;
  if (bestVps && bestRetail) {
    const savings = tcoCurve[horizonMonths].savingsFromBuyingUsd;
    const decision =
      savings === 0
        ? 'Renting and buying cost the same'
        : `${savings > 0 ? 'Buying' : 'Renting'} saves $${Math.abs(savings).toFixed(2)}`;
    const crossing =
      breakEvenMonths === null
        ? `No break-even through month ${PROJECTION_MONTHS}.`
        : `The costs break even at ${breakEvenMonths} months.`;
    verdictSummary = `${decision} over ${horizonMonths} months. Renting ${bestVps.provider.shortName} ${bestVps.plan.planName} costs $${bestVps.horizonCostUsd.toFixed(2)}. Buying ${bestRetail.build.shortName} costs $${bestRetail.horizonCostUsd.toFixed(2)}. ${crossing}`;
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
    crossover,
    tcoCurve,
    qualifyingVpsOptions,
    qualifyingRetailOptions,
    verdictSummary,
  };
}

/** Existing callers can still evaluate and price in a single operation. */
export function compareVpsVsBuyNew(model: ModelPreset, opts?: Mode3CostOptions): Mode3CostResult {
  return priceCostCandidates(findCostCandidates(model, opts), opts);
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
