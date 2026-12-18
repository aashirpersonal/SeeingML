// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

/** Dated USD rates enter here. Sum posted charges in cents, then expose USD. */
interface RentalRates {
  readonly monthlyUsd: number;
  readonly setupFeeUsd: number;
  readonly promoMonthlyUsd?: number;
  readonly promoTermMonths?: number;
  readonly renewalMonthlyUsd: number;
}

interface Purchase {
  readonly totalUpfrontUsd: number;
  readonly monthlyElectricityUsd: number;
}

export interface TcoCurvePoint {
  readonly month: number;
  readonly vpsCumulativeUsd: number;
  readonly retailCumulativeUsd: number;
  /** Positive means buying costs less. */
  readonly savingsFromBuyingUsd: number;
}

export interface CostCrossing {
  /** Exact linear interpolation for plotting. Round only the displayed month. */
  readonly month: number;
  readonly usd: number;
}

export const PROJECTION_MONTHS = 36;
export const HOURS_PER_MONTH = 730;
const cents = (usd: number) => Math.round(usd * 100);

interface RentalTerm {
  /** All charges in cents. */
  readonly setup: number;
  readonly firstRate: number;
  readonly laterRate: number;
  readonly prepaidMonths: number;
}

// Monthly equivalent: spread prepayment over its term. The setup fee occurs once.
function rentalCostAtMonth(term: RentalTerm, month: number): number {
  const discounted = Math.min(month, term.prepaidMonths);
  return (term.setup + discounted * term.firstRate + (month - discounted) * term.laterRate) / 100;
}

/** Lock the billing term once for this comparison, including earlier chart points. */
export function rentalSchedule(rates: RentalRates, allowPromo: boolean, horizonMonths: number) {
  if (!Number.isInteger(horizonMonths) || horizonMonths < 1) {
    throw new RangeError('Cost horizon must be a positive whole number of months.');
  }
  const term = rates.promoTermMonths ?? 0;
  const prepaidMonths =
    allowPromo && rates.promoMonthlyUsd !== undefined && term > 0 && term <= horizonMonths
      ? term
      : 0;
  const setup = cents(rates.setupFeeUsd);
  const firstRate = cents(
    prepaidMonths && rates.promoMonthlyUsd !== undefined ? rates.promoMonthlyUsd : rates.monthlyUsd,
  );
  const laterRate = prepaidMonths ? cents(rates.renewalMonthlyUsd) : firstRate;

  const billing = { setup, firstRate, laterRate, prepaidMonths };
  const horizonCostUsd = rentalCostAtMonth(billing, horizonMonths);
  return {
    billing,
    prepaidUsd: prepaidMonths ? (setup + prepaidMonths * firstRate) / 100 : null,
    horizonCostUsd,
    effectiveMonthlyUsd: Math.round(cents(horizonCostUsd) / horizonMonths) / 100,
  };
}

export function purchaseCostAtMonth(purchase: Purchase, month: number): number {
  return (cents(purchase.totalUpfrontUsd) + month * cents(purchase.monthlyElectricityUsd)) / 100;
}

/** Compare the same pair over the full chart, regardless of the horizon used to rank it. */
export function compareCostSchedules(rental: RentalTerm, purchase: Purchase) {
  const tcoCurve: TcoCurvePoint[] = [];
  let crossover: CostCrossing | null = null;
  for (let month = 0; month <= PROJECTION_MONTHS; month++) {
    const vpsCumulativeUsd = rentalCostAtMonth(rental, month);
    const retailCumulativeUsd = purchaseCostAtMonth(purchase, month);
    const difference = cents(vpsCumulativeUsd) - cents(retailCumulativeUsd);
    const previous = tcoCurve[month - 1];
    tcoCurve.push({
      month,
      vpsCumulativeUsd,
      retailCumulativeUsd,
      savingsFromBuyingUsd: difference / 100,
    });

    if (crossover) continue;
    if (difference === 0) {
      crossover = { month, usd: retailCumulativeUsd };
    } else if (previous && Math.sign(previous.savingsFromBuyingUsd) !== Math.sign(difference)) {
      const before = cents(previous.savingsFromBuyingUsd);
      const fraction = before / (before - difference);
      crossover = {
        month: previous.month + fraction,
        usd:
          previous.retailCumulativeUsd +
          fraction * (retailCumulativeUsd - previous.retailCumulativeUsd),
      };
    }
  }
  return { tcoCurve, crossover };
}
