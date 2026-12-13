// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Centralized affiliate & referral URL configuration for SeeingML LLM Simulation Lab.
// Clean non-affiliate URLs ship by default; drop approved regional tags or referral links
// in this single module to activate monetization without touching component or solver logic.

export type AmazonRegionId = 'us' | 'uk' | 'de' | 'ca';

export interface AmazonRegionSpec {
  readonly id: AmazonRegionId;
  readonly label: string;
  readonly domain: string;
  readonly currencySymbol: string;
  readonly usdToLocalApprox: number;
}

export const AMAZON_REGIONS: readonly AmazonRegionSpec[] = [
  { id: 'us', label: 'US', domain: 'www.amazon.com', currencySymbol: '$', usdToLocalApprox: 1.0 },
  { id: 'uk', label: 'UK', domain: 'www.amazon.co.uk', currencySymbol: '£', usdToLocalApprox: 0.79 },
  { id: 'de', label: 'EU (DE)', domain: 'www.amazon.de', currencySymbol: '€', usdToLocalApprox: 0.92 },
  { id: 'ca', label: 'CA', domain: 'www.amazon.ca', currencySymbol: 'CA$', usdToLocalApprox: 1.38 },
] as const;

// Leave empty strings for clean non-affiliate search URLs.
export const AMAZON_ASSOCIATE_TAGS: Readonly<Record<AmazonRegionId, string>> = {
  us: '',
  uk: '',
  de: '',
  ca: '',
};

export type VpsProviderId =
  | 'databasemart'
  | 'contabo'
  | 'hostinger'
  | 'cherryservers'
  | 'alphavps';

// Official clean landing URLs by default; replace any value with an approved partner referral URL.
export const VPS_AFFILIATE_URLS: Readonly<Record<VpsProviderId, string>> = {
  databasemart: 'https://www.databasemart.com/gpu-server',
  contabo: 'https://contabo.com/en/vps/',
  hostinger: 'https://www.hostinger.com/vps-hosting',
  cherryservers: 'https://www.cherryservers.com/gpu-servers',
  alphavps: 'https://alphavps.com/high-ram-vps.html',
};

export function buildAmazonSearchUrl(query: string, region: AmazonRegionId = 'us'): string {
  const regionSpec = AMAZON_REGIONS.find((r) => r.id === region) ?? AMAZON_REGIONS[0];
  const params = new URLSearchParams({ k: query.trim() });
  const tag = AMAZON_ASSOCIATE_TAGS[regionSpec.id].trim();
  if (tag) {
    params.set('tag', tag);
  }
  return `https://${regionSpec.domain}/s?${params.toString()}`;
}

export function getVpsProviderUrl(providerId: VpsProviderId, fallbackUrl?: string): string {
  const configured = VPS_AFFILIATE_URLS[providerId]?.trim();
  return configured || fallbackUrl || 'https://seeingml.com/tools/llm-rig-lab/';
}

export function hasActiveAffiliateConfig(): boolean {
  const hasAmazonTag = Object.values(AMAZON_ASSOCIATE_TAGS).some((t) => t.trim().length > 0);
  return hasAmazonTag;
}
