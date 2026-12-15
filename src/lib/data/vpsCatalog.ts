// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Audited catalog of live-verified monthly VPS/dedicated server plans across
// the 5 approved providers plus new-retail hardware builds for TCO & Rent-vs-Buy
// comparisons in the SeeingML LLM Simulation Lab.
// Pure deterministic TypeScript module (zero React/DOM imports, zero build-order
// dependency on rigPhysicsEngine.ts).

import {
  buildAmazonSearchUrl,
  getVpsProviderUrl,
  type AmazonRegionId,
  type VpsProviderId,
} from './affiliateConfig';
import type {
  CpuFamilyId,
  HostLinkId,
  LabStorageTierId,
  NumaModeId,
  OsEnvId,
  RamGenId,
} from './hardwareCatalog';
import type { ClusterInterconnectId } from '../utils/llmVramEngine';

// Structurally identical to RigGpuSlot / RigCpuOverrides / RigSpec in rigPhysicsEngine.ts
// so plans and retail builds plug directly into simulateRigRun without circular imports.

export interface CatalogRigGpuSlot {
  readonly gpuId: string;
  readonly linkType?: HostLinkId;
  readonly isDisplayPrimary?: boolean;
  readonly customVramGB?: number;
  readonly customBandwidthGBs?: number;
}

export interface CatalogRigCpuOverrides {
  readonly ramGen?: RamGenId;
  readonly channels?: number;
  readonly sockets?: number;
  readonly numaMode?: NumaModeId;
  readonly hostPcieGen?: 3 | 4 | 5;
  readonly customRamBwGBs?: number;
  readonly vcpuShareDerating?: number;
}

export interface CatalogRigSpec {
  readonly label?: string;
  readonly osEnv: OsEnvId;
  readonly cpuFamilyId: CpuFamilyId;
  readonly cpuOverrides?: CatalogRigCpuOverrides;
  readonly hostRamGB: number;
  readonly storageTier: LabStorageTierId;
  readonly gpus: readonly CatalogRigGpuSlot[];
  readonly clusterInterconnect?: ClusterInterconnectId;
  readonly unifiedOverride?: boolean;
  readonly electricityUsdPerKwh?: number;
}

export type VpsPlanTier =
  | 'cpu_vps'
  | 'dedicated_vds'
  | 'bare_metal_cpu'
  | 'gpu_vps'
  | 'gpu_dedicated';

export interface VpsProviderMeta {
  readonly id: VpsProviderId;
  readonly name: string;
  readonly shortName: string;
  readonly websiteUrl: string;
  readonly billingModel: string;
  readonly regionsSummary: string;
  readonly highlights: readonly string[];
  readonly caveatSummary: string;
}

export interface VpsPlan {
  readonly id: string;
  readonly providerId: VpsProviderId;
  readonly planName: string;
  readonly tier: VpsPlanTier;
  /** Standard 1-month or non-promo baseline monthly rate in USD. */
  readonly monthlyUsd: number;
  /** Optional discounted monthly-equivalent rate on a multi-month/annual term. */
  readonly promoMonthlyUsd?: number;
  /** Commitment length in months required to receive promoMonthlyUsd. */
  readonly promoTermMonths?: number;
  /** Monthly renewal rate in USD after any initial promo term ends. */
  readonly renewalMonthlyUsd: number;
  readonly setupFeeUsd: number;
  readonly minTermMonths: number;
  readonly vcpuCount: number;
  readonly isDedicatedCpu: boolean;
  readonly vcpuShareDerating: number;
  readonly ramGB: number;
  readonly storageGB: number;
  readonly storageLabel: string;
  readonly regions: readonly string[];
  readonly stockNote?: string;
  readonly caveat: string;
  readonly verifiedDate: string;
  readonly sourceUrl: string;
  readonly rig: CatalogRigSpec;
}

export type RetailBuildCategory =
  | 'budget_gpu'
  | 'midrange_gpu'
  | 'enthusiast_gpu'
  | 'workstation_gpu'
  | 'apple_unified'
  | 'unified_ai_desktop'
  | 'cpu_ddr5';

export interface RetailHardwareBuild {
  readonly id: string;
  readonly name: string;
  readonly shortName: string;
  readonly category: RetailBuildCategory;
  readonly baseSystemUsd: number;
  readonly gpuRetailUsd: number;
  readonly totalUpfrontUsd: number;
  readonly idleWatts: number;
  readonly loadWatts: number;
  readonly amazonSearchQuery: string;
  readonly amazonUrlForRegion: (region?: AmazonRegionId) => string;
  readonly rig: CatalogRigSpec;
  readonly highlights: readonly string[];
}

// =============================================================================
// 1. FIVE APPROVED MONTHLY VPS & BARE-METAL PROVIDERS
// =============================================================================

export const VPS_PROVIDERS: readonly VpsProviderMeta[] = [
  {
    id: 'databasemart',
    name: 'Database Mart (GPU Mart)',
    shortName: 'Database Mart',
    websiteUrl: getVpsProviderUrl('databasemart'),
    billingModel: 'Flat monthly (1, 3, 12, or 24-month terms; no per-hour meter spikes)',
    regionsSummary: 'US (Dallas, Kansas City, Denver)',
    highlights: [
      'Predictable flat monthly billing on RTX A4000 through RTX 5090, RTX PRO 6000 96 GB, A100, and H100',
      'Dedicated GPU servers include 64 GB to 256 GB host RAM and unmetered bandwidth',
      'Root Linux and Windows Server images with dedicated IPv4 and GPU passthrough',
    ],
    caveatSummary:
      'Budget and mid-tier dedicated chassis often pair modern GPUs with legacy Xeon E5 (DDR3/DDR4, PCIe 3.0) hosts, capping host RAM spill DMA.',
  },
  {
    id: 'contabo',
    name: 'Contabo',
    shortName: 'Contabo',
    websiteUrl: getVpsProviderUrl('contabo'),
    billingModel: 'Monthly or 12/24-month discounted terms ($0 setup fee on core VPS/VDS)',
    regionsSummary: 'EU (Germany), UK, US (East/Central/West), Singapore, Japan, Australia',
    highlights: [
      'Industry-leading RAM per dollar on Cloud VPS (up to 96 GB RAM under $60/mo)',
      'Cloud VDS line offers 100% dedicated AMD EPYC cores and dedicated NVMe',
      'Flat unmetered bandwidth tiers from 200 Mbps up to 1 Gbps',
    ],
    caveatSummary:
      'Shared Cloud VPS plans experience noisy-neighbor CPU contention under sustained 100% LLM decode; non-EU regions add a small regional surcharge.',
  },
  {
    id: 'hostinger',
    name: 'Hostinger',
    shortName: 'Hostinger',
    websiteUrl: getVpsProviderUrl('hostinger'),
    billingModel: '24-month upfront promotional billing with higher standard renewal rates',
    regionsSummary: 'US, EU (Lithuania, Netherlands, France, Germany), UK, India, Brazil, Malaysia',
    highlights: [
      'Clean NVMe KVM stack on AMD EPYC hosts with 1 Gbps ports and 8 TB to 32 TB monthly traffic',
      'Fast 1-click OS templates, built-in firewall, public API, and free weekly backups',
      'Low introductory 24-month upfront pricing for always-on small model endpoints',
    ],
    caveatSummary:
      'Headline rates require paying 24 months upfront and jump sharply at renewal (up to 2x); shared vCPUs cap sustained CPU inference throughput.',
  },
  {
    id: 'cherryservers',
    name: 'Cherry Servers',
    shortName: 'Cherry Servers',
    websiteUrl: getVpsProviderUrl('cherryservers'),
    billingModel: 'Flexible hourly or fixed monthly/annual bare-metal contracts (no oversubscription)',
    regionsSummary: 'EU (Lithuania, Netherlands, Germany, Sweden), US (Chicago, Ashburn), Singapore',
    highlights: [
      'True single-tenant bare-metal AMD EPYC Genoa/Milan servers with real 8-channel and 12-channel DDR4/DDR5 RAM bandwidth',
      'Scales up to 768 GB to 1.15 TB ECC DDR5 RAM for massive MoE models in pure host memory',
      '100 TB monthly free egress on 10 Gbps uplinks plus dedicated NVIDIA A100 80 GB bare metal',
    ],
    caveatSummary:
      'High-end GPU inventory (A100 80 GB, L40S, H100) fluctuates by region and frequently requires checking live stock or requesting a custom quote.',
  },
  {
    id: 'alphavps',
    name: 'AlphaVPS',
    shortName: 'AlphaVPS',
    websiteUrl: getVpsProviderUrl('alphavps'),
    billingModel: 'Flat non-inflating monthly billing (EUR base excl. VAT; ~15% annual discount)',
    regionsSummary: 'EU (Sofia, Nuremberg, London), US (Los Angeles, New York)',
    highlights: [
      'Transparent flat renewal pricing with zero renewal shock',
      'Enterprise NVMe RAID-10, ECC DDR4/DDR5 memory, and 10 Gbps network ports',
      'Choice of multi-threaded AMD EPYC KVM plans or high-clock Ryzen 9 DDR5 instances',
    ],
    caveatSummary:
      'Prices are natively billed in EUR (excl. VAT), so USD totals shift modestly with exchange rates; VPS lines use fair-share vCPUs rather than bare metal.',
  },
] as const;

// =============================================================================
// 2. LIVE-VERIFIED MONTHLY VPS & BARE-METAL CATALOG (29 PLANS, 5 PROVIDERS)
// =============================================================================

const VERIFIED_DATE = '2026-12-10';

export const VPS_CATALOG: readonly VpsPlan[] = [
  // ---------------------------------------------------------------------------
  // Database Mart (GPU Mart) - 11 GPU VPS & Dedicated GPU Server Plans
  // ---------------------------------------------------------------------------
  {
    id: 'dbm-gpu-vps-a4000',
    providerId: 'databasemart',
    planName: 'GPU VPS Pro (RTX A4000 16 GB)',
    tier: 'gpu_vps',
    monthlyUsd: 149,
    promoMonthlyUsd: 89.4,
    promoTermMonths: 24,
    renewalMonthlyUsd: 149,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 24,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.65,
    ramGB: 28,
    storageGB: 320,
    storageLabel: '320 GB Enterprise SSD',
    regions: ['US-Dallas', 'US-Kansas City', 'US-Denver'],
    caveat:
      'Promotional $89.40/mo rate requires a long-term prepaid cycle and renews at $149/mo. Shared Xeon E5 host vCPUs and 28 GB host RAM restrict heavy MoE CPU offload; best for models fitting inside 16 GB ECC VRAM.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.databasemart.com/gpu-server',
    rig: {
      label: 'Database Mart GPU VPS (RTX A4000 16 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 4,
        sockets: 1,
        hostPcieGen: 3,
        vcpuShareDerating: 0.65,
      },
      hostRamGB: 28,
      storageTier: 'nvme3',
      gpus: [{ gpuId: 'rtx-a4000-16', linkType: 'pcie3_x16' }],
    },
  },
  {
    id: 'dbm-ded-rtx4060',
    providerId: 'databasemart',
    planName: 'Basic Dedicated GPU Server (RTX 4060 8 GB)',
    tier: 'gpu_dedicated',
    monthlyUsd: 149,
    renewalMonthlyUsd: 149,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 8,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 64,
    storageGB: 1080,
    storageLabel: '120 GB SSD + 960 GB SSD',
    regions: ['US-Dallas', 'US-Kansas City', 'US-Denver'],
    caveat:
      'Pairs an Ada RTX 4060 (physical PCIe x8 card) with an older 8-core Xeon E5-2690 host, clamping host DMA to PCIe 3.0 x8 (~6.5 GB/s). 64 GB host RAM helps small MoE spill, but 8 GB VRAM constrains dense models.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.databasemart.com/gpu-server',
    rig: {
      label: 'Database Mart Dedicated RTX 4060 8 GB',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 4,
        sockets: 1,
        hostPcieGen: 3,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 64,
      storageTier: 'sata',
      gpus: [{ gpuId: 'rtx-4060-8', linkType: 'pcie3_x8' }],
    },
  },
  {
    id: 'dbm-ded-a5000',
    providerId: 'databasemart',
    planName: 'Advanced Dedicated GPU Server (RTX A5000 24 GB)',
    tier: 'gpu_dedicated',
    monthlyUsd: 349,
    promoMonthlyUsd: 269,
    promoTermMonths: 12,
    renewalMonthlyUsd: 349,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 24,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 128,
    storageGB: 2240,
    storageLabel: '240 GB SSD + 2 TB SSD',
    regions: ['US-Dallas', 'US-Kansas City', 'US-Denver'],
    caveat:
      'Full 24 GB ECC VRAM runs at 768 GB/s for in-VRAM 24B-32B Q4 models, but the dual Xeon E5-2697 v2 host uses legacy DDR3 ECC RAM and PCIe 3.0, slowing CPU spill and lacking AVX-512.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.gpu-mart.com/dedicated-gpu-server',
    rig: {
      label: 'Database Mart Dedicated RTX A5000 24 GB',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr3',
        channels: 4,
        sockets: 2,
        numaMode: 'numa_aware',
        hostPcieGen: 3,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 128,
      storageTier: 'sata',
      gpus: [{ gpuId: 'rtx-a5000-24', linkType: 'pcie3_x16' }],
    },
  },
  {
    id: 'dbm-ded-rtx4090',
    providerId: 'databasemart',
    planName: 'Enterprise Dedicated GPU Server (RTX 4090 24 GB)',
    tier: 'gpu_dedicated',
    monthlyUsd: 549,
    promoMonthlyUsd: 409,
    promoTermMonths: 12,
    renewalMonthlyUsd: 549,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 36,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 256,
    storageGB: 2240,
    storageLabel: '240 GB SSD + 2 TB NVMe + 8 TB SATA',
    regions: ['US-Dallas', 'US-Kansas City', 'US-Denver'],
    caveat:
      'Generous 256 GB dedicated DDR4 ECC RAM supports large MoE offload, but dual Xeon E5-2697 v4 caps the RTX 4090 link to PCIe 3.0 x16 (~12.8 GB/s DMA) and lacks AVX-512.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.gpu-mart.com/dedicated-gpu-server',
    rig: {
      label: 'Database Mart Dedicated RTX 4090 24 GB',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 4,
        sockets: 2,
        numaMode: 'numa_aware',
        hostPcieGen: 3,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 256,
      storageTier: 'nvme3',
      gpus: [{ gpuId: 'rtx-4090-24', linkType: 'pcie3_x16' }],
    },
  },
  {
    id: 'dbm-gpu-vps-rtx5090',
    providerId: 'databasemart',
    planName: 'GPU VPS Blackwell (RTX 5090 32 GB)',
    tier: 'gpu_vps',
    monthlyUsd: 539,
    promoMonthlyUsd: 419,
    promoTermMonths: 12,
    renewalMonthlyUsd: 539,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 32,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.65,
    ramGB: 84,
    storageGB: 400,
    storageLabel: '400 GB NVMe SSD',
    regions: ['US-Dallas', 'US-Kansas City', 'US-Denver'],
    stockNote: 'High-demand Blackwell SKU; check live US datacenter inventory before ordering.',
    caveat:
      'Dedicated RTX 5090 passthrough (1,792 GB/s GDDR7 + native NVFP4) on a virtualized host with 32 shared vCPUs and 84 GB RAM. Spill DMA runs over PCIe 4.0 x16 rather than Gen 5.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.gpu-mart.com/rtx-5090-gpu-server',
    rig: {
      label: 'Database Mart GPU VPS (RTX 5090 32 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.65,
      },
      hostRamGB: 84,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie4_x16' }],
    },
  },
  {
    id: 'dbm-ded-rtx5090',
    providerId: 'databasemart',
    planName: 'Enterprise Dedicated GPU Server (RTX 5090 32 GB)',
    tier: 'gpu_dedicated',
    monthlyUsd: 599,
    renewalMonthlyUsd: 599,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 36,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 256,
    storageGB: 2240,
    storageLabel: '240 GB SSD + 2 TB NVMe + 8 TB SATA',
    regions: ['US-Dallas', 'US-Kansas City', 'US-Denver'],
    stockNote: 'Limited bare-metal Blackwell stock; verify deployment lead time at checkout.',
    caveat:
      'Strong $599/mo value combining 32 GB Blackwell GDDR7 with 256 GB dedicated ECC RAM, but dual Xeon E5-2697 v4 limits the GPU slot to PCIe 3.0 x16 (~12.8 GB/s) during cold MoE streaming.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.gpu-mart.com/rtx-5090-gpu-server',
    rig: {
      label: 'Database Mart Dedicated RTX 5090 32 GB',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 4,
        sockets: 2,
        numaMode: 'numa_aware',
        hostPcieGen: 3,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 256,
      storageTier: 'nvme3',
      gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie3_x16' }],
    },
  },
  {
    id: 'dbm-ded-2x-rtx5090',
    providerId: 'databasemart',
    planName: 'Enterprise Dedicated 2x RTX 5090 (64 GB Total)',
    tier: 'gpu_dedicated',
    monthlyUsd: 1099,
    renewalMonthlyUsd: 1099,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 36,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 256,
    storageGB: 2240,
    storageLabel: '240 GB SSD + 2 TB NVMe + 8 TB SATA',
    regions: ['US-Dallas', 'US-Kansas City', 'US-Denver'],
    stockNote: 'Dual-GPU Blackwell allocation; confirm availability before migrating workloads.',
    caveat:
      '64 GB combined GDDR7 runs 70B Q4 or 120B NVFP4 fully in VRAM without NVLink, using PCIe peer transfers on a dual Xeon E5 v4 chassis (PCIe 3.0 x16 per card).',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.gpu-mart.com/rtx-5090-gpu-server',
    rig: {
      label: 'Database Mart Dedicated 2x RTX 5090 (64 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 4,
        sockets: 2,
        numaMode: 'numa_aware',
        hostPcieGen: 3,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 256,
      storageTier: 'nvme3',
      gpus: [
        { gpuId: 'rtx-5090-32', linkType: 'pcie3_x16' },
        { gpuId: 'rtx-5090-32', linkType: 'pcie3_x16' },
      ],
    },
  },
  {
    id: 'dbm-gpu-vps-rtx-pro-6000',
    providerId: 'databasemart',
    planName: 'GPU VPS Blackwell Workstation (RTX PRO 6000 96 GB)',
    tier: 'gpu_vps',
    monthlyUsd: 749,
    promoMonthlyUsd: 649,
    promoTermMonths: 12,
    renewalMonthlyUsd: 749,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 32,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.65,
    ramGB: 84,
    storageGB: 400,
    storageLabel: '400 GB NVMe SSD',
    regions: ['US-Dallas', 'US-Kansas City'],
    stockNote: 'Limited RTX PRO 6000 Blackwell Server Edition stock; confirm live availability.',
    caveat:
      'Single-card 96 GB GDDR7 ECC (1,792 GB/s, NVFP4) fits 70B Q8 or 120B+ NVFP4 models entirely inside VRAM, but 84 GB host RAM is smaller than VRAM (keep model weights inside GPU memory).',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.gpu-mart.com/rtx-pro-6000-gpu-server',
    rig: {
      label: 'Database Mart GPU VPS (RTX PRO 6000 96 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 8,
        sockets: 1,
        hostPcieGen: 5,
        vcpuShareDerating: 0.65,
      },
      hostRamGB: 84,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-pro-6000-96', linkType: 'pcie5_x16' }],
    },
  },
  {
    id: 'dbm-ded-a100-40',
    providerId: 'databasemart',
    planName: 'Enterprise Dedicated GPU Server (A100 40 GB)',
    tier: 'gpu_dedicated',
    monthlyUsd: 799,
    promoMonthlyUsd: 639,
    promoTermMonths: 12,
    renewalMonthlyUsd: 799,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 36,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 256,
    storageGB: 2240,
    storageLabel: '240 GB SSD + 2 TB NVMe + 8 TB SATA',
    regions: ['US-Dallas', 'US-Kansas City', 'US-Denver'],
    caveat:
      'Fast 1,555 GB/s HBM2 bandwidth with 256 GB host RAM, but Ampere lacks native FP8/NVFP4 tensor cores and the dual Xeon E5-2697 v4 host caps PCIe DMA to Gen 3 x16.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.databasemart.com/gpu-server',
    rig: {
      label: 'Database Mart Dedicated A100 40 GB',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 4,
        sockets: 2,
        numaMode: 'numa_aware',
        hostPcieGen: 3,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 256,
      storageTier: 'nvme3',
      gpus: [{ gpuId: 'a100-40', linkType: 'pcie3_x16' }],
    },
  },
  {
    id: 'dbm-ded-a100-80',
    providerId: 'databasemart',
    planName: 'Enterprise Dedicated GPU Server (A100 80 GB)',
    tier: 'gpu_dedicated',
    monthlyUsd: 1699,
    promoMonthlyUsd: 1559,
    promoTermMonths: 12,
    renewalMonthlyUsd: 1699,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 36,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 256,
    storageGB: 2240,
    storageLabel: '240 GB SSD + 2 TB NVMe + 8 TB SATA',
    regions: ['US-Dallas', 'US-Kansas City'],
    caveat:
      '80 GB HBM2e (1,935 GB/s) handles 70B Q4/Q8 and fine-tuning cleanly in a single card, though Ampere lacks native FP8/NVFP4 and the Xeon E5 v4 chassis caps host transfers at PCIe 3.0 x16.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.gpu-mart.com/a100-gpu-server',
    rig: {
      label: 'Database Mart Dedicated A100 80 GB',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 4,
        sockets: 2,
        numaMode: 'numa_aware',
        hostPcieGen: 3,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 256,
      storageTier: 'nvme3',
      gpus: [{ gpuId: 'a100-80-pcie', linkType: 'pcie3_x16' }],
    },
  },
  {
    id: 'dbm-ded-h100-80',
    providerId: 'databasemart',
    planName: 'Enterprise Dedicated GPU Server (H100 80 GB)',
    tier: 'gpu_dedicated',
    monthlyUsd: 2599,
    promoMonthlyUsd: 2099,
    promoTermMonths: 12,
    renewalMonthlyUsd: 2599,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 36,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 256,
    storageGB: 2240,
    storageLabel: '240 GB SSD + 2 TB NVMe + 8 TB SATA',
    regions: ['US-Dallas', 'US-Kansas City'],
    stockNote: 'Enterprise datacenter SKU; verify provisioning time and datacenter stock.',
    caveat:
      'Native Hopper FP8 Transformer Engine inside 80 GB HBM, paired on this budget bare-metal tier with a dual Xeon E5-2697 v4 PCIe 3.0 chassis (keep active inference workloads inside 80 GB VRAM).',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.databasemart.com/gpu-server',
    rig: {
      label: 'Database Mart Dedicated H100 80 GB',
      osEnv: 'linux_headless',
      cpuFamilyId: 'older_pc',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 4,
        sockets: 2,
        numaMode: 'numa_aware',
        hostPcieGen: 3,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 256,
      storageTier: 'nvme3',
      gpus: [{ gpuId: 'h100-80-pcie', linkType: 'pcie3_x16' }],
    },
  },

  // ---------------------------------------------------------------------------
  // Contabo - 4 Shared Cloud VPS + 2 Dedicated Cloud VDS Plans
  // ---------------------------------------------------------------------------
  {
    id: 'contabo-vps-20',
    providerId: 'contabo',
    planName: 'Cloud VPS 20 (12 GB RAM)',
    tier: 'cpu_vps',
    monthlyUsd: 7.95,
    renewalMonthlyUsd: 7.95,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 6,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.45,
    ramGB: 12,
    storageGB: 100,
    storageLabel: '100 GB NVMe (or 200 GB SSD)',
    regions: ['EU-Germany', 'UK', 'US-East', 'US-Central', 'US-West', 'Singapore'],
    caveat:
      'Heavily oversubscribed shared AMD EPYC vCPUs (modeled at 0.45 derating); practical only for small 3B-8B Q4 models at low request rates. Non-EU regions carry a small location surcharge.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://contabo.com/en-us/vps/',
    rig: {
      label: 'Contabo Cloud VPS 20 (6 vCPU / 12 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.45,
      },
      hostRamGB: 12,
      storageTier: 'nvme3',
      gpus: [],
    },
  },
  {
    id: 'contabo-vps-30',
    providerId: 'contabo',
    planName: 'Cloud VPS 30 (24 GB RAM)',
    tier: 'cpu_vps',
    monthlyUsd: 14.95,
    renewalMonthlyUsd: 14.95,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 8,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.48,
    ramGB: 24,
    storageGB: 200,
    storageLabel: '200 GB NVMe (or 400 GB SSD)',
    regions: ['EU-Germany', 'UK', 'US-East', 'US-Central', 'US-West', 'Singapore'],
    caveat:
      'Shared AMD EPYC vCPUs throttle under sustained 100% CPU inference (modeled at 0.48 derating). EU base pricing with $0 setup fee; US and Asia regions add a modest monthly surcharge.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://contabo.com/en-us/vps/',
    rig: {
      label: 'Contabo Cloud VPS 30 (8 vCPU / 24 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.48,
      },
      hostRamGB: 24,
      storageTier: 'nvme3',
      gpus: [],
    },
  },
  {
    id: 'contabo-vps-40',
    providerId: 'contabo',
    planName: 'Cloud VPS 40 (48 GB RAM)',
    tier: 'cpu_vps',
    monthlyUsd: 26.95,
    renewalMonthlyUsd: 26.95,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 12,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.5,
    ramGB: 48,
    storageGB: 250,
    storageLabel: '250 GB NVMe (or 500 GB SSD)',
    regions: ['EU-Germany', 'UK', 'US-East', 'US-Central', 'US-West', 'Singapore'],
    caveat:
      'High RAM capacity per dollar for 30B-70B Q4 or sparse MoE experiments, but shared AMD EPYC vCPUs (0.50 derating) limit sustained memory bandwidth compared to dedicated VDS nodes.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://contabo.com/en-us/vps/',
    rig: {
      label: 'Contabo Cloud VPS 40 (12 vCPU / 48 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.5,
      },
      hostRamGB: 48,
      storageTier: 'nvme3',
      gpus: [],
    },
  },
  {
    id: 'contabo-vps-60',
    providerId: 'contabo',
    planName: 'Cloud VPS 60 (96 GB RAM)',
    tier: 'cpu_vps',
    monthlyUsd: 59,
    promoMonthlyUsd: 49,
    promoTermMonths: 12,
    renewalMonthlyUsd: 59,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 18,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.52,
    ramGB: 96,
    storageGB: 350,
    storageLabel: '350 GB NVMe (or 700 GB SSD)',
    regions: ['EU-Germany', 'UK', 'US-East', 'US-Central', 'US-West', 'Singapore'],
    caveat:
      'Lowest monthly entry point for 96 GB RAM (loads 70B dense or 120B MoE models), but shared EPYC 7282 vCPUs (0.52 derating) and DDR4 keep token generation modest. Non-EU regions add a regional fee.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://contabo.com/en-us/vps/',
    rig: {
      label: 'Contabo Cloud VPS 60 (18 vCPU / 96 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.52,
      },
      hostRamGB: 96,
      storageTier: 'nvme3',
      gpus: [],
    },
  },
  {
    id: 'contabo-vds-l',
    providerId: 'contabo',
    planName: 'Cloud VDS L (12 Dedicated EPYC Cores, 48 GB)',
    tier: 'dedicated_vds',
    monthlyUsd: 106.22,
    promoMonthlyUsd: 92,
    promoTermMonths: 24,
    renewalMonthlyUsd: 106.22,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 12,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 48,
    storageGB: 360,
    storageLabel: '360 GB Dedicated NVMe',
    regions: ['EU-Germany', 'US-East', 'US-Central', 'US-West', 'Singapore'],
    caveat:
      '100% dedicated AMD EPYC 7282 cores and RAM eliminate noisy-neighbor jitter (1.0 derating), though Zen 2 DDR4 lacks AVX-512 and sits below DDR5 Genoa memory bandwidth. $92/mo requires a 24-month commitment.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://contabo.com/en-us/vds/',
    rig: {
      label: 'Contabo Cloud VDS L (12 Dedicated Cores / 48 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 48,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'contabo-vds-xxl',
    providerId: 'contabo',
    planName: 'Cloud VDS XXL (24 Dedicated EPYC Cores, 96 GB)',
    tier: 'dedicated_vds',
    monthlyUsd: 209.11,
    promoMonthlyUsd: 181.6,
    promoTermMonths: 24,
    renewalMonthlyUsd: 209.11,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 24,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 96,
    storageGB: 720,
    storageLabel: '720 GB Dedicated NVMe',
    regions: ['EU-Germany', 'US-East', 'US-Central', 'US-West', 'Singapore'],
    caveat:
      '24 dedicated physical AMD EPYC 7282 cores and 96 GB RAM with $0 setup fee give predictable CPU-only MoE throughput, though Zen 2 DDR4 lacks AVX-512. Promo $181.60/mo requires a 24-month term.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://contabo.com/en-us/vds/',
    rig: {
      label: 'Contabo Cloud VDS XXL (24 Dedicated Cores / 96 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 96,
      storageTier: 'nvme4',
      gpus: [],
    },
  },

  // ---------------------------------------------------------------------------
  // Hostinger - 3 KVM NVMe VPS Plans (Promo 24-mo vs Standard Renewal)
  // ---------------------------------------------------------------------------
  {
    id: 'hostinger-kvm2',
    providerId: 'hostinger',
    planName: 'KVM 2 (8 GB RAM, 100 GB NVMe)',
    tier: 'cpu_vps',
    monthlyUsd: 14.99,
    promoMonthlyUsd: 8.79,
    promoTermMonths: 24,
    renewalMonthlyUsd: 14.99,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 2,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.5,
    ramGB: 8,
    storageGB: 100,
    storageLabel: '100 GB NVMe SSD',
    regions: ['US', 'EU-Lithuania', 'EU-Netherlands', 'EU-Germany', 'UK', 'India', 'Brazil'],
    caveat:
      'Headline $8.79/mo promo requires paying $210.96 upfront for 24 months and renews at $14.99/mo (standalone 1-month cart rates are higher). 2 shared EPYC vCPUs (0.50 derating) and 8 GB RAM fit only tiny 1B-4B models.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.hostinger.com/vps-hosting',
    rig: {
      label: 'Hostinger KVM 2 (2 vCPU / 8 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.5,
      },
      hostRamGB: 8,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'hostinger-kvm4',
    providerId: 'hostinger',
    planName: 'KVM 4 (16 GB RAM, 200 GB NVMe)',
    tier: 'cpu_vps',
    monthlyUsd: 28.99,
    promoMonthlyUsd: 12.99,
    promoTermMonths: 24,
    renewalMonthlyUsd: 28.99,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 4,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.5,
    ramGB: 16,
    storageGB: 200,
    storageLabel: '200 GB NVMe SSD',
    regions: ['US', 'EU-Lithuania', 'EU-Netherlands', 'EU-Germany', 'UK', 'India', 'Brazil'],
    caveat:
      'Promotional $12.99/mo rate requires $311.76 paid upfront for 24 months and renews at $28.99/mo. 4 shared EPYC vCPUs (0.50 derating) limit decode throughput on 8B-14B quantized models.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.hostinger.com/vps-hosting',
    rig: {
      label: 'Hostinger KVM 4 (4 vCPU / 16 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.5,
      },
      hostRamGB: 16,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'hostinger-kvm8',
    providerId: 'hostinger',
    planName: 'KVM 8 (32 GB RAM, 400 GB NVMe)',
    tier: 'cpu_vps',
    monthlyUsd: 49.99,
    promoMonthlyUsd: 25.99,
    promoTermMonths: 24,
    renewalMonthlyUsd: 49.99,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 8,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.5,
    ramGB: 32,
    storageGB: 400,
    storageLabel: '400 GB NVMe SSD',
    regions: ['US', 'EU-Lithuania', 'EU-Netherlands', 'EU-Germany', 'UK', 'India', 'Brazil'],
    caveat:
      'Advertised $25.99/mo rate requires $623.76 upfront for 24 months and jumps to $49.99/mo on renewal (1-month term is even steeper). 8 shared EPYC vCPUs (0.50 derating) cap sustained CPU inference speed.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.hostinger.com/vps-hosting',
    rig: {
      label: 'Hostinger KVM 8 (8 vCPU / 32 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.5,
      },
      hostRamGB: 32,
      storageTier: 'nvme4',
      gpus: [],
    },
  },

  // ---------------------------------------------------------------------------
  // Cherry Servers - 4 Bare-Metal AMD EPYC CPU + 1 Dedicated Bare-Metal GPU
  // ---------------------------------------------------------------------------
  {
    id: 'cherry-epyc-7402p-64',
    providerId: 'cherryservers',
    planName: 'Bare Metal AMD EPYC 7402P (64 GB DDR4)',
    tier: 'bare_metal_cpu',
    monthlyUsd: 186.03,
    promoMonthlyUsd: 158.13,
    promoTermMonths: 12,
    renewalMonthlyUsd: 186.03,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 48,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 64,
    storageGB: 500,
    storageLabel: '2x 250 GB Enterprise NVMe',
    regions: ['EU-Lithuania', 'EU-Netherlands', 'EU-Germany', 'US-Chicago'],
    caveat:
      'True bare-metal 24-core/48-thread EPYC 7402P with 100 TB free egress and $0.318/hr capped monthly billing. Base 64 GB configuration populates 4-8 DDR4 channels (upgradable up to 512 GB).',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.cherryservers.com/pricing/dedicated-servers',
    rig: {
      label: 'Cherry Servers Bare Metal EPYC 7402P (64 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'cherry-epyc-7402p-256',
    providerId: 'cherryservers',
    planName: 'Bare Metal AMD EPYC 7402P (256 GB 8-Ch DDR4)',
    tier: 'bare_metal_cpu',
    monthlyUsd: 420,
    promoMonthlyUsd: 357,
    promoTermMonths: 12,
    renewalMonthlyUsd: 420,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 48,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 256,
    storageGB: 1000,
    storageLabel: '2x 500 GB Enterprise NVMe',
    regions: ['EU-Lithuania', 'EU-Netherlands', 'EU-Germany', 'US-Chicago'],
    caveat:
      'Full 8-channel ECC DDR4-3200 memory bandwidth (~150 GB/s effective) on bare-metal 24C/48T EPYC 7402P holds 235B-400B Q4 MoE models cleanly, though Zen 2 lacks AVX-512 for prompt prefill.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.cherryservers.com/pricing/dedicated-servers',
    rig: {
      label: 'Cherry Servers Bare Metal EPYC 7402P (256 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 256,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'cherry-epyc-9124p-192',
    providerId: 'cherryservers',
    planName: 'Bare Metal AMD EPYC 9124P (192 GB 12-Ch DDR5)',
    tier: 'bare_metal_cpu',
    monthlyUsd: 595,
    renewalMonthlyUsd: 595,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 32,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 192,
    storageGB: 2000,
    storageLabel: '2x 1 TB Enterprise NVMe',
    regions: ['EU-Lithuania', 'EU-Netherlands', 'EU-Germany', 'US-Chicago'],
    stockNote: '192 GB (12x 16 GB) populated DDR5 custom config (~EUR 549/mo); verify live regional stock.',
    caveat:
      'Populating all 12 DDR5 channels on Zen 4 Genoa delivers ~400+ GB/s real memory bandwidth plus AVX-512 for fast sparse MoE inference. Base 64 GB node starts at $420.03/mo before RAM upgrades.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.cherryservers.com/pricing/dedicated-servers',
    rig: {
      label: 'Cherry Servers Bare Metal EPYC 9124P (192 GB 12-Ch DDR5)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 12,
        sockets: 1,
        hostPcieGen: 5,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 192,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'cherry-epyc-9654-768',
    providerId: 'cherryservers',
    planName: 'Bare Metal AMD EPYC 9654 (768 GB 12-Ch DDR5)',
    tier: 'bare_metal_cpu',
    monthlyUsd: 1168.83,
    renewalMonthlyUsd: 1168.83,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 192,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 768,
    storageGB: 8000,
    storageLabel: '2x 4 TB Enterprise NVMe',
    regions: ['EU-Lithuania', 'EU-Netherlands', 'US-Chicago'],
    stockNote: 'Flagship 96-core Genoa bare metal ($2.002/hr monthly cap); check portal inventory.',
    caveat:
      '96 physical Zen 4 cores (AVX-512) and 768 GB full 12-channel ECC DDR5 hold flagship 671B-1T MoE models (DeepSeek-V3/R1, Kimi K2) entirely in RAM without any GPU required, with 100 TB free egress.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.cherryservers.com/pricing/dedicated-servers',
    rig: {
      label: 'Cherry Servers Bare Metal EPYC 9654 (768 GB 12-Ch DDR5)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 12,
        sockets: 1,
        hostPcieGen: 5,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 768,
      storageTier: 'nvme5',
      gpus: [],
    },
  },
  {
    id: 'cherry-gpu-a100-80',
    providerId: 'cherryservers',
    planName: 'Bare Metal Dedicated NVIDIA A100 (80 GB)',
    tier: 'gpu_dedicated',
    monthlyUsd: 1657.68,
    renewalMonthlyUsd: 1657.68,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 32,
    isDedicatedCpu: true,
    vcpuShareDerating: 1.0,
    ramGB: 128,
    storageGB: 2000,
    storageLabel: '2x 1 TB Enterprise NVMe',
    regions: ['EU-Lithuania', 'EU-Netherlands', 'US-Chicago'],
    stockNote:
      'Regional GPU inventory fluctuates and can enter pre-order/waitlist; L40S and H100 require custom enterprise quotes.',
    caveat:
      'True single-tenant bare-metal A100 80 GB (~$2.36/hr capped monthly) on modern AMD EPYC PCIe 4.0 host with 100 TB free egress. Final price varies slightly with selected host CPU and RAM add-ons.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://www.cherryservers.com/gpu-servers',
    rig: {
      label: 'Cherry Servers Bare Metal A100 80 GB',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 128,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'a100-80-pcie', linkType: 'pcie4_x16' }],
    },
  },

  // ---------------------------------------------------------------------------
  // AlphaVPS - 4 High-Performance EPYC & Ryzen 9 DDR5 KVM VPS Plans
  // ---------------------------------------------------------------------------
  {
    id: 'alphavps-epyc-p16g',
    providerId: 'alphavps',
    planName: 'High-Performance EPYC P16G (16 GB ECC)',
    tier: 'cpu_vps',
    monthlyUsd: 15.2,
    promoMonthlyUsd: 12.95,
    promoTermMonths: 12,
    renewalMonthlyUsd: 15.2,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 4,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.6,
    ramGB: 16,
    storageGB: 120,
    storageLabel: '120 GB Enterprise NVMe RAID-10',
    regions: ['EU-Sofia', 'EU-Nuremberg', 'UK-London', 'US-Los Angeles'],
    caveat:
      'Billed natively in EUR excl. VAT (EUR 13.99/mo standard or EUR 11.89/mo annual; USD shown at ~1.09 FX). Flat non-inflating renewal, NVMe RAID-10, and ECC DDR4-3200 on fair-share EPYC vCPUs (0.60 derating).',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://alphavps.com/high-performance-vps.html',
    rig: {
      label: 'AlphaVPS EPYC P16G (4 vCPU / 16 GB ECC)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.6,
      },
      hostRamGB: 16,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'alphavps-epyc-p32g',
    providerId: 'alphavps',
    planName: 'High-Performance EPYC P32G (32 GB ECC)',
    tier: 'cpu_vps',
    monthlyUsd: 30.45,
    promoMonthlyUsd: 25.9,
    promoTermMonths: 12,
    renewalMonthlyUsd: 30.45,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 8,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.6,
    ramGB: 32,
    storageGB: 250,
    storageLabel: '250 GB Enterprise NVMe RAID-10',
    regions: ['EU-Sofia', 'EU-Nuremberg', 'UK-London', 'US-Los Angeles'],
    caveat:
      'Billed natively in EUR excl. VAT (EUR 27.99/mo standard or EUR 23.79/mo annual). Flat non-inflating renewal with 10 Gbps port and NVMe RAID-10, though 8 shared EPYC vCPUs (0.60 derating) limit 32B decode speed.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://alphavps.com/high-performance-vps.html',
    rig: {
      label: 'AlphaVPS EPYC P32G (8 vCPU / 32 GB ECC)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.6,
      },
      hostRamGB: 32,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'alphavps-ryzen-r16g',
    providerId: 'alphavps',
    planName: 'Ryzen 9 DDR5 R16G Top Fuel (16 GB ECC)',
    tier: 'cpu_vps',
    monthlyUsd: 52.2,
    promoMonthlyUsd: 44.4,
    promoTermMonths: 12,
    renewalMonthlyUsd: 52.2,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 8,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.65,
    ramGB: 16,
    storageGB: 240,
    storageLabel: '240 GB NVMe Gen4',
    regions: ['EU-Sofia', 'EU-Nuremberg', 'US-Los Angeles'],
    caveat:
      'Billed in EUR excl. VAT (EUR 47.99/mo standard or EUR 40.79/mo annual). AMD Ryzen 9 7950X/9950X delivers AVX-512 and high single-thread prompt processing, but 16 GB RAM and dual-channel DDR5 limit model size.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://alphavps.com/ryzen-vps.html',
    rig: {
      label: 'AlphaVPS Ryzen 9 R16G (8 vCPU / 16 GB DDR5)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'ryzen_7000_9000',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 2,
        sockets: 1,
        hostPcieGen: 5,
        vcpuShareDerating: 0.65,
      },
      hostRamGB: 16,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
  {
    id: 'alphavps-epyc-64g',
    providerId: 'alphavps',
    planName: 'High-RAM AMD EPYC 64G (64 GB ECC)',
    tier: 'cpu_vps',
    monthlyUsd: 69.6,
    renewalMonthlyUsd: 69.6,
    setupFeeUsd: 0,
    minTermMonths: 1,
    vcpuCount: 12,
    isDedicatedCpu: false,
    vcpuShareDerating: 0.65,
    ramGB: 64,
    storageGB: 360,
    storageLabel: '360 GB Enterprise NVMe RAID-10',
    regions: ['EU-Sofia', 'EU-Nuremberg', 'UK-London', 'US-Los Angeles'],
    stockNote: 'High-RAM EPYC tier (~EUR 63.99/mo excl. VAT); AlphaVPS also offers 64 GB bare-metal Xeons from ~EUR 75/mo.',
    caveat:
      'Flat non-inflating EUR 63.99/mo pricing excl. VAT (~$69.60/mo USD) with 64 GB ECC DDR4 and fast NVMe RAID-10 for 30B-70B MoE testing, while fair-share EPYC vCPUs (0.65 derating) avoid bare-metal pricing.',
    verifiedDate: VERIFIED_DATE,
    sourceUrl: 'https://alphavps.com/high-ram-vps.html',
    rig: {
      label: 'AlphaVPS High-RAM EPYC 64G (12 vCPU / 64 GB ECC)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr4',
        channels: 8,
        sockets: 1,
        hostPcieGen: 4,
        vcpuShareDerating: 0.65,
      },
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
] as const;

// =============================================================================
// 3. NEW-RETAIL HARDWARE BUILDS (20 BUILDS, 100% NEW RETAIL ONLY)
// =============================================================================

type RetailBuildInput = Omit<RetailHardwareBuild, 'amazonUrlForRegion'>;

function makeRetailBuild(input: RetailBuildInput): RetailHardwareBuild {
  return {
    ...input,
    amazonUrlForRegion: (region: AmazonRegionId = 'us') =>
      buildAmazonSearchUrl(input.amazonSearchQuery, region),
  };
}

export const RETAIL_HARDWARE_BUILDS: readonly RetailHardwareBuild[] = [
  makeRetailBuild({
    id: 'retail-arc-b580-desktop',
    name: 'Budget 12 GB AI Desktop (Intel Arc B580)',
    shortName: 'Arc B580 12 GB PC',
    category: 'budget_gpu',
    baseSystemUsd: 650,
    gpuRetailUsd: 249,
    totalUpfrontUsd: 899,
    idleWatts: 55,
    loadWatts: 280,
    amazonSearchQuery: 'Intel Arc B580 12GB Graphics Card',
    rig: {
      label: 'New Retail Desktop (Intel Arc B580 12 GB + 32 GB DDR5)',
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 32,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'arc-b580-12', linkType: 'pcie4_x8', isDisplayPrimary: true }],
    },
    highlights: [
      'Lowest-cost new-retail 12 GB VRAM desktop (456 GB/s GDDR6) for 7B-14B Q4 inference',
      'Runs cleanly via llama.cpp Vulkan or SYCL on Linux without legacy used-GPU risk',
      'Upgradeable AM5 DDR5 platform with 32 GB system memory',
    ],
  }),
  makeRetailBuild({
    id: 'retail-rtx5060-desktop',
    name: 'Entry Blackwell Desktop (RTX 5060 8 GB)',
    shortName: 'RTX 5060 8 GB PC',
    category: 'budget_gpu',
    baseSystemUsd: 680,
    gpuRetailUsd: 299,
    totalUpfrontUsd: 979,
    idleWatts: 50,
    loadWatts: 245,
    amazonSearchQuery: 'NVIDIA GeForce RTX 5060 8GB GPU',
    rig: {
      label: 'New Retail Desktop (RTX 5060 8 GB + 32 GB DDR5)',
      osEnv: 'windows_wddm',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 32,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-5060-8', linkType: 'pcie5_x8', isDisplayPrimary: true }],
    },
    highlights: [
      'Entry CUDA Blackwell desktop with 448 GB/s GDDR7 and native NVFP4/FP8 support',
      'Ideal for 4B-8B local coding models and small MoE streaming at ~145W GPU TDP',
      'Low idle draw (~50W) keeps 24/7 home electricity costs minimal',
    ],
  }),
  makeRetailBuild({
    id: 'retail-rtx5060ti-16-desktop',
    name: 'Mid-Range 16 GB MoE Desktop (RTX 5060 Ti 16 GB)',
    shortName: 'RTX 5060 Ti 16 GB PC',
    category: 'midrange_gpu',
    baseSystemUsd: 920,
    gpuRetailUsd: 429,
    totalUpfrontUsd: 1349,
    idleWatts: 55,
    loadWatts: 295,
    amazonSearchQuery: 'NVIDIA GeForce RTX 5060 Ti 16GB GPU',
    rig: {
      label: 'New Retail Desktop (RTX 5060 Ti 16 GB + 64 GB DDR5)',
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-5060-ti-16', linkType: 'pcie5_x8', isDisplayPrimary: true }],
    },
    highlights: [
      'Sweet-spot new-retail 16 GB CUDA card with native Blackwell NVFP4 and 448 GB/s GDDR7',
      'Paired with 64 GB DDR5 so 30B-35B MoE models stream smoothly via Basalt or llama.cpp',
      'PCIe 5.0 x8 (~28 GB/s DMA) keeps cold-expert transfers brisk during hybrid offload',
    ],
  }),
  makeRetailBuild({
    id: 'retail-rx9070xt-16-desktop',
    name: 'Mid-Range 16 GB AMD Desktop (RX 9070 XT 16 GB)',
    shortName: 'RX 9070 XT 16 GB PC',
    category: 'midrange_gpu',
    baseSystemUsd: 950,
    gpuRetailUsd: 599,
    totalUpfrontUsd: 1549,
    idleWatts: 62,
    loadWatts: 410,
    amazonSearchQuery: 'AMD Radeon RX 9070 XT 16GB GPU',
    rig: {
      label: 'New Retail Desktop (RX 9070 XT 16 GB + 64 GB DDR5)',
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rx-9070-xt-16', linkType: 'pcie5_x16', isDisplayPrimary: true }],
    },
    highlights: [
      'RDNA 4 flagship 16 GB card delivering 640 GB/s bandwidth and full PCIe 5.0 x16 link',
      'Native FP8 hardware support with strong Linux ROCm and Vulkan llama.cpp performance',
      '64 GB DDR5 host platform accommodates medium MoE spill comfortably',
    ],
  }),
  makeRetailBuild({
    id: 'retail-rtx5070ti-16-desktop',
    name: 'Performance 16 GB Blackwell Desktop (RTX 5070 Ti 16 GB)',
    shortName: 'RTX 5070 Ti 16 GB PC',
    category: 'midrange_gpu',
    baseSystemUsd: 1000,
    gpuRetailUsd: 749,
    totalUpfrontUsd: 1749,
    idleWatts: 60,
    loadWatts: 415,
    amazonSearchQuery: 'NVIDIA GeForce RTX 5070 Ti 16GB GPU',
    rig: {
      label: 'New Retail Desktop (RTX 5070 Ti 16 GB + 64 GB DDR5)',
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-5070-ti-16', linkType: 'pcie5_x16', isDisplayPrimary: true }],
    },
    highlights: [
      'Doubles memory bandwidth over RTX 5060 Ti (896 GB/s GDDR7) on full PCIe 5.0 x16',
      'Native Blackwell NVFP4 + FP8 makes 14B-24B models fly past 80-120 tok/s',
      'Strong balance of upfront cost ($1,749) and 300W GPU power envelope',
    ],
  }),
  makeRetailBuild({
    id: 'retail-rtx5080-16-desktop',
    name: 'High-Bandwidth 16 GB Desktop (RTX 5080 16 GB)',
    shortName: 'RTX 5080 16 GB PC',
    category: 'enthusiast_gpu',
    baseSystemUsd: 1200,
    gpuRetailUsd: 999,
    totalUpfrontUsd: 2199,
    idleWatts: 68,
    loadWatts: 495,
    amazonSearchQuery: 'NVIDIA GeForce RTX 5080 16GB GPU',
    rig: {
      label: 'New Retail Desktop (RTX 5080 16 GB + 64 GB DDR5)',
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-5080-16', linkType: 'pcie5_x16', isDisplayPrimary: true }],
    },
    highlights: [
      '960 GB/s GDDR7 and high Blackwell Tensor TFLOPS for fast prompt prefill and batched serving',
      'Full PCIe 5.0 x16 host interface maximizes MoE streaming throughput',
      'All-new retail components with 1000W PSU headroom',
    ],
  }),
  makeRetailBuild({
    id: 'retail-rtx5090-32-desktop',
    name: 'Flagship Single-GPU AI Desktop (RTX 5090 32 GB)',
    shortName: 'RTX 5090 32 GB PC',
    category: 'enthusiast_gpu',
    baseSystemUsd: 1650,
    gpuRetailUsd: 1999,
    totalUpfrontUsd: 3649,
    idleWatts: 85,
    loadWatts: 740,
    amazonSearchQuery: 'NVIDIA GeForce RTX 5090 32GB GPU',
    rig: {
      label: 'New Retail Desktop (RTX 5090 32 GB + 128 GB DDR5)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 128,
      storageTier: 'nvme5',
      gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16', isDisplayPrimary: true }],
    },
    highlights: [
      '1,792 GB/s GDDR7 across 32 GB VRAM runs 32B Q4/NVFP4 models with massive context fully in GPU',
      '128 GB DDR5 + NVMe Gen5 host handles 100B+ MoE streaming cleanly on Basalt or llama.cpp',
      'Breaks even against a $599/mo dedicated RTX 5090 server in roughly 6 to 7 months',
    ],
  }),
  makeRetailBuild({
    id: 'retail-2x-rtx5090-workstation',
    name: 'Dual-GPU Local AI Rig (2x RTX 5090, 64 GB GDDR7)',
    shortName: '2x RTX 5090 (64 GB)',
    category: 'enthusiast_gpu',
    baseSystemUsd: 3200,
    gpuRetailUsd: 3998,
    totalUpfrontUsd: 7198,
    idleWatts: 135,
    loadWatts: 1450,
    amazonSearchQuery: 'NVIDIA GeForce RTX 5090 32GB GPU Workstation',
    rig: {
      label: 'New Retail Workstation (2x RTX 5090 64 GB + Threadripper 128 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'workstation_hedt',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 4,
        sockets: 1,
        hostPcieGen: 5,
      },
      hostRamGB: 128,
      storageTier: 'nvme5',
      gpus: [
        { gpuId: 'rtx-5090-32', linkType: 'pcie5_x16', isDisplayPrimary: true },
        { gpuId: 'rtx-5090-32', linkType: 'pcie5_x16' },
      ],
    },
    highlights: [
      '64 GB homogeneous Blackwell GDDR7 enables Tensor Parallel (TP=2) on 70B Q4 and 120B NVFP4 models',
      'Threadripper TRX50 gives both cards full PCIe 5.0 x16 lanes plus quad-channel DDR5',
      'Requires a 1600W PSU and dedicated 15A/20A circuit; breaks even vs $1,099/mo rental in ~7 months',
    ],
  }),
  makeRetailBuild({
    id: 'retail-rtx-pro-6000-workstation',
    name: '96 GB Single-Card Workstation (RTX PRO 6000 Blackwell)',
    shortName: 'RTX PRO 6000 96 GB WS',
    category: 'workstation_gpu',
    baseSystemUsd: 3800,
    gpuRetailUsd: 16000,
    totalUpfrontUsd: 19800,
    idleWatts: 115,
    loadWatts: 920,
    amazonSearchQuery: 'NVIDIA RTX PRO 6000 Blackwell 96GB Workstation',
    rig: {
      label: 'New Retail Workstation (RTX PRO 6000 96 GB + 256 GB Quad-Ch DDR5)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'workstation_hedt',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 4,
        sockets: 1,
        hostPcieGen: 5,
      },
      hostRamGB: 256,
      storageTier: 'nvme5',
      gpus: [{ gpuId: 'rtx-pro-6000-96', linkType: 'pcie5_x16' }],
    },
    highlights: [
      '96 GB ECC GDDR7 (1,792 GB/s) on a single PCIe 5.0 x16 card eliminates multi-GPU communication overhead',
      'Fits 70B Q8, 120B NVFP4, or QLoRA fine-tuning inside one GPU with 256 GB host DDR5 backing',
      'NVIDIA $16,000 workstation list price; breaks even vs $749/mo GPU VPS rental in ~26 months with full ownership',
    ],
  }),
  makeRetailBuild({
    id: 'retail-mac-mini-m4-24',
    name: 'Apple Mac mini M4 (24 GB Unified)',
    shortName: 'Mac mini M4 24 GB',
    category: 'apple_unified',
    baseSystemUsd: 799,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 799,
    idleWatts: 5,
    loadWatts: 38,
    amazonSearchQuery: 'Apple Mac mini M4 24GB',
    rig: {
      label: 'Apple Mac mini M4 (24 GB Unified)',
      osEnv: 'macos_metal',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 24,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'mac-mini-m4-24', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      'Silent 5W idle all-in-one desktop with ~18 GB default wired Metal memory for MLX and llama.cpp',
      'Handles 8B-14B Q4/MLX 4-bit models cleanly at 120 GB/s unified bandwidth',
      'Zero GPU build hassle and negligible electricity cost (~$0.60/mo idle)',
    ],
  }),
  makeRetailBuild({
    id: 'retail-mac-mini-m4-pro-48',
    name: 'Apple Mac mini M4 Pro (48 GB Unified)',
    shortName: 'Mac mini M4 Pro 48 GB',
    category: 'apple_unified',
    baseSystemUsd: 1799,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 1799,
    idleWatts: 6,
    loadWatts: 65,
    amazonSearchQuery: 'Apple Mac mini M4 Pro 48GB',
    rig: {
      label: 'Apple Mac mini M4 Pro (48 GB Unified)',
      osEnv: 'macos_metal',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 48,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'mac-mini-m4-pro-48', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      '273 GB/s unified memory bandwidth (2.27x base M4) with ~36 GB default Metal wired pool',
      'Runs 32B Q4/MLX-4bit or 70B IQ3 models silently in a tiny 6W-idle footprint',
      'Thunderbolt 5 ports support high-speed multi-Mac RDMA clustering',
    ],
  }),
  makeRetailBuild({
    id: 'retail-mac-studio-m4-max-128',
    name: 'Apple Mac Studio M4 Max (128 GB Unified)',
    shortName: 'Mac Studio M4 Max 128 GB',
    category: 'apple_unified',
    baseSystemUsd: 4699,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 4699,
    idleWatts: 9,
    loadWatts: 115,
    amazonSearchQuery: 'Apple Mac Studio M4 Max 128GB',
    rig: {
      label: 'Apple Mac Studio M4 Max (128 GB Unified)',
      osEnv: 'macos_metal',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 128,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'm4-max-128', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      '546 GB/s unified bandwidth across 128 GB memory (~96 GB wired default, up to ~112 GB with sysctl override)',
      'Runs 70B Q8 or 120B+ Q4 MoE models completely in unified memory via MLX with native MTP',
      'Quiet 9W idle desktop power envelope vs 700W+ discrete multi-GPU towers',
    ],
  }),
  makeRetailBuild({
    id: 'retail-mac-studio-m5-max-128',
    name: 'Apple Mac Studio M5 Max (128 GB Unified)',
    shortName: 'Mac Studio M5 Max 128 GB',
    category: 'apple_unified',
    baseSystemUsd: 4799,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 4799,
    idleWatts: 9,
    loadWatts: 120,
    amazonSearchQuery: 'Apple Mac Studio M5 Max 128GB',
    rig: {
      label: 'Apple Mac Studio M5 Max (128 GB Unified)',
      osEnv: 'macos_metal',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 128,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'm5-max-128', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      '614 GB/s unified bandwidth (+12.5% over M4 Max) with faster Neural Accelerators for prompt prefill',
      'Ideal 128 GB silent workstation for 70B-120B MLX models at ~120W peak wall draw',
      'Only $100 more than M4 Max 128 GB retail MSRP for noticeably better TTFT and decode',
    ],
  }),
  makeRetailBuild({
    id: 'retail-mac-studio-m3-ultra-96',
    name: 'Apple Mac Studio M3 Ultra (96 GB Unified)',
    shortName: 'Mac Studio M3 Ultra 96 GB',
    category: 'apple_unified',
    baseSystemUsd: 3999,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 3999,
    idleWatts: 14,
    loadWatts: 165,
    amazonSearchQuery: 'Apple Mac Studio M3 Ultra 96GB',
    rig: {
      label: 'Apple Mac Studio M3 Ultra (96 GB Unified)',
      osEnv: 'macos_metal',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 96,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'm3-ultra-96', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      '800 GB/s unified memory bandwidth at $3,999 beats M4/M5 Max decode speed on models up to ~72 GB',
      'Effortlessly runs 70B Q4 or 100B+ sparse MoE models inside Metal memory',
      'Low 14W idle and Thunderbolt 5 connectivity for future clustering',
    ],
  }),
  makeRetailBuild({
    id: 'retail-mac-studio-m3-ultra-256',
    name: 'Apple Mac Studio M3 Ultra (256 GB Unified)',
    shortName: 'Mac Studio M3 Ultra 256 GB',
    category: 'apple_unified',
    baseSystemUsd: 5599,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 5599,
    idleWatts: 14,
    loadWatts: 170,
    amazonSearchQuery: 'Apple Mac Studio M3 Ultra 256GB',
    rig: {
      label: 'Apple Mac Studio M3 Ultra (256 GB Unified)',
      osEnv: 'macos_metal',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 256,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'm3-ultra-256', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      '256 GB unified pool at 800 GB/s fits 235B-400B Q4 models completely inside silent desktop memory',
      'Outperforms bare-metal 12-ch DDR5 CPU servers on decode bandwidth at a fraction of wall power',
      'Breaks even against high-RAM bare-metal EPYC servers (~$595/mo) in under 10 months',
    ],
  }),
  makeRetailBuild({
    id: 'retail-mac-studio-m3-ultra-512',
    name: 'Apple Mac Studio M3 Ultra (512 GB Unified)',
    shortName: 'Mac Studio M3 Ultra 512 GB',
    category: 'apple_unified',
    baseSystemUsd: 9499,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 9499,
    idleWatts: 14,
    loadWatts: 185,
    amazonSearchQuery: 'Apple Mac Studio M3 Ultra 512GB',
    rig: {
      label: 'Apple Mac Studio M3 Ultra (512 GB Unified)',
      osEnv: 'macos_metal',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 512,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'm3-ultra-512', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      '512 GB unified memory (~460 GB usable with sysctl override) runs DeepSeek-V3/R1 671B Q4 locally in one quiet box',
      '800 GB/s memory bandwidth delivers ~15-20+ tok/s on frontier 671B sparse MoE models at ~185W',
      'Breaks even against a $1,169/mo 768 GB EPYC bare-metal server in ~8.5 months',
    ],
  }),
  makeRetailBuild({
    id: 'retail-strix-halo-128',
    name: 'AMD Strix Halo AI Mini-PC (128 GB Unified)',
    shortName: 'Strix Halo 128 GB',
    category: 'unified_ai_desktop',
    baseSystemUsd: 3449,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 3449,
    idleWatts: 12,
    loadWatts: 135,
    amazonSearchQuery: 'AMD Ryzen AI Max 395 Mini PC 128GB',
    rig: {
      label: 'AMD Ryzen AI Max+ 395 Strix Halo (128 GB Unified)',
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      cpuOverrides: {
        ramGen: 'lpddr5x',
        channels: 8,
        customRamBwGBs: 256,
      },
      hostRamGB: 128,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'strix-halo-128', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      '128 GB unified AI mini-PC ($3,449-$3,650 street) with 256 GB/s LPDDR5X bandwidth',
      'Linux ROCm and Vulkan GTT allow allocating up to ~96-120 GB directly to the RDNA 3.5 GPU',
      'Compact 12W-idle desktop runs 70B Q4 and 120B MoE models quietly on one cord',
    ],
  }),
  makeRetailBuild({
    id: 'retail-dgx-spark-128',
    name: 'NVIDIA DGX Spark GB10 (128 GB Unified Blackwell)',
    shortName: 'DGX Spark 128 GB',
    category: 'unified_ai_desktop',
    baseSystemUsd: 6950,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 6950,
    idleWatts: 20,
    loadWatts: 170,
    amazonSearchQuery: 'NVIDIA DGX Spark GB10 128GB AI Desktop',
    rig: {
      label: 'NVIDIA DGX Spark GB10 (128 GB Unified Blackwell)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'modern_standard',
      cpuOverrides: {
        ramGen: 'lpddr5x',
        channels: 8,
        customRamBwGBs: 273,
      },
      hostRamGB: 128,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'dgx-spark-128', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
    highlights: [
      'Full CUDA + TensorRT-LLM + vLLM Blackwell stack with native NVFP4/FP8 across 128 GB coherent memory',
      '273 GB/s LPDDR5X bandwidth and 200G ConnectX-7 NIC let two units link into a 256 GB desktop cluster',
      'Runs 120B-200B NVFP4 models at 170W peak draw with zero driver friction',
    ],
  }),
  makeRetailBuild({
    id: 'retail-cpu-ryzen9-128-ddr5',
    name: 'Modern CPU-Only DDR5 Desktop (Ryzen 9 9950X, 128 GB)',
    shortName: 'Ryzen 9 128 GB DDR5',
    category: 'cpu_ddr5',
    baseSystemUsd: 1699,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 1699,
    idleWatts: 40,
    loadWatts: 185,
    amazonSearchQuery: 'AMD Ryzen 9 9950X Workstation 128GB DDR5',
    rig: {
      label: 'New Retail CPU-Only Desktop (Ryzen 9 9950X + 128 GB DDR5)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'ryzen_7000_9000',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 2,
        sockets: 1,
        hostPcieGen: 5,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 128,
      storageTier: 'nvme4',
      gpus: [],
    },
    highlights: [
      '16 Zen 5 cores with full-width AVX-512 and 128 GB dual-channel DDR5 (~78 GB/s effective)',
      'Runs 30B-120B sparse MoE models (3B-12B active params) surprisingly well on llama.cpp or ik_llama.cpp',
      'Open PCIe 5.0 x16 slot leaves a clean upgrade path to add an RTX 5060 Ti 16 GB or RTX 5090 later',
    ],
  }),
  makeRetailBuild({
    id: 'retail-cpu-threadripper-256-ddr5',
    name: 'Modern CPU-Only HEDT Workstation (Threadripper 7960X, 256 GB)',
    shortName: 'Threadripper 256 GB DDR5',
    category: 'cpu_ddr5',
    baseSystemUsd: 3899,
    gpuRetailUsd: 0,
    totalUpfrontUsd: 3899,
    idleWatts: 75,
    loadWatts: 390,
    amazonSearchQuery: 'AMD Threadripper 7960X Workstation 256GB DDR5',
    rig: {
      label: 'New Retail HEDT Workstation (Threadripper 7960X + 256 GB Quad-Ch DDR5)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'workstation_hedt',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 4,
        sockets: 1,
        hostPcieGen: 5,
        vcpuShareDerating: 1.0,
      },
      hostRamGB: 256,
      storageTier: 'nvme5',
      gpus: [],
    },
    highlights: [
      'Quad-channel DDR5 (~195 GB/s effective) + 24 Zen 4 AVX-512 cores beat dual-channel desktops by 2.5x on CPU MoE decode',
      '256 GB ECC RDIMM capacity loads 235B-400B Q4 MoE models completely in local RAM',
      'Abundant PCIe 5.0 lanes allow adding 1-2 GPUs later for hybrid KTransformers or Basalt acceleration',
    ],
  }),
] as const;

// =============================================================================
// 4. LOOKUP & URL HELPER FUNCTIONS
// =============================================================================

export function getVpsProvider(providerId: VpsProviderId): VpsProviderMeta {
  return VPS_PROVIDERS.find((p) => p.id === providerId) ?? VPS_PROVIDERS[0];
}

export function getVpsPlansByProvider(providerId: VpsProviderId): readonly VpsPlan[] {
  return VPS_CATALOG.filter((plan) => plan.providerId === providerId);
}

export function getVpsPlansByTier(tier: VpsPlanTier): readonly VpsPlan[] {
  return VPS_CATALOG.filter((plan) => plan.tier === tier);
}

export function getVpsPlanById(id: string): VpsPlan | undefined {
  return VPS_CATALOG.find((plan) => plan.id === id);
}

export function getVpsPlanUrl(plan: VpsPlan): string {
  return getVpsProviderUrl(plan.providerId, plan.sourceUrl);
}

export function computeVpsEffectiveMonthlyUsd(
  plan: VpsPlan,
  horizonMonths: number,
): number {
  const months = Math.max(1, Math.round(horizonMonths));
  const usePromo =
    plan.promoMonthlyUsd !== undefined &&
    plan.promoTermMonths !== undefined &&
    plan.promoTermMonths > 0 &&
    months >= plan.promoTermMonths;

  let totalUsd: number;
  if (usePromo) {
    const promoMonths = Math.min(months, plan.promoTermMonths!);
    const renewalMonths = Math.max(0, months - promoMonths);
    totalUsd =
      plan.setupFeeUsd +
      promoMonths * plan.promoMonthlyUsd! +
      renewalMonths * plan.renewalMonthlyUsd;
  } else {
    totalUsd = plan.setupFeeUsd + months * plan.monthlyUsd;
  }

  return Number((totalUsd / months).toFixed(2));
}

export function getRetailBuildById(id: string): RetailHardwareBuild | undefined {
  return RETAIL_HARDWARE_BUILDS.find((build) => build.id === id);
}

export function getRetailBuildsByCategory(
  category: RetailBuildCategory,
): readonly RetailHardwareBuild[] {
  return RETAIL_HARDWARE_BUILDS.filter((build) => build.category === category);
}

export function getRetailBuildAmazonUrl(
  build: RetailHardwareBuild,
  region: AmazonRegionId = 'us',
): string {
  return buildAmazonSearchUrl(build.amazonSearchQuery, region);
}
