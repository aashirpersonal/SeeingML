// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { validArcBuild } from '../inference/arcPerformance';
import { supportsArcBuild } from './rigPlatform';
import { AMAZON_REGIONS, type AmazonRegionId } from '../data/affiliateConfig';
import {
  CLUSTER_INTERCONNECTS,
  CPU_FAMILIES,
  GPU_PRESETS,
  KV_PRECISIONS,
  LAB_QUANT_FORMATS,
  LAB_STORAGE_TIERS,
  MODEL_PRESETS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  RAM_GENERATIONS,
  type KvPrecisionId,
  type LabQuantId,
} from './llmVramEngine';
import type { LabMemoryPreference } from './labMemory';
import { validCpuExperts } from '../inference/cpuExperts';
import { llamaBackendChoice, supportsCpuExperts, supportsLegacySycl, type RigGpuSlot, type RigRunConfig, type RigSpec, type SpeculativeWorkload } from './rigPhysicsEngine';
import type { RecipeRole, RigArchetypePreset, SpeculativePreference } from './rigSolver';

export const LAB_TASKS = ['general', 'chat', 'coding', 'reasoning', 'documents'] as const;
export type LabUseCase = (typeof LAB_TASKS)[number];
export type LabMode = 'optimize' | 'rank' | 'cost';

export interface RigCostSettings {
  minTokPerSec: number;
  pricingMode: 'standard' | 'promo';
  includeElectricity: boolean;
  dutyCyclePct: number;
  horizonMonths: number;
  amazonRegion: AmazonRegionId | null;
}

export interface LabSetup {
  mode: LabMode;
  useCase: LabUseCase;
  memoryPreference: LabMemoryPreference;
  setupComplete: boolean;
  rig: RigSpec;
  activePresetId: string | null;
  selectedModelId: string;
  targetContext: number;
  promptTokens: number;
  batchSize: number;
  minQualitySpeed: number;
  speculativePreference: SpeculativePreference;
  speculativeWorkload: SpeculativeWorkload;
  selectedRecipeRole: RecipeRole | 'balanced';
  selectedCandidateKey: string | null;
  candidatePlacement?: Pick<RigRunConfig, 'offloadTables' | 'kvStreaming'>;
  pinnedQuantId: LabQuantId | null;
  pinnedKvPrecisionId: KvPrecisionId | null;
  costSettings: RigCostSettings;
}

export const MAX_GPU_SLOTS = 8;
export const EXAMPLE_PRESET_ID = 'gaming-pc-rtx4090';

export const DEFAULT_LAB_SETUP: LabSetup = {
  mode: 'optimize',
  useCase: 'general',
  memoryPreference: 'ssd',
  setupComplete: false,
  rig: {
    osEnv: 'linux_desktop',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 32,
    storageTier: 'nvme4',
    gpus: [],
    electricityUsdPerKwh: 0.16,
  },
  activePresetId: null,
  selectedModelId: MODEL_PRESETS.find((m) => m.id === 'qwen-4-35b-a3b')?.id ?? MODEL_PRESETS[0].id,
  targetContext: 16384,
  promptTokens: 2048,
  batchSize: 1,
  minQualitySpeed: 15,
  speculativePreference: 'auto',
  speculativeWorkload: 'code',
  selectedRecipeRole: 'balanced',
  selectedCandidateKey: null,
  pinnedQuantId: null,
  pinnedKvPrecisionId: null,
  costSettings: {
    minTokPerSec: 15,
    pricingMode: 'standard',
    includeElectricity: true,
    dutyCyclePct: 25,
    horizonMonths: 24,
    amazonRegion: null,
  },
};

export { getRecipeConfigKey as recipeConfigKey } from './rigPhysicsEngine';

// Links carry solver inputs and a requested choice. They never carry an old verdict or command.
export function serializeLabQuery(s: LabSetup): string {
  if (s.selectedModelId === 'custom')
    throw new Error('Imported models stay local. Choose a catalog model to share this setup.');
  if (!s.setupComplete && s.mode !== 'cost')
    throw new Error('Finish setting up your hardware before sharing.');
  const p = new URLSearchParams({ v: '1', model: s.selectedModelId });
  const d = DEFAULT_LAB_SETUP;
  if (s.useCase !== d.useCase) p.set('task', s.useCase);
  if (s.memoryPreference !== d.memoryPreference) p.set('memory', s.memoryPreference);
  if (s.mode !== d.mode) p.set('mode', s.mode);
  if (s.targetContext !== d.targetContext) p.set('ctx', String(s.targetContext));
  if (s.promptTokens !== d.promptTokens) p.set('ptok', String(s.promptTokens));
  if (s.batchSize !== d.batchSize) p.set('batch', String(s.batchSize));
  if (s.minQualitySpeed !== d.minQualitySpeed) p.set('ms', String(s.minQualitySpeed));
  if (s.speculativePreference !== d.speculativePreference) p.set('spec', s.speculativePreference);
  if (s.speculativeWorkload !== d.speculativeWorkload) p.set('wl', s.speculativeWorkload);
  if (s.selectedRecipeRole !== d.selectedRecipeRole) p.set('goal', s.selectedRecipeRole);
  if (s.selectedCandidateKey) {
    p.set('candidate', s.selectedCandidateKey);
    // Two candidates can share the same runtime key but place tables or KV differently.
    const placement = s.candidatePlacement;
    if (placement?.offloadTables !== undefined)
      p.set('tables', placement.offloadTables ? '1' : '0');
    if (placement?.kvStreaming !== undefined) p.set('streamkv', placement.kvStreaming ? '1' : '0');
  }
  if (s.pinnedQuantId) p.set('pinq', s.pinnedQuantId);
  if (s.pinnedKvPrecisionId) p.set('pinkv', s.pinnedKvPrecisionId);

  const rig = s.rig;
  const c = s.costSettings;
  if (c.pricingMode === 'promo') p.set('price', 'promo');
  if (!c.includeElectricity) p.set('power', '0');
  if (c.dutyCyclePct !== d.costSettings.dutyCyclePct) p.set('duty', String(c.dutyCyclePct));
  if (c.horizonMonths !== d.costSettings.horizonMonths) p.set('months', String(c.horizonMonths));
  if (c.minTokPerSec !== d.costSettings.minTokPerSec) p.set('speed', String(c.minTokPerSec));
  if (c.amazonRegion) p.set('region', c.amazonRegion);
  if (
    rig.electricityUsdPerKwh !== undefined &&
    rig.electricityUsdPerKwh !== d.rig.electricityUsdPerKwh
  ) {
    p.set('elec', String(rig.electricityUsdPerKwh));
  }
  // Cost can be used before setting up hardware. Do not invent a demo rig on replay.
  if (!s.setupComplete) return p.toString();
  if (rig.llamaBackend && llamaBackendChoice(rig)) p.set('llamaBackend', rig.llamaBackend);
  if (rig.arcBuild !== undefined) {
    if (!supportsArcBuild(rig) || !validArcBuild(rig.arcBuild)) invalid('Arc build');
    p.set('arcBuild', String(rig.arcBuild));
  }
  if (rig.cpuExpertLayers !== undefined) p.set('cpuExperts', String(rig.cpuExpertLayers));
  if (s.activePresetId) {
    p.set('preset', s.activePresetId);
  } else {
    p.set('os', rig.osEnv);
    p.set('cpu', rig.cpuFamilyId);
    p.set('ram', String(rig.hostRamGB));
    p.set('ssd', rig.storageTier);
    // Preserve explicit false. An absent display flag lets topology pick the first card.
    p.set(
      'gpus',
      rig.gpus
        .map((g) =>
          [
            g.gpuId,
            g.linkType ?? 'auto',
            g.isDisplayPrimary === undefined ? '' : Number(g.isDisplayPrimary),
            g.customVramGB,
            g.customBandwidthGBs,
          ]
            .join('@')
            .replace(/@+$/, ''),
        )
        .join(',') || 'none',
    );
    if (rig.clusterInterconnect && rig.clusterInterconnect !== 'auto')
      p.set('ic', rig.clusterInterconnect);
    if (rig.unifiedOverride) p.set('uo', '1');
    const ov = rig.cpuOverrides;
    if (ov?.ramGen) p.set('rg', ov.ramGen);
    if (ov?.channels !== undefined) p.set('ch', String(ov.channels));
    if (ov?.sockets !== undefined) p.set('sk', String(ov.sockets));
    if (ov?.numaMode) p.set('nm', ov.numaMode);
    if (ov?.hostPcieGen !== undefined) p.set('pg', String(ov.hostPcieGen));
    if (ov?.customRamBwGBs !== undefined) p.set('rbw', String(ov.customRamBwGBs));
    if (ov?.vcpuShareDerating !== undefined) p.set('vsd', String(ov.vcpuShareDerating));
  }
  return p.toString();
}

function invalid(field: string): never {
  throw new Error('Cannot restore this setup. Check the ' + field + ' in the link.');
}

function catalogId<T extends string>(raw: string, catalog: readonly { id: T }[], field: string): T {
  return catalog.find((entry) => entry.id === raw)?.id ?? invalid(field);
}

function bounded(raw: string, min: number, max: number, field: string, step = 1): number {
  const n = Number(raw);
  if (!Number.isFinite(n) || n < min || n > max || (step && (n - min) % step !== 0)) invalid(field);
  return n;
}

function parseSlots(raw: string): RigGpuSlot[] {
  if (raw === 'none') return [];
  const slots = raw.split(',');
  if (slots.length > MAX_GPU_SLOTS) invalid('GPU count');
  return slots.map((chunk) => {
    const [gpu, link, display, vram, bandwidth, extra] = chunk.split('@');
    if (extra !== undefined || (display && display !== '0' && display !== '1'))
      invalid('GPU settings');
    return {
      gpuId: catalogId(gpu, GPU_PRESETS, 'GPU'),
      ...(link && link !== 'auto'
        ? { linkType: catalogId(link, PCIE_HOST_LINKS, 'GPU link') }
        : {}),
      ...(display ? { isDisplayPrimary: display === '1' } : {}),
      ...(vram ? { customVramGB: bounded(vram, 1, 4096, 'GPU memory', 0) } : {}),
      ...(bandwidth
        ? { customBandwidthGBs: bounded(bandwidth, 1, 100000, 'GPU bandwidth', 0) }
        : {}),
    };
  });
}

// A legacy model-only link meant the demo PC. v1 can specify a cost setup without hardware.
export function labPresetId(p: URLSearchParams): string | null {
  return (
    p.get('preset') ??
    p.get('rig') ??
    (!p.has('v') && p.has('model') && !hasHardware(p) ? EXAMPLE_PRESET_ID : null)
  );
}

function hasHardware(p: URLSearchParams): boolean {
  return ['os', 'cpu', 'ram', 'ssd', 'gpus'].some((key) => p.has(key));
}

// Presets are injected by the lazy solver. Parsing ordinary URLs must not load that chunk.
export function parseLabQuery(
  p: URLSearchParams,
  presets: readonly RigArchetypePreset[] = [],
): LabSetup {
  if (p.has('v') && p.get('v') !== '1') invalid('setup version');
  const d = DEFAULT_LAB_SETUP;
  const number = (key: string, min: number, max: number, fallback: number, step = 1) =>
    p.has(key) ? bounded(p.get(key)!, min, max, key, step) : fallback;
  function choice<const T extends string | number>(
    key: string,
    allowed: readonly T[],
    fallback: T,
  ): T {
    if (!p.has(key)) return fallback;
    return allowed.find((value) => String(value) === p.get(key)) ?? invalid(key);
  }

  const id = labPresetId(p);
  const electricityUsdPerKwh = number('elec', 0.01, 1, 0.16, 0);
  let rig: RigSpec = { ...d.rig, electricityUsdPerKwh };
  if (id !== null) {
    const preset = presets.find((item) => item.id === id) ?? invalid('hardware preset');
    rig = { ...preset.rig, electricityUsdPerKwh };
  } else if (hasHardware(p)) {
    const ov = {
      ...(p.has('rg')
        ? { ramGen: catalogId(p.get('rg')!, RAM_GENERATIONS, 'RAM generation') }
        : {}),
      ...(p.has('ch') ? { channels: number('ch', 1, 16, 1) } : {}),
      ...(p.has('sk') ? { sockets: choice('sk', [1, 2, 4], 1) } : {}),
      ...(p.has('nm')
        ? { numaMode: choice('nm', ['single', 'numa_aware', 'numa_unaware'], 'single') }
        : {}),
      ...(p.has('pg') ? { hostPcieGen: choice('pg', [3, 4, 5], 4) } : {}),
      ...(p.has('rbw') ? { customRamBwGBs: number('rbw', 8, 4000, 8, 0) } : {}),
      ...(p.has('vsd') ? { vcpuShareDerating: number('vsd', 0.1, 1, 1, 0) } : {}),
    };
    rig = {
      osEnv: catalogId(p.get('os') ?? 'windows_wddm', OS_ENVIRONMENTS, 'OS'),
      cpuFamilyId: catalogId(p.get('cpu') ?? 'ryzen_7000_9000', CPU_FAMILIES, 'CPU'),
      hostRamGB: number('ram', 1, 32768, 64),
      storageTier: catalogId(p.get('ssd') ?? 'nvme4', LAB_STORAGE_TIERS, 'storage'),
      gpus: parseSlots(p.get('gpus') ?? invalid('GPU list')),
      ...(p.has('ic')
        ? { clusterInterconnect: catalogId(p.get('ic')!, CLUSTER_INTERCONNECTS, 'interconnect') }
        : {}),
      ...(choice('uo', ['0', '1'], '0') === '1' ? { unifiedOverride: true } : {}),
      ...(Object.keys(ov).length ? { cpuOverrides: ov } : {}),
      electricityUsdPerKwh,
    };
  }
  if (p.has('arcBuild')) {
    const raw = p.get('arcBuild')!;
    if (!/^\d{4,5}$/.test(raw) || !supportsArcBuild(rig) || !validArcBuild(Number(raw))) invalid('Arc build');
    rig = { ...rig, arcBuild: Number(raw) };
  }
  if (p.has('llamaBackend')) {
    const backend = p.get('llamaBackend');
    if (backend === 'vulkan' && llamaBackendChoice(rig)) rig = { ...rig, llamaBackend: backend };
    else if (backend === 'sycl_legacy' && supportsLegacySycl(rig)) rig = { ...rig, llamaBackend: backend };
    else invalid('llama.cpp backend');
  }
  const selectedModelId = catalogId(p.get('model') ?? d.selectedModelId, MODEL_PRESETS, 'model');
  if (p.has('cpuExperts')) {
    const model = MODEL_PRESETS.find(m => m.id === selectedModelId)!;
    const raw = p.get('cpuExperts')!;
    const cpuExpertLayers = raw === 'gate' || raw === 'all' ? raw
      : bounded(raw, 1, model.layers, 'CPU expert layers');
    if (!supportsCpuExperts(rig) || !validCpuExperts(model, cpuExpertLayers)) invalid('CPU expert placement');
    rig = { ...rig, cpuExpertLayers };
  }
  const pin = p.get('pinq');
  const candidate = p.get('candidate');
  if (candidate !== null && !/^[a-z0-9_-]{1,48}(\|[a-z0-9_-]{1,48}){4}$/.test(candidate))
    invalid('runtime selection');
  return {
    mode:
      p.get('mode') === 'catalog' ? 'rank' : choice('mode', ['rank', 'cost', 'optimize'], d.mode),
    useCase: choice('task', LAB_TASKS, d.useCase),
    memoryPreference: choice('memory', ['device', 'ram', 'ssd'], d.memoryPreference),
    setupComplete: id !== null || hasHardware(p),
    activePresetId: id,
    selectedModelId,
    rig,
    targetContext: number('ctx', 1024, 2097152, d.targetContext),
    promptTokens: number('ptok', 128, 2097152, d.promptTokens),
    batchSize: number('batch', 1, 64, d.batchSize),
    minQualitySpeed: choice('ms', [10, 15, 30], d.minQualitySpeed),
    speculativePreference: choice(
      'spec',
      ['auto', 'off', 'mtp', 'dflash'],
      d.speculativePreference,
    ),
    speculativeWorkload: choice('wl', ['code', 'prose'], d.speculativeWorkload),
    selectedRecipeRole: choice(
      'goal',
      ['balanced', 'max_speed', 'best_quality', 'max_context'],
      d.selectedRecipeRole,
    ),
    selectedCandidateKey: candidate,
    ...(candidate && (p.has('tables') || p.has('streamkv'))
      ? {
          candidatePlacement: {
            ...(p.has('tables') ? { offloadTables: choice('tables', [0, 1], 0) === 1 } : {}),
            ...(p.has('streamkv') ? { kvStreaming: choice('streamkv', [0, 1], 0) === 1 } : {}),
          },
        }
      : {}),
    pinnedQuantId:
      pin === null || pin === 'native'
        ? pin
        : catalogId(pin, LAB_QUANT_FORMATS, 'weight precision'),
    pinnedKvPrecisionId: p.has('pinkv')
      ? catalogId(p.get('pinkv')!, KV_PRECISIONS, 'cache precision')
      : null,
    costSettings: {
      pricingMode: choice('price', ['standard', 'promo'], d.costSettings.pricingMode),
      includeElectricity: choice('power', ['0', '1'], '1') === '1',
      dutyCyclePct: number('duty', 10, 100, d.costSettings.dutyCyclePct, 5),
      horizonMonths: choice('months', [6, 12, 24, 36], d.costSettings.horizonMonths),
      minTokPerSec: choice('speed', [10, 15, 30, 60], d.costSettings.minTokPerSec),
      amazonRegion: p.has('region') ? catalogId(p.get('region')!, AMAZON_REGIONS, 'region') : null,
    },
  };
}
