// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
import assert from 'node:assert/strict';
import test from 'node:test';
import { getGpuPreset, matchCpuFamilyFromQuery } from '../llmVramEngine';
import { parseLabQuery, serializeLabQuery, DEFAULT_LAB_SETUP } from '../rigLabQuery';
import { resolveRigTopology, type RigSpec } from '../rigPhysicsEngine';
import {
  capacityGB,
  configureUnifiedRig,
  vramGB,
  findGpuChoices,
  gpuChoice,
  gpuSlotForChoice,
  gpuVariants,
  reassignSlots,
  selectCpuFamily,
} from '../../../components/tools/rig-lab/rigSetupHardware';

const windows: RigSpec = {
  cpuFamilyId: 'ryzen_3000_5000',
  osEnv: 'windows_wddm',
  hostRamGB: 16,
  storageTier: 'nvme4',
  gpus: [],
};

test('RTX 3060 Laptop searches select the 6 GB capacity, without changing the desktop preset', () => {
  assert.equal(matchCpuFamilyFromQuery('Ryzen 7 5800H')?.family.id, windows.cpuFamilyId);
  for (const search of [
    'RTX 3060 Laptop',
    'RTX3060Laptop',
    'NVIDIA GeForce RTX 3060 Laptop GPU',
    '3060 mobile',
    '3060 6 GB',
    'RTX3060 6GB',
  ]) {
    const results = findGpuChoices(search, 'All');
    assert.equal(results.length, 1, search);
    const slot = gpuSlotForChoice(results[0], 4, 0);
    assert.equal(slot.gpuId, 'rtx-3060-12');
    assert.equal(slot.customVramGB, 6);
    assert.equal(resolveRigTopology({ ...windows, gpus: [slot] }).activeGpuSlots[0].rawVramGB, 6);
  }
  assert.deepEqual(
    findGpuChoices('3060', 'Laptop').map((g) => g.vramGB),
    [6],
  );
  assert.deepEqual(
    findGpuChoices('3060', 'Desktop').map((g) => g.vramGB),
    [12, 8],
  );
  assert.equal(getGpuPreset('rtx-3060-12').vramGB, 12);
});

test('catalog siblings remain native, and changing VRAM preserves explicit settings for the same GPU', () => {
  const laptop = findGpuChoices('RTX 4060 Laptop', 'All')[0];
  assert.equal(gpuSlotForChoice(laptop, 4, 0).customVramGB, undefined);
  const preset = getGpuPreset('rtx-5060-ti-16');
  const smaller = gpuVariants(preset).find((v) => v.vramGB === 8)!;
  assert.equal(gpuSlotForChoice(smaller, 4, 0).gpuId, 'rtx-5060-ti-8');
  const slot = {
    gpuId: preset.id,
    isDisplayPrimary: false,
    customBandwidthGBs: 200,
    linkType: 'pcie3_x4' as const,
  };
  assert.deepEqual(gpuSlotForChoice(gpuChoice(preset, 10), 4, 0, slot), {
    ...slot,
    customVramGB: 10,
  });
});

test('removing the display card restores the slot link and display reserve for the remaining GPU', () => {
  const card = gpuChoice(getGpuPreset('rtx-3060-12'));
  const first = gpuSlotForChoice(gpuChoice(getGpuPreset('rtx-4090-24')), 4, 0);
  const second = gpuSlotForChoice(card, 4, 1);
  assert.equal(second.linkType, 'pcie4_x8');
  const remaining = reassignSlots([first, second], 4, 4, 0);
  assert.deepEqual(remaining, [gpuSlotForChoice(card, 4, 0)]);
  assert.equal(
    resolveRigTopology({ ...windows, gpus: remaining }).activeGpuSlots[0].usableVramGB,
    10.9,
  );
  const custom = { ...second, linkType: 'pcie3_x4' as const, customVramGB: 6 };
  assert.deepEqual(reassignSlots([first, custom], 4, 4, 0), [
    { ...custom, isDisplayPrimary: true },
  ]);
});

test('reselecting a CPU family keeps memory overrides and switching families drops them', () => {
  const server: RigSpec = {
    ...windows,
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    hostRamGB: 64,
    cpuOverrides: { ramGen: 'ddr4', channels: 8 },
  };
  const current = selectCpuFamily(server, 'EPYC 7763', 'amd_epyc_server');
  assert.deepEqual(current.cpuOverrides, server.cpuOverrides);
  assert.equal(current.chipLabel, 'EPYC 7763');
  assert.deepEqual(
    selectCpuFamily(server, 'EPYC 7763', 'amd_epyc_server', { channels: 12 }, 'epyc 7763')
      .cpuOverrides,
    server.cpuOverrides,
  );
  assert.equal(
    selectCpuFamily(server, 'EPYC 7763', 'amd_epyc_server', undefined, 'EPYC 9654').cpuOverrides,
    undefined,
  );
  assert.equal(selectCpuFamily(server, 'EPYC 7763', 'ryzen_3000_5000').cpuOverrides, undefined);
});

test('exact memory entry rejects blank, fractional and out-of-range values', () => {
  for (const invalid of ['', ' ', '0', '-1', '4.5', '1e2', '3', '32769'])
    assert.equal(capacityGB(invalid, 32768, 4), undefined);
  for (const valid of ['4', '12', '40', '192', '768', '32768'])
    assert.equal(capacityGB(valid, 32768, 4), Number(valid));
  assert.equal(capacityGB('1', 4096), 1);
  assert.equal(capacityGB('4096', 4096), 4096);
  assert.equal(capacityGB('4097', 4096), undefined);
});

test('the Ryzen 7 5800H uses DDR4 and PCIe 3.0 in both the matcher and a shared laptop setup', () => {
  const match = matchCpuFamilyFromQuery('AMD Ryzen 7 5800H')!;
  assert.equal(match.inferredRamGenOverride, 'ddr4');
  assert.equal(match.inferredPcieGenOverride, 3);
  assert.equal(matchCpuFamilyFromQuery('Ryzen 7 5800X')?.inferredPcieGenOverride, undefined);
  const cpuOverrides = {
    ramGen: match.inferredRamGenOverride,
    hostPcieGen: match.inferredPcieGenOverride,
    channels: 1,
  };
  const slot = gpuSlotForChoice(findGpuChoices('3060 Laptop', 'All')[0], 3, 0);
  const rig = { ...windows, cpuOverrides, gpus: [slot] };
  const query = serializeLabQuery({
    ...DEFAULT_LAB_SETUP,
    setupComplete: true,
    activePresetId: null,
    rig,
  });
  const saved = parseLabQuery(new URLSearchParams(query)).rig;
  assert.equal(saved.osEnv, 'windows_wddm');
  assert.equal(saved.hostRamGB, 16);
  assert.equal(saved.gpus[0].linkType, 'pcie3_x16');
  assert.equal(saved.gpus[0].customVramGB, 6);
  assert.deepEqual(saved.cpuOverrides, cpuOverrides);
  for (const label of [null, 'AMD Ryzen 7 5800H (AMD Ryzen 3000/5000)']) {
    const next = selectCpuFamily(
      saved,
      label,
      saved.cpuFamilyId,
      { hostPcieGen: 3 },
      '5800H (AMD Ryzen 3000/5000)',
    );
    assert.deepEqual(next.cpuOverrides, cpuOverrides);
  }
});

test('saved AI box and cluster edits preserve the Linux environment, custom slots and advanced settings', () => {
  const chip = getGpuPreset('dgx-spark-128');
  for (const osEnv of ['linux_headless', 'linux_desktop'] as const) {
    const rig: RigSpec = {
      ...windows,
      osEnv,
      cpuFamilyId: 'modern_standard',
      hostRamGB: 128,
      storageTier: 'nvme3',
      unifiedOverride: true,
      cpuOverrides: { ramGen: 'lpddr5x', channels: 8, customRamBwGBs: 270 },
      gpus: [
        {
          gpuId: chip.id,
          linkType: 'unified_soc',
          isDisplayPrimary: false,
          customBandwidthGBs: 265,
        },
      ],
    };
    const query = serializeLabQuery({
      ...DEFAULT_LAB_SETUP,
      setupComplete: true,
      activePresetId: null,
      rig,
    });
    const saved = parseLabQuery(new URLSearchParams(query)).rig;
    assert.deepEqual(configureUnifiedRig(saved, chip, chip, 1), saved);
    const pair = configureUnifiedRig(saved, chip, chip, 2);
    assert.equal(pair.osEnv, osEnv);
    assert.equal(pair.hostRamGB, 256);
    assert.deepEqual(pair.gpus[0], saved.gpus[0]);
    assert.deepEqual(pair.cpuOverrides, saved.cpuOverrides);
    assert.equal(pair.storageTier, saved.storageTier);
    assert.equal(pair.unifiedOverride, true);
    assert.deepEqual(configureUnifiedRig(pair, chip, chip, 2, 'nic_200g'), {
      ...pair,
      clusterInterconnect: 'nic_200g',
    });
    assert.equal(configureUnifiedRig(saved, chip, getGpuPreset('strix-halo-64'), 1).osEnv, osEnv);
  }
  assert.equal(vramGB('11.5'), 11.5);
  assert.equal(vramGB('4096.5'), undefined);
});
