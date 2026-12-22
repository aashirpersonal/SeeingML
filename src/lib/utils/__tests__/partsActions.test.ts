// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  getGpuPreset,
  getCpuFamily,
  matchCpuFamilyFromQuery,
  PCIE_HOST_LINKS,
} from '../llmVramEngine';
import { DEFAULT_LAB_SETUP } from '../rigLabQuery';
import {
  availableLink,
  installCard,
  installCpu,
  installUnified,
  nodeCounts,
  pcFromUnified,
} from '../../../components/tools/rig-lab/partsActions';
import {
  configureUnifiedRig,
  findGpuChoices,
} from '../../../components/tools/rig-lab/rigSetupHardware';

const blank = { ...DEFAULT_LAB_SETUP.rig, osEnv: 'windows_wddm' as const };
const laptop = findGpuChoices('3060', 'Laptop')[0];
const desktop = findGpuChoices('4090', 'Desktop')[0];

test('installing a CPU after a GPU or memory preserves the selected parts and corrects PCIe', () => {
  const ramFirst = { ...blank, hostRamGB: 16, cpuOverrides: { channels: 1 } };
  const match = matchCpuFamilyFromQuery('Ryzen 7 5800H')!;
  const cpu = installCpu(
    installCard(ramFirst, laptop, 0),
    false,
    null,
    match.family,
    match,
    '5800H',
  );
  assert.equal(cpu.chipLabel, '5800H');
  assert.equal(cpu.rig.cpuOverrides?.channels, 1);
  assert.equal(cpu.rig.hostRamGB, 16);
  assert.equal(cpu.rig.cpuOverrides?.ramGen, 'ddr4');
  assert.equal(cpu.rig.gpus[0].linkType, 'pcie3_x16');
  assert.equal(cpu.rig.gpus[0].customVramGB, 6);
  assert.deepEqual(
    cpu.rig,
    installCard(installCpu(ramFirst, false, null, match.family, match, '5800H').rig, laptop, 0),
  );
  assert.deepEqual(
    PCIE_HOST_LINKS.filter(
      (l) => availableLink(cpu.rig, laptop.preset, l) && !l.isExternalEgpu,
    ).map((l) => l.id),
    ['pcie3_x16', 'pcie3_x8', 'pcie3_x4'],
  );
});

test('GPU installation never creates gaps or exceeds the slot limit', () => {
  const gpu = installCard(blank, desktop, 3);
  assert.equal(gpu.gpus.length, 1);
  const two = installCard(gpu, laptop, 1);
  assert.equal(two.gpus[0].isDisplayPrimary, true);
  assert.equal(two.gpus[1].isDisplayPrimary, false);
  const replaced = installCard(two, desktop, 1);
  assert.equal(replaced.gpus.length, 2);
  assert.deepEqual(replaced.gpus[0], gpu.gpus[0]);
  const eight = { ...two, gpus: Array(8).fill(gpu.gpus[0]) };
  assert.equal(installCard(eight, laptop, 8), eight);
  const cpu = installCpu(replaced, true, '5800H', getCpuFamily('intel_core_12_14_ultra'));
  assert.equal(cpu.chipLabel, null);
});

test('an integrated chip replaces discrete components, constrains clusters and can return to a blank PC', () => {
  const mac = getGpuPreset('mac-m4-16');
  const spark = getGpuPreset('dgx-spark-128');
  const rig = {
    ...installCard(blank, desktop, 0),
    storageTier: 'nvme3' as const,
    electricityUsdPerKwh: 0.24,
  };
  const apple = installUnified(rig, null, mac);
  assert.equal(apple.hostRamGB, 16);
  assert.equal(apple.osEnv, 'macos_metal');
  assert.deepEqual(
    apple.gpus.map((g) => g.gpuId),
    [mac.id],
  );
  assert.deepEqual(nodeCounts(spark), [1, 2, 3, 4]);
  const cluster = configureUnifiedRig(apple, mac, mac, 4);
  const dgx = installUnified(cluster, mac, spark);
  assert.equal(dgx.osEnv, 'linux_headless');
  assert.equal(dgx.gpus.length, 1);
  assert.deepEqual(pcFromUnified(dgx), {
    ...blank,
    storageTier: 'nvme3',
    electricityUsdPerKwh: 0.24,
  });
});
