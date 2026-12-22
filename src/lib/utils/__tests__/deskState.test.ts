// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { getGpuPreset } from '../llmVramEngine';
import { RIG_ARCHETYPE_PRESETS } from '../rigSolver';
import { resolveRigTopology } from '../rigPhysicsEngine';
import {
  defaultRig,
  emptySlots,
  fullSlots,
  missingParts,
  withInstalled,
  withoutPart,
} from '../../../components/tools/rig-lab/deskState';
import {
  hostGen,
  installCard,
  installUnified,
  pcFromUnified,
} from '../../../components/tools/rig-lab/partsActions';
import { findGpuChoices } from '../../../components/tools/rig-lab/rigSetupHardware';

const card = findGpuChoices('RTX 5090', 'Desktop')[0];
const strix = getGpuPreset('strix-halo-128');
const spark = getGpuPreset('dgx-spark-128');
const mixedRig = RIG_ARCHETYPE_PRESETS.find((p) => p.id === 'frankenstein-4090-3060')!.rig;
const mac = RIG_ARCHETYPE_PRESETS.find((p) => p.id === 'mac-studio-m4-max-128')!.rig;

test('an empty GPU slot needs a compute choice, while explicit CPU-only needs no card', () => {
  assert.deepEqual(missingParts(emptySlots, 'ram'), ['gpu', 'os', 'cpu', 'ram']);
  const cpu = withInstalled(emptySlots, 'gpu', defaultRig, defaultRig);
  assert.equal(cpu.rig.gpus.length, 0);
  assert.deepEqual(missingParts(cpu.slots, 'device'), ['os', 'cpu', 'ram']);
  const ready = { ...cpu.slots, os: true, cpu: true, ram: true };
  assert.deepEqual(missingParts(ready, 'ram'), []);
  assert.deepEqual(missingParts(ready, 'ssd'), ['storage']);
  const drive = withInstalled(ready, 'storage', cpu.rig, cpu.rig);
  assert.deepEqual(missingParts(drive.slots, 'ssd'), []);
  assert.deepEqual(missingParts(withoutPart(drive.rig, drive.slots, 'gpu', 0, 4).slots, 'ram'), [
    'gpu',
  ]);
});

test('ordinary PC and unified AI box both need an OS unless one was explicitly selected', () => {
  const pc = installCard(defaultRig, card, 0);
  const pcState = withInstalled(emptySlots, 'gpu', pc, defaultRig);
  assert.deepEqual(missingParts(pcState.slots, 'ram'), ['os', 'cpu', 'ram']);
  const aiRig = installUnified(pc, null, strix);
  const ai = withInstalled(pcState.slots, 'gpu', aiRig, pc);
  assert.deepEqual(missingParts(ai.slots, 'ram'), ['os']);
  assert.deepEqual(missingParts(ai.slots, 'ssd'), ['os', 'storage']);
  for (const osEnv of ['windows_wddm', 'linux_desktop', 'linux_headless'] as const) {
    const installed = withInstalled(fullSlots, 'gpu', aiRig, { ...pc, osEnv });
    assert.equal(installed.rig.osEnv, osEnv);
    assert.deepEqual(installed.slots, fullSlots);
    const nextPc = installCard(pcFromUnified(installed.rig), card, 0);
    const returned = withInstalled(installed.slots, 'gpu', nextPc, installed.rig);
    assert.equal(returned.rig.osEnv, osEnv);
    assert.deepEqual(missingParts(returned.slots, 'ssd'), ['cpu', 'ram']);
  }
});

test('DGX Spark infers Linux but only a confirmed Linux choice follows the user to another rig', () => {
  const candidate = installUnified(defaultRig, null, spark);
  const dgx = withInstalled({ ...emptySlots, os: true }, 'gpu', candidate, defaultRig);
  assert.equal(dgx.rig.osEnv, 'linux_headless');
  assert.equal(dgx.slots.autoOS, true);
  assert.deepEqual(missingParts(dgx.slots, 'ram'), []);
  const drive = withInstalled(dgx.slots, 'storage', { ...dgx.rig, storageTier: 'nvme3' }, dgx.rig);
  const unchanged = withInstalled(drive.slots, 'unified', drive.rig, drive.rig);
  assert.equal(unchanged.slots.autoOS, true);
  const pc = pcFromUnified(drive.rig);
  const switched = withInstalled(drive.slots, 'gpu', pc, drive.rig);
  assert.deepEqual(missingParts(switched.slots, 'ssd'), ['os', 'cpu', 'ram']);
  const ai = installUnified(drive.rig, spark, strix);
  assert.deepEqual(
    missingParts(withInstalled(drive.slots, 'unified', ai, drive.rig).slots, 'ssd'),
    ['os'],
  );
  for (const osEnv of ['linux_desktop', 'linux_headless'] as const) {
    const linux = { ...defaultRig, osEnv };
    const selected = withInstalled({ ...emptySlots, os: true }, 'gpu', candidate, linux);
    assert.equal(selected.rig.osEnv, osEnv);
    assert.equal(selected.slots.os, true);
    assert.ok(!selected.slots.autoOS);
    const confirmed = { ...drive.slots, autoOS: false };
    const returned = withInstalled(confirmed, 'gpu', pc, { ...drive.rig, osEnv });
    assert.equal(returned.rig.osEnv, osEnv);
    assert.deepEqual(missingParts(returned.slots, 'ssd'), ['cpu', 'ram']);
  }
});

test('Mac fills its own CPU, RAM and OS and keeps storage through platform replacement or removal', () => {
  const previous = { ...mixedRig, storageTier: 'nvme3' as const, electricityUsdPerKwh: 0.21 };
  const apple = installUnified(previous, null, getGpuPreset(mac.gpus[0].gpuId));
  const installed = withInstalled(fullSlots, 'gpu', apple, previous);
  assert.equal(installed.rig.osEnv, 'macos_metal');
  assert.deepEqual(installed.slots, fullSlots);
  assert.deepEqual(missingParts(withInstalled(emptySlots, 'gpu', mac, defaultRig).slots, 'ssd'), [
    'storage',
  ]);
  for (const newRig of [pcFromUnified(apple), installCard(pcFromUnified(apple), card, 0)]) {
    const returned = withInstalled(installed.slots, 'gpu', newRig, installed.rig);
    assert.notEqual(returned.rig.osEnv, 'macos_metal');
    assert.deepEqual(missingParts(returned.slots, 'ssd'), ['os', 'cpu', 'ram']);
    assert.equal(returned.rig.storageTier, 'nvme3');
  }
  const removed = withoutPart(installed.rig, installed.slots, 'unified', 0, 4);
  assert.deepEqual(removed.slots, { ...emptySlots, storage: true });
  assert.equal(removed.rig.storageTier, 'nvme3');
  assert.equal(removed.rig.electricityUsdPerKwh, 0.21);
  assert.deepEqual(removed.rig.gpus, []);
});

test('removing the primary card promotes the next GPU and reassigns its inferred link', () => {
  const next = withoutPart(mixedRig, fullSlots, 'gpu', 0, hostGen(mixedRig));
  assert.equal(mixedRig.gpus.length, 2);
  assert.equal(next.slots.gpu, true);
  assert.deepEqual(next.rig.gpus, [
    { gpuId: 'rtx-3060-12', linkType: 'pcie4_x16', isDisplayPrimary: true },
  ]);
  assert.equal(resolveRigTopology(next.rig).activeGpuSlots[0].slotIndex, 0);
  const empty = withoutPart(next.rig, next.slots, 'gpu', 0, hostGen(next.rig));
  assert.equal(empty.rig.gpus.length, 0);
  assert.deepEqual(missingParts(empty.slots, 'ram'), ['gpu']);
});
