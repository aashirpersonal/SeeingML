// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { parseLabQuery, serializeLabQuery } from '../rigLabQuery';
import { resolveRigTopology } from '../rigPhysicsEngine';
import {
  capacityOnly,
  contextName,
  hardwareName,
} from '../../../components/tools/rig-lab/labWorkflow';
import { contextOptions } from '../../../components/tools/rig-lab/tuneFormats';

const laptop =
  'v=1&mode=rank&gpus=rtx-3060-12@pcie3_x16@1@6&os=windows_wddm&cpu=ryzen_3000_5000&pg=3&rg=ddr4&ram=16';
const parse = (link: string) => parseLabQuery(new URLSearchParams(link));

test('Long context presets stay compact and distinct from exact custom lengths', () => {
  const lengths = contextOptions(2097152, 262400).filter((length) => length >= 131072);
  assert.deepEqual(lengths.map(contextName), [
    '128K',
    '256K',
    '262,400 tokens',
    '512K',
    '1M',
    '2M',
  ]);
  assert.equal(contextName(1048577), '1,048,577 tokens');
  for (const length of lengths) {
    const link = serializeLabQuery(parse(laptop + '&ctx=' + length));
    assert.equal(new URLSearchParams(link).get('ctx'), String(length));
    assert.equal(parse(link).targetContext, length);
  }
});

test('The laptop capacity follows the ranked setup through share and restore', () => {
  const setup = parse(laptop + '&task=coding&goal=max_speed&memory=ram&batch=4&ctx=24579');
  const restored = parse(serializeLabQuery(setup));
  assert.deepEqual(restored, setup);
  const topology = resolveRigTopology(restored.rig);
  assert.equal(capacityOnly(restored.rig), true);
  assert.equal(hardwareName(topology), 'RTX 3060 Laptop (6 GB)');
  assert.equal(topology.activeGpuSlots[0].rawVramGB, 6);
  assert.equal(contextName(restored.targetContext), '24,579 tokens');
  assert.equal(restored.selectedRecipeRole, 'max_speed');
  assert.equal(restored.memoryPreference, 'ram');
  assert.equal(restored.useCase, 'coding');
});

test('Distinct capacities are not grouped as identical cards and ordinary cards keep their speed profile', () => {
  const mixed = parse(laptop.replace('&os=', ',rtx-3060-12@pcie3_x8@0&os='));
  assert.equal(hardwareName(resolveRigTopology(mixed.rig)), 'RTX 3060 Laptop (6 GB) + 1 more');
  const standard = parse(laptop.replace('@1@6', '@1'));
  assert.equal(capacityOnly(standard.rig), false);
  assert.equal(hardwareName(resolveRigTopology(standard.rig)), 'RTX 3060 (12 GB)');
  assert.equal(hardwareName(resolveRigTopology(parse('gpus=none&ram=32').rig)), 'CPU only');
});

test('Unspecified legacy workloads keep all placements, invalid shared options are rejected', () => {
  const previous = parse(laptop);
  assert.equal(previous.useCase, 'general');
  assert.equal(previous.memoryPreference, 'ssd');
  assert.equal(previous.selectedRecipeRole, 'balanced');
  for (const param of ['task=other', 'memory=cloud', 'goal=bogus', 'ctx=999', 'batch=65'])
    assert.throws(() => parse(laptop + '&' + param), /Cannot restore/);
});
