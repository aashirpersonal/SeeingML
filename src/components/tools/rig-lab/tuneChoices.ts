// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { formatIssue, precisionIssue } from '@lib/inference/compatibility';
import { llamaPlanIssue } from '@lib/inference/llamaLayers';
import { LAB_QUANT_FORMATS, getLabQuantFormat } from '@lib/utils/llmVramEngine';
import type { RigSimulationResult, RigSpec } from '@lib/utils/rigPhysicsEngine';
import {
  getAllowedKvPrecisionsForEngineOnRig,
  getAllowedQuantsForEngineOnRig,
} from '@lib/utils/rigSolver';
import { simulateTunedRun, type TuneOptions } from './tuneFormats';

// Keep solver imports in the lazy inspector. A compatible but oversized choice
// is still an experiment the reader can select, even when search would omit it.
export function buildTuneChoices(rig: RigSpec, base: RigSimulationResult, options: TuneOptions) {
  const { topology, model, engine } = base;
  const automatic = simulateTunedRun(rig, model, base, { ...options, pinnedQuantId: null });
  const formats = getAllowedQuantsForEngineOnRig(topology, engine, model);
  const candidates: RigSimulationResult[] = [];
  const unavailable = new Map<string, string[]>();
  const block = (label: string, reason: string) => {
    const group = unavailable.get(reason) ?? [];
    group.push(label);
    unavailable.set(reason, group);
  };
  if (!model.gguf && !model.basalt) {
    for (const id of formats) {
      const sim = simulateTunedRun(rig, model, base, { ...options, pinnedQuantId: id });
      if (!sim.engineCompatible) {
        block(
          getLabQuantFormat(id).shortLabel,
          sim.unsupportedReason ?? 'Unverified on this setup.',
        );
      } else {
        candidates.push(sim);
      }
    }
    for (const format of LAB_QUANT_FORMATS) {
      if (format.id === 'fp32' || formats.includes(format.id)) continue;
      const issue = !engine.supportedQuantFamilies.includes(format.quantFamily)
        ? engine.shortLabel + ' does not support these weight formats.'
        : (formatIssue(engine, format, undefined, model, topology.backendMode) ??
          precisionIssue(base.usedPrecision, format.id, undefined, model.nativeQuantId) ??
          'Unavailable for this checkpoint and runtime.');
      block(format.shortLabel, issue);
    }
  }
  const cache = getAllowedKvPrecisionsForEngineOnRig(topology, engine, model).filter((id) => {
    const issue =
      id === 'fp8' && !base.usedPrecision.supportsFp8
        ? 'FP8 cache support is unverified on the participating devices.'
        : engine.id === 'llamacpp'
          ? llamaPlanIssue(model, id)
          : null;
    if (issue) block(id.toUpperCase() + ' cache', issue);
    return !issue;
  });
  return { automatic, candidates, unavailable, cache };
}
