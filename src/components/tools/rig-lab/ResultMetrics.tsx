// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useId, useState } from 'react';
import { formatContextLabel, round1, round2 } from '@lib/utils/llmVramEngine';
import { classifyRigPlacement, type RigSimulationResult } from '@lib/utils/rigPhysicsEngine';
import { supportsArcBuild } from '@lib/utils/rigPlatform';
import { ARC_DPAS_BUILD } from '@lib/inference/arcPerformance';
import { contextName } from './labWorkflow';
import { DeskIcon } from './DeskIcon';

function method(sim: RigSimulationResult) {
  const { effectiveMode } = sim.speculative;
  const spec =
    effectiveMode === 'dflash'
      ? sim.engine.speculative.supportsDflash2
        ? 'DFlash2'
        : 'DFlash'
      : effectiveMode === 'mtp'
        ? 'MTP'
        : '';
  const weights = sim.effectiveQuantLabel;
  const cache = sim.config.kvPrecisionId.toUpperCase() + ' KV cache';
  const recipe = spec ? weights + ', ' + cache + ' and ' + spec : weights + ' and ' + cache;
  if (sim.engine.id !== 'llamacpp' || !sim.moeOffloadLayersUsed) return recipe;
  return recipe + (sim.topology.rig.cpuExpertLayers === 'gate'
    ? ' · Expert gates on CPU'
    : ' · CPU experts in ' + sim.moeOffloadLayersUsed + '/' + sim.model.layers + ' layers');
}

function firstToken(seconds: number) {
  if (seconds > 0 && seconds < 1) return Math.max(1, Math.round(seconds * 1000)) + ' ms';
  return round2(seconds) + ' s';
}

function deviceUse(sim: RigSimulationResult) {
  const { topology, usedSlotIndices: slots } = sim;
  const total = topology.activeGpuSlots.length;
  if (total < 2) return null;
  if (!slots.length)
    return { label: 'CPU only', scope: 'the CPU', reason: 'The model runs in system RAM.' };

  const unit = topology.isUnifiedRig ? 'node' : 'GPU';
  const scope = slots.length + ' of ' + total + ' ' + unit + 's';
  const label =
    slots.length === total
      ? 'All ' + total + ' ' + unit + 's'
      : (topology.isUnifiedRig ? 'Node' : 'GPU') +
        (slots.length > 1 ? 's ' : ' ') +
        slots.map((index) => index + 1).join(', ') +
        (slots.length === 1 ? ' only' : '');
  const placement = classifyRigPlacement(sim);
  const tensor = sim.devicePlan
    ? sim.devicePlan.kind === 'tensor'
    : sim.parallelismMode === 'tensor_parallel';
  let memory = '';
  if (placement.hasWeightOrExpertSsdSpill) memory = 'Weights also use RAM and SSD storage.';
  else if (placement.kind === 'moe_streaming') memory = 'Some experts stay in RAM.';
  else if (sim.offloadLayersUsed > 0) memory = 'Some layers run on the CPU.';
  else if (sim.ramStreamedKvGB > 0) memory = 'RAM holds part of the KV cache.';
  else if (placement.isSparseTableInSsd) memory = 'The lookup table uses SSD storage.';
  else if (placement.isSparseTableOnlyInRam) memory = 'The lookup table stays in RAM.';
  else if (sim.devicePlan?.hostWeightsBytes || sim.singleLlama)
    memory = 'RAM holds the input embedding.';

  let reason: string;
  if (slots.length > 1) {
    reason = tensor
      ? 'Tensor parallelism splits each layer across these ' + unit + 's.'
      : 'A layer split runs different stages on each ' + unit + '.';
  } else if (placement.isCoreInVram) {
    reason =
      (memory ? 'Core layers fit here' : 'The model fits here') +
      ', avoiding transfers between ' +
      unit +
      's.';
  } else {
    reason = 'This setup avoids transfers between ' + unit + 's.';
  }
  return { label, scope, reason: memory ? reason + ' ' + memory : reason };
}

function speedCaveat(sim: RigSimulationResult, backend: string) {
  const devices = sim.topology.activeGpuSlots.filter((s) => sim.usedSlotIndices.includes(s.slotIndex));
  if (backend && (sim.model.attentionLayerRatio ?? 1) < 1 && devices.some((s) => s.gpu.vendor === 'intel')) {
    if (supportsArcBuild(sim.topology.rig) && sim.topology.rig.arcBuild === undefined) {
      return 'Arc estimate assumes a current llama.cpp build. Comparing an older run? Match its build number and backend in Tune.';
    }
    return 'Low confidence on Arc. Hybrid model speeds vary with drivers, memory mapping and kernel support.';
  }
  if (devices.some((s) => s.gpu.arch === 'vega')) {
    return 'Legacy AMD estimate. Speed varies with the build, power limit and GPU kernels.';
  }
  if (backend && sim.moeOffloadLayersUsed) {
    const { channels, effectiveHostRamBwGBs } = sim.topology;
    return `CPU expert estimate assumes ${Math.round(effectiveHostRamBwGBs)} GB/s across ${channels} memory ${channels === 1 ? 'channel' : 'channels'}. Thread count also affects speed.`;
  }
  if (backend.startsWith('SYCL')) {
    return 'Long prompts are sensitive to the SYCL attention kernel. Match your build in Tune.';
  }
  if (backend === 'Vulkan') return 'Generic Vulkan estimate. Speed depends on the build and driver.';
  return null;
}

export function ResultMetrics({
  sim,
  memoryOnly,
  capacity,
  faster,
  select,
  tune,
  manual,
  hasComparison,
}: {
  sim: RigSimulationResult;
  memoryOnly: boolean;
  capacity: boolean;
  faster: RigSimulationResult | null;
  select: (next: RigSimulationResult) => void;
  tune: () => void;
  manual: boolean;
  hasComparison: boolean;
}) {
  const {
    topology,
    totalVramUsedGB: used,
    usableVramPoolGB: total,
    estimatedTokPerSec: speed,
  } = sim;
  const [showHelp, setShowHelp] = useState(false);
  const helpId = useId();
  const depth = Math.min(sim.config.promptTokens ?? sim.config.contextLength, sim.config.contextLength);
  const { arcBuild, llamaBackend } = topology.rig;
  const legacy = llamaBackend === 'sycl_legacy' || (arcBuild !== undefined && arcBuild < ARC_DPAS_BUILD);
  const backend = sim.engine.id === 'llamacpp' && sim.resolvedOffloadMode !== 'cpu_only'
    ? ({ cuda: 'CUDA', rocm: 'ROCm', sycl: legacy ? 'SYCL legacy' : 'SYCL', vulkan: 'Vulkan', metal: 'Metal', vulkan_mixed: 'Vulkan', cpu: '' })[topology.backendMode]
    : '';
  const caveat = speedCaveat(sim, backend);
  const fastest = hasComparison && !faster && !sim.model.basalt;
  const usage = deviceUse(sim);
  const alternative = faster && deviceUse(faster);
  const pool = topology.isCpuOnlyRig ? 'RAM' : topology.isUnifiedRig ? 'Unified memory' : 'VRAM';
  const perUser = (sim.config.batchSize ?? 1) > 1;
  const percent = Math.min(100, Math.max(0, (100 * used) / Math.max(0.01, total)));
  return (
    <>
      <button type="button" className="ds-spec" onClick={tune} title="Tune the current setup">
        <span>
          <strong>{sim.engine.shortLabel}{backend && ' · ' + backend}{backend && arcBuild && ' b' + arcBuild}</strong> with {method(sim)}
        </span>
        <DeskIcon name="tune" size={15} />
      </button>
      <dl className="ds-metrics" role="status">
        {!memoryOnly && (
          <div className="ds-rate">
            <dt>
              <button
                type="button"
                className="ds-rate-help"
                aria-controls={helpId}
                aria-expanded={showHelp}
                title="How speed estimates compare with benchmarks"
                onClick={() => setShowHelp((open) => !open)}
              >
                <DeskIcon name="bolt" size={14} />
                {fastest ? 'Fastest estimate' : 'Estimated speed'}
                {perUser ? ' per user' : ''} · prompt {contextName(depth)}
                <DeskIcon name="help" size={13} />
              </button>
            </dt>
            <dd>
              <b key={speed}>{speed.toFixed(1)}</b>
              <small> tok/s</small>
            </dd>
          </div>
        )}
        <div className="ds-response">
          <dt>
            <DeskIcon name={memoryOnly ? 'layers' : 'clock'} size={13} />
            {memoryOnly ? 'Max context' : 'First token'}
          </dt>
          <dd>
            {memoryOnly
              ? formatContextLabel(sim.maxSafeContextTokens)
              : firstToken(sim.ttftSeconds)}
          </dd>
        </div>
        <div className="ds-capacity">
          <dt>{pool} used</dt>
          <dd>
            {round2(used)} / {round2(total)} GiB
            <span aria-hidden="true">
              <i style={{ width: percent + '%' }} />
            </span>
          </dd>
        </div>
      </dl>
      {!memoryOnly && (
        <p className="ds-note" hidden={!showHelp} id={helpId}>
          Output speed is estimated after a {depth.toLocaleString('en-US')}-token prompt.
          Memory reserves {contextName(sim.config.contextLength)} per user. A benchmark’s best decode is its
          fastest run. Prefill measures how fast the engine reads the prompt.
          {sim.speculative.effectiveMode !== 'off' &&
            ' Predictable output can be faster because the model accepts more draft tokens at once.'}
          {sim.engine.id === 'basalt' &&
            sim.coldExpertsGB > 0 &&
            ' As context fills, the KV cache leaves less room for experts on the GPU.'}
        </p>
      )}
      {!memoryOnly && caveat && <p className="ds-note">{caveat}</p>}
      {usage && (
        <p className="ds-device-use">
          <DeskIcon name="chip" size={15} />
          <span>
            <strong>{usage.label}</strong> · {usage.reason}
          </span>
        </p>
      )}
      {perUser && !memoryOnly && (
        <p className="ds-note">
          {round1(sim.batchedTokPerSec)} tok/s total across {sim.config.batchSize} users
        </p>
      )}
      {memoryOnly && (
        <p className="ds-note">
          {capacity
            ? 'Memory only. This capacity has no matching speed profile.'
            : 'Memory estimate only. Import a GGUF file for speed.'}
        </p>
      )}
      {faster && (
        <div className="ds-faster">
          <div>
            <strong>{faster.engine.shortLabel}</strong> is faster at{' '}
            <b>
              {faster.estimatedTokPerSec.toFixed(1)} tok/s{perUser ? ' per user' : ''}
            </b>{' '}
            {alternative && <>on {alternative.scope} </>}with {method(faster)}.
          </div>
          <button type="button" className="ds-text" onClick={() => select(faster)}>
            {faster.engine.id === sim.engine.id
              ? 'Use faster settings'
              : 'Switch to ' + faster.engine.shortLabel}{' '}
            <DeskIcon name="arrow" size={14} />
          </button>
        </div>
      )}
      {!faster && !memoryOnly && !manual && sim.status === 'tight' && (
        <p className="ds-note">Little memory is left for longer prompts or additional users.</p>
      )}
    </>
  );
}
