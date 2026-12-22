// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { formatContextLabel, round1, round2 } from '@lib/utils/llmVramEngine';
import type { RigSimulationResult } from '@lib/utils/rigPhysicsEngine';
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
  return spec ? weights + ', ' + cache + ' and ' + spec : weights + ' and ' + cache;
}

function firstToken(seconds: number) {
  if (seconds > 0 && seconds < 1) return Math.max(1, Math.round(seconds * 1000)) + ' ms';
  return round2(seconds) + ' s';
}

export function ResultMetrics({
  sim,
  memoryOnly,
  capacity,
  faster,
  select,
  tune,
  manual,
}: {
  sim: RigSimulationResult;
  memoryOnly: boolean;
  capacity: boolean;
  faster: RigSimulationResult | null;
  select: (next: RigSimulationResult) => void;
  tune: () => void;
  manual: boolean;
}) {
  const {
    topology,
    totalVramUsedGB: used,
    usableVramPoolGB: total,
    estimatedTokPerSec: speed,
  } = sim;
  const pool = topology.isCpuOnlyRig ? 'RAM' : topology.isUnifiedRig ? 'Unified memory' : 'VRAM';
  const perUser = (sim.config.batchSize ?? 1) > 1;
  const percent = Math.min(100, Math.max(0, (100 * used) / Math.max(0.01, total)));
  return (
    <>
      <button type="button" className="ds-spec" onClick={tune} title="Tune the current setup">
        <span>
          <strong>{sim.engine.shortLabel}</strong> with {method(sim)}
        </span>
        <DeskIcon name="tune" size={15} />
      </button>
      <dl className="ds-metrics" role="status">
        {!memoryOnly && (
          <div className="ds-rate">
            <dt>
              <DeskIcon name="bolt" size={14} />
              {faster ? 'Estimated speed' : 'Fastest estimate'}
              {perUser ? ' per user' : ''}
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
            with {method(faster)}.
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
