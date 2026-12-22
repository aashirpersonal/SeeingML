// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useMemo, useState } from 'react';
import {
  calculatorFitOptions,
  calculatorSpeed,
  compareCalculatorFormats,
  needsRamCheck,
  type CalculatorFix,
} from '@lib/utils/calculatorAlternatives';
import { calculatorMemorySplit } from '@lib/utils/calculatorPlacement';
import { GIB } from '@lib/inference/residentMemory';
import { round2, type CalculatorState, type VramBreakdown } from '@lib/utils/llmVramEngine';
import { ToolIcon } from './ToolControls';
import './calculator-alternatives.css';

interface OptionsProps {
  state: CalculatorState;
  current: VramBreakdown;
  pool: string;
  apply: (patch: Partial<CalculatorState>, label: string) => void;
}

function delta(change: number) {
  if (!change) return '0';
  return (change > 0 ? '+' : '−') + Math.abs(change);
}

function marginLabel(estimate: VramBreakdown) {
  if (estimate.hostMemory?.status === 'oom') {
    return (
      (round2(Math.abs(estimate.hostMemory.marginBytes!) / GIB) || '<0.01') + ' GiB short in RAM'
    );
  }
  if (estimate.status === 'oom') {
    const device = estimate.devicePlan ? ' on GPU ' + (estimate.devicePlan.limitingSlot + 1) : '';
    return (estimate.overflowGB || '<0.01') + ' GiB short' + device;
  }
  const free = estimate.headroomGB + ' GiB free';
  if (estimate.devicePlan) return free + ' on GPU ' + (estimate.devicePlan.limitingSlot + 1);
  return free;
}

export function CalculatorComparison({ state, current, pool, apply }: OptionsProps) {
  const [open, setOpen] = useState(false);
  const [kind, setKind] = useState<'weights' | 'cache'>('weights');
  const file = current.resolvedModel.gguf;
  const selectedKind = file ? 'cache' : kind;
  const comparison = useMemo(
    () => (open ? compareCalculatorFormats(state, current, selectedKind) : null),
    [open, state, current, selectedKind],
  );
  return (
    <details className="calc-compare" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>{file ? 'Compare KV cache formats' : 'Compare weight and cache formats'}</summary>
      {comparison && (
        <>
          {!file && (
            <div className="tw-segments" role="group" aria-label="Format to compare">
              <button
                type="button"
                aria-pressed={kind === 'weights'}
                onClick={() => setKind('weights')}
              >
                Weights
              </button>
              <button
                type="button"
                aria-pressed={kind === 'cache'}
                onClick={() => setKind('cache')}
              >
                KV cache
              </button>
            </div>
          )}
          <p className="tw-note">
            Changes from{' '}
            {selectedKind === 'weights'
              ? current.effectiveQuantLabel
              : state.kvPrecisionId.toUpperCase()}{' '}
            at the same workload. Lower precision can reduce quality.
          </p>
          <div className="calc-columns" aria-hidden="true">
            <span>Format</span>
            <span>{pool} · GiB</span>
            <span>Est. tok/s{state.batchSize > 1 && ' per user'}</span>
          </div>
          {comparison.rows.map(
            ({ id, selected, label, patch, estimate, speed, deltaGiB, deltaSpeed }) => {
              const unavailable = estimate.unsupportedReason;
              const oom = estimate.status === 'oom';
              return (
                <button
                  key={id}
                  type="button"
                  className="calc-columns calc-selection"
                  data-tone={estimate.status}
                  disabled={!!unavailable}
                  aria-pressed={selected}
                  onClick={() =>
                    !selected &&
                    apply(patch, label + (selectedKind === 'weights' ? ' weights' : ' cache'))
                  }
                >
                  <span>
                    <strong>
                      {selected && <ToolIcon name="check" />}
                      {label}
                    </strong>
                    <small>{unavailable ?? marginLabel(estimate)}</small>
                  </span>
                  {!unavailable && (
                    <>
                      <span>
                        {estimate.totalVramGB}
                        <span className="sr-only"> GiB {pool}</span>
                        {!selected && (
                          <small>
                            {delta(deltaGiB)}
                            <span className="sr-only"> GiB change</span>
                          </small>
                        )}
                      </span>
                      <span>
                        {oom ? 'No fit' : (speed ?? '—')}
                        {speed !== null && <span className="sr-only"> tok/s per user</span>}
                        {!selected && deltaSpeed !== null && (
                          <small>
                            {delta(deltaSpeed)}
                            <span className="sr-only"> tok/s change</span>
                          </small>
                        )}
                      </span>
                    </>
                  )}
                </button>
              );
            },
          )}
          {comparison.rows.some(({ estimate }) => needsRamCheck(estimate)) && (
            <p className="tw-note">Enter system RAM beside the result to check host capacity.</p>
          )}
          {comparison.unavailable.length > 0 && (
            <details>
              <summary>Why are other formats unavailable?</summary>
              {comparison.unavailable.map((reason) => (
                <p className="tw-note" key={reason}>
                  {reason}
                </p>
              ))}
            </details>
          )}
        </>
      )}
    </details>
  );
}

export function CalculatorRecovery({ id, state, current, apply }: OptionsProps & { id: string }) {
  const { local, hardware } = useMemo(() => calculatorFitOptions(state, current), [state, current]);
  const compresses = ({ next, estimate }: CalculatorFix) =>
    state.mode === 'inference' &&
    (estimate.effectiveBpw < current.effectiveBpw ||
      (estimate.kvCacheGB < current.kvCacheGB && next.kvPrecisionId !== state.kvPrecisionId));
  const offloads = ({ next }: CalculatorFix) => next.offloadLayers > state.offloadLayers;
  const [first, ...more] = local.length ? local : hardware;
  const otherHardware = local.length ? hardware : [];
  const remaining = more.length + otherHardware.length;
  function option(fix: CalculatorFix) {
    const { estimate, label, next } = fix;
    const speed = calculatorSpeed(next, estimate);
    const lowerPrecision = compresses(fix);
    const offload = offloads(fix);
    const { ramGiB, ssdGiB, spillGiB, unknownRam } = calculatorMemorySplit(next, estimate);
    const memory = estimate.isCpuOnlySystem
      ? 'system RAM'
      : estimate.isUnifiedSystem
        ? 'unified'
        : 'VRAM';
    return (
      <div key={label} className="calc-fix">
        <div>
          <strong>{label}</strong>
          <p>
            {estimate.totalVramGB} / {estimate.usableGpuCapacityGB} GiB {memory} ·{' '}
            {marginLabel(estimate)}
            {speed !== null && (
              <>
                {' '}
                · ~{speed} tok/s{next.batchSize > 1 && ' per user'}
              </>
            )}
          </p>
          {(ramGiB > 0 || ssdGiB > 0) && (
            <p>
              {ramGiB > 0 && ramGiB + ' GiB system RAM'}
              {unknownRam && ' · Check available RAM'}
              {ssdGiB > 0 && (ramGiB > 0 ? ' · ' : '') + ssdGiB + ' GiB on SSD'}
            </p>
          )}
          {(lowerPrecision || offload || spillGiB > 0) && (
            <p className="calc-cost">
              {lowerPrecision && 'Lower precision can reduce quality. '}
              {spillGiB > 0
                ? 'SSD reads can slow generation considerably.'
                : offload && 'CPU offload can slow generation.'}
            </p>
          )}
        </div>
        <button
          type="button"
          className={fix === first ? 'tw-primary' : 'tw-action tw-bordered'}
          aria-label={'Apply ' + label}
          onClick={() => apply(fix.patch, label)}
        >
          Apply
        </button>
      </div>
    );
  }
  return (
    <section id={id} tabIndex={-1} className="calc-recovery" aria-label="Make it fit">
      <h3>
        <ToolIcon name="settings" />
        Make it fit
        {first && <span>{local.length ? 'On this hardware' : 'Hardware change'}</span>}
      </h3>
      {first ? (
        option(first)
      ) : (
        <p className="tw-note">
          No tested setting fits this model. Try a smaller model or more memory.
        </p>
      )}
      {remaining > 0 && (
        <details>
          <summary>
            <span>
              {!more.length
                ? 'Compare other hardware (' + remaining + ')'
                : 'Compare ' + remaining + ' more ' + (remaining === 1 ? 'option' : 'options')}
            </span>
            <ToolIcon name="down" />
          </summary>
          {more.map(option)}
          {more.length > 0 && otherHardware.length > 0 && <h4>Requires different hardware</h4>}
          {otherHardware.map(option)}
        </details>
      )}
    </section>
  );
}
