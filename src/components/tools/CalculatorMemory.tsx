// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  HOST_RAM_OPTIONS,
  STORAGE_TIERS,
  SYSTEM_RAM_TYPES,
  round2,
  type CalculatorState,
  type VramBreakdown,
} from '@lib/utils/llmVramEngine';
import { supportsLookupTableMove } from '@lib/utils/calculatorChoices';
import type { calculatorPlacement } from '@lib/utils/calculatorPlacement';
import { GIB } from '@lib/inference/residentMemory';
import { ToolIcon } from './ToolControls';
import { InfoTip } from './InfoTip';
import './calculator-memory.css';

type Props = {
  state: CalculatorState;
  current: VramBreakdown;
  ramId: string;
  placement: ReturnType<typeof calculatorPlacement>;
  update: (patch: Partial<CalculatorState>, scenarioId?: null, label?: string) => void;
};

export function focusCalculatorSection(id: string) {
  const element = document.getElementById(id);
  element?.focus({ preventScroll: true });
  element?.scrollIntoView({ block: 'start' });
}

export function CalculatorMemorySettings({ state, current, ramId, update, placement }: Props) {
  const discrete = !current.isCpuOnlySystem && !current.isUnifiedSystem;
  const capacity =
    state.mode === 'inference' &&
    discrete &&
    (placement.hostPoolGiB > 0 ||
      current.status === 'oom' ||
      current.isMoeStreamingMode ||
      current.singleLlama ||
      current.devicePlan?.host);
  const table =
    current.sparseTableGB > 0 &&
    !current.isMoeStreamingMode &&
    (state.mode === 'inference'
      ? supportsLookupTableMove(state.runtime, discrete)
      : discrete && state.mode !== 'full_ft');
  const streaming = current.isMoeStreamingMode;
  const storage = current.showStorageTierSelector;
  const ramType = current.showRamTypeSelector;
  if (!(capacity || table || ramType || storage || streaming)) return null;
  return (
    <div className="calc-memory-settings">
      {(capacity || ramType || storage) && (
        <div className="tw-fields">
          {capacity && (
            <div className="tw-field">
              <div>
                <label htmlFor={ramId}>System RAM</label>
                <InfoTip
                  label="Installed memory"
                  body="Choose your computer’s total RAM. The estimate accounts for memory reserved by the operating system where applicable."
                />
              </div>
              <select
                id={ramId}
                value={state.hostRamGB}
                onChange={(e) => update({ hostRamGB: Number(e.target.value) })}
              >
                {!HOST_RAM_OPTIONS.includes(state.hostRamGB) && (
                  <option value={state.hostRamGB}>{state.hostRamGB} GiB</option>
                )}
                {HOST_RAM_OPTIONS.map((ram) => (
                  <option key={ram} value={ram}>
                    {ram ? ram + ' GiB' : 'Not set'}
                  </option>
                ))}
              </select>
            </div>
          )}
          {ramType && (
            <label>
              RAM type
              <select
                value={state.ramType}
                onChange={(e) => update({ ramType: e.target.value as CalculatorState['ramType'] })}
              >
                {SYSTEM_RAM_TYPES.map((ram) => (
                  <option key={ram.id} value={ram.id}>
                    {ram.shortLabel}
                  </option>
                ))}
              </select>
            </label>
          )}
          {storage && (
            <label>
              Storage
              <select
                value={state.storageType}
                onChange={(e) =>
                  update({ storageType: e.target.value as CalculatorState['storageType'] })
                }
              >
                {STORAGE_TIERS.map((tier) => (
                  <option key={tier.id} value={tier.id}>
                    {tier.shortLabel}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
      )}
      {ramType && state.ramType === 'ddr3' && (
        <p className="tw-note">Older DDR3 systems can take longer to process prompts.</p>
      )}
      {table && (
        <label className="calc-table-choice">
          <input
            type="checkbox"
            checked={state.offloadTables}
            onChange={(e) => update({ offloadTables: e.target.checked })}
          />
          Move lookup tables to {discrete ? 'RAM' : 'SSD'} ({round2(current.sparseTableGB)} GiB)
        </label>
      )}
      {streaming && (
        <div className="tw-between calc-streaming">
          <span>Expert streaming</span>
          <button
            type="button"
            className="tw-action"
            onClick={() =>
              update(
                state.runtime === 'strata'
                  ? { runtime: 'llamacpp', kvStreaming: false }
                  : { llamaMoeCache: false },
                null,
                'Turn off expert streaming',
              )
            }
          >
            {state.runtime === 'strata' ? 'Switch to llama.cpp' : 'Turn off'}
          </button>
        </div>
      )}
    </div>
  );
}

export function CalculatorHostMemory({
  state,
  current,
  ramId,
  placement,
  update,
  resultId,
}: Props & { resultId: string }) {
  const { hostPoolGiB, ramGiB, ssdGiB, spillGiB, tableGiB, unknownRam, recommendedRamGiB } =
    placement;
  const host = current.hostMemory;
  const streaming = current.isMoeStreamingActive;
  const total = round2(hostPoolGiB + tableGiB);
  if (!total && !(host?.requiredBytes && !current.isCpuOnlySystem && !current.isUnifiedSystem))
    return null;
  const setRam = unknownRam && state.mode === 'inference' && (
    <button
      type="button"
      className="tw-action tw-bordered"
      onClick={() => focusCalculatorSection(ramId)}
    >
      Set system RAM
    </button>
  );
  if (!streaming && !ssdGiB) {
    return (
      <div className="tw-host">
        <div>
          <strong>{unknownRam ? 'Check system RAM' : 'System RAM'}</strong>
          <p>
            {ramGiB || '<0.01'} GiB required
            {host?.usableBytes != null
              ? ' / ' + round2(host.usableBytes / GIB) + ' GiB usable'
              : unknownRam
                ? ' · Capacity unknown'
                : state.hostRamGB > 0 && ' / ' + state.hostRamGB + ' GiB installed'}
          </p>
        </div>
        {setRam}
      </div>
    );
  }
  return (
    <section className="calc-placement" aria-label="Memory outside the GPU">
      <h3>
        {streaming
          ? 'Expert streaming'
          : hostPoolGiB
            ? 'System memory and storage'
            : 'Storage for lookup tables'}
        <span>
          {total} GiB {hostPoolGiB ? 'outside VRAM' : 'on SSD'}
        </span>
      </h3>
      {streaming && (
        <p>
          Cached copies on the GPU can handle about {Math.round(current.expertCacheHitRate * 100)}%
          of expert requests.
        </p>
      )}
      {hostPoolGiB > 0 && !unknownRam && (
        <div className="calc-pool-bar" aria-hidden="true">
          <i style={{ width: (ramGiB / total) * 100 + '%' }} />
        </div>
      )}
      {hostPoolGiB > 0 && (
        <dl>
          <div>
            <dt>System RAM</dt>
            <dd>
              {ramGiB} GiB{' '}
              {unknownRam ? 'needed' : <small>of {state.hostRamGB} GiB installed</small>}
            </dd>
          </div>
          {!unknownRam && (
            <div>
              <dt>SSD</dt>
              <dd>{ssdGiB} GiB</dd>
            </div>
          )}
        </dl>
      )}
      {tableGiB > 0 && hostPoolGiB > 0 && (
        <p>
          {tableGiB} GiB of lookup tables {unknownRam ? 'can be read from' : 'are on'} SSD.
        </p>
      )}
      {unknownRam && (
        <div className="tw-host">
          <p>Set your RAM capacity to check whether the model needs the SSD.</p>
          {setRam}
        </div>
      )}
      {spillGiB > 0 && (
        <div className="calc-slow">
          <ToolIcon name="warn" />
          <div>
            <strong>SSD reads can slow generation.</strong>
            <p>{spillGiB} GiB won’t fit in usable RAM.</p>
          </div>
          {recommendedRamGiB && (
            <button
              type="button"
              className="tw-action tw-bordered"
              onClick={() => {
                update(
                  { hostRamGB: recommendedRamGiB },
                  null,
                  'Simulate ' + recommendedRamGiB + ' GiB RAM',
                );
                requestAnimationFrame(() => focusCalculatorSection(resultId));
              }}
            >
              Simulate {recommendedRamGiB} GiB RAM <ToolIcon name="arrow" />
            </button>
          )}
        </div>
      )}
    </section>
  );
}
