// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useId, useLayoutEffect, useRef, useState } from 'react';
import { calculatorSpeed } from '@lib/utils/calculatorAlternatives';
import type { calculatorPlacement } from '@lib/utils/calculatorPlacement';
import {
  GIB,
  getInferenceEngine,
  round2,
  type CalculatorState,
  type VramBreakdown,
} from '@lib/utils/llmVramEngine';
import { ToolIcon } from './ToolControls';
import './calculator-receipt.css';

interface ReceiptProps {
  state: CalculatorState;
  current: VramBreakdown;
  pool: string;
  layers: readonly { id: string; label: string; gb: number; color: string }[];
  placement: ReturnType<typeof calculatorPlacement>;
}

function size(gib: number) {
  return (gib > 0 && gib < 0.01 ? '<0.01' : round2(gib)) + ' GiB';
}

function capacityNote({ state, current }: ReceiptProps) {
  const { residentMemory, devicePlan, rawGpuCapacityGB, isUnifiedSystem, isCpuOnlySystem } =
    current;
  const budget = residentMemory?.budget ?? devicePlan?.devices[0].memory.budget;
  const notes = [size(rawGpuCapacityGB) + ' installed'];
  if (isUnifiedSystem || isCpuOnlySystem) {
    notes.push(size(rawGpuCapacityGB - current.usableGpuCapacityGB) + ' outside the chosen pool');
  } else if (state.mode === 'inference') {
    if (state.gpuReservesGiB?.length === state.gpuCount) {
      notes.push('reserves per GPU of ' + state.gpuReservesGiB.join(' / ') + ' GiB');
    } else if (budget?.reservedBytes || state.gpuReserveGiB) {
      notes.push(
        size(budget ? budget.reservedBytes / GIB : state.gpuReserveGiB!) +
          ' reserved for the OS and display',
      );
    }
    const limit = budget?.limit;
    const percent = round2((budget?.fraction ?? state.gpuMemUtil) * 100) + '%';
    if (limit === 'static') notes.push(percent + ' limit for weights and cache');
    else if (limit === 'kv') notes.push('cache can use ' + percent + ' of remaining memory');
    else if (
      limit === 'executor' ||
      (!budget && ['vllm', 'sglang', 'trtllm'].includes(state.runtime))
    ) {
      notes.push(percent + ' runtime limit');
    }
  }
  return notes.join(' · ');
}

function OutsideGpu({ state, current, placement }: ReceiptProps) {
  const { isMoeStreamingActive, ramStreamedKvGB } = current;
  const host = current.isCpuOnlySystem || current.isUnifiedSystem ? null : current.hostMemory;
  if (!host?.requiredBytes && !placement.hostPoolGiB && !placement.ssdGiB) return null;
  return (
    <section>
      <h3>{current.isCpuOnlySystem || current.isUnifiedSystem ? 'Storage' : 'Outside the GPU'}</h3>
      {isMoeStreamingActive && (
        <p>
          The full set of experts needs {size(current.routedExpertsGB)} in RAM or on disk. The GPU
          cache can serve about {Math.round(current.expertCacheHitRate * 100)}% of requests for
          experts.
        </p>
      )}
      <dl>
        {host ? (
          <>
            <dt>Weights in RAM</dt>
            <dd>{size(host.weightsBytes / GIB)}</dd>
            <dt>Cache and workspace</dt>
            <dd>{size((host.cacheBytes + host.workspaceBytes) / GIB)}</dd>
            <dt>RAM required</dt>
            <dd>{size(host.requiredBytes / GIB)}</dd>
            <dt>
              RAM available
              {!!state.hostReserveGiB && (
                <span>After reserving {size(state.hostReserveGiB)} for the OS</span>
              )}
            </dt>
            <dd>{host.usableBytes === null ? 'Unknown' : size(host.usableBytes / GIB)}</dd>
            {host.marginBytes !== null && host.marginBytes < 0 && (
              <>
                <dt>RAM shortfall</dt>
                <dd className="cr-short">{size(-host.marginBytes / GIB)}</dd>
              </>
            )}
          </>
        ) : (
          <>
            {placement.hostPoolGiB > 0 && (
              <>
                <dt>
                  {placement.unknownRam ? 'System RAM needed' : 'In system RAM'}
                  {ramStreamedKvGB > 0 && (
                    <span>
                      Includes {size(ramStreamedKvGB)} of streamed cache across RAM and disk
                    </span>
                  )}
                  {placement.unknownRam && <span>Capacity unknown</span>}
                  {placement.spillGiB > 0 && state.hostRamGB > placement.ramGiB && (
                    <span>
                      {size(state.hostRamGB)} installed · {size(state.hostRamGB - placement.ramGiB)}{' '}
                      reserved for the system
                    </span>
                  )}
                </dt>
                <dd>{size(placement.ramGiB)}</dd>
              </>
            )}
            {placement.spillGiB > 0 && (
              <>
                <dt>Overflow on SSD</dt>
                <dd>{size(placement.spillGiB)}</dd>
              </>
            )}
          </>
        )}
        {placement.tableGiB > 0 && (
          <>
            <dt>Lookup tables on SSD</dt>
            <dd>{size(placement.tableGiB)}</dd>
          </>
        )}
      </dl>
    </section>
  );
}

function Assumptions({ state, current }: ReceiptProps) {
  const {
    resolvedGpu,
    resolvedModel,
    resolvedInterconnect,
    kvPer1kTokensGB,
    fixedSsmStateGB,
    devicePlan,
  } = current;
  const inference = state.mode === 'inference';
  const connection = resolvedInterconnect?.label ?? resolvedGpu.clusterLinkLabel;
  return (
    <section>
      <h3>What affects this estimate</h3>
      {inference ? (
        <>
          {(kvPer1kTokensGB > 0 || fixedSsmStateGB > 0) && (
            <p>
              {kvPer1kTokensGB > 0 && (
                <>
                  Adding 1,024 tokens{state.batchSize > 1 && ' per user'} grows the cache by about{' '}
                  {round2(kvPer1kTokensGB * 1024) || '<0.01'} MiB.{' '}
                </>
              )}
              {fixedSsmStateGB > 0 && 'Recurrent state adds a fixed ' + size(fixedSsmStateGB) + '.'}
            </p>
          )}
          {kvPer1kTokensGB === 0 && current.kvCacheGB > 0 && !!resolvedModel.swaWindow && (
            <p>
              Sliding attention limits the cache to a window of{' '}
              {resolvedModel.swaWindow.toLocaleString('en-US')} tokens.
            </p>
          )}
          {current.isContextArchCapped && (
            <p>
              The model sets the context limit at {resolvedModel.maxContext.toLocaleString('en-US')}{' '}
              tokens.
            </p>
          )}
          {current.isMoeStreamingActive && current.vramReserveGB > 0 && (
            <p>Expert caching aims to leave {size(current.vramReserveGB)} of VRAM free.</p>
          )}
          {current.isMoeExpertOffloadActive && (
            <p>
              The CPU runs experts in {current.moeOffloadLayersUsed} of {resolvedModel.layers}{' '}
              layers.
            </p>
          )}
          {current.isUnifiedSystem && (
            <p>The CPU and GPU share one pool. Moving layers to the CPU uses the same memory.</p>
          )}
          {current.isDistributedCpuCluster && (
            <p>
              Speed depends on each node’s RAM bandwidth and the time to synchronize over{' '}
              {connection ?? 'the network'}.
            </p>
          )}
          {current.appleMultiChipNote && (
            <p>
              Transferring data between Macs over {connection ?? 'the network'} can limit speed.
            </p>
          )}
          {current.tpKvReplicationFactor > 1 && (
            <p>
              Splitting the model across {state.gpuCount} GPUs requires{' '}
              {current.tpKvReplicationFactor}× as much cache for the same tokens.
            </p>
          )}
          {state.modelId === 'custom' && !resolvedModel.gguf ? (
            <p>
              This estimate uses the model configuration. A specific file is needed to verify the
              weight layout.
            </p>
          ) : (
            calculatorSpeed(state, current) !== null && (
              <p>
                Speed is estimated from memory bandwidth, active weights, cache traffic and runtime
                overhead.
              </p>
            )
          )}
          {devicePlan?.moe && (
            <p>The split uses estimated tensor sizes. Peak usage on each card is unmeasured.</p>
          )}
        </>
      ) : (
        <>
          {state.mode === 'qlora' && current.unquantizedEmbedGB > 0 && (
            <p>
              Base weights include {size(current.unquantizedEmbedGB)} for embeddings and
              normalization kept in BF16.
            </p>
          )}
          <p>
            Training uses{' '}
            {state.gradCheckpointing ? 'gradient checkpointing' : 'stored activations'} and{' '}
            {state.flashAttnChunkedCe ? 'chunked loss computation' : 'full FP32 logits'}.
          </p>
          {state.gpuCount > 1 && (
            <p>
              {resolvedGpu.isAppleSilicon ? 'MLX' : 'Distributed training'} uses{' '}
              {state.sharding === 'zero3'
                ? 'full sharding'
                : state.sharding === 'zero2'
                  ? 'gradient and optimizer sharding'
                  : 'replicated weights'}{' '}
              across {state.gpuCount} devices.
            </p>
          )}
          {current.pcieZero3Warning && (
            <p>Gathering weights over PCIe for ZeRO-3 can slow training.</p>
          )}
        </>
      )}
      {current.cloudCostPerHr !== null && (
        <p>Estimated rental cost is ${current.cloudCostPerHr.toFixed(2)} per hour.</p>
      )}
      <p>
        Fit uses unrounded values. Runtime buffers can vary by build.
        {inference && ' Extra RAM needed at startup is unknown.'}
      </p>
    </section>
  );
}

function Calculation({ close, ...props }: ReceiptProps & { close: () => void }) {
  const { state, current, pool, layers } = props;
  const { devicePlan, residentMemory, resolvedModel } = current;
  const dialog = useRef<HTMLDialogElement>(null);
  const title = useId();
  useLayoutEffect(() => {
    const modal = dialog.current!;
    const trigger = document.activeElement;
    modal.showModal();
    return () => {
      modal.close();
      if (trigger instanceof HTMLElement && trigger.isConnected)
        trigger.focus({ preventScroll: true });
    };
  }, []);
  const notes: Record<string, string> = {
    weights: current.isMoeStreamingActive
      ? 'Core layers and any extra GPU buffers'
      : 'Model parameters in ' + current.effectiveQuantLabel,
    hot_cache: 'Copies of frequently used experts',
    kv: 'Saved attention and model state for the current context',
    runtime: 'Temporary buffers and working space',
    gradients:
      state.mode === 'full_ft'
        ? 'Updates for all trainable parameters'
        : 'Adapter weights and their gradients',
    optimizer: 'State used to update parameters',
    activations: 'Intermediate values saved for backpropagation',
  };
  const margin = devicePlan
    ? devicePlan.marginBytes / GIB
    : residentMemory
      ? residentMemory.marginBytes / GIB
      : current.headroomGB - current.overflowGB;
  const mode =
    state.mode === 'inference'
      ? getInferenceEngine(state.runtime).shortLabel
      : { lora: 'LoRA', qlora: 'QLoRA', full_ft: 'Full tuning' }[state.mode];
  return (
    <dialog
      ref={dialog}
      className="calc-receipt"
      aria-labelledby={title}
      onCancel={(event) => {
        event.preventDefault();
        close();
      }}
      onKeyDown={(event) => {
        if (event.key === 'Escape') event.stopPropagation();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) close();
      }}
    >
      <div className="cr-sheet">
        <div className="cr-head">
          <h2 id={title}>How it’s calculated</h2>
          <button type="button" onClick={close} aria-label="Close calculation">
            <svg
              width="18"
              height="18"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <path d="m5 5 10 10M5 15 15 5" />
            </svg>
          </button>
        </div>
        <p>
          {resolvedModel.name} · {mode} · {state.contextLength.toLocaleString('en-US')} tokens
          {state.batchSize > 1 && ' × ' + state.batchSize}
        </p>
        <dl className="cr-lines">
          {layers
            .filter(({ gb }) => gb > 0)
            .map(({ label, id, color, gb }) => (
              <div key={id}>
                <dt>
                  <i style={{ background: color }} />
                  {label}
                  <span>{notes[id]}</span>
                </dt>
                <dd>{size(gb)}</dd>
              </div>
            ))}
        </dl>
        <dl className="cr-budget">
          <dt>
            {pool} needed{state.gpuCount > 1 && ' in total'}
          </dt>
          <dd>{size(current.totalVramGB)}</dd>
          <dt>
            {pool} available
            <span>{capacityNote(props)}</span>
          </dt>
          <dd>{size(current.usableGpuCapacityGB)}</dd>
          <dt>
            {devicePlan && 'GPU ' + (devicePlan.limitingSlot + 1) + ' · '}
            {margin < 0 ? 'Shortfall' : 'Free memory'}
          </dt>
          <dd className={margin < 0 ? 'cr-short' : 'cr-free'}>{size(Math.abs(margin))}</dd>
        </dl>
        {devicePlan && (
          <p>Each GPU must fit its share. GPU {devicePlan.limitingSlot + 1} has the least room.</p>
        )}
        <OutsideGpu {...props} />
        <Assumptions {...props} />
      </div>
    </dialog>
  );
}

export function CalculatorReceipt(props: ReceiptProps) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        className="calc-receipt-open"
        type="button"
        aria-haspopup="dialog"
        onClick={() => setOpen(true)}
      >
        How it’s calculated <ToolIcon name="arrow" />
      </button>
      {open && <Calculation {...props} close={() => setOpen(false)} />}
    </>
  );
}
