// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { HostMemory } from '@lib/inference/hostMemory';
import { GIB, type ResidentMemory } from '@lib/inference/residentMemory';

function formatMemory(bytes: number): string {
  if (bytes === 0) return '0 GiB';
  if (bytes < 0.01 * GIB) return '<0.01 GiB';
  return (bytes / GIB).toFixed(2) + ' GiB';
}

/** The same resolved byte amounts explain both tools. No simulation runs on expansion. */
export function ResidentMemoryDetails({
  memory,
  host,
}: {
  memory: ResidentMemory;
  host?: HostMemory | null;
}) {
  const { budget, allocations, marginBytes } = memory;
  const shared = budget.pool === 'unified';
  const limitLabels = {
    available: 'Limit after reserve',
    executor: 'Executor limit on total memory',
    static: 'Weights and cache limit on total memory',
    kv: 'Cache limit on remaining memory',
  };
  return (
    <details className="my-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
      <summary className="cursor-pointer font-medium text-[var(--color-accent-text)]">
        {formatMemory(Math.abs(marginBytes))} {marginBytes < 0 ? 'short' : 'free'} · How this is
        calculated
      </summary>
      <dl className="mt-2 grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 tabular-nums">
        <dt>{shared ? 'Unified memory' : 'GPU memory'}</dt>
        <dd>{formatMemory(budget.physicalBytes)}</dd>
        <dt>{shared ? 'Outside the chosen pool' : 'OS and display reserve'}</dt>
        <dd>{formatMemory(budget.reservedBytes)}</dd>
        {budget.limit !== 'available' && (
          <>
            <dt>{limitLabels[budget.limit]}</dt>
            <dd>{Math.round(budget.fraction * 100)}%</dd>
          </>
        )}
        <dt className="font-semibold">Usable memory</dt>
        <dd>{formatMemory(budget.usableBytes)}</dd>
        <dt>Model weights</dt>
        <dd>{formatMemory(allocations.weightsBytes)}</dd>
        <dt>Cache and model state</dt>
        <dd>{formatMemory(allocations.cacheBytes)}</dd>
        <dt>Runtime and workspace</dt>
        <dd>{formatMemory(allocations.workspaceBytes)}</dd>
        <dt className="font-semibold">Estimated requirement</dt>
        <dd>{formatMemory(memory.requiredBytes)}</dd>
        {host && (
          <>
            <dt>Host weights</dt>
            <dd>{formatMemory(host.weightsBytes)}</dd>
            <dt>Host cache and workspace</dt>
            <dd>{formatMemory(host.cacheBytes + host.workspaceBytes)}</dd>
            <dt>Host RAM needed / usable</dt>
            <dd>
              {formatMemory(host.requiredBytes)} /{' '}
              {host.usableBytes === null ? 'Unknown' : formatMemory(host.usableBytes)}
            </dd>
          </>
        )}
      </dl>
      <p className="mt-2">
        The fit check uses unrounded estimates. Runtime buffers can vary by build.{' '}
        {shared
          ? 'CPU and GPU use one pool. Moving layers to the CPU does not free shared memory.'
          : host
            ? 'The host and GPU have separate budgets. Cache stays with its layers.'
            : 'This setup keeps the model on one GPU.'}{' '}
        Host startup memory is unknown.
      </p>
    </details>
  );
}
