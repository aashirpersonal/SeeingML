// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
import { formatContextLabel, round2, OS_ENVIRONMENTS } from '@lib/utils/llmVramEngine';
import {
  type ResolvedRigTopology,
  type RigSimulationResult,
  classifyRigPlacement,
  resolveRigTopology,
} from '@lib/utils/rigPhysicsEngine';
import type { RigArchetypePreset } from '@lib/utils/rigSolver';
import { rigPlatformIssue } from '@lib/utils/rigPlatform';
import { MAX_GPU_SLOTS } from '@lib/utils/rigLabQuery';
import { DeskIcon } from './DeskIcon';
import { partLabels, type SlotFlags, type SlotKind } from './deskState';
import { hardwareName, slotName } from './labWorkflow';
import { PartArt } from './PartArt';

export function HardwareList({
  topology: t,
  slots,
  chip,
  select,
  changeCompute,
  openOS,
  advanced,
}: {
  topology: ResolvedRigTopology;
  slots: SlotFlags;
  chip: string | null;
  select: (part: SlotKind, index?: number) => void;
  changeCompute: () => void;
  openOS: () => void;
  advanced?: () => void;
}) {
  function row(kind: SlotKind, label?: string, index = 0) {
    return (
      <button
        className="ds-row"
        type="button"
        key={kind + index}
        onClick={() => select(kind, index)}
      >
        <span className="ds-thumb">
          <PartArt kind={kind} installed={!!label} />
        </span>
        <span>
          <strong>
            {label || (kind === 'gpu' && !slots.gpu ? 'Choose compute' : 'Add ' + partLabels[kind])}
          </strong>
          {label && (
            <small>
              {kind === 'gpu' && t.isCpuOnlyRig ? 'Compute' : partLabels[kind]}
              {kind === 'gpu' && !t.isCpuOnlyRig ? ' ' + (index + 1) : ''}
            </small>
          )}
        </span>
        <DeskIcon name={label ? 'arrow' : 'plus'} size={15} />
      </button>
    );
  }
  return (
    <div className="ds-scroll">
      {t.isUnifiedRig ? (
        row('unified', hardwareName(t))
      ) : (
        <>
          {t.activeGpuSlots.map((g) => row('gpu', slotName(g), g.slotIndex))}
          {t.activeGpuSlots.length < MAX_GPU_SLOTS &&
            row(
              'gpu',
              slots.gpu && t.isCpuOnlyRig ? 'CPU only' : undefined,
              t.activeGpuSlots.length,
            )}
          {row('cpu', slots.cpu ? (chip ?? t.cpuFamily.shortLabel) : undefined)}
          {row('ram', slots.ram ? t.rawHostRamGB + ' GB ' + t.ramGen.toUpperCase() : undefined)}
        </>
      )}
      <button className="ds-row" type="button" onClick={openOS}>
        <span className="ds-thumb">
          <DeskIcon name="monitor" size={23} />
        </span>
        <span>
          <strong>{slots.os ? t.osSpec.shortLabel : 'Choose operating system'}</strong>
          {slots.os && <small>Operating system</small>}
        </span>
        <DeskIcon name={slots.os ? 'arrow' : 'plus'} size={15} />
      </button>
      {row('storage', slots.storage ? t.storageSpec.shortLabel : undefined)}
      <div className="ds-stack">
        {slots.gpu && (
          <button className="ds-text" type="button" onClick={changeCompute}>
            Change compute type <DeskIcon name="arrow" size={14} />
          </button>
        )}
        {advanced && (
          <button className="ds-link" onClick={advanced}>
            <DeskIcon name="tune" size={15} /> Advanced hardware
          </button>
        )}
      </div>
    </div>
  );
}

const systems = {
  windows_wddm: ['Windows', 'Desktop or laptop with Windows 10 or 11'],
  linux_desktop: ['Linux desktop', 'With a graphical desktop'],
  linux_headless: ['Linux server', 'Headless, without a graphical desktop'],
  macos_metal: ['macOS', 'Apple silicon with Metal and unified memory'],
};

export function SystemPicker({
  topology,
  slots,
  choose,
}: {
  topology: ResolvedRigTopology;
  slots: SlotFlags;
  choose: (id: ResolvedRigTopology['osSpec']['id']) => void;
}) {
  const { rig, activeGpuSlots, isUnifiedRig } = topology;
  const mac = activeGpuSlots[0]?.gpu.isAppleSilicon;
  const systemsForRig = OS_ENVIRONMENTS.filter(
    ({ id }) => (id !== 'macos_metal' || mac) && !rigPlatformIssue({ ...rig, osEnv: id }),
  );
  return (
    <div className="ds-scroll ds-os-options">
      <p className="ds-tip">
        {mac
          ? 'macOS is selected automatically for Apple silicon.'
          : 'Choose the OS you’ll run the model on. It affects available memory and serving engine support.'}
      </p>
      {systemsForRig.map(({ id }) => {
        const chosen = slots.os && rig.osEnv === id;
        const [label, hint] = systems[id];
        const budget = resolveRigTopology({ ...rig, osEnv: id });
        return (
          <button
            type="button"
            key={id}
            data-os={id}
            className="ds-row"
            aria-pressed={chosen}
            onClick={() => choose(id)}
          >
            <span className="ds-os-art">
              <DeskIcon name={id === 'linux_headless' ? 'server' : 'monitor'} size={24} />
            </span>
            <span>
              <strong>{label}</strong>
              <small>{hint}</small>
              {slots.gpu && !isUnifiedRig && activeGpuSlots.length > 0 && (
                <small className="ds-os-budget">
                  {round2(budget.totalUsableVramGB)} GiB VRAM after OS reserve
                </small>
              )}
            </span>
            <DeskIcon name={chosen ? 'check' : 'arrow'} size={16} />
          </button>
        );
      })}
      {systemsForRig.length < 3 && !mac && (
        <p className="ds-tip">The Lab supports Linux on this system.</p>
      )}
    </div>
  );
}

export function Examples({
  presets,
  load,
  model,
}: {
  presets: readonly RigArchetypePreset[];
  load: (preset: RigArchetypePreset) => void;
  model: string;
}) {
  return (
    <div className="ds-scroll">
      <p className="ds-tip">Load a complete rig with {model}. You can undo this change.</p>
      {presets.map((p) => {
        const t = resolveRigTopology(p.rig);
        return (
          <button
            type="button"
            className="ds-row"
            key={p.id}
            onClick={() => load(p)}
            title={p.summary}
          >
            <span className="ds-thumb">
              <PartArt
                kind={t.isUnifiedRig ? 'unified' : t.isCpuOnlyRig ? 'cpu' : 'gpu'}
                installed
              />
            </span>
            <span>
              <strong>{p.shortName}</strong>
              <small>
                {p.badge} · {t.osSpec.shortLabel}
              </small>
            </span>
            <DeskIcon name="arrow" size={15} />
          </button>
        );
      })}
    </div>
  );
}
export interface Trial {
  sim: RigSimulationResult;
  memoryOnly: boolean;
}
export function TrialComparison({
  current,
  base,
  save,
}: {
  current: Trial | null;
  base: Trial | null;
  save: (trial: Trial | null) => void;
}) {
  function values({ sim: s, memoryOnly }: Trial) {
    const placement = classifyRigPlacement(s);
    return [
      hardwareName(s.topology),
      s.model.shortName,
      s.engine.shortLabel,
      s.effectiveQuantLabel,
      s.config.kvPrecisionId.toUpperCase(),
      formatContextLabel(s.config.contextLength),
      s.config.batchSize ?? 1,
      placement.badgeLabel,
      round2(s.totalVramUsedGB) + ' GiB',
      round2(placement.ssdUsedGB) + ' GiB',
      memoryOnly || s.status === 'oom' || !s.engineCompatible
        ? 'Unavailable'
        : s.estimatedTokPerSec.toFixed(1) + ' tok/s',
    ];
  }
  const left = base && values(base),
    right = current && values(current);
  return (
    <div className="ds-scroll ds-stack">
      <p className="ds-explain">
        Save an estimate, then change your hardware or workload to compare the two runs. The marker
        on the memory bar shows the saved usage.
      </p>
      {!current && <p className="ds-note">Choose hardware and a model for your next estimate.</p>}
      {(left || right) && (
        <table className="ds-trial">
          <thead>
            <tr>
              <th>Estimate</th>
              <th>Baseline</th>
              <th>Current</th>
            </tr>
          </thead>
          <tbody>
            {[
              'Hardware',
              'Model',
              'Serving engine',
              'Format',
              'KV cache',
              'Context',
              'Users',
              'Placement',
              'Device use',
              'On SSD',
              'Per user',
            ].map((key, i) => (
              <tr key={key}>
                <th scope="row">{key}</th>
                <td>{left?.[i] ?? '–'}</td>
                <td data-diff={!!(left && right && left[i] !== right[i])}>{right?.[i] ?? '–'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <button className="ds-primary" disabled={!current} onClick={() => save(current)}>
        <DeskIcon name="saved" size={16} />
        {base ? 'Update baseline' : 'Save baseline'}
      </button>
      {base && (
        <button className="ds-link" onClick={() => save(null)}>
          Clear baseline
        </button>
      )}
    </div>
  );
}
