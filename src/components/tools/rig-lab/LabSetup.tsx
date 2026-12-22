// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useEffect, useRef, useState, type ReactNode } from 'react';
import type { ResolvedRigTopology, RigSpec } from '@lib/utils/rigPhysicsEngine';
import { rigPlatformIssue } from '@lib/utils/rigPlatform';
import { ToolIcon } from '../ToolControls';
import { RigSetupWizard, type SetupStep } from './RigSetupWizard';
import type { SnappedPartsState } from './RigWorkbenchCanvas';
import {
  contextName,
  goals,
  hardwareName,
  memoryLabels,
  tasks,
  type Workload,
} from './labWorkflow';
import './LabSetup.css';

function Choices<T extends string>({
  label,
  items,
  value,
  select,
}: {
  label: string;
  items: Partial<Record<T, string>>;
  value: T;
  select: (id: T) => void;
}) {
  return (
    <div className="lw-row">
      <span>{label}</span>
      <div role="group" aria-label={label} className="tw-segments">
        {(Object.keys(items) as T[]).map((id) => (
          <button type="button" key={id} aria-pressed={value === id} onClick={() => select(id)}>
            {items[id]}
          </button>
        ))}
      </div>
    </div>
  );
}

function Quantity({
  label,
  value,
  min,
  max,
  presets,
  change,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  presets: number[];
  change: (n: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const shown = draft === null ? value : Number(draft);
  return (
    <div className="lw-row">
      <label>
        {label}
        <input
          type="number"
          value={draft ?? value}
          required
          min={min}
          max={max}
          step={1}
          inputMode="numeric"
          aria-label={label}
          onFocus={(e) => e.currentTarget.select()}
          onChange={(e) => {
            setDraft(e.target.value);
            if (e.target.validity.valid) change(e.target.valueAsNumber);
          }}
          onBlur={(e) => {
            if (e.target.validity.valid) setDraft(null);
          }}
          onKeyDown={(e) => {
            if (e.key === 'Escape' && draft !== null) {
              e.preventDefault();
              setDraft(null);
            }
          }}
        />
      </label>
      <div className="tw-segments" role="group" aria-label={label + ' presets'}>
        {(max < presets[0] ? [max] : presets)
          .filter((n) => n <= max)
          .map((n) => (
            <button
              key={n}
              type="button"
              aria-pressed={n === shown}
              onClick={() => {
                setDraft(null);
                change(n);
              }}
            >
              {min === 1 ? n : contextName(n)}
            </button>
          ))}
      </div>
    </div>
  );
}

export function WorkloadFields({
  value,
  change,
  maxContext = 2097152,
  file = false,
  mainMemory = false,
  rank = false,
  cost = false,
  capacity = false,
  architectureOnly = false,
  manualRuntime,
}: {
  value: Workload;
  change: (next: Workload) => void;
  maxContext?: number;
  file?: boolean;
  mainMemory?: boolean;
  rank?: boolean;
  cost?: boolean;
  capacity?: boolean;
  architectureOnly?: boolean;
  manualRuntime?: string;
}) {
  const memory = value.memoryPreference;
  return (
    <div className="lw-fields">
      <Choices
        label="What will you use it for?"
        value={value.useCase}
        items={tasks}
        select={(useCase) => change({ ...value, useCase })}
      />
      <div className="lw-pair">
        <Quantity
          key={maxContext}
          label="Context per user"
          value={value.targetContext}
          min={Math.min(1024, maxContext)}
          max={maxContext}
          presets={[4096, 8192, 16384, 32768, 65536]}
          change={(targetContext) => change({ ...value, targetContext })}
        />
        {file ? (
          <div className="lw-row">
            <span>Concurrent users</span>
            <p className="tw-note">1 user for this GGUF file</p>
          </div>
        ) : (
          <Quantity
            label="Concurrent users"
            value={value.batchSize}
            min={1}
            max={64}
            presets={[1, 2, 4, 8]}
            change={(batchSize) => change({ ...value, batchSize })}
          />
        )}
      </div>
      <p className="tw-note">
        Context includes the prompt, conversation and reply. Enter an exact token count or pick a
        preset.
      </p>
      {!cost && (
        <Choices
          label="Prioritize"
          value={value.selectedRecipeRole}
          items={
            capacity || architectureOnly
              ? { best_quality: goals.best_quality, max_context: goals.max_context }
              : rank
                ? goals
                : {
                    max_speed: goals.max_speed,
                    best_quality: goals.best_quality,
                    max_context: goals.max_context,
                  }
          }
          select={(selectedRecipeRole) => change({ ...value, selectedRecipeRole })}
        />
      )}
      {manualRuntime && (
        <p className="tw-note">
          Changing the priority replaces your {manualRuntime} selection with an automatic
          recommendation.
        </p>
      )}
      {architectureOnly && (
        <p className="tw-note">
          This architecture supports memory estimates. Choose a GGUF file for speed estimates.
        </p>
      )}
      {capacity && (
        <p className="tw-note">
          This GPU has a custom memory size. Compare fit and formats here. Speed requires a matching
          performance profile.
        </p>
      )}
      <Choices
        label="Memory the model can use"
        items={mainMemory ? { device: 'Main memory', ssd: 'Main memory + SSD' } : memoryLabels}
        value={mainMemory && memory === 'ram' ? 'device' : memory}
        select={(memoryPreference) => change({ ...value, memoryPreference })}
      />
      <p className="tw-note">
        {memory === 'ssd'
          ? mainMemory
            ? 'Use system or unified memory first. Reading the rest from SSD can be much slower.'
            : 'Use GPU memory first, then RAM and finally SSD if needed. Reading from SSD can slow generation considerably.'
          : mainMemory
            ? 'Keep the model in system or unified memory without using storage.'
            : memory === 'device'
              ? 'Only show setups that keep the model in GPU memory. CPU-only and unified systems use main memory.'
              : 'The model can use system RAM as well as GPU memory. This can be slower than keeping everything on the GPU.'}
      </p>
    </div>
  );
}

export function HardwareSummary({
  topology,
  chip,
  ssd,
  snapped,
}: {
  topology: ResolvedRigTopology;
  chip: string | null;
  ssd: boolean;
  snapped?: SnappedPartsState;
}) {
  const ready = !snapped || snapped.ramAndStorage;
  const parts = [
    topology.osSpec.shortLabel,
    !topology.isUnifiedRig &&
      (!snapped || snapped.cpu) &&
      (chip ??
        (topology.cpuFamily.id === 'modern_standard'
          ? 'Estimated CPU'
          : topology.cpuFamily.shortLabel)),
    ready && topology.rig.hostRamGB + (topology.isUnifiedRig ? ' GB unified' : ' GB RAM'),
    ready && ssd && topology.storageSpec.shortLabel,
  ].filter(Boolean);
  return (
    <span className="lw-description">
      <strong>{snapped && !snapped.gpus ? 'Your computer' : hardwareName(topology)}</strong>
      <span>{parts.join(' · ')}</span>
    </span>
  );
}

export function WorkloadSummary({
  value,
  manualRuntime,
  mainMemory,
  cost,
}: {
  value: Workload;
  mainMemory: boolean;
  cost: boolean;
  manualRuntime?: string;
}) {
  return (
    <span className="lw-description">
      <strong>
        {tasks[value.useCase]} · {contextName(value.targetContext)} per user · {value.batchSize}{' '}
        {value.batchSize === 1 ? 'user' : 'users'}
      </strong>
      <span>
        {!cost &&
          (manualRuntime ? manualRuntime + ' selected' : goals[value.selectedRecipeRole]) + ' · '}
        {mainMemory
          ? value.memoryPreference === 'ssd'
            ? 'Main memory + SSD'
            : 'Main memory'
          : memoryLabels[value.memoryPreference]}
      </span>
    </span>
  );
}

function EditDialog({
  heading,
  close,
  children,
}: {
  heading: string;
  close: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const panel = dialog.current!;
    panel.showModal();
    return () => panel.close();
  }, []);
  return (
    <dialog
      className="lw-dialog"
      ref={dialog}
      aria-label={heading}
      onCancel={close}
      onClick={(e) => {
        if (e.target === e.currentTarget) close();
      }}
    >
      <div>
        <div className="tw-between lw-dialog-head">
          <h2>{heading}</h2>
          <button type="button" className="tw-action" onClick={close}>
            Cancel
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

export function EditWorkload({
  initial,
  apply,
  close,
  ...options
}: Omit<Parameters<typeof WorkloadFields>[0], 'value' | 'change'> & {
  initial: Workload;
  apply: (value: Workload) => void;
  close: () => void;
}) {
  const [draft, update] = useState(initial);
  return (
    <EditDialog heading="Edit workload" close={close}>
      <form
        className="lw-content"
        onSubmit={(e) => {
          e.preventDefault();
          apply(draft);
        }}
      >
        <WorkloadFields {...options} value={draft} change={update} />
        <button type="submit" className="tw-primary">
          Apply workload <ToolIcon name="check" />
        </button>
      </form>
    </EditDialog>
  );
}

export function EditHardware({
  initial,
  chip,
  ssd,
  apply,
  close,
}: {
  initial: RigSpec;
  chip: string | null;
  ssd: boolean;
  apply: (rig: RigSpec, label: string | null) => void;
  close: () => void;
}) {
  const [draft, update] = useState(initial);
  const [label, setLabel] = useState(chip);
  const [step, setStep] = useState<SetupStep>(1);
  const [snapped, snap] = useState<SnappedPartsState>({
    cpu: true,
    gpus: true,
    ramAndStorage: true,
    model: true,
  });
  const [error, setError] = useState('');
  return (
    <EditDialog heading="Edit hardware" close={close}>
      <RigSetupWizard
        editing
        hardwareOnly
        allowSsd={ssd}
        continueLabel="Apply hardware"
        step={step}
        onStepChange={setStep}
        rig={draft}
        onChangeRig={update}
        matchedCpuChipLabel={label}
        onChangeMatchedCpuChipLabel={setLabel}
        snapped={snapped}
        onChangeSnapped={snap}
        onQuickExample={close}
        onComplete={() => {
          const issue = rigPlatformIssue(draft);
          if (issue) {
            setError(issue);
            return;
          }
          apply(draft, label);
        }}
      />
      {error && (
        <p className="tw-note" role="alert">
          {error}
        </p>
      )}
    </EditDialog>
  );
}
