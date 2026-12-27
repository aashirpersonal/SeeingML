// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { BASALT_REPO } from '@lib/utils/hfBasalt';
import { isQwenBasalt } from '@lib/utils/rigBasalt';
import { capacityOnly, contextName } from './labWorkflow';
import { allowsLabMemory, labMemoryTier } from '@lib/utils/labMemory';
import { useId, useMemo, useState } from 'react';
import { getLabQuantFormat, round1, round2 } from '@lib/utils/llmVramEngine';
import { hasExpertGates } from '@lib/inference/cpuExperts';
import { classifyRigPlacement, llamaBackendChoice, supportsCpuExperts, supportsLegacySycl, type RigSimulationResult } from '@lib/utils/rigPhysicsEngine';
import { ARC_DPAS_BUILD, validArcBuild } from '@lib/inference/arcPerformance';
import { rigPlatformIssue, supportsArcBuild } from '@lib/utils/rigPlatform';
import type { ComponentInspectorProps } from './ComponentInspector';
import { LabImportButton, importFormatNote } from './LabImportButton';
import { buildTuneChoices } from './tuneChoices';
import {
  contextOptions,
  featuredFormats,
  fitsTune,
  memoryMargin,
  userOptions,
} from './tuneFormats';
import './TunePanel.css';

function speed(sim: RigSimulationResult) {
  return (
    round1(sim.estimatedTokPerSec) + ((sim.config.batchSize ?? 1) > 1 ? ' tok/s/user' : ' tok/s')
  );
}

function placement(sim: RigSimulationResult) {
  const location = classifyRigPlacement(sim);
  const parts = [
    location.kind === 'cpu_only' ? 'RAM' : sim.topology.isUnifiedRig ? 'Unified' : 'VRAM',
  ];
  if (
    location.kind !== 'cpu_only' &&
    (location.isWeightOrExpertStreaming || location.ramUsedGB > 0)
  ) {
    parts.push(location.isSparseTableOnlyInRam ? 'RAM table' : 'RAM');
  }
  if (location.ssdUsedGB > 0) parts.push('SSD');
  const used = sim.cpuLlama ? sim.cpuLlama.host.requiredBytes / 2 ** 30 : sim.totalVramUsedGB;
  return round2(used) + ' GiB ' + parts.join(' + ');
}

export function TuneSummary({
  sim,
  autoSim,
  showSpeed,
}: {
  sim: RigSimulationResult;
  autoSim: RigSimulationResult | null;
  showSpeed: boolean;
}) {
  const fits = fitsTune(sim);
  const diff =
    showSpeed && fits && autoSim && fitsTune(autoSim)
      ? round1(sim.estimatedTokPerSec - autoSim.estimatedTokPerSec)
      : 0;
  return (
    <div
      className="rt-summary"
      data-tone={fits ? sim.status : 'oom'}
      role="status"
      aria-atomic="true"
    >
      <div>
        {sim.engine.shortLabel} · {sim.effectiveQuantLabel} ·{' '}
        {sim.config.kvPrecisionId.toUpperCase()} KV
      </div>
      <strong>
        {fits
          ? sim.status === 'tight'
            ? 'Tight fit'
            : 'Fits'
          : sim.engineCompatible
            ? 'Doesn’t fit'
            : 'Unsupported'}
      </strong>
      {sim.engineCompatible && <> · {memoryMargin(sim)}</>}
      {fits && showSpeed && (
        <div>
          Est. {speed(sim)}
          {diff !== 0 && (
            <>
              {' '}
              · {diff > 0 ? '+' : '−'}
              {Math.abs(diff)} tok/s{(sim.config.batchSize ?? 1) > 1 && '/user'} vs Auto
            </>
          )}
        </div>
      )}
      {!showSpeed && (
        <div>
          {capacityOnly(sim.topology.rig)
            ? 'Custom GPU capacity · memory estimate only'
            : importFormatNote(sim)}
        </div>
      )}
    </div>
  );
}

function ArcBuildField({ build, onCommit }: {
  build?: number;
  onCommit: (value?: number) => void;
}) {
  const [draft, setDraft] = useState(build ? String(build) : '');
  const id = useId();
  const raw = draft.trim().replace(/^b(?=\d)/i, '');
  const value = raw ? Number(raw) : undefined;
  const invalid = raw !== '' && (!/^\d{4,5}$/.test(raw) || !validArcBuild(value));
  return (
    <label>
      llama.cpp build
      <input
        type="text"
        inputMode="numeric"
        placeholder="Current"
        value={draft}
        aria-invalid={invalid}
        aria-describedby={id}
        onChange={(event) => setDraft(event.currentTarget.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter') event.currentTarget.blur();
          if (event.key === 'Escape') {
            event.stopPropagation();
            setDraft(build ? String(build) : '');
          }
        }}
        onBlur={() => { if (!invalid && value !== build) onCommit(value); }}
      />
      <span id={id} className={invalid ? 'rt-build-error' : 'sr-only'}>
        {invalid ? 'Use a build from 8000 to 99999 or clear for current.' : 'Optional. For example, b9853.'}
      </span>
    </label>
  );
}

export function TunePanel(props: ComponentInspectorProps & { onCompareRuntimes: () => void }) {
  const {
    rig,
    model,
    autoSim,
    activeRecipe,
    pinnedQuantId,
    pinnedKvPrecisionId,
    onRestoreAuto,
    targetContext,
    batchSize,
    promptTokens,
    speculativePreference,
    speculativeWorkload,
    onChangePinnedQuantId,
    onChangePinnedKvPrecisionId,
  } = props;
  const sim = activeRecipe?.simulation;
  const showSpeed =
    !capacityOnly(rig) && (props.modelId !== 'custom' || !!model.gguf || !!model.basalt);
  const context = Math.min(targetContext, model.maxContext);
  const [showAll, setShowAll] = useState(false);
  const [rate, setRate] = useState<string | null>(null);
  const formatsId = useId();
  const manual = !!(pinnedQuantId || pinnedKvPrecisionId);
  const choices = useMemo(
    () =>
      autoSim &&
      buildTuneChoices(rig, autoSim, {
        pinnedQuantId,
        pinnedKvPrecisionId,
        targetContext,
        promptTokens,
        batchSize,
        speculativePreference,
        speculativeWorkload,
      }),
    [
      rig,
      autoSim,
      pinnedQuantId,
      pinnedKvPrecisionId,
      targetContext,
      promptTokens,
      batchSize,
      speculativePreference,
      speculativeWorkload,
    ],
  );
  const featured = choices && featuredFormats(choices.automatic, choices.candidates, pinnedQuantId);
  const platformIssue = rigPlatformIssue(rig);
  const recovery = !sim || !fitsTune(sim) ? props.workloadRecovery : undefined;
  const missingPin =
    pinnedQuantId && !choices?.candidates.some((choice) => choice.config.quantId === pinnedQuantId);
  const cacheMissing = pinnedKvPrecisionId && !choices?.cache.includes(pinnedKvPrecisionId);

  const otherRuntime = props.runtimeComparisonRows.find(
    (row) =>
      row.fits &&
      row.engine.id !== sim?.engine.id &&
      row.bestSimulation &&
      fitsTune(row.bestSimulation) &&
      !choices?.candidates.some(
        (choice) => choice.config.quantId === row.bestSimulation?.config.quantId,
      ),
  )?.bestSimulation;
  const canMtp = model.mtpHeads > 0 && sim?.engine.speculative.supportsMtp;
  const canDflash =
    model.supportsDflash &&
    sim?.engine.speculative.supportsDflash &&
    !(sim.engine.id === 'llamacpp' && props.topology.osSpec.id === 'macos_metal');
  const canSpeculate = !model.gguf && (canMtp || canDflash);
  // An incompatible build can leave a locked GGUF without any recipe.
  // Keep the selector available so the user can recover without a reset.
  const nativeBackend =
    (sim?.engine.id === 'llamacpp' && sim.resolvedOffloadMode !== 'cpu_only') ||
    (!sim && model.gguf)
      ? llamaBackendChoice(rig)
      : null;
  const showArcBuild = nativeBackend === 'SYCL' && supportsArcBuild(rig);
  const olderSycl = showArcBuild && rig.arcBuild !== undefined && rig.arcBuild < ARC_DPAS_BUILD;
  const canPlaceExperts = model.isMoE && supportsCpuExperts(rig) &&
    (sim?.engine.id === 'llamacpp' || (!sim && (!!model.gguf || rig.cpuExpertLayers !== undefined)));
  const promptSteps = new Set([
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
    context,
    Math.min(context, promptTokens),
  ]);
  const promptOptions = [...promptSteps].filter((n) => n <= context).sort((a, b) => a - b);

  function formatRow(preview: RigSimulationResult, auto = false) {
    const id = auto ? null : preview.config.quantId;
    const blocked = fitsTune(preview) && !allowsLabMemory(preview, props.memoryPreference);
    const fits = !blocked && fitsTune(preview);
    const selected = pinnedQuantId === id;
    const label = auto
      ? 'Auto · ' + preview.effectiveQuantLabel
      : id === autoSim?.config.quantId
        ? 'Pin ' + preview.effectiveQuantLabel
        : preview.effectiveQuantLabel;
    return (
      <button
        key={id ?? 'auto'}
        type="button"
        className="rt-format"
        disabled={blocked}
        aria-pressed={selected}
        data-tone={fits ? preview.status : 'oom'}
        onClick={() => onChangePinnedQuantId(id)}
      >
        <span className="rt-pair">
          <strong>{label}</strong>
          {!fits ? (
            <span>
              {blocked
                ? 'Needs ' + labMemoryTier(preview).toUpperCase()
                : preview.engineCompatible
                  ? 'Doesn’t fit'
                  : 'Unsupported'}
            </span>
          ) : (
            showSpeed && <span>{speed(preview)}</span>
          )}
        </span>
        <span className="rt-pair">
          {fits && (
            <span>
              {preview.status === 'tight' && <span className="rt-warning">Tight · </span>}
              {placement(preview)}
            </span>
          )}
          <span>{memoryMargin(preview, fits && !preview.devicePlan)}</span>
        </span>
      </button>
    );
  }

  return (
    <div className="rt-tune">
      <div className="rt-current">
        {sim ? (
          <TuneSummary sim={sim} autoSim={autoSim} showSpeed={showSpeed} />
        ) : (
          <strong role="status">
            {platformIssue
              ? 'Unsupported platform'
              : props.solveResult?.cannotFitDiagnostic?.unsupportedReason
                ? 'Unsupported setup'
                : 'No setup fits this workload'}
          </strong>
        )}
        {manual && !recovery && (
          <button type="button" className="rt-link" onClick={onRestoreAuto}>
            Restore Auto
          </button>
        )}
      </div>
      {(!sim || sim.unsupportedReason || recovery || missingPin || cacheMissing) && (
        <div className="rt-recovery">
          {(!sim || sim.unsupportedReason) && (
            <p>
              {platformIssue ??
                sim?.unsupportedReason ??
                props.solveResult?.cannotFitDiagnostic?.unsupportedReason ??
                props.solveResult?.cannotFitDiagnostic?.headline ??
                'Try fewer users or a shorter context.'}
            </p>
          )}
          {(!sim || missingPin || cacheMissing) && manual && (
            <p>
              Selected settings ·{' '}
              {[
                pinnedQuantId && getLabQuantFormat(pinnedQuantId).shortLabel,
                pinnedKvPrecisionId && pinnedKvPrecisionId.toUpperCase() + ' KV',
              ]
                .filter(Boolean)
                .join(' · ')}
            </p>
          )}
          {recovery && (
            <button type="button" className="rt-link" onClick={recovery.apply}>
              {recovery.label}
            </button>
          )}
          {!sim && !recovery && !platformIssue && props.onOpenModelsTab && (
            <button type="button" className="rt-link" onClick={props.onOpenModelsTab}>
              Find models that fit
            </button>
          )}
        </div>
      )}
      {showSpeed && (
        <div>
          <div className="rt-fields">
            <label>
              Prompt length
              <select
                value={Math.min(context, promptTokens)}
                onChange={(e) => props.onChangePromptTokens(Number(e.target.value))}
              >
                {promptOptions.map((n) => (
                  <option key={n} value={n}>
                    {contextName(n)}{n === context ? ' · Full' : ''}
                  </option>
                ))}
              </select>
            </label>
            {nativeBackend && (
              <label>
                llama.cpp backend
                <select
                  value={rig.llamaBackend ?? 'default'}
                  onChange={(e) => props.onChangeRig({
                    ...rig,
                    llamaBackend: e.target.value === 'vulkan' || e.target.value === 'sycl_legacy'
                      ? e.target.value : undefined,
                  })}
                >
                  <option value="default">{nativeBackend} · {olderSycl ? 'Legacy by default' : 'Default'}</option>
                  {supportsLegacySycl(rig) && <option value="sycl_legacy">SYCL · Legacy attention</option>}
                  <option value="vulkan">Vulkan</option>
                </select>
              </label>
            )}
            {showArcBuild && (
              <ArcBuildField
                key={rig.arcBuild ?? 'current'}
                build={rig.arcBuild}
                onCommit={(arcBuild) => props.onChangeRig({ ...rig, arcBuild })}
              />
            )}
            {canPlaceExperts && (
              <label>
                Experts on CPU
                <select
                  value={rig.cpuExpertLayers === model.layers ? 'all' : rig.cpuExpertLayers ?? 'auto'}
                  onChange={(e) => {
                    const value = e.target.value;
                    props.onChangeRig({
                      ...rig,
                      cpuExpertLayers: value === 'auto' ? undefined
                        : value === 'all' || value === 'gate' ? value : Number(value),
                    });
                  }}
                >
                  <option value="auto">Auto</option>
                  <option value="all">All {model.layers} layers</option>
                  {hasExpertGates(model) && <option value="gate">Gate projections only</option>}
                  {Array.from({ length: model.layers - 1 }, (_, i) => (
                    <option key={i} value={i + 1}>First {i + 1} {i ? 'layers' : 'layer'}</option>
                  ))}
                </select>
              </label>
            )}
          </div>
          {canPlaceExperts && (
            <p>
              {rig.cpuExpertLayers === 'gate'
                ? 'The CPU runs the gate projection in every expert layer. Up and down projections stay on the GPU.'
                : 'Choose how many layers run their routed experts on the CPU. Attention stays on the GPU.'}
            </p>
          )}
          <p>
            Speed uses the prompt length. Memory reserves {contextName(context)} per user.
            {showArcBuild && ' Enter the build number from llama-cli --version to match an older benchmark. Clear it for current estimates.'}
            {nativeBackend === 'SYCL' && !olderSycl && supportsLegacySycl(rig) && rig.llamaBackend !== 'vulkan' &&
              ' Use legacy attention for older builds or when GGML_SYCL_FA_DPAS is set to 0.'}
            {nativeBackend && rig.llamaBackend === 'vulkan' &&
              ' Use a Vulkan build and check the device order with --list-devices.'}
          </p>
        </div>
      )}
      {model.basalt || (sim && isQwenBasalt(model, sim.engine.id)) ? (
        <div>
          <strong>
            {model.basalt
              ? model.nativeQuantLabel + ' · Fixed by the Basalt file'
              : 'NVFP4 · Basalt default'}
          </strong>
          <p>
            {model.basalt ? (
              <>
                <bdi>{model.basalt.filename}</bdi> runs with Basalt. Choose a different file to
                change weight precision.
              </>
            ) : (
              'This estimate uses the NVFP4 pack. Choose MXFP8 for higher precision or switch engines for other formats.'
            )}
          </p>
          <LabImportButton
            changeFile
            query={BASALT_REPO}
            apply={({ spec, maxContext }) => props.onImportCustomModel(spec, maxContext)}
          />
        </div>
      ) : model.gguf ? (
        <div>
          <strong>
            {model.gguf.quantLabel ?? getLabQuantFormat(model.gguf.quantId).shortLabel} · Fixed by the GGUF file
          </strong>
          <p>
            <bdi>{model.gguf.filename}</bdi> uses llama.cpp with one user.
          </p>
          <LabImportButton
            changeFile
            query={model.hfRepoId}
            apply={({ spec, maxContext }) => props.onImportCustomModel(spec, maxContext)}
          />
        </div>
      ) : (
        choices && (
          <fieldset>
            <legend>Weight Quantization</legend>
            <p>
              Smaller weights save memory and can reduce quality. Auto uses{' '}
              {choices.automatic.effectiveQuantLabel} on {choices.automatic.engine.shortLabel}.
            </p>
            {choices.candidates.some((choice) => !featured?.has(choice.config.quantId)) && (
              <button
                type="button"
                className="rt-link"
                aria-expanded={showAll}
                aria-controls={formatsId}
                onClick={() => setShowAll(!showAll)}
              >
                {showAll
                  ? 'Show suggested formats'
                  : 'All formats (' + choices.candidates.length + ')'}
              </button>
            )}
            <div className="rt-formats" id={formatsId}>
              {formatRow(choices.automatic, true)}
              {choices.candidates
                .filter((choice) => showAll || featured?.has(choice.config.quantId))
                .map((choice) => formatRow(choice))}
            </div>
            {choices.unavailable.size > 0 && (
              <details className="rt-unavailable">
                <summary>Why are some formats unavailable?</summary>
                {[...choices.unavailable].map(([reason, labels]) => (
                  <p key={reason}>
                    <strong>{labels.join(', ')}</strong> · {reason}
                  </p>
                ))}
                {otherRuntime && (
                  <button
                    type="button"
                    className="rt-link"
                    onClick={() => props.onSelectRuntimeSimulation(otherRuntime)}
                  >
                    Switch to {otherRuntime.engine.shortLabel} · {otherRuntime.effectiveQuantLabel}{' '}
                    · {otherRuntime.config.kvPrecisionId.toUpperCase()} KV
                  </button>
                )}
                <button type="button" className="rt-link" onClick={props.onCompareRuntimes}>
                  Compare serving engines
                </button>
              </details>
            )}
          </fieldset>
        )
      )}
      {choices && sim && (
        <fieldset>
          <legend>KV Cache Precision</legend>
          <p>
            {sim.kvCacheGB > 0 && sim.kvCacheGB < 0.01 ? '<0.01' : round2(sim.kvCacheGB)} GiB at{' '}
            {contextName(context)}. A smaller cache leaves room for longer conversations.
          </p>
          <div className="rt-cache">
            <button
              type="button"
              aria-label={'Auto cache · ' + autoSim?.config.kvPrecisionId.toUpperCase()}
              aria-pressed={!pinnedKvPrecisionId}
              onClick={() => onChangePinnedKvPrecisionId(null)}
            >
              Auto · {autoSim?.config.kvPrecisionId.toUpperCase()}
            </button>
            {choices.cache.map((id) => (
              <button
                key={id}
                type="button"
                aria-label={id.toUpperCase() + ' cache'}
                aria-pressed={id === pinnedKvPrecisionId}
                onClick={() => onChangePinnedKvPrecisionId(id)}
              >
                {id.toUpperCase()}
              </button>
            ))}
          </div>
        </fieldset>
      )}
      <div className="rt-fields">
        <label>
          {batchSize > 1 ? 'Context per user' : 'Target Context'}
          <select
            aria-label={batchSize > 1 ? 'Context per user in Tune' : 'Target Context in Tune'}
            value={context}
            onChange={(e) => props.onChangeTargetContext(Number(e.target.value))}
          >
            {contextOptions(model.maxContext, context).map((n) => (
              <option key={n} value={n}>
                {contextName(n)}
              </option>
            ))}
          </select>
        </label>
        <label>
          Concurrent users
          <select
            disabled={!!model.gguf && batchSize === 1}
            value={batchSize}
            onChange={(e) => props.onChangeBatchSize(Number(e.target.value))}
          >
            {userOptions(batchSize, !!model.gguf).map((n) => (
              <option key={n} value={n} disabled={!!model.gguf && n > 1}>
                {n}
              </option>
            ))}
          </select>
        </label>
      </div>
      {(showSpeed || canSpeculate) && (
        <details>
          <summary>Advanced workload</summary>
          <div className="rt-fields">
            {showSpeed && (
              <label>
                Min. speed for quality
                <select
                  value={props.minUsableTokPerSec}
                  onChange={(e) => props.onChangeMinUsableTokPerSec(Number(e.target.value))}
                >
                  {[10, 15, 30].map((n) => (
                    <option key={n} value={n}>
                      {n} tok/s
                    </option>
                  ))}
                </select>
              </label>
            )}
            {canSpeculate && (
              <label>
                Speculative decoding
                <select
                  value={speculativePreference}
                  onChange={(e) =>
                    props.onChangeSpeculativePreference(
                      e.target.value as typeof speculativePreference,
                    )
                  }
                >
                  <option value="auto">Auto</option>
                  <option value="off">Off</option>
                  {canMtp && <option value="mtp">MTP</option>}
                  {canDflash && <option value="dflash">DFlash</option>}
                </select>
              </label>
            )}
            {canSpeculate && speculativePreference !== 'off' && (
              <label>
                Workload
                <select
                  value={speculativeWorkload}
                  onChange={(e) =>
                    props.onChangeSpeculativeWorkload(e.target.value as typeof speculativeWorkload)
                  }
                >
                  <option value="code">Code</option>
                  <option value="prose">Prose</option>
                </select>
              </label>
            )}
          </div>
        </details>
      )}
      <details>
        <summary>Electricity cost</summary>
        <label className="rt-rate">
          Electricity rate (USD/kWh)
          <input
            type="number"
            inputMode="decimal"
            min={0.01}
            max={1}
            step={0.01}
            value={rate ?? rig.electricityUsdPerKwh ?? 0.16}
            onChange={(e) => setRate(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur();
            }}
            onBlur={(e) => {
              const value = e.target.valueAsNumber;
              if (Number.isFinite(value))
                props.onChangeElectricity(Math.max(0.01, Math.min(1, round2(value))));
              setRate(null);
            }}
          />
        </label>
      </details>
    </div>
  );
}
