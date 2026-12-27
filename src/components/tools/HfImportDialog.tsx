// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { HfImportProgress, HfParseResult } from '@lib/utils/hfConfigParser';
import { BASALT_REPO } from '@lib/utils/hfBasalt';
import type { HfFileChoice } from '@lib/utils/hfGguf';
import {
  computeInferenceWeightBuckets,
  formatContextLabel,
  getLabQuantFormat,
  round2,
  type ModelPreset,
  type LabQuantId,
} from '@lib/utils/llmVramEngine';
import { ToolIcon } from './ToolControls';
import './HfImportDialog.css';

export function sourceFormatNote(
  model: ModelPreset,
  quantId: LabQuantId,
  effectiveQuantLabel: string,
) {
  const native = model.nativeQuantId;
  if (!native || (native === 'fp16' && !model.nativeQuantLabel && !model.nativeWeightsBpw))
    return 'The selected format is a simulation. Check that a matching file exists.';
  const label = model.nativeQuantLabel ?? getLabQuantFormat(native).shortLabel;
  const size = model.nativeWeightsBpw
    ? ' (~' + round2(computeInferenceWeightBuckets(model, native).totalWeightsGB) + ' GiB)'
    : '';
  const source = 'Source weights · ' + label + size + '.';
  return native === quantId
    ? source
    : source + ' ' + effectiveQuantLabel + ' is a simulated conversion.';
}

const examples = [
  ['Qwen 3.5', 'Qwen/Qwen3.5-35B-A3B'],
  ['Gemma 4', 'nvidia/Gemma-4-26B-A4B-NVFP4'],
  ['NemoChonk', 'mistralai/NemoChonk-Nano-95B-A7B-Preview'],
];
const labExamples = [...examples, ['Qwen4 Basalt', BASALT_REPO]];
const labOnly =
  'Basalt files require Simulation Lab. In Build, choose Load model and import this file there.';

const stages = {
  repository: 'Checking repository',
  configuration: 'Reading configuration',
  metadata: 'Checking weight metadata',
  analysis: 'Calculating model size',
};

function Progress({ progress }: { progress: HfImportProgress }) {
  const keys = Object.keys(stages);
  const index = keys.indexOf(progress.stage);
  const label = stages[progress.stage];
  const detail = progress.total
    ? progress.completed + ' of ' + progress.total + ' file headers'
    : progress.detail;
  return (
    <div className="hf-progress">
      <div className="hf-row" role="status" aria-atomic="true">
        <strong>{label}</strong>
        <span>
          Step {index + 1} of {keys.length}
        </span>
      </div>
      <div
        className="hf-track"
        role="progressbar"
        aria-label="Import progress"
        aria-valuemin={0}
        aria-valuemax={keys.length}
        aria-valuenow={index}
        aria-valuetext={'Step ' + (index + 1) + ' of ' + keys.length + ' · ' + label}
      >
        {keys.map((key, i) => (
          <span key={key} data-state={i < index ? 'done' : i === index ? 'running' : 'pending'} />
        ))}
      </div>
      <p>{detail || 'Reading metadata only'}</p>
    </div>
  );
}

function ModelPreview({ result }: { result: HfParseResult }) {
  const { spec, maxContext, estimateNotice } = result;
  const quant =
    spec.nativeQuantLabel ??
    spec.gguf?.quantId.toUpperCase() ??
    result.detectedQuantId?.toUpperCase();
  return (
    <div className="hf-preview">
      <div className="hf-done" role="status">
        <ToolIcon name="check" /> Model details loaded
      </div>
      <strong>
        <bdi>{spec.basalt?.filename ?? spec.gguf?.filename ?? spec.name}</bdi>
      </strong>
      <p>
        {[
          Number(spec.totalParamsB.toFixed(2)) + 'B parameters',
          spec.isMoE && Number(spec.activeParamsB.toFixed(2)) + 'B active',
          maxContext && formatContextLabel(maxContext) + ' context',
          quant,
          spec.gguf?.shardCount && spec.gguf.shardCount + ' verified parts',
        ]
          .filter(Boolean)
          .join(' · ')}
      </p>
      {estimateNotice && <p className="hf-notice">{estimateNotice}</p>}
    </div>
  );
}

interface DialogProps {
  initial: string;
  lab?: boolean;
  apply: (result: HfParseResult) => void;
  close: () => void;
}

export function HfImportDialog({ initial, lab = false, apply, close }: DialogProps) {
  const local = initial.trimStart().startsWith('{');
  const [paste, setPaste] = useState(local);
  const [repo, setRepo] = useState(local ? '' : initial);
  const [json, setJson] = useState(local ? initial : '');
  const [progress, setProgress] = useState<HfImportProgress | null>(null);
  const [error, setError] = useState('');
  const [choices, setChoices] = useState<readonly HfFileChoice[]>([]);
  const basaltChoices = choices[0]?.filename.endsWith('.basalt');
  const [result, setResult] = useState<HfParseResult | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const request = useRef<AbortController | null>(null);
  const titleId = useId();
  const fieldId = useId();
  const errorId = useId();
  const editing = !progress && !result;
  const source = (paste ? json : repo).trim();

  useLayoutEffect(() => {
    const modal = dialog.current!;
    const previous = document.activeElement;
    modal.showModal();
    return () => {
      request.current?.abort();
      modal.close();
      if (previous instanceof HTMLElement && previous.isConnected)
        previous.focus({ preventScroll: true });
    };
  }, []);

  useLayoutEffect(() => {
    const target = result
      ? '.hf-primary'
      : !editing
        ? '.hf-stop'
        : choices.length && !error
          ? '.hf-files button'
          : 'input,textarea';
    dialog.current?.querySelector<HTMLElement>(target)?.focus({ preventScroll: true });
  }, [editing, paste, choices.length, result, !!error]);

  function reset() {
    request.current?.abort();
    request.current = null;
    setError('');
    setProgress(null);
    setResult(null);
    setChoices([]);
  }

  async function load(value = source) {
    if (!value || request.current) return;
    const controller = new AbortController();
    const { signal } = controller;
    request.current = controller;
    setError('');
    setProgress({ stage: paste ? 'analysis' : 'repository' });
    try {
      const parser = await import('@lib/utils/hfConfigParser');
      if (signal.aborted) return;
      const parsed = paste
        ? parser.parseHuggingFaceConfigJson(JSON.parse(value))
        : await parser.fetchHuggingFaceConfig(value, {
            signal,
            onProgress: (update) => {
              if (!signal.aborted) setProgress(update);
            },
          });
      if (signal.aborted) return;
      if (parsed.spec.basalt && !lab) setError(labOnly);
      else setResult(parsed);
    } catch (err) {
      if (signal.aborted) return;
      if (err instanceof Error && 'choices' in err && Array.isArray(err.choices)) {
        if (!lab && err.choices.some((file) => file.filename.endsWith('.basalt')))
          setError(labOnly);
        else setChoices(err.choices);
      } else {
        setError(
          paste && err instanceof SyntaxError
            ? 'Invalid JSON. Paste the complete contents of config.json or params.json.'
            : err instanceof Error
              ? err.message
              : 'Unable to load this model. Check the link and try again.',
        );
      }
    } finally {
      if (!signal.aborted) {
        request.current = null;
        setProgress(null);
      }
    }
  }

  return createPortal(
    <dialog
      ref={dialog}
      className="hf-dialog"
      aria-labelledby={titleId}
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
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (result) apply(result);
          else if (!progress && !choices.length) void load();
        }}
      >
        <header className="hf-row">
          <h2 id={titleId}>Import from Hugging Face</h2>
          <button className="hf-close" type="button" onClick={close} aria-label="Close import">
            <svg
              viewBox="0 0 24 24"
              width="18"
              height="18"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <path d="M6 6l12 12M6 18 18 6" />
            </svg>
          </button>
        </header>
        {result ? (
          <ModelPreview result={result} />
        ) : progress ? (
          <div className="hf-loading">
            <div className="hf-source">
              <bdi>{paste ? 'Pasted configuration' : repo}</bdi>
            </div>
            <Progress progress={progress} />
          </div>
        ) : (
          <div className="hf-fields">
            <label htmlFor={fieldId}>
              {paste ? 'Paste config.json or params.json' : 'Model ID or Hugging Face URL'}
            </label>
            {paste ? (
              <textarea
                id={fieldId}
                value={json}
                rows={5}
                placeholder='{"num_hidden_layers": 32, "hidden_size": 4096, …}'
                spellCheck={false}
                aria-invalid={!!error}
                aria-describedby={error ? errorId : undefined}
                onChange={(event) => {
                  setError('');
                  setJson(event.target.value);
                }}
              />
            ) : (
              <input
                id={fieldId}
                type="text"
                autoComplete="off"
                autoCapitalize="none"
                placeholder={
                  lab
                    ? 'org/model or a GGUF or Basalt file link'
                    : 'org/model or a link to a GGUF file'
                }
                spellCheck={false}
                value={repo}
                aria-invalid={!!error}
                aria-describedby={error ? errorId : undefined}
                onChange={(event) => {
                  const value = event.target.value;
                  reset();
                  if (value.trimStart().startsWith('{')) {
                    setJson(value);
                    setPaste(true);
                  } else setRepo(value);
                }}
              />
            )}
            {error && (
              <p id={errorId} role="alert">
                <ToolIcon name="warn" />
                <span>
                  {error}
                  {error === labOnly && (
                    <>
                      {' '}
                      <a href="/tools/llm-rig-lab/">Open Simulation Lab</a>
                    </>
                  )}
                </span>
              </p>
            )}
            {choices.length > 0 ? (
              <div className="hf-files">
                <p role="status">
                  Choose a {basaltChoices ? 'Basalt' : 'GGUF'} file ({choices.length})
                </p>
                {basaltChoices && (
                  <p>
                    NVFP4 uses less memory. MXFP8 keeps more precision. Both target NVIDIA Blackwell
                    GPUs.
                  </p>
                )}
                <div>
                  {choices.map((file) => (
                    <button
                      key={file.url}
                      type="button"
                      className="hf-row"
                      onClick={() => void load(file.url)}
                    >
                      <bdi>{file.filename}</bdi>
                      <span>
                        {file.shardCount ? file.shardCount + ' parts · ' : ''}
                        {(file.fileSize / 2 ** 30).toFixed(2)} GiB
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              !error && (
                <>
                  <p>
                    {paste
                      ? 'Parsed locally for an architecture estimate.'
                      : 'Reads model details without downloading the weights.'}
                  </p>
                  {!paste && (
                    <div className="hf-examples">
                      Try
                      {(lab ? labExamples : examples).map(([label, id]) => (
                        <button
                          key={id}
                          type="button"
                          onClick={() => {
                            setRepo(id);
                            void load(id);
                          }}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  )}
                </>
              )
            )}
          </div>
        )}
        <footer className="hf-row">
          {progress ? (
            <button className="hf-stop" type="button" onClick={reset}>
              Cancel import
            </button>
          ) : result ? (
            <>
              <button className="hf-link" type="button" onClick={() => setResult(null)}>
                Back
              </button>
              <button className="hf-primary" type="submit">
                {result.estimateNotice ? 'Use estimate' : 'Use model'}
                <ToolIcon name="arrow" />
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                className="hf-link"
                onClick={() => {
                  reset();
                  setPaste(!paste);
                }}
              >
                {paste ? 'Use a model ID or URL' : 'Paste JSON instead'}
              </button>
              {!choices.length && (
                <button type="submit" disabled={!source} className="hf-primary">
                  {error ? 'Try again' : paste ? 'Read JSON' : 'Load model'}
                  <ToolIcon name="arrow" />
                </button>
              )}
            </>
          )}
        </footer>
      </form>
    </dialog>,
    document.body,
  );
}
