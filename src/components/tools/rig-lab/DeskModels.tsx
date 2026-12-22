// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useMemo, useRef, useState, type KeyboardEvent } from 'react';
import {
  MODEL_FAMILY_TABS,
  MODEL_PRESETS,
  type CustomModelSpec,
  type ModelPreset,
} from '@lib/utils/llmVramEngine';
import { contextName } from './labWorkflow';
import { BASALT_REPO } from '@lib/utils/hfBasalt';
import { validateHfRepoInput } from '@lib/utils/hfConfigParser';
import { HfImportDialog } from '../HfImportDialog';
import { ToolIcon } from '../ToolControls';
import { DeskIcon } from './DeskIcon';
import './DeskModels.css';

interface DeskModelsProps {
  selectedModelId: string | null;
  onSelect: (id: string) => void;
  onClear: () => void;
  onImport: (spec: CustomModelSpec, notes: readonly string[]) => void;
  imported: readonly ModelPreset[];
}

const catalog = [...MODEL_PRESETS].sort((a, b) => Number(!!b.isFeatured) - Number(!!a.isFeatured));

function parameters(value: number) {
  return value < 1 ? Math.round(value * 1000) + 'M' : Number(value.toFixed(2)) + 'B';
}

function searchable(value: string) {
  return value.toLowerCase().replace(/[\s_()-]/g, '');
}

function findModels(imported: readonly ModelPreset[], query: string, family: string) {
  const words = query
    .split(/[\s/_,()-]+/)
    .map(searchable)
    .filter(Boolean);
  const matches: ModelPreset[] = [];
  const related: ModelPreset[] = [];
  for (const model of [...imported, ...catalog]) {
    if (family === 'Imported' && !imported.includes(model)) continue;
    if (family === 'Popular' && !model.isFeatured) continue;
    if (
      family !== 'Imported' &&
      family !== 'All' &&
      family !== 'Popular' &&
      family !== model.family
    )
      continue;
    const title = searchable(model.name);
    if (words.every((word) => title.includes(word))) {
      matches.push(model);
      continue;
    }
    const text = searchable(
      [
        model.name,
        model.shortName,
        model.family,
        model.aliases,
        model.hfRepoId,
        model.gguf?.filename,
        model.basalt?.filename,
        model.isMoE ? 'MoE' : 'Dense',
        parameters(model.totalParamsB),
        ...model.useCases,
      ].join('/'),
    );
    if (words.every((word) => text.includes(word))) related.push(model);
  }
  return [...matches, ...related];
}

export function DeskModels({
  selectedModelId,
  onSelect,
  onClear,
  onImport,
  imported,
}: DeskModelsProps) {
  const [query, setQuery] = useState('');
  const [family, setFamily] = useState('All');
  const [draft, setDraft] = useState<string | null>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const [cursor, setCursor] = useState(0);
  const trimmed = query.trim();
  const basaltMatch =
    !imported.some((model) => model.basalt) &&
    !trimmed.includes('/') &&
    /basalt/i.test(trimmed) &&
    searchable(BASALT_REPO).includes(searchable(trimmed));
  const source = basaltMatch
    ? BASALT_REPO
    : trimmed.startsWith('{') || (trimmed.includes('/') && validateHfRepoInput(trimmed).ok)
      ? trimmed
      : '';
  const rows = useMemo(
    () => (source ? [] : findModels(imported, trimmed, family)),
    [source, imported, trimmed, family],
  );
  const current =
    imported.find((model) => model.id === selectedModelId) ??
    MODEL_PRESETS.find((model) => model.id === selectedModelId);

  function update(nextQuery: string, nextFamily: string) {
    setCursor(0);
    setQuery(nextQuery);
    setFamily(nextFamily);
    if (list.current) list.current.scrollTop = 0;
  }

  function navigate(event: KeyboardEvent, index?: number) {
    if (event.nativeEvent.isComposing || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === 'Escape' && query) {
      event.preventDefault();
      event.stopPropagation();
      update('', family);
      search.current?.focus();
      return;
    }
    if (event.key === 'Enter' && index === undefined) {
      event.preventDefault();
      if (source) setDraft(source);
      else if (rows[0]) onSelect(rows[0].id);
      return;
    }
    if (!rows.length) return;
    const last = rows.length - 1;
    let next: number;
    if (event.key === 'ArrowDown') next = index === undefined ? 0 : Math.min(index + 1, last);
    else if (event.key === 'ArrowUp') next = index === undefined ? last : index - 1;
    else if (index !== undefined && event.key === 'Home') next = 0;
    else if (index !== undefined && event.key === 'End') next = last;
    else return;
    event.preventDefault();
    if (next < 0) search.current?.focus();
    else (list.current?.children[next] as HTMLButtonElement | undefined)?.focus();
  }

  return (
    <div className="desk-models">
      <div className="dm-controls">
        <label className="dm-search">
          <DeskIcon name="search" size={16} />
          <input
            ref={search}
            type="search"
            value={query}
            autoComplete="off"
            spellCheck={false}
            placeholder="Search models or paste a link"
            aria-label="Search models or paste a Hugging Face link"
            onKeyDown={(event) => navigate(event)}
            onChange={(event) => update(event.target.value, family)}
          />
        </label>
        <div className="dm-line">
          <label className="dm-family">
            <select
              aria-label="Model family"
              value={family}
              onChange={(event) => update(query, event.target.value)}
            >
              {imported.length > 0 && <option value="Imported">Imported</option>}
              {MODEL_FAMILY_TABS.map((name) => (
                <option key={name} value={name}>
                  {name === 'All' ? 'All families' : name}
                </option>
              ))}
            </select>
            <DeskIcon name="down" size={14} />
          </label>
          <button
            type="button"
            className="dm-action"
            aria-haspopup="dialog"
            onClick={() => setDraft(source || (trimmed.includes('/') ? trimmed : ''))}
          >
            <ToolIcon name="download" />
            Load Hugging Face
          </button>
        </div>
        {current && (
          <div className="dm-current">
            <ToolIcon name="check" />
            <bdi title={current.name}>{current.name}</bdi>
            <button
              type="button"
              className="dm-action"
              aria-label={'Unload ' + current.name}
              onClick={onClear}
            >
              Unload
            </button>
          </div>
        )}
      </div>
      {rows.length > 0 ? (
        <>
          <div role="status" className="dm-count">
            {rows.length} {rows.length === 1 ? 'model' : 'models'}
          </div>
          <div
            className="dm-list"
            ref={list}
            role="toolbar"
            aria-orientation="vertical"
            aria-label="Select a model"
          >
            {rows.map((model, index) => {
              const local = imported.includes(model);
              const selected = model.id === selectedModelId;
              return (
                <button
                  key={model.id}
                  type="button"
                  className="dm-row"
                  aria-pressed={selected}
                  onClick={() => onSelect(model.id)}
                  tabIndex={index === Math.min(cursor, rows.length - 1) ? 0 : -1}
                  onFocus={() => setCursor(index)}
                  onKeyDown={(event) => navigate(event, index)}
                >
                  <DeskIcon name={model.isMoE ? 'cube' : 'layers'} size={19} />
                  <span>
                    <bdi>{model.name}</bdi>
                    <small>
                      {local && 'Imported · '}
                      {parameters(model.totalParamsB)} {model.isMoE ? 'MoE' : 'dense'} ·{' '}
                      {contextName(model.maxContext)} context
                    </small>
                    {local && (model.gguf || model.hfRepoId) && (
                      <small className="dm-source">
                        <bdi>
                          {model.gguf?.filename ?? model.basalt?.filename ?? model.hfRepoId}
                        </bdi>
                      </small>
                    )}
                  </span>
                  {selected ? <ToolIcon name="check" /> : <DeskIcon name="arrow" size={16} />}
                </button>
              );
            })}
          </div>
        </>
      ) : (
        <div className="dm-empty" role="status">
          {basaltMatch ? (
            <button className="dm-action" type="button" onClick={() => setDraft(BASALT_REPO)}>
              <ToolIcon name="download" /> Import Qwen4 35B-A3B Basalt · NVFP4 or MXFP8
            </button>
          ) : source ? (
            <>
              Choose <strong>Load Hugging Face</strong> to review this{' '}
              {trimmed.startsWith('{') ? 'configuration' : 'repository or file'}.
            </>
          ) : (
            <>
              No matching models.
              <button
                type="button"
                className="dm-action"
                onClick={() => {
                  update('', 'All');
                  search.current?.focus();
                }}
              >
                Show all models
              </button>
            </>
          )}
        </div>
      )}
      {draft !== null && (
        <HfImportDialog
          lab
          initial={draft}
          close={() => setDraft(null)}
          apply={({ spec, detectedNotes }) => {
            setDraft(null);
            update('', 'All');
            onImport(spec, detectedNotes);
          }}
        />
      )}
    </div>
  );
}
