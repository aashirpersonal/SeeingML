// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import {
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
} from 'react';
import {
  GPU_PRESETS,
  MODEL_FAMILY_TABS,
  MODEL_PRESETS,
  formatContextLabel,
  type CustomGpuSpec,
  type CustomModelSpec,
  type GpuCategory,
  type GpuPreset,
  type ModelPreset,
  type QuantId,
} from '@lib/utils/llmVramEngine';
import {
  fetchHuggingFaceConfig,
  parseHuggingFaceConfigJson,
  validateHfRepoInput,
  type HfParseResult,
} from '@lib/utils/hfConfigParser';
import type { HfGgufChoice } from '@lib/utils/hfGguf';
import './SearchablePickers.css';

interface ModelPickerProps {
  selectedModelId: string;
  resolvedModel: ModelPreset;
  showFileSource?: boolean;
  resetSignal?: number;
  onSelectPreset: (preset: ModelPreset) => void;
  onSelectCustom: () => void;
  onImportHfModel: (spec: CustomModelSpec, maxContext?: number, detectedQuantId?: QuantId) => void;
}

interface GpuPickerProps {
  availableIds?: ReadonlySet<string>;
  selectedGpuId: string;
  resolvedGpu: GpuPreset;
  customGpu: CustomGpuSpec;
  onSelectPreset: (gpu: GpuPreset) => void;
  onSelectCustom: () => void;
}

const icons = {
  model: 'M12 3 2 8l10 5 10-5-10-5ZM2 12l10 5 10-5M2 16l10 5 10-5',
  device: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  down: 'm6 9 6 6 6-6',
  close: 'M6 6l12 12M6 18 18 6',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
  check: 'm4 12 5 5L20 6',
  plus: 'M12 5v14M5 12h14',
  load: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
};

function Icon({ name }: { name: keyof typeof icons }) {
  return (
    <svg
      width="17"
      height="17"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={icons[name]} />
    </svg>
  );
}

const familyLabels: Record<string, string> = {
  'Meta Llama': 'Llama',
  'Alibaba Qwen': 'Qwen',
  'Google Gemma': 'Gemma',
  'NVIDIA Nemotron': 'Nemotron',
  'Mistral AI': 'Mistral',
  'Kimi & Frontier CN': 'Kimi / CN',
  'Frontier MoE': 'Frontier',
  'OpenAI & Phi': 'OpenAI / Phi',
  'Edge & Hybrid SSM': 'Edge / SSM',
  'Global Open-Weight': 'Global',
};

const deviceFilters: readonly ('All' | GpuCategory)[] = [
  'All',
  'Consumer GPU',
  'Unified Memory',
  'CPU / System RAM',
  'Workstation',
  'Data Center',
];

interface Entry<T> {
  item: T;
  name: string;
  detail: string;
  metric: string;
  group: string;
  keywords: string;
  featured?: boolean;
}

function modelEntry(m: ModelPreset): Entry<ModelPreset> {
  const detail = [
    m.isMoE ? `${m.activeParamsB}B active` : 'Dense',
    `${m.layers} layers`,
    m.attentionType.toUpperCase(),
    m.attentionLayerRatio && m.attentionLayerRatio < 1 && 'Hybrid',
    m.swaLocalRatio && 'SWA',
    m.isVision && 'Vision',
  ]
    .filter(Boolean)
    .join(' · ');
  return {
    item: m,
    name: m.name,
    group: m.family,
    featured: m.isFeatured,
    metric: formatContextLabel(m.maxContext),
    detail,
    keywords: [
      m.id,
      m.family,
      m.shortName,
      m.aliases,
      m.architectureNote,
      m.hfRepoId,
      `${m.totalParamsB}B`,
      m.isMoE && 'MoE',
      detail,
    ]
      .filter(Boolean)
      .join(' '),
  };
}

function deviceEntry(g: GpuPreset): Entry<GpuPreset> {
  const memory = g.isCpuOnly ? 'CPU RAM' : g.isUnified ? 'Unified' : '';
  const detail = [
    `${g.bandwidthGBs.toLocaleString('en-US')} GB/s`,
    memory,
    (g.isCpuOnly || g.isUnified) &&
      g.defaultUsableRatio &&
      `~${Math.round(g.vramGB * g.defaultUsableRatio)} GB usable`,
    g.priceUsd && `~$${g.priceUsd.toLocaleString('en-US')}`,
    g.cloudUsdPerHr && `~$${g.cloudUsdPerHr.toFixed(2)}/hr`,
  ]
    .filter(Boolean)
    .join(' · ');
  return {
    item: g,
    name: g.name,
    group: g.category,
    metric: `${g.vramGB} GB`,
    detail,
    keywords: [
      g.id,
      g.shortName,
      g.category,
      g.vendor,
      g.formFactor,
      g.extraNote,
      memory,
      `${g.vramGB}gb`,
    ].join(' '),
  };
}

const modelEntries = MODEL_PRESETS.map(modelEntry);
const deviceEntries = GPU_PRESETS.map(deviceEntry);

interface PickerProps<T extends { id: string }> {
  kind: 'model' | 'device';
  selected: string;
  title: string;
  summary: string;
  hint: string;
  items: Entry<T>[];
  filters: readonly string[];
  onPick: (item: T) => void;
  onCustom: () => void;
  onImport?: (query: string) => void;
  onOpen?: () => void;
}

// A manual popover stays attached to the island for assistive technology and
// reaches the browser's top layer even inside clipped panels and embeds.
function CatalogPicker<T extends { id: string }>({
  kind,
  selected,
  title,
  summary,
  hint,
  items,
  filters,
  onPick,
  onCustom,
  onImport,
  onOpen,
}: PickerProps<T>) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<string>(filters[0]);
  const [cursor, setCursor] = useState(0);
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const listId = useId();
  const model = kind === 'model';
  const trimmed = query.trim();
  const json = trimmed.startsWith('{');
  const canImport =
    onImport && (json || (trimmed.includes('/') && validateHfRepoInput(trimmed).ok));

  const visible = useMemo(() => {
    if (json) return [];
    const words = trimmed
      .toLowerCase()
      .split(/[\s/_,()-]+/)
      .filter(Boolean);
    if (!words.length)
      return items.filter(
        (entry) =>
          filter === 'All' ||
          (filter === 'Popular'
            ? entry.featured || entry.item.id === selected
            : entry.group === filter),
      );
    // Search all groups. Prefer matches on the display name before metadata.
    const matches: Entry<T>[] = [];
    const other: Entry<T>[] = [];
    for (const entry of items) {
      const name = entry.name.toLowerCase();
      if (words.every((word) => name.includes(word))) matches.push(entry);
      else {
        const haystack = name + ' ' + entry.keywords.toLowerCase();
        if (words.every((word) => haystack.includes(word))) other.push(entry);
      }
    }
    return [...matches, ...other];
  }, [trimmed, json, filter, items, selected]);

  function close(restore = true) {
    setOpen(false);
    setQuery('');
    if (restore) trigger.current?.focus({ preventScroll: true });
  }

  function show() {
    onOpen?.();
    setCursor(
      Math.max(
        0,
        visible.findIndex((row) => row.item.id === selected),
      ),
    );
    setOpen(true);
  }

  useLayoutEffect(() => {
    if (!open) return;
    const anchor = trigger.current!;
    const menu = panel.current!;
    const viewport = window.visualViewport;
    function place() {
      const box = anchor.getBoundingClientRect();
      const w = viewport?.width ?? window.innerWidth;
      const h = viewport?.height ?? window.innerHeight;
      const x = viewport?.offsetLeft ?? 0;
      const y = viewport?.offsetTop ?? 0;
      const gap = 8;
      const width = Math.min(w - 2 * gap, Math.max(box.width, 396));
      const below = y + h - box.bottom - 2 * gap;
      const above = box.top - y - 2 * gap;
      const sheet = w < 560 || Math.max(below, above) < 280;
      const up = !sheet && below < 340 && above > below;
      const size = sheet ? Math.min(520, h - gap * 2) : Math.min(422, up ? above : below);
      Object.assign(menu.style, {
        width: `${width}px`,
        height: `${size}px`,
        left: `${sheet ? x + (w - width) / 2 : Math.max(x + gap, Math.min(box.left, x + w - width - gap))}px`,
        top: `${sheet ? y + (h - size) / 2 : up ? box.top - gap - size : box.bottom + gap}px`,
      });
      menu.dataset.sheet = String(sheet);
    }
    menu.showPopover?.();
    place();
    input.current?.focus({ preventScroll: true });
    const dismiss = (event: Event) => {
      const inside = event.target as Node;
      if (!menu.contains(inside) && !anchor.contains(inside)) close(false);
    };
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('focusin', dismiss);
    window.addEventListener('resize', place);
    window.addEventListener('scroll', place, true);
    viewport?.addEventListener('resize', place);
    viewport?.addEventListener('scroll', place);
    return () => {
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('focusin', dismiss);
      window.removeEventListener('resize', place);
      window.removeEventListener('scroll', place, true);
      viewport?.removeEventListener('resize', place);
      viewport?.removeEventListener('scroll', place);
    };
  }, [open]);

  useLayoutEffect(() => {
    if (!open || !list.current) return;
    const row = list.current.children[cursor] as HTMLElement | undefined;
    if (row) row.scrollIntoView?.({ block: 'nearest' });
  }, [open, cursor, visible]);

  function choose(entry: Entry<T>) {
    close();
    onPick(entry.item);
  }

  function importQuery() {
    close(false);
    onImport?.(trimmed);
  }

  function navigate(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    const last = visible.length - 1;
    if (event.key === 'Enter') {
      event.preventDefault();
      if (canImport) importQuery();
      else if (visible[cursor]) choose(visible[cursor]);
      return;
    }
    if (last < 0 || event.altKey || event.metaKey || event.ctrlKey) return;
    const size = Math.max(1, Math.floor((list.current?.clientHeight ?? 0) / 50));
    const moves: Record<string, number> = {
      ArrowDown: cursor === last ? 0 : cursor + 1,
      ArrowUp: cursor === 0 ? last : cursor - 1,
      PageDown: Math.min(last, cursor + size),
      PageUp: Math.max(0, cursor - size),
    };
    if (!trimmed) {
      moves.Home = 0;
      moves.End = last;
    }
    if (Object.hasOwn(moves, event.key)) {
      event.preventDefault();
      setCursor(moves[event.key]);
    }
  }

  function selectFilter(next: string) {
    setFilter(next);
    setQuery('');
    setCursor(0);
    input.current?.focus({ preventScroll: true });
  }

  const quick = model ? ['Popular', 'All'] : ['All'];
  const searchLabel = model ? 'Search LLM models' : 'Search GPUs and Apple Silicon';
  return (
    <div className="sml-picker">
      <button
        type="button"
        className="sml-pick-trigger"
        ref={trigger}
        title={hint}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={`${model ? 'Model' : 'Hardware'}, ${title}, ${summary}`}
        aria-controls={open ? listId : undefined}
        onClick={() => (open ? close() : show())}
        onKeyDown={(event) => {
          if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            event.preventDefault();
            show();
          }
        }}
      >
        <Icon name={kind} />
        <span className="sml-pick-name">{title}</span>
        <span className="sml-pick-meta">{summary}</span>
        <Icon name="down" />
      </button>
      {open && (
        <div
          ref={panel}
          className="sml-pick-menu"
          popover="manual"
          onKeyDown={(event) => {
            if (event.key === 'Escape') {
              event.preventDefault();
              event.stopPropagation();
              close();
            }
          }}
        >
          <div className="sml-pick-search">
            <Icon name="search" />
            <input
              type="search"
              ref={input}
              value={query}
              role="combobox"
              aria-label={searchLabel}
              aria-controls={listId}
              aria-expanded="true"
              aria-autocomplete="list"
              aria-activedescendant={visible[cursor] ? `${listId}-${cursor}` : undefined}
              autoComplete="off"
              autoCapitalize="none"
              spellCheck={false}
              placeholder={
                model
                  ? 'Search models or paste a Hugging Face link'
                  : 'Search GPUs, Macs or CPU memory'
              }
              onChange={(event) => {
                setQuery(event.target.value);
                setCursor(0);
              }}
              onKeyDown={navigate}
            />
            <button
              type="button"
              className="sml-pick-close"
              aria-label="Close search"
              onClick={() => close()}
            >
              <Icon name="close" />
            </button>
          </div>
          <div className="sml-pick-filter">
            {quick.map((name) => (
              <button
                key={name}
                type="button"
                aria-pressed={!trimmed && filter === name}
                onClick={() => selectFilter(name)}
              >
                {name}
              </button>
            ))}
            <select
              value={trimmed || quick.includes(filter) ? '' : filter}
              aria-label={model ? 'Model family' : 'Hardware type'}
              onChange={(event) => selectFilter(event.target.value || 'All')}
            >
              <option value="">{model ? 'Family' : 'Device type'}</option>
              {filters
                .filter((f) => !quick.includes(f))
                .map((f) => (
                  <option key={f} value={f}>
                    {familyLabels[f] ?? f}
                  </option>
                ))}
            </select>
            <span role="status">
              {visible.length} <span className="sr-only">results</span>
            </span>
          </div>
          {canImport && (
            <button type="button" className="sml-pick-action" onClick={importQuery}>
              <Icon name="load" /> {json ? 'Review config.json' : 'Import from Hugging Face'}
            </button>
          )}
          <div
            ref={list}
            id={listId}
            className="sml-pick-results"
            role="listbox"
            aria-label={model ? 'Models' : 'Hardware devices'}
          >
            {visible.map((entry, i) => (
              <button
                key={entry.item.id}
                id={`${listId}-${i}`}
                type="button"
                role="option"
                aria-selected={selected === entry.item.id}
                data-active={cursor === i}
                tabIndex={-1}
                title={entry.name}
                onMouseDown={(event) => event.preventDefault()}
                onClick={() => choose(entry)}
              >
                <span className="sml-pick-lines">
                  <span className="sml-pick-name">{entry.name}</span>
                  <span>{entry.detail}</span>
                </span>
                <span className="sml-pick-meta">{entry.metric}</span>
                {selected === entry.item.id && <Icon name="check" />}
              </button>
            ))}
          </div>
          {!visible.length && !canImport && (
            <p className="sml-pick-empty">
              No match. Try a shorter name{model ? ' or a Hugging Face link' : ' or a memory size'}.
            </p>
          )}
          <button
            type="button"
            className="sml-pick-action"
            onClick={() => {
              close();
              onCustom();
            }}
          >
            <Icon name="plus" /> {model ? 'Custom model architecture' : 'Custom hardware'}
          </button>
        </div>
      )}
    </div>
  );
}

const examples = [
  'Qwen/Qwen3.5-35B-A3B',
  'nvidia/Gemma-4-26B-A4B-NVFP4',
  'nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4',
];

interface ImportPanelProps {
  initial: string;
  apply: (result: HfParseResult) => void;
  close: () => void;
}

function ImportPanel({ initial, apply, close }: ImportPanelProps) {
  const fromJson = initial.startsWith('{');
  const [repo, setRepo] = useState(fromJson ? '' : initial);
  const [paste, setPaste] = useState(fromJson);
  const [json, setJson] = useState(fromJson ? initial : '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [choices, setChoices] = useState<readonly HfGgufChoice[]>([]);
  const generation = useRef(0);
  const container = useRef<HTMLDivElement>(null);
  const repoInput = useRef<HTMLInputElement>(null);
  const configInput = useRef<HTMLTextAreaElement>(null);
  const fieldId = useId();

  useLayoutEffect(
    () => () => {
      generation.current++;
    },
    [],
  );
  useEffect(() => {
    const field = paste ? configInput.current : repoInput.current;
    field?.focus({ preventScroll: true });
    field?.scrollIntoView?.({ block: 'nearest' });
  }, [paste]);

  function clear() {
    generation.current++;
    setBusy(false);
    setError('');
    setChoices([]);
  }

  async function load(value = repo) {
    const checked = validateHfRepoInput(value);
    if (!checked.ok) {
      setError(checked.error);
      return;
    }
    const token = ++generation.current;
    setBusy(true);
    setError('');
    const current = () => generation.current === token && container.current?.isConnected;
    try {
      const result = await fetchHuggingFaceConfig(value);
      if (current()) apply(result);
    } catch (err) {
      if (!current()) return;
      if (err instanceof Error && 'choices' in err && Array.isArray(err.choices)) {
        setChoices(err.choices);
      } else {
        setError(
          err instanceof Error
            ? err.message
            : 'Unable to read this model. Check the link and try again.',
        );
      }
    } finally {
      if (current()) setBusy(false);
    }
  }

  function parse() {
    if (!json.trim()) {
      setError('Paste the contents of config.json to continue.');
      return;
    }
    try {
      // A local edit is not proof that the pasted geometry belongs to a remote repository.
      apply(parseHuggingFaceConfigJson(JSON.parse(json)));
    } catch (err) {
      setError(
        err instanceof SyntaxError
          ? 'Invalid JSON. Paste the complete config.json file.'
          : err instanceof Error
            ? err.message
            : 'This configuration could not be read.',
      );
    }
  }

  return (
    <div
      className="sml-pick-import"
      ref={container}
      onKeyDown={(e) => {
        if (e.key === 'Escape') {
          e.stopPropagation();
          close();
        }
      }}
    >
      {!paste ? (
        <>
          <label htmlFor={fieldId}>Hugging Face repository or file</label>
          <div className="sml-pick-inline">
            <input
              ref={repoInput}
              id={fieldId}
              value={repo}
              type="text"
              autoCapitalize="none"
              autoComplete="off"
              spellCheck={false}
              placeholder="org/model or Hugging Face file URL"
              aria-invalid={!!error}
              onChange={(e) => {
                clear();
                if (e.target.value.trimStart().startsWith('{')) {
                  setJson(e.target.value);
                  setPaste(true);
                } else setRepo(e.target.value);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  if (!busy) void load();
                }
              }}
            />
            <button
              type="button"
              disabled={busy}
              onClick={() => void load()}
              className="sml-pick-submit"
            >
              {busy ? 'Loading…' : 'Fetch'}
            </button>
          </div>
          {busy && <p role="status">Reading model metadata…</p>}
          {!choices.length ? (
            <>
              <p>Paste a public model ID or a link to a specific GGUF file.</p>
              <details>
                <summary>Try an example</summary>
                {examples.map((ex) => (
                  <button
                    key={ex}
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setRepo(ex);
                      void load(ex);
                    }}
                  >
                    {ex}
                  </button>
                ))}
              </details>
            </>
          ) : (
            <div className="sml-pick-files">
              <p role="status">
                Choose one of {choices.length} GGUF files to use its exact weight format.
              </p>
              <div>
                {choices.map((file) => (
                  <button
                    type="button"
                    key={file.url}
                    disabled={busy}
                    onClick={() => void load(file.url)}
                  >
                    <bdi>{file.filename}</bdi>
                    <span className="sml-pick-meta">
                      {(file.fileSize / 2 ** 30).toFixed(2)} GiB
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </>
      ) : (
        <>
          <label htmlFor={fieldId}>Paste raw config.json</label>
          <textarea
            id={fieldId}
            ref={configInput}
            rows={5}
            spellCheck={false}
            placeholder='{"num_hidden_layers": 32, "hidden_size": 4096, …}'
            value={json}
            onChange={(e) => {
              clear();
              setJson(e.target.value);
            }}
            aria-invalid={!!error}
          />
          <button type="button" className="sml-pick-submit" onClick={parse}>
            Use configuration
          </button>
        </>
      )}
      {error && <p role="alert">{error}</p>}
      <button
        type="button"
        className="sml-pick-link"
        onClick={() => {
          clear();
          setPaste(!paste);
        }}
      >
        {paste ? 'Use a repository or file URL' : 'Paste config.json instead'}
      </button>
    </div>
  );
}

export function ModelPicker({
  selectedModelId,
  resolvedModel,
  showFileSource,
  resetSignal,
  onSelectPreset,
  onSelectCustom,
  onImportHfModel,
}: ModelPickerProps) {
  const [draft, setDraft] = useState<string | null>(null);
  const [notice, setNotice] = useState('');
  const importButton = useRef<HTMLButtonElement>(null);
  const showImport = draft !== null;
  const file = showFileSource && resolvedModel.gguf;
  useLayoutEffect(() => {
    setDraft(null);
  }, [selectedModelId, resetSignal]);
  useEffect(() => {
    setNotice('');
  }, [resetSignal]);
  function closeImport() {
    setDraft(null);
    importButton.current?.focus({ preventScroll: true });
  }
  return (
    <div className="sml-pick-model">
      <div className="sml-pick-caption">
        <span>Model</span>
        <button
          ref={importButton}
          type="button"
          className="sml-pick-link"
          aria-expanded={showImport}
          onClick={() => {
            setNotice('');
            setDraft(showImport ? null : file ? (resolvedModel.hfRepoId ?? '') : '');
          }}
        >
          <Icon name={showImport ? 'close' : 'load'} />
          {showImport ? 'Close HF Import' : file ? 'Choose another file' : 'Load Hugging Face'}
        </button>
      </div>
      <CatalogPicker
        key={resetSignal}
        kind="model"
        selected={selectedModelId}
        title={resolvedModel.name}
        summary={`${formatContextLabel(resolvedModel.maxContext)} context`}
        hint={resolvedModel.architectureNote}
        items={modelEntries}
        filters={MODEL_FAMILY_TABS}
        onOpen={() => {
          setDraft(null);
          setNotice('');
        }}
        onPick={onSelectPreset}
        onCustom={onSelectCustom}
        onImport={setDraft}
      />
      {file && (
        <p className="tw-note">
          {resolvedModel.hfRepoId && resolvedModel.hfRepoId + ' / '}
          {file.filename}
        </p>
      )}
      {showImport && (
        <ImportPanel
          initial={draft}
          close={closeImport}
          apply={(result) => {
            closeImport();
            setNotice(
              result.spec.gguf
                ? ''
                : [`Loaded ${result.spec.name}`, ...result.detectedNotes].join(' · '),
            );
            onImportHfModel(result.spec, result.maxContext, result.detectedQuantId);
          }}
        />
      )}
      {notice && selectedModelId === 'custom' && (
        <details className="sml-pick-notes">
          <summary>Import details</summary>
          <p>{notice}</p>
        </details>
      )}
    </div>
  );
}

export function GpuPicker({
  availableIds,
  selectedGpuId,
  resolvedGpu,
  onSelectPreset,
  onSelectCustom,
}: GpuPickerProps) {
  const info = deviceEntry(resolvedGpu);
  const items = useMemo(
    () =>
      availableIds
        ? deviceEntries.filter((entry) => availableIds.has(entry.item.id))
        : deviceEntries,
    [availableIds],
  );
  return (
    <CatalogPicker
      kind="device"
      selected={selectedGpuId}
      title={info.name}
      hint={info.detail}
      summary={
        info.name.includes(info.metric)
          ? `${resolvedGpu.bandwidthGBs.toLocaleString('en-US')} GB/s`
          : info.metric
      }
      items={items}
      filters={deviceFilters.filter(
        (filter) => filter === 'All' || items.some((item) => item.group === filter),
      )}
      onPick={onSelectPreset}
      onCustom={onSelectCustom}
    />
  );
}
