// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useEffect, useId, useMemo, useRef, useState } from 'react';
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
} from '@lib/utils/hfConfigParser';

const HF_EXAMPLE_REPOS = [
  'Qwen/Qwen3.5-35B-A3B',
  'nvidia/Gemma-4-26B-A4B-NVFP4',
  'nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4',
] as const;

// ─── Searchable Model Picker + Hugging Face config.json Importer ─────────────

interface ModelPickerProps {
  selectedModelId: string;
  resolvedModel: ModelPreset;
  resetSignal?: number;
  onSelectPreset: (preset: ModelPreset) => void;
  onSelectCustom: () => void;
  onImportHfModel: (spec: CustomModelSpec, maxContext?: number, detectedQuantId?: QuantId) => void;
}

function shortFamilyLabel(fam: string): string {
  switch (fam) {
    case 'All':
      return `All (${MODEL_PRESETS.length})`;
    case 'Meta Llama':
      return 'Llama';
    case 'Alibaba Qwen':
      return 'Qwen';
    case 'Google Gemma':
      return 'Gemma';
    case 'NVIDIA Nemotron':
      return 'Nemotron';
    case 'Mistral AI':
      return 'Mistral';
    case 'Kimi & Frontier CN':
      return 'Kimi / CN';
    case 'Frontier MoE':
      return 'Frontier';
    case 'OpenAI & Phi':
      return 'OpenAI / Phi';
    case 'Edge & Hybrid SSM':
      return 'Edge / SSM';
    case 'Global Open-Weight':
      return 'Global';
    default:
      return fam;
  }
}

export function ModelPicker({
  selectedModelId,
  resolvedModel,
  resetSignal = 0,
  onSelectPreset,
  onSelectCustom,
  onImportHfModel,
}: ModelPickerProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [familyFilter, setFamilyFilter] = useState<string>('Popular');
  const [showHfPanel, setShowHfPanel] = useState(false);
  const [hfRepoInput, setHfRepoInput] = useState('');
  const [showPasteBox, setShowPasteBox] = useState(false);
  const [pasteJson, setPasteJson] = useState('');
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState('');
  const [hfSuccess, setHfSuccess] = useState('');

  const wrapRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const searchId = useId();
  const hfInputId = useId();
  const pasteId = useId();

  useEffect(() => {
    if (resetSignal === 0) return;
    setShowHfPanel(false);
    setShowPasteBox(false);
    setHfError('');
    setHfSuccess('');
    setQuery('');
  }, [resetSignal]);

  useEffect(() => {
    if (!open) return;
    searchInputRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    const onPointer = (e: PointerEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onPointer);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onPointer);
    };
  }, [open]);

  const filteredModels = useMemo(() => {
    const q = query.trim().toLowerCase();
    const tokens = q ? q.split(/[\s/_,-]+/).filter(Boolean) : [];
    return MODEL_PRESETS.filter((m) => {
      // Typing any search query searches across ALL 145+ models regardless of active family tab
      if (tokens.length > 0) {
        const haystack =
          `${m.name} ${m.shortName} ${m.aliases ?? ''} ${m.family} ${m.architectureNote} ${m.hfRepoId ?? ''} ${m.id}`.toLowerCase();
        return tokens.every((tok) => haystack.includes(tok));
      }
      if (familyFilter === 'Popular') return Boolean(m.isFeatured) || m.id === selectedModelId;
      if (familyFilter === 'All') return true;
      return m.family === familyFilter;
    });
  }, [query, familyFilter, selectedModelId]);

  async function handleHfFetch(overrideRepo?: string) {
    const rawInput = overrideRepo ?? hfRepoInput;
    setHfError('');
    setHfSuccess('');

    const checked = validateHfRepoInput(rawInput);
    if (!checked.ok) {
      setHfError(checked.error);
      return;
    }

    if (overrideRepo !== undefined) {
      setHfRepoInput(overrideRepo);
    }

    // A closed or replaced import panel must not apply its pending response.
    const importField = document.getElementById(hfInputId);
    setHfLoading(true);
    try {
      const res = await fetchHuggingFaceConfig(rawInput);
      if (!importField?.isConnected) return;
      onImportHfModel(res.spec, res.maxContext, res.detectedQuantId);
      if (res.spec.gguf) {
        setShowHfPanel(false);
      } else {
        setHfSuccess(
          `Loaded ${res.spec.name} (${res.spec.totalParamsB}B): ${res.detectedNotes.join(' · ')}`,
        );
      }
      setOpen(false);
    } catch (err) {
      if (!importField?.isConnected) return;
      setHfError(err instanceof Error ? err.message : 'Failed to load model from Hugging Face.');
    } finally {
      setHfLoading(false);
    }
  }

  function handlePasteImport() {
    setHfError('');
    setHfSuccess('');
    if (!pasteJson.trim()) {
      setHfError('Paste the contents of config.json first.');
      return;
    }
    try {
      const parsed = JSON.parse(pasteJson);
      const res = parseHuggingFaceConfigJson(parsed, hfRepoInput || undefined);
      onImportHfModel(res.spec, res.maxContext, res.detectedQuantId);
      setHfSuccess(
        `Parsed ${res.spec.name} (${res.spec.totalParamsB}B): ${res.detectedNotes.join(' · ')}`,
      );
      setShowPasteBox(false);
      setOpen(false);
    } catch (err) {
      setHfError(err instanceof Error ? err.message : 'Invalid JSON syntax.');
    }
  }

  return (
    <div ref={wrapRef} className="relative flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
          1. Model ({MODEL_PRESETS.length} presets + HF)
        </span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setShowHfPanel((v) => !v);
              setOpen(false);
            }}
            aria-expanded={showHfPanel}
            className="min-h-[28px] cursor-pointer rounded-full border border-[var(--color-accent)]/50 bg-[var(--color-accent-subtle)] px-2.5 py-0.5 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            {showHfPanel ? 'Close HF Import' : 'Load Hugging Face'}
          </button>
        </div>
      </div>

      {/* Picker Trigger */}
      <button
        type="button"
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => {
          setOpen((v) => !v);
          setShowHfPanel(false);
        }}
        className="flex min-h-[44px] w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-left transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      >
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="truncate text-sm font-semibold text-[var(--color-text)]">
              {resolvedModel.name}
            </span>
            {resolvedModel.isMoE && (
              <span className="rounded bg-[var(--color-domain-7)]/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--color-domain-7)]">
                MoE
              </span>
            )}
            {resolvedModel.attentionType === 'mla' && (
              <span className="rounded bg-[var(--color-domain-4)]/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--color-domain-4)]">
                MLA
              </span>
            )}
            {resolvedModel.attentionLayerRatio && resolvedModel.attentionLayerRatio < 1 && (
              <span className="rounded bg-[var(--color-domain-2)]/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--color-domain-2)]">
                Hybrid
              </span>
            )}
            {resolvedModel.swaLocalRatio && (
              <span className="rounded bg-[var(--color-domain-3)]/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--color-domain-3)]">
                SWA
              </span>
            )}
            {resolvedModel.isVision && (
              <span className="rounded bg-[var(--color-domain-5)]/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--color-domain-5)]">
                VL
              </span>
            )}
          </div>
          <span className="block truncate font-mono text-xs text-[var(--color-text-muted)]">
            {resolvedModel.architectureNote}
          </span>
        </div>
        <svg
          width="16"
          height="16"
          viewBox="0 0 16 16"
          fill="none"
          className={`shrink-0 text-[var(--color-text-muted)] transition-transform ${open ? 'rotate-180' : ''}`}
          aria-hidden="true"
        >
          <path d="M4 6l4 4 4-4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>

      {/* Dropdown Searchable Model Menu */}
      {open && (
        <div className="absolute left-0 right-0 top-[76px] z-40 flex max-h-[380px] flex-col overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] shadow-2xl">
          <div className="border-b border-[var(--color-border-subtle)] p-2.5">
            <label htmlFor={searchId} className="sr-only">
              Search LLM models
            </label>
            <input
              ref={searchInputRef}
              id={searchId}
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={`Search ${MODEL_PRESETS.length} models: Kimi K3.1, Qwen 4, Gemma 4, Nemotron 3, Granite, Unlimited-SVG...`}
              className="w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none"
            />
            <div className="mt-2 flex flex-wrap gap-1">
              {MODEL_FAMILY_TABS.map((fam) => {
                const active = !query.trim() && familyFilter === fam;
                return (
                  <button
                    key={fam}
                    type="button"
                    onClick={() => {
                      setFamilyFilter(fam);
                      setQuery('');
                    }}
                    className={`cursor-pointer rounded-full px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      active
                        ? 'bg-[var(--color-accent)] text-white'
                        : 'bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {shortFamilyLabel(fam)}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-1.5" role="listbox" aria-label="Models">
            <button
              type="button"
              role="option"
              aria-selected={selectedModelId === 'custom'}
              onClick={() => {
                onSelectCustom();
                setOpen(false);
              }}
              className={`mb-1 flex w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border border-dashed px-3 py-2 text-left text-xs transition-colors ${
                selectedModelId === 'custom'
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              <span className="font-semibold text-[var(--color-accent-text)]">
                + Custom Model Architecture
              </span>
              <span className="font-mono text-[11px]">Type exact params, KV heads &amp; dim</span>
            </button>

            {filteredModels.length === 0 ? (
              <p className="p-4 text-center text-xs text-[var(--color-text-muted)]">
                No matching preset. Click <strong>Load Hugging Face</strong> to import any model directly.
              </p>
            ) : (
              filteredModels.map((m) => {
                const isSelected = selectedModelId === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    onClick={() => {
                      onSelectPreset(m);
                      setOpen(false);
                    }}
                    className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] px-3 py-2 text-left transition-colors ${
                      isSelected
                        ? 'bg-[var(--color-accent)] text-white'
                        : 'text-[var(--color-text)] hover:bg-[var(--color-bg)]'
                    }`}
                  >
                    <div className="min-w-0">
                      <span className="block truncate text-xs font-semibold">{m.name}</span>
                      <span
                        className={`block truncate font-mono text-[11px] ${
                          isSelected ? 'text-white/85' : 'text-[var(--color-text-muted)]'
                        }`}
                      >
                        {m.totalParamsB}B{m.isMoE ? ` (${m.activeParamsB}B active)` : ''} · {m.layers}L ·{' '}
                        {m.attentionType.toUpperCase()}
                        {m.attentionLayerRatio && m.attentionLayerRatio < 1 ? ' + Hybrid' : ''}
                        {m.swaLocalRatio ? ' + SWA' : ''} · {formatContextLabel(m.maxContext)}
                      </span>
                    </div>
                    <span
                      className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] ${
                        isSelected
                          ? 'bg-white/20 text-white'
                          : 'bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
                      }`}
                    >
                      {m.family.split(' ')[0]}
                    </span>
                  </button>
                );
              })
            )}
          </div>
        </div>
      )}

      {/* Hugging Face Repo / config.json Importer Panel */}
      {showHfPanel && (
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-accent)]/50 bg-[var(--color-bg)] p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor={hfInputId} className="text-xs font-semibold text-[var(--color-text)]">
              Import a Hugging Face Model
            </label>
            <span className="rounded-full bg-[var(--color-accent-subtle)] px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-accent-text)]">
              Repo ID or URL
            </span>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)]">
            Paste a public repo ID or the Hugging Face link to a specific GGUF file.
            For supported GGUFs, the file header supplies the model details even without <code>config.json</code>.
          </p>
          <p className="mt-1.5 flex items-start gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-1.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
            <svg
              width="13"
              height="13"
              viewBox="0 0 16 16"
              fill="none"
              className="mt-0.5 shrink-0 text-[var(--color-accent-text)]"
              aria-hidden="true"
            >
              <rect x="5" y="5" width="8.5" height="8.5" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
              <path d="M11 5V3.5A1.5 1.5 0 0 0 9.5 2h-6A1.5 1.5 0 0 0 2 3.5v6A1.5 1.5 0 0 0 3.5 11H5" stroke="currentColor" strokeWidth="1.4" />
            </svg>
            <span>
              <strong className="text-[var(--color-text)]">Where to find it:</strong> On any Hugging Face model page, click the copy icon right next to the model title (e.g. <code className="font-mono text-[var(--color-text)]">Qwen/Qwen3.5-35B-A3B</code>) and paste below.
            </span>
          </p>

          <div className="mt-2.5 flex gap-2">
            <input
              id={hfInputId}
              type="text"
              value={hfRepoInput}
              disabled={hfLoading}
              aria-invalid={Boolean(hfError)}
              onChange={(e) => {
                setHfRepoInput(e.target.value);
                if (hfError) setHfError('');
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  handleHfFetch();
                }
              }}
              placeholder="org/model or Hugging Face file URL"
              className={`min-h-[38px] flex-1 rounded-[var(--radius-md)] border bg-[var(--color-bg-subtle)] px-3 py-1.5 font-mono text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:outline-none ${
                hfError
                  ? 'border-[var(--color-domain-6)] focus:border-[var(--color-domain-6)]'
                  : 'border-[var(--color-border)] focus:border-[var(--color-accent)]'
              }`}
            />
            <button
              type="button"
              onClick={() => handleHfFetch()}
              disabled={hfLoading}
              className="min-h-[38px] shrink-0 cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-white transition-opacity hover:opacity-90 disabled:opacity-60"
            >
              {hfLoading ? 'Loading...' : 'Fetch'}
            </button>
          </div>

          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-[var(--color-text-subtle)]">Try:</span>
            {HF_EXAMPLE_REPOS.map((exRepo) => (
              <button
                key={exRepo}
                type="button"
                disabled={hfLoading}
                onClick={() => handleHfFetch(exRepo)}
                className="cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 font-mono text-[10px] text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)] disabled:opacity-50"
              >
                {exRepo.split('/')[1]}
              </button>
            ))}
          </div>

          <div className="mt-2.5 flex items-center justify-between border-t border-[var(--color-border-subtle)] pt-2">
            <span className="text-[11px] text-[var(--color-text-subtle)]">
              Gated, private, or offline model?
            </span>
            <button
              type="button"
              aria-expanded={showPasteBox}
              onClick={() => setShowPasteBox((v) => !v)}
              className="cursor-pointer text-xs font-medium text-[var(--color-accent-text)] hover:underline"
            >
              {showPasteBox ? 'Hide config.json box' : 'Paste config.json instead'}
            </button>
          </div>

          {showPasteBox && (
            <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
              <label htmlFor={pasteId} className="block text-xs font-medium text-[var(--color-text)]">
                Paste raw config.json
              </label>
              <p className="mt-0.5 text-[11px] text-[var(--color-text-muted)]">
                Open the repo&apos;s <strong>Files and versions</strong> tab on Hugging Face → click <code className="font-mono">config.json</code> → copy &amp; paste below.
              </p>
              <textarea
                id={pasteId}
                rows={4}
                value={pasteJson}
                onChange={(e) => {
                  setPasteJson(e.target.value);
                  if (hfError) setHfError('');
                }}
                placeholder='{"num_hidden_layers": 48, "hidden_size": 5120, "num_attention_heads": 40, "num_key_value_heads": 8, ...}'
                className="mt-1.5 w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-2.5 font-mono text-xs text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
              />
              <button
                type="button"
                onClick={handlePasteImport}
                disabled={hfLoading}
                className="mt-2 min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] hover:bg-[var(--color-accent)] hover:text-white"
              >
                Parse &amp; Load Architecture
              </button>
            </div>
          )}

          {hfError && (
            <p
              role="alert"
              className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/10 px-2.5 py-2 text-xs font-medium leading-snug text-[var(--color-domain-6)]"
            >
              {hfError}
            </p>
          )}
          {hfSuccess && (
            <p
              role="status"
              className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/45 bg-[var(--color-domain-4)]/10 px-2.5 py-2 text-xs font-medium leading-snug text-[var(--color-domain-4)]"
            >
              {hfSuccess}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

// ─── Searchable GPU / Hardware Picker + Custom / Mixed Rig ───────────────────

interface GpuPickerProps {
  selectedGpuId: string;
  resolvedGpu: GpuPreset;
  customGpu: CustomGpuSpec;
  onSelectPreset: (gpu: GpuPreset) => void;
  onSelectCustom: () => void;
}

const GPU_TABS: readonly ('All' | GpuCategory)[] = [
  'All',
  'Consumer GPU',
  'Unified Memory',
  'CPU / System RAM',
  'Workstation',
  'Data Center',
];

export function GpuPicker({
  selectedGpuId,
  resolvedGpu,
  onSelectPreset,
  onSelectCustom,
}: GpuPickerProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [catFilter, setCatFilter] = useState<'All' | GpuCategory>('All');
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const searchId = useId();

  useEffect(() => {
    if (!open) return;
    inputRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    const onPointer = (e: PointerEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onPointer);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onPointer);
    };
  }, [open]);

  const filteredGpus = useMemo(() => {
    const q = query.trim().toLowerCase();
    const tokens = q ? q.split(/[\s/_,-]+/).filter(Boolean) : [];
    return GPU_PRESETS.filter((g) => {
      if (tokens.length > 0) {
        const hay = `${g.name} ${g.shortName} ${g.category} ${g.vramGB}gb ${g.extraNote ?? ''}`.toLowerCase();
        return tokens.every((tok) => hay.includes(tok));
      }
      return catFilter === 'All' || g.category === catFilter;
    });
  }, [query, catFilter]);

  return (
    <div ref={wrapRef} className="relative flex flex-col gap-1.5">
      <button
        type="button"
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => setOpen((v) => !v)}
        className="flex min-h-[44px] w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-left transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
      >
        <div className="min-w-0 flex-1">
          <span className="block truncate text-sm font-semibold text-[var(--color-text)]">
            {resolvedGpu.name}
          </span>
          <span className="block truncate font-mono text-xs text-[var(--color-text-muted)]">
            {resolvedGpu.vramGB} GB · {resolvedGpu.bandwidthGBs.toLocaleString()} GB/s
            {resolvedGpu.isCpuOnly ? ' · Pure CPU RAM' : resolvedGpu.isUnified ? ' · Unified Memory' : ''}
            {resolvedGpu.cloudUsdPerHr ? ` · ~$${resolvedGpu.cloudUsdPerHr.toFixed(2)}/hr` : ''}
          </span>
        </div>
        <svg
          width="16"
          height="16"
          viewBox="0 0 16 16"
          fill="none"
          className={`shrink-0 text-[var(--color-text-muted)] transition-transform ${open ? 'rotate-180' : ''}`}
          aria-hidden="true"
        >
          <path d="M4 6l4 4 4-4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>

      {open && (
        <div className="absolute left-0 right-0 top-[50px] z-40 flex max-h-[380px] flex-col overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)] shadow-2xl">
          <div className="border-b border-[var(--color-border-subtle)] p-2.5">
            <label htmlFor={searchId} className="sr-only">
              Search GPUs and Apple Silicon
            </label>
            <input
              ref={inputRef}
              id={searchId}
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search RTX 5090, 4070 Laptop, Mac mini, N150 Mini PC, 3090, CPU RAM, DGX Spark, H200..."
              className="w-full rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none"
            />
            <div className="mt-2 flex flex-wrap gap-1">
              {GPU_TABS.map((cat) => {
                const active = !query.trim() && catFilter === cat;
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => {
                      setCatFilter(cat);
                      setQuery('');
                    }}
                    className={`cursor-pointer rounded-full px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      active
                        ? 'bg-[var(--color-accent)] text-white'
                        : 'bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {cat === 'Consumer GPU'
                      ? 'Consumer'
                      : cat === 'Unified Memory'
                        ? 'Unified / Mac'
                        : cat === 'CPU / System RAM'
                          ? 'CPU RAM'
                          : cat}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-1.5" role="listbox" aria-label="Hardware devices">
            <button
              type="button"
              role="option"
              aria-selected={selectedGpuId === 'custom'}
              onClick={() => {
                onSelectCustom();
                setOpen(false);
              }}
              className={`mb-1 flex w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border border-dashed px-3 py-2 text-left text-xs transition-colors ${
                selectedGpuId === 'custom'
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              <span className="font-semibold text-[var(--color-accent-text)]">
                + Custom / Mixed-GPU Rig
              </span>
              <span className="font-mono text-[11px]">e.g. 3090 + 3060 = 36 GB</span>
            </button>

            {filteredGpus.map((g) => {
              const isSelected = selectedGpuId === g.id;
              return (
                <button
                  key={g.id}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onClick={() => {
                    onSelectPreset(g);
                    setOpen(false);
                  }}
                  className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] px-3 py-2 text-left transition-colors ${
                    isSelected
                      ? 'bg-[var(--color-accent)] text-white'
                      : 'text-[var(--color-text)] hover:bg-[var(--color-bg)]'
                  }`}
                >
                  <div className="min-w-0">
                    <span className="block truncate text-xs font-semibold">{g.name}</span>
                    <span
                      className={`block truncate font-mono text-[11px] ${
                        isSelected ? 'text-white/85' : 'text-[var(--color-text-muted)]'
                      }`}
                    >
                      {g.bandwidthGBs.toLocaleString()} GB/s
                      {(g.isUnified || g.isCpuOnly) && g.defaultUsableRatio
                        ? ` · ~${Math.round(g.vramGB * g.defaultUsableRatio)} GB ${g.isCpuOnly ? 'free RAM' : 'usable'}`
                        : ''}
                      {g.priceUsd ? ` · ~$${g.priceUsd.toLocaleString()}` : ''}
                      {g.cloudUsdPerHr ? ` · ~$${g.cloudUsdPerHr.toFixed(2)}/hr` : ''}
                    </span>
                  </div>
                  <span
                    className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[11px] font-bold ${
                      isSelected
                        ? 'bg-white/20 text-white'
                        : 'bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
                    }`}
                  >
                    {g.vramGB} GB
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
