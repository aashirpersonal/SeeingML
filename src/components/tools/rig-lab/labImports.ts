// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { resolveModel, type ModelPreset, type CustomModelSpec } from '@lib/utils/llmVramEngine';

interface ExternalHfRecord {
  readonly id: string;
  readonly model: ModelPreset;
  readonly customSpec: CustomModelSpec;
  readonly repoLabel: string;
  readonly detectedNotes: readonly string[];
}

// Never serialize these records. They live with the Lab instance, not the URL.
export interface ImportSession {
  records: readonly ExternalHfRecord[];
  highlight: string | null;
}
export type ImportAction =
  | { kind: 'clear' }
  | { kind: 'highlight'; id: string | null }
  | { kind: 'add'; spec: CustomModelSpec; detectedNotes?: readonly string[] };
export const emptyImports: ImportSession = { records: [], highlight: null };

export function updateImports(state: ImportSession, action: ImportAction): ImportSession {
  if (action.kind === 'clear') return emptyImports;
  if (action.kind === 'highlight') return { ...state, highlight: action.id };
  const externalRecords = state.records;
  const { spec, detectedNotes } = action;
  const { gguf, hfRepoId } = spec;
  const filename = gguf?.filename ?? spec.basalt?.filename;
  let id: string;
  let repoLabel: string;
  if (hfRepoId) {
    const revision = gguf?.revision ?? spec.hfRevision ?? 'main';
    const key = 'hf-custom:' + hfRepoId.toLowerCase() + '@' + encodeURIComponent(revision);
    id = filename ? key + '/' + filename : key;
    repoLabel = hfRepoId + '@' + revision + (filename ? ' / ' + filename : '');
  } else {
    // Pasted configurations have no verified repository identity.
    const signature = JSON.stringify(spec);
    const existing = externalRecords.find(
      (r) => !r.customSpec.hfRepoId && JSON.stringify(r.customSpec) === signature,
    );
    id = existing?.id ?? 'hf-custom:paste-' + (externalRecords.length + 1);
    repoLabel = existing?.repoLabel ?? 'Pasted configuration #' + (externalRecords.length + 1);
  }
  const next: ExternalHfRecord = {
    id,
    model: { ...resolveModel('custom', spec), id },
    customSpec: spec,
    repoLabel,
    detectedNotes:
      detectedNotes ?? externalRecords.find((row) => row.id === id)?.detectedNotes ?? [],
  };

  return { records: [next, ...externalRecords.filter((row) => row.id !== id)], highlight: id };
}
