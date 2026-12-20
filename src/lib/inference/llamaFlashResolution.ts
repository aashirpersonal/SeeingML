// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { CudaEnvironment } from './llamaCudaRuntime';

export type LlamaProbe = 'match' | 'mismatch' | 'empty' | 'failure';
export type LlamaCachePrecision = 'fp16' | 'q4' | 'q8';
export interface LlamaFlashSettings {
  readonly flash: 'off' | 'auto' | 'on';
  readonly key: LlamaCachePrecision;
  readonly value: LlamaCachePrecision;
  readonly flashProbe?: LlamaProbe;
  readonly rowsProbe?: LlamaProbe;
}

/** llama-context.cpp:403–416,712–772,4810–4841, 7b923e60. Ordinary
 * uniform Llama context outside tensor split mode. A probe checks node
 * placement without executing attention. Empty node sets pass upstream
 * but cannot establish placement for a working dense decoder. */
export function resolveLlamaFlash(
  settings: LlamaFlashSettings,
  unified: boolean,
  env: CudaEnvironment | undefined,
  keyWidth: number,
  valueWidth: number,
) {
  const { flash, key, value, flashProbe, rowsProbe } = settings;
  const formats = ['fp16', 'q4', 'q8'];
  if (
    !['auto', 'on', 'off'].includes(flash) ||
    !formats.includes(key) ||
    !formats.includes(value) ||
    typeof unified !== 'boolean' ||
    ![keyWidth, valueWidth].every((n) => Number.isSafeInteger(n) && n > 0)
  )
    throw new RangeError('Invalid attention settings');
  let faChecked = false,
    rowChecked = false;
  const stop = (
    status:
      | 'quant-v'
      | 'block-k'
      | 'block-v'
      | 'fa-failure'
      | 'row-failure'
      | 'missing-environment'
      | 'missing-fa'
      | 'missing-rows',
  ) => ({ status, faChecked, rowChecked });
  const unknown = (p?: LlamaProbe) => !p || !['match', 'mismatch', 'empty', 'failure'].includes(p);
  if (value !== 'fp16' && flash === 'off') return stop('quant-v');
  let enabled = flash !== 'off';
  if (enabled && key !== 'fp16' && keyWidth % 32) return stop('block-k');
  if (enabled && value !== 'fp16' && valueWidth % 32) return stop('block-v');
  // AUTO with quantized V is promoted to forced FA before the probe.
  if (flash === 'auto' && value === 'fp16') {
    if (unknown(flashProbe)) return stop('missing-fa');
    faChecked = true;
    if (flashProbe === 'failure') return stop('fa-failure');
    enabled = flashProbe !== 'mismatch';
  }
  if (enabled && unified && !env) return stop('missing-environment');
  let indexed = false;
  if (enabled && unified && env?.LLAMA_KV_ROWS_DISABLE === undefined) {
    if (unknown(rowsProbe)) return stop('missing-rows');
    rowChecked = true;
    if (rowsProbe === 'failure') return stop('row-failure');
    indexed = rowsProbe !== 'mismatch';
  }
  const empty = (faChecked && flashProbe === 'empty') || (rowChecked && rowsProbe === 'empty');
  return { status: 'ok' as const, flash: enabled, indexed, faChecked, rowChecked, empty };
}
