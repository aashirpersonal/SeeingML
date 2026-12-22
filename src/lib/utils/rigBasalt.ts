// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { basaltFilename, basaltSpec, type BasaltInventory } from './hfBasalt';
import type { RigRunConfig, SpeculativeResult } from './rigPhysicsEngine';
import {
  resolveModel,
  STRATA_KV_RESIDENT_TOKENS,
  type ModelPreset,
  type KvPrecisionId,
  type LabQuantId,
} from './llmVramEngine';

export function isQwenBasalt(model: ModelPreset, engine: string) {
  return engine === 'basalt' && (model.id === 'qwen-4-35b-a3b' || !!model.basalt);
}

// The catalog models the released NVFP4 pack. An explicitly imported file
// retains its own encoding and never takes part in another engine's search.
let nvfp4: ModelPreset | undefined;
export function basaltPack(model: ModelPreset, engine: string, quant: LabQuantId) {
  if (!isQwenBasalt(model, engine)) return;
  if (model.basalt) return model;
  if (quant === 'nvfp4') return (nvfp4 ??= resolveModel('custom', basaltSpec('nvfp4')));
}

export function basaltIssue(
  model: ModelPreset,
  engine: string,
  quant: LabQuantId,
  kv: KvPrecisionId | undefined,
  batch: number,
  context: number,
) {
  if (model.basalt && (engine !== 'basalt' || quant !== 'native'))
    return 'This file requires Basalt and its original weight precision.';
  if (!isQwenBasalt(model, engine)) return null;
  if (!model.basalt && quant !== 'nvfp4')
    return 'Choose NVFP4 for the catalog Basalt setup or import the MXFP8 file.';
  if (kv === 'fp8') return 'Qwen4 on Basalt uses FP16, Q8 (int8) or Q4 (NVFP4) cache.';
  if (batch > 64) return 'Basalt supports up to 64 concurrent requests.';
  if (context > model.maxContext) return 'Context exceeds the Qwen4 file limit.';
  return null;
}

// Published Qwen4 cache footprint per token, including format scales and index.
// https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md
export function basaltCacheBytes(kv: KvPrecisionId) {
  return kv === 'q4' ? 7 * 1024 : kv === 'q8' ? 11.8 * 1024 : undefined;
}

// Use only the two verified filenames, never arbitrary Hub input. Basalt's
// --gpu selects zero-based CUDA ordinals, not the one-based Lab slot labels.
export function qwenBasaltLaunch(options: {
  pack: BasaltInventory;
  config: RigRunConfig;
  speculative: SpeculativeResult;
  batchSize: number;
  devices: readonly number[];
  tensor: boolean;
  direct: boolean;
  stream: boolean;
}) {
  const { pack, config, speculative, batchSize, devices, tensor, direct, stream } = options;
  const file = basaltFilename(pack.quantId);
  const args = ['basalt', 'serve', 'models/' + file];
  if (devices.length) args.push('--gpu', devices.join(','));
  if (devices.length > 1) args.push('--gpu-mode', tensor ? 'tensor' : 'split');
  const kv =
    config.kvPrecisionId === 'q4' ? 'nvfp4' : config.kvPrecisionId === 'q8' ? 'int8' : 'fp16';
  args.push('--max-context', String(config.contextLength), '--kv', kv);
  if (stream && config.contextLength > STRATA_KV_RESIDENT_TOKENS)
    args.push('--kv-resident', String(STRATA_KV_RESIDENT_TOKENS));
  args.push('--ple-io', direct ? 'direct' : 'ram');
  if (speculative.effectiveMode === 'off') args.push('--spec', '0');
  else
    args.push(
      '--drafter',
      speculative.effectiveMode === 'dflash' ? 'dflash2' : 'mtp',
      '--spec',
      String(speculative.draftTokens),
    );
  args.push('--max-running', String(batchSize));
  return { label: 'Basalt · place ' + file + ' in models/', command: args.join(' ') };
}
