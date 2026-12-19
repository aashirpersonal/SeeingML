// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { LLAMA_BATCH, LLAMA_MAX_SLOTS, type LlamaContext } from './llamaContext';

// llama-context.cpp:657–665,2870–3030. FP32 logits, int32 output
// IDs and full-vocabulary IDs. No backend sampling or embeddings.
function outputPayload(vocabSize: number, batchTokens: number, rows: number) {
  const hostOutputBytes = 4 * vocabSize * rows;
  const hostIdBytes = 4 * (vocabSize + batchTokens);
  return { batchTokens, hostOutputBytes, hostIdBytes };
}

/** Existing single-slot capacity profile, before cache padding. */
export function llamaTextOutput(vocabSize: number, length: number) {
  return outputPayload(vocabSize, Math.min(length, LLAMA_BATCH), 1);
}

type OutputLimits = Pick<LlamaContext, 'slots' | 'batchTokens' | 'maxOutputs'>;

/** Successful output_reserve calls for a single context. Start with
 * tokens=outputs=0 and pass retainedRows through subsequent logical
 * batches. PP/TG scheduler reserve graphs do not grow the host buffer. */
export function llamaOutputBuffers(
  vocabSize: number,
  limits: OutputLimits,
  tokens = 0,
  outputs = 0,
  previousRows = 0,
) {
  const { slots, batchTokens, maxOutputs } = limits;
  if (
    ![vocabSize, slots, batchTokens, maxOutputs, tokens, outputs, previousRows].every(
      (n) => Number.isInteger(n) && n >= 0 && n <= 0x7fff_ffff,
    ) ||
    !vocabSize ||
    !slots ||
    slots > LLAMA_MAX_SLOTS ||
    !batchTokens ||
    slots > maxOutputs ||
    tokens > batchTokens ||
    outputs > Math.min(tokens, maxOutputs) ||
    (previousRows !== 0 &&
      (previousRows < slots || previousRows > Math.max(slots, Math.min(batchTokens, maxOutputs))))
  )
    return null;
  const viewRows = Math.max(slots, outputs);
  const retainedRows = Math.max(previousRows, viewRows);
  const payload = outputPayload(vocabSize, batchTokens, retainedRows);
  if (!Number.isSafeInteger(payload.hostOutputBytes + payload.hostIdBytes)) return null;
  return {
    ...payload,
    viewRows,
    retainedRows,
    viewBytes: 4 * vocabSize * viewRows,
    activeBytes: 4 * vocabSize * outputs,
    allocated: retainedRows > previousRows,
  };
}
