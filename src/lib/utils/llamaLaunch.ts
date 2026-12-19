// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// Upstream llama.cpp only. Forks have independent CLI contracts.
// https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
// https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md
export function llamaModelArgs(
  modelId: string,
  repo: string,
  quantTag: string,
  spec: { readonly effectiveMode: 'off' | 'mtp' | 'dflash'; readonly draftTokens: number },
) {
  if (spec.effectiveMode === 'off') {
    return { note: '', target: `-hf ${repo}:${quantTag}`, flags: '' };
  }

  // No GGUF inventory is pinned for these profiles. Use explicit local path
  // templates so a base repository cannot select a different quant or draft.
  const name = modelId.replace(/[^a-zA-Z0-9._-]/g, '-');
  const target = `-m "path/to/${name}-${quantTag}.gguf"`;
  const limit = `--spec-draft-n-max ${spec.draftTokens}`;
  if (spec.effectiveMode === 'mtp') {
    return {
      note: '# Replace the path with a target GGUF containing MTP heads.\n',
      target,
      flags: ` --spec-type draft-mtp ${limit}`,
    };
  }
  return {
    note: '# Replace both paths with the target GGUF and its matching DFlash2 draft.\n',
    target,
    flags: ` --spec-type draft-dflash2 ${limit} --spec-draft-model "path/to/${name}-DFlash2.gguf"`,
  };
}
