// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useState } from 'react';
import type { HfParseResult } from '@lib/utils/hfConfigParser';
import type { RigSimulationResult } from '@lib/utils/rigPhysicsEngine';
import { HfImportDialog, sourceFormatNote } from '../HfImportDialog';
import { ToolIcon } from '../ToolControls';

// The Lab optimizes for the rig. A suggested quant can differ from the
// checkpoint that was just imported, even when the architecture is identical.
export function importFormatNote({ model, config, effectiveQuantLabel }: RigSimulationResult) {
  return sourceFormatNote(model, config.quantId, effectiveQuantLabel);
}

export function LabImportButton({
  query = '',
  changeFile = false,
  apply,
}: {
  query?: string;
  changeFile?: boolean;
  apply: (result: HfParseResult) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  function open() {
    // Carry over pasted sources without turning ordinary catalog searches into imports.
    const value = query.trim();
    setDraft(value.includes('/') || value.startsWith('{') ? value : '');
  }

  return (
    <>
      <button
        type="button"
        aria-haspopup="dialog"
        onClick={open}
        className={
          changeFile
            ? 'rt-link'
            : 'inline-flex min-h-10 w-fit shrink-0 items-center gap-1.5 text-[13px] font-semibold text-[var(--tw-accent)] underline-offset-4 hover:underline'
        }
      >
        {!changeFile && <ToolIcon name="download" />}
        {changeFile ? 'Choose another file' : 'Load Hugging Face'}
      </button>
      {draft !== null && (
        <HfImportDialog
          lab
          initial={draft}
          close={() => setDraft(null)}
          apply={(result) => {
            setDraft(null);
            apply(result);
          }}
        />
      )}
    </>
  );
}
