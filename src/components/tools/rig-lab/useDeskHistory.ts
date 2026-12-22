// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useLayoutEffect, useRef, useState } from 'react';

const MAX_EDITS = 32;

function sameSnapshot<T extends object>(a: T, b: T) {
  if (a === b) return true;
  const keys = Object.keys(a) as (keyof T)[];
  return (
    keys.length === Object.keys(b).length &&
    keys.every((key) => Object.hasOwn(b, key) && Object.is(a[key], b[key]))
  );
}

// Keep one timeline with a cursor. A new edit drops only the steps ahead of it.
// Record committed changes so an interrupted React render never becomes an edit.
export function useDeskHistory<T extends object>(
  value: T,
  restore: (value: T) => void,
  epoch: number,
) {
  const history = useRef({ epoch, entries: [value], cursor: 0 });
  const [canUndo, setCanUndo] = useState(false);
  const [canRedo, setCanRedo] = useState(false);

  useLayoutEffect(() => {
    const state = history.current;
    if (state.epoch !== epoch) {
      history.current = { epoch, entries: [value], cursor: 0 };
      setCanUndo(false);
      setCanRedo(false);
      return;
    }
    if (sameSnapshot(state.entries[state.cursor], value)) return;
    state.entries.length = state.cursor + 1;
    state.entries.push(value);
    if (state.entries.length > MAX_EDITS + 1) state.entries.shift();
    state.cursor = state.entries.length - 1;
    setCanUndo(true);
    setCanRedo(false);
  }, [value, epoch]);

  function step(direction: -1 | 1) {
    const state = history.current;
    const next = state.cursor + direction;
    if (next < 0 || next >= state.entries.length) return;
    // Move first so the restored value is recognized without clearing redo.
    state.cursor = next;
    setCanUndo(next > 0);
    setCanRedo(next < state.entries.length - 1);
    restore(state.entries[next]);
  }

  return { undo: () => step(-1), redo: () => step(1), canUndo, canRedo };
}
