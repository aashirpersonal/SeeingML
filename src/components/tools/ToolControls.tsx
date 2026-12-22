// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useState } from 'react';
import { formatContextLabel } from '@lib/utils/llmVramEngine';

const paths = {
  share:
    'M10 13a5 5 0 0 0 7 .1l3-3a5 5 0 0 0-7-7l-2 2 M14 11a5 5 0 0 0-7-.1l-3 3a5 5 0 0 0 7 7l2-2',
  check: 'm5 12 4 4 10-10',
  warn: 'M12 8v5m0 3v.2M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0',
  reset: 'M3 5v6h6M3 11a9 9 0 1 1 2 7',
  copy: 'M9 9h12v12H9zM15 6V3H3v12h3',
  down: 'm6 9 6 6 6-6',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  download: 'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  settings:
    'M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0m6 10a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  chip: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  terminal: 'm4 6 6 6-6 6m9 0h7',
  chart: 'M3 3v18h18M6 16l5-6 4 2 6-8',
  zoom: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6M7 10h6m-3-3v6',
  compare: 'M3 4h18v16H3zM3 9h18M10 9v11',
};

export function ToolIcon({ name }: { name: keyof typeof paths }) {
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
      <path d={paths[name]} />
    </svg>
  );
}

// Keep a partial number local until blur or Enter so typing "16384" does not
// successively solve for 1, 16, ... tokens. A preset always applies immediately.
export function TokenControl({
  value,
  max,
  label,
  onChange,
}: {
  value: number;
  max: number;
  label: string;
  onChange: (n: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const presets = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
    .filter((n) => n < max)
    .slice(-6);
  if (max >= 256) presets.push(max);
  const valid = max >= 256;
  return (
    <div className="tw-tokens">
      <label className="tw-between">
        {label}
        <span>
          <input
            type="number"
            min={256}
            max={max}
            step={1}
            disabled={!valid}
            inputMode="numeric"
            aria-label={label + ' in tokens'}
            value={draft ?? value}
            onChange={(e) => setDraft(e.target.value)}
            onFocus={(e) => e.target.select()}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur();
              if (e.key === 'Escape') {
                e.currentTarget.value = String(value);
                e.currentTarget.blur();
              }
            }}
            onBlur={(e) => {
              const n = e.target.valueAsNumber;
              setDraft(null);
              if (Number.isFinite(n) && n !== value)
                onChange(Math.max(256, Math.min(max, Math.round(n))));
            }}
          />{' '}
          tokens
        </span>
      </label>
      <div className="tw-segments" role="group" aria-label={label + ' presets'}>
        {presets.map((n) => (
          <button
            type="button"
            key={n}
            aria-pressed={value === n}
            title={n.toLocaleString('en-US') + ' tokens'}
            onClick={() => onChange(n)}
          >
            {n === max && (n > 131072 || (n > 1024 && n % 1024 !== 0))
              ? 'Max'
              : n % 1024
                ? n
                : formatContextLabel(n)}
          </button>
        ))}
      </div>
    </div>
  );
}
