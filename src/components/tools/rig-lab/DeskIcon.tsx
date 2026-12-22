// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

const paths = {
  check: 'M4 12l5 5L20 6',
  server: 'M4 4h16v6H4zM4 14h16v6H4zM7 7h.1M7 17h.1M15 7h2M15 17h2',
  clock: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2',
  pause: 'M8 5v14m8-14v14',
  play: 'M6 4l13 8-13 8z',
  build: 'M3 4h7v7H3zM14 4h7v7h-7zM3 15h7v6H3zM17.5 15v6m-3-3h6',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6',
  cost: 'M4 20v-7m5 7V5m6 15V9m5 11V3',
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4.4 2.65Q12 12.5 12 14m0 3v.05',
  undo: 'm8 5-5 5 5 5M3 10h11a6 6 0 0 1 6 6v3',
  redo: 'm16 5 5 5-5 5m5-5H10a6 6 0 0 0-6 6v3',
  panel: 'M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2ZM14 4v16',
  monitor: 'M4 3h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V5q0-2 2-2ZM12 17v4m-4 0h8',
  cube: 'm12 2 9 5v10l-9 5-9-5V7l9-5ZM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5',
  layers: 'm12 3 10 5-10 5L2 8l10-5ZM2 12l10 5 10-5M2 16l10 5 10-5',
  saved: 'M5 5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16l-7-5-7 5V5Z',
  close: 'M6 6l12 12M6 18 18 6',
  plus: 'M5 12h14M12 5v14',
  minus: 'M5 12h14',
  fit: 'M3 9V5q0-2 2-2h4m6 0h4q2 0 2 2v4M3 15v4q0 2 2 2h4m6 0h4q2 0 2-2v-4',
  bolt: 'm13 2-10 12h8l-1 8 11-13h-9l1-7Z',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5',
  moon: 'M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z',
  trash: 'M3 6h18m-12 0V3h6v3M5 6l1 14a1 1 0 0 0 1 1h10q1 0 1-1l1-14M10 10v7m4-7v7',
  pulse: 'M2 12h5l3-9 4 18 3-9h5',
  chip: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  tune: 'M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0m6 10a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  compare:
    'M4 4h16a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1ZM12 4v16M7 9h1m8 6h1',
  down: 'm6 9 6 6 6-6',
  more: 'M5 12h.1m6.9 0h.1m6.9 0h.1',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  users: 'M14 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M3 21v-2c0-5 14-5 14 0v2m1-16a4 4 0 0 1 0 7m1 3q3 1 3 5',
};
export type DeskGlyph = keyof typeof paths;
export function DeskIcon({ name, size = 18 }: { name: DeskGlyph; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={name === 'more' ? 3.5 : 1.7}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={paths[name]} />
    </svg>
  );
}
