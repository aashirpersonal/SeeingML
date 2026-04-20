// Pure helpers and mode-specific constants for the ScatterBoundary playground.
// Extracted so the playground component can focus on React + D3 concerns.
// Every export here is pure data or a pure function — no React, no DOM.

import type { ClassificationPoint } from '@lib/generators/randomClassificationDataset';
import type { PatientPoint } from '@lib/generators/patientDataset';

// ─── Layout ──────────────────────────────────────────────────────────────────

export const MARGIN = { top: 16, right: 16, bottom: 44, left: 44 } as const;
export const ASPECT = 0.88; // rendered height = containerWidth * ASPECT

// CSS custom property names for each class — never hardcoded hex.
export const CLASS_COLOR_VARS = [
  '--color-domain-5', // Class 0 — warm amber
  '--color-domain-3', // Class 1 — teal
  '--color-domain-6', // Class 2 — muted red
] as const;

// ─── Patient mode axes ───────────────────────────────────────────────────────
// Wide enough to show impossible values at the extremes.
export const PT_X: [number, number] = [-30, 145];
export const PT_Y: [number, number] = [-10, 305];
export const PT_X_TICKS = [0, 20, 40, 60, 80, 100, 120, 140];
export const PT_Y_TICKS = [0, 50, 100, 150, 200, 250, 300];

// ─── Music mode feature definitions ──────────────────────────────────────────

export const MUSIC_FEATURE_DOMAINS: Record<string, [number, number]> = {
  energy:       [0, 1],
  acousticness: [0, 1],
  danceability: [0, 1],
  tempo:        [60, 200],
  loudness:     [-40, 0],
  duration:     [90, 600],
};

export const MUSIC_FEATURE_LABELS: Record<string, string> = {
  energy:       'Energy (0–1)',
  acousticness: 'Acousticness (0–1)',
  danceability: 'Danceability (0–1)',
  tempo:        'Tempo (BPM)',
  loudness:     'Loudness (dB)',
  duration:     'Duration (sec)',
};

export const MUSIC_FEATURE_TICKS: Record<string, number[]> = {
  energy:       [0, 0.25, 0.5, 0.75, 1],
  acousticness: [0, 0.25, 0.5, 0.75, 1],
  danceability: [0, 0.25, 0.5, 0.75, 1],
  tempo:        [60, 100, 140, 180],
  loudness:     [-40, -30, -20, -10, 0],
  duration:     [90, 200, 300, 400, 500, 600],
};

// CSS variable names for each genre colour — resolved via getComputedStyle in draw().
export const MUSIC_GENRE_COLOR_VARS: Record<string, string> = {
  jazz:      '--color-domain-3',
  pop:       '--color-domain-5',
  classical: '--color-accent',
  rock:      '--color-domain-6',
};

// ─── Categorical encoding mode ───────────────────────────────────────────────

export const CAT_GENRE_INT_MAP: Record<string, number> = {
  jazz: 1, pop: 2, classical: 3, rock: 4,
};

// Short genre labels for y-axis ticks in integer encoding mode (left margin is 44px).
export const CAT_INT_TICK_LABELS: Record<number, string> = {
  1: 'Jazz', 2: 'Pop', 3: 'Class.', 4: 'Rock',
};

// All four genres in fixed order for centroid iteration.
export const CAT_GENRES = ['jazz', 'pop', 'classical', 'rock'] as const;

// ─── Boundary geometry ───────────────────────────────────────────────────────

export interface BoundarySegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export function computeCentroids(
  data: ClassificationPoint[],
  numClasses: number,
): [number, number][] {
  return Array.from({ length: numClasses }, (_, c) => {
    const pts = data.filter((d) => d.classLabel === c);
    if (pts.length === 0) return [0, 0] as [number, number];
    const mx = pts.reduce((s, d) => s + d.x, 0) / pts.length;
    const my = pts.reduce((s, d) => s + d.y, 0) / pts.length;
    return [mx, my] as [number, number];
  });
}

// Perpendicular bisector between each pair of class centroids.
export function bisectorSegments(centroids: [number, number][]): BoundarySegment[] {
  const segments: BoundarySegment[] = [];
  const T = 10;
  for (let i = 0; i < centroids.length; i++) {
    for (let j = i + 1; j < centroids.length; j++) {
      const [ax, ay] = centroids[i]!;
      const [bx, by] = centroids[j]!;
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2;
      const dx = bx - ax;
      const dy = by - ay;
      const len = Math.sqrt(dx * dx + dy * dy) || 1;
      const px = (-dy / len) * T;
      const py = (dx / len) * T;
      segments.push({ x1: mx + px, y1: my + py, x2: mx - px, y2: my - py });
    }
  }
  return segments;
}

// ─── Patient outlier detection ───────────────────────────────────────────────
// Returns a Set of indices into the patientData array where the point is a
// statistical outlier (z-score > 2.5 on age OR bp, computed only over
// non-missing points).

export function computeOutlierFlags(points: PatientPoint[]): Set<number> {
  const visible = points.filter((p) => !p.missing);
  if (visible.length < 2) return new Set();

  const ages = visible.map((p) => p.age);
  const bps  = visible.map((p) => p.bp);

  const meanAge = ages.reduce((s, v) => s + v, 0) / ages.length;
  const meanBP  = bps.reduce((s, v) => s + v, 0) / bps.length;
  const stdAge  = Math.sqrt(ages.reduce((s, v) => s + (v - meanAge) ** 2, 0) / ages.length) || 1;
  const stdBP   = Math.sqrt(bps.reduce((s, v) => s + (v - meanBP)  ** 2, 0) / bps.length) || 1;

  const flagged = new Set<number>();
  points.forEach((p, i) => {
    if (p.missing) return;
    if (Math.abs(p.age - meanAge) / stdAge > 2.5 || Math.abs(p.bp - meanBP) / stdBP > 2.5) {
      flagged.add(i);
    }
  });
  return flagged;
}
