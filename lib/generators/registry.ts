// Generator registry — schema section 10.
// GeneratorKey is defined in src/lib/types — imported here to avoid duplication.
// Adding a generator: (1) add the key to GeneratorKey in @lib/types,
// (2) implement the function in its own file under src/lib/generators/,
// (3) register it below. TypeScript catches broken references at build time.

import type { GeneratorKey } from '../../src/lib/types/index.ts';
import { lossSurface } from '../../src/lib/generators/lossSurface.ts';
import type { SurfaceType } from '../../src/lib/generators/lossSurface.ts';
import { randomClassificationDataset } from '../../src/lib/generators/randomClassificationDataset.ts';

export type { GeneratorKey };

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type GeneratorFn = (params?: Record<string, unknown>) => any;

export type GeneratorRegistry = Record<GeneratorKey, GeneratorFn>;

// Active registry — partial until all generators are implemented.
// Each entry adapts the generic Record<string, unknown> params to the typed function.
export const registry: Partial<GeneratorRegistry> = {
  lossSurface: (params) =>
    lossSurface({
      type: (params?.type as SurfaceType) ?? 'bowl',
      resolution: (params?.resolution as number) ?? 50,
      seed: params?.seed as number | undefined,
    }),
  randomClassificationDataset: (params) =>
    randomClassificationDataset({
      numClasses: (params?.numClasses as number) ?? 2,
      pointsPerClass: (params?.pointsPerClass as number) ?? 60,
      noiseLevel: (params?.noiseLevel as number) ?? 0.1,
      seed: params?.seed as number | undefined,
    }),
};
