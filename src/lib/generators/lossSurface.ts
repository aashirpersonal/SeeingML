export type SurfaceType = 'bowl' | 'saddle' | 'ravine' | 'multimodal';

// DRY: surface evaluation functions exported so browser-math.ts can import
// them instead of duplicating the math.
export const SURFACE_FNS: Record<SurfaceType, (x: number, y: number) => number> = {
  bowl:       (x, y) => x * x + y * y,
  saddle:     (x, y) => x * x - y * y,
  ravine:     (x, y) => x * x + 10 * y * y,
  multimodal: (x, y) => Math.sin(x) * Math.cos(y) + 0.1 * (x * x + y * y),
};

export interface SurfacePoint {
  x: number;
  y: number;
  z: number;
}

// Generates a 2D loss surface as a regular grid of {x, y, z} points.
// Points are in row-major order: outer loop = y index, inner loop = x index.
// This matches D3 contours' expected layout: index = y_idx * resolution + x_idx.
// z values are normalised to [0, 1] after generation.
export function lossSurface(options: {
  type: SurfaceType;
  resolution?: number;
  seed?: number;
}): SurfacePoint[] {
  const { type, resolution = 50 } = options;
  const fn = SURFACE_FNS[type];
  const step = 6 / (resolution - 1); // spans x,y ∈ [-3, 3]

  const raw: SurfacePoint[] = [];
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (let yi = 0; yi < resolution; yi++) {
    for (let xi = 0; xi < resolution; xi++) {
      const x = -3 + xi * step;
      const y = -3 + yi * step;
      const z = fn(x, y);
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      raw.push({ x, y, z });
    }
  }

  const range = maxZ - minZ || 1;
  return raw.map((p) => ({ x: p.x, y: p.y, z: (p.z - minZ) / range }));
}
