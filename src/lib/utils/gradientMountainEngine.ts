// Pure analytical 3D loss landscape & optimizer trajectory engine for SeeingML
// Zero React or Three.js dependencies; 100% deterministic for SSR + browser parity.

export type SurfaceId =
  | 'alpine-bowl'
  | 'narrow-canyon'
  | 'local-minima'
  | 'saddle-pass'
  | 'rosenbrock-ridge';

export type OptimizerId = 'sgd' | 'momentum' | 'adam' | 'adamw';

export type TrajectoryStatus = 'running' | 'converged' | 'trapped' | 'exploded';

export interface SurfaceMarker {
  readonly kind: 'global-min' | 'decoy-min' | 'saddle';
  readonly label: string;
  readonly x: number;
  readonly z: number;
  readonly loss: number;
  readonly meshY: number;
}

export interface SurfaceDefinition {
  readonly id: SurfaceId;
  readonly name: string;
  readonly shortName: string;
  readonly subtitle: string;
  readonly intuition: string;
  readonly domain: readonly [number, number];
  readonly defaultDrop: readonly [number, number];
  readonly defaultLr: number;
  readonly globalMin: readonly [number, number];
  readonly decoyMin?: readonly [number, number];
  readonly saddlePoint?: readonly [number, number];
  readonly maxMeshY: number;
  readonly loss: (x: number, z: number) => number;
  readonly grad: (x: number, z: number) => readonly [number, number];
  readonly meshY: (x: number, z: number) => number;
  readonly markers: readonly SurfaceMarker[];
}

export interface OptimizerMeta {
  readonly id: OptimizerId;
  readonly name: string;
  readonly shortName: string;
  readonly darkColor: string;
  readonly lightColor: string;
  readonly hexDark: number;
  readonly hexLight: number;
  readonly role: string;
}

export interface OptimizerStep {
  readonly step: number;
  readonly x: number;
  readonly z: number;
  readonly loss: number;
  readonly meshY: number;
  readonly gx: number;
  readonly gz: number;
  readonly vx: number;
  readonly vz: number;
  readonly effectiveLr: number;
  readonly exploded: boolean;
}

export interface OptimizerTrajectory {
  readonly optimizer: OptimizerId;
  readonly steps: readonly OptimizerStep[];
  readonly status: TrajectoryStatus;
  readonly explodeStep: number | null;
  readonly convergeStep: number | null;
  readonly finalLoss: number;
  readonly minLossReached: number;
  readonly distanceToGlobal: number;
}

export interface SimulationConfig {
  readonly surfaceId: SurfaceId;
  readonly startX: number;
  readonly startZ: number;
  readonly lr: number;
  readonly beta1?: number;
  readonly beta2?: number;
  readonly weightDecay?: number;
  readonly noise?: number;
  readonly schedule?: boolean;
  readonly maxSteps?: number;
}

export interface ContourLevel {
  readonly level: number;
  readonly norm: number;
  readonly major: boolean;
  readonly pathD: string;
}

export interface PrecomputedContours {
  readonly surfaceId: SurfaceId;
  readonly gridSize: number;
  readonly minY: number;
  readonly maxY: number;
  readonly values: readonly number[];
  readonly levels: readonly ContourLevel[];
}

export interface ShareableMountainState {
  readonly surface: SurfaceId;
  readonly lr: number;
  readonly x: number;
  readonly z: number;
  readonly opt: readonly OptimizerId[];
  readonly noise: number;
  readonly sched: boolean;
}

export const DOMAIN_MIN = -2.4;
export const DOMAIN_MAX = 2.4;
export const WORLD_HALF_EXTENT = 4.8; // Maps [-2.4, 2.4] -> [-4.8, 4.8] in 3D world units
export const DEFAULT_MAX_STEPS = 72;
export const DIVERGE_LIMIT = 3.2;

function r4(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Number(v.toFixed(4));
}

function r3(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Number(v.toFixed(3));
}

export function clampCoord(v: number, min = DOMAIN_MIN, max = DOMAIN_MAX): number {
  return Math.max(min, Math.min(max, v));
}

export function domainToWorld(coord: number): number {
  return (coord / DOMAIN_MAX) * WORLD_HALF_EXTENT;
}

export function worldToDomain(worldCoord: number): number {
  return clampCoord((worldCoord / WORLD_HALF_EXTENT) * DOMAIN_MAX);
}

export const OPTIMIZER_META: Record<OptimizerId, OptimizerMeta> = {
  sgd: {
    id: 'sgd',
    name: 'Vanilla SGD',
    shortName: 'SGD',
    darkColor: '#e06c6c',
    lightColor: '#c43e3e',
    hexDark: 0xe06c6c,
    hexLight: 0xc43e3e,
    role: 'Steps strictly opposite the local slope under its feet.',
  },
  momentum: {
    id: 'momentum',
    name: 'SGD + Momentum',
    shortName: 'Momentum',
    darkColor: '#e5a04b',
    lightColor: '#bd6d14',
    hexDark: 0xe5a04b,
    hexLight: 0xbd6d14,
    role: 'Builds heavy bowling-ball inertia that cancels opposite bounces.',
  },
  adam: {
    id: 'adam',
    name: 'Adam',
    shortName: 'Adam',
    darkColor: '#8b7fe8',
    lightColor: '#5647b8',
    hexDark: 0x8b7fe8,
    hexLight: 0x5647b8,
    role: 'Combines Momentum with automatic per-axis braking and boosting.',
  },
  adamw: {
    id: 'adamw',
    name: 'AdamW',
    shortName: 'AdamW',
    darkColor: '#4aaa80',
    lightColor: '#1a8559',
    hexDark: 0x4aaa80,
    hexLight: 0x1a8559,
    role: 'Adam with decoupled weight decay pulling weights gently toward zero.',
  },
};

export const ALL_OPTIMIZERS: readonly OptimizerId[] = ['sgd', 'momentum', 'adam', 'adamw'];

// ─── Analytical 3D Surfaces ───────────────────────────────────────────────────

// 1. Alpine Bowl: L(x, z) = x^2 + 0.78*z^2
//    Hessian eigenvalues: Hxx = 2.0 (stability ceiling lr = 1.0), Hzz = 1.56
function alpineBowlLoss(x: number, z: number): number {
  return x * x + 0.78 * z * z;
}
function alpineBowlGrad(x: number, z: number): readonly [number, number] {
  return [2 * x, 1.56 * z];
}
function alpineBowlMeshY(x: number, z: number): number {
  return Math.min(3.35, 0.31 * alpineBowlLoss(x, z));
}

// 2. Narrow Canyon: L(x, z) = 0.20*x^2 + 5.0*z^2 (exact 25:1 curvature ratio!)
//    Hxx = 0.40, Hzz = 10.0 (SGD vertical stability ceiling lr = 2/10 = 0.20)
function narrowCanyonLoss(x: number, z: number): number {
  return 0.20 * x * x + 5.0 * z * z;
}
function narrowCanyonGrad(x: number, z: number): readonly [number, number] {
  return [0.40 * x, 10.0 * z];
}
function narrowCanyonMeshY(x: number, z: number): number {
  return Math.log1p(narrowCanyonLoss(x, z) * 0.92) * 0.92;
}

// 3. Local Minima Alpine Range:
//    Broad bowl + deep global basin near (1.10, -0.58) + tempting shallow decoy valley near (-0.95, 0.50)
//    + central ridge barrier so Vanilla SGD drops straight into the decoy trap while Momentum/Adam
//    or mini-batch noise crest the pass into the deep global basin.
interface GaussianBump {
  readonly amp: number;
  readonly cx: number;
  readonly cz: number;
  readonly k: number;
}

const LOCAL_MINIMA_BUMPS: readonly GaussianBump[] = [
  { amp: -1.85, cx: 1.08, cz: -0.58, k: 0.72 }, // True deep global basin
  { amp: -0.92, cx: -0.95, cz: 0.52, k: 1.45 }, // Tempting shallow decoy valley
  { amp: 0.34, cx: -0.04, cz: 0.02, k: 1.75 },  // Central separating mountain pass ridge
  { amp: 0.56, cx: -0.45, cz: -1.48, k: 1.12 }, // North-west peak
  { amp: 0.54, cx: 0.48, cz: 1.48, k: 1.12 },   // South-east peak
];

// Raw minimum at exact basin floor computed analytically below
function localMinimaRaw(x: number, z: number): number {
  let val = 0.26 * (x * x + z * z) + 1.62;
  for (const b of LOCAL_MINIMA_BUMPS) {
    const dx = x - b.cx;
    const dz = z - b.cz;
    val += b.amp * Math.exp(-b.k * (dx * dx + dz * dz));
  }
  return val;
}

function localMinimaGrad(x: number, z: number): readonly [number, number] {
  let gx = 0.52 * x;
  let gz = 0.52 * z;
  for (const b of LOCAL_MINIMA_BUMPS) {
    const dx = x - b.cx;
    const dz = z - b.cz;
    const e = b.amp * Math.exp(-b.k * (dx * dx + dz * dz));
    gx += -2 * b.k * dx * e;
    gz += -2 * b.k * dz * e;
  }
  return [gx, gz];
}

// Compute exact stationary minimum via damped GD steps at module load (pure deterministic)
function refineStationaryPoint(
  gradFn: (x: number, z: number) => readonly [number, number],
  seedX: number,
  seedZ: number,
): readonly [number, number] {
  let x = seedX;
  let z = seedZ;
  for (let i = 0; i < 160; i++) {
    const [gx, gz] = gradFn(x, z);
    x -= 0.08 * gx;
    z -= 0.08 * gz;
  }
  return [r4(x), r4(z)];
}

const LOCAL_GLOBAL_MIN = refineStationaryPoint(localMinimaGrad, 1.08, -0.58);
const LOCAL_DECOY_MIN = refineStationaryPoint(localMinimaGrad, -0.95, 0.52);
const LOCAL_MINIMA_FLOOR = localMinimaRaw(LOCAL_GLOBAL_MIN[0], LOCAL_GLOBAL_MIN[1]);

function localMinimaLoss(x: number, z: number): number {
  return Math.max(0, localMinimaRaw(x, z) - LOCAL_MINIMA_FLOOR);
}
function localMinimaMeshY(x: number, z: number): number {
  return Math.min(3.3, localMinimaLoss(x, z) * 0.68);
}

// 4. Saddle Pass: Double-well alpine mountain pass
//    Uphill along +z/-z ridges (0.62*z^2), downhill front/back off the flat saddle center (0, 0)
//    with very gentle tilt (-0.012*x) so right basin is the unique global minimum while SGD
//    visibly stalls on the flat saddle spine!
function saddlePassRaw(x: number, z: number): number {
  const well = x * x - 2.25;
  return 0.62 * z * z + 0.18 * well * well - 0.012 * x;
}
function saddlePassGrad(x: number, z: number): readonly [number, number] {
  const well = x * x - 2.25;
  const gx = 0.72 * x * well - 0.012;
  const gz = 1.24 * z;
  return [gx, gz];
}

const SADDLE_GLOBAL_MIN = refineStationaryPoint(saddlePassGrad, 1.50, 0.0);
const SADDLE_FLOOR = saddlePassRaw(SADDLE_GLOBAL_MIN[0], SADDLE_GLOBAL_MIN[1]);
// Exact saddle stationary point on z=0 near x ~ -0.0074 (where 0.72*x*(x^2 - 2.25) = 0.012)
const SADDLE_CENTER_X = -0.0074;

function saddlePassLoss(x: number, z: number): number {
  return Math.max(0, saddlePassRaw(x, z) - SADDLE_FLOOR);
}
function saddlePassMeshY(x: number, z: number): number {
  return Math.log1p(saddlePassLoss(x, z) * 0.95) * 1.18;
}

// 5. Rosenbrock Ridge: Curved banana-valley ridge smoothly scaled to [-2.4, 2.4]
//    u = 0.68*x, v = 0.75*z + 0.55 => minimum at (u=1, v=1) => (1.4706, 0.60)
const RB_B = 4.5;
const RB_UX = 0.68;
const RB_VZ = 0.75;
const RB_V0 = 0.55;

function rosenbrockLoss(x: number, z: number): number {
  const u = RB_UX * x;
  const v = RB_VZ * z + RB_V0;
  const d1 = 1 - u;
  const d2 = v - u * u;
  return d1 * d1 + RB_B * d2 * d2;
}
function rosenbrockGrad(x: number, z: number): readonly [number, number] {
  const u = RB_UX * x;
  const v = RB_VZ * z + RB_V0;
  const d2 = v - u * u;
  const dLdu = -2 * (1 - u) - 4 * RB_B * u * d2;
  const dLdv = 2 * RB_B * d2;
  return [RB_UX * dLdu, RB_VZ * dLdv];
}
function rosenbrockMeshY(x: number, z: number): number {
  return Math.log1p(rosenbrockLoss(x, z) * 0.92) * 0.72;
}

const RB_GLOBAL_MIN: readonly [number, number] = [r4(1 / RB_UX), r4((1 - RB_V0) / RB_VZ)];

function makeSurface(def: Omit<SurfaceDefinition, 'markers' | 'maxMeshY'>): SurfaceDefinition {
  const markers: SurfaceMarker[] = [
    {
      kind: 'global-min',
      label: 'Global Minimum',
      x: def.globalMin[0],
      z: def.globalMin[1],
      loss: r4(def.loss(def.globalMin[0], def.globalMin[1])),
      meshY: r4(def.meshY(def.globalMin[0], def.globalMin[1])),
    },
  ];
  if (def.decoyMin) {
    markers.push({
      kind: 'decoy-min',
      label: 'Decoy Valley (Local Min)',
      x: def.decoyMin[0],
      z: def.decoyMin[1],
      loss: r4(def.loss(def.decoyMin[0], def.decoyMin[1])),
      meshY: r4(def.meshY(def.decoyMin[0], def.decoyMin[1])),
    });
  }
  if (def.saddlePoint) {
    markers.push({
      kind: 'saddle',
      label: 'Saddle Pass',
      x: def.saddlePoint[0],
      z: def.saddlePoint[1],
      loss: r4(def.loss(def.saddlePoint[0], def.saddlePoint[1])),
      meshY: r4(def.meshY(def.saddlePoint[0], def.saddlePoint[1])),
    });
  }

  // Sample meshY max on coarse grid for consistent elevation coloring
  let maxMeshY = 0.001;
  const n = 28;
  for (let i = 0; i <= n; i++) {
    const x = DOMAIN_MIN + ((DOMAIN_MAX - DOMAIN_MIN) * i) / n;
    for (let j = 0; j <= n; j++) {
      const z = DOMAIN_MIN + ((DOMAIN_MAX - DOMAIN_MIN) * j) / n;
      const y = def.meshY(x, z);
      if (y > maxMeshY) maxMeshY = y;
    }
  }

  return {
    ...def,
    maxMeshY: r4(maxMeshY),
    markers,
  };
}

export const SURFACES: Record<SurfaceId, SurfaceDefinition> = {
  'alpine-bowl': makeSurface({
    id: 'alpine-bowl',
    name: 'Alpine Bowl',
    shortName: 'Alpine Bowl',
    subtitle: 'Clean convex basin with one clear bottom',
    intuition:
      'A smooth U-shaped mountain bowl where every downhill arrow points toward one global basin. Perfect for feeling how the learning rate controls crawl, glide, bounce, and explosion.',
    domain: [DOMAIN_MIN, DOMAIN_MAX],
    defaultDrop: [-1.22, 1.35],
    defaultLr: 0.25,
    globalMin: [0, 0],
    loss: alpineBowlLoss,
    grad: alpineBowlGrad,
    meshY: alpineBowlMeshY,
  }),
  'narrow-canyon': makeSurface({
    id: 'narrow-canyon',
    name: 'Narrow Canyon',
    shortName: 'Narrow Canyon',
    subtitle: '25x steeper across the cliffs than down the floor',
    intuition:
      'Real neural network loss surfaces are stretched into steep, narrow gorges. Vanilla SGD slams wall-to-wall across the cliffs while Momentum cancels opposite bounces and Adam adapts each axis.',
    domain: [DOMAIN_MIN, DOMAIN_MAX],
    defaultDrop: [-2.15, 0.88],
    defaultLr: 0.19,
    globalMin: [0, 0],
    loss: narrowCanyonLoss,
    grad: narrowCanyonGrad,
    meshY: narrowCanyonMeshY,
  }),
  'local-minima': makeSurface({
    id: 'local-minima',
    name: 'Twin Valleys (Local Minima)',
    shortName: 'Local Minima',
    subtitle: 'Shallow decoy trap beside a deeper global basin',
    intuition:
      'A multi-peak alpine range with a tempting shallow decoy valley and a deeper global basin. Watch how starting position, Momentum inertia, and mini-batch noise help escape shallow traps.',
    domain: [DOMAIN_MIN, DOMAIN_MAX],
    defaultDrop: [-2.08, 1.08],
    defaultLr: 0.24,
    globalMin: LOCAL_GLOBAL_MIN,
    decoyMin: LOCAL_DECOY_MIN,
    loss: localMinimaLoss,
    grad: localMinimaGrad,
    meshY: localMinimaMeshY,
  }),
  'saddle-pass': makeSurface({
    id: 'saddle-pass',
    name: 'Saddle Pass',
    shortName: 'Saddle Pass',
    subtitle: 'Uphill left and right, downhill front and back',
    intuition:
      'In high dimensions, flat mountain passes (saddle points) outnumber local minima. Vanilla SGD nearly stalls along the flat spine while Momentum and Adam push cleanly over the ridge.',
    domain: [DOMAIN_MIN, DOMAIN_MAX],
    defaultDrop: [-0.0073, 1.85],
    defaultLr: 0.16,
    globalMin: SADDLE_GLOBAL_MIN,
    saddlePoint: [SADDLE_CENTER_X, 0],
    loss: saddlePassLoss,
    grad: saddlePassGrad,
    meshY: saddlePassMeshY,
  }),
  'rosenbrock-ridge': makeSurface({
    id: 'rosenbrock-ridge',
    name: 'Rosenbrock Ridge',
    shortName: 'Rosenbrock',
    subtitle: 'Curved banana valley that rewards adaptive steps',
    intuition:
      'Optimization\'s famous curved banana-shaped trench: descending into the valley is easy, yet steering smoothly around the tight hairpin bend to the true minimum requires adaptive per-axis step sizes.',
    domain: [DOMAIN_MIN, DOMAIN_MAX],
    defaultDrop: [-1.42, 0.92],
    defaultLr: 0.12,
    globalMin: RB_GLOBAL_MIN,
    loss: rosenbrockLoss,
    grad: rosenbrockGrad,
    meshY: rosenbrockMeshY,
  }),
};

export const SURFACE_LIST: readonly SurfaceDefinition[] = [
  SURFACES['alpine-bowl'],
  SURFACES['narrow-canyon'],
  SURFACES['local-minima'],
  SURFACES['saddle-pass'],
  SURFACES['rosenbrock-ridge'],
];

// ─── Deterministic Seeded Noise & LR Schedule ─────────────────────────────────

function hashSeed(str: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function generateStepNoiseSequence(
  surfaceId: SurfaceId,
  startX: number,
  startZ: number,
  maxSteps: number,
): readonly (readonly [number, number])[] {
  const key = `${surfaceId}:${startX.toFixed(2)}:${startZ.toFixed(2)}`;
  const rand = mulberry32(hashSeed(key));
  const seq: (readonly [number, number])[] = [];
  for (let t = 0; t <= maxSteps; t++) {
    // Approximate unit-variance Gaussian via Box-Muller clamped to [-2.2, 2.2]
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    const mag = Math.min(2.2, Math.sqrt(-2 * Math.log(u1)));
    const theta = 2 * Math.PI * u2;
    seq.push([mag * Math.cos(theta), mag * Math.sin(theta)]);
  }
  return seq;
}

export function computeScheduledLr(
  baseLr: number,
  step: number,
  maxSteps: number,
  enabled: boolean,
): number {
  if (!enabled) return baseLr;
  const warmupSteps = Math.max(4, Math.round(maxSteps * 0.12));
  if (step <= warmupSteps) {
    const frac = step / warmupSteps;
    return baseLr * (0.2 + 0.8 * frac);
  }
  const progress = Math.min(1, (step - warmupSteps) / Math.max(1, maxSteps - warmupSteps));
  const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
  return baseLr * (0.08 + 0.92 * cosine);
}

// ─── Exact Step-by-Step Optimizer Simulation ──────────────────────────────────

export function simulateOptimizer(
  opt: OptimizerId,
  config: SimulationConfig,
): OptimizerTrajectory {
  const surface = SURFACES[config.surfaceId];
  const maxSteps = Math.min(80, Math.max(10, Math.round(config.maxSteps ?? DEFAULT_MAX_STEPS)));
  const baseLr = Math.max(0.005, Math.min(1.5, config.lr));
  const beta1 = config.beta1 ?? (opt === 'momentum' ? 0.85 : 0.9);
  const beta2 = config.beta2 ?? 0.999;
  const weightDecay = config.weightDecay ?? 0.06;
  const noiseLevel = Math.max(0, Math.min(0.6, config.noise ?? 0));
  const useSchedule = Boolean(config.schedule);
  const eps = 1e-8;

  const noiseSeq =
    noiseLevel > 0
      ? generateStepNoiseSequence(config.surfaceId, config.startX, config.startZ, maxSteps)
      : null;

  let x = clampCoord(config.startX);
  let z = clampCoord(config.startZ);
  let vx = 0;
  let vz = 0;
  let mx = 0;
  let mz = 0;
  let sx = 0;
  let sz = 0;

  const [g0x, g0z] = surface.grad(x, z);
  const loss0 = surface.loss(x, z);
  const steps: OptimizerStep[] = [
    {
      step: 0,
      x: r4(x),
      z: r4(z),
      loss: r4(loss0),
      meshY: r4(surface.meshY(x, z)),
      gx: r4(g0x),
      gz: r4(g0z),
      vx: 0,
      vz: 0,
      effectiveLr: r4(computeScheduledLr(baseLr, 1, maxSteps, useSchedule)),
      exploded: false,
    },
  ];

  let explodeStep: number | null = null;
  let convergeStep: number | null = null;
  let minLossReached = loss0;

  for (let t = 1; t <= maxSteps; t++) {
    const lrT = computeScheduledLr(baseLr, t, maxSteps, useSchedule);
    const [rawGx, rawGz] = surface.grad(x, z);
    let gx = rawGx;
    let gz = rawGz;

    if (noiseSeq && noiseLevel > 0) {
      const [nx, nz] = noiseSeq[t];
      const gradMag = Math.hypot(rawGx, rawGz);
      const scale = noiseLevel * (0.65 + 0.25 * Math.min(4, gradMag));
      gx += nx * scale;
      gz += nz * scale;
    }

    let nextX = x;
    let nextZ = z;
    let stepVelX = 0;
    let stepVelZ = 0;

    if (opt === 'sgd') {
      stepVelX = -lrT * gx;
      stepVelZ = -lrT * gz;
      nextX = x + stepVelX;
      nextZ = z + stepVelZ;
    } else if (opt === 'momentum') {
      vx = beta1 * vx + gx;
      vz = beta1 * vz + gz;
      stepVelX = -lrT * vx;
      stepVelZ = -lrT * vz;
      nextX = x + stepVelX;
      nextZ = z + stepVelZ;
    } else if (opt === 'adam' || opt === 'adamw') {
      mx = beta1 * mx + (1 - beta1) * gx;
      mz = beta1 * mz + (1 - beta1) * gz;
      sx = beta2 * sx + (1 - beta2) * gx * gx;
      sz = beta2 * sz + (1 - beta2) * gz * gz;
      const mHatX = mx / (1 - Math.pow(beta1, t));
      const mHatZ = mz / (1 - Math.pow(beta1, t));
      const vHatX = sx / (1 - Math.pow(beta2, t));
      const vHatZ = sz / (1 - Math.pow(beta2, t));
      const updX = lrT * (mHatX / (Math.sqrt(vHatX) + eps));
      const updZ = lrT * (mHatZ / (Math.sqrt(vHatZ) + eps));
      if (opt === 'adamw') {
        const decayedX = x * (1 - lrT * weightDecay);
        const decayedZ = z * (1 - lrT * weightDecay);
        nextX = decayedX - updX;
        nextZ = decayedZ - updZ;
      } else {
        nextX = x - updX;
        nextZ = z - updZ;
      }
      stepVelX = nextX - x;
      stepVelZ = nextZ - z;
    }

    const rawLoss = surface.loss(nextX, nextZ);
    const outOfBounds =
      !Number.isFinite(nextX) ||
      !Number.isFinite(nextZ) ||
      !Number.isFinite(rawLoss) ||
      Math.abs(nextX) > DIVERGE_LIMIT ||
      Math.abs(nextZ) > DIVERGE_LIMIT ||
      rawLoss > 2500;

    if (outOfBounds) {
      explodeStep = t;
      // Record one visible catapult point near the cliff edge for dramatic rendering
      const safeX = Number.isFinite(nextX) ? clampCoord(nextX, -2.75, 2.75) : x;
      const safeZ = Number.isFinite(nextZ) ? clampCoord(nextZ, -2.75, 2.75) : z;
      steps.push({
        step: t,
        x: r4(safeX),
        z: r4(safeZ),
        loss: Number.NaN,
        meshY: r4(surface.meshY(clampCoord(safeX), clampCoord(safeZ)) + 0.65),
        gx: r4(gx),
        gz: r4(gz),
        vx: r4(stepVelX),
        vz: r4(stepVelZ),
        effectiveLr: r4(lrT),
        exploded: true,
      });
      break;
    }

    x = nextX;
    z = nextZ;
    if (rawLoss < minLossReached) minLossReached = rawLoss;

    const [ngX, ngZ] = surface.grad(x, z);
    const distGlobal = Math.hypot(x - surface.globalMin[0], z - surface.globalMin[1]);
    if (convergeStep === null && distGlobal < 0.16 && rawLoss < 0.04) {
      convergeStep = t;
    }

    steps.push({
      step: t,
      x: r4(x),
      z: r4(z),
      loss: r4(rawLoss),
      meshY: r4(surface.meshY(x, z)),
      gx: r4(ngX),
      gz: r4(ngZ),
      vx: r4(stepVelX),
      vz: r4(stepVelZ),
      effectiveLr: r4(lrT),
      exploded: false,
    });
  }

  const last = steps[steps.length - 1];
  const distGlobal = r4(Math.hypot(last.x - surface.globalMin[0], last.z - surface.globalMin[1]));

  let status: TrajectoryStatus = 'running';
  if (explodeStep !== null) {
    status = 'exploded';
  } else if (distGlobal < 0.24 && last.loss < 0.08) {
    status = 'converged';
  } else if (surface.decoyMin) {
    const distDecoy = Math.hypot(last.x - surface.decoyMin[0], last.z - surface.decoyMin[1]);
    if (distDecoy < 0.38) status = 'trapped';
  } else if (surface.saddlePoint) {
    const distSaddle = Math.hypot(last.x - surface.saddlePoint[0], last.z - surface.saddlePoint[1]);
    if (distSaddle < 0.35) status = 'trapped';
  }

  return {
    optimizer: opt,
    steps,
    status,
    explodeStep,
    convergeStep,
    finalLoss: Number.isFinite(last.loss) ? last.loss : Number.NaN,
    minLossReached: r4(minLossReached),
    distanceToGlobal: distGlobal,
  };
}

export function simulateRace(
  config: SimulationConfig,
): Record<OptimizerId, OptimizerTrajectory> {
  const result = {} as Record<OptimizerId, OptimizerTrajectory>;
  for (const opt of ALL_OPTIMIZERS) {
    result[opt] = simulateOptimizer(opt, config);
  }
  return result;
}

// ─── Precomputed Marching-Squares 2D Topographic Contours ─────────────────────

const CONTOUR_CACHE = new Map<SurfaceId, PrecomputedContours>();

function buildSurfaceContours(surfaceId: SurfaceId): PrecomputedContours {
  const surface = SURFACES[surfaceId];
  const gridSize = 44;
  const cols = gridSize + 1;
  const values: number[] = new Array(cols * cols);
  let minY = Infinity;
  let maxY = -Infinity;

  for (let row = 0; row <= gridSize; row++) {
    const z = DOMAIN_MIN + ((DOMAIN_MAX - DOMAIN_MIN) * row) / gridSize;
    for (let col = 0; col <= gridSize; col++) {
      const x = DOMAIN_MIN + ((DOMAIN_MAX - DOMAIN_MIN) * col) / gridSize;
      const y = surface.meshY(x, z);
      values[row * cols + col] = r4(y);
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  const span = Math.max(0.001, maxY - minY);
  const numLevels = 12;
  const levels: ContourLevel[] = [];

  // Map grid coordinates [0..gridSize] directly into SVG viewBox [0..220]
  const viewSize = 220;
  const cellSpan = viewSize / gridSize;

  for (let li = 1; li <= numLevels; li++) {
    // Slightly denser contour lines in the lower valleys for readable topography
    const rawNorm = li / (numLevels + 1);
    const norm = Math.pow(rawNorm, 1.15);
    const threshold = minY + norm * span;
    const segments: string[] = [];

    for (let row = 0; row < gridSize; row++) {
      for (let col = 0; col < gridSize; col++) {
        const v00 = values[row * cols + col];
        const v10 = values[row * cols + (col + 1)];
        const v11 = values[(row + 1) * cols + (col + 1)];
        const v01 = values[(row + 1) * cols + col];

        const b0 = v00 >= threshold ? 1 : 0;
        const b1 = v10 >= threshold ? 2 : 0;
        const b2 = v11 >= threshold ? 4 : 0;
        const b3 = v01 >= threshold ? 8 : 0;
        const code = b0 | b1 | b2 | b3;
        if (code === 0 || code === 15) continue;

        const interp = (va: number, vb: number) => {
          const denom = vb - va;
          if (Math.abs(denom) < 1e-7) return 0.5;
          return Math.max(0, Math.min(1, (threshold - va) / denom));
        };

        const x0 = col * cellSpan;
        const y0 = row * cellSpan;

        // Edge midpoints: 0=top, 1=right, 2=bottom, 3=left
        const pt = (edge: number): readonly [number, number] => {
          if (edge === 0) return [x0 + interp(v00, v10) * cellSpan, y0];
          if (edge === 1) return [x0 + cellSpan, y0 + interp(v10, v11) * cellSpan];
          if (edge === 2) return [x0 + interp(v01, v11) * cellSpan, y0 + cellSpan];
          return [x0, y0 + interp(v00, v01) * cellSpan];
        };

        const pushSeg = (eA: number, eB: number) => {
          const [ax, ay] = pt(eA);
          const [bx, by] = pt(eB);
          segments.push(`M${r3(ax)},${r3(ay)}L${r3(bx)},${r3(by)}`);
        };

        switch (code) {
          case 1:
          case 14:
            pushSeg(3, 0);
            break;
          case 2:
          case 13:
            pushSeg(0, 1);
            break;
          case 3:
          case 12:
            pushSeg(3, 1);
            break;
          case 4:
          case 11:
            pushSeg(1, 2);
            break;
          case 5: {
            const center = 0.25 * (v00 + v10 + v11 + v01);
            if (center >= threshold) {
              pushSeg(3, 2);
              pushSeg(0, 1);
            } else {
              pushSeg(3, 0);
              pushSeg(1, 2);
            }
            break;
          }
          case 6:
          case 9:
            pushSeg(0, 2);
            break;
          case 7:
          case 8:
            pushSeg(3, 2);
            break;
          case 10: {
            const center = 0.25 * (v00 + v10 + v11 + v01);
            if (center >= threshold) {
              pushSeg(3, 0);
              pushSeg(1, 2);
            } else {
              pushSeg(3, 2);
              pushSeg(0, 1);
            }
            break;
          }
        }
      }
    }

    levels.push({
      level: r4(threshold),
      norm: r4(norm),
      major: li % 3 === 0,
      pathD: segments.join(''),
    });
  }

  return {
    surfaceId,
    gridSize,
    minY: r4(minY),
    maxY: r4(maxY),
    values,
    levels,
  };
}

export function getSurfaceContours(surfaceId: SurfaceId): PrecomputedContours {
  const cached = CONTOUR_CACHE.get(surfaceId);
  if (cached) return cached;
  const built = buildSurfaceContours(surfaceId);
  CONTOUR_CACHE.set(surfaceId, built);
  return built;
}

// ─── URL Query Serializer & Parser ────────────────────────────────────────────

const VALID_SURFACES = new Set<string>(SURFACE_LIST.map((s) => s.id));
const VALID_OPTS = new Set<string>(ALL_OPTIMIZERS);

export function serializeMountainParams(state: ShareableMountainState): string {
  const params = new URLSearchParams();
  params.set('surface', state.surface);
  params.set('lr', state.lr.toFixed(2));
  params.set('x', state.x.toFixed(2));
  params.set('z', state.z.toFixed(2));
  params.set('opt', state.opt.join(','));
  if (state.noise > 0) params.set('noise', state.noise.toFixed(2));
  if (state.sched) params.set('sched', '1');
  return params.toString();
}

export function parseMountainParams(search: string): Partial<ShareableMountainState> | null {
  if (!search) return null;
  const params = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
  const hasAny =
    params.has('surface') ||
    params.has('lr') ||
    params.has('x') ||
    params.has('z') ||
    params.has('opt') ||
    params.has('noise') ||
    params.has('sched');
  if (!hasAny) return null;

  const out: {
    surface?: SurfaceId;
    lr?: number;
    x?: number;
    z?: number;
    opt?: readonly OptimizerId[];
    noise?: number;
    sched?: boolean;
  } = {};

  const s = params.get('surface');
  if (s && VALID_SURFACES.has(s)) {
    out.surface = s as SurfaceId;
  }

  const lrRaw = params.get('lr');
  if (lrRaw !== null) {
    const lrNum = Number(lrRaw);
    if (Number.isFinite(lrNum)) {
      out.lr = Number(Math.max(0.02, Math.min(1.4, lrNum)).toFixed(2));
    }
  }

  const xRaw = params.get('x');
  if (xRaw !== null) {
    const xNum = Number(xRaw);
    if (Number.isFinite(xNum)) {
      out.x = Number(clampCoord(xNum).toFixed(2));
    }
  }

  const zRaw = params.get('z');
  if (zRaw !== null) {
    const zNum = Number(zRaw);
    if (Number.isFinite(zNum)) {
      out.z = Number(clampCoord(zNum).toFixed(2));
    }
  }

  const optRaw = params.get('opt');
  if (optRaw) {
    const parsed = optRaw
      .split(',')
      .map((item) => item.trim().toLowerCase())
      .filter((item): item is OptimizerId => VALID_OPTS.has(item));
    if (parsed.length > 0) {
      out.opt = Array.from(new Set(parsed));
    }
  }

  const noiseRaw = params.get('noise');
  if (noiseRaw !== null) {
    const nNum = Number(noiseRaw);
    if (Number.isFinite(nNum)) {
      out.noise = Number(Math.max(0, Math.min(0.6, nNum)).toFixed(2));
    }
  }

  const schedRaw = params.get('sched');
  if (schedRaw !== null) {
    out.sched = schedRaw === '1' || schedRaw === 'true';
  }

  return out;
}
