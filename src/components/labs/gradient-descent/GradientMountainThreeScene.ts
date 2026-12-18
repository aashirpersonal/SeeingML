import * as THREE from 'three';
import { createSceneRenderer } from '../sceneRenderer';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  ALL_OPTIMIZERS,
  DOMAIN_MAX,
  DOMAIN_MIN,
  OPTIMIZER_META,
  SURFACES,
  WORLD_HALF_EXTENT,
  clampCoord,
  domainToWorld,
  worldToDomain,
  type OptimizerId,
  type OptimizerTrajectory,
  type SurfaceId,
} from '@lib/utils/gradientMountainEngine';

export type CameraPresetId = 'ridge' | 'canyon' | 'topdown';

export interface CameraSpec {
  readonly pos: readonly [number, number, number];
  readonly target: readonly [number, number, number];
}

export interface MountainProjectedLabel {
  readonly id: string;
  readonly text: string;
  readonly subtext?: string;
  readonly x: number;
  readonly y: number;
  readonly visible: boolean;
  readonly tone: 'global' | 'decoy' | 'saddle' | 'explode' | 'racer';
  readonly accent?: string;
}

export interface TerrainHoverPayload {
  readonly x: number;
  readonly z: number;
  readonly loss: number;
  readonly gradMag: number;
}

export interface MountainSceneState {
  readonly surfaceId: SurfaceId;
  readonly dropX: number;
  readonly dropZ: number;
  readonly enabledOptimizers: readonly OptimizerId[];
  readonly trajectories: Record<OptimizerId, OptimizerTrajectory>;
  /** Continuous step progress (0 .. maxSteps) for silky-smooth orb & trail animation */
  readonly playStep: number;
  readonly showVectors: boolean;
  readonly autoOrbit: boolean;
  readonly isLight: boolean;
  readonly reducedMotion: boolean;
  readonly paused: boolean;
}

export const CAMERA_PRESETS: Record<CameraPresetId, CameraSpec> = {
  ridge: {
    pos: [7.6, 6.2, 8.2],
    target: [0, 0.72, 0],
  },
  canyon: {
    pos: [-7.6, 4.35, 2.35],
    target: [0.3, 0.55, 0],
  },
  topdown: {
    pos: [0.06, 13.8, 1.45],
    target: [0, 0.35, 0],
  },
};

const SEGMENTS = 108;
const GRID_VERTS = SEGMENTS + 1;
const WORLD_SIZE = WORLD_HALF_EXTENT * 2; // 9.6 world units
const PLINTH_BASE_Y = -0.42;
const MAX_TRAIL_POINTS = 96;

interface MountainTheme {
  bg: number;
  fog: number;
  ambient: number;
  ambientInt: number;
  sun: number;
  sunInt: number;
  hemiSky: number;
  hemiGround: number;
  hemiInt: number;
  rim: number;
  rimInt: number;
  plinthColor: number;
  plinthEdge: number;
  minorContour: THREE.Color;
  majorContour: THREE.Color;
  minorOpacity: number;
  majorOpacity: number;
  gridColor: THREE.Color;
  gridOpacity: number;
  globalBeacon: number;
  decoyBeacon: number;
  saddleBeacon: number;
  dropRing: number;
  compassArrow: number;
  gradArrow: number;
  stops: readonly (readonly [number, THREE.Color])[];
}

function makeDarkTheme(): MountainTheme {
  return {
    bg: 0x161210,
    fog: 0x161210,
    ambient: 0xf7eee3,
    ambientInt: 0.42,
    sun: 0xffe9ce,
    sunInt: 1.38,
    hemiSky: 0x8e86c8,
    hemiGround: 0x2a1f1b,
    hemiInt: 0.55,
    rim: 0x998fe8,
    rimInt: 0.52,
    plinthColor: 0x231d1a,
    plinthEdge: 0x52463f,
    minorContour: new THREE.Color('#c8baea'),
    majorContour: new THREE.Color('#f4d299'),
    minorOpacity: 0.24,
    majorOpacity: 0.58,
    gridColor: new THREE.Color('#8e7f74'),
    gridOpacity: 0.08,
    globalBeacon: 0x52d49a,
    decoyBeacon: 0xe27262,
    saddleBeacon: 0x56c8dc,
    dropRing: 0xf5c878,
    compassArrow: 0xf5c878,
    gradArrow: 0x56c8dc,
    // Deep twilight-indigo valley -> warm slate-plum -> terracotta/amber -> soft parchment crest
    stops: [
      [0.0, new THREE.Color('#1f1d3a')],
      [0.18, new THREE.Color('#342a4e')],
      [0.42, new THREE.Color('#643c4c')],
      [0.68, new THREE.Color('#ad6242')],
      [0.88, new THREE.Color('#d69a5c')],
      [1.0, new THREE.Color('#ecd8bd')],
    ],
  };
}

function makeLightTheme(): MountainTheme {
  return {
    bg: 0xf3eee7,
    fog: 0xf3eee7,
    ambient: 0xfffaf2,
    ambientInt: 0.65,
    sun: 0xfff5e4,
    sunInt: 1.25,
    hemiSky: 0xf5efe6,
    hemiGround: 0xcbbba8,
    hemiInt: 0.58,
    rim: 0x7b6dc8,
    rimInt: 0.28,
    plinthColor: 0xd9cfc2,
    plinthEdge: 0x9c8e80,
    minorContour: new THREE.Color('#3b302a'),
    majorContour: new THREE.Color('#231b16'),
    minorOpacity: 0.22,
    majorOpacity: 0.52,
    gridColor: new THREE.Color('#6e5f54'),
    gridOpacity: 0.08,
    globalBeacon: 0x16875a,
    decoyBeacon: 0xc23e34,
    saddleBeacon: 0x0c7f92,
    dropRing: 0x4f43a8,
    compassArrow: 0x4f43a8,
    gradArrow: 0x0c7f92,
    // Warm cream-paper cartography: sage-teal basin -> warm sand/ochre -> terracotta ridges
    stops: [
      [0.0, new THREE.Color('#4f8a7e')],
      [0.2, new THREE.Color('#7ca695')],
      [0.45, new THREE.Color('#c8bc9d')],
      [0.7, new THREE.Color('#d9a370')],
      [0.88, new THREE.Color('#c4744e')],
      [1.0, new THREE.Color('#a65239')],
    ],
  };
}

function sampleColorRamp(
  t: number,
  stops: readonly (readonly [number, THREE.Color])[],
  out: THREE.Color,
): THREE.Color {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (clamped >= t0 && clamped <= t1) {
      const f = (clamped - t0) / Math.max(0.0001, t1 - t0);
      return out.copy(c0).lerp(c1, f);
    }
  }
  return out.copy(stops[stops.length - 1][1]);
}

interface RacerVisual {
  readonly opt: OptimizerId;
  readonly orb: THREE.Mesh;
  readonly halo: THREE.Mesh;
  readonly burstRing: THREE.Mesh;
  readonly trailMesh: THREE.Mesh;
  readonly trailGeo: THREE.BufferGeometry;
  readonly trailPositions: Float32Array;
}

interface ArrowVisual {
  readonly group: THREE.Group;
  readonly shaft: THREE.Mesh;
  readonly head: THREE.Mesh;
}

function createArrowVisual(colorHex: number, radius = 0.032): ArrowVisual {
  const group = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex,
    emissive: colorHex,
    emissiveIntensity: 0.45,
    roughness: 0.25,
    metalness: 0.1,
  });
  const shaftGeo = new THREE.CylinderGeometry(radius, radius, 1, 10);
  shaftGeo.translate(0, 0.5, 0);
  const shaft = new THREE.Mesh(shaftGeo, mat);

  const headGeo = new THREE.ConeGeometry(radius * 2.7, radius * 6.5, 12);
  headGeo.translate(0, radius * 3.25, 0);
  const head = new THREE.Mesh(headGeo, mat);

  group.add(shaft, head);
  group.visible = false;
  return { group, shaft, head };
}

function orientArrow(
  arrow: ArrowVisual,
  origin: THREE.Vector3,
  dir: THREE.Vector3,
  length: number,
) {
  if (length < 0.08) {
    arrow.group.visible = false;
    return;
  }
  arrow.group.visible = true;
  arrow.group.position.copy(origin);
  const unitDir = dir.clone().normalize();
  arrow.group.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), unitDir);

  const headLen = 0.22;
  const shaftLen = Math.max(0.05, length - headLen);
  arrow.shaft.scale.set(1, shaftLen, 1);
  arrow.head.position.set(0, shaftLen, 0);
}

export class GradientMountainThreeScene {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;

  private darkTheme = makeDarkTheme();
  private lightTheme = makeLightTheme();
  private theme: MountainTheme;

  // Lights
  private ambientLight: THREE.AmbientLight;
  private sunLight: THREE.DirectionalLight;
  private hemiLight: THREE.HemisphereLight;
  private rimLight: THREE.DirectionalLight;

  // Terrain & morphing buffers
  private terrainGeo: THREE.PlaneGeometry;
  private terrainMat: THREE.MeshStandardMaterial;
  private terrainMesh: THREE.Mesh;
  private currentHeights: Float32Array;
  private targetHeights: Float32Array;
  private morphDirty = false;
  private currentMaxY = 2.6;
  private targetMaxY = 2.6;

  // Custom shader uniforms for crisp topographic contour rings
  private shaderUniforms = {
    uMinorContourColor: { value: new THREE.Color('#c8baea') },
    uMajorContourColor: { value: new THREE.Color('#f4d299') },
    uMinorOpacity: { value: 0.24 },
    uMajorOpacity: { value: 0.58 },
    uGridColor: { value: new THREE.Color('#8e7f74') },
    uGridOpacity: { value: 0.08 },
    uContourSpacing: { value: 0.24 },
    uIsLight: { value: 0.0 },
  };

  // Sculpted plinth cutaway walls & bottom base
  private plinthGroup = new THREE.Group();
  private skirtMeshes: THREE.Mesh[] = [];
  private plinthMat: THREE.MeshStandardMaterial;
  private plinthBaseMesh: THREE.Mesh;
  private plinthBorderLine: THREE.LineLoop;

  // Landmarks
  private landmarkGroup = new THREE.Group();
  private globalRing: THREE.Mesh;
  private globalPin: THREE.Mesh;
  private globalGem: THREE.Mesh;
  private decoyRing: THREE.Mesh;
  private saddleRing: THREE.Mesh;
  private dropMarkerRing: THREE.Mesh;

  // Hover drop ring + live downhill slope compass
  private hoverGroup = new THREE.Group();
  private hoverRing: THREE.Mesh;
  private hoverCompass: ArrowVisual;

  // Active racer live gradient & velocity arrows
  private gradVectorArrow: ArrowVisual;
  private velVectorArrow: ArrowVisual;

  // 4 optimizer racers + glowing dynamic ribbons
  private racers: Record<OptimizerId, RacerVisual>;

  // Raycasting & click vs drag tracking
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2(-99, -99);
  private pointerDownPos: { x: number; y: number } | null = null;
  private isPointerInside = false;

  // State & lifecycle
  private state: MountainSceneState;
  private lastSurfaceId: SurfaceId;
  private animFrameId = 0;
  private resizeRafId = 0;
  private lastWidth = 0;
  private lastHeight = 0;
  private isVisible = true;
  private isDestroyed = false;
  private clock = new THREE.Clock();
  private elapsed = 0;

  // Camera smooth fly-to tween
  private tweenActive = false;
  private tweenStart = 0;
  private tweenDuration = 0.85;
  private tweenFromPos = new THREE.Vector3();
  private tweenToPos = new THREE.Vector3();
  private tweenFromTarget = new THREE.Vector3();
  private tweenToTarget = new THREE.Vector3();

  private resizeObserver: ResizeObserver;
  private intersectionObserver: IntersectionObserver;

  private onDropPoint: (x: number, z: number) => void;
  private onHoverChange: (payload: TerrainHoverPayload | null) => void;
  private onProjectLabels: (labels: MountainProjectedLabel[]) => void;
  private onUserOrbitStart: () => void;
  private onContextLost: () => void;

  private tempColor = new THREE.Color();
  private tempVec3 = new THREE.Vector3();
  private upVec = new THREE.Vector3(0, 1, 0);

  constructor(
    container: HTMLElement,
    initialState: MountainSceneState,
    callbacks: {
      onDropPoint: (x: number, z: number) => void;
      onHoverChange: (payload: TerrainHoverPayload | null) => void;
      onProjectLabels: (labels: MountainProjectedLabel[]) => void;
      onUserOrbitStart: () => void;
      onContextLost: () => void;
    },
  ) {
    this.container = container;
    this.state = initialState;
    this.lastSurfaceId = initialState.surfaceId;
    this.theme = initialState.isLight ? this.lightTheme : this.darkTheme;
    this.onDropPoint = callbacks.onDropPoint;
    this.onHoverChange = callbacks.onHoverChange;
    this.onProjectLabels = callbacks.onProjectLabels;
    this.onUserOrbitStart = callbacks.onUserOrbitStart;
    this.onContextLost = callbacks.onContextLost;

    const width = Math.max(280, Math.round(container.clientWidth));
    const height = Math.max(280, Math.round(container.clientHeight));
    this.lastWidth = width;
    this.lastHeight = height;

    this.renderer = createSceneRenderer();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;

    const dom = this.renderer.domElement;
    dom.style.display = 'block';
    dom.style.position = 'absolute';
    dom.style.inset = '0';
    dom.style.width = '100%';
    dom.style.height = '100%';
    dom.style.touchAction = 'none';
    dom.style.cursor = 'crosshair';
    dom.setAttribute('aria-hidden', 'true');
    container.appendChild(dom);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(this.theme.bg);
    this.scene.fog = new THREE.FogExp2(this.theme.fog, 0.022);

    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 120);
    this.camera.position.set(...CAMERA_PRESETS.ridge.pos);

    this.controls = new OrbitControls(this.camera, dom);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.minDistance = 5.4;
    this.controls.maxDistance = 21.5;
    this.controls.maxPolarAngle = Math.PI * 0.465;
    this.controls.minPolarAngle = 0.08;
    this.controls.autoRotate = initialState.autoOrbit && !initialState.reducedMotion;
    this.controls.autoRotateSpeed = 0.55;
    this.controls.target.set(...CAMERA_PRESETS.ridge.target);
    this.controls.update();

    this.controls.addEventListener('start', () => {
      this.tweenActive = false;
      if (this.controls.autoRotate) {
        this.controls.autoRotate = false;
        this.onUserOrbitStart();
      }
    });

    // Sculptural studio lighting
    this.ambientLight = new THREE.AmbientLight(this.theme.ambient, this.theme.ambientInt);
    this.sunLight = new THREE.DirectionalLight(this.theme.sun, this.theme.sunInt);
    this.sunLight.position.set(8.5, 13.5, 7.5);
    this.hemiLight = new THREE.HemisphereLight(
      this.theme.hemiSky,
      this.theme.hemiGround,
      this.theme.hemiInt,
    );
    this.rimLight = new THREE.DirectionalLight(this.theme.rim, this.theme.rimInt);
    this.rimLight.position.set(-9.5, 6.5, -8.0);
    this.scene.add(this.ambientLight, this.sunLight, this.hemiLight, this.rimLight);

    // ─── High-resolution Sculpted Topographic Terrain ─────────────────────────
    this.terrainGeo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, SEGMENTS, SEGMENTS);
    this.terrainGeo.rotateX(-Math.PI / 2);

    const vertCount = GRID_VERTS * GRID_VERTS;
    this.currentHeights = new Float32Array(vertCount);
    this.targetHeights = new Float32Array(vertCount);
    const colors = new Float32Array(vertCount * 3);
    this.terrainGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    this.terrainMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.78,
      metalness: 0.04,
      side: THREE.FrontSide,
    });

    this.applyContourShader(this.terrainMat);
    this.syncShaderUniforms();

    this.terrainMesh = new THREE.Mesh(this.terrainGeo, this.terrainMat);
    this.scene.add(this.terrainMesh);

    // ─── Museum Cutaway Plinth & Skirt ────────────────────────────────────────
    this.plinthMat = new THREE.MeshStandardMaterial({
      color: this.theme.plinthColor,
      roughness: 0.88,
      metalness: 0.05,
      side: THREE.DoubleSide,
    });

    // 4 cutaway skirt strips matching the 4 outer edges of the terrain
    for (let side = 0; side < 4; side++) {
      const geo = new THREE.BufferGeometry();
      const positions = new Float32Array(GRID_VERTS * 2 * 3);
      const indices: number[] = [];
      for (let i = 0; i < SEGMENTS; i++) {
        const a = i * 2;
        const b = a + 1;
        const c = (i + 1) * 2;
        const d = c + 1;
        indices.push(a, b, c, b, d, c);
      }
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setIndex(indices);
      const mesh = new THREE.Mesh(geo, this.plinthMat);
      this.skirtMeshes.push(mesh);
      this.plinthGroup.add(mesh);
    }

    // Bottom solid floor slab & crisp rim outline
    const baseGeo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE);
    baseGeo.rotateX(Math.PI / 2);
    this.plinthBaseMesh = new THREE.Mesh(baseGeo, this.plinthMat);
    this.plinthBaseMesh.position.y = PLINTH_BASE_Y;
    this.plinthGroup.add(this.plinthBaseMesh);

    const h = WORLD_HALF_EXTENT;
    const borderGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-h, PLINTH_BASE_Y, -h),
      new THREE.Vector3(h, PLINTH_BASE_Y, -h),
      new THREE.Vector3(h, PLINTH_BASE_Y, h),
      new THREE.Vector3(-h, PLINTH_BASE_Y, h),
    ]);
    const borderMat = new THREE.LineBasicMaterial({
      color: this.theme.plinthEdge,
      transparent: true,
      opacity: 0.72,
    });
    this.plinthBorderLine = new THREE.LineLoop(borderGeo, borderMat);
    this.plinthGroup.add(this.plinthBorderLine);
    this.scene.add(this.plinthGroup);

    // ─── Landmarks: Global Min Beacon, Decoy Ring, Saddle Ring, Drop Pin ──────
    const gRingGeo = new THREE.RingGeometry(0.24, 0.36, 32);
    gRingGeo.rotateX(-Math.PI / 2);
    this.globalRing = new THREE.Mesh(
      gRingGeo,
      new THREE.MeshBasicMaterial({
        color: this.theme.globalBeacon,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
      }),
    );

    const pinGeo = new THREE.CylinderGeometry(0.02, 0.02, 1.05, 10);
    pinGeo.translate(0, 0.525, 0);
    this.globalPin = new THREE.Mesh(
      pinGeo,
      new THREE.MeshBasicMaterial({
        color: this.theme.globalBeacon,
        transparent: true,
        opacity: 0.65,
      }),
    );

    const gemGeo = new THREE.OctahedronGeometry(0.16, 0);
    this.globalGem = new THREE.Mesh(
      gemGeo,
      new THREE.MeshStandardMaterial({
        color: 0xfff5db,
        emissive: this.theme.globalBeacon,
        emissiveIntensity: 0.75,
        roughness: 0.18,
        metalness: 0.2,
      }),
    );

    const decoyGeo = new THREE.RingGeometry(0.22, 0.32, 28);
    decoyGeo.rotateX(-Math.PI / 2);
    this.decoyRing = new THREE.Mesh(
      decoyGeo,
      new THREE.MeshBasicMaterial({
        color: this.theme.decoyBeacon,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.82,
        depthWrite: false,
      }),
    );

    const saddleGeo = new THREE.RingGeometry(0.22, 0.33, 4);
    saddleGeo.rotateX(-Math.PI / 2);
    this.saddleRing = new THREE.Mesh(
      saddleGeo,
      new THREE.MeshBasicMaterial({
        color: this.theme.saddleBeacon,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85,
        depthWrite: false,
      }),
    );

    const dropGeo = new THREE.RingGeometry(0.18, 0.25, 28);
    dropGeo.rotateX(-Math.PI / 2);
    this.dropMarkerRing = new THREE.Mesh(
      dropGeo,
      new THREE.MeshBasicMaterial({
        color: this.theme.dropRing,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
      }),
    );

    this.landmarkGroup.add(
      this.globalRing,
      this.globalPin,
      this.globalGem,
      this.decoyRing,
      this.saddleRing,
      this.dropMarkerRing,
    );
    this.scene.add(this.landmarkGroup);

    // ─── Hover Drop Ring & Live 3D Downhill Slope Compass ─────────────────────
    const hoverGeo = new THREE.RingGeometry(0.2, 0.29, 32);
    hoverGeo.rotateX(-Math.PI / 2);
    this.hoverRing = new THREE.Mesh(
      hoverGeo,
      new THREE.MeshBasicMaterial({
        color: this.theme.dropRing,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.92,
        depthWrite: false,
      }),
    );
    this.hoverCompass = createArrowVisual(this.theme.compassArrow, 0.03);
    this.hoverGroup.add(this.hoverRing, this.hoverCompass.group);
    this.hoverGroup.visible = false;
    this.scene.add(this.hoverGroup);

    // ─── Active Racer Live Gradient (-grad) & Velocity Vectors ────────────────
    this.gradVectorArrow = createArrowVisual(this.theme.gradArrow, 0.032);
    this.velVectorArrow = createArrowVisual(0xf5c878, 0.028);
    this.scene.add(this.gradVectorArrow.group, this.velVectorArrow.group);

    // ─── 4 Optimizer Racers & Glowing Ribbon Trails ───────────────────────────
    const orbGeo = new THREE.SphereGeometry(0.165, 22, 16);
    const haloGeo = new THREE.RingGeometry(0.21, 0.31, 28);
    haloGeo.rotateX(-Math.PI / 2);
    const burstGeo = new THREE.RingGeometry(0.26, 0.42, 24);
    burstGeo.rotateX(-Math.PI / 2);

    this.racers = {} as Record<OptimizerId, RacerVisual>;
    for (const opt of ALL_OPTIMIZERS) {
      const hex = initialState.isLight
        ? OPTIMIZER_META[opt].hexLight
        : OPTIMIZER_META[opt].hexDark;

      const orb = new THREE.Mesh(
        orbGeo,
        new THREE.MeshStandardMaterial({
          color: hex,
          emissive: hex,
          emissiveIntensity: 0.58,
          roughness: 0.2,
          metalness: 0.12,
        }),
      );

      const halo = new THREE.Mesh(
        haloGeo,
        new THREE.MeshBasicMaterial({
          color: hex,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.72,
          depthWrite: false,
        }),
      );

      const burstRing = new THREE.Mesh(
        burstGeo,
        new THREE.MeshBasicMaterial({
          color: 0xe85a50,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.9,
          depthWrite: false,
        }),
      );
      burstRing.visible = false;

      // Dynamic triangle-strip ribbon mesh for bold glowing trails across every GPU/browser
      const maxVerts = MAX_TRAIL_POINTS * 2;
      const trailPositions = new Float32Array(maxVerts * 3);
      const trailIndices: number[] = [];
      for (let i = 0; i < MAX_TRAIL_POINTS - 1; i++) {
        const a = i * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        trailIndices.push(a, b, c, b, d, c);
      }
      const trailGeo = new THREE.BufferGeometry();
      trailGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(trailPositions, 3).setUsage(THREE.DynamicDrawUsage),
      );
      trailGeo.setIndex(trailIndices);
      trailGeo.setDrawRange(0, 0);

      const trailMat = new THREE.MeshBasicMaterial({
        color: hex,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
      });
      const trailMesh = new THREE.Mesh(trailGeo, trailMat);
      trailMesh.frustumCulled = false;

      this.scene.add(orb, halo, burstRing, trailMesh);
      this.racers[opt] = {
        opt,
        orb,
        halo,
        burstRing,
        trailMesh,
        trailGeo,
        trailPositions,
      };
    }

    // Initialize initial surface heights instantly (no morph on first paint)
    this.computeTargetHeights(initialState.surfaceId);
    this.currentHeights.set(this.targetHeights);
    this.currentMaxY = this.targetMaxY;
    this.applyTerrainHeightsToGeometry();
    this.syncLandmarksAndRacers();

    // Events & observers
    dom.addEventListener('pointerdown', this.handlePointerDown);
    dom.addEventListener('pointerup', this.handlePointerUp);
    dom.addEventListener('pointermove', this.handlePointerMove);
    dom.addEventListener('pointerleave', this.handlePointerLeave);
    dom.addEventListener('webglcontextlost', this.handleContextLost, false);

    this.resizeObserver = new ResizeObserver(() => {
      if (this.resizeRafId) cancelAnimationFrame(this.resizeRafId);
      this.resizeRafId = requestAnimationFrame(() => {
        this.resizeRafId = 0;
        this.handleResize();
      });
    });
    this.resizeObserver.observe(container);

    this.intersectionObserver = new IntersectionObserver(
      (entries) => {
        // This observer has one host. A fast scroll can queue both an exit
        // and an entry before delivery. Only the last record describes it now.
        const nextVisible = entries[entries.length - 1]?.isIntersecting ?? true;
        if (nextVisible && !this.isVisible && !this.isDestroyed) {
          this.clock.getDelta();
          this.renderer.render(this.scene, this.camera);
        }
        this.isVisible = nextVisible;
      },
      { threshold: 0, rootMargin: '200px 0px' },
    );
    this.intersectionObserver.observe(container);
    document.addEventListener('visibilitychange', this.handleVisibility);

    this.animate();
  }

  private applyContourShader(material: THREE.MeshStandardMaterial) {
    material.onBeforeCompile = (shader) => {
      shader.uniforms.uMinorContourColor = this.shaderUniforms.uMinorContourColor;
      shader.uniforms.uMajorContourColor = this.shaderUniforms.uMajorContourColor;
      shader.uniforms.uMinorOpacity = this.shaderUniforms.uMinorOpacity;
      shader.uniforms.uMajorOpacity = this.shaderUniforms.uMajorOpacity;
      shader.uniforms.uGridColor = this.shaderUniforms.uGridColor;
      shader.uniforms.uGridOpacity = this.shaderUniforms.uGridOpacity;
      shader.uniforms.uContourSpacing = this.shaderUniforms.uContourSpacing;
      shader.uniforms.uIsLight = this.shaderUniforms.uIsLight;

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          varying float vTopoY;
          varying vec2 vTopoXZ;`,
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vTopoY = position.y;
          vTopoXZ = position.xz;`,
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec3 uMinorContourColor;
          uniform vec3 uMajorContourColor;
          uniform float uMinorOpacity;
          uniform float uMajorOpacity;
          uniform vec3 uGridColor;
          uniform float uGridOpacity;
          uniform float uContourSpacing;
          uniform float uIsLight;
          varying float vTopoY;
          varying vec2 vTopoXZ;`,
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          // Crisp anti-aliased topographic contour isolines via screen-space derivatives
          float cMinorCoord = vTopoY / uContourSpacing;
          float cMinorDist = abs(fract(cMinorCoord - 0.5) - 0.5) / max(fwidth(cMinorCoord), 0.0008);
          float cMinorLine = 1.0 - smoothstep(0.65, 1.55, cMinorDist);

          float cMajorCoord = vTopoY / (uContourSpacing * 3.0);
          float cMajorDist = abs(fract(cMajorCoord - 0.5) - 0.5) / max(fwidth(cMajorCoord), 0.0008);
          float cMajorLine = 1.0 - smoothstep(0.85, 1.85, cMajorDist);

          // Subtle surveyor coordinate graticule
          vec2 gCoord = vTopoXZ / 1.2;
          vec2 gDist = abs(fract(gCoord - 0.5) - 0.5) / max(fwidth(gCoord), vec2(0.0008));
          float gLine = 1.0 - smoothstep(0.55, 1.4, min(gDist.x, gDist.y));

          diffuseColor.rgb = mix(diffuseColor.rgb, uGridColor, gLine * uGridOpacity);
          diffuseColor.rgb = mix(diffuseColor.rgb, uMinorContourColor, cMinorLine * uMinorOpacity);
          diffuseColor.rgb = mix(diffuseColor.rgb, uMajorContourColor, cMajorLine * uMajorOpacity);`,
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
          // Subtle luminous edge on major contour rings in dark theme
          float eMajorCoord = vTopoY / (uContourSpacing * 3.0);
          float eMajorDist = abs(fract(eMajorCoord - 0.5) - 0.5) / max(fwidth(eMajorCoord), 0.0008);
          float eMajorLine = 1.0 - smoothstep(0.8, 1.8, eMajorDist);
          totalEmissiveRadiance += uMajorContourColor * eMajorLine * (1.0 - uIsLight) * 0.24;`,
        );
    };
    material.customProgramCacheKey = () => 'seeingml-topo-mountain-v1';
  }

  private syncShaderUniforms() {
    const t = this.theme;
    this.shaderUniforms.uMinorContourColor.value.copy(t.minorContour);
    this.shaderUniforms.uMajorContourColor.value.copy(t.majorContour);
    this.shaderUniforms.uMinorOpacity.value = t.minorOpacity;
    this.shaderUniforms.uMajorOpacity.value = t.majorOpacity;
    this.shaderUniforms.uGridColor.value.copy(t.gridColor);
    this.shaderUniforms.uGridOpacity.value = t.gridOpacity;
    this.shaderUniforms.uIsLight.value = this.state.isLight ? 1.0 : 0.0;
  }

  private syncTheme(isLight: boolean) {
    this.theme = isLight ? this.lightTheme : this.darkTheme;
    const t = this.theme;

    this.scene.background = new THREE.Color(t.bg);
    if (this.scene.fog instanceof THREE.FogExp2) {
      this.scene.fog.color.setHex(t.fog);
    }

    this.ambientLight.color.setHex(t.ambient);
    this.ambientLight.intensity = t.ambientInt;
    this.sunLight.color.setHex(t.sun);
    this.sunLight.intensity = t.sunInt;
    this.hemiLight.color.setHex(t.hemiSky);
    this.hemiLight.groundColor.setHex(t.hemiGround);
    this.hemiLight.intensity = t.hemiInt;
    this.rimLight.color.setHex(t.rim);
    this.rimLight.intensity = t.rimInt;

    this.plinthMat.color.setHex(t.plinthColor);
    (this.plinthBorderLine.material as THREE.LineBasicMaterial).color.setHex(t.plinthEdge);

    (this.globalRing.material as THREE.MeshBasicMaterial).color.setHex(t.globalBeacon);
    (this.globalPin.material as THREE.MeshBasicMaterial).color.setHex(t.globalBeacon);
    (this.globalGem.material as THREE.MeshStandardMaterial).emissive.setHex(t.globalBeacon);
    (this.decoyRing.material as THREE.MeshBasicMaterial).color.setHex(t.decoyBeacon);
    (this.saddleRing.material as THREE.MeshBasicMaterial).color.setHex(t.saddleBeacon);
    (this.dropMarkerRing.material as THREE.MeshBasicMaterial).color.setHex(t.dropRing);
    (this.hoverRing.material as THREE.MeshBasicMaterial).color.setHex(t.dropRing);

    const compassMat = this.hoverCompass.shaft.material as THREE.MeshStandardMaterial;
    compassMat.color.setHex(t.compassArrow);
    compassMat.emissive.setHex(t.compassArrow);

    const gradMat = this.gradVectorArrow.shaft.material as THREE.MeshStandardMaterial;
    gradMat.color.setHex(t.gradArrow);
    gradMat.emissive.setHex(t.gradArrow);

    for (const opt of ALL_OPTIMIZERS) {
      const hex = isLight ? OPTIMIZER_META[opt].hexLight : OPTIMIZER_META[opt].hexDark;
      const rv = this.racers[opt];
      const oMat = rv.orb.material as THREE.MeshStandardMaterial;
      oMat.color.setHex(hex);
      oMat.emissive.setHex(hex);
      oMat.emissiveIntensity = isLight ? 0.25 : 0.58;
      (rv.halo.material as THREE.MeshBasicMaterial).color.setHex(hex);
      (rv.trailMesh.material as THREE.MeshBasicMaterial).color.setHex(hex);
    }

    this.syncShaderUniforms();
    this.applyTerrainHeightsToGeometry();
  }

  private computeTargetHeights(surfaceId: SurfaceId) {
    const surface = SURFACES[surfaceId];
    const posAttr = this.terrainGeo.getAttribute('position') as THREE.BufferAttribute;
    let maxY = 0.01;
    for (let i = 0; i < posAttr.count; i++) {
      const wx = posAttr.getX(i);
      const wz = posAttr.getZ(i);
      const dx = worldToDomain(wx);
      const dz = worldToDomain(wz);
      const y = surface.meshY(dx, dz);
      this.targetHeights[i] = y;
      if (y > maxY) maxY = y;
    }
    this.targetMaxY = maxY;
  }

  private applyTerrainHeightsToGeometry() {
    const posAttr = this.terrainGeo.getAttribute('position') as THREE.BufferAttribute;
    const colAttr = this.terrainGeo.getAttribute('color') as THREE.BufferAttribute;
    const invMax = 1 / Math.max(0.25, this.currentMaxY);

    for (let i = 0; i < posAttr.count; i++) {
      const y = this.currentHeights[i];
      posAttr.setY(i, y);
      const t = Math.pow(Math.max(0, Math.min(1, y * invMax)), 0.88);
      sampleColorRamp(t, this.theme.stops, this.tempColor);
      colAttr.setXYZ(i, this.tempColor.r, this.tempColor.g, this.tempColor.b);
    }

    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    this.terrainGeo.computeVertexNormals();
    this.updatePlinthSkirts();
  }

  private updatePlinthSkirts() {
    const posAttr = this.terrainGeo.getAttribute('position') as THREE.BufferAttribute;

    // Helper to copy one perimeter edge of the PlaneGeometry into a skirt mesh
    const fillEdge = (skirtIdx: number, getTerrainVertIdx: (i: number) => number) => {
      const mesh = this.skirtMeshes[skirtIdx];
      const attr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < GRID_VERTS; i++) {
        const ti = getTerrainVertIdx(i);
        const x = posAttr.getX(ti);
        const y = posAttr.getY(ti);
        const z = posAttr.getZ(ti);
        attr.setXYZ(i * 2, x, y, z);
        attr.setXYZ(i * 2 + 1, x, PLINTH_BASE_Y, z);
      }
      attr.needsUpdate = true;
      mesh.geometry.computeVertexNormals();
    };

    // North edge (row 0, col 0..SEGMENTS)
    fillEdge(0, (i) => i);
    // South edge (row SEGMENTS, col SEGMENTS..0)
    fillEdge(1, (i) => SEGMENTS * GRID_VERTS + (SEGMENTS - i));
    // West edge (col 0, row SEGMENTS..0)
    fillEdge(2, (i) => (SEGMENTS - i) * GRID_VERTS);
    // East edge (col SEGMENTS, row 0..SEGMENTS)
    fillEdge(3, (i) => i * GRID_VERTS + SEGMENTS);
  }

  /** Bilinearly samples the CURRENT (possibly morphing) terrain mesh height at domain (x, z) */
  private sampleCurrentMeshY(domainX: number, domainZ: number): number {
    const u = ((clampCoord(domainX) - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * SEGMENTS;
    const v = ((clampCoord(domainZ) - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * SEGMENTS;
    const c0 = Math.max(0, Math.min(SEGMENTS - 1, Math.floor(u)));
    const r0 = Math.max(0, Math.min(SEGMENTS - 1, Math.floor(v)));
    const fu = Math.max(0, Math.min(1, u - c0));
    const fv = Math.max(0, Math.min(1, v - r0));

    const h00 = this.currentHeights[r0 * GRID_VERTS + c0];
    const h10 = this.currentHeights[r0 * GRID_VERTS + c0 + 1];
    const h01 = this.currentHeights[(r0 + 1) * GRID_VERTS + c0];
    const h11 = this.currentHeights[(r0 + 1) * GRID_VERTS + c0 + 1];

    const top = h00 + (h10 - h00) * fu;
    const bot = h01 + (h11 - h01) * fu;
    return top + (bot - top) * fv;
  }

  private sampleSurfaceNormal(domainX: number, domainZ: number, out: THREE.Vector3): THREE.Vector3 {
    const eps = 0.06;
    const hL = this.sampleCurrentMeshY(domainX - eps, domainZ);
    const hR = this.sampleCurrentMeshY(domainX + eps, domainZ);
    const hD = this.sampleCurrentMeshY(domainX, domainZ - eps);
    const hU = this.sampleCurrentMeshY(domainX, domainZ + eps);
    const dWorld = domainToWorld(eps) - domainToWorld(-eps);
    return out.set(-(hR - hL) / dWorld, 1, -(hU - hD) / dWorld).normalize();
  }

  private updateRibbonTrail(rv: RacerVisual, points: readonly THREE.Vector3[], halfWidth = 0.052) {
    const count = Math.min(points.length, MAX_TRAIL_POINTS);
    if (count < 2) {
      rv.trailGeo.setDrawRange(0, 0);
      return;
    }

    const pos = rv.trailPositions;
    const tangent = new THREE.Vector3();
    const side = new THREE.Vector3();

    for (let i = 0; i < count; i++) {
      const curr = points[i];
      if (i === 0) {
        tangent.subVectors(points[1], curr);
      } else if (i === count - 1) {
        tangent.subVectors(curr, points[i - 1]);
      } else {
        tangent.subVectors(points[i + 1], points[i - 1]);
      }
      tangent.y = 0;
      if (tangent.lengthSq() < 1e-8) {
        side.set(1, 0, 0);
      } else {
        tangent.normalize();
        side.set(-tangent.z, 0, tangent.x);
      }

      // Slightly taper tail near start, fuller near leading orb
      const taper = 0.72 + 0.38 * (i / Math.max(1, count - 1));
      const w = halfWidth * taper;

      const idx = i * 6;
      pos[idx] = curr.x - side.x * w;
      pos[idx + 1] = curr.y;
      pos[idx + 2] = curr.z - side.z * w;

      pos[idx + 3] = curr.x + side.x * w;
      pos[idx + 4] = curr.y;
      pos[idx + 5] = curr.z + side.z * w;
    }

    const attr = rv.trailGeo.getAttribute('position') as THREE.BufferAttribute;
    attr.needsUpdate = true;
    rv.trailGeo.setDrawRange(0, (count - 1) * 6);
  }

  private syncLandmarksAndRacers() {
    const surface = SURFACES[this.state.surfaceId];

    // 1. Global Minimum Beacon
    const gx = domainToWorld(surface.globalMin[0]);
    const gz = domainToWorld(surface.globalMin[1]);
    const gy = this.sampleCurrentMeshY(surface.globalMin[0], surface.globalMin[1]);
    this.globalRing.position.set(gx, gy + 0.045, gz);
    this.globalPin.position.set(gx, gy + 0.04, gz);
    this.globalGem.position.set(gx, gy + 1.16, gz);

    // 2. Decoy Valley Marker (local-minima only)
    if (surface.decoyMin) {
      const dx = domainToWorld(surface.decoyMin[0]);
      const dz = domainToWorld(surface.decoyMin[1]);
      const dy = this.sampleCurrentMeshY(surface.decoyMin[0], surface.decoyMin[1]);
      this.decoyRing.visible = true;
      this.decoyRing.position.set(dx, dy + 0.05, dz);
    } else {
      this.decoyRing.visible = false;
    }

    // 3. Saddle Point Marker (saddle-pass only)
    if (surface.saddlePoint) {
      const sx = domainToWorld(surface.saddlePoint[0]);
      const sz = domainToWorld(surface.saddlePoint[1]);
      const sy = this.sampleCurrentMeshY(surface.saddlePoint[0], surface.saddlePoint[1]);
      this.saddleRing.visible = true;
      this.saddleRing.position.set(sx, sy + 0.055, sz);
    } else {
      this.saddleRing.visible = false;
    }

    // 4. Drop Start Ring
    const dropW = domainToWorld(this.state.dropX);
    const dropZ = domainToWorld(this.state.dropZ);
    const dropY = this.sampleCurrentMeshY(this.state.dropX, this.state.dropZ);
    const dropNorm = this.sampleSurfaceNormal(this.state.dropX, this.state.dropZ, new THREE.Vector3());
    this.dropMarkerRing.position.set(dropW, dropY + 0.045, dropZ);
    this.dropMarkerRing.quaternion.setFromUnitVectors(this.upVec, dropNorm);

    // 5. Update 4 Optimizer Orbs & Progressive Ribbon Trails
    const { enabledOptimizers, trajectories, playStep, showVectors } = this.state;
    const primaryOpt = enabledOptimizers[0] ?? 'sgd';
    this.gradVectorArrow.group.visible = false;
    this.velVectorArrow.group.visible = false;

    for (const opt of ALL_OPTIMIZERS) {
      const rv = this.racers[opt];
      const enabled = enabledOptimizers.includes(opt);
      const traj = trajectories[opt];

      if (!enabled || !traj || traj.steps.length === 0) {
        rv.orb.visible = false;
        rv.halo.visible = false;
        rv.burstRing.visible = false;
        rv.trailMesh.visible = false;
        continue;
      }

      rv.orb.visible = true;
      rv.halo.visible = true;
      rv.trailMesh.visible = true;

      const maxIdx = traj.steps.length - 1;
      const clampedStep = Math.max(0, Math.min(playStep, maxIdx));
      const baseIdx = Math.floor(clampedStep);
      const frac = clampedStep - baseIdx;
      const sA = traj.steps[baseIdx];
      const sB = traj.steps[Math.min(maxIdx, baseIdx + 1)];

      const curDomX = sA.x + (sB.x - sA.x) * frac;
      const curDomZ = sA.z + (sB.z - sA.z) * frac;
      const curWX = domainToWorld(curDomX);
      const curWZ = domainToWorld(curDomZ);

      const isExplodedNow = sA.exploded;
      const baseMeshY = sA.exploded
        ? this.sampleCurrentMeshY(sA.x, sA.z) + 0.85
        : sB.exploded
          ? this.sampleCurrentMeshY(curDomX, curDomZ) + frac * 0.85
          : this.sampleCurrentMeshY(curDomX, curDomZ);

      // Slight vertical arc on big hops so high-LR overshoots visibly leap across the valley!
      const hopDist = Math.hypot(sB.x - sA.x, sB.z - sA.z);
      const arcLift = hopDist > 0.65 ? Math.sin(frac * Math.PI) * Math.min(0.65, hopDist * 0.16) : 0;

      // Tiny lateral stagger when multiple orbs sit at the exact same spot
      const optIdx = enabledOptimizers.indexOf(opt);
      const spreadLift = optIdx * 0.014;

      rv.orb.position.set(curWX, baseMeshY + 0.18 + arcLift + spreadLift, curWZ);
      rv.halo.position.set(curWX, baseMeshY + 0.055 + spreadLift * 0.5, curWZ);

      if (isExplodedNow) {
        rv.burstRing.visible = true;
        rv.burstRing.position.set(curWX, baseMeshY + 0.09, curWZ);
        const burstScale = 1 + Math.sin(this.elapsed * 7.5) * 0.28;
        rv.burstRing.scale.set(burstScale, 1, burstScale);
      } else {
        rv.burstRing.visible = false;
      }

      // Build smooth trail polyline up to current continuous playStep
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= baseIdx; i++) {
        const st = traj.steps[i];
        const y = st.exploded
          ? st.meshY
          : this.sampleCurrentMeshY(st.x, st.z) + 0.055 + spreadLift;
        pts.push(new THREE.Vector3(domainToWorld(st.x), y, domainToWorld(st.z)));
      }
      if (frac > 0.02 && baseIdx < maxIdx) {
        pts.push(new THREE.Vector3(curWX, baseMeshY + 0.055 + arcLift * 0.45 + spreadLift, curWZ));
      }
      this.updateRibbonTrail(rv, pts, opt === primaryOpt ? 0.056 : 0.044);

      // Optional Live Gradient (-nabla L) & Velocity Vectors on primary active racer
      if (showVectors && opt === primaryOpt && !isExplodedNow) {
        const [gxVal, gzVal] = surface.grad(curDomX, curDomZ);
        const gMag = Math.hypot(gxVal, gzVal);
        const origin = new THREE.Vector3(curWX, baseMeshY + 0.24, curWZ);

        if (gMag > 0.02) {
          // Project downhill gradient onto terrain tangent
          const eps = 0.08;
          const dirX = -gxVal / gMag;
          const dirZ = -gzVal / gMag;
          const nextY = this.sampleCurrentMeshY(curDomX + dirX * eps, curDomZ + dirZ * eps);
          const slopeVec = new THREE.Vector3(
            domainToWorld(curDomX + dirX * eps) - curWX,
            nextY - baseMeshY,
            domainToWorld(curDomZ + dirZ * eps) - curWZ,
          );
          const arrowLen = Math.min(1.85, 0.35 + Math.log1p(gMag) * 0.62);
          orientArrow(this.gradVectorArrow, origin, slopeVec, arrowLen);
        }

        const vx = sA.vx + (sB.vx - sA.vx) * frac;
        const vz = sA.vz + (sB.vz - sA.vz) * frac;
        const vMag = Math.hypot(vx, vz);
        if (vMag > 0.02) {
          const velVec = new THREE.Vector3(
            domainToWorld(vx) - domainToWorld(0),
            0.05,
            domainToWorld(vz) - domainToWorld(0),
          );
          const vLen = Math.min(1.8, 0.3 + vMag * 1.4);
          const hex = this.state.isLight
            ? OPTIMIZER_META[opt].hexLight
            : OPTIMIZER_META[opt].hexDark;
          const vMat = this.velVectorArrow.shaft.material as THREE.MeshStandardMaterial;
          vMat.color.setHex(hex);
          vMat.emissive.setHex(hex);
          orientArrow(this.velVectorArrow, origin, velVec, vLen);
        }
      }
    }
  }

  public updateState(next: MountainSceneState) {
    const themeChanged = next.isLight !== this.state.isLight;
    const surfaceChanged = next.surfaceId !== this.lastSurfaceId;
    this.state = next;

    this.controls.autoRotate = next.autoOrbit && !next.reducedMotion && !next.paused;

    if (surfaceChanged) {
      this.lastSurfaceId = next.surfaceId;
      this.computeTargetHeights(next.surfaceId);
      if (next.reducedMotion) {
        this.currentHeights.set(this.targetHeights);
        this.currentMaxY = this.targetMaxY;
        this.morphDirty = false;
        this.applyTerrainHeightsToGeometry();
      } else {
        this.morphDirty = true;
      }
    }

    if (themeChanged) {
      this.syncTheme(next.isLight);
    }

    this.syncLandmarksAndRacers();
    if (!this.isDestroyed) {
      this.renderer.render(this.scene, this.camera);
      this.emitProjectedLabels();
    }
  }

  public flyToPreset(preset: CameraPresetId) {
    const spec = CAMERA_PRESETS[preset];
    if (this.state.reducedMotion) {
      this.camera.position.set(...spec.pos);
      this.controls.target.set(...spec.target);
      this.controls.update();
      this.tweenActive = false;
      return;
    }
    this.tweenFromPos.copy(this.camera.position);
    this.tweenToPos.set(...spec.pos);
    this.tweenFromTarget.copy(this.controls.target);
    this.tweenToTarget.set(...spec.target);
    this.tweenStart = this.elapsed;
    this.tweenActive = true;
  }

  private projectPoint(x: number, y: number, z: number, width: number, height: number) {
    this.tempVec3.set(x, y, z).project(this.camera);
    const visible = this.tempVec3.z >= -1 && this.tempVec3.z <= 1;
    return {
      x: (this.tempVec3.x * 0.5 + 0.5) * width,
      y: (-this.tempVec3.y * 0.5 + 0.5) * height,
      visible,
    };
  }

  private emitProjectedLabels() {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (width <= 0 || height <= 0) return;

    const surface = SURFACES[this.state.surfaceId];
    const labels: MountainProjectedLabel[] = [];

    // Global minimum beacon label
    const gPt = this.projectPoint(
      this.globalGem.position.x,
      this.globalGem.position.y + 0.36,
      this.globalGem.position.z,
      width,
      height,
    );
    labels.push({
      id: 'global-min',
      text: 'GLOBAL MIN',
      x: gPt.x,
      y: gPt.y,
      visible: gPt.visible,
      tone: 'global',
    });

    // Decoy local minimum badge
    if (surface.decoyMin && this.decoyRing.visible) {
      const dPt = this.projectPoint(
        this.decoyRing.position.x,
        this.decoyRing.position.y + 0.42,
        this.decoyRing.position.z,
        width,
        height,
      );
      labels.push({
        id: 'decoy-min',
        text: 'DECOY TRAP',
        x: dPt.x,
        y: dPt.y,
        visible: dPt.visible,
        tone: 'decoy',
      });
    }

    // Saddle pass badge
    if (surface.saddlePoint && this.saddleRing.visible) {
      const sPt = this.projectPoint(
        this.saddleRing.position.x,
        this.saddleRing.position.y + 0.44,
        this.saddleRing.position.z,
        width,
        height,
      );
      labels.push({
        id: 'saddle-pass',
        text: 'SADDLE PASS',
        x: sPt.x,
        y: sPt.y,
        visible: sPt.visible,
        tone: 'saddle',
      });
    }

    // Exploded "Outside range" floating badges for any diverged active racers
    for (const opt of this.state.enabledOptimizers) {
      const rv = this.racers[opt];
      const traj = this.state.trajectories[opt];
      if (!rv.orb.visible || !traj) continue;
      if (rv.burstRing.visible) {
        const ePt = this.projectPoint(
          rv.orb.position.x,
          rv.orb.position.y + 0.42,
          rv.orb.position.z,
          width,
          height,
        );
        labels.push({
          id: `explode-${opt}`,
          text: `${OPTIMIZER_META[opt].shortName}: Outside range`,
          x: ePt.x,
          y: ePt.y,
          visible: ePt.visible,
          tone: 'explode',
        });
      }
    }

    this.onProjectLabels(labels);
  }

  private performTerrainRaycast(): THREE.Intersection | null {
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hits = this.raycaster.intersectObject(this.terrainMesh, false);
    return hits.length > 0 ? hits[0] : null;
  }

  private updateHoverCompass() {
    if (!this.isPointerInside) {
      this.hoverGroup.visible = false;
      return;
    }

    const hit = this.performTerrainRaycast();
    if (!hit) {
      this.hoverGroup.visible = false;
      this.onHoverChange(null);
      return;
    }

    const domX = worldToDomain(hit.point.x);
    const domZ = worldToDomain(hit.point.z);
    const surface = SURFACES[this.state.surfaceId];
    const loss = surface.loss(domX, domZ);
    const [gx, gz] = surface.grad(domX, domZ);
    const gradMag = Math.hypot(gx, gz);
    const normal = this.sampleSurfaceNormal(domX, domZ, new THREE.Vector3());

    this.hoverGroup.visible = true;
    this.hoverRing.position.set(hit.point.x, hit.point.y + 0.04, hit.point.z);
    this.hoverRing.quaternion.setFromUnitVectors(this.upVec, normal);

    if (gradMag > 0.025) {
      const dirX = -gx / gradMag;
      const dirZ = -gz / gradMag;
      const eps = 0.09;
      const nextY = this.sampleCurrentMeshY(domX + dirX * eps, domZ + dirZ * eps);
      const slopeVec = new THREE.Vector3(
        domainToWorld(domX + dirX * eps) - hit.point.x,
        nextY - hit.point.y,
        domainToWorld(domZ + dirZ * eps) - hit.point.z,
      );
      const arrowLen = Math.min(1.55, 0.34 + Math.log1p(gradMag) * 0.45);
      orientArrow(
        this.hoverCompass,
        new THREE.Vector3(hit.point.x, hit.point.y + 0.08, hit.point.z),
        slopeVec,
        arrowLen,
      );
    } else {
      this.hoverCompass.group.visible = false;
    }

    this.onHoverChange({
      x: Number(domX.toFixed(2)),
      z: Number(domZ.toFixed(2)),
      loss: Number(loss.toFixed(3)),
      gradMag: Number(gradMag.toFixed(2)),
    });
  }

  private handlePointerDown = (e: PointerEvent) => {
    this.pointerDownPos = { x: e.clientX, y: e.clientY };
  };

  private handlePointerUp = (e: PointerEvent) => {
    if (!this.pointerDownPos) return;
    const dist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
    this.pointerDownPos = null;
    if (dist >= 5) return; // Was an OrbitControls drag, not a drop click

    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    const hit = this.performTerrainRaycast();
    if (hit) {
      const domX = Number(worldToDomain(hit.point.x).toFixed(2));
      const domZ = Number(worldToDomain(hit.point.z).toFixed(2));
      this.onDropPoint(domX, domZ);
    }
  };

  private handlePointerMove = (e: PointerEvent) => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.isPointerInside = true;
    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.updateHoverCompass();
  };

  private handlePointerLeave = () => {
    this.isPointerInside = false;
    this.hoverGroup.visible = false;
    this.onHoverChange(null);
  };

  private handleContextLost = (e: Event) => {
    e.preventDefault();
    this.onContextLost();
  };

  private handleVisibility = () => {
    if (document.visibilityState === 'visible') {
      this.clock.getDelta();
    }
  };

  public handleResize() {
    if (this.isDestroyed) return;
    const width = Math.max(260, Math.round(this.container.clientWidth));
    const height = Math.max(260, Math.round(this.container.clientHeight));
    if (width === this.lastWidth && height === this.lastHeight) return;
    this.lastWidth = width;
    this.lastHeight = height;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    this.renderer.render(this.scene, this.camera);
    this.emitProjectedLabels();
  }

  private animate = () => {
    if (this.isDestroyed) return;
    this.animFrameId = requestAnimationFrame(this.animate);
    if (!this.isVisible || document.visibilityState === 'hidden') return;

    const dt = Math.min(0.05, this.clock.getDelta());
    this.elapsed += dt;

    // 1. Smoothly morph sculpted terrain between the 5 loss landscapes
    if (this.morphDirty) {
      const factor = 1 - Math.exp(-dt * 7.8);
      let maxDiff = 0;
      for (let i = 0; i < this.currentHeights.length; i++) {
        const diff = this.targetHeights[i] - this.currentHeights[i];
        const abs = Math.abs(diff);
        if (abs > maxDiff) maxDiff = abs;
        this.currentHeights[i] += diff * factor;
      }
      this.currentMaxY += (this.targetMaxY - this.currentMaxY) * factor;

      if (maxDiff < 0.0025) {
        this.currentHeights.set(this.targetHeights);
        this.currentMaxY = this.targetMaxY;
        this.morphDirty = false;
      }
      this.applyTerrainHeightsToGeometry();
      this.syncLandmarksAndRacers();
    }

    // 2. Smooth camera preset fly-to tween
    if (this.tweenActive) {
      const rawT = Math.min(1, (this.elapsed - this.tweenStart) / this.tweenDuration);
      const ease = rawT < 0.5 ? 4 * rawT * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 3) / 2;
      this.camera.position.lerpVectors(this.tweenFromPos, this.tweenToPos, ease);
      this.controls.target.lerpVectors(this.tweenFromTarget, this.tweenToTarget, ease);
      if (rawT >= 1) this.tweenActive = false;
    }

    // 3. Living landmark pulse & beacon shimmer
    if (!this.state.reducedMotion) {
      this.globalGem.rotation.y += dt * 1.15;
      const pulse = 1 + Math.sin(this.elapsed * 2.8) * 0.14;
      this.globalRing.scale.set(pulse, 1, pulse);
      if (this.decoyRing.visible) {
        const dPulse = 1 + Math.sin(this.elapsed * 2.2 + 1.2) * 0.1;
        this.decoyRing.scale.set(dPulse, 1, dPulse);
      }
      if (this.saddleRing.visible) {
        this.saddleRing.rotation.y = this.elapsed * 0.5;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.emitProjectedLabels();
  };

  public destroy() {
    this.isDestroyed = true;
    cancelAnimationFrame(this.animFrameId);
    if (this.resizeRafId) cancelAnimationFrame(this.resizeRafId);
    this.resizeObserver.disconnect();
    this.intersectionObserver.disconnect();
    document.removeEventListener('visibilitychange', this.handleVisibility);

    const dom = this.renderer.domElement;
    dom.removeEventListener('pointerdown', this.handlePointerDown);
    dom.removeEventListener('pointerup', this.handlePointerUp);
    dom.removeEventListener('pointermove', this.handlePointerMove);
    dom.removeEventListener('pointerleave', this.handlePointerLeave);
    dom.removeEventListener('webglcontextlost', this.handleContextLost);

    this.terrainGeo.dispose();
    this.terrainMat.dispose();
    for (const m of this.skirtMeshes) m.geometry.dispose();
    this.plinthBaseMesh.geometry.dispose();
    this.plinthMat.dispose();
    this.plinthBorderLine.geometry.dispose();
    (this.plinthBorderLine.material as THREE.Material).dispose();

    const disposeMesh = (m: THREE.Mesh) => {
      m.geometry.dispose();
      (m.material as THREE.Material).dispose();
    };
    disposeMesh(this.globalRing);
    disposeMesh(this.globalPin);
    disposeMesh(this.globalGem);
    disposeMesh(this.decoyRing);
    disposeMesh(this.saddleRing);
    disposeMesh(this.dropMarkerRing);
    disposeMesh(this.hoverRing);

    const disposeArrow = (a: ArrowVisual) => {
      a.shaft.geometry.dispose();
      a.head.geometry.dispose();
      (a.shaft.material as THREE.Material).dispose();
    };
    disposeArrow(this.hoverCompass);
    disposeArrow(this.gradVectorArrow);
    disposeArrow(this.velVectorArrow);

    let sharedOrbDisposed = false;
    let sharedHaloDisposed = false;
    let sharedBurstDisposed = false;
    for (const opt of ALL_OPTIMIZERS) {
      const rv = this.racers[opt];
      if (!sharedOrbDisposed) {
        rv.orb.geometry.dispose();
        sharedOrbDisposed = true;
      }
      if (!sharedHaloDisposed) {
        rv.halo.geometry.dispose();
        sharedHaloDisposed = true;
      }
      if (!sharedBurstDisposed) {
        rv.burstRing.geometry.dispose();
        sharedBurstDisposed = true;
      }
      (rv.orb.material as THREE.Material).dispose();
      (rv.halo.material as THREE.Material).dispose();
      (rv.burstRing.material as THREE.Material).dispose();
      rv.trailGeo.dispose();
      (rv.trailMesh.material as THREE.Material).dispose();
    }

    this.controls.dispose();
    this.renderer.dispose();
    if (dom.parentElement === this.container) {
      this.container.removeChild(dom);
    }
  }
}
