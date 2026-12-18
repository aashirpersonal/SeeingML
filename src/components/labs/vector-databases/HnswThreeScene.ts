import * as THREE from 'three';
import { createSceneRenderer } from '../sceneRenderer';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  CLUSTERS,
  type FlatSearchResult,
  type HnswIndex,
  type HnswSearchResult,
  type IvfIndex,
  type IvfSearchResult,
  type PresetQuery,
  type VectorDoc,
} from '@lib/utils/vectorDbEngine';

export type IndexVisualMode = 'hnsw' | 'flat' | 'ivf';

export interface CameraTargetSpec {
  readonly pos: readonly [number, number, number];
  readonly target: readonly [number, number, number];
}

export interface ProjectedLabel {
  readonly id: string;
  readonly text: string;
  readonly subtext?: string;
  readonly x: number;
  readonly y: number;
  readonly visible: boolean;
  readonly tone: 'layer' | 'cluster' | 'query' | 'entry' | 'winner';
  readonly accent?: string;
}

export interface HoverPayload {
  readonly doc: VectorDoc;
  readonly layer: number;
  readonly screenX: number;
  readonly screenY: number;
  readonly degreeOnLayer: number;
}

export interface SceneRenderState {
  readonly mode: IndexVisualMode;
  readonly hnsw: HnswIndex;
  readonly ivf: IvfIndex;
  readonly query: PresetQuery;
  readonly hnswResult: HnswSearchResult;
  readonly flatResult: FlatSearchResult;
  readonly ivfResult: IvfSearchResult;
  /** Current step index into hnswResult.steps (-1 = show architecture/map only, no search path yet) */
  readonly activeStep: number;
  /** How many floors are shown in HNSW mode: 1 = flat L0 map only, 3 = full 3-story HNSW */
  readonly visibleLayers: 1 | 3;
  /** Target floor lift (0 = collapsed on L0, 1 = full stacked 3D heights) */
  readonly targetFloorLift: number;
  /** Optional layer spotlight (0, 1, or 2) that dims non-focused floors during guided walkthrough */
  readonly focusLayer: number | null;
  /** Progress 0..1 for Flat scan wave & active probe lines */
  readonly flatProgress: number;
  /** Progress 0..1 along the currently animating HNSW hop/descent edge */
  readonly stepAnimProgress: number;
  /** Whether to show winner highlights / badges yet */
  readonly showWinners: boolean;
  /** Whether to show entry badge */
  readonly showEntryBadge: boolean;
  readonly showAllEdges: boolean;
  readonly isLight: boolean;
  readonly reducedMotion: boolean;
  readonly paused: boolean;
}

export const LAYER_Y = [-1.45, 1.45, 4.35] as const;
const SLAB_W = 13.6;
const SLAB_D = 12.6;

interface ThemeColors {
  bg: number;
  slabFill: number;
  slabOpacity: number;
  slabBorder: number;
  gridLine: number;
  gridOpacity: number;
  pillarLine: number;
  edgeL0: number;
  edgeL1: number;
  edgeL2: number;
  edgeL0Op: number;
  edgeL1Op: number;
  edgeL2Op: number;
  hopColor: number;
  descendColor: number;
  beamColor: number;
  probeColor: number;
  winnerColor: number;
  checkedColor: number;
  queryColor: number;
  dimNodeColor: number;
  ivfRingProbed: number;
  ivfRingPruned: number;
  flatWaveColor: number;
  orbColor: number;
}

const DARK_PALETTE: ThemeColors = {
  bg: 0x161210,
  slabFill: 0x26201c,
  slabOpacity: 0.24,
  slabBorder: 0x5c5048,
  gridLine: 0x3b332d,
  gridOpacity: 0.45,
  pillarLine: 0x70635a,
  edgeL0: 0x584d45,
  edgeL1: 0x8578c7,
  edgeL2: 0xd9a662,
  edgeL0Op: 0.2,
  edgeL1Op: 0.36,
  edgeL2Op: 0.68,
  hopColor: 0xf7be63,
  descendColor: 0x4ecde0,
  beamColor: 0xd99b4e,
  probeColor: 0x8a7fe0,
  winnerColor: 0x50d998,
  checkedColor: 0xf0c274,
  queryColor: 0xfff3d6,
  dimNodeColor: 0x352f2a,
  ivfRingProbed: 0x4ec4d4,
  ivfRingPruned: 0x4a413b,
  flatWaveColor: 0xe88c54,
  orbColor: 0xfff6dd,
};

const LIGHT_PALETTE: ThemeColors = {
  bg: 0xf3eee7,
  slabFill: 0xe8e0d6,
  slabOpacity: 0.42,
  slabBorder: 0xa6998c,
  gridLine: 0xcfc4b8,
  gridOpacity: 0.6,
  pillarLine: 0x9c8f82,
  edgeL0: 0xb0a498,
  edgeL1: 0x6c5eb8,
  edgeL2: 0xb56d1c,
  edgeL0Op: 0.28,
  edgeL1Op: 0.44,
  edgeL2Op: 0.74,
  hopColor: 0xc96c0c,
  descendColor: 0x0b7d8e,
  beamColor: 0xbd7320,
  probeColor: 0x5d4ec2,
  winnerColor: 0x148255,
  checkedColor: 0xc97b18,
  queryColor: 0x33277a,
  dimNodeColor: 0xc9bfb5,
  ivfRingProbed: 0x0b7d8e,
  ivfRingPruned: 0xbcb1a5,
  flatWaveColor: 0xc2482d,
  orbColor: 0x261c63,
};

interface InstanceSlot {
  docId: number;
  layer: number;
  x: number;
  z: number;
}

function makeRadialDiscTexture(hexColor: string): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const grad = ctx.createRadialGradient(size / 2, size / 2, 4, size / 2, size / 2, size / 2);
    grad.addColorStop(0, hexColor);
    grad.addColorStop(0.55, `${hexColor}44`);
    grad.addColorStop(1, `${hexColor}00`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

export class HnswThreeScene {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;

  private rootGroup = new THREE.Group();
  private slabGroups: THREE.Group[] = [new THREE.Group(), new THREE.Group(), new THREE.Group()];
  private clusterAuraGroup = new THREE.Group();
  private edgeLayerGroups: THREE.Group[] = [new THREE.Group(), new THREE.Group(), new THREE.Group()];
  private pillarGroup = new THREE.Group();
  private beamGroup = new THREE.Group();
  private ivfGroup = new THREE.Group();
  private markerGroup = new THREE.Group();

  private nodeMesh: THREE.InstancedMesh | null = null;
  private instanceSlots: InstanceSlot[] = [];

  private queryMesh: THREE.Mesh;
  private queryRing: THREE.Mesh;
  private queryPlumbLine: THREE.Line;
  private hoverRing: THREE.Mesh;
  private flatWaveRing: THREE.Mesh;
  private travelOrb: THREE.Mesh;
  private travelOrbHalo: THREE.Mesh;

  private beamGeo: THREE.CylinderGeometry;
  private winnerRingGeo: THREE.RingGeometry;
  private disposableTex: THREE.Texture[] = [];

  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2(-99, -99);
  private pointerScreen = { x: 0, y: 0 };
  private hoveredInstanceIdx = -1;
  private isPointerInside = false;

  private currentState: SceneRenderState;
  private palette: ThemeColors;
  private lastGraphKey = '';

  /** Live animated floor lift factor in [0, 1] for smooth L1/L2 rising reveal */
  private currentFloorLift = 0;

  private animFrameId = 0;
  private resizeRafId = 0;
  private lastWidth = 0;
  private lastHeight = 0;
  private isVisible = true;
  private isDestroyed = false;
  private clock = new THREE.Clock();
  private elapsed = 0;

  // Smooth camera tween
  private tweenActive = false;
  private tweenStartTime = 0;
  private tweenDuration = 0.95;
  private tweenFromPos = new THREE.Vector3();
  private tweenToPos = new THREE.Vector3();
  private tweenFromTarget = new THREE.Vector3();
  private tweenToTarget = new THREE.Vector3();

  private resizeObserver: ResizeObserver;
  private intersectionObserver: IntersectionObserver;

  private onHoverChange: (payload: HoverPayload | null) => void;
  private onNodeClick: (doc: VectorDoc) => void;
  private onProjectLabels: (labels: ProjectedLabel[]) => void;
  private onContextLost: () => void;

  private tempMatrix = new THREE.Matrix4();
  private tempColor = new THREE.Color();
  private tempVec3 = new THREE.Vector3();
  private tempQuat = new THREE.Quaternion();
  private upVec = new THREE.Vector3(0, 1, 0);

  constructor(
    container: HTMLElement,
    initialState: SceneRenderState,
    callbacks: {
      onHoverChange: (payload: HoverPayload | null) => void;
      onNodeClick: (doc: VectorDoc) => void;
      onProjectLabels: (labels: ProjectedLabel[]) => void;
      onContextLost: () => void;
    },
  ) {
    this.container = container;
    this.currentState = initialState;
    this.currentFloorLift = initialState.targetFloorLift;
    this.palette = initialState.isLight ? LIGHT_PALETTE : DARK_PALETTE;
    this.onHoverChange = callbacks.onHoverChange;
    this.onNodeClick = callbacks.onNodeClick;
    this.onProjectLabels = callbacks.onProjectLabels;
    this.onContextLost = callbacks.onContextLost;

    const width = Math.max(300, Math.round(container.clientWidth));
    const height = Math.max(300, Math.round(container.clientHeight));
    this.lastWidth = width;
    this.lastHeight = height;

    this.renderer = createSceneRenderer();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.position = 'absolute';
    this.renderer.domElement.style.inset = '0';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.touchAction = 'none';
    this.renderer.domElement.setAttribute('aria-hidden', 'true');

    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(this.palette.bg);
    this.scene.fog = new THREE.FogExp2(this.palette.bg, 0.016);

    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 140);
    // Start framed calmly on the flat Meaning Map if starting in Chapter 1
    if (initialState.visibleLayers === 1) {
      this.camera.position.set(1.2, 12.6, 12.8);
    } else {
      this.camera.position.set(13.2, 10.6, 15.2);
    }

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.minDistance = 6.2;
    this.controls.maxDistance = 32;
    this.controls.maxPolarAngle = Math.PI * 0.485;
    this.controls.target.set(
      0,
      initialState.visibleLayers === 1 ? -1.2 : 1.35,
      0,
    );
    this.controls.update();

    this.controls.addEventListener('start', () => {
      this.tweenActive = false;
    });

    // Three-point warm architectural studio lighting
    const ambient = new THREE.AmbientLight(0xffffff, 0.94);
    this.scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xfff4e6, 0.95);
    keyLight.position.set(10, 18, 12);
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xa99ff0, 0.52);
    rimLight.position.set(-14, 9, -10);
    this.scene.add(rimLight);

    this.scene.add(this.rootGroup);
    this.rootGroup.add(
      ...this.slabGroups,
      this.clusterAuraGroup,
      ...this.edgeLayerGroups,
      this.pillarGroup,
      this.ivfGroup,
      this.beamGroup,
      this.markerGroup,
    );

    this.beamGeo = new THREE.CylinderGeometry(1, 1, 1, 8, 1, false);
    this.winnerRingGeo = new THREE.RingGeometry(0.25, 0.36, 24);
    this.winnerRingGeo.rotateX(-Math.PI / 2);

    // Query beacon octahedron + halo ring + vertical plumb line
    const qGeo = new THREE.OctahedronGeometry(0.28, 0);
    const qMat = new THREE.MeshStandardMaterial({
      color: this.palette.queryColor,
      emissive: this.palette.hopColor,
      emissiveIntensity: 0.5,
      roughness: 0.2,
      metalness: 0.15,
    });
    this.queryMesh = new THREE.Mesh(qGeo, qMat);

    const qRingGeo = new THREE.RingGeometry(0.4, 0.54, 32);
    qRingGeo.rotateX(-Math.PI / 2);
    const qRingMat = new THREE.MeshBasicMaterial({
      color: this.palette.hopColor,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
    });
    this.queryRing = new THREE.Mesh(qRingGeo, qRingMat);

    const plumbGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, LAYER_Y[0] - 0.1, 0),
      new THREE.Vector3(0, LAYER_Y[2] + 0.6, 0),
    ]);
    const plumbMat = new THREE.LineDashedMaterial({
      color: this.palette.hopColor,
      dashSize: 0.22,
      gapSize: 0.16,
      transparent: true,
      opacity: 0.72,
    });
    this.queryPlumbLine = new THREE.Line(plumbGeo, plumbMat);
    this.queryPlumbLine.computeLineDistances();

    // Animated traveling search orb + glow ring
    const orbGeo = new THREE.SphereGeometry(0.22, 18, 14);
    const orbMat = new THREE.MeshStandardMaterial({
      color: this.palette.orbColor,
      emissive: this.palette.hopColor,
      emissiveIntensity: 0.85,
      roughness: 0.15,
    });
    this.travelOrb = new THREE.Mesh(orbGeo, orbMat);
    this.travelOrb.visible = false;

    const orbHaloGeo = new THREE.RingGeometry(0.3, 0.46, 28);
    orbHaloGeo.rotateX(-Math.PI / 2);
    const orbHaloMat = new THREE.MeshBasicMaterial({
      color: this.palette.hopColor,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
    });
    this.travelOrbHalo = new THREE.Mesh(orbHaloGeo, orbHaloMat);
    this.travelOrbHalo.visible = false;

    // Hover ring
    const hoverGeo = new THREE.RingGeometry(0.26, 0.36, 28);
    hoverGeo.rotateX(-Math.PI / 2);
    const hoverMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
    });
    this.hoverRing = new THREE.Mesh(hoverGeo, hoverMat);
    this.hoverRing.visible = false;

    // Brute-force radial scan wave ring
    const waveGeo = new THREE.RingGeometry(0.92, 1.0, 64);
    waveGeo.rotateX(-Math.PI / 2);
    const waveMat = new THREE.MeshBasicMaterial({
      color: this.palette.flatWaveColor,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.75,
      depthWrite: false,
    });
    this.flatWaveRing = new THREE.Mesh(waveGeo, waveMat);
    this.flatWaveRing.visible = false;

    this.markerGroup.add(
      this.queryMesh,
      this.queryRing,
      this.queryPlumbLine,
      this.travelOrb,
      this.travelOrbHalo,
      this.hoverRing,
      this.flatWaveRing,
    );

    this.buildArchitecturalSlabs();
    this.buildClusterAuras();
    this.rebuildGraphGeometry(initialState);
    this.applyDynamicState(initialState);

    const dom = this.renderer.domElement;
    dom.addEventListener('pointermove', this.handlePointerMove);
    dom.addEventListener('pointerleave', this.handlePointerLeave);
    dom.addEventListener('click', this.handleClick);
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
        this.isVisible = entries[entries.length - 1]?.isIntersecting ?? true;
      },
      { threshold: 0.02 },
    );
    this.intersectionObserver.observe(container);

    document.addEventListener('visibilitychange', this.handleVisibility);

    this.animate();
  }

  /** Effective Y coordinate for layer l given currentFloorLift animation [0..1] */
  private getLayerY(layer: number): number {
    if (layer === 0) return LAYER_Y[0];
    return LAYER_Y[0] + (LAYER_Y[layer] - LAYER_Y[0]) * this.currentFloorLift;
  }

  private clearGroup(group: THREE.Group) {
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      if ('geometry' in child && child.geometry instanceof THREE.BufferGeometry) {
        if (child.geometry !== this.beamGeo && child.geometry !== this.winnerRingGeo) {
          child.geometry.dispose();
        }
      }
      if ('material' in child && child.material) {
        const mats = Array.isArray(child.material) ? child.material : [child.material];
        for (const m of mats) {
          if (m instanceof THREE.Material) m.dispose();
        }
      }
    }
  }

  private buildArchitecturalSlabs() {
    const p = this.palette;
    const hw = SLAB_W / 2;
    const hd = SLAB_D / 2;

    for (let l = 0; l < 3; l++) {
      const grp = this.slabGroups[l];
      this.clearGroup(grp);

      const slabGeo = new THREE.PlaneGeometry(SLAB_W, SLAB_D);
      slabGeo.rotateX(-Math.PI / 2);
      const slabMat = new THREE.MeshBasicMaterial({
        color: p.slabFill,
        transparent: true,
        opacity: l === 0 ? p.slabOpacity * 1.15 : p.slabOpacity * 0.88,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const slab = new THREE.Mesh(slabGeo, slabMat);
      slab.position.y = -0.04;
      slab.userData.baseOpacity = slabMat.opacity;
      grp.add(slab);

      const borderPts = [
        new THREE.Vector3(-hw, -0.03, -hd),
        new THREE.Vector3(hw, -0.03, -hd),
        new THREE.Vector3(hw, -0.03, hd),
        new THREE.Vector3(-hw, -0.03, hd),
      ];
      const borderGeo = new THREE.BufferGeometry().setFromPoints(borderPts);
      const borderMat = new THREE.LineBasicMaterial({
        color: l === 2 ? p.edgeL2 : l === 1 ? p.edgeL1 : p.slabBorder,
        transparent: true,
        opacity: l === 0 ? 0.65 : 0.78,
      });
      const border = new THREE.LineLoop(borderGeo, borderMat);
      border.userData.baseOpacity = borderMat.opacity;
      grp.add(border);

      const gridVerts: number[] = [];
      const divisions = 8;
      for (let i = 1; i < divisions; i++) {
        const tx = -hw + (SLAB_W * i) / divisions;
        gridVerts.push(tx, -0.035, -hd, tx, -0.035, hd);
        const tz = -hd + (SLAB_D * i) / divisions;
        gridVerts.push(-hw, -0.035, tz, hw, -0.035, tz);
      }
      const gridGeo = new THREE.BufferGeometry();
      gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(gridVerts, 3));
      const gridMat = new THREE.LineBasicMaterial({
        color: p.gridLine,
        transparent: true,
        opacity: l === 0 ? p.gridOpacity : p.gridOpacity * 0.55,
      });
      const grid = new THREE.LineSegments(gridGeo, gridMat);
      grid.userData.baseOpacity = gridMat.opacity;
      grp.add(grid);

      grp.position.y = this.getLayerY(l);
    }
  }

  private buildClusterAuras() {
    this.clearGroup(this.clusterAuraGroup);
    for (const tex of this.disposableTex) tex.dispose();
    this.disposableTex = [];

    for (const c of CLUSTERS) {
      const hex = this.currentState.isLight ? c.lightColor : c.darkColor;
      const tex = makeRadialDiscTexture(hex);
      this.disposableTex.push(tex);
      const discGeo = new THREE.PlaneGeometry(4.5, 4.5);
      discGeo.rotateX(-Math.PI / 2);
      const discMat = new THREE.MeshBasicMaterial({
        map: tex,
        transparent: true,
        opacity: this.currentState.isLight ? 0.24 : 0.28,
        depthWrite: false,
      });
      const disc = new THREE.Mesh(discGeo, discMat);
      disc.position.set(c.center[0], LAYER_Y[0] - 0.025, c.center[1]);
      this.clusterAuraGroup.add(disc);
    }
  }

  private rebuildGraphGeometry(state: SceneRenderState) {
    const { hnsw, isLight } = state;
    const graphKey = `${hnsw.docs.length}-${hnsw.params.M}-${hnsw.params.efConstruction}-${isLight}`;
    if (graphKey === this.lastGraphKey) return;
    this.lastGraphKey = graphKey;

    if (this.nodeMesh) {
      this.rootGroup.remove(this.nodeMesh);
      this.nodeMesh.geometry.dispose();
      (this.nodeMesh.material as THREE.Material).dispose();
      this.nodeMesh = null;
    }

    this.instanceSlots = [];
    for (let l = 0; l < 3; l++) {
      for (const docId of hnsw.layerNodes[l]) {
        const doc = hnsw.docs[docId];
        this.instanceSlots.push({
          docId,
          layer: l,
          x: doc.x,
          z: doc.z,
        });
      }
    }

    const sphereGeo = new THREE.SphereGeometry(0.15, 16, 12);
    const sphereMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.32,
      metalness: 0.08,
    });
    this.nodeMesh = new THREE.InstancedMesh(sphereGeo, sphereMat, this.instanceSlots.length);
    this.nodeMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.rootGroup.add(this.nodeMesh);

    const p = this.palette;
    const layerEdgeColors = [p.edgeL0, p.edgeL1, p.edgeL2];
    const layerEdgeOps = [p.edgeL0Op, p.edgeL1Op, p.edgeL2Op];

    for (let l = 0; l < 3; l++) {
      this.clearGroup(this.edgeLayerGroups[l]);
      const verts: number[] = [];
      const seen = new Set<string>();
      for (const docId of hnsw.layerNodes[l]) {
        const a = hnsw.docs[docId];
        for (const nbrId of hnsw.neighbors[l][docId]) {
          const edgeId = docId < nbrId ? `${docId}-${nbrId}` : `${nbrId}-${docId}`;
          if (seen.has(edgeId)) continue;
          seen.add(edgeId);
          const b = hnsw.docs[nbrId];
          verts.push(a.x, 0.14, a.z, b.x, 0.14, b.z);
        }
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
      const mat = new THREE.LineBasicMaterial({
        color: layerEdgeColors[l],
        transparent: true,
        opacity: layerEdgeOps[l],
        depthWrite: false,
      });
      const lines = new THREE.LineSegments(geo, mat);
      lines.userData.baseOpacity = layerEdgeOps[l];
      this.edgeLayerGroups[l].add(lines);
      this.edgeLayerGroups[l].position.y = this.getLayerY(l);
    }

    this.rebuildVerticalPillars(hnsw);
  }

  private rebuildVerticalPillars(hnsw: HnswIndex) {
    this.clearGroup(this.pillarGroup);
    const pillarVerts: number[] = [];
    for (let i = 0; i < hnsw.docs.length; i++) {
      const topL = hnsw.nodeLayers[i];
      if (topL >= 1) {
        const d = hnsw.docs[i];
        pillarVerts.push(
          d.x,
          this.getLayerY(0) + 0.14,
          d.z,
          d.x,
          this.getLayerY(topL) + 0.14,
          d.z,
        );
      }
    }
    const pillarGeo = new THREE.BufferGeometry();
    pillarGeo.setAttribute('position', new THREE.Float32BufferAttribute(pillarVerts, 3));
    const pillarMat = new THREE.LineBasicMaterial({
      color: this.palette.pillarLine,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });
    this.pillarGroup.add(new THREE.LineSegments(pillarGeo, pillarMat));
  }

  private addCylinderBeam(
    from: THREE.Vector3,
    to: THREE.Vector3,
    radius: number,
    colorHex: number,
    opacity = 0.95,
  ) {
    const dir = new THREE.Vector3().subVectors(to, from);
    const len = dir.length();
    if (len < 0.001) return;

    const mat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: opacity < 1,
      opacity,
    });
    const mesh = new THREE.Mesh(this.beamGeo, mat);
    mesh.position.copy(from).addScaledVector(dir, 0.5);
    this.tempQuat.setFromUnitVectors(this.upVec, dir.normalize());
    mesh.quaternion.copy(this.tempQuat);
    mesh.scale.set(radius, len, radius);
    this.beamGroup.add(mesh);
  }

  private applyDynamicState(state: SceneRenderState) {
    const {
      mode,
      hnsw,
      ivf,
      query,
      hnswResult,
      flatResult,
      ivfResult,
      activeStep,
      visibleLayers,
      focusLayer,
      flatProgress,
      stepAnimProgress,
      showWinners,
      showAllEdges,
      isLight,
    } = state;
    const p = this.palette;
    const showUpper = mode === 'hnsw' && visibleLayers === 3;

    // Position and spotlight architectural slabs & graph edges
    for (let l = 0; l < 3; l++) {
      const y = this.getLayerY(l);
      const isLayerVisible = l === 0 || (showUpper && this.currentFloorLift > 0.02);
      const isDimmedByFocus = focusLayer !== null && focusLayer !== l;
      const dimFactor = isDimmedByFocus ? 0.28 : 1.0;

      this.slabGroups[l].visible = isLayerVisible;
      this.slabGroups[l].position.y = y;
      this.slabGroups[l].children.forEach((child) => {
        if ('material' in child && child.material instanceof THREE.Material) {
          const baseOp = (child.userData.baseOpacity as number) ?? 0.5;
          (child.material as THREE.MeshBasicMaterial).opacity =
            baseOp * dimFactor * (l === 0 ? 1 : Math.min(1, this.currentFloorLift * 1.4));
        }
      });

      const showLayerEdge =
        mode === 'hnsw' &&
        isLayerVisible &&
        (l > 0 || (showAllEdges && visibleLayers === 3));
      this.edgeLayerGroups[l].visible = showLayerEdge;
      this.edgeLayerGroups[l].position.y = y;
      this.edgeLayerGroups[l].children.forEach((child) => {
        if ('material' in child && child.material instanceof THREE.Material) {
          const baseOp = (child.userData.baseOpacity as number) ?? 0.3;
          (child.material as THREE.LineBasicMaterial).opacity = baseOp * dimFactor;
        }
      });
    }

    this.pillarGroup.visible = showUpper && this.currentFloorLift > 0.1;

    // Position Query Beacon cleanly
    const currentStepObj =
      activeStep >= 0
        ? hnswResult.steps[Math.min(activeStep, hnswResult.steps.length - 1)]
        : null;
    const queryLayer =
      mode === 'hnsw' && showUpper && focusLayer !== null
        ? focusLayer
        : mode === 'hnsw' && showUpper && currentStepObj
          ? currentStepObj.layer
          : 0;
    const queryY = this.getLayerY(queryLayer) + 0.56;
    this.queryMesh.position.set(query.x, queryY, query.z);
    this.queryRing.position.set(query.x, LAYER_Y[0] + 0.04, query.z);
    this.queryPlumbLine.position.set(query.x, 0, query.z);
    this.queryPlumbLine.visible = showUpper && this.currentFloorLift > 0.25;

    const qMat = this.queryMesh.material as THREE.MeshStandardMaterial;
    qMat.color.setHex(p.queryColor);
    qMat.emissive.setHex(p.hopColor);
    (this.queryRing.material as THREE.MeshBasicMaterial).color.setHex(p.hopColor);
    (this.queryPlumbLine.material as THREE.LineDashedMaterial).color.setHex(p.hopColor);

    this.clearGroup(this.beamGroup);
    this.clearGroup(this.ivfGroup);
    this.travelOrb.visible = false;
    this.travelOrbHalo.visible = false;

    const activeEvaluated = new Set<number>();
    const activeProbeCandidates = new Set<number>();
    const activePathNodes = new Set<string>();
    const winnerIds = new Set<number>();

    if (mode === 'hnsw' && activeStep >= 0) {
      const clampedStep = Math.max(0, Math.min(activeStep, hnswResult.steps.length - 1));
      const latestStep = hnswResult.steps[clampedStep];

      for (let s = 0; s <= clampedStep; s++) {
        const st = hnswResult.steps[s];
        activePathNodes.add(`${st.layer}:${st.nodeId}`);
        for (const evId of st.evaluatedIds) activeEvaluated.add(evId);
      }

      // Highlight candidate probes evaluated at the current active step
      if (latestStep && clampedStep < hnswResult.steps.length - 1) {
        for (const evId of latestStep.evaluatedIds) {
          activeProbeCandidates.add(evId);
        }
      }

      if (showWinners && clampedStep >= hnswResult.steps.length - 1) {
        for (const m of hnswResult.matches) winnerIds.add(m.docId);
      }

      // Draw traversed beams, animating the newest edge smoothly via stepAnimProgress
      for (const edge of hnswResult.pathEdges) {
        if (edge.stepIndex > clampedStep) continue;
        const aDoc = hnsw.docs[edge.fromId];
        const bDoc = hnsw.docs[edge.toId];
        const fromV = new THREE.Vector3(aDoc.x, this.getLayerY(edge.fromLayer) + 0.14, aDoc.z);
        const fullToV = new THREE.Vector3(bDoc.x, this.getLayerY(edge.toLayer) + 0.14, bDoc.z);

        const isLatestEdge = edge.stepIndex === clampedStep && stepAnimProgress < 0.999;
        const toV = isLatestEdge
          ? new THREE.Vector3().lerpVectors(fromV, fullToV, stepAnimProgress)
          : fullToV;

        const isDimEdge =
          focusLayer !== null &&
          edge.fromLayer !== focusLayer &&
          edge.toLayer !== focusLayer;
        const edgeOpacityScale = isDimEdge ? 0.32 : 1.0;

        if (edge.kind === 'descend') {
          this.addCylinderBeam(fromV, toV, 0.062, p.descendColor, 0.96 * edgeOpacityScale);
        } else if (edge.kind === 'hop') {
          this.addCylinderBeam(fromV, toV, 0.058, p.hopColor, 0.98 * edgeOpacityScale);
        } else {
          this.addCylinderBeam(fromV, toV, 0.028, p.beamColor, 0.78 * edgeOpacityScale);
        }

        // Move luminous Search Orb along the active hop or elevator drop!
        if (edge.stepIndex === clampedStep && (edge.kind === 'hop' || edge.kind === 'descend')) {
          this.travelOrb.visible = true;
          this.travelOrb.position.copy(toV);
          const orbMat = this.travelOrb.material as THREE.MeshStandardMaterial;
          orbMat.emissive.setHex(edge.kind === 'descend' ? p.descendColor : p.hopColor);

          this.travelOrbHalo.visible = true;
          this.travelOrbHalo.position.set(toV.x, toV.y - 0.06, toV.z);
          (this.travelOrbHalo.material as THREE.MeshBasicMaterial).color.setHex(
            edge.kind === 'descend' ? p.descendColor : p.hopColor,
          );
        }
      }

      // Draw faint lilac probe rays from active node to its evaluated neighbors on the current step!
      if (latestStep && latestStep.fromNodeId !== null && clampedStep < hnswResult.steps.length - 1) {
        const srcDoc = hnsw.docs[latestStep.fromNodeId];
        const srcV = new THREE.Vector3(srcDoc.x, this.getLayerY(latestStep.layer) + 0.14, srcDoc.z);
        for (const candId of latestStep.evaluatedIds) {
          if (candId === latestStep.nodeId) continue;
          const cDoc = hnsw.docs[candId];
          const cV = new THREE.Vector3(cDoc.x, this.getLayerY(latestStep.layer) + 0.14, cDoc.z);
          this.addCylinderBeam(srcV, cV, 0.016, p.probeColor, 0.45);
        }
      }

      // If sitting on the Entry step (step 0) or beam expand step, anchor the orb cleanly on the active node
      if (!this.travelOrb.visible && latestStep && clampedStep < hnswResult.steps.length - 1) {
        const nDoc = hnsw.docs[latestStep.nodeId];
        const pos = new THREE.Vector3(nDoc.x, this.getLayerY(latestStep.layer) + 0.14, nDoc.z);
        this.travelOrb.visible = true;
        this.travelOrb.position.copy(pos);
        (this.travelOrb.material as THREE.MeshStandardMaterial).emissive.setHex(p.hopColor);
        this.travelOrbHalo.visible = true;
        this.travelOrbHalo.position.set(pos.x, pos.y - 0.06, pos.z);
        (this.travelOrbHalo.material as THREE.MeshBasicMaterial).color.setHex(p.hopColor);
      }

      if (showWinners && clampedStep >= hnswResult.steps.length - 1) {
        const qPos = new THREE.Vector3(query.x, LAYER_Y[0] + 0.48, query.z);
        for (const m of hnswResult.matches) {
          const d = hnsw.docs[m.docId];
          const dPos = new THREE.Vector3(d.x, LAYER_Y[0] + 0.14, d.z);
          this.addCylinderBeam(qPos, dPos, 0.036, p.winnerColor, 0.86);

          const ringMat = new THREE.MeshBasicMaterial({
            color: p.winnerColor,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.92,
            depthWrite: false,
          });
          const ring = new THREE.Mesh(this.winnerRingGeo, ringMat);
          ring.position.set(d.x, LAYER_Y[0] + 0.04, d.z);
          this.beamGroup.add(ring);
        }
      }
      this.flatWaveRing.visible = false;
    } else if (mode === 'flat') {
      const maxRadius = 12.6;
      const waveR = Math.max(0.4, flatProgress * maxRadius);
      this.flatWaveRing.visible = flatProgress < 0.99;
      this.flatWaveRing.position.set(query.x, LAYER_Y[0] + 0.05, query.z);
      this.flatWaveRing.scale.set(waveR, 1, waveR);
      (this.flatWaveRing.material as THREE.MeshBasicMaterial).color.setHex(p.flatWaveColor);

      const qPos = new THREE.Vector3(query.x, LAYER_Y[0] + 0.48, query.z);

      // Draw live sweeping probe rays to articles currently crossing the scan wavefront!
      if (flatProgress < 0.98) {
        let raysDrawn = 0;
        for (const d of hnsw.docs) {
          const dist2d = Math.hypot(d.x - query.x, d.z - query.z);
          if (Math.abs(dist2d - waveR) < 1.15 && raysDrawn < 14) {
            this.addCylinderBeam(
              qPos,
              new THREE.Vector3(d.x, LAYER_Y[0] + 0.14, d.z),
              0.017,
              p.flatWaveColor,
              0.55,
            );
            raysDrawn++;
          }
        }
      }

      for (const m of flatResult.matches) {
        winnerIds.add(m.docId);
        if (flatProgress >= 0.88) {
          const d = hnsw.docs[m.docId];
          this.addCylinderBeam(
            qPos,
            new THREE.Vector3(d.x, LAYER_Y[0] + 0.14, d.z),
            0.036,
            p.winnerColor,
            0.88,
          );
        }
      }
    } else if (mode === 'ivf') {
      this.flatWaveRing.visible = false;
      const probedSet = new Set(ivfResult.probedCentroidIds);
      const qPos = new THREE.Vector3(query.x, LAYER_Y[0] + 0.48, query.z);

      for (const m of ivfResult.matches) winnerIds.add(m.docId);

      for (const cent of ivf.centroids) {
        const isProbed = probedSet.has(cent.id);

        let maxR = 1.1;
        for (const docId of cent.docIds) {
          const d = hnsw.docs[docId];
          const dist2d = Math.hypot(d.x - cent.x, d.z - cent.z);
          if (dist2d > maxR) maxR = dist2d;
        }
        maxR = Math.min(2.6, maxR + 0.24);

        const cellGeo = new THREE.RingGeometry(maxR - 0.065, maxR, 42);
        cellGeo.rotateX(-Math.PI / 2);
        const cellMat = new THREE.MeshBasicMaterial({
          color: isProbed ? p.ivfRingProbed : p.ivfRingPruned,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: isProbed ? 0.84 : 0.24,
          depthWrite: false,
        });
        const cellMesh = new THREE.Mesh(cellGeo, cellMat);
        cellMesh.position.set(cent.x, LAYER_Y[0] + 0.03, cent.z);
        this.ivfGroup.add(cellMesh);

        const cGeo = new THREE.OctahedronGeometry(isProbed ? 0.24 : 0.14, 0);
        const cMat = new THREE.MeshStandardMaterial({
          color: isProbed ? p.ivfRingProbed : p.ivfRingPruned,
          emissive: isProbed ? p.ivfRingProbed : 0x000000,
          emissiveIntensity: isProbed ? 0.45 : 0,
          roughness: 0.25,
        });
        const cMesh = new THREE.Mesh(cGeo, cMat);
        cMesh.position.set(cent.x, LAYER_Y[0] + 0.52, cent.z);
        this.ivfGroup.add(cMesh);

        if (isProbed) {
          this.addCylinderBeam(
            qPos,
            new THREE.Vector3(cent.x, LAYER_Y[0] + 0.52, cent.z),
            0.034,
            p.ivfRingProbed,
            0.84,
          );
        }
      }

      for (const m of ivfResult.matches) {
        const d = hnsw.docs[m.docId];
        this.addCylinderBeam(
          qPos,
          new THREE.Vector3(d.x, LAYER_Y[0] + 0.14, d.z),
          0.034,
          p.winnerColor,
          0.88,
        );
      }
    } else {
      this.flatWaveRing.visible = false;
    }

    // Update all instanced node positions, scales & colors
    if (!this.nodeMesh) return;
    const probedIvfDocs = new Set(ivfResult.scannedDocIds);
    const boundaryMissSet = new Set(ivfResult.boundaryMissIds);

    for (let i = 0; i < this.instanceSlots.length; i++) {
      const slot = this.instanceSlots[i];
      const doc = hnsw.docs[slot.docId];
      const cMeta = CLUSTERS[doc.clusterId];
      const baseHex = isLight ? cMeta.lightColor : cMeta.darkColor;

      if ((!showUpper || this.currentFloorLift <= 0.02) && slot.layer > 0) {
        this.tempMatrix.makeScale(0, 0, 0);
        this.nodeMesh.setMatrixAt(i, this.tempMatrix);
        continue;
      }

      const isDimmedLayer = mode === 'hnsw' && focusLayer !== null && focusLayer !== slot.layer;
      let scale = slot.layer === 2 ? 1.28 : slot.layer === 1 ? 0.98 : 0.82;
      this.tempColor.set(baseHex);

      if (mode === 'hnsw') {
        const onPath = activePathNodes.has(`${slot.layer}:${slot.docId}`);
        const isWinner = slot.layer === 0 && winnerIds.has(slot.docId);
        const isChecked = activeEvaluated.has(slot.docId);
        const isProbe = activeProbeCandidates.has(slot.docId);
        const isEntry =
          state.showEntryBadge &&
          slot.layer === hnsw.topLayer &&
          slot.docId === hnsw.entryPointId;

        if (isWinner) {
          scale = 1.68;
          this.tempColor.setHex(p.winnerColor);
        } else if (onPath) {
          scale = slot.layer === 2 ? 1.62 : 1.48;
          this.tempColor.setHex(p.hopColor);
        } else if (isProbe && (focusLayer === null || focusLayer === slot.layer)) {
          scale = 1.24;
          this.tempColor.setHex(p.probeColor);
        } else if (isEntry) {
          scale = 1.52;
          this.tempColor.setHex(p.hopColor);
        } else if (isChecked && slot.layer === 0 && activeStep >= 0) {
          scale = 1.04;
          this.tempColor.lerp(new THREE.Color(p.checkedColor), 0.55);
        }

        if (isDimmedLayer && !onPath && !isWinner) {
          scale *= 0.65;
          this.tempColor.lerp(new THREE.Color(p.dimNodeColor), 0.7);
        }
      } else if (mode === 'flat') {
        const dist2d = Math.hypot(doc.x - query.x, doc.z - query.z);
        const scanned = dist2d <= flatProgress * 12.6;
        if (winnerIds.has(slot.docId) && flatProgress >= 0.88) {
          scale = 1.66;
          this.tempColor.setHex(p.winnerColor);
        } else if (scanned) {
          scale = 1.04;
          this.tempColor.lerp(new THREE.Color(p.flatWaveColor), 0.58);
        } else {
          scale = 0.68;
          this.tempColor.lerp(new THREE.Color(p.dimNodeColor), 0.52);
        }
      } else if (mode === 'ivf') {
        if (winnerIds.has(slot.docId)) {
          scale = 1.62;
          this.tempColor.setHex(p.winnerColor);
        } else if (boundaryMissSet.has(slot.docId)) {
          scale = 1.55;
          this.tempColor.setHex(0xe04f4a);
        } else if (probedIvfDocs.has(slot.docId)) {
          scale = 1.08;
        } else {
          scale = 0.52;
          this.tempColor.lerp(new THREE.Color(p.dimNodeColor), 0.75);
        }
      }

      if (i === this.hoveredInstanceIdx) {
        scale *= 1.38;
      }

      const nodeY = this.getLayerY(slot.layer) + 0.14;
      this.tempMatrix.makeTranslation(slot.x, nodeY, slot.z);
      this.tempMatrix.scale(this.tempVec3.set(scale, scale, scale));
      this.nodeMesh.setMatrixAt(i, this.tempMatrix);
      this.nodeMesh.setColorAt(i, this.tempColor);
    }

    this.nodeMesh.instanceMatrix.needsUpdate = true;
    if (this.nodeMesh.instanceColor) {
      this.nodeMesh.instanceColor.needsUpdate = true;
    }
  }

  public updateState(next: SceneRenderState) {
    const themeChanged = next.isLight !== this.currentState.isLight;
    this.currentState = next;

    if (next.reducedMotion) {
      this.currentFloorLift = next.targetFloorLift;
    }

    if (themeChanged) {
      this.palette = next.isLight ? LIGHT_PALETTE : DARK_PALETTE;
      this.scene.background = new THREE.Color(this.palette.bg);
      this.scene.fog = new THREE.FogExp2(this.palette.bg, 0.016);
      this.buildArchitecturalSlabs();
      this.buildClusterAuras();
    }

    this.rebuildGraphGeometry(next);
    this.applyDynamicState(next);
  }

  public flyToCamera(spec: CameraTargetSpec) {
    if (this.currentState.reducedMotion) {
      this.tweenActive = false;
      this.camera.position.set(spec.pos[0], spec.pos[1], spec.pos[2]);
      this.controls.target.set(spec.target[0], spec.target[1], spec.target[2]);
      this.controls.update();
      return;
    }
    this.tweenFromPos.copy(this.camera.position);
    this.tweenToPos.set(spec.pos[0], spec.pos[1], spec.pos[2]);
    this.tweenFromTarget.copy(this.controls.target);
    this.tweenToTarget.set(spec.target[0], spec.target[1], spec.target[2]);
    this.tweenStartTime = this.elapsed;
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

    const {
      mode,
      hnsw,
      query,
      hnswResult,
      flatResult,
      ivfResult,
      activeStep,
      visibleLayers,
      showWinners,
      showEntryBadge,
      isLight,
    } = this.currentState;
    const labels: ProjectedLabel[] = [];

    // Floor elevation labels
    if (mode === 'hnsw' && visibleLayers === 3 && this.currentFloorLift > 0.35) {
      const layerSpecs = [
        { id: 'layer-2', text: 'FLOOR 2 · EXPRESS', y: this.getLayerY(2) },
        { id: 'layer-1', text: 'FLOOR 1 · HIGHWAYS', y: this.getLayerY(1) },
        { id: 'layer-0', text: 'FLOOR 0 · STREETS', y: this.getLayerY(0) },
      ];
      for (const ls of layerSpecs) {
        const pt = this.projectPoint(-SLAB_W / 2 - 0.15, ls.y + 0.08, SLAB_D / 2, width, height);
        labels.push({
          id: ls.id,
          text: ls.text,
          x: pt.x,
          y: pt.y,
          visible: pt.visible,
          tone: 'layer',
        });
      }
    } else {
      const pt = this.projectPoint(-SLAB_W / 2 - 0.15, LAYER_Y[0] + 0.08, SLAB_D / 2, width, height);
      labels.push({
        id: 'layer-0',
        text:
          mode === 'flat'
            ? 'FLAT SCAN'
            : mode === 'ivf'
              ? 'IVF ZONES'
              : 'MEANING MAP',
        x: pt.x,
        y: pt.y,
        visible: pt.visible,
        tone: 'layer',
      });
    }

    // 6 Semantic cluster territory labels around Layer 0
    for (const c of CLUSTERS) {
      const pt = this.projectPoint(c.center[0], LAYER_Y[0] - 0.15, c.center[1] + 2.05, width, height);
      labels.push({
        id: `cluster-${c.key}`,
        text: c.shortName,
        x: pt.x,
        y: pt.y,
        visible: pt.visible,
        tone: 'cluster',
        accent: isLight ? c.lightColor : c.darkColor,
      });
    }

    // Query beacon label
    const qPt = this.projectPoint(
      this.queryMesh.position.x,
      this.queryMesh.position.y + 0.56,
      this.queryMesh.position.z,
      width,
      height,
    );
    labels.push({
      id: 'query-badge',
      text: 'YOUR QUESTION',
      x: qPt.x,
      y: qPt.y,
      visible: qPt.visible,
      tone: 'query',
    });

    // Entry point badge on Floor 2 in HNSW mode
    if (mode === 'hnsw' && visibleLayers === 3 && showEntryBadge && this.currentFloorLift > 0.5) {
      const ep = hnsw.docs[hnsw.entryPointId];
      const epPt = this.projectPoint(ep.x, this.getLayerY(2) + 0.56, ep.z, width, height);
      labels.push({
        id: 'entry-badge',
        text: 'START HUB',
        x: epPt.x,
        y: epPt.y,
        visible: epPt.visible,
        tone: 'entry',
      });
    }

    // Top-3 winner badges when enabled and complete
    const canShowWinners =
      showWinners &&
      (mode === 'ivf' ||
        (mode === 'flat' && this.currentState.flatProgress >= 0.88) ||
        (mode === 'hnsw' && activeStep >= hnswResult.steps.length - 1));

    if (canShowWinners) {
      const matches =
        mode === 'hnsw'
          ? hnswResult.matches
          : mode === 'flat'
            ? flatResult.matches
            : ivfResult.matches;
      matches.slice(0, 3).forEach((m, idx) => {
        const doc = hnsw.docs[m.docId];
        const wPt = this.projectPoint(doc.x, LAYER_Y[0] + 0.45, doc.z, width, height);
        labels.push({
          id: `winner-${idx}`,
          text: `#${idx + 1}`,
          subtext: `${(m.similarity * 100).toFixed(0)}%`,
          x: wPt.x,
          y: wPt.y,
          visible: wPt.visible,
          tone: 'winner',
        });
      });
    }

    this.onProjectLabels(labels);
  }

  private performRaycast() {
    if (!this.isPointerInside || !this.nodeMesh) return;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hits = this.raycaster.intersectObject(this.nodeMesh, false);

    const showUpper = this.currentState.mode === 'hnsw' && this.currentState.visibleLayers === 3;
    let nextIdx = -1;
    for (const h of hits) {
      if (h.instanceId === undefined) continue;
      const slot = this.instanceSlots[h.instanceId];
      if (!slot) continue;
      if (!showUpper && slot.layer > 0) continue;
      nextIdx = h.instanceId;
      break;
    }

    if (nextIdx !== this.hoveredInstanceIdx) {
      this.hoveredInstanceIdx = nextIdx;
      this.applyDynamicState(this.currentState);
    }

    if (nextIdx >= 0) {
      const slot = this.instanceSlots[nextIdx];
      const doc = this.currentState.hnsw.docs[slot.docId];
      this.hoverRing.visible = true;
      this.hoverRing.position.set(slot.x, this.getLayerY(slot.layer) + 0.05, slot.z);
      this.renderer.domElement.style.cursor = 'pointer';
      const degree = this.currentState.hnsw.neighbors[slot.layer][slot.docId]?.length ?? 0;
      this.onHoverChange({
        doc,
        layer: slot.layer,
        screenX: this.pointerScreen.x,
        screenY: this.pointerScreen.y,
        degreeOnLayer: degree,
      });
    } else {
      this.hoverRing.visible = false;
      this.renderer.domElement.style.cursor = 'grab';
      this.onHoverChange(null);
    }
  }

  private handlePointerMove = (e: PointerEvent) => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.isPointerInside = true;
    this.pointerScreen = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.performRaycast();
  };

  private handlePointerLeave = () => {
    this.isPointerInside = false;
    if (this.hoveredInstanceIdx !== -1) {
      this.hoveredInstanceIdx = -1;
      this.hoverRing.visible = false;
      this.applyDynamicState(this.currentState);
      this.onHoverChange(null);
    }
  };

  private handleClick = () => {
    if (this.hoveredInstanceIdx >= 0) {
      const slot = this.instanceSlots[this.hoveredInstanceIdx];
      if (slot) {
        this.onNodeClick(this.currentState.hnsw.docs[slot.docId]);
      }
    }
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
    this.emitProjectedLabels();
  }

  private animate = () => {
    if (this.isDestroyed) return;
    this.animFrameId = requestAnimationFrame(this.animate);

    if (!this.isVisible || document.visibilityState === 'hidden') return;

    const dt = Math.min(0.05, this.clock.getDelta());
    this.elapsed += dt;

    // Smoothly interpolate floor lift (Chapter 3 rising floors reveal!)
    const targetLift = this.currentState.targetFloorLift;
    if (Math.abs(this.currentFloorLift - targetLift) > 0.002) {
      if (this.currentState.reducedMotion) {
        this.currentFloorLift = targetLift;
      } else {
        this.currentFloorLift += (targetLift - this.currentFloorLift) * Math.min(1, dt * 4.5);
        if (Math.abs(this.currentFloorLift - targetLift) <= 0.004) {
          this.currentFloorLift = targetLift;
        }
      }
      this.rebuildVerticalPillars(this.currentState.hnsw);
      this.applyDynamicState(this.currentState);
    }

    // Smooth camera tween
    if (this.tweenActive) {
      const rawT = Math.min(1, (this.elapsed - this.tweenStartTime) / this.tweenDuration);
      const ease = rawT < 0.5 ? 4 * rawT * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 3) / 2;
      this.camera.position.lerpVectors(this.tweenFromPos, this.tweenToPos, ease);
      this.controls.target.lerpVectors(this.tweenFromTarget, this.tweenToTarget, ease);
      if (rawT >= 1) this.tweenActive = false;
    }

    // Gentle living beacon & search orb pulse
    if (!this.currentState.reducedMotion && !this.currentState.paused) {
      this.queryMesh.rotation.y += dt * 1.1;
      const pulse = 1 + Math.sin(this.elapsed * 3.1) * 0.14;
      this.queryRing.scale.set(pulse, 1, pulse);
      if (this.travelOrbHalo.visible) {
        const orbPulse = 1 + Math.sin(this.elapsed * 5.2) * 0.18;
        this.travelOrbHalo.scale.set(orbPulse, 1, orbPulse);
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
    dom.removeEventListener('pointermove', this.handlePointerMove);
    dom.removeEventListener('pointerleave', this.handlePointerLeave);
    dom.removeEventListener('click', this.handleClick);
    dom.removeEventListener('webglcontextlost', this.handleContextLost);

    for (const g of this.slabGroups) this.clearGroup(g);
    this.clearGroup(this.clusterAuraGroup);
    for (const g of this.edgeLayerGroups) this.clearGroup(g);
    this.clearGroup(this.pillarGroup);
    this.clearGroup(this.beamGroup);
    this.clearGroup(this.ivfGroup);
    this.clearGroup(this.markerGroup);

    if (this.nodeMesh) {
      this.nodeMesh.geometry.dispose();
      (this.nodeMesh.material as THREE.Material).dispose();
    }
    this.beamGeo.dispose();
    this.winnerRingGeo.dispose();
    for (const t of this.disposableTex) t.dispose();

    this.controls.dispose();
    this.renderer.dispose();
    if (dom.parentElement === this.container) {
      this.container.removeChild(dom);
    }
  }
}
