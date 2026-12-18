import * as THREE from 'three';
import * as plotKit from './plotKit';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createSceneRenderer } from '../sceneRenderer';

type Position = readonly [number, number, number];
export interface PlotState {
  camera: Position;
  target: Position;
  draw: (three: typeof plotKit, group: THREE.Group, light: boolean) => void;
}

function disposeDrawing(group: THREE.Group) {
  // Markers often share geometries, materials and textures. Release each only once.
  const assets = new Set<{ dispose: () => void }>();
  group.traverse((node) => {
    const part = node as THREE.Mesh;
    if (part.geometry) assets.add(part.geometry);
    if (part.material) {
      for (const material of Array.isArray(part.material) ? part.material : [part.material]) {
        assets.add(material);
        for (const value of Object.values(material)) {
          if (value instanceof THREE.Texture) assets.add(value);
        }
      }
    }
    if (node instanceof THREE.InstancedMesh) assets.add(node);
  });
  for (const asset of assets) asset.dispose();
  group.clear();
}

export function mountPlot(
  host: HTMLDivElement,
  initial: PlotState,
  onLoss: () => void,
  onError: (error: unknown) => void,
) {
  const renderer = createSceneRenderer();
  const canvas = renderer.domElement;
  canvas.style.cssText = 'display:block;width:100%;height:100%;cursor:grab';
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label', 'Rotate the view with arrow keys. Press Home to reset.');
  canvas.setAttribute('role', 'group');
  host.append(canvas);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.enableZoom = false; // A scroll over a figure should still scroll the lesson.
  controls.minPolarAngle = 0.025;
  controls.maxPolarAngle = Math.PI - 0.025;
  const key = new THREE.DirectionalLight(0xffffff, 2.1);
  key.position.set(5, 8, 6);
  const rim = new THREE.DirectionalLight(0xc4b5fd, 1.2);
  rim.position.set(-4, 4, -6);
  const drawing = new THREE.Group();
  scene.add(drawing, key, rim, new THREE.HemisphereLight(0xffffff, 0x596278, 1.75));

  let state = initial;
  let dirty = true;
  let frame = 0;
  let disposed = false;
  // These are experiments, not continuous animations. Orbit and slider events
  // share a single paint per frame and idle pages do no graphics work.
  function paint() {
    frame = 0;
    if (disposed || renderer.getContext().isContextLost()) return;
    const w = host.clientWidth,
      h = host.clientHeight;
    if (w < 2 || h < 2) return;
    try {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.floor(w * ratio) || canvas.height !== Math.floor(h * ratio)) {
        renderer.setDrawingBufferSize(w, h, ratio);
      }
      camera.aspect = w / h;
      camera.fov = THREE.MathUtils.radToDeg(
        2 * Math.atan(Math.tan(Math.PI / 9) / Math.min(1, camera.aspect)),
      );
      camera.updateProjectionMatrix();
      if (dirty) {
        disposeDrawing(drawing);
        const light = document.documentElement.classList.contains('light-theme');
        scene.background = new THREE.Color(light ? 0xf8f5ef : 0x191614);
        state.draw(plotKit, drawing, light);
        dirty = false;
      }
      renderer.render(scene, camera);
    } catch (error) {
      onError(error);
    }
  }
  function invalidate() {
    if (!frame && !disposed) frame = requestAnimationFrame(paint);
  }
  function reset() {
    camera.position.set(...state.camera);
    controls.target.set(...state.target);
    const distance = camera.position.distanceTo(controls.target);
    camera.near = distance / 200;
    camera.far = distance * 20;
    controls.update();
    invalidate();
  }
  function navigate(event: KeyboardEvent) {
    if (event.altKey || event.metaKey || event.ctrlKey) return;
    const step = Math.PI / 24;
    switch (event.key) {
      case 'ArrowLeft':
        controls.rotateLeft(step);
        break;
      case 'ArrowRight':
        controls.rotateLeft(-step);
        break;
      case 'ArrowUp':
        controls.rotateUp(step);
        break;
      case 'ArrowDown':
        controls.rotateUp(-step);
        break;
      case 'Home':
        reset();
        break;
      default:
        return;
    }
    event.preventDefault();
    controls.update();
  }
  function lost(event: Event) {
    event.preventDefault();
    onLoss();
  }
  const size = new ResizeObserver(invalidate);
  size.observe(host);
  const theme = new MutationObserver(() => {
    dirty = true;
    invalidate();
  });
  theme.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  controls.addEventListener('change', invalidate);
  canvas.addEventListener('keydown', navigate);
  canvas.addEventListener('webglcontextlost', lost);
  canvas.addEventListener('webglcontextrestored', invalidate);
  reset();

  return {
    reset,
    update(next: PlotState) {
      const move =
        next.camera.some((v, i) => v !== state.camera[i]) ||
        next.target.some((v, i) => v !== state.target[i]);
      if (next.draw !== state.draw) dirty = true;
      state = next;
      if (move) reset();
      if (dirty) invalidate();
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(frame);
      size.disconnect();
      theme.disconnect();
      canvas.removeEventListener('keydown', navigate);
      canvas.removeEventListener('webglcontextlost', lost);
      canvas.removeEventListener('webglcontextrestored', invalidate);
      controls.removeEventListener('change', invalidate);
      controls.dispose();
      disposeDrawing(drawing);
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}
