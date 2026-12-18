import { chips, cutRadius, DIVISOR, MAX_HEIGHT, type Chip } from './kernelSlice';

// x points right, temperature increases away from the viewer, and height is up.
// Both horizontal axes have the same scale. Compress the vertical axis separately.
const X = 0.1;
const Y = 0.068;
const WIDTH = 9.2;

export function drawBowl(
  T: typeof import('../shared/plotKit'),
  group: import('three').Group,
  light: boolean,
  height: number,
  pinned: Chip,
) {
  const pass = light ? 0x08764a : 0x6cebac;
  const defect = light ? 0xb43131 : 0xff9389;
  const violet = light ? 0x493594 : 0xb6a2ff;
  const amber = light ? 0xa0430b : 0xffb45f;
  const ink = light ? 0x584863 : 0xd9cffa;
  const y = Y * height;
  const radius = X * cutRadius(height);

  function lines(segments: number[], color: number, opacity: number) {
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(segments, 3));
    const material = new T.LineBasicMaterial({
      color,
      transparent: true,
      opacity,
      depthWrite: false,
    });
    group.add(new T.LineSegments(geometry, material));
  }

  function ring(r: number, level: number, width: number, color: number) {
    const mesh = new T.Mesh(
      new T.TorusGeometry(r, width, 8, 96),
      new T.MeshBasicMaterial({ color }),
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.y = level;
    group.add(mesh);
    return mesh;
  }

  const ground = new T.GridHelper(WIDTH, 10, ink, ink);
  ground.material.transparent = true;
  ground.material.opacity = 0.18;
  ground.material.depthWrite = false;
  group.add(ground);

  // The plane touches the height scale along its right edge.
  const edge = WIDTH / 2;
  const ticks = [edge, 0, 0, edge, Y * MAX_HEIGHT, 0];
  for (let tick = 0; tick <= MAX_HEIGHT; tick += 10) {
    const major = tick % 30 === 0;
    ticks.push(edge, tick * Y, 0, edge + (major ? 0.22 : 0.1), tick * Y, 0);
    if (!major) continue;
    const canvas = document.createElement('canvas');
    canvas.width = 120;
    canvas.height = 80;
    const context = canvas.getContext('2d');
    if (!context) continue;
    context.font = '600 52px Inter, sans-serif';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.strokeStyle = light ? '#f8f5ef' : '#191614';
    context.lineWidth = 10;
    context.strokeText(String(tick), 60, 40);
    context.fillStyle = light ? '#4a3f38' : '#eee5dc';
    context.fillText(String(tick), 60, 40);
    const map = new T.CanvasTexture(canvas);
    map.colorSpace = T.SRGBColorSpace;
    const label = new T.Sprite(new T.SpriteMaterial({ map, depthWrite: false }));
    label.position.set(edge + 0.67, tick * Y, 0);
    label.scale.set(1.15, 0.77, 1);
    group.add(label);
  }
  lines(ticks, ink, 0.75);
  const pointer = new T.Mesh(
    new T.SphereGeometry(0.11),
    new T.MeshBasicMaterial({ color: violet }),
  );
  pointer.position.set(edge, y, 0);
  group.add(pointer);

  // Follow z = r²/18 with meridians and contours. One line batch for the mesh.
  const wire: number[] = [];
  const limit = X * cutRadius(MAX_HEIGHT);
  const point = (r: number, theta: number) => [
    r * Math.cos(theta),
    (Y * (r / X) ** 2) / DIVISOR,
    r * Math.sin(theta),
  ];
  const turn = 2 * Math.PI;
  for (let i = 0; i < 20; i++) {
    const theta = (turn * i) / 20;
    for (let j = 0; j < 36; j++) {
      wire.push(...point((limit * j) / 36, theta), ...point((limit * (j + 1)) / 36, theta));
    }
  }
  for (let i = 1; i <= 10; i++) {
    const r = limit * Math.sqrt(i / 10);
    for (let j = 0; j < 96; j++) {
      wire.push(...point(r, (turn * j) / 96), ...point(r, (turn * (j + 1)) / 96));
    }
  }
  lines(wire, ink, light ? 0.27 : 0.22);

  // The bright contour is the exact intersection of the plane and the bowl.
  const plane = new T.Mesh(
    new T.PlaneGeometry(WIDTH, WIDTH),
    new T.MeshBasicMaterial({
      color: violet,
      transparent: true,
      opacity: 0.15,
      side: T.DoubleSide,
      depthWrite: false,
    }),
  );
  plane.rotation.x = -Math.PI / 2;
  plane.position.y = y;
  plane.add(
    new T.LineSegments(
      new T.EdgesGeometry(plane.geometry),
      new T.LineBasicMaterial({ color: violet }),
    ),
  );
  group.add(plane);
  if (radius > 0) {
    ring(radius, y, 0.047, violet);
    ring(radius, 0, 0.017, violet);
    const projection: number[] = [];
    for (const [x, z] of [
      [radius, 0],
      [-radius, 0],
      [0, radius],
      [0, -radius],
    ]) {
      for (let h = 0; h < y; h += 0.23) {
        projection.push(x, h, z, x, Math.min(h + 0.12, y), z);
      }
    }
    lines(projection, violet, 0.75);
  }

  const dot = new T.SphereGeometry(0.178, 16, 12);
  const diamond = new T.OctahedronGeometry(0.265);
  const green = new T.MeshStandardMaterial({
    color: pass,
    emissive: pass,
    emissiveIntensity: 0.28,
  });
  const red = new T.MeshStandardMaterial({
    color: defect,
    emissive: defect,
    emissiveIntensity: 0.28,
  });
  for (const chip of chips) {
    const mark = chip.label === 1 ? new T.Mesh(dot, green) : new T.Mesh(diamond, red);
    const x = X * (chip.x - 50);
    const z = X * (50 - chip.y);
    const h = Y * chip.height;
    mark.position.set(x, h, z);
    group.add(mark);
    if (chip === pinned) {
      // A back-facing shell keeps the outline visible from every orbit angle.
      const shell = new T.Mesh(
        mark.geometry,
        new T.MeshBasicMaterial({ color: amber, side: T.BackSide }),
      );
      shell.scale.setScalar(1.7);
      mark.add(shell);
      lines([x, 0, z, x, h, z], amber, 1);
      ring(0.18, 0, 0.045, amber).position.set(x, 0, z);
    }
  }
}
