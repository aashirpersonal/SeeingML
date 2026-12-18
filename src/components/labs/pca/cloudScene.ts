import { scale, type Point, type Projection } from './projection';
import type { PlotState } from '../shared/plotRuntime';

// The area–price plane lies on the ground, with upkeep pointing up.
export const camera: Point = [4.8, 6, 6.4];
export const labels: [string, Point][] = [
  ['Area', [2.45, -0.6, 0]],
  ['Price', [-1, 2.9, 0]],
  ['Upkeep', [0, 0, 2.68]],
];

export const grid: [Point, Point][] = [];
for (let i = -2; i <= 2; i++) {
  grid.push(
    [
      [-2, i, 0],
      [2, i, 0],
    ],
    [
      [i, -2, 0],
      [i, 2, 0],
    ],
  );
}
export const axes: [Point, Point][] = [
  [
    [-2.4, 0, 0],
    [2.4, 0, 0],
  ],
  [
    [0, -2.4, 0],
    [0, 2.4, 0],
  ],
  [
    [0, 0, -2.2],
    [0, 0, 2.2],
  ],
];

export function cloudScene(projection: Projection, showMisses: boolean): PlotState['draw'] {
  return (T, group, light) => {
    const world = ([area, price, upkeep]: Point) => new T.Vector3(area, upkeep, -price);
    const ink = light ? 0x493594 : 0xa494fa;
    const green = light ? 0x08734f : 0x72d5a4;
    const amber = light ? 0xa3560e : 0xffbd6c;
    const guide = light ? 0x766957 : 0xc4b8aa;

    group.add(
      new T.LineSegments(
        new T.BufferGeometry().setFromPoints(grid.flat().map(world)),
        new T.LineBasicMaterial({ color: guide, transparent: true, opacity: 0.38 }),
      ),
    );
    group.add(
      new T.LineSegments(
        new T.BufferGeometry().setFromPoints(axes.flat().map(world)),
        new T.LineBasicMaterial({ color: guide, transparent: true, opacity: 0.85 }),
      ),
    );

    // Label the positive ends in world space so they follow the camera.
    for (const [name, anchor] of labels) {
      const canvas = document.createElement('canvas');
      canvas.width = 256;
      canvas.height = 72;
      const context = canvas.getContext('2d');
      if (!context) continue;
      context.font = '600 48px Inter, sans-serif';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.strokeStyle = light ? '#f8f5ef' : '#191614';
      context.lineWidth = 9;
      context.strokeText(name, 128, 36);
      context.fillStyle = light ? '#433831' : '#e3d9cc';
      context.fillText(name, 128, 36);
      const map = new T.CanvasTexture(canvas);
      map.colorSpace = T.SRGBColorSpace;
      map.minFilter = T.LinearFilter;
      map.generateMipmaps = false;
      const label = new T.Sprite(
        new T.SpriteMaterial({ map, depthWrite: false, sizeAttenuation: false }),
      );
      label.position.copy(world(anchor));
      label.scale.set(0.16, 0.045, 1);
      group.add(label);
    }

    const { axis, rows } = projection;
    const shaft = new T.Mesh(
      new T.CylinderGeometry(0.024, 0.024, 6.6, 12),
      new T.MeshBasicMaterial({ color: ink }),
    );
    shaft.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), world(axis));
    const tip = new T.Mesh(new T.ConeGeometry(0.09, 0.22, 16), shaft.material);
    tip.quaternion.copy(shaft.quaternion);
    tip.position.copy(world(scale(axis, 3.32)));
    group.add(shaft, tip);

    if (showMisses) {
      // WebGL lines are only one device pixel thick. Draw all the dashes as
      // a single instanced mesh so they remain legible on high-density screens.
      const dashes = [];
      const dash = new T.Object3D();
      const up = new T.Vector3(0, 1, 0);
      for (const { point, shadow } of rows) {
        const start = world(point);
        const end = world(shadow);
        const delta = end.clone().sub(start);
        const count = Math.max(1, Math.round(delta.length() / 0.14));
        dash.scale.y = (delta.length() / count) * 0.62;
        dash.quaternion.setFromUnitVectors(up, delta.normalize());
        for (let i = 0; i < count; i++) {
          dash.position.lerpVectors(start, end, (i + 0.5) / count);
          dash.updateMatrix();
          dashes.push(dash.matrix.clone());
        }
      }
      const misses = new T.InstancedMesh(
        new T.CylinderGeometry(0.014, 0.014, 1, 6),
        new T.MeshBasicMaterial({ color: amber }),
        dashes.length,
      );
      dashes.forEach((matrix, i) => misses.setMatrixAt(i, matrix));
      group.add(misses);
    }
    const ball = new T.SphereGeometry(1, 18, 14);
    const flat = new T.MeshStandardMaterial({ color: ink, roughness: 0.48 });
    const projected = new T.MeshStandardMaterial({ color: green, roughness: 0.52 });
    for (const { point, shadow } of rows) {
      const original = new T.Mesh(ball, flat);
      original.scale.setScalar(0.105);
      original.position.copy(world(point));
      const mark = new T.Mesh(ball, projected);
      mark.scale.setScalar(0.082);
      mark.position.copy(world(shadow));
      group.add(original, mark);
    }
  };
}
