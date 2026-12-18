import type { PlotState } from '../shared/plotRuntime';
import { THRESHOLD, type Surface } from './xorSurface';

export function drawXor(surface: Surface, selected: number): PlotState['draw'] {
  return (T, group, light) => {
    const { world, faces, contours, grid, corners } = surface;
    const violet = light ? 0x493594 : 0xc0adff;
    const ink = light ? 0x493f39 : 0xf5f0e8;
    const amber = light ? '#a0430b' : '#ffbd6c';
    const paper = light ? '#f8f5ef' : '#191614';
    const color = (on: boolean) =>
      on ? (light ? 0x3eaf82 : 0x308a69) : light ? 0xe3796e : 0xb45352;
    const vector = (p: Parameters<typeof world>[0]) => new T.Vector3(...world(p));

    for (const face of faces) {
      const geometry = new T.BufferGeometry().setFromPoints(face.points.map(vector));
      const triangles = [];
      for (let i = 2; i < face.points.length; i++) triangles.push(0, i - 1, i);
      geometry.setIndex(triangles);
      geometry.computeVertexNormals();
      group.add(
        new T.Mesh(
          geometry,
          new T.MeshLambertMaterial({
            side: T.DoubleSide,
            color: color(face.on),
            polygonOffset: true,
            polygonOffsetFactor: 1,
            polygonOffsetUnits: 1,
          }),
        ),
      );
    }

    function lines(points: import('three').Vector3[], color: number, opacity: number) {
      group.add(
        new T.LineSegments(
          new T.BufferGeometry().setFromPoints(points),
          new T.LineBasicMaterial({ color, opacity, transparent: true, depthWrite: false }),
        ),
      );
    }
    lines(grid.flat().map(vector), ink, 0.34);
    const plane = new T.Mesh(
      new T.PlaneGeometry(3.82, 3.82),
      new T.MeshBasicMaterial({
        color: violet,
        opacity: 0.12,
        side: T.DoubleSide,
        transparent: true,
        depthWrite: false,
      }),
    );
    plane.rotation.x = -Math.PI / 2;
    plane.add(
      new T.LineSegments(
        new T.EdgesGeometry(plane.geometry),
        new T.LineBasicMaterial({ color: violet, transparent: true, opacity: 0.8 }),
      ),
    );
    group.add(plane);
    lines(
      corners.flatMap((p) => [vector(p), new T.Vector3(...world(p, THRESHOLD))]),
      violet,
      0.85,
    );
    for (const [p, q] of contours) {
      const a = vector(p),
        b = vector(q);
      const edge = new T.Mesh(
        new T.CylinderGeometry(0.028, 0.028, a.distanceTo(b), 10),
        new T.MeshBasicMaterial({ color: violet }),
      );
      edge.position.lerpVectors(a, b, 0.5);
      edge.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), b.sub(a).normalize());
      group.add(edge);
    }

    // A single screen-facing sprite holds each dot and its score. Keep the
    // selected point visible even when it moves behind the ridge.
    corners.forEach((p, index) => {
      const active = index === selected;
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = 96;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(0.5, 0.5);
      ctx.beginPath();
      ctx.arc(96, 96, active ? 28 : 20, 0, Math.PI * 2);
      ctx.fillStyle = active ? amber : light ? '#2f2420' : '#fff7ea';
      ctx.fill();
      ctx.lineWidth = 8;
      ctx.strokeStyle = paper;
      ctx.stroke();
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.font = '650 48px "JetBrains Mono", monospace';
      const score = (p.score / 10).toFixed(1);
      const y = p.score >= THRESHOLD ? 28 : 164;
      ctx.lineWidth = 10;
      ctx.lineJoin = 'round';
      ctx.strokeText(score, 96, y);
      ctx.fillText(score, 96, y);
      const map = new T.CanvasTexture(canvas);
      map.colorSpace = T.SRGBColorSpace;
      map.minFilter = T.LinearFilter;
      map.generateMipmaps = false;
      const marker = new T.Sprite(
        new T.SpriteMaterial({
          map,
          depthWrite: false,
          depthTest: false,
          sizeAttenuation: false,
        }),
      );
      marker.scale.setScalar(0.128);
      marker.position.copy(vector(p));
      marker.renderOrder = active ? 3 : 2;
      group.add(marker);
    });
  };
}
