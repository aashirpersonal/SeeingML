import { useCallback } from 'react';
import { Plot3D } from '../shared/Plot3D';
import { BINS, type Frame, type Point } from './warehouse';

const domains = [4, 5, 3, 1];
export const hubColor = (id: number) => 'var(--color-domain-' + domains[id] + ')';

// The warehouse measures height along z. Three's vertical axis is Y.
const world = (p: Point): [number, number, number] => [p.x, p.z, -p.y];
const grid: [Point, Point][] = [];
for (let i = 0; i <= 10; i += 2) {
  grid.push([
    { x: 0, y: i, z: 0 },
    { x: 10, y: i, z: 0 },
  ]);
  grid.push([
    { x: i, y: 0, z: 0 },
    { x: i, y: 10, z: 0 },
  ]);
}
grid.push([
  { x: 0, y: 0, z: 0 },
  { x: 0, y: 0, z: 10 },
]);

const axes = {
  x: { x: 10.7, y: 0, z: 0 },
  y: { x: -2, y: 7, z: 0 },
  z: { x: 0, y: 0, z: 10.5 },
};

type Props = { frame: Frame; selected: number };

// An oblique projection keeps the same data and controls available without GPU support.
function projection({ x, y, z }: Point) {
  return [22 + 16 * x + 7 * y, 222 - 17 * z + 1.8 * x - 4 * y];
}

function WarehouseDiagram({ frame, selected }: Props) {
  function line(p: Point, q: Point, stroke: string, key: string) {
    const [x1, y1] = projection(p);
    const [x2, y2] = projection(q);
    return <line key={key} x1={x1} y1={y1} x2={x2} y2={y2} stroke={stroke} />;
  }
  return (
    <svg
      viewBox="0 0 270 260"
      className="h-full w-full"
      role="img"
      aria-label="Warehouse projection with a line from each bin to its assigned hub"
    >
      <g opacity="0.4">
        {grid.map(([p, q], i) => line(p, q, 'var(--color-text-subtle)', 'grid' + i))}
      </g>
      {Object.entries(axes).map(([axis, p]) => {
        const [x, y] = projection(p);
        return (
          <text key={axis} x={x} y={y} fontSize="12" fill="currentColor">
            {axis}
          </text>
        );
      })}
      <g opacity="0.7">
        {BINS.map((p, i) => {
          const id = frame.assigned[i];
          return line(p, frame.hubs[id], hubColor(id), 'bin' + i);
        })}
      </g>
      {BINS.map((p, i) => {
        const [cx, cy] = projection(p);
        return <circle key={i} cx={cx} cy={cy} r="3.5" fill={hubColor(frame.assigned[i])} />;
      })}
      {frame.hubs.map((p, i) => {
        const [cx, cy] = projection(p);
        return (
          <g key={i}>
            <circle
              cx={cx}
              cy={cy}
              r="10"
              fill={hubColor(i)}
              stroke={i === selected ? 'currentColor' : 'var(--color-bg)'}
              strokeWidth="2"
            />
            <text
              x={cx}
              y={cy + 4}
              fontWeight="700"
              fontSize="12"
              textAnchor="middle"
              fill="var(--color-bg)"
            >
              {i + 1}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function WarehousePlot({ frame, selected }: Props) {
  const draw = useCallback(
    (T: typeof import('../shared/plotKit'), group: import('three').Group, light: boolean) => {
      const ink = light ? '#332c27' : '#fff6ed';
      const paper = light ? '#fffaf3' : '#191614';
      const colors = light
        ? ['#157251', '#9d4c13', '#00677b', '#6043b3']
        : ['#72d5a4', '#ffc178', '#77d1de', '#b6a6fa'];

      function lines(pairs: [Point, Point][], color: string, opacity: number) {
        const geometry = new T.BufferGeometry().setFromPoints(
          pairs.flat().map((p) => new T.Vector3(...world(p))),
        );
        group.add(
          new T.LineSegments(
            geometry,
            new T.LineBasicMaterial({ color, transparent: true, opacity }),
          ),
        );
      }

      function label(point: Point, text: string, id?: number) {
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 96;
        const ctx = canvas.getContext('2d')!;
        if (id !== undefined) {
          ctx.beginPath();
          ctx.arc(48, 48, 42, 0, Math.PI * 2);
          ctx.fillStyle = colors[id];
          ctx.fill();
          ctx.strokeStyle = id === selected ? ink : paper;
          ctx.lineWidth = 8;
          ctx.stroke();
        }
        ctx.fillStyle = id === undefined ? ink : paper;
        ctx.font = 'bold 58px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(text, 48, 68);
        const map = new T.CanvasTexture(canvas);
        map.colorSpace = T.SRGBColorSpace;
        const badge = new T.Sprite(new T.SpriteMaterial({ map, depthTest: false }));
        badge.scale.setScalar(id === selected ? 1.64 : 1.48);
        badge.position.set(...world(point));
        badge.renderOrder = id === selected ? 2 : 1;
        group.add(badge);
      }

      lines(grid, ink, 0.19);
      for (const [axis, point] of Object.entries(axes)) label(point, axis);
      const ball = new T.SphereGeometry(0.2, 18, 12);
      frame.hubs.forEach((hub, id) => {
        const material = new T.MeshStandardMaterial({ color: colors[id] });
        const bins = BINS.filter((_, i) => frame.assigned[i] === id);
        if (bins.length)
          lines(
            bins.map((p) => [p, hub]),
            colors[id],
            0.85,
          );
        for (const p of bins) {
          const marker = new T.Mesh(ball, material);
          marker.position.set(...world(p));
          group.add(marker);
        }
        label(hub, String(id + 1), id);
      });
    },
    [frame, selected],
  );

  return (
    <Plot3D
      label="32 warehouse bins and four numbered hubs. Lines show assignments."
      camera={[14, 11, 17.5]}
      target={[5, 4.5, -5]}
      fallback={<WarehouseDiagram frame={frame} selected={selected} />}
      draw={draw}
    />
  );
}
