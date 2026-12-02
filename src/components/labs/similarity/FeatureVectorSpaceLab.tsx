import { useId, useMemo, useRef, useState } from 'react';

interface Track {
  readonly id: string;
  readonly name: string;
  readonly energy: number; // 0 to 100
  readonly tempo: number; // 60 to 160 BPM
}

const TRACKS: readonly Track[] = [
  { id: 's1', name: 'Lo-Fi Rain', energy: 18, tempo: 74 },
  { id: 's2', name: 'Acoustic Café', energy: 32, tempo: 88 },
  { id: 's3', name: 'Evening Jazz', energy: 40, tempo: 102 },
  { id: 's4', name: 'Indie Drive', energy: 58, tempo: 112 },
  { id: 's5', name: 'Pop Anthem', energy: 74, tempo: 122 },
  { id: 's6', name: 'House Club', energy: 86, tempo: 128 },
  { id: 's7', name: 'Sprint Techno', energy: 92, tempo: 146 },
  { id: 's8', name: 'Calm Ambient', energy: 14, tempo: 118 },
];

const W = 680;
const H = 268;
const PAD = { top: 24, right: 28, bottom: 44, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function FeatureVectorSpaceLab() {
  const [energy, setEnergy] = useState(55);
  const [tempo, setTempo] = useState(115);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const eId = useId();
  const tId = useId();

  const sx = (e: number) => Number((PAD.left + (e / 100) * PW).toFixed(1));
  const sy = (bpm: number) => Number((PAD.top + ((160 - bpm) / 100) * PH).toFixed(1));

  // Rank tracks by scaled Euclidean distance (both axes span 100 units)
  const ranked = useMemo(() => {
    return TRACKS.map((tr) => ({
      ...tr,
      dist: Number(Math.hypot(tr.energy - energy, tr.tempo - tempo).toFixed(1)),
    })).sort((a, b) => a.dist - b.dist);
  }, [energy, tempo]);

  const topTwoIds = new Set([ranked[0].id, ranked[1].id]);

  const moodLabel =
    energy >= 72 && tempo >= 122
      ? 'high-energy upbeat zone'
      : energy <= 35 && tempo <= 96
        ? 'chill slow-tempo zone'
        : energy <= 35
          ? 'low-energy steady-beat zone'
          : 'mid-energy groove zone';

  function updateFromPointer(clientX: number, clientY: number) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    const py = ((clientY - rect.top) / rect.height) * H;
    const nextE = Math.round(Math.max(5, Math.min(95, ((px - PAD.left) / PW) * 100)));
    const nextT = Math.round(Math.max(65, Math.min(155, 160 - ((py - PAD.top) / PH) * 100)));
    setEnergy(nextE);
    setTempo(nextT);
  }

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Feature Vectors in Space (Drag Your Mood Dot)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-accent-text)]">
          Vector: <strong>[{energy}, {tempo}]</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="2D song map plotting energy against tempo with draggable user mood point and lines to the two nearest neighbor songs"
          onPointerMove={(e) => {
            if (dragging) updateFromPointer(e.clientX, e.clientY);
          }}
          onPointerUp={() => setDragging(false)}
          onPointerCancel={() => setDragging(false)}
          onPointerLeave={() => setDragging(false)}
        >
          {[60, 80, 100, 120, 140, 160].map((bpm) => (
            <g key={bpm}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(bpm)} y2={sy(bpm)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(bpm) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {bpm}
              </text>
            </g>
          ))}
          {[0, 25, 50, 75, 100].map((en) => (
            <g key={en}>
              <line x1={sx(en)} x2={sx(en)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={sx(en)} y={H - 20} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {en}
              </text>
            </g>
          ))}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Tempo (BPM)
          </text>
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Song Energy (0 to 100)
          </text>

          {/* Dashed lines to top 2 nearest neighbor tracks */}
          {ranked.slice(0, 2).map((tr) => (
            <line
              key={`l-${tr.id}`}
              x1={sx(energy)}
              y1={sy(tempo)}
              x2={sx(tr.energy)}
              y2={sy(tr.tempo)}
              stroke="var(--color-domain-4)"
              strokeWidth="2.2"
              strokeDasharray="5 4"
            />
          ))}

          {/* Catalog tracks */}
          {TRACKS.map((tr) => {
            const isClose = topTwoIds.has(tr.id);
            return (
              <g key={tr.id}>
                <circle
                  cx={sx(tr.energy)}
                  cy={sy(tr.tempo)}
                  r={isClose ? 7 : 5.2}
                  fill={isClose ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
                <text
                  x={sx(tr.energy) + (tr.energy > 80 ? -8 : 8)}
                  y={sy(tr.tempo) + 4}
                  textAnchor={tr.energy > 80 ? 'end' : 'start'}
                  fontSize="10"
                  fontWeight={isClose ? '700' : '500'}
                  fill={isClose ? 'var(--color-domain-4)' : 'var(--color-text-muted)'}
                >
                  {tr.name}
                </text>
              </g>
            );
          })}

          {/* Draggable mood dot */}
          <g
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
            }}
            style={{ touchAction: 'none' }}
            className="cursor-grab active:cursor-grabbing"
          >
            <circle cx={sx(energy)} cy={sy(tempo)} r={22} fill="transparent" />
            <circle cx={sx(energy)} cy={sy(tempo)} r={13} fill="var(--color-accent)" fillOpacity={0.22} />
            <circle cx={sx(energy)} cy={sy(tempo)} r={7.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2.2" />
          </g>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={eId} className="font-medium text-[var(--color-text)]">Song Energy</label>
              <span className="font-mono text-[var(--color-accent-text)]">{energy} / 100</span>
            </div>
            <input
              id={eId}
              type="range"
              min={5}
              max={95}
              step={1}
              value={energy}
              onChange={(e) => setEnergy(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={tId} className="font-medium text-[var(--color-text)]">Tempo (BPM)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{tempo} BPM</span>
            </div>
            <input
              id={tId}
              type="range"
              min={65}
              max={155}
              step={1}
              value={tempo}
              onChange={(e) => setTempo(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          Your mood vector <strong className="text-[var(--color-text)]">[{energy}, {tempo}]</strong> sits in the{' '}
          <strong className="text-[var(--color-text)]">{moodLabel}</strong>. Its two nearest neighbors are{' '}
          <strong className="text-[var(--color-domain-4)]">{ranked[0].name}</strong> (distance {ranked[0].dist}) and{' '}
          <strong className="text-[var(--color-domain-4)]">{ranked[1].name}</strong> (distance {ranked[1].dist}). Every row in a dataset is simply a coordinate in space!
        </div>
      </div>
    </div>
  );
}
