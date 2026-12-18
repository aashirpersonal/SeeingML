import { useId, useState } from 'react';

const W = 680;
const H = 242;

interface GearProps {
  cx: number;
  cy: number;
  r: number;
  angleDeg: number;
  color: string;
  label: string;
  turnsText: string;
  sublabel: string;
}

function GearSvg({ cx, cy, r, angleDeg, color, label, turnsText, sublabel }: GearProps) {
  const spokes = [0, 60, 120, 180, 240, 300];
  return (
    <g>
      <circle
        cx={cx}
        cy={cy}
        r={r + 4}
        fill="none"
        stroke={color}
        strokeWidth="3.2"
        strokeDasharray="6 5"
        strokeOpacity={0.75}
      />
      <circle
        cx={cx}
        cy={cy}
        r={r}
        fill={color}
        fillOpacity={0.14}
        stroke={color}
        strokeWidth="2.2"
      />
      <g
        style={{
          transform: `rotate(${Number(angleDeg.toFixed(1))}deg)`,
          transformOrigin: `${cx}px ${cy}px`,
          transition: 'transform 0.25s ease-out',
        }}
      >
        {spokes.map((s) => {
          const rad = (s * Math.PI) / 180;
          const x2 = Number((cx + Math.cos(rad) * (r - 6)).toFixed(1));
          const y2 = Number((cy + Math.sin(rad) * (r - 6)).toFixed(1));
          return (
            <line
              key={`sp-${s}`}
              x1={cx}
              y1={cy}
              x2={x2}
              y2={y2}
              stroke={color}
              strokeWidth={s === 0 ? 3.2 : 1.5}
              strokeOpacity={s === 0 ? 1 : 0.45}
              strokeLinecap="round"
            />
          );
        })}
        <circle cx={Number((cx + (r - 11)).toFixed(1))} cy={cy} r={4.5} fill={color} />
      </g>
      <circle cx={cx} cy={cy} r={7.5} fill="var(--color-bg)" stroke={color} strokeWidth="2.2" />

      <text
        x={cx}
        y={Number((cy + r + 24).toFixed(1))}
        textAnchor="middle"
        fontSize="12"
        fontWeight="700"
        fill="var(--color-text)"
      >
        {label}
      </text>
      <text
        x={cx}
        y={Number((cy + r + 40).toFixed(1))}
        textAnchor="middle"
        fontSize="11.5"
        fontWeight="700"
        fontFamily="var(--font-mono)"
        fill={color}
      >
        {turnsText}
      </text>
      <text
        x={cx}
        y={Number((cy + r + 55).toFixed(1))}
        textAnchor="middle"
        fontSize="10"
        fontWeight="500"
        fill="var(--color-text-muted)"
      >
        {sublabel}
      </text>
    </g>
  );
}

export function LinkedGearsLab() {
  const [r1, setR1] = useState(2); // du/dx (middle turns per pedal turn)
  const [r2, setR2] = useState(3); // dy/du (wheel turns per middle turn)
  const [dx, setDx] = useState(1); // pedal turns
  const uid = useId();
  const r1Id = `${uid}-r1`;
  const r2Id = `${uid}-r2`;
  const dxId = `${uid}-dx`;
  const arrow1Id = `${uid}-arrow1`;
  const arrow2Id = `${uid}-arrow2`;

  const totalRatio = r1 * r2;
  const du = dx * r1;
  const dy = dx * totalRatio;
  const isJammed = r1 === 0 || r2 === 0;

  const isBikePreset = r1 === 2 && r2 === 3 && dx === 1;
  const isFastPreset = r1 === 4 && r2 === 5;
  const isJammedPreset = r1 === 2 && r2 === 0;

  const link1Color = r1 === 0 ? 'var(--color-domain-6)' : 'var(--color-domain-3)';
  const link2Color = r2 === 0 ? 'var(--color-domain-6)' : 'var(--color-domain-4)';
  const outputColor = isJammed ? 'var(--color-domain-6)' : 'var(--color-domain-4)';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Linked Bicycle Gears (Chain Rule)
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-xs font-semibold"
          style={{
            backgroundColor: `color-mix(in srgb, ${outputColor} 14%, transparent)`,
            color: outputColor,
          }}
        >
          Total multiplier: {r1} × {r2} = {totalRatio}×
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-[var(--color-text-muted)]">
            Try a setup:
          </span>
          <button
            type="button"
            aria-pressed={isBikePreset}
            onClick={() => {
              setR1(2);
              setR2(3);
              setDx(1);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isBikePreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Bicycle Story (2× and 3× = 6×)
          </button>
          <button
            type="button"
            aria-pressed={isFastPreset}
            onClick={() => {
              setR1(4);
              setR2(5);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isFastPreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Fast Sprint (4× and 5× = 20×)
          </button>
          <button
            type="button"
            aria-pressed={isJammedPreset}
            onClick={() => {
              setR1(2);
              setR2(0);
            }}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isJammedPreset
                ? 'border-[var(--color-domain-6)] text-[var(--color-domain-6)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={
              isJammedPreset
                ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 14%, transparent)' }
                : undefined
            }
          >
            Jammed Gear (2× and 0× = 0×)
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Three linked bicycle gears: pedal turns ${dx} time(s), middle ratio du/dx is ${r1}x giving ${du} turns, back wheel ratio dy/du is ${r2}x giving ${dy} turns, total multiplier dy/dx is ${totalRatio}x`}
        >
          <defs>
            <marker
              id={arrow1Id}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill={link1Color} />
            </marker>
            <marker
              id={arrow2Id}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill={link2Color} />
            </marker>
          </defs>

          {/* Top headline formula */}
          <text
            x={W / 2}
            y={26}
            textAnchor="middle"
            fontSize="12"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            Chain Rule: dy/dx = (du/dx) · (dy/du) = {r1} × {r2} = {totalRatio}×
          </text>

          {/* Connecting ratio arrows */}
          <line
            x1={182}
            y1={108}
            x2={278}
            y2={108}
            stroke={link1Color}
            strokeWidth="2.4"
            strokeDasharray={r1 === 0 ? '4 4' : '6 3'}
            markerEnd={`url(#${arrow1Id})`}
          />
          <rect
            x={194}
            y={76}
            width={76}
            height={22}
            rx={6}
            fill="var(--color-bg-elevated)"
            stroke={link1Color}
            strokeWidth="1.2"
          />
          <text
            x={232}
            y={91}
            textAnchor="middle"
            fontSize="11"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={link1Color}
          >
            du/dx = {r1}×
          </text>

          <line
            x1={394}
            y1={108}
            x2={492}
            y2={108}
            stroke={link2Color}
            strokeWidth="2.4"
            strokeDasharray={r2 === 0 ? '4 4' : '6 3'}
            markerEnd={`url(#${arrow2Id})`}
          />
          <rect
            x={407}
            y={76}
            width={76}
            height={22}
            rx={6}
            fill="var(--color-bg-elevated)"
            stroke={link2Color}
            strokeWidth="1.2"
          />
          <text
            x={445}
            y={91}
            textAnchor="middle"
            fontSize="11"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={link2Color}
          >
            dy/du = {r2}×
          </text>

          {/* Three interlocking gears */}
          <GearSvg
            cx={122}
            cy={108}
            r={48}
            angleDeg={dx * 40}
            color="var(--color-domain-5)"
            label="Pedal Gear (x)"
            turnsText={`${dx} ${dx === 1 ? 'turn' : 'turns'}`}
            sublabel="You spin this knob"
          />
          <GearSvg
            cx={338}
            cy={108}
            r={44}
            angleDeg={-du * 40}
            color={link1Color}
            label="Middle Gear (u)"
            turnsText={`${du} ${du === 1 ? 'turn' : 'turns'}`}
            sublabel={r1 === 0 ? 'Disconnected (0×)' : `${r1}× per pedal turn`}
          />
          <GearSvg
            cx={554}
            cy={108}
            r={40}
            angleDeg={dy * 40}
            color={outputColor}
            label="Back Wheel (y)"
            turnsText={`${dy} ${dy === 1 ? 'turn' : 'turns'}`}
            sublabel={isJammed ? 'Stopped completely!' : `${totalRatio}× per pedal turn`}
          />
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-4 text-xs sm:grid-cols-3">
          <div>
            <div className="mb-1 flex justify-between gap-2">
              <label htmlFor={dxId} className="font-medium text-[var(--color-text)]">
                1. Spin Pedals (Δx)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-5)]">
                {dx} {dx === 1 ? 'turn' : 'turns'}
              </span>
            </div>
            <input
              id={dxId}
              type="range"
              min={1}
              max={4}
              step={1}
              value={dx}
              onChange={(e) => setDx(Number(e.target.value))}
              className="vdb-range w-full"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between gap-2">
              <label htmlFor={r1Id} className="font-medium text-[var(--color-text)]">
                2. Pedal to Middle (du/dx)
              </label>
              <span className="font-mono font-semibold" style={{ color: link1Color }}>
                {r1}×
              </span>
            </div>
            <input
              id={r1Id}
              type="range"
              min={0}
              max={5}
              step={1}
              value={r1}
              onChange={(e) => setR1(Number(e.target.value))}
              className="vdb-range w-full"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between gap-2">
              <label htmlFor={r2Id} className="font-medium text-[var(--color-text)]">
                3. Middle to Wheel (dy/du)
              </label>
              <span className="font-mono font-semibold" style={{ color: link2Color }}>
                {r2}×
              </span>
            </div>
            <input
              id={r2Id}
              type="range"
              min={0}
              max={5}
              step={1}
              value={r2}
              onChange={(e) => setR2(Number(e.target.value))}
              className="vdb-range w-full"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {isJammed ? (
            <>
              <strong className="text-[var(--color-domain-6)]">Broken chain (0× link)!</strong>{' '}
              Because one gear ratio is <strong>0×</strong>, multiplying gives{' '}
              <strong>
                {r1} × {r2} = 0×
              </strong>
              . Even though you turned the pedals <strong>{dx}</strong>{' '}
              {dx === 1 ? 'time' : 'times'}, the back wheel moves <strong>0 turns</strong>. In a
              neural network, a zero local derivative blocks this path. Another path could still contribute.
            </>
          ) : (
            <>
              <strong className="text-[var(--color-text)]">Linked multipliers multiply:</strong>{' '}
              Each pedal turn spins the middle gear <strong>{r1}×</strong>, and each middle turn
              spins the back wheel <strong>{r2}×</strong>, so the back wheel spins{' '}
              <strong>
                {r1} × {r2} = {totalRatio}×
              </strong>{' '}
              as fast as the pedals. Turning the pedals <strong>{dx}</strong>{' '}
              {dx === 1 ? 'time' : 'times'} spins the back wheel <strong>{dy}</strong>{' '}
              {dy === 1 ? 'time' : 'times'}.
            </>
          )}
        </div>
      </div>
    </div>
  );
}
