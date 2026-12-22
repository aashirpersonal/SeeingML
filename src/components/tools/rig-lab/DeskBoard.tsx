// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useId, useLayoutEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react';
import {
  type ResolvedRigTopology,
  type RigSimulationResult,
  classifyRigPlacement,
} from '@lib/utils/rigPhysicsEngine';
import { MAX_GPU_SLOTS } from '@lib/utils/rigLabQuery';
import { round2 } from '@lib/utils/llmVramEngine';
import { PartArt } from './PartArt';
import { DeskIcon } from './DeskIcon';
import { partLabels, type SlotFlags, type SlotKind } from './deskState';
import { slotName } from './labWorkflow';
import { cleanShortChip } from './rigSetupHardware';
import './DeskBoard.css';

interface BoardProps {
  topology: ResolvedRigTopology;
  slots: SlotFlags;
  chip: string | null;
  sim: RigSimulationResult | null;
  selected: SlotKind | null;
  selectedIndex: number;
  nextPart: SlotKind | 'os' | null;
  osSelected: boolean;
  onOpenOS: () => void;
  running: boolean;
  storageRequired: boolean;
  select: (part: SlotKind, index?: number) => void;
  baseline?: number;
}

const percent = (used: number, total: number) =>
  Math.max(0, Math.min(100, (used / Math.max(0.01, total)) * 100));
function Gauge({
  used,
  total,
  kv = 0,
  baseline,
}: {
  used: number;
  total: number;
  kv?: number;
  baseline?: number;
}) {
  const fill = percent(used, total);
  const cache = percent(Math.min(kv, used), total);
  return (
    <span
      className="db-gauge"
      data-over={used > total + 0.005}
      title={
        round2(used) +
        ' of ' +
        round2(total) +
        ' GiB usable' +
        (kv ? ' · ' + round2(kv) + ' GiB KV cache' : '')
      }
    >
      <span className="db-track">
        <i style={{ width: Math.max(0, fill - cache) + '%' }} />
        <i style={{ width: cache + '%' }} />
        {baseline !== undefined && <b style={{ left: percent(baseline, total) + '%' }} />}
      </span>
      <span className="db-used">
        {round2(used)} / {round2(total)} GiB
      </span>
      <span className="db-use-pct">{Math.round((used / Math.max(0.01, total)) * 100)}%</span>
    </span>
  );
}

// Use one set of coordinates for both the HTML controls and their SVG traces.
// Slots resize automatically. Zoom and pan are applied to the board as a whole.
type Point = { x: number; y: number };
type Position = Point & { width: number; label: number };
function position(x: number, y: number, width: number, label: number): Position {
  return { x, y, width, label };
}

function boardLayout(width: number, height: number, count: number, unified: boolean) {
  const many = count > 1;
  const narrow = width < 440 || (width < 560 && height > width * 0.72);
  // Very short landscape screens scale the labels together with the parts.
  const minHeight = narrow ? (many ? 485 : 440) : many ? 360 : 308;
  const scale = Math.min(1, width / 310, height / minHeight);
  const w = Math.min(width / scale, 1120, (height / scale) * 2.25);
  const h = Math.min(height / scale, 720, Math.max(495, w * 1.12));
  const center = (x: number, y: number, size: number, label = 0.4) =>
    position(w * x, h * y, size, Math.min(256, label * w));
  const label = narrow ? 0.475 : 0.343;
  const x = narrow ? 0.245 : 0.22;
  const y = narrow ? 0.147 : 0.21;
  const lower = narrow ? 0.749 : 0.69;
  if (!many) {
    const monitor = center(
      0.5,
      narrow ? 0.49 : 0.445,
      Math.min(158, h * (narrow ? 0.29 : 0.35), narrow ? 0.35 * w : 0.192 * w),
    );
    const compute = unified
      ? center(x, narrow ? y : 0.445, Math.min(0.335 * w, (narrow ? 0.232 : 0.47) * h, 270), label)
      : center(x, y, Math.min((narrow ? 0.42 : 0.34) * w, (narrow ? 0.417 : 0.72) * h, 345), label);
    return {
      w,
      h,
      scale,
      narrow,
      monitor,
      compute: [compute],
      cpu: center(1 - x, y, Math.min(0.2 * w, (narrow ? 0.174 : 0.25) * h, 139), label),
      ram: center(x, lower, Math.min((narrow ? 0.34 : 0.238) * w, 0.39 * h, 218), label),
      storage: center(
        1 - x,
        unified && !narrow ? 0.445 : lower,
        Math.min((narrow ? 0.297 : 0.2) * w, 0.375 * h, 196),
        label,
      ),
      compact: false,
      columns: 1,
    };
  }

  // On a phone the bank goes below the other components. On a desktop it
  // takes the left side, with at most four rows of independently editable GPUs.
  const columns = narrow || count >= 4 ? 2 : 1;
  const rows = Math.ceil(count / columns);
  const top = narrow ? h * 0.44 : 0;
  const bankWidth = narrow ? w : w * 0.46;
  const pitch = (h - top - (narrow || unified || count === MAX_GPU_SLOTS ? 0 : 34)) / rows;
  const cell = bankWidth / columns;
  const compact = pitch < 91 || cell < 133;
  const text = compact ? 31 : 47;
  const size = Math.min(
    cell * 0.83,
    (pitch - text - 8) * (unified ? 172 / 126 : 300 / 122),
    unified ? 220 : 305,
  );
  const compute = Array.from({ length: count }, (_, i) => {
    const lone = i === count - 1 && i % columns === 0;
    const cx = lone ? bankWidth / 2 : ((i % columns) + 0.5) * cell;
    return position(
      cx,
      top + Math.floor(i / columns) * pitch + (pitch - text) / 2,
      size,
      cell - 10,
    );
  });
  const monitor = narrow
    ? center(0.5, 0.329, Math.min(125, h * 0.25, w * 0.36))
    : center(0.575, 0.465, Math.min(156, 0.17 * w));
  return {
    w,
    h,
    scale,
    narrow,
    monitor,
    compute,
    compact,
    columns,
    cpu: narrow
      ? center(0.16, 0.083, Math.min(0.19 * w, 0.118 * h), 0.307)
      : center(0.83, 0.123, Math.min(0.13 * w, 0.187 * h, 124), 0.31),
    ram: narrow
      ? center(0.5, 0.083, Math.min(0.27 * w, 0.253 * h), 0.31)
      : center(0.83, 0.451, Math.min(0.21 * w, 0.343 * h, 213), 0.31),
    storage: narrow
      ? center(unified ? 0.5 : 0.84, 0.083, Math.min(0.257 * w, 0.237 * h), 0.307)
      : center(0.83, unified ? 0.465 : 0.783, Math.min(0.201 * w, 0.343 * h, 176), 0.31),
  };
}

// The first and last points are terminals. Round the two corners in between.
function route(a: Point, b: Point, bend: number) {
  const dx = Math.min(10, Math.abs(b.y - a.y) / 2);
  const r1 = Math.sign(bend - a.x) * Math.min(dx, Math.abs(bend - a.x));
  const r2 = Math.sign(b.x - bend) * Math.min(dx, Math.abs(b.x - bend));
  const direction = Math.sign(b.y - a.y);
  return `M${a.x} ${a.y} H${bend - r1} Q${bend} ${a.y} ${bend} ${a.y + direction * Math.abs(r1)} V${b.y - direction * Math.abs(r2)} Q${bend} ${b.y} ${bend + r2} ${b.y} H${b.x}`;
}

function Trace({
  from,
  to,
  rail,
  lit,
  active,
}: {
  from: Position;
  to: Position;
  rail: number;
  lit: boolean;
  active: boolean;
}) {
  const side = from.x < rail ? 1 : -1;
  const start = { x: from.x + (side * from.width) / 2, y: from.y };
  const end =
    Math.abs(rail - to.x) < to.width / 2
      ? { x: rail, y: to.y + (from.y < to.y ? -0.365 : 0.23) * to.width }
      : {
          x: to.x - (Math.sign(to.x - rail) * to.width) / 2,
          y: to.y + Math.sign(from.y - to.y) * to.width * 0.127,
        };
  const d = route(start, end, rail);
  return (
    <g className="db-trace" data-lit={lit}>
      <path d={d} strokeWidth="5" opacity=".08" />
      <path d={d} strokeWidth="1.5" strokeDasharray={lit ? undefined : '5 5'} />
      {lit && active && <path d={d} pathLength={1} className="db-flow" strokeWidth="3" />}
      <circle cx={start.x} cy={start.y} r="2.65" fill="var(--desk-bg)" strokeWidth="1.5" />
    </g>
  );
}

function Monitor({
  confirmed,
  name,
  auto,
  activity,
}: {
  confirmed: boolean;
  name: string;
  auto?: boolean;
  activity?: string;
}) {
  return (
    <span className="db-art">
      <svg viewBox="0 0 160 120" fill="none" stroke="currentColor" aria-hidden="true">
        <path
          d="M69 92h22l2 17 13 4v3H54v-3l13-4Z"
          fill="var(--desk-hover)"
          strokeLinejoin="round"
        />
        <rect
          x="2"
          y="2"
          width="156"
          height="96"
          rx="8"
          strokeWidth="1.6"
          fill="var(--desk-panel)"
          strokeDasharray={confirmed ? undefined : '6 4'}
        />
        <rect
          x="8"
          y="8"
          width="144"
          height="78"
          rx="4"
          fill="var(--desk-bg)"
          stroke="var(--desk-line)"
        />
        <path d="M8 24H152" stroke="var(--desk-line)" />
        <g fill="currentColor" stroke="none">
          <circle cx="17" cy="16" r="2.1" />
          <circle cx="24" cy="16" r="2.1" />
          <circle cx="31" cy="16" r="2.1" />
          <circle className="db-led" cx="144" cy="92" r="2" />
        </g>
        <path d="M74 92h12" strokeLinecap="round" strokeWidth="2" />
      </svg>
      {auto && <span className="db-auto">Auto</span>}
      <span className="db-display">
        {confirmed ? name : 'Choose OS'}
        {activity && <small>{activity}</small>}
      </span>
    </span>
  );
}

const initial = { scale: 1, x: 0, y: 0 };
const gap = (points: Point[]) =>
  points.length === 2 ? Math.hypot(points[0].x - points[1].x, points[0].y - points[1].y) : 0;
export function DeskBoard({
  topology: t,
  slots,
  chip,
  sim,
  selected,
  selectedIndex,
  nextPart,
  osSelected,
  onOpenOS,
  running,
  storageRequired,
  select,
  baseline,
}: BoardProps) {
  const [view, setView] = useState(initial);
  const viewport = useRef<HTMLDivElement>(null);
  const pointers = useRef(new Map<number, Point>());
  const place = sim?.engineCompatible ? classifyRigPlacement(sim) : null;
  const unified = t.isUnifiedRig;
  const cpuOnly = slots.gpu && t.isCpuOnlyRig;
  const count = t.activeGpuSlots.length;
  const boardId = useId();
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  useLayoutEffect(() => {
    // A manual zoom into a single card must not hide newly added GPUs.
    setView(initial);
  }, [count, unified]);
  useLayoutEffect(() => {
    const el = viewport.current!;
    function fit() {
      if (el.clientWidth && el.clientHeight)
        setSize({ width: el.clientWidth, height: el.clientHeight });
    }
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const layout = boardLayout(size?.width ?? 870, size?.height ?? 470, count, unified);
  const { w, h, monitor, compute } = layout;
  const ramLoad = place?.ramUsedGB ?? 0;
  const diskLoad = place?.ssdUsedGB ?? 0;
  const multi = count > 1;
  const leftRail = layout.narrow ? monitor.x - 3 : w * (multi ? 0.473 : 0.396);
  const rightRail = layout.narrow ? monitor.x + 3 : w * (multi ? 0.67 : 0.604);
  const compactBank = multi && layout.narrow;
  const idle = (index: number) => !!sim?.excludedSlotIndices.includes(index);
  const activity =
    multi && sim && sim.status !== 'oom'
      ? t.activeGpuSlots.filter((card) => !idle(card.slotIndex)).length +
        '/' +
        count +
        (unified ? ' nodes active' : ' GPUs active')
      : undefined;
  const styleAt = (p: Position) => ({ left: p.x, top: p.y, width: p.width });
  function move(e: PointerEvent<HTMLDivElement>) {
    const prev = pointers.current.get(e.pointerId);
    if (!prev) return;
    const oldGap = gap([...pointers.current.values()]);
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const newGap = gap([...pointers.current.values()]);
    const x = e.clientX - prev.x,
      y = e.clientY - prev.y;
    const rect = viewport.current!.getBoundingClientRect();
    setView((v) => ({
      scale: oldGap ? Math.min(2, Math.max(0.6, (v.scale * newGap) / oldGap)) : v.scale,
      x: Math.min(rect.width * 0.6, Math.max(-rect.width * 0.6, v.x + (oldGap ? 0 : x))),
      y: Math.min(rect.height * 0.6, Math.max(-rect.height * 0.6, v.y + (oldGap ? 0 : y))),
    }));
  }
  function socket(
    kind: SlotKind,
    pos: Position,
    name: string,
    sub?: string,
    gauge?: ReactNode,
    index = 0,
  ) {
    const installed = kind === 'unified' || slots[kind];
    const isCard = kind === 'gpu' || kind === 'unified';
    const number = multi && isCard;
    const emptyCompute = kind === 'gpu' && !installed;
    const optionalStorage = kind === 'storage' && !installed && !storageRequired;
    const action = emptyCompute ? 'Choose compute' : 'Add ' + partLabels[kind];
    const device = partLabels[kind] + (number ? ' ' + (index + 1) : '');
    const label =
      kind === 'gpu' && cpuOnly
        ? 'Change compute, CPU only'
        : installed
          ? 'Edit ' + device + ', ' + name
          : action;
    const inactive = isCard && idle(index);
    const descriptionId = boardId + '-' + kind + index;
    const seated = installed && !(kind === 'gpu' && cpuOnly);
    return (
      <div
        key={kind + index}
        className={'db-part db-' + kind}
        style={styleAt(pos)}
        data-installed={seated}
        data-active={selected === kind && (kind !== 'gpu' || selectedIndex === index)}
        data-next={nextPart === kind}
        data-compact={number && layout.compact}
        data-idle={inactive}
      >
        <button
          type="button"
          className="db-slot"
          onClick={() => select(kind, index)}
          aria-label={label}
          aria-describedby={
            emptyCompute || optionalStorage || sub || gauge ? descriptionId : undefined
          }
          title={label + (sub ? ' · ' + sub : '')}
        >
          <span className="db-art" key={installed ? name : 'empty'}>
            <PartArt kind={kind} installed={seated} />
          </span>
          <span className="db-caption" style={{ width: pos.label }}>
            {installed ? (
              <>
                <strong>
                  {number && <span className="db-number">{index + 1}</span>}
                  <span>{number ? cleanShortChip(name) : name}</span>
                </strong>
                {(sub || gauge) && (
                  <span className="db-details" id={descriptionId}>
                    {sub && <small>{sub}</small>}
                    {gauge}
                  </span>
                )}
              </>
            ) : (
              <>
                <span className="db-add">
                  <DeskIcon name="plus" size={15} />
                  {action}
                </span>
                {emptyCompute && <small id={descriptionId}>GPU · Mac · AI box · CPU only</small>}
                {optionalStorage && <small id={descriptionId}>Optional</small>}
              </>
            )}
          </span>
        </button>
      </div>
    );
  }

  const deviceGauge = place && sim && sim.usableVramPoolGB > 0 && (
    <Gauge
      used={sim.totalVramUsedGB}
      total={sim.usableVramPoolGB}
      kv={sim.vramKvGB}
      baseline={baseline}
    />
  );
  const storage = socket(
    'storage',
    layout.storage,
    t.storageSpec.shortLabel,
    diskLoad ? round2(diskLoad) + ' GiB on disk' : undefined,
  );
  const addCard = count > 0 && count < MAX_GPU_SLOTS && !unified;
  return (
    <>
      <div
        className="db-viewport"
        ref={viewport}
        onPointerDown={(e) => {
          if (e.button !== 0 || (e.target as HTMLElement).closest('button,select')) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
        }}
        onPointerMove={move}
        onLostPointerCapture={(e) => pointers.current.delete(e.pointerId)}
        onPointerCancel={(e) => pointers.current.delete(e.pointerId)}
        onPointerUp={(e) => pointers.current.delete(e.pointerId)}
      >
        <div
          className="db-map"
          style={{
            width: w,
            height: h,
            transform: `translate(${view.x}px,${view.y}px) scale(${view.scale * layout.scale})`,
          }}
          data-fitted={!!size}
          data-running={running}
          data-multi={multi}
          data-narrow={layout.narrow}
        >
          <svg
            className="db-wires"
            aria-hidden="true"
            viewBox={`0 0 ${w} ${h}`}
            fill="none"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            {compute.map((p, i) => {
              // Wide pairs share a branch. On phones, route both columns up
              // the centre aisle, clear of the captions under each card.
              const peer =
                !layout.narrow && layout.columns === 2 && i % 2 === 0 ? compute[i + 1] : null;
              const lone = compactBank && p.x === monitor.x;
              const source = lone
                ? { ...p, width: 0, y: p.y - p.width * (unified ? 63 / 172 : 61 / 300) }
                : p;
              const rail = peer
                ? (p.x + peer.x) / 2
                : lone
                  ? monitor.x
                  : p.x < monitor.x
                    ? leftRail
                    : rightRail;
              const active =
                !idle(i) || (!layout.narrow && layout.columns === 2 && i % 2 === 1 && !idle(i - 1));
              return (
                <Trace
                  key={i}
                  from={source}
                  to={peer ?? monitor}
                  rail={rail}
                  lit={slots.gpu && !cpuOnly}
                  active={active}
                />
              );
            })}
            {!unified && (
              <>
                <Trace
                  from={layout.cpu}
                  to={monitor}
                  rail={compactBank ? w * 0.32 : rightRail}
                  lit={slots.cpu}
                  active
                />
                <Trace
                  from={layout.ram}
                  to={monitor}
                  rail={compactBank ? w * 0.34 : multi ? rightRail : leftRail}
                  lit={slots.ram}
                  active={ramLoad > 0}
                />
              </>
            )}
            <Trace
              from={layout.storage}
              to={monitor}
              rail={compactBank ? w * 0.67 : rightRail}
              lit={slots.storage}
              active={diskLoad > 0}
            />
          </svg>
          {count === 0 && socket('gpu', compute[0], 'CPU only', 'Change compute')}
          {t.activeGpuSlots.map((card, i) => {
            const allocation = sim?.slotAllocations.find((row) => row.slotIndex === card.slotIndex);
            const excluded = idle(card.slotIndex);
            const usage =
              !excluded &&
              (multi
                ? allocation &&
                  place && <Gauge used={allocation.allocatedGB} total={allocation.usableVramGB} />
                : deviceGauge);
            const detail = excluded
              ? 'Idle for this model'
              : multi
                ? usage
                  ? undefined
                  : card.rawVramGB + ' GB'
                : unified
                  ? t.rig.hostRamGB + ' GB unified'
                  : slots.cpu
                    ? card.hostLink.shortLabel
                    : undefined;
            return socket(
              unified ? 'unified' : 'gpu',
              compute[i],
              slotName(card),
              detail,
              usage,
              card.slotIndex,
            );
          })}
          {addCard && (
            <button
              type="button"
              className="db-more"
              aria-label="Add another GPU"
              title="Add another GPU"
              onClick={() => select('gpu', count)}
              style={
                multi
                  ? layout.narrow
                    ? { left: w * 0.835, top: monitor.y - 14.5 }
                    : { left: w * 0.23, bottom: 0 }
                  : {
                      left: compute[0].x + compute[0].width * 0.47,
                      top: compute[0].y - compute[0].width * 0.189,
                    }
              }
            >
              <DeskIcon name="plus" size={15} />
              {multi && 'Add GPU'}
            </button>
          )}
          <div
            className="db-part db-os"
            data-installed={osSelected}
            data-next={nextPart === 'os'}
            style={styleAt(monitor)}
          >
            <button
              type="button"
              onClick={onOpenOS}
              aria-label="Operating system"
              aria-description={
                osSelected
                  ? (slots.autoOS ? 'Automatically selected ' : '') +
                    t.osSpec.shortLabel +
                    (activity ? ', ' + activity : '')
                  : 'Choose an operating system'
              }
              data-os={t.osSpec.id}
              title={
                osSelected ? 'Operating system · ' + t.osSpec.shortLabel : 'Choose operating system'
              }
            >
              <Monitor
                confirmed={osSelected}
                name={t.osSpec.shortLabel}
                auto={slots.autoOS}
                activity={activity}
              />
            </button>
          </div>
          {!unified && (
            <>
              {socket(
                'cpu',
                layout.cpu,
                chip ?? t.cpuFamily.shortLabel,
                slots.cpu && slots.ram
                  ? t.ramGen.toUpperCase() + ' · ' + t.channels + ' channels'
                  : undefined,
              )}
              {socket(
                'ram',
                layout.ram,
                t.rawHostRamGB + ' GB RAM',
                slots.cpu && !sim ? t.ramGen.toUpperCase() : undefined,
                cpuOnly ? (
                  deviceGauge
                ) : ramLoad > 0 ? (
                  <Gauge used={ramLoad} total={t.usableHostRamGB} />
                ) : null,
              )}
            </>
          )}
          {storage}
        </div>
      </div>
      <div className="db-zoom desk-float">
        <button
          title="Zoom out"
          aria-label="Zoom out"
          disabled={view.scale <= 0.6}
          onClick={() => setView((v) => ({ ...v, scale: Math.max(0.6, v.scale - 0.1) }))}
        >
          <DeskIcon name="minus" size={14} />
        </button>
        <button title="Reset zoom and position" onClick={() => setView(initial)}>
          {Math.round(view.scale * 100)}%
        </button>
        <button
          title="Zoom in"
          aria-label="Zoom in"
          disabled={view.scale >= 2}
          onClick={() => setView((v) => ({ ...v, scale: Math.min(2, v.scale + 0.1) }))}
        >
          <DeskIcon name="plus" size={14} />
        </button>
        <button
          title="Fit rig to screen"
          aria-label="Fit rig to screen"
          onClick={() => setView(initial)}
        >
          <DeskIcon name="fit" size={15} />
        </button>
      </div>
    </>
  );
}
