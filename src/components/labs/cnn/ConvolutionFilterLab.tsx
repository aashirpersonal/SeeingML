import { useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import {
  convolveValid,
  formatKernelWeight,
  getConvolutionBreakdown,
  IMAGE_PRESETS,
  KERNEL_PRESETS,
  type ImagePresetKey,
  type KernelPresetKey,
} from '@lib/utils/cnn';
import './convolution-filter.css';

type Tool = 'move' | 1 | 8;
type Cell = { r: number; c: number };
type Selection = Cell & { pass: 1 | 2 };
const initial: Selection = { pass: 1, r: 1, c: 1 };
const clamp = (n: number, max: number) => Math.max(0, Math.min(max, n));
const signed = (n: number) => (n > 0 ? '+' + n : String(n).replace('-', '−'));
const direction = (n: number) => (n > 0 ? 'positive' : n < 0 ? 'negative' : 'zero');

function arrowKey(e: KeyboardEvent, { r, c }: Cell, side: number) {
  if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.key)) return;
  e.preventDefault();
  return {
    r: clamp(r + Number(e.key === 'ArrowDown') - Number(e.key === 'ArrowUp'), side - 1),
    c: clamp(c + Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft'), side - 1),
  };
}

function WindowFrame({ r, c, span, side }: Cell & { span: number; side: number }) {
  return (
    <span
      className="conv-window"
      data-span={span}
      aria-hidden="true"
      style={{
        left: (100 * c) / side + '%',
        top: (100 * r) / side + '%',
        width: (100 * span) / side + '%',
        height: (100 * span) / side + '%',
      }}
    />
  );
}

function pixelAt(e: PointerEvent<HTMLDivElement>) {
  const box = e.currentTarget.getBoundingClientRect();
  return {
    r: clamp(Math.floor((6 * (e.clientY - box.top)) / box.height), 5),
    c: clamp(Math.floor((6 * (e.clientX - box.left)) / box.width), 5),
  };
}

export function ConvolutionFilterLab() {
  const [image, setImage] = useState(IMAGE_PRESETS.vertical.grid);
  const [kernel, setKernel] = useState<KernelPresetKey>('vertEdge');
  const [tool, setTool] = useState<Tool>('move');
  const [focus, setFocus] = useState(initial);
  const [cursor, setCursor] = useState<Cell>({ r: 2, c: 2 });
  const stroke = useRef<{ id: number; from: Cell; offset: Cell; moved: boolean } | null>(null);

  const preset = Object.entries(IMAGE_PRESETS).find(([, item]) => image === item.grid)?.[0];
  const { pass, r, c } = focus;
  const side = pass === 1 ? 4 : 2;
  const blur = kernel === 'blur';
  const weights = KERNEL_PRESETS[kernel].weights;
  // convolveValid rounds to tenths. Carry integer sums for blur so neither pass
  // uses rounded averages. The two denominators are 9 and 9 × 9.
  const factors = blur ? weights.map((row) => row.map(() => 1)) : weights;
  const first = convolveValid(image, factors);
  const second = convolveValid(first, factors);
  const { pairs, sum } = getConvolutionBreakdown(pass === 1 ? image : first, factors, r, c);
  const divisor = blur ? 9 ** pass : 1;
  const score = blur ? (sum / divisor).toFixed(1) : signed(sum);
  const positiveSide = pairs.reduce((n, p) => n + (p.weight > 0 ? p.pixel : 0), 0);
  const negativeSide = positiveSide - sum;
  const sides = kernel === 'vertEdge' ? 'Right − left' : 'Top − bottom';
  const formula = blur
    ? sum + ' ÷ ' + divisor + (sum % divisor ? ' ≈ ' : ' = ')
    : positiveSide + ' − ' + (negativeSide < 0 ? '(' + negativeSide + ')' : negativeSide) + ' = ';

  function reset() {
    setImage(IMAGE_PRESETS.vertical.grid);
    setKernel('vertEdge');
    setTool('move');
    setCursor({ r: 2, c: 2 });
    setFocus(initial);
  }

  function step(delta: number) {
    const index = (r * side + c + delta + side * side) % (side * side);
    setFocus({ pass, r: Math.floor(index / side), c: index % side });
  }

  function center(cell: Cell) {
    setFocus({ pass: 1, r: clamp(cell.r - 1, 3), c: clamp(cell.c - 1, 3) });
  }

  function paint(to: Cell, from = to) {
    if (tool === 'move') return;
    setCursor(to);
    // Fill every crossed pixel even when the pointer skips a cell.
    const steps = Math.max(1, Math.abs(to.r - from.r), Math.abs(to.c - from.c));
    setImage((prev) => {
      const copy = prev.map((row) => [...row]);
      for (let i = 0; i <= steps; i++) {
        const row = Math.round(from.r + ((to.r - from.r) * i) / steps);
        const col = Math.round(from.c + ((to.c - from.c) * i) / steps);
        copy[row][col] = tool;
      }
      return copy;
    });
  }

  function begin(e: PointerEvent<HTMLDivElement>) {
    if (!e.isPrimary || e.button !== 0) return;
    const from = pixelAt(e);
    const inside = pass === 1 && from.r >= r && from.r < r + 3 && from.c >= c && from.c < c + 3;
    const offset = inside ? { r: from.r - r, c: from.c - c } : { r: 1, c: 1 };
    e.currentTarget.setPointerCapture(e.pointerId);
    stroke.current = { id: e.pointerId, from, offset, moved: false };
    if (tool !== 'move') paint(from);
    else if (!inside) center(from);
  }

  function drag(e: PointerEvent<HTMLDivElement>) {
    const active = stroke.current;
    if (!active || e.pointerId !== active.id) return;
    const to = pixelAt(e);
    if (to.r === active.from.r && to.c === active.from.c) return;
    if (tool === 'move') {
      setFocus({
        pass: 1,
        r: clamp(to.r - active.offset.r, 3),
        c: clamp(to.c - active.offset.c, 3),
      });
    } else paint(to, active.from);
    active.moved = true;
    active.from = to;
  }

  function featureMap(layer: 1 | 2, values: number[][]) {
    const size = values.length;
    return (
      <div className="conv-figure">
        <strong>
          Map {layer} · {size}×{size}
        </strong>
        <div
          className="conv-grid conv-map"
          style={{ gridTemplateColumns: 'repeat(' + size + ',1fr)' }}
          role="group"
          aria-label={'Feature map ' + layer}
        >
          {values.map((row, y) =>
            row.map((value, x) => {
              const selected = layer === pass && r === y && c === x;
              const text = blur ? (value / 9 ** layer).toFixed(1) : signed(value);
              const strength = Math.abs(value) / (blur ? 8 * 9 ** layer : layer === 1 ? 21 : 126);
              return (
                <button
                  key={y * size + x}
                  type="button"
                  data-tone={direction(value)}
                  aria-label={`Map ${layer}, row ${y + 1}, column ${x + 1}, score ${text}`}
                  aria-pressed={selected}
                  tabIndex={selected || (layer !== pass && y === 0 && x === 0) ? 0 : -1}
                  style={{
                    background: `color-mix(in srgb, var(--tone) ${value ? 12 + 24 * strength : 0}%, var(--color-bg-elevated))`,
                  }}
                  onClick={() => setFocus({ pass: layer, r: y, c: x })}
                  onKeyDown={(e) => {
                    const next = arrowKey(e, { r: y, c: x }, size);
                    if (!next) return;
                    setFocus({ pass: layer, ...next });
                    e.currentTarget.parentElement
                      ?.querySelectorAll('button')
                      [next.r * size + next.c].focus();
                  }}
                >
                  {text}
                </button>
              );
            }),
          )}
          {layer === 1 && pass === 2 && <WindowFrame r={r} c={c} span={3} side={4} />}
        </div>
      </div>
    );
  }

  const edit = tool !== 'move';
  const inputFocus = edit ? cursor : { r: r + pass, c: c + pass };
  return (
    <div className="conv-lab not-prose">
      <div className="conv-head">
        <strong>Slide a 3×3 filter</strong>
        <button type="button" onClick={reset}>
          Reset
        </button>
      </div>

      <div className="conv-tools">
        <label>
          Image
          <select
            value={preset ?? 'custom'}
            onChange={(e) => setImage(IMAGE_PRESETS[e.target.value as ImagePresetKey].grid)}
          >
            {!preset && (
              <option value="custom" disabled>
                Painted pixels
              </option>
            )}
            {Object.entries(IMAGE_PRESETS).map(([key, p]) => (
              <option value={key} key={key}>
                {p.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Filter
          <select value={kernel} onChange={(e) => setKernel(e.target.value as KernelPresetKey)}>
            {Object.entries(KERNEL_PRESETS).map(([key, p]) => (
              <option value={key} key={key}>
                {p.label}
              </option>
            ))}
          </select>
        </label>
        <div role="group" aria-label="Image tool">
          {(['move', 1, 8] as const).map((t) => (
            <button
              type="button"
              key={t}
              aria-pressed={tool === t}
              onClick={() => {
                setTool(t);
                if (t === 'move' && pass === 2) center(inputFocus);
              }}
            >
              {t === 'move' ? 'Move' : 'Paint ' + t}
            </button>
          ))}
        </div>
      </div>

      <div className="conv-stage">
        <div className="conv-instructions">
          {edit
            ? 'Drag to paint or use arrow keys and Space. 1 is dark and 8 is bright.'
            : 'Drag the window, use arrow keys or select a cell in either map.'}
        </div>
        <div className="conv-flow">
          <div className="conv-figure">
            <strong>Image · 6×6</strong>
            <div
              className="conv-grid conv-pixels"
              role="group"
              aria-label="Input pixels"
              data-edit={edit}
              onPointerDown={begin}
              onPointerMove={drag}
              onPointerUp={(e) => {
                const active = stroke.current;
                if (active?.id !== e.pointerId) return;
                drag(e);
                if (!edit && !active.moved) center(active.from);
                stroke.current = null;
              }}
              onLostPointerCapture={(e) => {
                if (stroke.current?.id === e.pointerId) stroke.current = null;
              }}
            >
              {image.map((row, y) =>
                row.map((pixel, x) => (
                  <button
                    key={y * 6 + x}
                    type="button"
                    data-pixel={pixel}
                    aria-label={`Input row ${y + 1}, column ${x + 1}, brightness ${pixel}`}
                    tabIndex={y === inputFocus.r && x === inputFocus.c ? 0 : -1}
                    onClick={(e) => {
                      if (e.detail === 0) edit ? paint({ r: y, c: x }) : center({ r: y, c: x });
                    }}
                    onKeyDown={(e) => {
                      const next = arrowKey(e, edit ? { r: y, c: x } : inputFocus, 6);
                      if (!next) return;
                      if (edit) setCursor(next);
                      else {
                        next.r = clamp(next.r - 1, 3) + 1;
                        next.c = clamp(next.c - 1, 3) + 1;
                        center(next);
                      }
                      e.currentTarget.parentElement
                        ?.querySelectorAll('button')
                        [next.r * 6 + next.c].focus();
                    }}
                  >
                    {pixel}
                  </button>
                )),
              )}
              <WindowFrame r={r} c={c} span={pass === 1 ? 3 : 5} side={6} />
            </div>
          </div>
          <div className="conv-figure">
            <strong>Filter · 3×3</strong>
            <div className="conv-grid conv-kernel">
              {weights.flat().map((weight, i) => (
                <span key={i} data-tone={direction(weight)}>
                  {formatKernelWeight(weight)}
                </span>
              ))}
            </div>
          </div>
          {featureMap(1, first)}
          {featureMap(2, second)}
        </div>

        <div className="conv-step">
          <button type="button" onClick={() => step(-1)} aria-label="Previous cell">
            ←
          </button>
          <span>
            Map {pass} · Row {r + 1}, col {c + 1}
          </span>
          <button type="button" onClick={() => step(1)} aria-label="Next cell">
            →
          </button>
        </div>
      </div>

      <div className="conv-math">
        <div className="conv-score" role="status" aria-atomic="true">
          <span className="sr-only">
            Map {pass}, row {r + 1}, column {c + 1}.{' '}
          </span>
          <span>{blur ? 'Average' : sides}</span>
          <strong>
            {formula}
            <b data-tone={direction(sum)}>{score}</b>
          </strong>
        </div>
        <div className="conv-products">
          {pairs.map(({ pixel, product, weight }, i) => (
            <div key={i}>
              <span>
                {blur && pass === 2 ? pixel + '/9' : pixel} ×{' '}
                {blur ? '1/9' : weight < 0 ? '(−1)' : weight}
              </span>
              <b data-tone={direction(product)}>
                = {blur ? pixel + '/' + divisor : signed(product)}
              </b>
            </div>
          ))}
        </div>
        <div className="conv-explain">
          {pass === 2
            ? 'Map 2 filters a 3×3 patch of Map 1. Its inputs span the outlined 5×5 part of the image.'
            : blur
              ? 'Each pixel contributes one ninth of its value. Only the displayed averages are rounded.'
              : sum === 0
                ? 'The two sides have equal totals. Their contributions cancel, even if the pixels differ.'
                : `The ${kernel === 'vertEdge' ? (sum > 0 ? 'right' : 'left') : sum > 0 ? 'top' : 'bottom'} side is brighter by ${Math.abs(sum)} in total. The middle ${kernel === 'vertEdge' ? 'column' : 'row'} has zero weight.`}
        </div>
      </div>
    </div>
  );
}
