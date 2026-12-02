import { useState } from 'react';

const BATCH_OPTS = [1, 4, 32, 64] as const;
const DIN_OPTS = [4, 16, 768] as const;
const DOUT_OPTS = [3, 16, 3072] as const;

const SVG_W = 680;
const SVG_H = 246;
const CENTER_Y = 104;

function boxSpan(n: number): number {
  if (n <= 1) return 26;
  if (n <= 3) return 54;
  if (n <= 4) return 68;
  if (n <= 6) return 92;
  if (n <= 16) return 84;
  if (n <= 18) return 102;
  if (n <= 32) return 86;
  if (n <= 64) return 104;
  if (n <= 768) return 108;
  if (n <= 896) return 122;
  return 134;
}

function formatBig(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return `${n}`;
}

export function NeuralLayerMatmulLab() {
  // Start on small, countable toy numbers so beginners can verify (4 x 4) @ (4 x 3) = (4 x 3)
  const [batch, setBatch] = useState<number>(4);
  const [dIn, setDIn] = useState<number>(4);
  const [dOut, setDOut] = useState<number>(3);
  const [triggerMismatch, setTriggerMismatch] = useState<boolean>(false);

  const mismatchDelta = dIn <= 16 ? 2 : 128;
  const shownWIn = triggerMismatch ? dIn + mismatchDelta : dIn;
  const totalParams = dIn * dOut + dOut;
  const macs = batch * dIn * dOut;

  const isToyPreset = batch === 4 && dIn === 4 && dOut === 3 && !triggerMismatch;
  const isGptPreset = batch === 32 && dIn === 768 && dOut === 3072 && !triggerMismatch;
  const isSmallGrid = batch <= 8 && shownWIn <= 8 && dOut <= 8;

  // Proportional SVG box dimensions
  const wX = boxSpan(dIn);
  const hX = boxSpan(batch);
  const wW = boxSpan(dOut);
  const hW = boxSpan(shownWIn);
  const wY = boxSpan(dOut);
  const hY = boxSpan(batch);

  // Horizontal layout centered cleanly inside 680px
  const gapOp = 54;
  const gapBeforeW = 96; // breathing room for @ and W's left row-count label
  const totalSpan = wX + gapBeforeW + wW + gapOp + wY;
  const startX = Math.max(60, Math.round((SVG_W - totalSpan) / 2) + 10);

  const xBoxX = startX;
  const xBoxY = Math.round(CENTER_Y - hX / 2);

  const wBoxX = xBoxX + wX + gapBeforeW;
  const wBoxY = Math.round(CENTER_Y - hW / 2);

  const yBoxX = wBoxX + wW + gapOp;
  const yBoxY = Math.round(CENTER_Y - hY / 2);

  const errW = Math.max(wY, 82);
  const errH = Math.max(hY, 56);
  const errY = Math.round(CENTER_Y - errH / 2);
  const yLabelTopY = triggerMismatch ? errY : yBoxY;
  const yCenterX = yBoxX + (triggerMismatch ? errW : wY) / 2;

  const atCenterX = xBoxX + wX + 20;
  const eqCenterX = wBoxX + wW + Math.round(gapOp / 2);

  const innerColor = triggerMismatch ? 'var(--color-domain-6)' : 'var(--color-accent)';
  const innerTextColor = triggerMismatch ? 'var(--color-domain-6)' : 'var(--color-accent-text)';

  // Coordinates for the matching inner-dimension connector bridge (clear below W's bottom label)
  const bridgeX1 = xBoxX + Math.round(wX / 2);
  const bridgeY1 = xBoxY + hX + 20;
  const bridgeX2 = wBoxX - 28;
  const bridgeY2 = wBoxY + Math.round(hW / 2) + 12;
  const bridgeBottomY = Math.max(xBoxY + hX, wBoxY + hW) + 42;
  const clampedBridgeY = Math.min(SVG_H - 22, Math.max(204, bridgeBottomY));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Inside a Neural Network Layer (The Golden Shape Rule)
          </span>
        </div>

        <button
          type="button"
          aria-pressed={triggerMismatch}
          onClick={() => setTriggerMismatch((v) => !v)}
          className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors"
          style={
            triggerMismatch
              ? {
                  borderColor: 'var(--color-domain-6)',
                  backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 15%, transparent)',
                  color: 'var(--color-domain-6)',
                }
              : {
                  borderColor: 'var(--color-border)',
                  backgroundColor: 'var(--color-bg)',
                  color: 'var(--color-text-muted)',
                }
          }
        >
          {triggerMismatch ? 'Fix Shape Mismatch' : 'Test Shape Mismatch Bug'}
        </button>
      </div>

      <div className="px-4 py-4 sm:px-5">
        {/* One-click Scale Presets */}
        <div className="mb-1.5 text-[11px] font-medium text-[var(--color-text-subtle)]">
          Start with the small countable toy layer, test a shape mismatch bug, then jump to real GPT layer scale!
        </div>
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Layer scale presets">
          <button
            type="button"
            aria-pressed={isToyPreset}
            onClick={() => {
              setBatch(4);
              setDIn(4);
              setDOut(3);
              setTriggerMismatch(false);
            }}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              isToyPreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
            }`}
          >
            Small Toy Layer (4×4 @ 4×3)
          </button>
          <button
            type="button"
            aria-pressed={isGptPreset}
            onClick={() => {
              setBatch(32);
              setDIn(768);
              setDOut(3072);
              setTriggerMismatch(false);
            }}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              isGptPreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
            }`}
          >
            Jump to GPT Scale (32×768 @ 768×3072)
          </button>
        </div>

        {/* Proportional Visual Matrix Boxes SVG */}
        <svg
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={
            triggerMismatch
              ? `Shape mismatch error: Input table (${batch} by ${dIn}) cannot multiply weight grid (${shownWIn} by ${dOut}) because inner dimensions ${dIn} and ${shownWIn} do not match.`
              : `Proportional matrix multiplication diagram: Input table (${batch} by ${dIn}) times Weight grid (${dIn} by ${dOut}) equals Output table (${batch} by ${dOut}).`
          }
        >
          {/* ---- INPUT TABLE X ---- */}
          <text
            x={xBoxX + wX / 2}
            y={xBoxY - 22}
            textAnchor="middle"
            fontSize="11"
            fontWeight="700"
            fill="var(--color-domain-3)"
          >
            Input Table X
          </text>
          <text
            x={xBoxX + wX / 2}
            y={xBoxY - 8}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            ({batch}, {dIn})
          </text>

          {/* Left outer dim label: Batch rows */}
          <text
            x={xBoxX - 8}
            y={xBoxY + hX / 2 + 4}
            textAnchor="end"
            fontSize="10"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-3)"
          >
            {batch} rows
          </text>

          {/* X box */}
          <rect
            x={xBoxX}
            y={xBoxY}
            width={wX}
            height={hX}
            rx={5}
            fill="var(--color-domain-3)"
            fillOpacity={0.12}
            stroke="var(--color-domain-3)"
            strokeWidth="1.8"
          />

          {/* Draw real countable cells for small toy sizes, or sleek row texture for GPT scale */}
          {isSmallGrid ? (
            <g>
              {/* Highlight Row 1 to show one example vector */}
              <rect
                x={xBoxX + 1}
                y={xBoxY + 1}
                width={wX - 2}
                height={hX / batch - 1}
                rx={3}
                fill="var(--color-domain-3)"
                fillOpacity={0.28}
              />
              {Array.from({ length: batch - 1 }).map((_, r) => (
                <line
                  key={`xr-${r}`}
                  x1={xBoxX}
                  x2={xBoxX + wX}
                  y1={xBoxY + ((r + 1) * hX) / batch}
                  y2={xBoxY + ((r + 1) * hX) / batch}
                  stroke="var(--color-domain-3)"
                  strokeOpacity={0.4}
                  strokeWidth="1"
                />
              ))}
              {Array.from({ length: dIn - 1 }).map((_, c) => (
                <line
                  key={`xc-${c}`}
                  x1={xBoxX + ((c + 1) * wX) / dIn}
                  x2={xBoxX + ((c + 1) * wX) / dIn}
                  y1={xBoxY}
                  y2={xBoxY + hX}
                  stroke="var(--color-domain-3)"
                  strokeOpacity={0.4}
                  strokeWidth="1"
                />
              ))}
            </g>
          ) : (
            <g>
              <rect
                x={xBoxX + 2}
                y={xBoxY + 4}
                width={wX - 4}
                height={10}
                rx={2}
                fill="var(--color-domain-3)"
                fillOpacity={0.35}
              />
              {[0.32, 0.54, 0.76].map((frac) => (
                <line
                  key={`xstripe-${frac}`}
                  x1={xBoxX + 4}
                  x2={xBoxX + wX - 4}
                  y1={xBoxY + hX * frac}
                  y2={xBoxY + hX * frac}
                  stroke="var(--color-domain-3)"
                  strokeOpacity={0.32}
                  strokeDasharray="3 3"
                />
              ))}
            </g>
          )}

          {/* Bottom inner dim highlight on X */}
          <line
            x1={xBoxX + 2}
            x2={xBoxX + wX - 2}
            y1={xBoxY + hX}
            y2={xBoxY + hX}
            stroke={innerColor}
            strokeWidth="3.5"
            strokeLinecap="round"
          />
          <text
            x={xBoxX + wX / 2}
            y={xBoxY + hX + 15}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={innerTextColor}
          >
            {dIn} cols
          </text>

          {/* ---- @ OPERATOR ---- */}
          <text
            x={atCenterX}
            y={CENTER_Y + 6}
            textAnchor="middle"
            fontSize="20"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text-muted)"
          >
            @
          </text>

          {/* ---- WEIGHT GRID W ---- */}
          <text
            x={wBoxX + wW / 2}
            y={wBoxY - 22}
            textAnchor="middle"
            fontSize="11"
            fontWeight="700"
            fill={triggerMismatch ? 'var(--color-domain-6)' : 'var(--color-accent-text)'}
          >
            Weight Grid W
          </text>
          <text
            x={wBoxX + wW / 2}
            y={wBoxY - 8}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            ({shownWIn}, {dOut})
          </text>

          {/* W box */}
          <rect
            x={wBoxX}
            y={wBoxY}
            width={wW}
            height={hW}
            rx={5}
            fill={innerColor}
            fillOpacity={0.12}
            stroke={innerColor}
            strokeWidth="1.8"
          />

          {/* Draw countable cells for small toy sizes */}
          {isSmallGrid ? (
            <g>
              {/* Highlight Column 1 (Neuron 1 weights) */}
              <rect
                x={wBoxX + 1}
                y={wBoxY + 1}
                width={wW / dOut - 1}
                height={hW - 2}
                rx={3}
                fill={innerColor}
                fillOpacity={0.22}
              />
              {/* Highlight extra unmatched rows in red when mismatched */}
              {triggerMismatch && (
                <rect
                  x={wBoxX + 1}
                  y={wBoxY + (dIn * hW) / shownWIn}
                  width={wW - 2}
                  height={((shownWIn - dIn) * hW) / shownWIn - 1}
                  rx={2}
                  fill="var(--color-domain-6)"
                  fillOpacity={0.32}
                />
              )}
              {Array.from({ length: shownWIn - 1 }).map((_, r) => (
                <line
                  key={`wr-${r}`}
                  x1={wBoxX}
                  x2={wBoxX + wW}
                  y1={wBoxY + ((r + 1) * hW) / shownWIn}
                  y2={wBoxY + ((r + 1) * hW) / shownWIn}
                  stroke={innerColor}
                  strokeOpacity={0.4}
                  strokeWidth="1"
                />
              ))}
              {Array.from({ length: dOut - 1 }).map((_, c) => (
                <line
                  key={`wc-${c}`}
                  x1={wBoxX + ((c + 1) * wW) / dOut}
                  x2={wBoxX + ((c + 1) * wW) / dOut}
                  y1={wBoxY}
                  y2={wBoxY + hW}
                  stroke={innerColor}
                  strokeOpacity={0.4}
                  strokeWidth="1"
                />
              ))}
            </g>
          ) : (
            <g>
              <rect
                x={wBoxX + 4}
                y={wBoxY + 2}
                width={10}
                height={hW - 4}
                rx={2}
                fill={innerColor}
                fillOpacity={0.3}
              />
              {[0.32, 0.56, 0.78].map((frac) => (
                <line
                  key={`wstripe-${frac}`}
                  x1={wBoxX + wW * frac}
                  x2={wBoxX + wW * frac}
                  y1={wBoxY + 4}
                  y2={wBoxY + hW - 4}
                  stroke={innerColor}
                  strokeOpacity={0.28}
                  strokeDasharray="3 3"
                />
              ))}
            </g>
          )}

          {/* Left inner dim highlight on W */}
          <line
            x1={wBoxX}
            x2={wBoxX}
            y1={wBoxY + 2}
            y2={wBoxY + hW - 2}
            stroke={innerColor}
            strokeWidth="3.5"
            strokeLinecap="round"
          />
          <text
            x={wBoxX - 7}
            y={wBoxY + hW / 2 + 4}
            textAnchor="end"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={innerTextColor}
          >
            {shownWIn} rows
          </text>

          {/* Bottom outer dim label on W: output neurons */}
          <text
            x={wBoxX + wW / 2}
            y={wBoxY + hW + 15}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-5)"
          >
            {dOut} cols
          </text>

          {/* ---- INNER DIMENSION CONNECTOR BRIDGE ---- */}
          <path
            d={`M ${bridgeX1} ${bridgeY1} L ${bridgeX1} ${clampedBridgeY} L ${bridgeX2} ${clampedBridgeY} L ${bridgeX2} ${bridgeY2}`}
            fill="none"
            stroke={innerColor}
            strokeWidth="1.6"
            strokeDasharray={triggerMismatch ? '4 3' : undefined}
          />
          <rect
            x={Math.round((bridgeX1 + bridgeX2) / 2) - 96}
            y={clampedBridgeY - 11}
            width={192}
            height={22}
            rx={11}
            fill="var(--color-bg-elevated)"
            stroke={innerColor}
            strokeWidth="1.3"
          />
          <text
            x={Math.round((bridgeX1 + bridgeX2) / 2)}
            y={clampedBridgeY + 4}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={innerTextColor}
          >
            {triggerMismatch
              ? `Clash! ${dIn} ≠ ${shownWIn} (Mismatch)`
              : `Inner Match: ${dIn} = ${dIn} (Cancels!)`}
          </text>

          {/* ---- = OPERATOR ---- */}
          <text
            x={eqCenterX}
            y={CENTER_Y + 6}
            textAnchor="middle"
            fontSize="20"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text-muted)"
          >
            =
          </text>

          {/* ---- OUTPUT TABLE Y ---- */}
          <text
            x={yCenterX}
            y={yLabelTopY - 22}
            textAnchor="middle"
            fontSize="11"
            fontWeight="700"
            fill={triggerMismatch ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
          >
            {triggerMismatch ? 'Shape Error!' : 'Output Table Y'}
          </text>
          <text
            x={yCenterX}
            y={yLabelTopY - 8}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={triggerMismatch ? 'var(--color-domain-6)' : 'var(--color-text)'}
          >
            {triggerMismatch ? 'Cannot Multiply' : `(${batch}, ${dOut})`}
          </text>

          {triggerMismatch ? (
            <g>
              <rect
                x={yBoxX}
                y={errY}
                width={errW}
                height={errH}
                rx={5}
                fill="var(--color-domain-6)"
                fillOpacity={0.1}
                stroke="var(--color-domain-6)"
                strokeWidth="1.8"
                strokeDasharray="5 3"
              />
              <text
                x={yBoxX + errW / 2}
                y={errY + errH / 2 - 2}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill="var(--color-domain-6)"
              >
                {dIn} ≠ {shownWIn}
              </text>
              <text
                x={yBoxX + errW / 2}
                y={errY + errH / 2 + 13}
                textAnchor="middle"
                fontSize="9.5"
                fill="var(--color-text-muted)"
              >
                Row/Col clash
              </text>
            </g>
          ) : (
            <g>
              <rect
                x={yBoxX}
                y={yBoxY}
                width={wY}
                height={hY}
                rx={5}
                fill="var(--color-domain-4)"
                fillOpacity={0.14}
                stroke="var(--color-domain-4)"
                strokeWidth="1.8"
              />
              {isSmallGrid ? (
                <g>
                  {/* Highlight output cell (Row 1, Col 1) */}
                  <rect
                    x={yBoxX + 1}
                    y={yBoxY + 1}
                    width={wY / dOut - 1}
                    height={hY / batch - 1}
                    rx={3}
                    fill="var(--color-domain-4)"
                    fillOpacity={0.45}
                  />
                  {Array.from({ length: batch - 1 }).map((_, r) => (
                    <line
                      key={`yr-${r}`}
                      x1={yBoxX}
                      x2={yBoxX + wY}
                      y1={yBoxY + ((r + 1) * hY) / batch}
                      y2={yBoxY + ((r + 1) * hY) / batch}
                      stroke="var(--color-domain-4)"
                      strokeOpacity={0.4}
                      strokeWidth="1"
                    />
                  ))}
                  {Array.from({ length: dOut - 1 }).map((_, c) => (
                    <line
                      key={`yc-${c}`}
                      x1={yBoxX + ((c + 1) * wY) / dOut}
                      x2={yBoxX + ((c + 1) * wY) / dOut}
                      y1={yBoxY}
                      y2={yBoxY + hY}
                      stroke="var(--color-domain-4)"
                      strokeOpacity={0.4}
                      strokeWidth="1"
                    />
                  ))}
                </g>
              ) : (
                <rect
                  x={yBoxX + 4}
                  y={yBoxY + 4}
                  width={12}
                  height={10}
                  rx={2}
                  fill="var(--color-domain-4)"
                  fillOpacity={0.5}
                />
              )}
              <text
                x={yBoxX + wY / 2}
                y={yBoxY + hY + 15}
                textAnchor="middle"
                fontSize="10"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                {batch} × {dOut} outputs
              </text>
            </g>
          )}
        </svg>

        {/* Compact Live Readout Strip */}
        <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Output Table Shape
            </span>
            <span
              className="mt-0.5 block font-mono text-sm font-bold"
              style={{ color: triggerMismatch ? 'var(--color-domain-6)' : 'var(--color-domain-4)' }}
            >
              {triggerMismatch ? 'Shape Mismatch!' : `(${batch}, ${dOut})`}
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Layer Weights (+ Bias)
            </span>
            <span className="mt-0.5 block font-mono text-sm font-bold text-[var(--color-text)]">
              {triggerMismatch ? 'Invalid Grid' : `${formatBig(totalParams)} params`}
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Parallel Multiply-Adds
            </span>
            <span className="mt-0.5 block font-mono text-sm font-bold text-[var(--color-accent-text)]">
              {triggerMismatch ? 'Blocked' : `${formatBig(macs)} ops`}
            </span>
          </div>
        </div>

        {/* Interactive dimension pickers */}
        <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div>
            <span className="mb-1.5 block font-medium text-[var(--color-text)]">
              Batch Examples (<span className="font-mono text-[var(--color-domain-3)]">B</span>)
            </span>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Batch size options">
              {BATCH_OPTS.map((v) => (
                <button
                  key={`b-${v}`}
                  type="button"
                  aria-pressed={batch === v}
                  onClick={() => setBatch(v)}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 font-mono text-xs transition-colors ${
                    batch === v
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {v}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="mb-1.5 block font-medium text-[var(--color-text)]">
              Input Features (<span className="font-mono text-[var(--color-accent-text)]">d_in</span>)
            </span>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Input feature count options">
              {DIN_OPTS.map((v) => (
                <button
                  key={`in-${v}`}
                  type="button"
                  aria-pressed={dIn === v}
                  onClick={() => {
                    setDIn(v);
                    setTriggerMismatch(false);
                  }}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 font-mono text-xs transition-colors ${
                    dIn === v
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {v}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="mb-1.5 block font-medium text-[var(--color-text)]">
              Output Neurons (<span className="font-mono text-[var(--color-domain-5)]">d_out</span>)
            </span>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Output neuron count options">
              {DOUT_OPTS.map((v) => (
                <button
                  key={`out-${v}`}
                  type="button"
                  aria-pressed={dOut === v}
                  onClick={() => setDOut(v)}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 font-mono text-xs transition-colors ${
                    dOut === v
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {v}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Reactive Takeaway Banner */}
        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {triggerMismatch ? (
            <>
              <strong className="text-[var(--color-domain-6)]">Shape Mismatch Error!</strong> Each row of Input Table{' '}
              <strong className="text-[var(--color-text)]">X</strong> holds{' '}
              <span className="font-mono font-semibold text-[var(--color-text)]">{dIn}</span> numbers, so each column of
              Weight Grid <strong className="text-[var(--color-text)]">W</strong> must have exactly{' '}
              <span className="font-mono font-semibold text-[var(--color-text)]">{dIn}</span> rows to pair up
              one-to-one. Because <span className="font-mono">{dIn} ≠ {shownWIn}</span>, the extra{' '}
              <span className="font-mono">{mismatchDelta}</span> weight rows have nothing to multiply! Click{' '}
              <strong className="text-[var(--color-text)]">Fix Shape Mismatch</strong> to align them again.
            </>
          ) : macs <= 1000 ? (
            <>
              <strong className="text-[var(--color-text)]">Count it by eye!</strong> Multiplying{' '}
              <span className="font-mono font-semibold text-[var(--color-text)]">({batch}, {dIn})</span> @{' '}
              <span className="font-mono font-semibold text-[var(--color-text)]">({dIn}, {dOut})</span> matches the
              inner <span className="font-mono font-semibold text-[var(--color-accent-text)]">{dIn}</span>s and leaves a{' '}
              <span className="font-mono font-semibold text-[var(--color-domain-4)]">({batch}, {dOut})</span> output
              table ({batch} examples × {dOut} output scores = {macs} total multiply-adds). Now click{' '}
              <strong className="text-[var(--color-accent-text)]">Jump to GPT Scale</strong> to see why AI runs on
              GPUs!
            </>
          ) : (
            <>
              <strong className="text-[var(--color-text)]">Why GPUs love matrix multiplication:</strong> Instead of
              looping over {batch} examples one by one, a single batched multiply{' '}
              <span className="font-mono font-semibold text-[var(--color-text)]">
                ({batch}, {dIn}) @ ({dIn}, {dOut})
              </span>{' '}
              matches the inner <span className="font-mono font-semibold text-[var(--color-accent-text)]">{dIn}</span>s
              and blasts through all{' '}
              <strong className="text-[var(--color-accent-text)]">{formatBig(macs)}</strong> multiply-adds in parallel
              to produce <span className="font-mono font-semibold text-[var(--color-domain-4)]">({batch}, {dOut})</span>
              !
            </>
          )}
        </div>
      </div>
    </div>
  );
}
