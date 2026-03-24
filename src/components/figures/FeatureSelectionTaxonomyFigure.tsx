import { useEffect } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, RoundedRect, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// ── Flow item types ───────────────────────────────────────────────────────────
type BoxStyle = 'normal' | 'selected' | 'muted';
interface FlowBox { kind: 'box'; label: string; sub?: string; style: BoxStyle }
interface FlowArrow { kind: 'arrow'; label?: string; feedback?: boolean }
type FlowItem = FlowBox | FlowArrow;

interface ColumnDef {
  header: string;
  subHeader: string;
  items: FlowItem[];
  animStart: number; // 0→1 global progress when this column starts appearing
  animEnd: number;
}

const COLUMNS: ColumnDef[] = [
  {
    header: 'Filter',
    subHeader: 'Fast · Model-agnostic · No interactions',
    animStart: 0.00,
    animEnd: 0.60,
    items: [
      { kind: 'box',   label: 'All candidate features',     style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Score each independently', sub: 'Pearson / MI / χ²', style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Rank by score',             style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Apply threshold',           style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Selected features',         style: 'selected' },
    ],
  },
  {
    header: 'Wrapper',
    subHeader: 'Slow · Model-specific · Interaction-aware',
    animStart: 0.30,
    animEnd: 0.80,
    items: [
      { kind: 'box',   label: 'Candidate features',        style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Pick a subset',             style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Train model on subset',     style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Measure validation score',  style: 'normal' },
      { kind: 'arrow', feedback: true, label: 'try next subset' },
      { kind: 'box',   label: 'Best subset',               style: 'selected' },
    ],
  },
  {
    header: 'Embedded',
    subHeader: 'Efficient · Model-integrated · Training-time',
    animStart: 0.55,
    animEnd: 1.00,
    items: [
      { kind: 'box',   label: 'All features',              style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Train model', sub: 'selection happens here', style: 'normal' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Zero-weight features removed', style: 'muted' },
      { kind: 'arrow' },
      { kind: 'box',   label: 'Selected features',         style: 'selected' },
    ],
  },
];

export default function FeatureSelectionTaxonomyFigure({ width, height, colors, animate }: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start = useStore((s) => s.start);
  const reset = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  // ── Layout ──────────────────────────────────────────────────────────────────
  const colW = width / 3;
  const colPad = Math.max(16, colW * 0.08);
  const boxW = colW - colPad * 2;
  const boxH = Math.max(32, height * 0.075);
  const arrowH = Math.max(18, height * 0.045);
  const headerH = Math.max(44, height * 0.11);
  const fszHeader = Math.max(12, width * 0.018);
  const fszSub    = Math.max(9,  width * 0.014);
  const fszBox    = Math.max(10, width * 0.016);
  const fszBoxSub = Math.max(9,  width * 0.013);
  const fszFeedback = Math.max(8, width * 0.012);

  // Compute vertical positions of each item in a column
  function itemPositions(items: FlowItem[]): number[] {
    const positions: number[] = [];
    let y = headerH;
    for (const item of items) {
      positions.push(y);
      if (item.kind === 'box') {
        const hasSubLine = (item as FlowBox).sub !== undefined;
        y += (hasSubLine ? boxH + 10 : boxH) + 4;
      } else {
        y += arrowH;
      }
    }
    return positions;
  }

  function renderArrowhead(x: number, y: number, opacity: number) {
    const aw = 6;
    const ah = 7;
    return (
      <polygon
        points={`${x},${y} ${x - aw},${y - ah} ${x + aw},${y - ah}`}
        fill={colors.textSubtle}
        opacity={opacity}
      />
    );
  }

  function renderColumn(col: ColumnDef, colIndex: number) {
    const colX = colIndex * colW;
    const positions = itemPositions(col.items);
    const colProgress = ease.outCubic(localProgress(col.animStart, col.animEnd, progress));

    // Stagger items within the column
    const numItems = col.items.length;
    const itemDelay = 0.08;
    const firstItemFade = ease.outCubic(localProgress(0.05, 0.30, colProgress));

    // Header
    const headerP = ease.outCubic(localProgress(0.00, 0.20, colProgress));

    const elements: React.ReactNode[] = [];

    // Column header
    elements.push(
      <g key="header" opacity={headerP}>
        <HaloText
          x={colX + colW / 2} y={headerH * 0.38}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={fszHeader} textAnchor="middle"
        >
          {col.header}
        </HaloText>
        <HaloText
          x={colX + colW / 2} y={headerH * 0.70}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fszSub} textAnchor="middle"
        >
          {col.subHeader}
        </HaloText>
      </g>
    );

    col.items.forEach((item, i) => {
      const itemStart = i * itemDelay / numItems;
      const itemEnd = itemStart + 0.4;
      const itemP = ease.outCubic(localProgress(itemStart, Math.min(1, itemEnd), colProgress));
      const y = positions[i] ?? 0;
      const cx = colX + colW / 2;

      if (item.kind === 'box') {
        const box = item as FlowBox;
        const isSelected = box.style === 'selected';
        const isMuted = box.style === 'muted';
        const bx = colX + colPad;
        const bh = box.sub ? boxH + 10 : boxH;

        elements.push(
          <g key={`box-${i}`} opacity={itemP}>
            <RoundedRect
              x={bx} y={y}
              width={boxW} height={bh}
              fill={colors.bgElevated}
              stroke={isSelected ? colors.accent : colors.border}
              strokeWidth={isSelected ? 2 : 1}
              rx={6}
            />
            <HaloText
              x={cx} y={y + (box.sub ? boxH / 2 - 4 : bh / 2)}
              fill={isMuted ? colors.textSubtle : colors.text}
              bg={colors.bgElevated}
              fontSize={fszBox} textAnchor="middle"
              dominantBaseline="middle"
            >
              {box.label}
            </HaloText>
            {box.sub && (
              <HaloText
                x={cx} y={y + boxH / 2 + 10}
                fill={colors.textSubtle}
                bg={colors.bgElevated}
                fontSize={fszBoxSub} textAnchor="middle"
                dominantBaseline="middle"
              >
                {box.sub}
              </HaloText>
            )}
          </g>
        );
      } else {
        const arrow = item as FlowArrow;
        const prevBoxPos = positions[i - 1] ?? 0;
        const prevItem = col.items[i - 1];
        const prevBoxH = prevItem?.kind === 'box'
          ? ((prevItem as FlowBox).sub ? boxH + 10 : boxH)
          : boxH;
        const arrowTopY = prevBoxPos + prevBoxH + 4;
        const arrowBotY = y + arrowH;

        if (arrow.feedback) {
          // Feedback arrow: goes left, up alongside column, and back to "Pick a subset" (item index 2)
          const loopTargetY = positions[2] ?? 0;
          const loopX = colX + colPad - 12;
          elements.push(
            <g key={`arrow-${i}`} opacity={firstItemFade}>
              {/* Down from measure box */}
              <line
                x1={cx} y1={arrowTopY}
                x2={cx} y2={arrowBotY - arrowH * 0.3}
                stroke={colors.textSubtle} strokeWidth={1.2}
              />
              {/* Left */}
              <line
                x1={cx} y1={arrowBotY - arrowH * 0.3}
                x2={loopX} y2={arrowBotY - arrowH * 0.3}
                stroke={colors.textSubtle} strokeWidth={1.2}
              />
              {/* Up */}
              <line
                x1={loopX} y1={arrowBotY - arrowH * 0.3}
                x2={loopX} y2={loopTargetY + boxH / 2}
                stroke={colors.textSubtle} strokeWidth={1.2}
              />
              {/* Right back into box */}
              <line
                x1={loopX} y1={loopTargetY + boxH / 2}
                x2={colX + colPad} y2={loopTargetY + boxH / 2}
                stroke={colors.textSubtle} strokeWidth={1.2}
              />
              {renderArrowhead(colX + colPad + 4, loopTargetY + boxH / 2, firstItemFade)}
              {arrow.label && (
                <HaloText
                  x={loopX - 4} y={(arrowBotY - arrowH * 0.3 + loopTargetY + boxH / 2) / 2}
                  fill={colors.textSubtle} bg={colors.bgSubtle}
                  fontSize={fszFeedback} textAnchor="end"
                >
                  {arrow.label}
                </HaloText>
              )}
              {/* Separate down arrow to the final box */}
              <line
                x1={cx} y1={arrowBotY - arrowH * 0.3}
                x2={cx} y2={arrowBotY}
                stroke={colors.textSubtle} strokeWidth={1.2}
              />
              {renderArrowhead(cx, arrowBotY, firstItemFade)}
            </g>
          );
        } else {
          elements.push(
            <g key={`arrow-${i}`} opacity={itemP}>
              <line
                x1={cx} y1={arrowTopY}
                x2={cx} y2={arrowBotY - 1}
                stroke={colors.textSubtle} strokeWidth={1.2}
              />
              {renderArrowhead(cx, arrowBotY, itemP)}
            </g>
          );
        }
      }
    });

    return <g key={`col-${colIndex}`}>{elements}</g>;
  }

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Column separator lines */}
      <line x1={colW} y1={8} x2={colW} y2={height - 8} stroke={colors.border} strokeWidth={0.5} opacity={0.5} />
      <line x1={colW * 2} y1={8} x2={colW * 2} y2={height - 8} stroke={colors.border} strokeWidth={0.5} opacity={0.5} />

      {COLUMNS.map((col, i) => renderColumn(col, i))}
    </svg>
  );
}
