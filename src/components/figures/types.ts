// Shared types for the React SVG + D3 figure system.
// FigureColors is defined here (not in FigureCanvas) to avoid circular imports:
//   FigureCanvas → registry → figure components → figureUtils → (needs FigureColors)

export interface FigureColors {
  bg: string;
  bgSubtle: string;
  bgElevated: string;
  border: string;
  text: string;
  textMuted: string;
  textSubtle: string;
  accent: string;
}

export interface FigureComponentProps {
  width: number;
  height: number;
  colors: FigureColors;
  animate: boolean; // true once the figure has scrolled into view
}
