// Pure deterministic 2D convolution, stride/padding, and pooling helpers
// for Convolutional Neural Networks (/learn/convolutional-neural-networks).

export type ImagePresetKey = 'vertical' | 'horizontal' | 'plus';
export type KernelPresetKey = 'vertEdge' | 'horizEdge' | 'blur';

export const IMAGE_PRESETS: Record<ImagePresetKey, { label: string; grid: readonly (readonly number[])[] }> = {
  vertical: {
    label: 'Vertical Stripe',
    grid: [
      [1, 1, 1, 8, 8, 8],
      [1, 1, 1, 8, 8, 8],
      [1, 1, 1, 8, 8, 8],
      [1, 1, 1, 8, 8, 8],
      [1, 1, 1, 8, 8, 8],
      [1, 1, 1, 8, 8, 8],
    ],
  },
  horizontal: {
    label: 'Horizontal Horizon',
    grid: [
      [8, 8, 8, 8, 8, 8],
      [8, 8, 8, 8, 8, 8],
      [8, 8, 8, 8, 8, 8],
      [1, 1, 1, 1, 1, 1],
      [1, 1, 1, 1, 1, 1],
      [1, 1, 1, 1, 1, 1],
    ],
  },
  plus: {
    label: 'Bright Plus Sign',
    grid: [
      [1, 1, 8, 8, 1, 1],
      [1, 1, 8, 8, 1, 1],
      [8, 8, 8, 8, 8, 8],
      [8, 8, 8, 8, 8, 8],
      [1, 1, 8, 8, 1, 1],
      [1, 1, 8, 8, 1, 1],
    ],
  },
};

const ONE_NINTH = 1 / 9;

export const KERNEL_PRESETS: Record<
  KernelPresetKey,
  { label: string; desc: string; weights: readonly (readonly number[])[] }
> = {
  vertEdge: {
    label: 'Vertical Edge Filter',
    desc: 'Subtracts left pixels (-1) from right pixels (+1): lights up brightly wherever a vertical brightness boundary sits!',
    weights: [
      [-1, 0, 1],
      [-1, 0, 1],
      [-1, 0, 1],
    ],
  },
  horizEdge: {
    label: 'Horizontal Edge Filter',
    desc: 'Subtracts bottom pixels (-1) from top pixels (+1): lights up cleanly along horizontal horizons and stays 0 on flat skies!',
    weights: [
      [1, 1, 1],
      [0, 0, 0],
      [-1, -1, -1],
    ],
  },
  blur: {
    label: 'Smooth / Blur Filter',
    desc: 'Averages all 9 neighboring pixels equally (1/9 each), smoothing sharp edges and suppressing pixel speckle noise.',
    weights: [
      [ONE_NINTH, ONE_NINTH, ONE_NINTH],
      [ONE_NINTH, ONE_NINTH, ONE_NINTH],
      [ONE_NINTH, ONE_NINTH, ONE_NINTH],
    ],
  },
};

export function formatKernelWeight(w: number): string {
  if (Math.abs(w - ONE_NINTH) < 1e-6) return '1/9';
  if (w === 1) return '+1';
  if (w === -1) return '-1';
  if (w === 0) return '0';
  return w > 0 ? `+${w}` : String(w);
}

export interface ConvolutionPair {
  row: number;
  col: number;
  pixel: number;
  weight: number;
  weightLabel: string;
  product: number;
}

export function getConvolutionBreakdown(
  img: readonly (readonly number[])[],
  kernel: readonly (readonly number[])[],
  row: number,
  col: number,
): { pairs: ConvolutionPair[]; sum: number; pixelSum: number } {
  const pairs: ConvolutionPair[] = [];
  let rawSum = 0;
  let pixelSum = 0;
  for (let kr = 0; kr < kernel.length; kr++) {
    for (let kc = 0; kc < kernel[0].length; kc++) {
      const pixel = img[row + kr][col + kc];
      const weight = kernel[kr][kc];
      const product = pixel * weight;
      rawSum += product;
      pixelSum += pixel;
      pairs.push({
        row: kr,
        col: kc,
        pixel,
        weight,
        weightLabel: formatKernelWeight(weight),
        product,
      });
    }
  }
  const rounded = Number(rawSum.toFixed(1));
  return {
    pairs,
    sum: Math.abs(rounded) < 1e-9 ? 0 : rounded,
    pixelSum,
  };
}

export function convolveValid(
  img: readonly (readonly number[])[],
  kernel: readonly (readonly number[])[],
): number[][] {
  const outH = img.length - kernel.length + 1;
  const outW = img[0].length - kernel[0].length + 1;
  const out: number[][] = [];
  for (let r = 0; r < outH; r++) {
    const row: number[] = [];
    for (let c = 0; c < outW; c++) {
      let sum = 0;
      for (let kr = 0; kr < kernel.length; kr++) {
        for (let kc = 0; kc < kernel[0].length; kc++) {
          sum += img[r + kr][c + kc] * kernel[kr][kc];
        }
      }
      const rounded = Number(sum.toFixed(1));
      row.push(Math.abs(rounded) < 1e-9 ? 0 : rounded);
    }
    out.push(row);
  }
  return out;
}

export function convOutputSize(n: number, k: number, padding: number, stride: number): number {
  return Math.floor((n + 2 * padding - k) / stride) + 1;
}

export function pool2x2(grid: readonly (readonly number[])[], mode: 'max' | 'avg'): number[][] {
  const out: number[][] = [];
  for (let r = 0; r < grid.length; r += 2) {
    const row: number[] = [];
    for (let c = 0; c < grid[0].length; c += 2) {
      const vals = [grid[r][c], grid[r][c + 1], grid[r + 1][c], grid[r + 1][c + 1]];
      if (mode === 'max') {
        row.push(Math.max(...vals));
      } else {
        row.push(Number((vals.reduce((a, b) => a + b, 0) / 4).toFixed(2)));
      }
    }
    out.push(row);
  }
  return out;
}
