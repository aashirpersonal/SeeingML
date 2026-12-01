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
    desc: 'Averages all 9 neighbouring pixels equally (1/9 each), smoothing sharp edges and suppressing pixel speckle noise.',
    weights: [
      [0.11, 0.11, 0.11],
      [0.11, 0.11, 0.11],
      [0.11, 0.11, 0.11],
    ],
  },
};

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
      row.push(Number(sum.toFixed(1)));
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
        row.push(Number((vals.reduce((a, b) => a + b, 0) / 4).toFixed(1)));
      }
    }
    out.push(row);
  }
  return out;
}
