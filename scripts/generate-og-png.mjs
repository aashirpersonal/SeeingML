#!/usr/bin/env node
// Generates public/og/default.png — a 1200x630 branded placeholder.
// Uses only Node built-ins (zlib + Buffer) so no new dependencies are pulled in.
// Run once: `node scripts/generate-og-png.mjs`. The PNG is committed to git.
//
// Design: warm-dark background (#1a1614), left accent stripe in purple gradient,
// subtle radial vignette. No text — the social-share title comes from og:title.
// Replace this with a branded PNG (text, logo) when design resource is available.

import zlib from 'node:zlib';
import { writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));

const W = 1200;
const H = 630;

// ── CRC32 (PNG polynomial) ───────────────────────────────────────────────────
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c;
  }
  return t;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const t = Buffer.from(type, 'ascii');
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
  return Buffer.concat([len, t, data, crc]);
}

// ── Palette (matches global.css warm-dark) ──────────────────────────────────
const BG         = [0x1a, 0x16, 0x14];
const BG_SUBTLE  = [0x21, 0x1d, 0x1a];
const BG_ELEVATED= [0x2a, 0x24, 0x20];
const ACCENT     = [0x7c, 0x6f, 0xcd];
const ACCENT_LT  = [0xa9, 0x9f, 0xf0];
const TEXT       = [0xf5, 0xf0, 0xe8];
const TEXT_SUBTLE= [0x8a, 0x7d, 0x72];

// Linear interp between two RGB triples, t in [0,1]
function lerp(a, b, t) {
  return [
    Math.round(a[0] + (b[0] - a[0]) * t),
    Math.round(a[1] + (b[1] - a[1]) * t),
    Math.round(a[2] + (b[2] - a[2]) * t),
  ];
}

// Clamp helper
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// ── Draw pixel buffer ────────────────────────────────────────────────────────
// For each pixel decide colour by layered rules:
//   1. Left band (x < 12): accent vertical gradient
//   2. Pseudo-circles (simple distance tests) for decorative dots
//   3. Radial vignette from (30%, 50%) blending bg_elevated → bg
//   4. Subtle horizontal rule stripe hint

// Decorative dots (x, y, radius) on the right, same as the SVG
const DOTS = [
  [880, 120, 3],   [950, 180, 2],   [1020, 90, 2.5],
  [900, 260, 2],   [1080, 220, 3],  [980, 340, 2],
  [850, 420, 2.5], [1060, 480, 3],  [940, 520, 2],
  [870, 560, 2.5], [1100, 370, 2],  [820, 310, 2],
];

// Underline the wordmark area with a subtle accent line
const UNDERLINE_Y = 480;
const UNDERLINE_X0 = 80;
const UNDERLINE_X1 = 280;

function colourAt(x, y) {
  // Layer 1 — left accent band with vertical gradient
  if (x < 12) {
    const t = y / H;
    return lerp(ACCENT, ACCENT_LT, t);
  }

  // Layer 2 — decorative dots (soft alpha via blend)
  for (const [cx, cy, r] of DOTS) {
    const d2 = (x - cx) ** 2 + (y - cy) ** 2;
    if (d2 <= r * r) {
      // Blend accent into bg at ~18% opacity
      return lerp(colourVignette(x, y), ACCENT, 0.18);
    }
  }

  // Layer 3 — accent underline (thin)
  if (y >= UNDERLINE_Y && y <= UNDERLINE_Y + 2 && x >= UNDERLINE_X0 && x <= UNDERLINE_X1) {
    return lerp(colourVignette(x, y), ACCENT, 0.5);
  }

  return colourVignette(x, y);
}

function colourVignette(x, y) {
  // Radial gradient centred at 30% width, 50% height
  const cx = W * 0.30;
  const cy = H * 0.50;
  const dx = (x - cx) / W;
  const dy = (y - cy) / H;
  const d = Math.sqrt(dx * dx + dy * dy); // 0 .. ~0.9
  const t = clamp(d / 0.7, 0, 1);
  return lerp(BG_ELEVATED, BG, t);
}

// ── Build raw scanlines with PNG "filter byte 0" per row ────────────────────
const raw = Buffer.alloc(H * (1 + W * 3));
let off = 0;
for (let y = 0; y < H; y++) {
  raw[off++] = 0; // filter: None
  for (let x = 0; x < W; x++) {
    const [r, g, b] = colourAt(x, y);
    raw[off++] = r;
    raw[off++] = g;
    raw[off++] = b;
  }
}

// ── Assemble PNG ────────────────────────────────────────────────────────────
const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(W, 0);
ihdr.writeUInt32BE(H, 4);
ihdr[8]  = 8; // bit depth
ihdr[9]  = 2; // colour type = RGB (no alpha)
ihdr[10] = 0; // compression
ihdr[11] = 0; // filter
ihdr[12] = 0; // interlace

const idatData = zlib.deflateSync(raw, { level: 9 });
const iend = Buffer.alloc(0);

const png = Buffer.concat([
  sig,
  chunk('IHDR', ihdr),
  chunk('IDAT', idatData),
  chunk('IEND', iend),
]);

const outPath = resolve(__dirname, '..', 'public', 'og', 'default.png');
writeFileSync(outPath, png);
console.log(`✓ wrote ${outPath} (${png.length.toLocaleString()} bytes)`);
