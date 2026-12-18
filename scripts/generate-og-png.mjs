#!/usr/bin/env node
/**
 * Generates crisp 1200x630 Open Graph PNG cards for SeeingML:
 *   - public/og/default.png   (Homepage + fallback)
 *   - public/og/learn.png     (Visual Library /learn)
 *   - public/og/about.png     (About page /about)
 *   - public/og/changelog.png (Changelog /changelog)
 *   - public/og/<slug>.png    (All interactive guides)
 *
 * Extracts the exact rendered SVG illustrations (`data-visual-variant="..."`)
 * produced by `astro build` in `dist/index.html` and `dist/learn/index.html`
 * so zero SVG artwork is duplicated across files.
 *
 * Usage:
 *   npm run build && npm run generate:og
 *   npm run generate:og -- --brand-only  (publisher logo and homepage card only)
 */

import { readFileSync, writeFileSync, readdirSync, statSync, existsSync, mkdirSync } from 'node:fs';
import { resolve, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Resvg } from '@resvg/resvg-js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, '..');
const DIST_DIR = resolve(ROOT, 'dist');
const CONTENT_TOPICS_DIR = resolve(ROOT, 'src', 'content', 'topics');
const OG_OUT_DIR = resolve(ROOT, 'public', 'og');
const LOGO_FILE = resolve(ROOT, 'public', 'images', 'seeingml-logo.png');
// The favicon is the square, dark-surface version of the eye in Logo.astro.
const brandMark = readFileSync(resolve(ROOT, 'public', 'favicon.svg'), 'utf8').trim();
// In the header the eye sits directly on the page, without the favicon tile.
const cardMark = brandMark
  .replace(/<rect\b[^>]*\/>/, '')
  .replace('<svg ', '<svg x="61" y="47" width="58" height="58" ');

// Exact warm-dark palette tokens matching src/styles/global.css
const COLOR_TOKENS = {
  '--color-bg': '#1a1614',
  '--color-bg-subtle': '#211d1a',
  '--color-bg-elevated': '#2a2420',
  '--color-bg-overlay': '#332d28',
  '--color-border': '#3d3530',
  '--color-border-subtle': '#2e2925',
  '--color-text': '#f5f0e8',
  '--color-text-muted': '#c4b8aa',
  '--color-text-subtle': '#a39688',
  '--color-accent': '#7c6fcd',
  '--color-accent-hover': '#6b5eb8',
  '--color-accent-subtle': '#2d2748',
  '--color-accent-text': '#a99ff0',
  '--color-domain-1': '#7c6fcd',
  '--color-domain-2': '#9b7fcc',
  '--color-domain-3': '#4aadbd',
  '--color-domain-4': '#4aaa80',
  '--color-domain-5': '#d4904a',
  '--color-domain-6': '#c45c5c',
  '--color-domain-7': '#c45c99',
  '--color-domain-8': '#3daa9e',
  '--color-domain-9': '#7aaa3d',
};

const DOMAIN_META = {
  'how-machines-learn': { label: 'PATH 01 · HOW MACHINES LEARN', accent: '#7c6fcd' },
  'working-with-data': { label: 'PATH 02 · WORKING WITH DATA', accent: '#9b7fcc' },
  'core-ml-models': { label: 'PATH 03 · CORE ML MODELS', accent: '#4aadbd' },
  'neural-networks-deep-learning': { label: 'PATH 04 · NEURAL NETWORKS', accent: '#d4904a' },
  'modern-ai-llms': { label: 'PATH 05 · MODERN AI & LLMS', accent: '#c45c99' },
  'local-llm-systems': { label: 'PATH 06 · LOCAL LLMS & HARDWARE', accent: '#3daa9e' },
  'math-toolkit': { label: 'VISUAL MATH TOOLKIT', accent: '#4aaa80' },
};

function escapeXml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;');
}

function resolveCssVars(svgStr, fallbackAccent) {
  return svgStr.replace(/var\((--[a-z0-9-]+)\)/gi, (_, name) => {
    if (name === '--color-accent' && fallbackAccent) return fallbackAccent;
    return COLOR_TOKENS[name] ?? '#a99ff0';
  });
}

function extractVisualVariants() {
  const htmlFiles = [
    resolve(DIST_DIR, 'index.html'),
    resolve(DIST_DIR, 'learn', 'index.html'),
    resolve(DIST_DIR, 'tools', 'index.html'),
  ];
  for (const file of htmlFiles) {
    if (!existsSync(file)) {
      throw new Error(`Missing ${file}. Run "npm run build" before generating OG cards.`);
    }
  }

  const variants = new Map();
  const svgRegex = /<svg\b[^>]*data-visual-variant="([^"]+)"[^>]*>([\s\S]*?)<\/svg>/g;

  for (const file of htmlFiles) {
    const html = readFileSync(file, 'utf8');
    let match;
    while ((match = svgRegex.exec(html)) !== null) {
      const [, variant, inner] = match;
      if (!variants.has(variant)) {
        variants.set(variant, inner.trim());
      }
    }
  }

  return variants;
}

function walkChapterFiles(dir, out = []) {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const stat = statSync(full);
    if (stat.isDirectory()) {
      walkChapterFiles(full, out);
    } else if (entry === 'chapter.json') {
      out.push(full);
    }
  }
  return out;
}

function wrapText(text, maxCharsPerLine, maxLines) {
  const words = text.trim().split(/\s+/);
  const lines = [];
  let current = '';

  for (const word of words) {
    const next = current ? `${current} ${word}` : word;
    if (next.length <= maxCharsPerLine) {
      current = next;
    } else {
      if (current) lines.push(current);
      current = word;
      if (lines.length === maxLines - 1) break;
    }
  }
  if (current && lines.length < maxLines) {
    lines.push(current);
  }

  // If words remain unconsumed, append cleanly or add ellipsis on last line
  const consumedCount = lines.join(' ').split(/\s+/).length;
  if (consumedCount < words.length && lines.length > 0) {
    const lastIdx = lines.length - 1;
    let last = lines[lastIdx];
    const remaining = words.slice(consumedCount).join(' ');
    const combined = `${last} ${remaining}`;
    if (combined.length <= maxCharsPerLine + 2) {
      lines[lastIdx] = combined;
    } else {
      while (last.length > maxCharsPerLine - 3 && last.includes(' ')) {
        last = last.slice(0, last.lastIndexOf(' '));
      }
      lines[lastIdx] = `${last.replace(/[.,;:\s]+$/, '')}...`;
    }
  }

  return lines;
}

function buildVisualPanel({ visualInner, accent, windowLabel }) {
  const resolvedInner = resolveCssVars(visualInner, accent);
  return `
    <!-- Right interactive-style visual frame -->
    <g>
      <rect x="676" y="144" width="460" height="332" rx="22" fill="#231e1b" stroke="#3d3530" stroke-width="1.5" />
      <rect x="676" y="144" width="460" height="332" rx="22" fill="url(#dotGrid)" opacity="0.72" />
      <!-- Window top bar -->
      <line x1="676" y1="188" x2="1136" y2="188" stroke="#332c27" stroke-width="1.2" />
      <circle cx="702" cy="166" r="4.5" fill="#d96b57" opacity="0.78" />
      <circle cx="718" cy="166" r="4.5" fill="#d4904a" opacity="0.78" />
      <circle cx="734" cy="166" r="4.5" fill="#4aaa80" opacity="0.78" />
      <text x="1114" y="170" text-anchor="end" font-family="Menlo, SF Mono, monospace" font-size="11" font-weight="600" letter-spacing="1.4" fill="#a39688">${escapeXml(windowLabel)}</text>
      <!-- Centered 320x160 bespoke artwork scaled crisply inside panel -->
      <svg x="692" y="218" width="428" height="214" viewBox="0 0 320 160" fill="none">
        ${resolvedInner}
      </svg>
    </g>
  `;
}

function buildMosaicPanel({ items, totalGuides }) {
  // 2x2 showcase of 4 iconic guide visuals for /learn OG card
  const cells = [
    { x: 694, y: 204, label: 'Linear Regression', accent: '#7c6fcd', inner: items[0] },
    { x: 916, y: 204, label: 'Decision Trees', accent: '#4aadbd', inner: items[1] },
    { x: 694, y: 336, label: 'Neural Networks', accent: '#d4904a', inner: items[2] },
    { x: 916, y: 336, label: 'Vector DBs & HNSW', accent: '#c45c99', inner: items[3] },
  ];

  const cellSvg = cells
    .map(
      (c) => `
      <rect x="${c.x}" y="${c.y}" width="204" height="120" rx="14" fill="#1a1614" stroke="#3d3530" stroke-width="1.2" />
      <svg x="${c.x + 8}" y="${c.y + 8}" width="188" height="86" viewBox="0 0 320 160" fill="none">
        ${resolveCssVars(c.inner, c.accent)}
      </svg>
      <text x="${c.x + 12}" y="${c.y + 109}" font-family="Helvetica Neue, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#c4b8aa">${escapeXml(c.label)}</text>
    `,
    )
    .join('\n');

  return `
    <g>
      <rect x="676" y="144" width="460" height="332" rx="22" fill="#231e1b" stroke="#3d3530" stroke-width="1.5" />
      <rect x="676" y="144" width="460" height="332" rx="22" fill="url(#dotGrid)" opacity="0.65" />
      <line x1="676" y1="188" x2="1136" y2="188" stroke="#332c27" stroke-width="1.2" />
      <circle cx="702" cy="166" r="4.5" fill="#d96b57" opacity="0.78" />
      <circle cx="718" cy="166" r="4.5" fill="#d4904a" opacity="0.78" />
      <circle cx="734" cy="166" r="4.5" fill="#4aaa80" opacity="0.78" />
      <text x="1114" y="170" text-anchor="end" font-family="Menlo, SF Mono, monospace" font-size="11" font-weight="600" letter-spacing="1.4" fill="#a39688">${totalGuides} UNIQUE VISUALS</text>
      ${cellSvg}
    </g>
  `;
}

function buildOgSvg({ filename, badgeLabel, accent, title, subtitle, footerMeta, footerUrl, rightPanelSvg }) {
  const titleLen = title.length;
  const titleSize = titleLen <= 18 ? 54 : titleLen <= 28 ? 48 : 42;
  const maxTitleChars = titleLen <= 18 ? 20 : titleLen <= 28 ? 22 : 25;
  const titleLineHeight = Math.round(titleSize * 1.16);
  const titleLines = wrapText(title, maxTitleChars, 3);

  const titleStartY = titleLines.length === 1 ? 240 : titleLines.length === 2 ? 216 : 196;
  const subtitleStartY = titleStartY + titleLines.length * titleLineHeight + 22;
  const maxSubLines = titleLines.length >= 3 ? 3 : 4;
  const subtitleLines = wrapText(subtitle, 52, maxSubLines);

  const badgeWidth = Math.min(460, Math.max(196, Math.round(badgeLabel.length * 8.4 + 56)));
  const badgeX = 1136 - badgeWidth;

  const titleTspans = titleLines
    .map(
      (line, idx) =>
        `<tspan x="64" y="${titleStartY + idx * titleLineHeight}">${escapeXml(line)}</tspan>`,
    )
    .join('');

  const subtitleTspans = subtitleLines
    .map(
      (line, idx) =>
        `<tspan x="64" y="${subtitleStartY + idx * 31}">${escapeXml(line)}</tspan>`,
    )
    .join('');

  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <linearGradient id="topBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="${accent}" />
      <stop offset="55%" stop-color="#7c6fcd" />
      <stop offset="100%" stop-color="#a99ff0" />
    </linearGradient>
    <radialGradient id="glow" cx="76%" cy="32%" r="58%">
      <stop offset="0%" stop-color="${accent}" stop-opacity="0.18" />
      <stop offset="100%" stop-color="#1a1614" stop-opacity="0" />
    </radialGradient>
    <radialGradient id="warmLift" cx="20%" cy="48%" r="55%">
      <stop offset="0%" stop-color="#2a2420" stop-opacity="0.7" />
      <stop offset="100%" stop-color="#1a1614" stop-opacity="0" />
    </radialGradient>
    <pattern id="dotGrid" width="18" height="18" patternUnits="userSpaceOnUse">
      <circle cx="9" cy="9" r="1.15" fill="#3d3530" />
    </pattern>
  </defs>

  <!-- Warm-dark canvas background -->
  <rect width="1200" height="630" fill="#1a1614" />
  <rect width="1200" height="630" fill="url(#warmLift)" />
  <rect width="1200" height="630" fill="url(#glow)" />

  <!-- Top accent stripe -->
  <rect x="0" y="0" width="1200" height="7" fill="url(#topBar)" />

  <!-- Header row: Wordmark + Path badge -->
  ${filename === 'default.png' ? `
  ${cardMark}
  <text x="131" y="87" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="31" fill="#f5f0e8">
    <tspan font-weight="700" letter-spacing="-1.7">Seeing</tspan><tspan font-weight="500" letter-spacing="-1.24">ML</tspan>
  </text>` : `
  <text x="64" y="88" font-family="Helvetica Neue, Arial, sans-serif" font-size="31" letter-spacing="-0.4">
    <tspan font-weight="300" fill="#f5f0e8">Seeing</tspan><tspan font-weight="700" fill="#a99ff0">ML</tspan>
  </text>`}

  <g>
    <rect x="${badgeX}" y="58" width="${badgeWidth}" height="36" rx="18" fill="#231e1b" stroke="${accent}" stroke-opacity="0.55" stroke-width="1.3" />
    <circle cx="${badgeX + 20}" cy="76" r="4.5" fill="${accent}" />
    <text x="${badgeX + 34}" y="81" font-family="Menlo, SF Mono, monospace" font-size="12.5" font-weight="600" letter-spacing="0.9" fill="#f5f0e8">${escapeXml(badgeLabel)}</text>
  </g>

  <!-- Left editorial headline + tagline -->
  <text font-family="Helvetica Neue, Arial, sans-serif" font-size="${titleSize}" font-weight="700" letter-spacing="-1.1" fill="#f5f0e8">
    ${titleTspans}
  </text>

  <text font-family="Helvetica Neue, Arial, sans-serif" font-size="21" font-weight="400" fill="#c4b8aa">
    ${subtitleTspans}
  </text>

  <!-- Right artwork window -->
  ${rightPanelSvg}

  <!-- Bottom hairline & metadata strip -->
  <line x1="64" y1="526" x2="1136" y2="526" stroke="#2e2925" stroke-width="1.4" />
  <circle cx="71" cy="563" r="4.5" fill="${accent}" />
  <text x="88" y="569" font-family="Helvetica Neue, Arial, sans-serif" font-size="18.5" font-weight="500" fill="#c4b8aa">${escapeXml(footerMeta)}</text>
  <text x="1136" y="569" text-anchor="end" font-family="Menlo, SF Mono, monospace" font-size="17" font-weight="500" fill="#a99ff0">${escapeXml(footerUrl)}</text>
</svg>`;
}

function renderPng(svgMarkup, outFile, width = 1200) {
  const resvg = new Resvg(svgMarkup, {
    fitTo: { mode: 'width', value: width },
    font: {
      loadSystemFonts: true,
      defaultFontFamily: 'Helvetica Neue',
    },
  });
  const pngBuffer = resvg.render().asPng();
  if (!existsSync(outFile) || !readFileSync(outFile).equals(pngBuffer)) {
    writeFileSync(outFile, pngBuffer);
  }
  return pngBuffer.length;
}

function main() {
  if (!existsSync(OG_OUT_DIR)) mkdirSync(OG_OUT_DIR, { recursive: true });

  const variants = extractVisualVariants();
  const chapterFiles = walkChapterFiles(CONTENT_TOPICS_DIR);
  const chapters = chapterFiles.map((f) => JSON.parse(readFileSync(f, 'utf8')));

  const totalGuides = chapters.length;
  const totalLabs = chapters.reduce((sum, c) => sum + (c.interactiveCount ?? 0), 0);
  const corePaths = new Set(chapters.map((c) => c.domainId).filter((id) => id !== 'math-toolkit'));

  let totalBytes = 0;
  let count = 0;

  // 1. Site-level OG cards
  const siteCards = [
    {
      filename: 'default.png',
      badgeLabel: `${totalGuides} GUIDES · ${totalLabs} LABS · ML TOOLS`,
      accent: '#7c6fcd',
      title: 'Machine Learning, Explained Visually.',
      subtitle: 'Interactive ML guides, 3D labs, and free browser tools: LLM Rig Lab, LLM VRAM Calculator, and Confusion Matrix & ROC-AUC.',
      footerMeta: `${corePaths.size} Core Paths + Math Toolkit + 3 Free ML Tools · Zero signup`,
      footerUrl: 'seeingml.com',
      rightPanelSvg: buildVisualPanel({
        visualInner: variants.get('how-machines-learn') ?? '',
        accent: '#7c6fcd',
        windowLabel: 'INTERACTIVE SANDBOX',
      }),
    },
    {
      filename: 'learn.png',
      badgeLabel: `VISUAL LIBRARY · ${totalGuides} GUIDES`,
      accent: '#4aadbd',
      title: 'Interactive ML Guides',
      subtitle: 'One click straight into hands-on visual stories covering regression, trees, neural networks, Transformers, quantization, KV cache, MoE, and inference engines.',
      footerMeta: `${totalGuides} flagship visual guides · ${totalLabs} live labs`,
      footerUrl: 'seeingml.com/learn',
      rightPanelSvg: buildMosaicPanel({
        totalGuides,
        items: [
          variants.get('linear-regression') ?? '',
          variants.get('decision-trees') ?? '',
          variants.get('neural-networks') ?? '',
          variants.get('vector-databases') ?? '',
        ],
      }),
    },
    {
      filename: 'about.png',
      badgeLabel: 'ABOUT SEEINGML',
      accent: '#d4904a',
      title: 'ML Intuition Before Equations',
      subtitle: 'Real-world stories, direct manipulation, and optional thesis-grade rigour. Built in London for curious minds.',
      footerMeta: `${totalGuides} guides · ${totalLabs} hands-on labs · Zero accounts`,
      footerUrl: 'seeingml.com/about',
      rightPanelSvg: buildVisualPanel({
        visualInner: variants.get('neural-networks-deep-learning') ?? '',
        accent: '#d4904a',
        windowLabel: 'VISUAL PEDAGOGY',
      }),
    },
    {
      filename: 'changelog.png',
      badgeLabel: 'RELEASE MILESTONES',
      accent: '#c45c99',
      title: 'SeeingML Changelog',
      subtitle: 'Curriculum launches, newly added learning paths, and visual lab milestones across the platform.',
      footerMeta: 'All 6 core paths + Visual Math Toolkit live',
      footerUrl: 'seeingml.com/changelog',
      rightPanelSvg: buildVisualPanel({
        visualInner: variants.get('modern-ai-llms') ?? '',
        accent: '#c45c99',
        windowLabel: 'WHAT IS NEW',
      }),
    },
    {
      filename: 'tools.png',
      badgeLabel: 'INTERACTIVE ML TOOLS',
      accent: '#7c6fcd',
      title: 'Interactive ML Tools & Calculators',
      subtitle: 'Free browser calculators: LLM Simulation Lab (11 engines & VPS vs buy), 145+ model LLM VRAM Planner, and Confusion Matrix & ROC-AUC.',
      footerMeta: '100% client-side · Shareable URLs · Embed anywhere',
      footerUrl: 'seeingml.com/tools',
      rightPanelSvg: buildVisualPanel({
        visualInner: variants.get('llm-rig-lab') ?? variants.get('llm-vram-calculator') ?? '',
        accent: '#7c6fcd',
        windowLabel: 'INTERACTIVE ML TOOLS',
      }),
    },
    {
      filename: 'llm-vram-calculator.png',
      badgeLabel: '145+ MODELS · 125 GPUS & CPUS',
      accent: '#c45c99',
      title: 'LLM VRAM Calculator & GPU Planner',
      subtitle: 'Size exact VRAM, CPU RAM, KV cache cliffs, MoE streaming, multi-node clusters & QLoRA across 145+ models or any Hugging Face repo.',
      footerMeta: 'HF Safetensors · GGUF · NVFP4 · Strata/ClassLRU · QLoRA',
      footerUrl: 'seeingml.com/tools/llm-vram-calculator',
      rightPanelSvg: buildVisualPanel({
        visualInner: variants.get('llm-vram-calculator') ?? '',
        accent: '#c45c99',
        windowLabel: 'LIVE VRAM CUTAWAY',
      }),
    },
    {
      filename: 'llm-rig-lab.png',
      badgeLabel: '125 GPUS · 11 ENGINES · VPS VS BUY',
      accent: '#d4904a',
      title: 'LLM Rig Lab & Hardware Planner',
      subtitle: 'Simulate any GPU, multi-GPU, Mac, CPU, or mixed rig. Find optimal inference settings, rank 145+ local LLMs, and compare 24/7 VPS vs buying hardware.',
      footerMeta: '11 Engines · Mixed GPUs · PCIe/eGPU Physics · 5 VPS Providers',
      footerUrl: 'seeingml.com/tools/llm-rig-lab',
      rightPanelSvg: buildVisualPanel({
        visualInner: variants.get('llm-rig-lab') ?? '',
        accent: '#d4904a',
        windowLabel: 'RIG PHYSICS & TCO',
      }),
    },
    {
      filename: 'confusion-matrix-calculator.png',
      badgeLabel: 'INTERACTIVE CALCULATOR · EMBEDDABLE',
      accent: '#4aaa80',
      title: 'Confusion Matrix Calculator: F1 & ROC-AUC',
      subtitle: 'Enter 2x2/3x3/4x4 counts or paste y_true/y_score for real ROC & PR curves, Sensitivity, Specificity, Wilson 95% CIs, and Python code.',
      footerMeta: 'Precision · Recall · Specificity · F1 · ROC-AUC · MCC',
      footerUrl: 'seeingml.com/tools/confusion-matrix-calculator',
      rightPanelSvg: buildVisualPanel({
        visualInner: variants.get('confusion-matrix-calculator') ?? '',
        accent: '#4aaa80',
        windowLabel: 'CONFUSION MATRIX & ROC',
      }),
    },
  ];

  renderPng(brandMark, LOGO_FILE, 512);
  const brandOnly = process.argv.includes('--brand-only');
  for (const card of siteCards) {
    if (brandOnly && card.filename !== 'default.png') continue;
    const svg = buildOgSvg(card);
    const bytes = renderPng(svg, resolve(OG_OUT_DIR, card.filename));
    totalBytes += bytes;
    count++;
  }
  if (brandOnly) {
    console.log('Generated the publisher logo and public/og/default.png.');
    return;
  }

  // 2. All individual guide OG cards
  const missingVariants = [];
  for (const ch of chapters) {
    const visualInner = variants.get(ch.slug);
    if (!visualInner) {
      missingVariants.push(ch.slug);
      continue;
    }
    const domainInfo = DOMAIN_META[ch.domainId] ?? {
      label: 'INTERACTIVE VISUAL GUIDE',
      accent: '#7c6fcd',
    };
    const labsCount = ch.interactiveCount ?? 4;
    const svg = buildOgSvg({
      badgeLabel: ch.is3D ? `${domainInfo.label} · 3D` : domainInfo.label,
      accent: domainInfo.accent,
      title: ch.title,
      subtitle: ch.tagline,
      footerMeta: `${labsCount} interactive labs · ${ch.estimatedMinutes} min read · Free guide`,
      footerUrl: `seeingml.com/learn/${ch.slug}`,
      rightPanelSvg: buildVisualPanel({
        visualInner,
        accent: domainInfo.accent,
        windowLabel: ch.is3D ? '3D INTERACTIVE LAB' : 'INTERACTIVE LAB',
      }),
    });
    const bytes = renderPng(svg, resolve(OG_OUT_DIR, `${ch.slug}.png`));
    totalBytes += bytes;
    count++;
  }

  if (missingVariants.length > 0) {
    throw new Error(`Missing rendered SVG variants for guides: ${missingVariants.join(', ')}`);
  }

  console.log(
    `Generated ${count} OG PNG cards in public/og/ (${(totalBytes / 1024 / 1024).toFixed(2)} MB total, avg ${Math.round(totalBytes / count / 1024)} KB/card).`,
  );
}

main();
