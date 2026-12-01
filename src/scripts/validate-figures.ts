/**
 * validate-figures.ts
 *
 * Scans all MDX files under src/content/ for figureId="..." attributes,
 * then checks that every referenced figureId has a matching entry in
 * src/components/figures/registry.ts.
 *
 * Usage:
 *   npm run validate:figures
 *
 * Exit code 1 if any missing registry entries are found.
 */

import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = fileURLToPath(new URL('.', import.meta.url));
const ROOT = join(__dirname, '..', '..');

// ── 1. Collect all MDX files recursively ──────────────────────────────────────

function walkMdx(dir: string): string[] {
  const results: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) {
      results.push(...walkMdx(full));
    } else if (full.endsWith('.mdx')) {
      results.push(full);
    }
  }
  return results;
}

const contentDir = join(ROOT, 'src', 'content');
const mdxFiles = walkMdx(contentDir);

// ── 2. Extract figureId="..." values ─────────────────────────────────────────

const FIGURE_ID_RE = /figureId=["']([^"']+)["']/g;

const usages: Array<{ file: string; figureId: string }> = [];

for (const file of mdxFiles) {
  const src = readFileSync(file, 'utf8');
  for (const match of src.matchAll(FIGURE_ID_RE)) {
    usages.push({ file, figureId: match[1] });
  }
}

// ── 3. Extract registered keys from registry.ts ───────────────────────────────

const registryPath = join(ROOT, 'src', 'components', 'figures', 'registry.ts');
const registrySrc = readFileSync(registryPath, 'utf8');

// Match both 'key': and "key": patterns in the registry object
const REGISTRY_KEY_RE = /['"]([a-z0-9-]+)['"]\s*:/g;
const registeredKeys = new Set<string>();

for (const match of registrySrc.matchAll(REGISTRY_KEY_RE)) {
  registeredKeys.add(match[1]);
}

// ── 4. Report missing entries ─────────────────────────────────────────────────

const missing: Array<{ file: string; figureId: string }> = [];

for (const { file, figureId } of usages) {
  if (!registeredKeys.has(figureId)) {
    missing.push({ file, figureId });
  }
}

if (missing.length === 0) {
  console.log(`✓ validate:figures — all ${usages.length} figureId(s) found in registry (${registeredKeys.size} entries).`);
  process.exit(0);
} else {
  console.error(`✗ validate:figures — ${missing.length} missing registry entr${missing.length === 1 ? 'y' : 'ies'}:\n`);
  for (const { file, figureId } of missing) {
    const rel = relative(ROOT, file);
    console.error(`  figureId="${figureId}"\n  in ${rel}\n`);
  }
  console.error(`Add the missing entr${missing.length === 1 ? 'y' : 'ies'} to src/components/figures/registry.ts`);
  process.exit(1);
}
