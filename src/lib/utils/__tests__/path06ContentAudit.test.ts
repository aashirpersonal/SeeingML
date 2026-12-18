// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import { DOMAINS, getDomain } from '../../data/domains';
import {
  GUIDE_ENGINE_PROFILES,
  GUIDE_HARDWARE_TIERS,
  GUIDE_INTERCONNECT_TIERS,
  GUIDE_QUANT_VARIANTS,
  GUIDE_REFERENCE_MODELS,
} from '../../data/localLlmGuideData';
import { RELATED_GUIDE_IDS } from '../../data/relatedGuides';
import { chapterJsonLd } from '../../seo/jsonld';
import type { Chapter, CheckpointContent } from '../../types';

const ROOT = process.cwd();
const EM_DASH = '\u2014';

const PATH06_SLUGS = [
  'local-llm-hardware',
  'llm-quantization',
  'kv-cache-context-window',
  'llm-inference-prefill-decode',
  'mixture-of-experts-moe',
  'gpu-offloading-parallelism',
  'local-llm-engines',
  'llm-serving-engines',
] as const;

function walkFiles(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir)) {
    const full = path.join(dir, entry);
    if (fs.statSync(full).isDirectory()) {
      walkFiles(full, out);
    } else {
      out.push(full);
    }
  }
  return out;
}

test('Path 06 scaffolding: domain, topic, shared reference data, and relatedGuides are complete', () => {
  const domain = getDomain('local-llm-systems');
  assert.ok(domain, 'Expected local-llm-systems domain in DOMAINS');
  assert.equal(domain.order, 6);
  assert.equal(domain.category, 'path');
  assert.equal(domain.flagshipHref, '/learn/local-llm-hardware/');
  assert.ok(DOMAINS.some((d) => d.id === 'math-toolkit' && d.order === 7));

  const topicPath = path.join(ROOT, 'src/content/topics/local-llm-systems/topic.json');
  const topic = JSON.parse(fs.readFileSync(topicPath, 'utf8'));
  assert.deepEqual(topic.chapters, [...PATH06_SLUGS]);

  assert.ok(GUIDE_QUANT_VARIANTS.length >= 20, `Expected >=20 quant variants, got ${GUIDE_QUANT_VARIANTS.length}`);
  assert.equal(GUIDE_ENGINE_PROFILES.length, 12, 'Expected all 12 local + serving engine profiles');
  assert.ok(GUIDE_HARDWARE_TIERS.length >= 10);
  assert.ok(GUIDE_REFERENCE_MODELS.length >= 6);
  assert.ok(GUIDE_INTERCONNECT_TIERS.length >= 8);

  for (const slug of PATH06_SLUGS) {
    assert.ok(
      Array.isArray(RELATED_GUIDE_IDS[slug]) && RELATED_GUIDE_IDS[slug].length >= 3,
      `Expected >=3 related guides for ${slug}`,
    );
  }
});

test('Path 06 chapters: valid schemas, clean chain, SEO/AI-SEO JSON-LD, checkpoints, KeyTerms, links & 16 bespoke labs', () => {
  const glossary = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'src/content/glossary.json'), 'utf8'),
  ) as Array<{ id: string; term: string; definition: string; introducedIn?: string }>;
  const glossaryIds = new Set(glossary.map((g) => g.id));

  // Collect all valid chapter slugs across the entire SeeingML site to verify zero broken /learn/ links
  const allChapterSlugs = new Set<string>();
  const topicsDir = path.join(ROOT, 'src/content/topics');
  for (const file of walkFiles(topicsDir)) {
    if (path.basename(file) === 'chapter.json') {
      const ch = JSON.parse(fs.readFileSync(file, 'utf8')) as Chapter;
      allChapterSlugs.add(ch.slug);
    }
  }
  assert.equal(allChapterSlugs.size, 48, `Expected 48 total SeeingML guides, got ${allChapterSlugs.size}`);

  const domain = getDomain('local-llm-systems')!;
  let totalLabFiles = 0;

  PATH06_SLUGS.forEach((slug, idx) => {
    const chDir = path.join(ROOT, 'src/content/topics/local-llm-systems/chapters', slug);
    const chPath = path.join(chDir, 'chapter.json');
    const mdxPath = path.join(chDir, 'sections/01-story.mdx');
    const cpPath = path.join(chDir, 'sections/02-checkpoint.json');
    const labsDir = path.join(ROOT, 'src/components/labs', slug);

    assert.ok(fs.existsSync(chPath), `Missing ${chPath}`);
    assert.ok(fs.existsSync(mdxPath), `Missing ${mdxPath}`);
    assert.ok(fs.existsSync(cpPath), `Missing ${cpPath}`);
    assert.ok(fs.existsSync(labsDir), `Missing ${labsDir}`);

    const chapter = JSON.parse(fs.readFileSync(chPath, 'utf8')) as Chapter;
    assert.equal(chapter.id, slug);
    assert.equal(chapter.slug, slug);
    assert.equal(chapter.domainId, 'local-llm-systems');
    assert.equal(chapter.topicId, 'local-llm-systems');
    assert.equal(chapter.order, idx + 1);
    assert.equal(chapter.layout, 'visual-story');
    assert.equal(chapter.isFlagship, true);
    assert.equal(chapter.wideStage, true);
    assert.ok(
      chapter.interactiveCount !== undefined && chapter.interactiveCount >= 1 && chapter.interactiveCount <= 3,
      `${slug}: interactiveCount must be 1..3`,
    );
    assert.equal(chapter.previousChapterId, idx === 0 ? null : PATH06_SLUGS[idx - 1]);
    assert.equal(chapter.nextChapterId, idx === PATH06_SLUGS.length - 1 ? null : PATH06_SLUGS[idx + 1]);

    // SEO & AI-SEO metadata checks
    assert.ok(chapter.seo.title.length <= 68, `${slug}: seo.title too long (${chapter.seo.title.length})`);
    assert.ok(
      chapter.seo.description.length >= 115 && chapter.seo.description.length <= 165,
      `${slug}: seo.description length (${chapter.seo.description.length}) outside 115..165`,
    );
    assert.equal(chapter.seo.canonicalUrl, `https://seeingml.com/learn/${slug}/`);
    assert.equal(chapter.seo.ogImage, `https://seeingml.com/og/${slug}.png`);
    assert.ok(chapter.faq.length >= 6, `${slug}: expected >=6 FAQs, got ${chapter.faq.length}`);
    assert.ok(chapter.learningObjectives.length >= 4, `${slug}: expected >=4 learning objectives`);

    // Verify upgraded AI-SEO JSON-LD output
    const chapterTerms = glossary.filter((g) => g.introducedIn === chapter.id || g.introducedIn === chapter.slug);
    assert.ok(chapterTerms.length >= 2, `${slug}: expected >=2 glossary terms introduced in chapter`);
    const ld = chapterJsonLd(chapter, chapter.seo.canonicalUrl, {
      terms: chapterTerms,
      domain,
      relatedToolUrls: [
        'https://seeingml.com/tools/llm-vram-calculator/',
        'https://seeingml.com/tools/llm-rig-lab/',
      ],
    });
    const graph = ld[0]['@graph'] as Array<Record<string, unknown>>;
    assert.ok(graph.some((n) => Array.isArray(n['@type']) && (n['@type'] as string[]).includes('TechArticle')));
    assert.ok(graph.some((n) => n['@type'] === 'FAQPage'));
    assert.ok(graph.some((n) => n['@type'] === 'BreadcrumbList'));
    assert.ok(graph.some((n) => n['@type'] === 'DefinedTermSet'), `${slug}: missing DefinedTermSet in JSON-LD`);
    const articleNode = graph.find((n) => Array.isArray(n['@type']) && (n['@type'] as string[]).includes('LearningResource'));
    assert.ok(articleNode?.speakable, `${slug}: missing SpeakableSpecification in JSON-LD`);

    // Verify checkpoint JSON
    const cp = JSON.parse(fs.readFileSync(cpPath, 'utf8')) as CheckpointContent;
    assert.equal(cp.questions.length, 3, `${slug}: expected 3 checkpoint questions`);
    const objectiveIds = new Set(chapter.learningObjectives.map((o) => o.id));
    for (const q of cp.questions) {
      assert.equal(q.type, 'multiple-choice', `${slug} ${q.id}: expected multiple-choice`);
      if (q.type === 'multiple-choice') {
        assert.equal(q.options.length, 4, `${slug} ${q.id}: expected 4 options`);
        assert.ok(q.correct >= 0 && q.correct < 4, `${slug} ${q.id}: invalid correct index`);
      }
      if (q.linkedObjective) {
        assert.ok(objectiveIds.has(q.linkedObjective), `${slug} ${q.id}: invalid linkedObjective ${q.linkedObjective}`);
      }
    }

    // Verify MDX imports, hydration, KeyTerms, internal links, ComparisonTable, DeepDive
    const mdx = fs.readFileSync(mdxPath, 'utf8');
    assert.ok(mdx.includes('<ComparisonTable'), `${slug}: missing <ComparisonTable> in 01-story.mdx`);
    assert.ok(mdx.includes('<DeepDive'), `${slug}: missing <DeepDive> in 01-story.mdx`);
    assert.ok(
      mdx.includes('/tools/llm-vram-calculator/') || mdx.includes('/tools/llm-rig-lab/'),
      `${slug}: expected tool bridge link in 01-story.mdx`,
    );

    const labFiles = fs.readdirSync(labsDir).filter((f) => f.endsWith('.tsx'));
    assert.equal(
      labFiles.length,
      chapter.interactiveCount,
      `${slug}: disk lab count (${labFiles.length}) must match chapter.json interactiveCount (${chapter.interactiveCount})`,
    );
    totalLabFiles += labFiles.length;

    for (const lf of labFiles) {
      const compName = lf.replace(/\.tsx$/, '');
      assert.ok(
        mdx.includes(`<${compName} client:load`) || mdx.includes(`<${compName} client:visible`),
        `${slug}: 01-story.mdx must render and hydrate ${compName}`,
      );
      const labSrc = fs.readFileSync(path.join(labsDir, lf), 'utf8');
      const lineCount = labSrc.split('\n').length;
      assert.ok(
        lineCount <= 380,
        `${slug}/${lf}: exceeded minimal-lab simplicity budget (${lineCount} lines > 380)`,
      );
      assert.ok(!labSrc.includes('llmVramEngine'), `${slug}/${lf}: must not import heavy llmVramEngine`);
      assert.ok(!labSrc.includes('rigPhysicsEngine'), `${slug}/${lf}: must not import heavy rigPhysicsEngine`);
    }

    for (const match of mdx.matchAll(/<KeyTerm\s+id=["']([^"']+)["']/g)) {
      assert.ok(glossaryIds.has(match[1]), `${slug}: unknown KeyTerm id "${match[1]}"`);
    }

    for (const match of mdx.matchAll(/\]\(\/learn\/([a-z0-9-]+)\//g)) {
      assert.ok(allChapterSlugs.has(match[1]), `${slug}: broken internal link /learn/${match[1]}/`);
    }
  });

  assert.equal(totalLabFiles, 16, `Expected 16 streamlined minimal Path 06 labs, got ${totalLabFiles}`);
});

test('Path 06 hygiene: zero em dashes across all new content, labs, SSR components, llms.txt & llms-full.txt', () => {
  const targets = [
    ...walkFiles(path.join(ROOT, 'src/content/topics/local-llm-systems')),
    ...PATH06_SLUGS.flatMap((slug) => walkFiles(path.join(ROOT, 'src/components/labs', slug))),
    path.join(ROOT, 'src/components/mdx/VersusCard.tsx'),
    path.join(ROOT, 'src/components/mdx/ConceptStrip.tsx'),
    path.join(ROOT, 'src/components/mdx/VisualStepFlow.tsx'),
    path.join(ROOT, 'src/lib/data/localLlmGuideData.ts'),
    path.join(ROOT, 'src/lib/data/domains.ts'),
    path.join(ROOT, 'public/llms.txt'),
    path.join(ROOT, 'public/llms-full.txt'),
  ];

  for (const file of targets) {
    const content = fs.readFileSync(file, 'utf8');
    assert.ok(!content.includes(EM_DASH), `Found forbidden em dash (U+2014) in ${path.relative(ROOT, file)}`);
  }

  const llmsFull = fs.readFileSync(path.join(ROOT, 'public/llms-full.txt'), 'utf8');
  for (const slug of PATH06_SLUGS) {
    assert.ok(llmsFull.includes(`https://seeingml.com/learn/${slug}/`), `llms-full.txt missing ${slug}`);
  }
});
