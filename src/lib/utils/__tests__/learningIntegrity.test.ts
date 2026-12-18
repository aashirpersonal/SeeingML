import {
  buildCorpus,
  buildHnswIndex,
  buildPresetQueries,
  searchFlat,
  searchHnsw,
} from '../vectorDbEngine';
import { linkTarget } from '../linkTarget';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { guideSources } from '../../seo/guideSources';
import { guideOutline } from '../../data/guideOutline';
import { chapterJsonLd } from '../../seo/jsonld';
import { guideIndex, lessons } from '../../../scripts/guide-index';
import type { CheckpointContent } from '../../types';
import { descentPoint, descentRun, stepSizes } from '../descentLesson';

test('homepage descent follows the slope of the displayed objective', () => {
  const h = 0.000001;
  for (const rate of stepSizes) {
    const steps = descentRun(rate);
    assert.equal(steps.length, 13);
    for (const [i, p] of steps.entries()) {
      const { x, y } = p;
      assert.ok(Math.abs(x) <= 1.7 && Math.abs(y) <= 1.45 && Number.isFinite(p.loss));
      const dx = (descentPoint(x + h, y).loss - descentPoint(x - h, y).loss) / (2 * h);
      const dy = (descentPoint(x, y + h).loss - descentPoint(x, y - h).loss) / (2 * h);
      if (i < steps.length - 1) {
        assert.ok(Math.abs(steps[i + 1].x - (x - rate * dx)) < 1e-8);
        assert.ok(Math.abs(steps[i + 1].y - (y - rate * dy)) < 1e-8);
      }
    }
  }
  const [small, medium, large] = stepSizes.map(descentRun);
  assert.ok(medium[12].loss < small[12].loss && medium[12].loss < large[12].loss);
  assert.ok(large.some((p, i) => i > 0 && p.loss > large[i - 1].loss));
});

test('every published guide keeps its link, first experiment, delayed labs and reference entry', () => {
  const index = guideIndex();
  assert.equal(
    readFileSync('public/llms.txt', 'utf8'),
    index,
    'Refresh with npm run generate:guides',
  );
  const slugs = new Set<string>();
  for (const { chapter: c, dir } of lessons()) {
    assert.ok(!slugs.has(c.slug));
    slugs.add(c.slug);
    const url = 'https://seeingml.com/learn/' + c.slug + '/';
    assert.equal(c.seo.canonicalUrl, url);
    assert.ok(index.includes('(' + url + ')'));
    const story = readFileSync(join(dir, 'sections', '01-story.mdx'), 'utf8');
    assert.ok(guideSources(story).length >= 2, c.slug + ' needs sources in the text');
    assert.match(story, /<CodeBlock language="python"/, c.slug + ' needs a Python example');
    for (const [, filename] of story.matchAll(
      /<CodeBlock language="python" filename="([\w.-]+\.py)"/g,
    )) {
      assert.ok(story.includes('./' + filename + '?raw'), 'Import the runnable file in ' + c.slug);
      const source = readFileSync(join(dir, 'sections', filename), 'utf8');
      assert.ok(source.includes('print('), filename + ' should show a result');
    }
    const directives = [...story.matchAll(/<\w+\s+client:(\w+)/g)].map((m) => m[1]);
    assert.equal(directives.length, c.interactiveCount, c.slug);
    assert.equal(directives[0], 'load', c.slug);
    assert.ok(
      directives.slice(1).every((d) => d === 'visible'),
      c.slug,
    );
  }
  assert.ok(slugs.size >= 48);
});

test('self checks have valid keys, feedback and no dominant answer position or length cue', () => {
  const positions = [0, 0, 0, 0];
  let longest = 0;
  for (const { chapter: c, dir } of lessons()) {
    const quiz: CheckpointContent = JSON.parse(
      readFileSync(join(dir, 'sections', '02-checkpoint.json'), 'utf8'),
    );
    const source = readFileSync(join(dir, 'sections', '01-story.mdx'), 'utf8');
    const practice = [...source.matchAll(/data-practice-objective="([^"]+)"/g)].map((m) => m[1]);
    const covered = new Set([...practice, ...quiz.questions.map((q) => q.linkedObjective)]);
    assert.deepEqual(covered, new Set(c.learningObjectives.map((o) => o.id)), c.slug);
    const ids = new Set<string>();
    assert.equal(quiz.chapterId, c.id);
    assert.ok(quiz.questions.length > 0);
    for (const q of quiz.questions) {
      assert.ok(!ids.has(q.id) && q.explanation.trim().length > 0, q.id);
      ids.add(q.id);
      assert.ok(
        c.learningObjectives.some((o) => o.id === q.linkedObjective),
        q.id,
      );
      if (q.type === 'multiple-choice') {
        assert.ok(q.question.trim());
        assert.equal(q.options.length, 4);
        assert.equal(new Set(q.options.map((s) => s.trim().toLowerCase())).size, 4);
        assert.ok(Number.isInteger(q.correct) && q.correct >= 0 && q.correct < 4);
        positions[q.correct]++;
        if (q.options[q.correct].length === Math.max(...q.options.map((s) => s.length))) longest++;
      } else if (q.type === 'true-or-false') {
        assert.equal(typeof q.correct, 'boolean');
        assert.ok(q.statement.trim());
      }
    }
  }
  const total = positions.reduce((a, b) => a + b);
  for (const n of positions)
    assert.ok(n / total >= 0.15 && n / total <= 0.35, positions.join(', '));
  assert.ok(longest / total < 0.4, `Longest choice is correct ${longest}/${total} times`);
});

test('the reading list keeps first mentions and fragments, excluding code and illustrations', () => {
  const story = [
    '[Docs](https://example.org/a#one) [again](https://example.org/a#one)',
    '[Paper](https://example.org/paper_(2021)) [second](https://example.org/a#two)',
    '![Photo](https://example.org/photo) [site](https://seeingml.com/learn/)',
    '<CodeBlock language="python">[Link](https://example.org/demo)</CodeBlock>',
  ].join('\n');
  const items = guideSources(story);
  assert.deepEqual(
    items.map((item) => item.title),
    ['Docs', 'Paper', 'second'],
  );
  assert.equal(items[1].href, 'https://example.org/paper_(2021)');
});

test('recorded token chips reconstruct the original bytes for both vocabularies', () => {
  const { encodings } = JSON.parse(
    readFileSync('src/components/labs/embeddings/tokenizer-examples.json', 'utf8'),
  );
  assert.deepEqual(Object.keys(encodings), ['cl100k_base', 'o200k_base']);
  for (const encoding of Object.keys(encodings)) {
    const samples = encodings[encoding];
    assert.equal(Object.keys(samples).length, 4);
    for (const name of Object.keys(samples)) {
      const { raw, tokens, slices } = samples[name];
      assert.equal(raw, encodings.cl100k_base[name].raw);
      assert.equal(slices.join(''), raw);
      const parts = slices.map(() => []);
      for (const token of tokens) {
        assert.ok(Number.isSafeInteger(token.id) && token.id >= 0);
        const bytes = token.isByte
          ? Buffer.from(token.text.replaceAll(' ', ''), 'hex')
          : Buffer.from(token.text);
        parts[token.sliceIndex].push(bytes);
      }
      slices.forEach((slice: string, index: number) =>
        assert.deepEqual(Buffer.concat(parts[index]), Buffer.from(slice)),
      );
    }
    assert.equal(samples.strawberry.slices.at(-2), ' strawberry');
  }
  assert.equal(encodings.cl100k_base.everyday.tokens[3].id, 11033);
  assert.equal(encodings.o200k_base.everyday.tokens[3].id, 12525);
  assert.equal(encodings.cl100k_base.multilingual.tokens.length, 4);
  assert.equal(encodings.o200k_base.multilingual.tokens.length, 3);
});

test('external web links open separately and internal navigation stays in this tab', () => {
  for (const link of [
    '//docs.python.org/',
    'https://github.com/',
    'http://seeingml.com.example.org',
  ]) {
    assert.deepEqual(linkTarget(link), { target: '_blank', rel: 'noopener noreferrer' });
  }
  for (const link of [
    '/learn/',
    '#sources',
    'https://seeingml.com/about/',
    'https://www.seeingml.com',
    'mailto:hello@seeingml.com',
  ]) {
    assert.deepEqual(linkTarget(link), {});
  }
});

test('the vector guide’s worked example agrees with the search at both breadths', () => {
  const docs = buildCorpus(120);
  const graph = buildHnswIndex(docs, { M: 4, efConstruction: 20 });
  const queries = buildPresetQueries();
  const water = queries[0];
  const roman = queries.find((q) => q.id === 'roman-harbors');
  assert.ok(roman);
  assert.equal(water.id, 'space-water');
  for (const q of [water, roman]) {
    assert.equal(q.vec.length, 16);
    const exact = searchFlat(docs, q.vec, 5);
    const wide = searchHnsw(graph, q.vec, { efSearch: 12, k: 5 });
    assert.equal(exact.distanceChecks, 120);
    assert.equal(wide.distanceChecks, 38);
    assert.deepEqual(
      wide.matches.map((m) => m.docId),
      exact.matches.map((m) => m.docId),
    );
  }
  const narrow = searchHnsw(graph, roman.vec, { efSearch: 1, k: 5 });
  const exact = searchFlat(docs, roman.vec, 5);
  assert.equal(narrow.distanceChecks, 20);
  assert.equal(narrow.recallAtK, 80);
  assert.deepEqual(
    narrow.matches.slice(0, 4).map((m) => m.docId),
    exact.matches.slice(0, 4).map((m) => m.docId),
  );
  assert.match(docs[narrow.matches[4].docId].title, /Angkor Wat/);
  assert.match(docs[exact.matches[4].docId].title, /Roman Aqueduct/);
});

test('experiment links follow the real MDX labs and are shared by HTML, JSON-LD and the reading index', () => {
  const index = guideIndex();
  for (const { chapter, dir } of lessons()) {
    const story = readFileSync(join(dir, 'sections', '01-story.mdx'), 'utf8');
    const outline = guideOutline[chapter.slug];
    const labs = outline.filter((part) => part.lab);
    assert.equal(new Set(outline.map((part) => part.href)).size, outline.length, chapter.slug);
    const declared = [...story.matchAll(/<(\w+Lab)\s+client:/g)].map((m) => m[1]);
    assert.deepEqual(
      labs.map((part) => part.lab),
      declared,
      chapter.slug,
    );
    const url = chapter.seo.canonicalUrl;
    const graph = chapterJsonLd(chapter, url, { experiments: labs })[0]['@graph'];
    const guide = graph.find((node) => node['@id'] === url + '#guide')!;
    const parts = guide.hasPart as Array<{ name: string; url: string }>;
    assert.deepEqual(
      parts.map((part) => part.url),
      labs.map((lab) => url + lab.href),
    );
    for (const part of parts)
      assert.ok(index.includes('[' + part.name + '](' + part.url + ')'), part.url);
  }
});
