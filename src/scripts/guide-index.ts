import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { guideOutline } from '../lib/data/guideOutline';
import { DOMAINS } from '../lib/data/domains';
import type { Chapter } from '../lib/types';

const root = 'src/content/topics';
const read = (file: string) => JSON.parse(readFileSync(file, 'utf8'));

export function lessons() {
  return readdirSync(root, { withFileTypes: true })
    .filter((t) => t.isDirectory())
    .flatMap((t) => {
      const base = join(root, t.name);
      const topic = read(join(base, 'topic.json'));
      return readdirSync(join(base, 'chapters'), { withFileTypes: true })
        .filter((c) => c.isDirectory())
        .map((c) => {
          const dir = join(base, 'chapters', c.name);
          return {
            dir,
            topicOrder: topic.order,
            chapter: read(join(dir, 'chapter.json')) as Chapter,
          };
        });
    })
    .sort((a, b) => a.topicOrder - b.topicOrder || a.chapter.order - b.chapter.order);
}

export function guideIndex() {
  const all = lessons();
  const labs = (group: typeof all) =>
    group.reduce((n, v) => n + (v.chapter.interactiveCount ?? 0), 0);
  const lines = [
    '# SeeingML',
    '',
    '[Explore machine learning with interactive guides](https://seeingml.com/learn/)',
    '',
    all.length +
      ' guides and ' +
      labs(all) +
      ' labs. Start with a prediction, change an input and check what happens.',
  ];
  for (const d of DOMAINS) {
    const group = all.filter((v) => v.chapter.domainId === d.id);
    if (!group.length) continue;
    lines.push(
      '',
      '## ' + d.title + ' (' + group.length + ' guides, ' + labs(group) + ' labs)',
      '',
    );
    for (const { chapter: c } of group) {
      const url = 'https://seeingml.com/learn/' + c.slug + '/';
      lines.push('- [' + c.title + '](' + url + '). ' + c.tagline);
      const experiments = guideOutline[c.slug].filter((part) => part.lab);
      lines.push(
        '  - ' +
          experiments.map((part) => '[' + part.label + '](' + url + part.href + ')').join(' · '),
      );
    }
  }
  lines.push(
    '',
    '## Tools',
    '',
    '- [All tools](https://seeingml.com/tools/)',
    '- [LLM VRAM Calculator](https://seeingml.com/tools/llm-vram-calculator/) estimates memory under selected assumptions.',
    '- [LLM Simulation Lab](https://seeingml.com/tools/llm-rig-lab/) compares modeled hardware configurations. Verify estimates before a purchase.',
    '- [Confusion Matrix Calculator](https://seeingml.com/tools/confusion-matrix-calculator/) explores classification errors and thresholds.',
    '',
    '## Reference',
    '',
    '- [Homepage](https://seeingml.com/)',
    '- [Local LLM reference with worked examples](https://seeingml.com/llms-full.txt)',
    '- [About SeeingML](https://seeingml.com/about/)',
    '- [Changelog](https://seeingml.com/changelog/)',
    '- [XML sitemap](https://seeingml.com/sitemap-index.xml)',
    '',
  );
  return lines.join('\n');
}

if (process.argv.includes('--write-index')) writeFileSync('public/llms.txt', guideIndex());
