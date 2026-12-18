export type GuideSource = { title: string; href: string; domain: string };

// Stories use inline Markdown links. Keep the order of first mention, including
// distinct sections on the same page. Ignore examples, diagrams and site links.
export function guideSources(story: string): GuideSource[] {
  const sources = new Map<string, GuideSource>();
  const prose = story.replace(
    /<CodeBlock\b[^>]*>[\s\S]*?<\/CodeBlock>|\x60\x60\x60[\s\S]*?\x60\x60\x60/g,
    '',
  );
  const links = /(?<!!)\[([^\]\n]+)\]\((https:\/\/[^()\s]+(?:\([^()\s]*\)[^()\s]*)*)\)/g;
  for (const [, label, url] of prose.matchAll(links)) {
    const { hostname, href } = new URL(url);
    const domain = hostname.replace(/^www\./, '');
    if (domain === 'seeingml.com' || sources.has(href)) continue;
    sources.set(href, { href, domain, title: label.replace(/\x60|\*\*/g, '').trim() });
  }
  return Array.from(sources.values());
}
