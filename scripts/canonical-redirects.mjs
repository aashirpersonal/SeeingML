import { existsSync, readFileSync, writeFileSync } from 'node:fs';

// Workers' automatic HTML redirects are temporary. Generate permanent aliases
// only for built directories, leaving queries and canonical paths untouched.
export function canonicalRedirects() {
  return {
    name: 'seeingml-canonical-redirects',
    hooks: {
      'astro:build:done'({ dir, pages, logger }) {
        const file = new URL('_redirects', dir);
        const rules = readFileSync(file, 'utf8');
        const paths = new Set(rules.split('\n').filter(s => s.startsWith('/')).map(s => s.split(/\s/)[0]));
        const aliases = [];
        for (const { pathname } of pages) {
          const path = '/' + pathname.replace(/^\/+|\/+$/g, '');
          if (path.startsWith('/embed/') || path === '/404') continue;
          const target = path === '/' ? '/' : path + '/';
          if (!existsSync(new URL('.' + target + 'index.html', dir))) continue;
          if (paths.has(target)) throw new Error('Redirect shadows a page at ' + target);
          const sources = [target + 'index.html'];
          if (path !== '/') sources.push(path);
          for (const source of sources) {
            if (paths.has(source)) throw new Error('Conflicting redirect at ' + source);
            paths.add(source);
            aliases.push(source + ' ' + target + ' 301');
          }
        }
        if (!aliases.length) throw new Error('No canonical HTML pages found');
        // Static rules precede the legacy /topics/* and /domains/* fallbacks.
        writeFileSync(file, '# Generated canonical HTML aliases\n' + aliases.sort().join('\n') + '\n\n' + rules);
        logger.info(`Generated ${aliases.length} permanent HTML redirects`);
      },
    },
  };
}
