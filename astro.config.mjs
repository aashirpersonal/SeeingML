import { canonicalRedirects } from './scripts/canonical-redirects.mjs';
import { defineConfig } from 'astro/config';
import react from '@astrojs/react';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  site: 'https://seeingml.com',
  output: 'static',
  trailingSlash: 'always',
  integrations: [
    react(),
    mdx(),
    canonicalRedirects(),
    sitemap({
      filter: (page) => !page.includes('/embed/'),
    }),
  ],
  vite: {
    plugins: [tailwindcss()],
    // Both scenes load on demand. Prebundle their shared dependencies before
    // a reader opens the first 3D guide, including after a cold dev start.
    optimizeDeps: {
      include: ['three', 'three/addons/controls/OrbitControls.js'],
    },
  },
});
