import { defineConfig } from 'astro/config';
import react from '@astrojs/react';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import tailwindcss from '@tailwindcss/vite';

import cloudflare from "@astrojs/cloudflare";

export default defineConfig({
  site: 'https://seeingml.com',
  output: 'static',

  integrations: [
    react(),
    mdx(),
    sitemap({
      // Exclude the dev-only playground test page from the sitemap.
      // It carries noIndex, but @astrojs/sitemap does not respect that automatically.
      filter: (page) => !page.includes('/playground-test'),
    }),
  ],

  vite: {
    plugins: [tailwindcss()],
  },

  adapter: cloudflare()
});