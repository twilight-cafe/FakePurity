// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

// https://astro.build/config
export default defineConfig({
  site: 'http://127.0.0.1:4321',
  integrations: [
    starlight({
      title: 'FakeDream',
      description:
        'Documentation for the Python-only FakeDream workbench: the HTTP host, the Python preprocessing runtime, and the TypeScript SDK and web console that talk to it.',
      favicon: '/favicon.svg',
      customCss: ['./src/styles/custom.css'],
      // 404 is rendered from src/content/docs/404.md, so Starlight must not
      // inject its own route with the same path.
      disable404Route: true,
      sidebar: [
        {
          label: 'Start here',
          items: [
            { label: 'Overview', slug: 'overview' },
            { label: 'Architecture', slug: 'architecture' },
            { label: 'Python preprocessing', slug: 'python/preprocessing' },
            { label: 'Build and test', slug: 'build' },
            { label: 'Quality gates', slug: 'quality' },
            { label: 'Troubleshooting', slug: 'troubleshooting' },
          ],
        },
        {
          label: 'Python workbench',
          items: [
            { label: 'Overview and install', slug: 'python' },
            { label: 'CLI and configuration', slug: 'python/cli' },
            { label: 'Commands', slug: 'python/commands' },
            { label: 'Preprocessing and scripts', slug: 'python/preprocessing' },
            { label: 'Training backends', slug: 'python/training' },
            { label: 'Hyper-parameter search', slug: 'python/search' },
            { label: 'Inference', slug: 'python/inference' },
            { label: 'Development and gates', slug: 'python/development' },
          ],
        },
        {
          label: 'Clients',
          items: [
            {
              label: 'TypeScript SDK',
              items: [
                { label: 'Overview and client', slug: 'sdk' },
                { label: 'Resources', slug: 'sdk/resources' },
                { label: 'Command channel', slug: 'sdk/commands' },
                { label: 'Events', slug: 'sdk/events' },
                { label: 'Errors and pagination', slug: 'sdk/errors' },
              ],
            },
            { label: 'Web console', slug: 'clients/simple-web' },
          ],
        },
      ],
    }),
  ],
});
