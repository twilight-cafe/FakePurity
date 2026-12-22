import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

// 文档站默认挂在站点根路径。如果部署在子路径（例如 https://example.com/doc/），
// 取消下面 base 的注释，并把结尾的斜杠保留。
export default defineConfig({
  // 部署到子路径时打开 base：
  // base: '/doc',
  // 部署前把 site 改成真实域名（只写域名，不要带 /doc），canonical 与 sitemap 才会正确：
  site: 'http://localhost:4321',
  integrations: [
    starlight({
      title: 'FakeDream',
      description:
        '单机、可复现的表格机器学习服务：两步预处理、滑动窗口、多算法训练、五种超参搜索、投票推理，全部通过 HTTP 调用。',
      logo: {
        src: './src/assets/logo.svg',
        alt: 'FakeDream',
      },
      defaultLocale: 'root',
      locales: {
        root: { label: '简体中文', lang: 'zh-CN' },
      },
      customCss: ['./src/styles/custom.css'],
      // 404 由 docs 集合的 404.md 直接渲染，避免与 Starlight 注入的同名路由冲突
      disable404Route: true,
      // 404 由 docs 集合的 404.md 直接渲染，避免与 Starlight 注入的同名路由冲突
      disable404Route: true,
      tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 },
      sidebar: [
        {
          label: '开始',
          items: [
            { label: '概览', link: '/' },
            { label: '快速开始', slug: 'getting-started' },
            { label: '架构与目录', slug: 'architecture' },
          ],
        },
        {
          label: '使用指南',
          items: [
            { label: '预处理', slug: 'guide/preprocess' },
            { label: '训练', slug: 'guide/train' },
            { label: '超参搜索', slug: 'guide/search' },
            { label: '推理与投票', slug: 'guide/infer' },
          ],
        },
        {
          label: '参考',
          items: [
            { label: '命令参考', slug: 'reference/commands' },
            { label: 'REST 视图', slug: 'reference/rest' },
            { label: '配置', slug: 'reference/config' },
            { label: '错误与状态码', slug: 'reference/errors' },
          ],
        },
        {
          label: '工程',
          items: [
            { label: '测试与验收', slug: 'engineering/testing' },
            { label: '常见问题', slug: 'faq' },
          ],
        },
      ],
    }),
  ],
});
