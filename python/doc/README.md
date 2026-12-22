# FakeDream 文档站

用 [Astro Starlight](https://starlight.astro.build/) 构建的静态文档站。内容页在
`src/content/docs/`，导航与站点配置在 `astro.config.mjs`。

## 本地开发

```bash
npm install
npm run dev       # http://localhost:4321
```

## 构建与预览

```bash
npm run build     # 产物在 dist/
npm run preview   # 预览 dist
```

## 目录

```text
astro.config.mjs        站点标题、侧边栏、主题、base/site
src/content.config.ts   docs 与 i18n 集合
src/content/docs/       文档页（Markdown / MDX）
src/content/i18n/       UI 文案覆盖
src/assets/logo.svg     Logo
src/styles/custom.css   少量样式点缀
public/favicon.svg      Favicon
```

## 部署

- 站点根路径：直接 `npm run build`，把 `dist/` 作为静态目录。
- 子路径 `/doc`：打开 `astro.config.mjs` 里的 `base: '/doc'`，重新构建，把 `dist/` 放到 `/doc`。
- 公网部署前把 `site` 改成真实域名，canonical 与 sitemap 才会正确。

## 新增一页

1. 在 `src/content/docs/` 下新建 `.md` 或 `.mdx`（需要 Starlight 组件时用 `.mdx`，并在 frontmatter
   后 `import { Aside } from '@astrojs/starlight/components';`）。
2. 写 frontmatter：至少 `title`，建议带 `description`。
3. 在 `astro.config.mjs` 的 `sidebar` 里加 `slug`（不含扩展名）。
4. `npm run build` 确认没有断链和构建警告。
