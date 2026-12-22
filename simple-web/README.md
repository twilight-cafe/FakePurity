# simple-web

FakeDream 的薄控制台：React 18 + TypeScript + antd 5 + Vite，只通过 `fakedream-sdk`
访问宿主，不直接 `fetch`。

```bash
npm ci
npm run dev          # http://127.0.0.1:5173
```

首次安装前先构建 SDK，`fakedream-sdk` 是指向 `../sdk` 的 `file:` 依赖：

```bash
cd ../sdk && npm ci && npm run build
```

宿主需要单独启动：

```bash
cd ../python && python -m fakedream --port 8899
```

日常从仓库根目录一条命令启动两者：`python launch.py`。

## 连接

控制台没有连接页，也不会问地址：打开即连接，成功后直接进入工作区的第一项（`数据`）。
地址由 `?backend=` 指定，并记在 `localStorage` 里，因此刷新与书签仍指向同一台宿主：

```text
http://127.0.0.1:5173/?backend=http://127.0.0.1:8899
```

缺省（无参数、也没记住过）是 `http://127.0.0.1:8899`；`launch.py` 打开页面时会把实际
端口写进这个参数，所以换端口无需手工输入。宿主没起来时页面只给一个「重试」，因为启动
宿主是 `launch.py` 的职责。

## 脚本

| 命令 | 作用 |
|---|---|
| `npm run dev` | Vite 开发服务器 |
| `npm run typecheck` | `tsc --noEmit` |
| `npm run build` | 类型检查 + 生产构建，产物在 `dist/` |
| `npm run test:e2e` | Playwright 用例；global setup 会在 8901 端口启动 Python 宿主 |

`npm run test:e2e` 需要本机有 Chrome（`npx playwright install chrome`），并使用
`<repo>/.venv` 里的解释器。测试数据写在 `.e2e-data/`（已忽略），每次运行独立。
