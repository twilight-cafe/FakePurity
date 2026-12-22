# FakePurity × V2 静态前端整合报告

## 范围

- 修改目录：`C:\Users\28373\Desktop\FakePurity`
- 未修改：`C:\Users\28373\FakeDreamV2`
- 方式：复制 V2 静态前端到 `FakePurity/static`，追加兼容层；原有 V2 程序保持可用

## 新增文件

```text
static/                     V2 静态前端副本
static/v3-panel.js          新增 V3 高级选项抽屉
static/v3-panel.css         抽屉样式，沿用现有色板与字体
launch_static.py            启动 FakePurity 后端 + 静态 UI
STATIC-UI.md                使用说明
```

## 后端兼容改动

`python/fakedream/http/routes.py` 的 `/v1/workspaces/:name/models` 追加：

```json
"data_source": "02_csi300_daily.csv",
"features": ["date", "open", "..."],
"columns": [...]
```

只追加字段，原有字段保持不变。

## 兼容层

`static/fd-api.js`:

- `preprocess action=auto` → FakePurity 显式 `steps` + `split`
- `/v1/showcase` → 用 `/history`、`/models`、`/inferences` 合成
- `/showcase/lock` → 本地 no-op
- `/v1/capabilities`
- `/jobs/:id/cancel`
- `DELETE files`
- `settings`
- 模型 `features` / `data_source`

## 新功能入口

高级页面右上角：

```text
V3 高级选项
```

现有 9 步页面、3D 动画、beginner、flow、showcase 全部保留。

抽屉覆盖：

- 数据预览 / 上传多格式 / 删除
- 61 个预处理步骤的目录、流程链、5 种切分
- 训练参数、批量、threads、device、停止
- 7 种搜索策略、space、options、时间限制
- 5 种提交模式
- 权重、teacher forcing、滚动重训
- settings、capabilities

## 验证

```text
FakePurity health        ok
静态 advanced / beginner 200
V2 自动预处理适配         通过
用户 CSV 按列切分         通过
用户 CSV 按时间切分       通过
beginner 示例训练         通过
新一轮 showcase           通过
```

## 注意

- FakePurity 后端仍使用自己的 Python 环境；需先安装 `python/requirements.txt`
- 旧 V2 数据与 FakePurity 的 `fakedream-model/2` 模型格式不同，不要直接混用
- V3 抽屉默认收起，不改变原页面交互
