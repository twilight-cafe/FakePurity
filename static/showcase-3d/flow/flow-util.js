/* FakeDream · 新 UI 流程 · 纯函数层
 *
 * 文件大小 / 行数格式化、进度阶段映射、模式名。不碰 DOM，可用 Node 测试。
 * 浏览器：FD3D.flowUtil；Node：module.exports。
 */
;(function (root, factory) {
  'use strict'
  if (typeof module === 'object' && module.exports) {
    module.exports = factory()
    return
  }
  root.FD3D = root.FD3D || {}
  root.FD3D.flowUtil = factory()
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict'

  const clamp = (value, min, max) => Math.min(max, Math.max(min, value))

  /* 1620 * 1024 * 1024 → '1.62 MB' */
  const formatBytes = (bytes) => {
    if (!Number.isFinite(bytes) || bytes <= 0) return '—'
    const units = ['B', 'KB', 'MB', 'GB']
    let value = bytes
    let unit = 0
    while (value >= 1024 && unit < units.length - 1) {
      value /= 1024
      unit += 1
    }
    return `${value.toFixed(unit === 0 ? 0 : 2)} ${units[unit]}`
  }

  /* 2832 → '2,832' */
  const formatCount = (value) => {
    if (!Number.isFinite(value)) return '—'
    return String(Math.round(value)).replace(/\B(?=(\d{3})+(?!\d))/g, ',')
  }

  /* 进度 0–1 → 当前阶段：0 读取 / 1 切分 / 2 写入 / 3 完成 */
  const progressStage = (progress) => {
    const p = clamp(progress, 0, 1)
    if (p < 0.34) return 0
    if (p < 0.72) return 1
    if (p < 1) return 2
    return 3
  }

  const MODE_LABELS = {
    column: '按列切分',
    time: '按时间切分',
    random: '随机切分',
  }

  const modeLabel = (mode) => MODE_LABELS[mode] || MODE_LABELS.column

  const STAGE_LABELS = [
    '读取 CSV 与列映射',
    '切分 train / verify / test',
    '写入 handoff.sqlite',
    '预处理完成',
  ]

  const stageLabel = (stage) => STAGE_LABELS[clamp(stage, 0, STAGE_LABELS.length - 1)]

  return {
    clamp,
    formatBytes,
    formatCount,
    progressStage,
    modeLabel,
    stageLabel,
  }
})
