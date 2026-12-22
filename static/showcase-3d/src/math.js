/* FakeDream · 交易日切片 · 纯函数层
 *
 * 这个文件不碰 DOM：投影用的位姿、缓动、日期与数字格式化都在这里，
 * 因此可以用 `node --test`（tests/math.test.cjs）直接覆盖。
 * 浏览器里通过 <script> 暴露为 FD3D.math；Node 里走 module.exports。
 */
;(function (root, factory) {
  'use strict'
  if (typeof module === 'object' && module.exports) {
    module.exports = factory()
    return
  }
  root.FD3D = root.FD3D || {}
  root.FD3D.math = factory()
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict'

  /* 数值 ----------------------------------------------------------------- */

  const clamp = (value, min, max) => Math.min(max, Math.max(min, value))

  const lerp = (from, to, t) => from + (to - from) * t

  /* 指数逼近：让 playhead 连续地追上目标索引。
   * dt / tau 单位都是秒；dt 为 0 时原样返回，避免首帧跳变。 */
  const smoothTowards = (current, target, dt, tau) =>
    current + (target - current) * (1 - Math.exp(-dt / tau))

  /* 键盘 / 自动播放用的单步：越界夹住 */
  const stepIndex = (index, count, delta) => clamp(index + delta, 0, count - 1)

  /* 日期 ----------------------------------------------------------------- */

  const WEEKDAYS = ['周日', '周一', '周二', '周三', '周四', '周五', '周六']

  const weekdayOf = (iso) => {
    const parts = iso.split('-')
    const year = Number(parts[0])
    const month = Number(parts[1])
    const day = Number(parts[2])
    return WEEKDAYS[new Date(Date.UTC(year, month - 1, day)).getUTCDay()]
  }

  /* '2026-09-22' → '09-22' */
  const formatIsoShort = (iso) => iso.slice(5)

  /* 数字 → '4,312.07' */
  const formatPrice = (value) => {
    const parts = value.toFixed(2).split('.')
    const integer = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',')
    return `${integer}.${parts[1]}`
  }

  /* 数字 → '+0.62%' / '−0.62%' / '0.00%'（单色系统里用正负号承载涨跌） */
  const formatPct = (value) => {
    if (value === 0) return '0.00%'
    const sign = value > 0 ? '+' : '−'
    return `${sign}${Math.abs(value).toFixed(2)}%`
  }

  /* 数字 → '2.84 亿' */
  const formatVolume = (value) => `${value.toFixed(2)} 亿`

  /* 每个月的第一天所在索引 → 滑条刻度 */
  const monthTicks = (days) => {
    const ticks = []
    let month = ''
    days.forEach((day, index) => {
      const current = day.date.slice(0, 7)
      if (current !== month) {
        ticks.push({ index, label: `${current.slice(5)}月` })
        month = current
      }
    })
    return ticks
  }

  /* 位姿 -----------------------------------------------------------------
   * 链上第 index 片在 playhead 处的形状：
   *   weight   距离 playhead 的接近度（整数时恰有一片为 1）
   *   x / z    沿链的平移（越新越靠右、越靠近观察者）
   *   y        升起量
   *   turn     绕 Y 的扇形 + 升起后转向镜头
   *   fill     玻璃 → 纸面的不透明度（0.055 → 0.74）
   *   opacity  距离衰减（元素整体，含文字）
   * 纯函数：scene.js 每帧调用，测试里直接断言。
   */
  const poseFor = (index, playhead, layout) => {
    const delta = index - playhead
    const distance = Math.abs(delta)
    const weight = clamp(1 - distance, 0, 1)
    return {
      weight,
      x: delta * layout.stepX,
      y: -weight * layout.liftY,
      z: delta * layout.stepZ + weight * layout.liftZ,
      scale: 1 + weight * layout.scaleGain,
      turn: layout.fan + weight * layout.faceTurn,
      fill: lerp(layout.glassAlpha, layout.paperAlpha, weight),
      opacity: clamp(1 - distance * layout.fadePerStep, layout.minOpacity, 1),
    }
  }

  /* 折线图 ---------------------------------------------------------------
   * 把一串收盘价映射成 SVG 坐标：x 等距、y 按 min/max 归一。
   * 纯函数，页面里的 SVG path 由它生成，测试直接断言。
   */
  const chartGeometry = (values, width, height, padding) => {
    if (!values.length) return []
    const min = Math.min.apply(null, values)
    const max = Math.max.apply(null, values)
    const span = max - min || 1
    const innerWidth = Math.max(0, width - padding.left - padding.right)
    const innerHeight = Math.max(0, height - padding.top - padding.bottom)
    return values.map((value, index) => {
      const ratio = values.length <= 1 ? 0 : index / (values.length - 1)
      return {
        x: padding.left + ratio * innerWidth,
        y: padding.top + (1 - (value - min) / span) * innerHeight,
      }
    })
  }

  const polylinePath = (points) => {
    if (!points.length) return ''
    return points
      .map((point, index) => `${index === 0 ? 'M' : 'L'}${point.x.toFixed(2)} ${point.y.toFixed(2)}`)
      .join(' ')
  }

  const areaPath = (points, baseline) => {
    if (!points.length) return ''
    const first = points[0]
    const last = points[points.length - 1]
    return `${polylinePath(points)} L${last.x.toFixed(2)} ${baseline.toFixed(2)} L${first.x.toFixed(2)} ${baseline.toFixed(2)} Z`
  }

  /* 指针横向比例（0–1）→ 最近的一天 */
  const nearestIndexFromRatio = (ratio, count) => {
    if (count <= 1) return 0
    return clamp(Math.round(clamp(ratio, 0, 1) * (count - 1)), 0, count - 1)
  }

  return {
    clamp,
    lerp,
    smoothTowards,
    stepIndex,
    weekdayOf,
    formatIsoShort,
    formatPrice,
    formatPct,
    formatVolume,
    monthTicks,
    poseFor,
    chartGeometry,
    polylinePath,
    areaPath,
    nearestIndexFromRatio,
  }
})
