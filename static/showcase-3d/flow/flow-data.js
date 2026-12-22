/* FakeDream · 新 UI · 数据分组
 *
 * 以 60 个交易日为一片：
 *   - 先按 60 从最新往回切，保证最新一组总是完整 60 天；
 *   - 最旧不足 60 天的一组单独保留（标注天数）；
 *   - 组数由数据行数决定，上不设限。
 *
 * 纯函数，浏览器：FD3D.flowData；Node：module.exports。
 */
;(function (root, factory) {
  'use strict'
  if (typeof module === 'object' && module.exports) {
    module.exports = factory(require('../src/math.js'))
    return
  }
  root.FD3D = root.FD3D || {}
  root.FD3D.flowData = factory(root.FD3D.math)
})(typeof globalThis !== 'undefined' ? globalThis : this, function (math) {
  'use strict'

  const { clamp, weekdayOf } = math

  const mulberry32 = (seed) => {
    let state = seed >>> 0
    return () => {
      state = (state + 0x6d2b79f5) >>> 0
      let t = state
      t = Math.imul(t ^ (t >>> 15), t | 1)
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    }
  }

  const gaussian = (random) => {
    const u = Math.max(random(), Number.EPSILON)
    const v = random()
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
  }

  const round2 = (value) => Math.round(value * 100) / 100

  const isoOf = (date) => date.toISOString().slice(0, 10)

  const previousWeekday = (date) => {
    const cursor = new Date(date.getTime())
    do {
      cursor.setUTCDate(cursor.getUTCDate() - 1)
    } while (cursor.getUTCDay() === 0 || cursor.getUTCDay() === 6)
    return cursor
  }

  /* 在 latest 前面补更早的交易日，凑满 targetCount 行。
   * 最新 60 天保持 latest 原样（与现有 3D 页的演示数据一致），
   * 更早的日期用固定种子生成，保证可复现。 */
  const prependDays = (latest, targetCount, seed) => {
    const count = Math.max(0, Math.round(targetCount || 0))
    if (!latest.length) return []
    if (count <= latest.length) return latest.slice(latest.length - count)
    const random = mulberry32(seed === undefined ? 20261021 : seed)
    const older = []
    let cursor = new Date(`${latest[0].date}T00:00:00Z`)
    let close = latest[0].close
    let first = true
    const need = count - latest.length
    for (let index = 0; index < need; index += 1) {
      cursor = previousWeekday(cursor)
      const changePct = clamp(gaussian(random) * 0.92 + 0.04, -3.4, 3.2)
      /* 第一段倒退必须和最新一天已有的 changePct 对齐，否则两段连接处对不上 */
      const stepPct = first ? latest[0].changePct : changePct
      first = false
      close = close / (1 + stepPct / 100)
      const amplitude = clamp(Math.abs(changePct) + 0.32 + random() * 1.05, 0.35, 3.4)
      const volume = 1.55 + random() * 2.7
      const date = isoOf(cursor)
      older.push({
        date,
        weekday: weekdayOf(date),
        close: round2(close),
        changePct: 0,
        amplitude: round2(amplitude),
        volume: round2(volume),
      })
    }
    older.reverse()
    /* 按相邻收盘重算每日涨跌，保证 K 线/折线与当日涨跌一致 */
    older.forEach((day, index) => {
      day.changePct = index === 0 ? 0 : round2((day.close / older[index - 1].close - 1) * 100)
    })
    return older.concat(latest)
  }

  /* days 升序；size=60。组也按时间升序返回，最后一组是最新一组。 */
  const groupDays = (days, size) => {
    const step = Math.max(1, Math.round(size || 60))
    const groups = []
    let end = days.length
    while (end > 0) {
      const start = Math.max(0, end - step)
      const chunk = days.slice(start, end)
      const first = chunk[0]
      const last = chunk[chunk.length - 1]
      groups.push({
        startDate: first.date,
        endDate: last.date,
        dayCount: chunk.length,
        changePct: round2((last.close / first.close - 1) * 100),
        days: chunk,
      })
      end = start
    }
    return groups.reverse()
  }

  return { prependDays, groupDays }
})
