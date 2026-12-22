/* FakeDream · 交易日切片 · 页面装配
 *
 * 把 scene（3D）、演示数据、HUD、滑条与自动播放接起来。
 * 这是"宿主"层：以后把这个目录搬进别的前端时，只需要替换
 * 数据来源（days）并保留 scene 的 createScene API。
 */
;(function (root) {
  'use strict'

  const math = root.FD3D.math
  const { generateDemoDays } = root.FD3D.demo
  const { createScene } = root.FD3D.scene

  const days = generateDemoDays({ count: 60, seed: 20261020, end: '2026-09-23' })
  const last = days.length - 1
  const reducedMotion =
    typeof root.matchMedia === 'function' &&
    root.matchMedia('(prefers-reduced-motion: reduce)').matches

  /* ?i=<0..59> 直接定位到某一天，方便截图 / 分享（默认最新一天） */
  const requested = new URLSearchParams(root.location.search).get('i')
  const initial =
    requested === null ? last : math.clamp(Number.parseInt(requested, 10) || 0, 0, last)

  const byId = (id) => document.getElementById(id)
  const stage = byId('stage')
  const slider = byId('slider')
  const bubble = byId('bubble')
  const ticks = byId('ticks')
  const playButton = byId('play')
  const playIcon = byId('play-icon')
  const playLabel = byId('play-label')
  const range = byId('range')

  const card = {
    date: byId('card-date'),
    week: byId('card-week'),
    close: byId('card-close'),
    change: byId('card-change'),
    arrow: byId('card-arrow'),
    amplitude: byId('card-amplitude'),
    volume: byId('card-volume'),
    counter: byId('card-counter'),
  }

  const chart = {
    close: byId('chart-close'),
    arrow: byId('chart-arrow'),
    plot: byId('chart-plot'),
    line: byId('chart-line'),
    area: byId('chart-area'),
    cursor: byId('chart-cursor'),
    dot: byId('chart-dot'),
    axis: byId('chart-axis'),
  }

  /* 左上折线图：固定 360×112 的 SVG 坐标，与 viewBox 一致 */
  const CHART = {
    width: 360,
    height: 112,
    padding: { left: 2, right: 2, top: 10, bottom: 10 },
  }
  const chartPoints = math.chartGeometry(
    days.map((day) => day.close),
    CHART.width,
    CHART.height,
    CHART.padding,
  )

  const chartDir = (changePct) => (changePct >= 0 ? 'up' : 'down')

  const buildChart = () => {
    chart.line.setAttribute('d', math.polylinePath(chartPoints))
    chart.area.setAttribute('d', math.areaPath(chartPoints, CHART.height))

    const fragment = document.createDocumentFragment()
    math.monthTicks(days).forEach((tick) => {
      const node = document.createElement('span')
      node.textContent = tick.label
      node.style.left = `${last === 0 ? 0 : (tick.index / last) * 100}%`
      fragment.appendChild(node)
    })
    chart.axis.appendChild(fragment)
  }

  const renderChart = () => {
    const day = days[index]
    const point = chartPoints[index]
    chart.close.textContent = math.formatPrice(day.close)
    chart.arrow.textContent = day.changePct >= 0 ? '↑' : '↓'
    chart.arrow.dataset.dir = chartDir(day.changePct)
    chart.dot.setAttribute('cx', point.x.toFixed(2))
    chart.dot.setAttribute('cy', point.y.toFixed(2))
    chart.cursor.setAttribute('x1', point.x.toFixed(2))
    chart.cursor.setAttribute('x2', point.x.toFixed(2))
  }

  /* 悬停 / 拖动折线图：横向位置 → 最近一天 */
  const onChartPointer = (event) => {
    const rect = chart.plot.getBoundingClientRect()
    if (rect.width === 0) return
    stopAutoplay()
    setIndex(math.nearestIndexFromRatio((event.clientX - rect.left) / rect.width, days.length))
  }

  chart.plot.addEventListener('pointermove', onChartPointer)
  chart.plot.addEventListener('pointerdown', onChartPointer)

  let index = initial
  let timer = 0

  const scene = createScene(stage, {
    days,
    selected: initial,
    reducedMotion,
    onSelect: (next) => {
      stopAutoplay()
      setIndex(next, false)
    },
  })

  /* HUD ---------------------------------------------------------------- */

  const renderCard = () => {
    const day = days[index]
    card.date.textContent = day.date
    card.week.textContent = day.weekday
    card.close.textContent = math.formatPrice(day.close)
    card.change.textContent = math.formatPct(day.changePct)
    card.arrow.textContent = day.changePct >= 0 ? '↑' : '↓'
    card.arrow.dataset.dir = chartDir(day.changePct)
    card.amplitude.textContent = `${day.amplitude.toFixed(2)}%`
    card.volume.textContent = math.formatVolume(day.volume)
    card.counter.textContent = `第 ${index + 1} / ${days.length} 个交易日`
  }

  const renderSlider = () => {
    slider.value = String(index)
    slider.setAttribute(
      'aria-valuetext',
      `${days[index].date} ${days[index].weekday} 收盘 ${math.formatPrice(days[index].close)}，涨跌 ${math.formatPct(days[index].changePct)}`,
    )
    bubble.textContent = math.formatIsoShort(days[index].date)
    bubble.style.left = `${last === 0 ? 0 : (index / last) * 100}%`
  }

  const setIndex = (value, updateScene) => {
    const next = math.clamp(Math.round(value), 0, last)
    index = next
    if (updateScene !== false) scene.setSelected(next)
    renderCard()
    renderChart()
    renderSlider()
  }

  /* 自动播放（可选） ---------------------------------------------------- */

  const stopAutoplay = () => {
    if (timer) {
      clearInterval(timer)
      timer = 0
    }
    playButton.setAttribute('aria-pressed', 'false')
    playIcon.textContent = '▶'
    playLabel.textContent = '自动播放'
  }

  const startAutoplay = () => {
    if (index >= last) setIndex(0)
    playButton.setAttribute('aria-pressed', 'true')
    playIcon.textContent = '❚❚'
    playLabel.textContent = '暂停'
    timer = setInterval(() => {
      if (index >= last) {
        stopAutoplay()
        return
      }
      setIndex(index + 1)
    }, 1200)
  }

  playButton.addEventListener('click', () => {
    if (timer) stopAutoplay()
    else startAutoplay()
  })

  /* 滑条 ---------------------------------------------------------------- */

  const buildTicks = () => {
    const fragment = document.createDocumentFragment()
    math.monthTicks(days).forEach((tick) => {
      const node = document.createElement('span')
      node.textContent = tick.label
      node.style.left = `${last === 0 ? 0 : (tick.index / last) * 100}%`
      fragment.appendChild(node)
    })
    ticks.appendChild(fragment)
  }

  slider.min = '0'
  slider.max = String(last)
  slider.step = '1'
  slider.value = String(initial)
  slider.addEventListener('input', () => {
    stopAutoplay()
    setIndex(Number(slider.value))
  })

  range.textContent = `${days[0].date} → ${days[last].date}`

  /* 键盘：滑条自己处理方向键，其它位置也支持切一天 ---------------------- */

  document.addEventListener('keydown', (event) => {
    if (event.target === slider) return
    if (event.altKey || event.ctrlKey || event.metaKey) return
    if (event.key === 'ArrowLeft') {
      stopAutoplay()
      setIndex(index - 1)
      event.preventDefault()
    } else if (event.key === 'ArrowRight') {
      stopAutoplay()
      setIndex(index + 1)
      event.preventDefault()
    } else if (event.key === 'Home') {
      stopAutoplay()
      setIndex(0)
      event.preventDefault()
    } else if (event.key === 'End') {
      stopAutoplay()
      setIndex(last)
      event.preventDefault()
    }
  })

  buildTicks()
  buildChart()
  setIndex(initial)
})(typeof globalThis !== 'undefined' ? globalThis : this)
