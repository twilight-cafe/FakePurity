/* FakeDream · 交易日切片 · 场景层
 *
 * 只做一件事：把 days 渲染成一串从斜上方看的半透明切片，并让
 * playhead 连续地追上选中索引。DOM 结构由本文件创建，样式在
 * assets/showcase-3d.css 里，位姿计算在 math.js 里（纯函数可测）。
 *
 * 浏览器全局：FD3D.scene.createScene(stage, options)
 */
;(function (root, factory) {
  'use strict'
  root.FD3D = root.FD3D || {}
  root.FD3D.scene = factory(root.FD3D.math)
})(typeof globalThis !== 'undefined' ? globalThis : this, function (math) {
  'use strict'

  const { clamp, smoothTowards, poseFor, formatPrice, formatPct, formatIsoShort } = math

  /* 构图参数：默认值就是"墨玉立片叠串"这一版，调参只改这里 */
  const LAYOUT = {
    stepX: 50, // 沿时间轴向右的间距（片宽 230，重叠约 80%）
    stepZ: 16, // 每片向观察者靠近的距离
    liftY: 110, // 选中片升起
    liftZ: 110, // 选中片抽到最前
    scaleGain: 0.05,
    fan: -5, // 扇形偏转
    faceTurn: 21, // 升起后转向镜头
    glassAlpha: 0.07, // 未选中片的不透明度（玻璃）
    paperAlpha: 0.86, // 选中片的不透明度（纸面）
    fadePerStep: 0.042, // 距离衰减
    minOpacity: 0.06,
    tau: 0.18, // playhead 追赶目标的平滑时间常数（秒）
  }

  const createScene = (stage, options) => {
    const opts = options || {}
    const doc = stage.ownerDocument
    const reducedMotion = Boolean(opts.reducedMotion)
    const layout = Object.assign({}, LAYOUT, opts.layout || {})
    const content = typeof opts.content === 'function' ? opts.content : null

    let days = (opts.days || []).slice()
    let target = clamp(
      opts.selected === undefined ? days.length - 1 : opts.selected,
      0,
      Math.max(0, days.length - 1),
    )
    let playhead = target
    let slices = []
    let frame = 0
    let lastTime = 0
    let destroyed = false

    /* 结构：stage > parallax > camera > chain > slices ------------------ */

    const parallax = doc.createElement('div')
    parallax.className = 'fd3d-parallax'

    const camera = doc.createElement('div')
    camera.className = 'fd3d-camera'

    const chain = doc.createElement('div')
    chain.className = 'fd3d-chain'

    const thread = doc.createElement('div')
    thread.className = 'fd3d-thread'
    thread.setAttribute('aria-hidden', 'true')
    chain.appendChild(thread)

    camera.appendChild(chain)
    parallax.appendChild(camera)
    stage.appendChild(parallax)

    /* 切片 ------------------------------------------------------------- */

    const element = (tag, className, text) => {
      const node = doc.createElement(tag)
      if (className) node.className = className
      if (text !== undefined) node.textContent = text
      return node
    }

    const createSlice = (day, index) => {
      const info = content ? content(day, index) : null
      const dir = (info && info.dir) || (day.changePct >= 0 ? 'up' : 'down')
      const slice = doc.createElement('button')
      slice.type = 'button'
      slice.className = 'fd3d-slice' + (info && info.className ? ` ${info.className}` : '')
      slice.dataset.index = String(index)
      slice.dataset.dir = dir
      slice.setAttribute(
        'aria-label',
        (info && info.aria) ||
          `${day.date} ${day.weekday} 收盘 ${formatPrice(day.close)}，涨跌 ${formatPct(day.changePct)}`,
      )

      const arrow = dir === 'up' ? '↑' : '↓'

      const spine = element('span', 'fd3d-slice__spine')
      spine.setAttribute('aria-hidden', 'true')
      const date = element(
        'span',
        'fd3d-slice__date',
        (info && info.spine) || formatIsoShort(day.date),
      )
      const mark = element('span', 'fd3d-slice__mark', arrow)
      spine.append(date, mark)

      const face = element('span', 'fd3d-slice__face')
      face.setAttribute('aria-hidden', 'true')
      const close = element(
        'span',
        'fd3d-slice__close',
        (info && info.close) || formatPrice(day.close),
      )
      close.append(element('span', 'fd3d-slice__arrow', arrow))
      face.append(
        element('span', 'fd3d-slice__week', (info && info.week) || `${day.weekday} · 交易日`),
        element('span', 'fd3d-slice__day', (info && info.day) || day.date),
        element('span', 'fd3d-slice__rule'),
        close,
        element('span', 'fd3d-slice__change', (info && info.change) || formatPct(day.changePct)),
      )

      slice.append(spine, face)
      return slice
    }

    const buildSlices = () => {
      slices.forEach((node) => node.remove())
      slices = days.map((day, index) => {
        const node = createSlice(day, index)
        chain.appendChild(node)
        return node
      })
    }

    /* 渲染 ------------------------------------------------------------- */

    const render = () => {
      for (let index = 0; index < slices.length; index += 1) {
        const pose = poseFor(index, playhead, layout)
        const node = slices[index]
        node.style.transform =
          `translate3d(${pose.x.toFixed(2)}px, ${pose.y.toFixed(2)}px, ${pose.z.toFixed(2)}px) ` +
          `rotateY(${pose.turn.toFixed(2)}deg) scale(${pose.scale.toFixed(4)})`
        node.style.opacity = pose.opacity.toFixed(3)
        node.style.setProperty('--a', pose.fill.toFixed(3))
        node.style.setProperty('--w', pose.weight.toFixed(3))
      }

      /* 串线：从最早一片的底边中心出发，沿链的方向拉到最新一片 */
      const steps = Math.max(0, slices.length - 1)
      const length = steps * Math.hypot(layout.stepX, layout.stepZ)
      const angle = (-Math.atan2(layout.stepZ, layout.stepX) * 180) / Math.PI
      thread.style.width = `${length.toFixed(2)}px`
      thread.style.transform =
        `translate3d(${(-playhead * layout.stepX).toFixed(2)}px, 168px, ` +
        `${(-playhead * layout.stepZ).toFixed(2)}px) rotateY(${angle.toFixed(2)}deg)`
    }

    const tick = (time) => {
      const dt = lastTime === 0 ? 1 / 60 : Math.min((time - lastTime) / 1000, 0.05)
      lastTime = time
      playhead = smoothTowards(playhead, target, dt, reducedMotion ? 0.001 : layout.tau)
      if (Math.abs(playhead - target) < 0.0005) playhead = target
      render()
      if (playhead === target) {
        frame = 0
        lastTime = 0
        return
      }
      frame = requestAnimationFrame(tick)
    }

    const startFrame = () => {
      if (destroyed || frame) return
      lastTime = 0
      frame = requestAnimationFrame(tick)
    }

    /* 交互 ------------------------------------------------------------- */

    const select = (index, emit) => {
      if (destroyed || days.length === 0) return
      const next = clamp(Math.round(index), 0, days.length - 1)
      if (next === target) return
      target = next
      startFrame()
      if (emit && typeof opts.onSelect === 'function') opts.onSelect(next)
    }

    const onClick = (event) => {
      const node = event.target.closest ? event.target.closest('.fd3d-slice') : null
      if (!node || !chain.contains(node)) return
      select(Number(node.dataset.index), true)
    }

    const onPointerMove = (event) => {
      const rect = stage.getBoundingClientRect()
      if (rect.width === 0 || rect.height === 0) return
      const nx = (event.clientX - rect.left) / rect.width - 0.5
      const ny = (event.clientY - rect.top) / rect.height - 0.5
      parallax.style.transform =
        `rotateX(${(-ny * 2.4).toFixed(2)}deg) rotateY(${(nx * 2.4).toFixed(2)}deg)`
    }

    const onPointerLeave = () => {
      parallax.style.transform = ''
    }

    chain.addEventListener('click', onClick)
    if (!reducedMotion) {
      stage.addEventListener('pointermove', onPointerMove)
      stage.addEventListener('pointerleave', onPointerLeave)
    }

    buildSlices()
    render()

    /* 对外 API --------------------------------------------------------- */

    return {
      getSelected: () => target,
      setSelected: (index) => select(index, false),
      setDays: (nextDays) => {
        days = (nextDays || []).slice()
        target = clamp(target, 0, Math.max(0, days.length - 1))
        playhead = target
        buildSlices()
        render()
      },
      resize: () => render(),
      destroy: () => {
        destroyed = true
        if (frame) cancelAnimationFrame(frame)
        frame = 0
        chain.removeEventListener('click', onClick)
        stage.removeEventListener('pointermove', onPointerMove)
        stage.removeEventListener('pointerleave', onPointerLeave)
        parallax.remove()
      },
    }
  }

  return { createScene, LAYOUT }
})
