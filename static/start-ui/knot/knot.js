
(function () {
  'use strict'

  var canvas = document.getElementById('knot-canvas')
  var bgCanvas = document.getElementById('knot-bg-canvas')
  var app = document.getElementById('knot-app')
  var word = document.getElementById('knot-word')
  var skip = document.getElementById('knot-skip')
  var ctx = canvas.getContext('2d')
  var bgCtx = bgCanvas.getContext('2d')
  var bgSeed = Math.floor(Math.random() * 1e9)

  var params = new URLSearchParams(window.location.search)
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)')
  var END = 6200
  var DUR = END
  var visible = 0
  var raf = 0
  var start = 0
  var finished = false
  var transitioned = false
  var transitioning = false
  var frozenAt = null
  var chartReveal = 0
  var candles = []
  var liveStarted = false
  var liveRaf = 0
  var liveLast = 0
  var liveScroll = 0
  var liveRandom = null
  var viewMin = 0.03
  var viewMax = 0.97
  var width = 0
  var height = 0

  var DEG = Math.PI / 180
  var VIEW = { rx: -18 * DEG, ry: -28 * DEG, dist: 18 }

  var OUT = 4
  var IN = 2.5

  function clamp(value, a, b) {
    return Math.max(a, Math.min(b, value))
  }

  function smooth(value) {
    var x = clamp(value, 0, 1)
    return x * x * (3 - 2 * x)
  }

  function lerp(a, b, t) {
    return a + (b - a) * t
  }

  function layoutFor(t) {
    var upX = clamp((t - 4800) / 1400, 0, 1)
    var up = 1 - Math.pow(1 - upX, 3)
    var mobile = width < 700
    var base = mobile ? width * 0.055 : Math.min(38, height * 0.045)
    return {
      cx: width / 2,
      cy: height * (0.41 - (mobile ? 0.18 : 0.13) * up),
      scale: base * (1 - 0.2 * up),
      up: up,
    }
  }

  function project(point, layout) {
    var x = point[0]
    var y = point[1]
    var z = point[2]

    var cy = Math.cos(VIEW.ry)
    var sy = Math.sin(VIEW.ry)
    var x1 = x * cy + z * sy
    var z1 = -x * sy + z * cy

    var cx = Math.cos(VIEW.rx)
    var sx = Math.sin(VIEW.rx)
    var y1 = y * cx - z1 * sx
    var z2 = y * sx + z1 * cx

    var k = VIEW.dist / (VIEW.dist - z2)
    var s = layout.scale
    return [layout.cx + x1 * k * s, layout.cy - y1 * k * s, z2]
  }

  function square(half) {
    return [
      [-half, -half],
      [half, -half],
      [half, half],
      [-half, half],
    ]
  }

  var OUTER = square(OUT)
  var INNER = square(IN)

  function rotateZ(point, angle) {
    var c = Math.cos(angle)
    var s = Math.sin(angle)
    return [point[0] * c - point[1] * s, point[0] * s + point[1] * c]
  }

  function framePoints(rot, z, scale) {
    var s = scale || 1
    var outer = OUTER.map(function (p) {
      var r = rotateZ(p, rot)
      return [r[0] * s, r[1] * s, z]
    })
    var inner = INNER.map(function (p) {
      var r = rotateZ(p, rot)
      return [r[0] * s, r[1] * s, z]
    })
    return { outer: outer, inner: inner }
  }

  function frameFaces(rot, zBack, zFront, kind, scale) {
    var f = framePoints(rot, zFront, scale)
    var b = framePoints(rot, zBack, scale)
    var faces = []

    function quad(points, material, role) {
      faces.push({ points: points, material: material, role: role })
    }

    for (var i = 0; i < 4; i++) {
      var j = (i + 1) % 4
      quad(
        [f.outer[i], f.outer[j], f.inner[j], f.inner[i]],
        kind === 'a' ? 'paper' : 'glass',
        'front',
      )
      quad(
        [b.outer[i], b.outer[j], b.inner[j], b.inner[i]],
        'glass',
        'back',
      )
      quad(
        [f.outer[i], f.outer[j], b.outer[j], b.outer[i]],
        kind === 'b' ? 'paper' : 'glass',
        'outer-side',
      )
      quad(
        [f.inner[i], f.inner[j], b.inner[j], b.inner[i]],
        'glass',
        'inner-side',
      )
    }
    return faces
  }

  function frameEdges(rot, zBack, zFront, scale) {
    var f = framePoints(rot, zFront, scale)
    var b = framePoints(rot, zBack, scale)
    var edges = []
    for (var i = 0; i < 4; i++) {
      var j = (i + 1) % 4
      edges.push([f.outer[i], f.outer[j]])
      edges.push([f.inner[i], f.inner[j]])
      edges.push([b.outer[i], b.outer[j]])
      edges.push([b.inner[i], b.inner[j]])
      edges.push([f.outer[i], b.outer[i]])
      edges.push([f.inner[i], b.inner[i]])
    }
    return edges
  }

  function faceDepth(points, layout) {
    var sum = 0
    for (var i = 0; i < points.length; i++) sum += project(points[i], layout)[2]
    return sum / points.length
  }

  function drawFaces(faces, layout, fill) {
    var projected = faces.map(function (face) {
      return {
        face: face,
        points: face.points.map(function (p) {
          return project(p, layout)
        }),
        depth: faceDepth(face.points, layout),
      }
    })
    projected.sort(function (a, b) {
      return a.depth - b.depth
    })

    projected.forEach(function (item) {
      var face = item.face
      var points = item.points
      if (points.length < 3) return
      ctx.beginPath()
      ctx.moveTo(points[0][0], points[0][1])
      for (var i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1])
      ctx.closePath()

      if (face.material === 'paper') {
        ctx.fillStyle = 'rgba(244,241,232,' + (0.92 * fill).toFixed(3) + ')'
        ctx.fill()
        ctx.strokeStyle = 'rgba(21,21,19,' + (0.22 + 0.52 * fill).toFixed(3) + ')'
        ctx.lineWidth = 1
        ctx.stroke()
      } else {
        ctx.fillStyle = 'rgba(244,241,232,' + (0.045 * fill).toFixed(3) + ')'
        ctx.fill()
        ctx.strokeStyle = 'rgba(244,241,232,' + (0.22 + 0.5 * fill).toFixed(3) + ')'
        ctx.lineWidth = 1
        ctx.stroke()
      }
    })
  }

  function drawEdges(edges, layout, progress, color, width, alpha) {
    if (progress <= 0) return
    var total = edges.length
    var count = progress * total
    var full = Math.floor(count)
    var part = count - full

    ctx.strokeStyle = color
    ctx.lineWidth = width
    ctx.globalAlpha = alpha
    ctx.lineCap = 'round'

    for (var i = 0; i < full && i < total; i++) {
      var a = project(edges[i][0], layout)
      var b = project(edges[i][1], layout)
      ctx.beginPath()
      ctx.moveTo(a[0], a[1])
      ctx.lineTo(b[0], b[1])
      ctx.stroke()
    }
    if (full < total && part > 0) {
      var e = edges[full]
      var p0 = project(e[0], layout)
      var p1 = project(e[1], layout)
      ctx.beginPath()
      ctx.moveTo(p0[0], p0[1])
      ctx.lineTo(lerp(p0[0], p1[0], part), lerp(p0[1], p1[1], part))
      ctx.stroke()
    }
    ctx.globalAlpha = 1
  }

  function renderAt(t, force) {
    var layout = layoutFor(t)
    ctx.clearRect(0, 0, width, height)

    var bp = smooth((t - 1000) / 1800)
    var bRot = 45 * DEG * bp
    var bBack = lerp(1.2, -2.4, bp)
    var bFront = lerp(2.4, -1.2, bp)
    var fill = smooth((t - 2800) / 1200)
    var pa = clamp(t / 1000, 0, 1)
    var pb = clamp((t - 1000) / 900, 0, 1)
    var bScale = lerp(1, 0.9, bp)

    var aFaces = frameFaces(0, 1.2, 2.4, 'a', 1)
    var bFaces = frameFaces(bRot, bBack, bFront, 'b', bScale)
    var faces = aFaces.concat(bFaces)

    if (fill > 0.001) drawFaces(faces, layout, fill)


    if (fill < 0.985) {
      var fade = 1 - fill
      drawEdges(frameEdges(0, 1.2, 2.4, 1), layout, pa, 'rgba(244,241,232,.9)', 1.25, 0.75 + 0.25 * fade)
      drawEdges(frameEdges(bRot, bBack, bFront, bScale), layout, pb, 'rgba(244,241,232,.72)', 1.1, 0.8 * fade)
    }

    if (fill > 0.5) {
      var paperEdge = 'rgba(244,241,232,' + (0.25 * fill).toFixed(3) + ')'
      drawEdges(frameEdges(0, 1.2, 2.4, 1), layout, 1, paperEdge, 1.2, 1)
    }
  }

  
  function mulberry32(seed) {
    return function () {
      seed |= 0
      seed = (seed + 0x6d2b79f5) | 0
      var t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    }
  }

  function candleCount() {
    return width < 700 ? 16 : 28
  }

  function makeCandle(open, close, random) {
    return {
      open: open,
      close: close,
      high: Math.min(0.99, Math.max(open, close) + random() * 0.055),
      low: Math.max(0.01, Math.min(open, close) - random() * 0.055),
    }
  }

  function seedCandles(count) {
    var random = mulberry32(bgSeed)
    var out = []
    var prev = 0.1
    var swing = 0
    for (var i = 0; i < count; i++) {
      var t = count === 1 ? 1 : i / (count - 1)
      var target = 0.1 + 0.77 * t
      swing = swing * 0.52 + (random() - 0.5) * 0.34
      var close = clamp(target + swing + (random() - 0.5) * 0.06, 0.03, 0.97)
      out.push(makeCandle(prev, close, random))
      prev = close
    }
    candles = out
    liveRandom = mulberry32((bgSeed ^ 0x9e3779b9) >>> 0)
  }

  function ensureCandles() {
    var wanted = candleCount() + 1
    if (candles.length !== wanted) seedCandles(wanted)
  }

  function pushLiveCandle() {
    var n = candleCount()
    var last = candles[candles.length - 1]
    if (!last) return
    var open = last.close
    var close = clamp(open + 0.006 + (liveRandom() - 0.5) * 0.14, 0.02, 0.98)
    candles.push(makeCandle(open, close, liveRandom))
    while (candles.length > n + 1) candles.shift()
  }

  function drawBackground(reveal, scroll) {
    var dpr = Math.min(2, window.devicePixelRatio || 1)
    var p = clamp(reveal || 0, 0, 1)
    var shift = clamp(scroll || 0, 0, 1)

    var cw = Math.round(width * dpr)
    var ch = Math.round(height * dpr)
    if (bgCanvas.width !== cw || bgCanvas.height !== ch) {
      bgCanvas.width = cw
      bgCanvas.height = ch
      bgCanvas.style.width = width + 'px'
      bgCanvas.style.height = height + 'px'
    }
    bgCtx.setTransform(dpr, 0, 0, dpr, 0, 0)
    bgCtx.clearRect(0, 0, width, height)
    if (p <= 0) return

    ensureCandles()

    var n = candleCount()
    var left = width * 0.015
    var right = width * 0.985
    var top = height * 0.055
    var bottom = height * 0.945
    var step = (right - left) / n
    var bodyW = Math.min(30, Math.max(10, step * 0.56))
    var revealX = left + (right - left) * p


    var min = 1
    var max = 0
    for (var k = 0; k < candles.length; k++) {
      var c = candles[k]
      min = Math.min(min, c.low, c.open, c.close)
      max = Math.max(max, c.high, c.open, c.close)
    }
    var pad = Math.max(0.035, (max - min) * 0.09)
    min -= pad
    max += pad
    if (max - min < 0.28) {
      var mid = (min + max) / 2
      min = mid - 0.14
      max = mid + 0.14
    }
    if (liveStarted) {
      viewMin += (min - viewMin) * 0.12
      viewMax += (max - viewMax) * 0.12
    } else {
      viewMin = min
      viewMax = max
    }
    var range = Math.max(0.001, viewMax - viewMin)

    bgCtx.save()
    bgCtx.beginPath()
    bgCtx.rect(0, 0, revealX + 2, height)
    bgCtx.clip()

    bgCtx.lineWidth = 1
    bgCtx.strokeStyle = 'rgba(244,241,232,.055)'
    for (var gy = 0; gy <= 3; gy++) {
      var yy = top + ((bottom - top) * gy) / 3
      bgCtx.beginPath()
      bgCtx.moveTo(left, yy)
      bgCtx.lineTo(right, yy)
      bgCtx.stroke()
    }
    for (var gx = 0; gx <= 7; gx++) {
      var xx = left + ((right - left) * gx) / 7
      bgCtx.beginPath()
      bgCtx.moveTo(xx, top)
      bgCtx.lineTo(xx, bottom)
      bgCtx.stroke()
    }

    function yOf(value) {
      return bottom - ((value - viewMin) / range) * (bottom - top)
    }

    for (var i = 0; i < candles.length; i++) {
      var item = candles[i]
      var x = left + (i - shift) * step + step / 2
      var yHigh = yOf(item.high)
      var yLow = yOf(item.low)
      var yOpen = yOf(item.open)
      var yClose = yOf(item.close)
      var up = item.close >= item.open
      var wickColor = up ? '192,138,82' : '154,154,148'
      var bodyTop = up ? '226,181,124' : '196,196,188'
      var bodyMid = up ? '192,138,82' : '154,154,148'
      var bodyBottom = up ? '128,82,40' : '96,96,92'

      bgCtx.strokeStyle = 'rgba(' + wickColor + ',.62)'
      bgCtx.lineWidth = 1.15
      bgCtx.beginPath()
      bgCtx.moveTo(x, yHigh)
      bgCtx.lineTo(x, yLow)
      bgCtx.stroke()

      var by = Math.min(yOpen, yClose)
      var bh = Math.max(3, Math.abs(yClose - yOpen))
      var grad = bgCtx.createLinearGradient(0, by, 0, by + bh)
      grad.addColorStop(0, 'rgba(' + bodyTop + ',.86)')
      grad.addColorStop(0.55, 'rgba(' + bodyMid + ',.68)')
      grad.addColorStop(1, 'rgba(' + bodyBottom + ',.52)')
      bgCtx.fillStyle = grad
      bgCtx.fillRect(x - bodyW / 2, by, bodyW, bh)
      bgCtx.strokeStyle = up ? 'rgba(226,181,124,.72)' : 'rgba(196,196,188,.62)'
      bgCtx.lineWidth = 1
      bgCtx.strokeRect(x - bodyW / 2, by, bodyW, bh)
    }


    if (p < 0.998) {
      bgCtx.strokeStyle = 'rgba(244,241,232,.12)'
      bgCtx.lineWidth = 1
      bgCtx.beginPath()
      bgCtx.moveTo(revealX, top)
      bgCtx.lineTo(revealX, bottom)
      bgCtx.stroke()
    }

    bgCtx.restore()
  }

  var LIVE_INTERVAL = 1500

  function liveTick(now) {
    if (!liveStarted) return
    var elapsed = now - liveLast
    if (elapsed > LIVE_INTERVAL * 2) {
      liveLast = now
      elapsed = 0
    }
    liveScroll = clamp(elapsed / LIVE_INTERVAL, 0, 1)
    drawBackground(1, liveScroll)
    if (elapsed >= LIVE_INTERVAL) {
      pushLiveCandle()
      liveLast = now
      liveScroll = 0
    }
    liveRaf = requestAnimationFrame(liveTick)
  }

  function startLiveChart() {
    if (liveStarted || reduced.matches) return
    ensureCandles()
    liveStarted = true
    liveLast = performance.now()
    liveScroll = 0
    drawBackground(1, 0)
    liveRaf = requestAnimationFrame(liveTick)
  }

  function finish(instant) {
    if (finished) return
    finished = true
    if (raf) cancelAnimationFrame(raf)
    raf = 0
    visible = END
    if (instant) {
      app.classList.add('is-instant')
    }
    app.classList.add('is-title', 'is-final')
    skip.hidden = true
    chartReveal = 1
    drawBackground(1, 0)
    renderAt(END, true)
    if (instant) {
      requestAnimationFrame(function () {
        requestAnimationFrame(function () {
          app.classList.remove('is-instant')
        })
      })
    }
    try {
      sessionStorage.setItem('startui.knot.seen', '1')
    } catch (error) {
      
    }
    document.querySelectorAll('[data-mode]').forEach(function (link) {
      link.removeAttribute('aria-disabled')
    })
    startLiveChart()
  }

  function shouldPlay() {
    if (params.get('intro') === '0') return false
    if (reduced.matches) return false
    if (params.get('intro') === '1') return true
    try {
      return sessionStorage.getItem('startui.knot.seen') !== '1'
    } catch (error) {
      return true
    }
  }

  function resize() {
    var dpr = Math.min(2, window.devicePixelRatio || 1)
    width = window.innerWidth
    height = window.innerHeight
    canvas.width = Math.round(width * dpr)
    canvas.height = Math.round(height * dpr)
    canvas.style.width = width + 'px'
    canvas.style.height = height + 'px'
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    drawBackground(chartReveal, liveStarted ? liveScroll : 0)
    if (frozenAt !== null) renderAt(frozenAt, true)
    else if (finished) renderAt(END, true)
    else if (start > 0) renderAt(Math.min(END, performance.now() - start), false)
  }

  function tick(now) {
    if (finished) return
    if (!start) start = now
    var t = Math.min(END, now - start)
    visible = t
    renderAt(t, false)
    if (t >= 4000) app.classList.add('is-title')
    if (t >= 4800) {
      app.classList.add('is-final')
      chartReveal = smooth((t - 5000) / 1200)
      drawBackground(chartReveal, 0)
    }
    if (t >= END) {
      finish(false)
      return
    }
    raf = requestAnimationFrame(tick)
  }

  
  function canvasVisualBounds() {
    var rect = canvas.getBoundingClientRect()
    var cw = canvas.width
    var ch = canvas.height
    try {
      var data = ctx.getImageData(0, 0, cw, ch).data
      var minX = cw
      var minY = ch
      var maxX = -1
      var maxY = -1
      for (var y = 0; y < ch; y += 2) {
        for (var x = 0; x < cw; x += 2) {
          if (data[(y * cw + x) * 4 + 3] > 8) {
            if (x < minX) minX = x
            if (x > maxX) maxX = x
            if (y < minY) minY = y
            if (y > maxY) maxY = y
          }
        }
      }
      if (maxX >= minX && maxY >= minY) {
        var sx = rect.width / cw
        var sy = rect.height / ch
        return {
          left: rect.left + minX * sx,
          top: rect.top + minY * sy,
          width: Math.max(1, (maxX - minX + 1) * sx),
          height: Math.max(1, (maxY - minY + 1) * sy),
        }
      }
    } catch (error) {
      
    }
    var size = Math.min(width * 0.28, height * 0.42)
    return {
      left: width / 2 - size / 2,
      top: height * 0.28 - size / 2,
      width: size,
      height: size,
    }
  }

  function storeChartSnapshot() {
    try {
      sessionStorage.setItem('fd.knot.chart', bgCanvas.toDataURL('image/png'))
    } catch (error) {
      /* 隐私模式 / 配额不足：高级页退回纯色背景 */
    }
  }

  function startAdvancedTransition(href) {
    if (transitioning) return
    transitioning = true
    storeChartSnapshot()
    app.classList.add('is-transitioning')

    var mobile = window.innerWidth <= 940
    var iconTarget = mobile
      ? { left: 58, top: 25, size: 28 }
      : { left: 110.95, top: 24, size: 34 }
    var nameTarget = mobile
      ? { left: 94, top: 26.64, size: 24.7 }
      : { left: 154.95, top: 28.64, size: 24.7 }

    var bounds = canvasVisualBounds()
    var icon = document.createElement('img')
    icon.className = 'knot-transition-icon'
    icon.alt = ''
    icon.src = '../../showcase-3d/assets/knot-mark.png'
    icon.style.left = bounds.left + 'px'
    icon.style.top = bounds.top + 'px'
    icon.style.width = bounds.width + 'px'
    icon.style.height = bounds.height + 'px'
    icon.style.transition =
      'left 1s cubic-bezier(0.22,1,0.3,1), top 1s cubic-bezier(0.22,1,0.3,1), width 1s cubic-bezier(0.22,1,0.3,1), height 1s cubic-bezier(0.22,1,0.3,1)'
    app.appendChild(icon)

    var wordRect = word.getBoundingClientRect()
    var wordStyle = window.getComputedStyle(word)
    var matrix = wordStyle.transform.match(/matrix\(([^)]+)\)/)
    var scale = 1
    if (matrix) {
      var values = matrix[1].split(',').map(parseFloat)
      scale = Math.sqrt(values[0] * values[0] + values[1] * values[1]) || 1
    }
    var baseSize = parseFloat(wordStyle.fontSize) || 74
    var baseSpacing = parseFloat(wordStyle.letterSpacing)
    var startSize = baseSize * scale
    var startSpacing = (isNaN(baseSpacing) ? 0 : baseSpacing) * scale

    var clone = document.createElement('div')
    clone.className = 'knot-transition-word'
    clone.textContent = word.textContent
    clone.style.left = wordRect.left + 'px'
    clone.style.top = wordRect.top + 'px'
    clone.style.fontFamily = wordStyle.fontFamily
    clone.style.fontWeight = wordStyle.fontWeight
    clone.style.fontSize = startSize + 'px'
    clone.style.letterSpacing = startSpacing + 'px'
    clone.style.color = wordStyle.color
    clone.style.lineHeight = '1'
    clone.style.transition =
      'left 1s cubic-bezier(0.22,1,0.3,1), top 1s cubic-bezier(0.22,1,0.3,1), font-size 1s cubic-bezier(0.22,1,0.3,1), letter-spacing 1s cubic-bezier(0.22,1,0.3,1)'
    app.appendChild(clone)

    void app.offsetWidth
    requestAnimationFrame(function () {
      icon.style.left = iconTarget.left + 'px'
      icon.style.top = iconTarget.top + 'px'
      icon.style.width = iconTarget.size + 'px'
      icon.style.height = iconTarget.size + 'px'

      clone.style.left = nameTarget.left + 'px'
      clone.style.top = nameTarget.top + 'px'
      clone.style.fontSize = nameTarget.size + 'px'
      clone.style.letterSpacing = '0.247px'
    })

    window.setTimeout(function () {
      var separator = href.indexOf('?') === -1 ? '?' : '&'
      window.location.href = href + separator + 'from=knot'
    }, 1060)
  }

  resize()
  window.addEventListener('resize', resize)
  skip.addEventListener('click', function () {
    finish(false)
  })
  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape' && !finished) finish(false)
  })
  app.addEventListener('click', function (event) {
    if (finished) return
    if (event.target.closest('a') || event.target.closest('button')) return
    finish(false)
  })

  var advancedLink = document.querySelector('[data-mode="advanced"]')
  if (advancedLink) {
    advancedLink.addEventListener('click', function (event) {
      if (!finished || transitioning) return
      if (reduced.matches) {
        storeChartSnapshot()
        return
      }
      event.preventDefault()
      startAdvancedTransition(advancedLink.getAttribute('href') || advancedLink.href)
    })
  }

  if (!shouldPlay()) {
    finish(true)
  } else if (params.get('t') !== null) {
    var freeze = clamp(Number(params.get('t')) || 0, 0, END)
    frozenAt = freeze
    chartReveal = smooth((freeze - 5000) / 1200)
    app.classList.add('is-instant')
    drawBackground(chartReveal, 0)
    renderAt(freeze, true)
    if (freeze >= 4000) app.classList.add('is-title')
    if (freeze >= 4800) app.classList.add('is-final')
    if (freeze >= END) skip.hidden = true
    document.querySelectorAll('[data-mode]').forEach(function (link) {
      link.removeAttribute('aria-disabled')
    })
  } else {
    app.dataset.intro = 'playing'
    raf = requestAnimationFrame(tick)
  }
})()

