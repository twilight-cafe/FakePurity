/* Shared showcase page. Data comes from the local backend /v1. */
(function () {
  'use strict'

  var data = window.FD_SHOWCASE || {}
  var backend = !!(window.FD && window.FD.api)
  var PAGES = ['history', 'compare', 'replay']
  var params = new URLSearchParams(location.search)
  var mode = params.get('mode') === 'beginner' ? 'beginner' : 'advanced'
  var currentPage = 0
  var activeTab = 'history'
  var history = data.history || []
  var replayRows = data.replay || []
  var replayIndex = 0

  function adaptBackendShowcase(payload, workspace) {
    var out = Object.assign({}, payload || {})
    var split = payload && payload.splits ? payload.splits : {}
    out.split = {
      train: split.train ? split.train.rows : 0,
      valid: split.verify ? split.verify.rows : 0,
      test: split.test ? split.test.rows : 0,
    }
    out.history = (payload.history || []).map(function (row) {
      return [row.date || '', row.close || 0, String(row.split || ''), Number(row.label || 0)]
    })
    out.replay = (payload.replay || []).map(function (row) {
      var item = Object.assign({}, row)
      item.actual = row.actual !== undefined ? row.actual : row.label
      item.predicted = row.predicted !== undefined ? Number(row.predicted) : 0
      item.actual = Number(item.actual)
      item.correct = item.predicted === item.actual
      return item
    })
    out.selected_label = ''
    out.models = (payload.models || []).map(function (model) {
      if (model.selected) out.selected_label = (model.library || '') + ' / ' + (model.algorithm || '')
      return model
    })
    out.workspace = workspace || payload.workspace || ''
    return out
  }

  function compareItems() {
    var items = []
    ;(data.baselines || []).forEach(function (base) {
      var metrics = base.metrics || {}
      var block = metrics.test || metrics.verify || {}
      items.push({
        id: base.algorithm || base.hash,
        label: base.algorithm === 'always_up' ? 'Always Up' : 'Carry Forward',
        kind: '基线 BASELINE',
        accuracy: block.accuracy || 0,
        balanced: block.balanced_accuracy || 0,
        confusion: block.confusion_matrix || [[0, 0], [0, 0]],
      })
    })
    var ensemble = data.ensemble
    if (ensemble && ensemble.available) {
      var block = (ensemble.metrics || {}).test || (ensemble.metrics || {}).verify || {}
      items.push({
        id: 'ensemble',
        label: '投票总模型',
        kind: '总模型 ENSEMBLE',
        accuracy: block.accuracy || 0,
        balanced: block.balanced_accuracy || 0,
        confusion: block.confusion_matrix || [[0, 0], [0, 0]],
      })
    }
    return items
  }

  function boot() {
    history = data.history || []
    replayRows = data.replay || []
    replayIndex = 0
    init()
  }

  function loadBackendShowcase() {
    if (!backend) { boot(); return }
    var workspace = window.FD.workspaceName()
    if (!workspace) { boot(); return }
    window.FD.api.showcase(workspace).then(function (payload) {
      if (!payload.locked && payload.selected_model) {
        return window.FD.api.lockShowcase(workspace, payload.selected_model)
          .then(function () { return window.FD.api.showcase(workspace) })
          .catch(function () { return payload })
      }
      return payload
    }).then(function (payload) {
      data = adaptBackendShowcase(payload, workspace)
      boot()
    }).catch(function () {
      boot()
    })
  }

  function $(id) { return document.getElementById(id) }
  function setText(id, text) { var node = $(id); if (node) node.textContent = text }
  function pct(value) { return (Number(value) * 100).toFixed(1) + '%' }
  function shortHash(value) { return value ? String(value).slice(0, 8) : '—' }

  function initChrome() {
    var stepsLabel = mode === 'beginner' ? '3 STEP COMPLETE' : '9 STEP COMPLETE'
    setText('sc-mode', mode === 'beginner' ? '简单模式 · SIMPLE' : '高级模式 · ADVANCED')
    setText('sc-kicker', stepsLabel + ' · RESULT SHOWCASE')
    setText('sc-footer-steps', 'FakeDream · 课程成果展示 · ' + stepsLabel)
    var back = $('sc-back')
    if (back) back.href = mode === 'beginner'
      ? '../beginner/index.html?from=showcase'
      : '../advanced/index.html?step=report&from=showcase'
    var first = history[0] || ['—']
    var last = history[history.length - 1] || ['—']
    setText('sc-range', first[0] + ' → ' + last[0])
    setText('sc-sessions', String(history.length))
    setText('sc-model', data.selected_label || data.selected_model || '—')
  }

  function showPage(page, updateHash) {
    currentPage = Math.max(0, PAGES.indexOf(page))
    activeTab = PAGES[currentPage]
    document.querySelectorAll('.sc-tab').forEach(function (tab) {
      var active = tab.dataset.page === activeTab
      tab.classList.toggle('is-active', active)
      tab.setAttribute('aria-selected', active ? 'true' : 'false')
    })
    document.querySelectorAll('.sc-page').forEach(function (panel) {
      panel.classList.toggle('is-active', panel.dataset.page === activeTab)
    })
    setText('sc-page-num', String(currentPage + 1).padStart(2, '0') + ' / ' + String(PAGES.length).padStart(2, '0'))
    $('sc-prev').disabled = currentPage === 0
    $('sc-next').disabled = currentPage === PAGES.length - 1
    if (updateHash) window.history.replaceState(null, '', '#' + activeTab)
  }

  function bindPager() {
    document.querySelectorAll('.sc-tab').forEach(function (tab) {
      tab.addEventListener('click', function () { showPage(tab.dataset.page, true) })
    })
    $('sc-prev').addEventListener('click', function () { if (currentPage > 0) showPage(PAGES[currentPage - 1], true) })
    $('sc-next').addEventListener('click', function () { if (currentPage < PAGES.length - 1) showPage(PAGES[currentPage + 1], true) })
    document.addEventListener('keydown', function (event) {
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
      if (event.target && /INPUT|SELECT|TEXTAREA/.test(event.target.tagName)) return
      showPage(PAGES[Math.max(0, Math.min(PAGES.length - 1, currentPage + (event.key === 'ArrowRight' ? 1 : -1)))], true)
    })
  }

  function renderHistory() {
    if (!history.length) return
    var svg = $('sc-chart')
    var W = 1000
    var H = 300
    var pad = { left: 8, right: 8, top: 16, bottom: 18 }
    var closes = history.map(function (row) { return Number(row[1]) })
    var min = Math.min.apply(null, closes)
    var max = Math.max.apply(null, closes)
    var span = max - min || 1
    var step = Math.max(1, Math.ceil(history.length / 780))
    var points = []
    for (var i = 0; i < history.length; i += step) {
      var x = pad.left + (i / (history.length - 1)) * (W - pad.left - pad.right)
      var y = pad.top + (1 - (Number(history[i][1]) - min) / span) * (H - pad.top - pad.bottom)
      points.push(x.toFixed(2) + ',' + y.toFixed(2))
    }
    var lastY = pad.top + (1 - (Number(history[history.length - 1][1]) - min) / span) * (H - pad.top - pad.bottom)
    var split = data.split || {}
    var trainEnd = split.train || 0
    var validEnd = trainEnd + (split.valid || 0)
    function band(x1, x2, cls) {
      var left = pad.left + (x1 / history.length) * (W - pad.left - pad.right)
      var width = ((x2 - x1) / history.length) * (W - pad.left - pad.right)
      return '<rect class="' + cls + '" x="' + left + '" y="' + pad.top + '" width="' + width + '" height="' + (H - pad.top - pad.bottom) + '"></rect>'
    }
    var grid = ''
    for (var g = 0; g <= 3; g++) {
      var yy = pad.top + (g / 3) * (H - pad.top - pad.bottom)
      grid += '<line x1="' + pad.left + '" x2="' + (W - pad.right) + '" y1="' + yy + '" y2="' + yy + '" stroke="rgba(190,196,188,.08)" stroke-width="1"></line>'
    }
    var splitLines = [trainEnd, validEnd].map(function (index) {
      var x = pad.left + (index / history.length) * (W - pad.left - pad.right)
      return '<line x1="' + x + '" x2="' + x + '" y1="' + pad.top + '" y2="' + (H - pad.bottom) + '" stroke="rgba(210,185,141,.28)" stroke-width="1"></line>'
    }).join('')
    svg.innerHTML =
      band(0, trainEnd, 'sc-band-train') +
      band(trainEnd, validEnd, 'sc-band-verify') +
      band(validEnd, history.length, 'sc-band-test') +
      grid + splitLines +
      '<polyline points="' + points.join(' ') + '" fill="none" stroke="#d2b98d" stroke-width="1.2" vector-effect="non-scaling-stroke"></polyline>' +
      '<circle cx="' + (W - pad.right) + '" cy="' + lastY.toFixed(2) + '" r="2.6" fill="#d2b98d"></circle>'
    setText('sc-history-range', (history[0][0] || '').slice(0, 4) + '–' + (history[history.length - 1][0] || '').slice(0, 4))
    setText('sc-history-count', history.length.toLocaleString('en-US'))
    setText('sc-history-last', Number(history[history.length - 1][1]).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }))
    setText('sc-history-split', (split.train || 0) + ' / ' + (split.valid || 0) + ' / ' + (split.test || 0))
    setText('sc-legend-train', (split.train || 0).toLocaleString('en-US'))
    setText('sc-legend-verify', (split.valid || 0).toLocaleString('en-US'))
    setText('sc-legend-test', (split.test || 0).toLocaleString('en-US'))
    var style = document.createElement('style')
    style.textContent = '.sc-band-train{fill:rgba(180,160,120,.1)}.sc-band-verify{fill:rgba(190,196,188,.06)}.sc-band-test{fill:rgba(210,185,141,.08)}'
    document.head.appendChild(style)
  }

  function metric(label, value) {
    return '<div class="sc-metric"><b>' + value + '</b><span>' + label + '</span></div>'
  }

  function renderCompare() {
    var list = $('sc-compare-list')
    if (!list) return
    var items = compareItems()
    if (!items.length) {
      list.innerHTML = '<p class="sc-outcome">当前工作区还没有可对比的模型结果。</p>'
      setText('sc-confusion-title', '—')
      setText('sc-confusion-kind', '后端无数据')
      setText('sc-confusion-acc', '—')
      setText('sc-confusion-count', '—')
      return
    }
    var activeId = items[items.length - 1].id

    function show(item) {
      activeId = item.id
      setText('sc-confusion-kind', item.kind)
      setText('sc-confusion-title', item.label)
      setText('sc-confusion-acc', pct(item.accuracy))
      setText('sc-confusion-balanced', '平衡准确率 ' + pct(item.balanced))
      var c = item.confusion
      var total = c[0][0] + c[0][1] + c[1][0] + c[1][1]
      setText('sc-confusion-count', total + ' 条测试行')
      var bars = [
        { value: c[1][1], label: 'TP', note: '涨→涨' },
        { value: c[0][1], label: 'FP', note: '涨→跌' },
        { value: c[1][0], label: 'FN', note: '跌→涨' },
        { value: c[0][0], label: 'TN', note: '跌→跌' },
      ]
      var max = Math.max.apply(null, bars.map(function (bar) { return bar.value })) || 1
      $('sc-confusion-bars').innerHTML = '<div class="adv-confusion__scene">' + bars.map(function (bar) {
        var height = Math.max(12, Math.round(bar.value / max * 112))
        return '<div class="adv-confusion__cell">' +
          '<span class="adv-confusion__v">' + bar.value + '</span>' +
          '<div class="adv-confusion__bar' + (bar.value < max ? ' is-low' : '') + '" style="--h: ' + height + 'px"></div>' +
          '<span class="adv-confusion__k">' + bar.label + '<small>' + bar.note + '</small></span>' +
        '</div>'
      }).join('') + '</div>'
      list.querySelectorAll('[data-compare-id]').forEach(function (button) {
        button.classList.toggle('is-active', button.dataset.compareId === activeId)
      })
      setText('sc-compare-note', item.id === 'ensemble'
        ? '投票总模型：已提交模型按 majority 投票后的总正确率。两条基线用于对照。'
        : '这是对照基线；左侧显示它的测试集混淆矩阵。')
    }

    list.innerHTML = items.map(function (item) {
      return '<button class="sc-compare-item" type="button" data-compare-id="' + item.id + '">' +
        '<span class="sc-compare-item__dot"></span>' +
        '<span class="sc-compare-item__main"><b>' + item.label + '</b><span>' + item.kind + '</span></span>' +
        '<span class="sc-compare-item__acc">' + pct(item.accuracy) + '</span>' +
      '</button>'
    }).join('')
    list.querySelectorAll('[data-compare-id]').forEach(function (button) {
      button.addEventListener('click', function () {
        var item = items.filter(function (entry) { return entry.id === button.dataset.compareId })[0]
        if (item) show(item)
      })
    })
    show(items[items.length - 1])
  }

  function replayLabel(value) { return Number(value) === 1 ? '上涨 ↑' : '下跌 ↓' }
  function renderReplay() {
    var row = replayRows[replayIndex]
    if (!row) return
    var select = $('sc-replay-select')
    if (!select.options.length) {
      select.innerHTML = replayRows.map(function (item, index) {
        return '<option value="' + index + '">' + item.date.slice(0, 10) + ' · ' + item.split + '</option>'
      }).join('')
      select.addEventListener('change', function () { replayIndex = Number(this.value); renderReplay() })
    }
    select.value = String(replayIndex)
    setText('sc-replay-date', row.date)
    setText('sc-replay-meta', row.split.toUpperCase() + ' · 交易日')
    setText('sc-replay-close', Number(row.close).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }))
    setText('sc-replay-return', (row.return > 0 ? '+' : '') + Number(row.return).toFixed(2) + '%')
    setText('sc-replay-pred', replayLabel(row.predicted))
    setText('sc-replay-actual', replayLabel(row.actual))
    setText('sc-replay-count', String(replayIndex + 1).padStart(2, '0') + ' / ' + String(replayRows.length).padStart(2, '0'))
    setText('sc-replay-outcome', '结果：' + (row.predicted === row.actual ? '命中' : '未命中') + ' · split=' + row.split + ' · confidence=' + Number(row.confidence).toFixed(3))
    var known = row.known || {}
    $('sc-replay-known').innerHTML = Object.keys(known).map(function (key) {
      return '<li><span>' + key + '</span><b>' + known[key] + '</b></li>'
    }).join('')
    setText('sc-replay-note', '当日已知只使用收盘时可见字段；预测和事后验证仅用于结果回看。')
    $('sc-replay-prev').disabled = replayIndex === 0
    $('sc-replay-next').disabled = replayIndex === replayRows.length - 1
  }

  function bindReplay() {
    $('sc-replay-prev').addEventListener('click', function () {
      if (replayIndex > 0) { replayIndex -= 1; renderReplay() }
    })
    $('sc-replay-next').addEventListener('click', function () {
      if (replayIndex < replayRows.length - 1) { replayIndex += 1; renderReplay() }
    })
  }

  function init() {
    initChrome()
    renderHistory()
    renderCompare()
    renderReplay()
    bindPager()
    bindReplay()
    var hash = (location.hash || '').replace('#', '')
    showPage(PAGES.indexOf(hash) >= 0 ? hash : 'history', false)
  }

  loadBackendShowcase()
})()
