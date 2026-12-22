;(function () {
  'use strict'

  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  var frame = document.getElementById('bgn-frame')
  var steps = Array.prototype.slice.call(document.querySelectorAll('.bgn-step'))
  var counter = document.getElementById('bgn-counter')
  var label = document.getElementById('bgn-counter-label')
  var rail = Array.prototype.slice.call(document.querySelectorAll('#bgn-steps span'))
  var current = 1
  var showcaseTimer = 0
  var fromShowcase = new URLSearchParams(window.location.search).get('from') === 'showcase'
  var workspace = 'beginner'
  var uploadedName = 'sample_ohlcv.csv'
  var splitMode = 'column'
  var sampleRows = 0
  var sampleCounts = null

  var meta = [
    { index: 1, label: '上传数据', rot: 0 },
    { index: 2, label: '确认切分', rot: -90 },
    { index: 3, label: '一键训练', rot: -180 },
  ]

  function setText(id, value) {
    var node = document.getElementById(id)
    if (node) node.textContent = value
  }

  function showStep(step) {
    current = Math.max(1, Math.min(3, step))
    var info = meta[current - 1]
    counter.textContent = '0' + current + ' / 03'
    label.textContent = info.label
    steps.forEach(function (node) {
      node.hidden = Number(node.dataset.step) !== current
    })
    rail.forEach(function (dot, index) {
      dot.classList.toggle('is-current', index < current)
    })
    frame.style.setProperty('--bgn-rot', info.rot + 'deg')
  }

  function setProgress(value, stage) {
    var fill = document.getElementById('bgn-progress-fill')
    var pct = document.getElementById('bgn-progress-stage')
    if (fill) fill.style.width = Math.max(0, Math.min(100, Math.round(value))) + '%'
    if (pct && stage) pct.textContent = stage
  }

  function setSplitCounts(counts) {
    if (!counts) return
    var train = Number(counts.train || 0)
    var verify = Number(counts.verify || 0)
    var test = Number(counts.test || 0)
    var total = train + verify + test || 1
    setText('bgn-count-train', String(train))
    setText('bgn-count-verify', String(verify))
    setText('bgn-count-test', String(test))
    var trainNode = document.getElementById('bgn-split-train')
    var verifyNode = document.getElementById('bgn-split-verify')
    var testNode = document.getElementById('bgn-split-test')
    if (trainNode) {
      trainNode.textContent = 'train ' + train
      trainNode.style.setProperty('--w', (train / total * 100).toFixed(1) + '%')
    }
    if (verifyNode) {
      verifyNode.textContent = 'verify ' + verify
      verifyNode.style.setProperty('--w', (verify / total * 100).toFixed(1) + '%')
    }
    if (testNode) {
      testNode.textContent = 'test ' + test
      testNode.style.setProperty('--w', (test / total * 100).toFixed(1) + '%')
    }
  }

  function formatPct(value) {
    var number = Number(value)
    return isFinite(number) ? (number * 100).toFixed(1) + '%' : '—'
  }

  function parseSampleCounts(text) {
    var lines = String(text || '').split(/\r?\n/).filter(function (line) { return line.trim() })
    if (lines.length < 2) return null
    var header = lines[0].split(',')
    var index = header.indexOf('part')
    if (index < 0) return null
    var counts = { train: 0, verify: 0, test: 0 }
    lines.slice(1).forEach(function (line) {
      var key = (line.split(',')[index] || '').trim().toLowerCase()
      if (counts[key] !== undefined) counts[key] += 1
    })
    sampleRows = lines.length - 1
    return counts
  }

  function updateSplitCounts() {
    if (!sampleRows) return
    if (splitMode === 'random') {
      var train = Math.floor(sampleRows * 0.7)
      var verify = Math.floor(sampleRows * 0.15)
      setSplitCounts({ train: train, verify: verify, test: sampleRows - train - verify })
    } else if (sampleCounts) {
      setSplitCounts(sampleCounts)
    }
  }

  async function loadSample() {
    var status = document.getElementById('bgn-upload-status')
    var button = document.getElementById('bgn-demo')
    if (!window.FD) {
      status.textContent = '后端 API 未加载'
      return
    }
    button.disabled = true
    status.textContent = '正在上传示例 CSV…'
    try {
      await window.FD.ensureWorkspace(workspace, '入门模式示例工作区')
      window.FD.setWorkspace(workspace, '入门模式示例工作区')
      var response = await fetch('../demo/sample_ohlcv.csv', { cache: 'no-store' })
      if (!response.ok) throw new Error('示例 CSV 不存在')
      var text = await response.text()
      sampleCounts = parseSampleCounts(text)
      var file = new File([text], 'sample_ohlcv.csv', { type: 'text/csv' })
      var uploaded = await window.FD.api.upload(workspace, file, 'data', true)
      uploadedName = uploaded.name || file.name
      status.textContent = '已上传 ' + uploadedName + ' · ' + uploaded.bytes + ' 字节'
      updateSplitCounts()
      showStep(2)
    } catch (error) {
      status.textContent = '上传失败：' + (window.FD.errorText ? window.FD.errorText(error) : error.message)
    } finally {
      button.disabled = false
    }
  }

  async function runBackendTraining() {
    var status = document.getElementById('bgn-upload-status')
    var result = document.getElementById('bgn-result')
    if (!window.FD) {
      if (status) status.textContent = '后端 API 未加载'
      return
    }
    showStep(3)
    result.hidden = true
    setProgress(5, '预处理')
    setText('bgn-progress-workspace', workspace + ' · 一键训练')
    try {
      var split = splitMode === 'random'
        ? { by: 'random', train: 0.7, verify: 0.15, test: 0.15, seed: 0 }
        : { by: 'column' }
      var preprocess = await window.FD.api.command('preprocess', {
        workspace: workspace,
        action: 'auto',
        mode: 'split',
        source: uploadedName,
        split: split,
      })
      var tables = preprocess && preprocess.tables ? preprocess.tables : {}
      setSplitCounts({
        train: tables.train ? tables.train.rows : 0,
        verify: tables.verify ? tables.verify.rows : 0,
        test: tables.test ? tables.test.rows : 0,
      })
      setProgress(42, '训练 sklearn / logistic_regression')
      var trained = await window.FD.api.command('train', {
        workspace: workspace,
        library: 'sklearn',
        algorithm: 'logistic_regression',
        seed: 0,
      })
      var models = (trained && trained.models) || []
      var hashes = models.map(function (model) { return model.hash })
      setProgress(78, '提交模型')
      if (hashes.length) {
        await window.FD.api.command('commit', {
          workspace: workspace,
          mode: 'hashes',
          model_hashes: hashes,
        })
        setProgress(90, '生成测试结果')
        await window.FD.api.command('infer', {
          workspace: workspace,
          table: 'test',
          model_hashes: hashes,
          voting_strategy: 'single',
        })
      }
      setProgress(100, '完成')
      var focus = models[0] || {}
      var verify = focus.metrics ? (focus.metrics.verify || {}) : {}
      var test = focus.metrics ? (focus.metrics.test || {}) : {}
      setText('bgn-verify-acc', verify.accuracy === undefined ? '—' : formatPct(verify.accuracy))
      setText('bgn-test-rows', test.rows === undefined ? String((tables.test && tables.test.rows) || '—') : String(test.rows))
      setText('bgn-result-state', '已生成')
      result.hidden = false
      if (!fromShowcase && !showcaseTimer) {
        showcaseTimer = window.setTimeout(function () {
          window.location.replace('../showcase/index.html?mode=beginner')
        }, 1600)
      }
    } catch (error) {
      result.hidden = true
      setProgress(0, '失败')
      if (status) status.textContent = '一键训练失败，请查看顶部红色提示'
    }
  }

  function bind() {
    document.getElementById('bgn-demo').addEventListener('click', loadSample)
    document.querySelectorAll('.bgn-step[data-step="2"] .adv-row .adv-button[data-split]').forEach(function (button) {
      button.addEventListener('click', function () {
        splitMode = button.dataset.split || 'column'
        document.querySelectorAll('.bgn-step[data-step="2"] .adv-row .adv-button[data-split]').forEach(function (other) {
          other.classList.remove('is-selected')
        })
        button.classList.add('is-selected')
        updateSplitCounts()
      })
    })
    document.getElementById('bgn-train').addEventListener('click', runBackendTraining)
  }

  async function loadExistingResult() {
    if (!window.FD) return
    try {
      var data = await window.FD.api.models(workspace)
      var models = data.models || []
      var focus = models[0]
      if (!focus) return
      var verify = focus.metrics ? (focus.metrics.verify || {}) : {}
      var test = focus.metrics ? (focus.metrics.test || {}) : {}
      setText('bgn-verify-acc', verify.accuracy === undefined ? '—' : formatPct(verify.accuracy))
      setText('bgn-test-rows', test.rows === undefined ? '—' : String(test.rows))
      setText('bgn-result-state', '已生成')
      document.getElementById('bgn-result').hidden = false
    } catch (error) { /* no existing result */ }
  }

  function init() {
    try {
      var source = sessionStorage.getItem('fd.knot.chart')
      if (source) document.getElementById('bgn-bg').src = source
    } catch (error) { /* default */ }
    var params = new URLSearchParams(window.location.search)
    if (params.get('fx') === '0') {
      document.body.classList.add('is-fx-off')
      var stage = document.querySelector('.bgn-stage')
      var split = document.querySelector('.bgn-split')
      if (stage) stage.style.display = 'none'
      if (split) split.style.display = 'none'
    }
    bind()
    var workspaceLabel = document.getElementById('bgn-progress-workspace')
    if (workspaceLabel) workspaceLabel.textContent = workspace + ' · 一键训练'
    if (fromShowcase) {
      showStep(3)
      loadExistingResult()
    } else {
      showStep(1)
    }
  }

  init()
})()
