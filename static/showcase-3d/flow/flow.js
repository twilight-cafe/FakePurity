/* FakeDream · 新 UI · 数据准备流程
 *
 * 一页多态：
 *   upload      上传窗口；上传后立方体出现、文件方框展开、显示预处理选项
 *   preprocess  立方体转正 → 化为 N 片「每 60 个交易日一段」的紧密叠放切片 + 进度
 *   ready       完成，出现「展示」
 *   group       点展示：N 片日期段在斜上视角里展开成一串，选中一段
 *   showcase    点查看：选中的日期段展开成 60 天日线，落成现有 3D 页
 *
 * 流畅度关键：日期段场景和日线场景都在 ready 阶段预创建（隐藏），
 * 展示 / 查看只切换 class，不在动画期间构建 60 片 DOM；相机只用 transform 动画。
 */
;(function (root) {
  'use strict'

  const util = root.FD3D.flowUtil
  const flowData = root.FD3D.flowData
  const math = root.FD3D.math
  const byId = (id) => document.getElementById(id)

  const app = byId('flow-app')
  const stageEl = byId('flow-stage')
  const cubeEl = byId('flow-cube')
  const cubeFile = byId('cube-file')
  const cubeSize = document.querySelector('.fdflow-cube__size')
  const stackEl = byId('flow-stack')
  const flowCount = byId('flow-count')
  const steps = Array.from(document.querySelectorAll('.fdflow-step'))
  const leftEl = byId('flow-left')
  const uploadPanel = byId('upload-panel')
  const uploadFileName = byId('upload-file-name')
  const uploadFileRow = byId('upload-file')
  const readBar = byId('read-bar')
  const readFill = byId('read-fill')
  const readLabel = byId('read-label')
  const uploadNotice = byId('upload-notice')
  const dropZone = byId('drop-zone')
  const backend = !!(window.FD && window.FD.api)

  const demoBtn = byId('demo-btn')
  const pickBtn = byId('pick-btn')
  const replaceBtn = byId('replace-btn')
  const fileInput = byId('file-input')
  const filePanel = byId('file-panel')
  const fileValues = {
    name: byId('file-name'),
    size: byId('file-size'),
    scale: byId('file-scale'),
    stage: byId('file-stage'),
    hash: byId('file-hash'),
  }
  const optionsPanel = byId('options-panel')
  const optionButtons = Array.from(document.querySelectorAll('.fdflow-option'))
  const progressPanel = byId('progress-panel')
  const progressKicker = byId('progress-kicker')
  const progressPct = byId('progress-pct')
  const progressTitle = byId('progress-title')
  const progressBar = byId('progress-bar')
  const progressFill = byId('progress-fill')
  const progressLog = byId('progress-log')
  const logItems = Array.from(progressLog.querySelectorAll('li'))
  const progressKpi = byId('progress-kpi')
  const flowHint = byId('flow-hint')
  const backBtn = byId('back-btn')
  const nextBtn = byId('next-btn')
  const backArrow = byId('back-arrow')

  /* 日期段选择 */
  const groupView = byId('group-view')
  const groupStage = byId('group-stage')
  const viewBtn = byId('view-btn')
  const groupChart = {
    close: byId('group-chart-close'),
    arrow: byId('group-chart-arrow'),
    plot: byId('group-chart-plot'),
    line: byId('group-chart-line'),
    area: byId('group-chart-area'),
    cursor: byId('group-chart-cursor'),
    dot: byId('group-chart-dot'),
    axis: byId('group-chart-axis'),
  }
  const groupCard = {
    date: byId('group-card-date'),
    week: byId('group-card-week'),
    start: byId('group-card-start'),
    end: byId('group-card-end'),
    change: byId('group-card-change'),
    arrow: byId('group-card-arrow'),
    volume: byId('group-card-volume'),
    counter: byId('group-card-counter'),
  }
  const groupSlider = byId('group-slider')
  const groupBubble = byId('group-bubble')
  const groupTicks = byId('group-ticks')

  /* 日线展示层 */
  const showcase = byId('showcase')
  const dailyStage = byId('stage')
  const daily = {
    range: byId('range'),
    slider: byId('slider'),
    bubble: byId('bubble'),
    ticks: byId('ticks'),
    play: byId('play'),
    playIcon: byId('play-icon'),
    playLabel: byId('play-label'),
    card: {
      date: byId('card-date'),
      week: byId('card-week'),
      close: byId('card-close'),
      change: byId('card-change'),
      arrow: byId('card-arrow'),
      amplitude: byId('card-amplitude'),
      volume: byId('card-volume'),
      counter: byId('card-counter'),
    },
    chart: {
      close: byId('chart-close'),
      arrow: byId('chart-arrow'),
      plot: byId('chart-plot'),
      line: byId('chart-line'),
      area: byId('chart-area'),
      cursor: byId('chart-cursor'),
      dot: byId('chart-dot'),
      axis: byId('chart-axis'),
    },
  }

  const CHART = {
    width: 360,
    height: 112,
    padding: { left: 2, right: 2, top: 10, bottom: 10 },
  }

  const reducedMotion =
    typeof root.matchMedia === 'function' &&
    root.matchMedia('(prefers-reduced-motion: reduce)').matches

  const MODE_LOGS = {
    column: '按 split 列切分 train / verify / test',
    time: '按 date 排序后切分 train / verify / test',
    random: '按 seed 随机切分 train / verify / test',
  }

  const state = {
    file: null,
    mode: 'column',
    step: 1,
    phase: 'upload',
    progress: 0,
    raf: 0,
    timer: 0,
    rows: 0,
    cols: 0,
    csvDays: [],
    backendPromise: null,
    preprocessResult: null,
    groups: [],
    selectedGroup: null,
    groupScene: null,
    dailyScene: null,
    dailyDays: null,
    dailyIndex: 0,
    dailyTimer: 0,
    dailyBuilt: false,
    showcaseStarted: false,
    readToken: 0,
  }

  /* 步骤条 ------------------------------------------------------------- */

  const setStep = (step) => {
    state.step = step
    steps.forEach((node) => {
      const index = Number(node.dataset.step)
      const dot = node.querySelector('.fdflow-step__dot')
      node.classList.toggle('is-current', index === step)
      node.classList.toggle('is-done', index < step)
      if (index === step) node.setAttribute('aria-current', 'step')
      else node.removeAttribute('aria-current')
      dot.textContent = index < step ? '✓' : String(index).padStart(2, '0')
    })
    flowCount.textContent = `0${step} / 03`
  }

  const setHint = (text) => {
    flowHint.textContent = text
  }

  const setNotice = (text) => {
    uploadNotice.textContent = text
  }

  const setTransitioning = (on) => {
    app.classList.toggle('is-transitioning', on)
  }

  /* 文件 / 数据分组 ---------------------------------------------------- */

  const formatScale = () => {
    if (!state.rows) return '解析中…'
    const cols = state.cols ? `${state.cols}` : '—'
    return `${util.formatCount(state.rows)} × ${cols} · ${state.groups.length} 段`
  }

  const updateFilePanel = (file) => {
    fileValues.name.textContent = file.name
    fileValues.size.textContent = util.formatBytes(file.size)
    fileValues.scale.textContent = formatScale()
    fileValues.stage.textContent = '待预处理'
    fileValues.hash.textContent = file.hash || '本地未校验'
  }

  const buildGroups = (rows, cols) => {
    const safeRows = Math.max(1, Math.round(rows || 1))
    const days = state.csvDays && state.csvDays.length ? state.csvDays.slice(-safeRows) : []
    state.rows = days.length
    state.cols = cols
    state.groups = flowData.groupDays(days, 60)
    state.selectedGroup = state.groups[state.groups.length - 1] || null
    updateFilePanel(state.file)
    buildStack(state.groups.length)
  }

  const readCsvStats = (file) =>
    new Promise((resolve) => {
      if (!file || !file.size) {
        resolve(null)
        return
      }
      const reader = new FileReader()
      reader.onload = () => {
        const text = String(reader.result || '')
        const lines = text.split(/\r?\n/)
        while (lines.length && lines[lines.length - 1].trim() === '') lines.pop()
        const header = lines.shift() || ''
        const names = header.split(',').map((name) => name.trim())
        const lower = names.map((name) => name.toLowerCase())
        const dateIndex = lower.indexOf('date')
        const closeIndex = lower.indexOf('close')
        const highIndex = lower.indexOf('high')
        const lowIndex = lower.indexOf('low')
        const volumeIndex = lower.indexOf('volume')
        let days = []
        if (dateIndex >= 0 && closeIndex >= 0) {
          let previous = null
          for (const line of lines) {
            if (!line.trim()) continue
            const cells = line.split(',')
            const close = Number(cells[closeIndex])
            const date = String(cells[dateIndex] || '').slice(0, 10)
            if (!date || !isFinite(close)) continue
            const high = highIndex >= 0 ? Number(cells[highIndex]) : close
            const low = lowIndex >= 0 ? Number(cells[lowIndex]) : close
            const volume = volumeIndex >= 0 ? Number(cells[volumeIndex]) : 0
            const dateValue = new Date(date + 'T00:00:00Z')
            days.push({
              date,
              weekday: isNaN(dateValue.getTime()) ? '' : ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'][dateValue.getUTCDay()],
              close,
              changePct: previous ? Number((((close / previous) - 1) * 100).toFixed(2)) : 0,
              amplitude: previous ? Number((((high - low) / previous) * 100).toFixed(2)) : 0,
              volume: isFinite(volume) ? Number((volume / 1e8).toFixed(2)) : 0,
            })
            previous = close
          }
        }
        resolve({ rows: lines.length, cols: header ? header.split(',').length : 0, days })
      }
      reader.onerror = () => resolve(null)
      reader.readAsText(file)
    })

  const resetViews = () => {
    stopDailyAutoplay()
    if (state.groupScene) {
      state.groupScene.destroy()
      state.groupScene = null
    }
    if (state.dailyScene) {
      state.dailyScene.destroy()
      state.dailyScene = null
    }
    state.dailyBuilt = false
    state.dailyDays = null
    state.dailyIndex = 0
    state.showcaseStarted = false
    state.selectedGroup = null
    app.classList.remove('is-group', 'is-showcase', 'is-done', 'is-transitioning')
    groupView.hidden = true
    groupView.className = 'fdflow-group'
    groupView.setAttribute('aria-hidden', 'true')
    showcase.classList.remove('is-visible', 'is-entering', 'is-entered')
    showcase.setAttribute('aria-hidden', 'true')
    showcase.setAttribute('inert', '')
    readBar.hidden = true
    readBar.classList.remove('is-done')
    readFill.style.width = '0%'
    readLabel.textContent = '读取 0%'
    uploadPanel.classList.remove('is-morphed', 'is-compact')
    cubeEl.classList.remove('is-visible', 'is-grown')
    filePanel.classList.remove('is-open')
    filePanel.setAttribute('aria-hidden', 'true')
    optionsPanel.classList.remove('is-open')
    optionsPanel.setAttribute('aria-hidden', 'true')
    progressPanel.hidden = true
    setStep(1)
  }

  const delay = (ms) => new Promise((resolve) => window.setTimeout(resolve, ms))

  const setRead = (progress) => {
    const pct = Math.round(progress * 100)
    readFill.style.width = `${pct}%`
    readLabel.textContent = `读取 ${pct}%`
  }

  const animateRead = (target, token) =>
    new Promise((resolve) => {
      const duration = 1500
      const start = window.performance.now()
      const tick = (now) => {
        if (token !== state.readToken) {
          resolve()
          return
        }
        const progress = Math.min(target, (now - start) / duration)
        setRead(progress)
        if (progress < target) window.requestAnimationFrame(tick)
        else resolve()
      }
      window.requestAnimationFrame(tick)
    })

  /* 读条完成：文件栏与文件信息方框合成一个方框；立方体从点长出来 */
  const revealFile = () => {
    state.phase = 'loaded'
    app.dataset.phase = 'loaded'
    readBar.classList.add('is-done')
    window.setTimeout(() => {
      readBar.hidden = true
      readBar.classList.remove('is-done')
    }, 400)
    uploadPanel.classList.add('is-morphed')
    filePanel.classList.add('is-open')
    filePanel.setAttribute('aria-hidden', 'false')
    window.setTimeout(() => {
      cubeEl.classList.add('is-visible')
      window.setTimeout(() => cubeEl.classList.add('is-grown'), 1500)
    }, 160)
    window.setTimeout(() => {
      optionsPanel.classList.add('is-open')
      optionsPanel.setAttribute('aria-hidden', 'false')
      nextBtn.textContent = '开始预处理 →'
      setHint(`按每 60 个交易日一段切成 ${state.groups.length} 段，点选项开始预处理`)
    }, 1500)
    window.setTimeout(() => {
      nextBtn.disabled = false
    }, 1700)
    /* 动画结束后的空闲里分两次预建场景，避免在展开动画期间出现长任务 */
    window.setTimeout(() => {
      if (state.phase === 'loaded') ensureGroupScene()
    }, 2300)
    window.setTimeout(() => {
      if (state.phase === 'loaded') ensureDailyScene()
    }, 2700)
    backBtn.disabled = true
  }

  const loadFile = async (file) => {
    if (state.phase === 'preprocess' || state.phase === 'ready') restoreUploadState()
    const token = state.readToken + 1
    state.readToken = token
    resetViews()
    state.file = file
    state.phase = 'reading'
    app.dataset.phase = 'reading'
    state.rows = file.rows || 0
    state.cols = file.cols || 0
    state.csvDays = []
    state.groups = []

    updateCube(file)
    updateFilePanel(file)
    uploadFileName.textContent = file.name
    uploadFileRow.hidden = false
    uploadPanel.classList.add('is-compact')
    uploadPanel.classList.remove('is-morphed')
    setNotice('')
    readBar.hidden = false
    readBar.classList.remove('is-done')
    setRead(0)

    setStep(1)
    backBtn.disabled = true
    nextBtn.disabled = true
    nextBtn.textContent = '读取中…'
    setHint(backend ? '正在上传并读取文件…' : '正在读取文件并统计行数…')

    const readPromise = animateRead(0.9, token)
    let stats = null
    if (file.rows && file.cols) stats = { rows: file.rows, cols: file.cols }
    else stats = await readCsvStats(file.file || file)

    if (backend && file.file) {
      try {
        const workspace = window.FD.workspaceName() || 'csi300'
        await window.FD.ensureWorkspace(workspace)
        window.FD.setWorkspace(workspace)
        const uploaded = await window.FD.api.upload(workspace, file.file, 'data', true)
        file.name = uploaded.name || file.name
        file.hash = uploaded.sha256 || ''
        file.uploaded = true
        file.workspace = workspace
      } catch (error) {
        setNotice('上传失败：' + (window.FD.errorText ? window.FD.errorText(error) : error.message))
        return
      }
    }
    await readPromise
    if (token !== state.readToken) return

    const rows = stats && stats.rows ? stats.rows : 60
    const cols = stats ? stats.cols : 0
    state.csvDays = stats && stats.days ? stats.days : []
    buildGroups(rows, cols)
    if (!state.groups.length) {
      setNotice('CSV 需要 date / close 列才能生成 3D 交易日切片。')
      state.phase = 'upload'
      app.dataset.phase = 'upload'
      nextBtn.disabled = true
      return
    }
    setRead(1)
    await delay(180)
    if (token !== state.readToken) return
    revealFile()
    if (!stats || !stats.rows) setNotice('CSV 没有有效数据行。')
  }

  /* 12/N 片预览堆 ------------------------------------------------------ */

  const buildStack = (count) => {
    stackEl.innerHTML = ''
    const total = Math.max(1, count)
    const depth = 150
    const zStep = total > 1 ? Math.min(6, depth / (total - 1)) : 0
    const xyStep = total > 1 ? Math.min(2.4, 48 / (total - 1)) : 0
    const alpha = Math.min(0.07, 0.55 / total)
    for (let index = 0; index < total; index += 1) {
      const slice = document.createElement('div')
      slice.className = 'fdflow-slice'
      slice.style.setProperty('--sx', `${(index * xyStep).toFixed(2)}px`)
      slice.style.setProperty('--sy', `${(index * xyStep).toFixed(2)}px`)
      slice.style.setProperty('--sz', `${(index * zStep).toFixed(2)}px`)
      slice.style.setProperty('--delay', `${Math.min(index * 36, 1300)}ms`)
      slice.style.setProperty('--a', (index === total - 1 ? Math.max(alpha, 0.05) : alpha).toFixed(4))

      const grid = document.createElement('span')
      grid.className = 'fdflow-slice__grid'
      slice.appendChild(grid)

      if (index === total - 1) {
        const label = document.createElement('span')
        label.className = 'fdflow-slice__label'
        const title = document.createElement('b')
        title.textContent = '数据集'
        const range = document.createElement('span')
        range.textContent = `${state.groups.length} 段 · ${util.formatCount(state.rows)} 行`
        const count = document.createElement('span')
        count.textContent = '每段 60 个交易日'
        label.append(title, range, count)
        slice.appendChild(label)
      }
      stackEl.appendChild(slice)
    }
  }

  /* 上传交互 ----------------------------------------------------------- */

  const updateCube = (file) => {
    cubeFile.textContent = file.name
    cubeSize.textContent = `CSV · ${util.formatBytes(file.size)}`
  }

  const restoreUploadState = () => {
    if (state.timer) {
      clearTimeout(state.timer)
      state.timer = 0
    }
    if (state.raf) {
      cancelAnimationFrame(state.raf)
      state.raf = 0
    }
    state.progress = 0
    state.phase = state.file ? 'loaded' : 'upload'
    app.dataset.phase = state.phase
    app.classList.remove('is-slicing', 'is-sliced')
    progressPanel.hidden = true
    progressKpi.hidden = true
    progressFill.style.width = '0%'
    progressPct.textContent = '0%'
    progressBar.setAttribute('aria-valuenow', '0')
    logItems.forEach((item) => item.classList.remove('is-active', 'is-done'))
    if (state.file) {
      fileValues.stage.textContent = '待预处理'
      optionsPanel.classList.add('is-open')
      optionsPanel.setAttribute('aria-hidden', 'false')
      nextBtn.disabled = state.groups.length === 0
      nextBtn.textContent = '开始预处理 →'
      setStep(1)
      setHint('选择预处理方式，或点「开始预处理」')
    }
  }

  const acceptCsv = (file) =>
    /\.csv$/i.test(file.name) || file.type === 'text/csv' || file.type === 'application/vnd.ms-excel'

  const handleFile = (file) => {
    if (!file) return
    if (!acceptCsv(file)) {
      setNotice('只支持 .csv 文件，换一个试试。')
      dropZone.classList.remove('is-over')
      return
    }
    loadFile({
      name: file.name,
      size: file.size,
      rows: 0,
      cols: 0,
      hash: '',
      demo: false,
      file: file,
    })
  }

  const pickFile = () => {
    fileInput.value = ''
    fileInput.click()
  }

  /* 预处理 ------------------------------------------------------------- */

  const setProgressValue = (id, value) => {
    const node = document.getElementById(id)
    if (node) node.textContent = value === undefined || value === null ? '—' : String(value)
  }

  const updateProgress = (progress) => {    const pct = Math.round(progress * 100)
    const stage = util.progressStage(progress)
    progressPct.textContent = `${pct}%`
    progressFill.style.width = `${pct}%`
    progressBar.setAttribute('aria-valuenow', String(pct))
    logItems.forEach((item, index) => {
      item.classList.toggle('is-done', index < stage)
      item.classList.toggle('is-active', index === stage && progress < 1)
    })
    progressTitle.textContent =
      progress < 1
        ? `${util.modeLabel(state.mode)} · ${util.stageLabel(Math.min(stage, 2))}`
        : `${util.modeLabel(state.mode)} · 预处理完成`
  }

  const finishProgress = () => {
    state.phase = 'ready'
    state.raf = 0
    app.dataset.phase = 'ready'
    updateProgress(1)
    progressKicker.textContent = '02 / 预处理完成'
    progressKpi.hidden = false
    var tables = state.preprocessResult && state.preprocessResult.tables ? state.preprocessResult.tables : {}
    var trainRows = tables.train ? tables.train.rows : 0
    var verifyRows = tables.verify ? tables.verify.rows : 0
    var testRows = tables.test ? tables.test.rows : 0
    setProgressValue('progress-rows', state.rows || (trainRows + verifyRows + testRows))
    setProgressValue('progress-train', trainRows)
    setProgressValue('progress-verify', verifyRows)
    setProgressValue('progress-test', testRows)
    fileValues.stage.textContent = '已预处理'
    logItems.forEach((item) => {
      item.classList.remove('is-active')
      item.classList.add('is-done')
    })
    backBtn.disabled = false
    nextBtn.disabled = false
    nextBtn.textContent = '展示 →'
    setHint('预处理完成 · 可以展示了')
    /* 预创建后续两个场景：展示阶段只切 class，不再构建 DOM */
    window.setTimeout(() => {
      ensureGroupScene()
      ensureDailyScene()
    }, 40)
  }

  const startProgress = () => {
    const duration = reducedMotion ? 1200 : 3600
    const started = window.performance.now()
    const tick = (now) => {
      const progress = Math.min(1, (now - started) / duration)
      state.progress = progress
      updateProgress(progress)
      if (progress < 1) {
        state.raf = window.requestAnimationFrame(tick)
      } else if (state.backendPromise) {
        const pending = state.backendPromise
        state.backendPromise = null
        pending.then(() => finishProgress()).catch((error) => {
          setNotice('预处理失败：' + (window.FD.errorText ? window.FD.errorText(error) : error.message))
          state.phase = 'loaded'
          app.dataset.phase = 'loaded'
          progressPanel.hidden = true
          optionsPanel.classList.add('is-open')
          optionsPanel.setAttribute('aria-hidden', 'false')
          nextBtn.disabled = false
          nextBtn.textContent = '开始预处理 →'
          backBtn.disabled = false
          updateProgress(0)
        })
      } else {
        finishProgress()
      }
    }
    state.raf = window.requestAnimationFrame(tick)
  }

  const beginPreprocess = (mode) => {
    if (!state.file || state.groups.length === 0 || nextBtn.disabled) return
    if (state.phase === 'preprocess' || state.phase === 'showcase') return
    state.mode = mode
    state.phase = 'preprocess'
    app.dataset.phase = 'preprocess'

    setStep(2)
    app.classList.remove('is-sliced')
    app.classList.add('is-slicing')
    optionsPanel.classList.remove('is-open')
    optionsPanel.setAttribute('aria-hidden', 'true')
    progressPanel.hidden = false
    progressKicker.textContent = `02 / ${util.modeLabel(mode)}`
    progressTitle.textContent = `${util.modeLabel(mode)} · 切片中`
    progressPct.textContent = '0%'
    progressFill.style.width = '0%'
    progressBar.setAttribute('aria-valuenow', '0')
    progressKpi.hidden = true
    logItems.forEach((item, index) => {
      item.classList.remove('is-active', 'is-done')
      if (index === 1) item.lastChild.textContent = MODE_LOGS[mode] || MODE_LOGS.column
    })
    nextBtn.disabled = true
    nextBtn.textContent = '预处理中…'
    backBtn.disabled = true
    setHint('正在按每 60 个交易日一段切片…')

    if (backend && state.file && state.file.uploaded) {
      const workspace = state.file.workspace || window.FD.workspaceName() || 'csi300'
      const split = mode === 'time'
        ? { by: 'time', train: 0.7, verify: 0.15, test: 0.15 }
        : mode === 'random'
          ? { by: 'random', train: 0.7, verify: 0.15, test: 0.15, seed: 0 }
          : { by: 'column' }
      state.backendPromise = window.FD.api.command('preprocess', {
        workspace: workspace,
        action: 'auto',
        mode: 'split',
        source: state.file.name,
        split: split,
      }).then((result) => {
        state.preprocessResult = result
        return result
      })
    } else {
      state.backendPromise = null
    }

    state.timer = window.setTimeout(() => {
      state.timer = 0
      app.classList.add('is-sliced')
      backBtn.disabled = false
      startProgress()
    }, reducedMotion ? 120 : 2100)
  }

  /* 日期段场景 --------------------------------------------------------- */

  const makeGroupContent = (index) => {
    const group = state.groups[index]
    const up = group.changePct >= 0
    return {
      className: 'fd3d-slice--group',
      dir: up ? 'up' : 'down',
      aria: `日期段 ${group.startDate} 到 ${group.endDate}，${group.dayCount} 个交易日`,
      spine: group.startDate.slice(5),
      week: `${group.dayCount} 个交易日`,
      day: `${group.startDate} → ${group.endDate}`,
      close: '',
      change: `区间 ${math.formatPct(group.changePct)} ${up ? '↑' : '↓'}`,
    }
  }

  const groupYearTicks = () => {
    const ticks = []
    let year = ''
    state.groups.forEach((group, index) => {
      const current = group.startDate.slice(0, 4)
      if (current !== year) {
        ticks.push({ index, label: current })
        year = current
      }
    })
    return ticks
  }

  const renderGroupHud = () => {
    const group = state.selectedGroup
    if (!group) return
    const index = state.groups.indexOf(group)
    const days = group.days
    const points = math.chartGeometry(
      days.map((day) => day.close),
      CHART.width,
      CHART.height,
      CHART.padding,
    )
    const lastPoint = points[points.length - 1]
    const lastDay = days[days.length - 1]
    const up = group.changePct >= 0

    groupChart.line.setAttribute('d', math.polylinePath(points))
    groupChart.area.setAttribute('d', math.areaPath(points, CHART.height))
    groupChart.close.textContent = math.formatPrice(lastDay.close)
    groupChart.arrow.textContent = up ? '↑' : '↓'
    groupChart.arrow.dataset.dir = chartDir(group.changePct)
    groupChart.dot.setAttribute('cx', lastPoint.x.toFixed(2))
    groupChart.dot.setAttribute('cy', lastPoint.y.toFixed(2))
    groupChart.cursor.setAttribute('x1', lastPoint.x.toFixed(2))
    groupChart.cursor.setAttribute('x2', lastPoint.x.toFixed(2))

    groupChart.axis.innerHTML = ''
    const axisFragment = document.createDocumentFragment()
    math.monthTicks(days).forEach((tick) => {
      const node = document.createElement('span')
      node.textContent = tick.label
      node.style.left = `${days.length <= 1 ? 0 : (tick.index / (days.length - 1)) * 100}%`
      axisFragment.appendChild(node)
    })
    groupChart.axis.appendChild(axisFragment)

    groupCard.date.textContent = group.startDate
    groupCard.week.textContent = `→ ${group.endDate} · ${group.dayCount} 天`
    groupCard.start.textContent = math.formatPrice(days[0].close)
    groupCard.end.textContent = math.formatPrice(lastDay.close)
    groupCard.change.textContent = math.formatPct(group.changePct)
    groupCard.arrow.textContent = up ? '↑' : '↓'
    groupCard.arrow.dataset.dir = chartDir(group.changePct)
    const averageVolume = days.reduce((sum, day) => sum + day.volume, 0) / days.length
    groupCard.volume.textContent = `${averageVolume.toFixed(2)} 亿`
    groupCard.counter.textContent = `第 ${index + 1} / ${state.groups.length} 段`

    groupSlider.max = String(state.groups.length - 1)
    groupSlider.value = String(index)
    groupSlider.setAttribute(
      'aria-valuetext',
      `${group.startDate} 到 ${group.endDate}，${group.dayCount} 个交易日`,
    )
    groupBubble.textContent = group.startDate
    groupBubble.style.left = `${state.groups.length <= 1 ? 0 : (index / (state.groups.length - 1)) * 100}%`

    groupTicks.innerHTML = ''
    const tickFragment = document.createDocumentFragment()
    groupYearTicks().forEach((tick) => {
      const node = document.createElement('span')
      node.textContent = tick.label
      node.style.left = `${state.groups.length <= 1 ? 0 : (tick.index / (state.groups.length - 1)) * 100}%`
      tickFragment.appendChild(node)
    })
    groupTicks.appendChild(tickFragment)
    viewBtn.disabled = false
  }

  const ensureGroupScene = () => {
    if (state.groupScene || state.groups.length === 0) return
    const items = state.groups.map((group) => ({
      date: group.startDate,
      weekday: '',
      close: 0,
      changePct: group.changePct,
    }))
    state.selectedGroup = state.groups[state.groups.length - 1]
    state.groupScene = root.FD3D.scene.createScene(groupStage, {
      days: items,
      selected: items.length - 1,
      reducedMotion,
      content: (item, index) => makeGroupContent(index),
      onSelect: (index) => {
        if (state.phase !== 'group') return
        if (index === state.selectedGroup) {
          openShowcase()
          return
        }
        selectGroup(index)
      },
    })
    renderGroupHud()
  }

  const dailyMatchesGroup = (group) => {
    const current = state.dailyDays
    if (!group || !current) return false
    const target = group.days
    return (
      current.length === target.length &&
      current[0].date === target[0].date &&
      current[current.length - 1].date === target[target.length - 1].date
    )
  }

  const selectGroup = (index) => {
    if (!state.groups.length) return
    const next = math.clamp(Math.round(index), 0, state.groups.length - 1)
    state.selectedGroup = state.groups[next]
    if (state.groupScene) state.groupScene.setSelected(next)
    renderGroupHud()
    ensureDailyScene()
    if (!dailyMatchesGroup(state.selectedGroup)) setDailyDays(state.selectedGroup.days)
  }

  /* 日线展示层 --------------------------------------------------------- */

  const chartDir = (changePct) => (changePct >= 0 ? 'up' : 'down')

  let dailyChartPoints = []

  const rebuildDailyChart = () => {
    const days = state.dailyDays || []
    dailyChartPoints = math.chartGeometry(
      days.map((day) => day.close),
      CHART.width,
      CHART.height,
      CHART.padding,
    )
    daily.chart.line.setAttribute('d', math.polylinePath(dailyChartPoints))
    daily.chart.area.setAttribute('d', math.areaPath(dailyChartPoints, CHART.height))

    daily.chart.axis.innerHTML = ''
    const axisFragment = document.createDocumentFragment()
    math.monthTicks(days).forEach((tick) => {
      const node = document.createElement('span')
      node.textContent = tick.label
      node.style.left = `${days.length <= 1 ? 0 : (tick.index / (days.length - 1)) * 100}%`
      axisFragment.appendChild(node)
    })
    daily.chart.axis.appendChild(axisFragment)

    daily.ticks.innerHTML = ''
    const tickFragment = document.createDocumentFragment()
    math.monthTicks(days).forEach((tick) => {
      const node = document.createElement('span')
      node.textContent = tick.label
      node.style.left = `${days.length <= 1 ? 0 : (tick.index / (days.length - 1)) * 100}%`
      tickFragment.appendChild(node)
    })
    daily.ticks.appendChild(tickFragment)
  }

  const renderDailyCard = () => {
    const days = state.dailyDays
    if (!days || !days.length) return
    const day = days[state.dailyIndex]
    daily.card.date.textContent = day.date
    daily.card.week.textContent = day.weekday
    daily.card.close.textContent = math.formatPrice(day.close)
    daily.card.change.textContent = math.formatPct(day.changePct)
    daily.card.arrow.textContent = day.changePct >= 0 ? '↑' : '↓'
    daily.card.arrow.dataset.dir = chartDir(day.changePct)
    daily.card.amplitude.textContent = `${day.amplitude.toFixed(2)}%`
    daily.card.volume.textContent = math.formatVolume(day.volume)
    daily.card.counter.textContent = `第 ${state.dailyIndex + 1} / ${days.length} 个交易日`
  }

  const renderDailySlider = () => {
    const days = state.dailyDays
    if (!days || !days.length) return
    daily.range.textContent = `${days[0].date} → ${days[days.length - 1].date}`
    daily.slider.min = '0'
    daily.slider.max = String(days.length - 1)
    daily.slider.value = String(state.dailyIndex)
    daily.slider.setAttribute(
      'aria-valuetext',
      `${days[state.dailyIndex].date} ${days[state.dailyIndex].weekday} 收盘 ` +
        `${math.formatPrice(days[state.dailyIndex].close)}，涨跌 ${math.formatPct(days[state.dailyIndex].changePct)}`,
    )
    daily.bubble.textContent = math.formatIsoShort(days[state.dailyIndex].date)
    daily.bubble.style.left = `${days.length <= 1 ? 0 : (state.dailyIndex / (days.length - 1)) * 100}%`
  }

  const renderDailyChart = () => {
    const days = state.dailyDays
    if (!days || !days.length || !dailyChartPoints.length) return
    const day = days[state.dailyIndex]
    const point = dailyChartPoints[state.dailyIndex]
    daily.chart.close.textContent = math.formatPrice(day.close)
    daily.chart.arrow.textContent = day.changePct >= 0 ? '↑' : '↓'
    daily.chart.arrow.dataset.dir = chartDir(day.changePct)
    daily.chart.dot.setAttribute('cx', point.x.toFixed(2))
    daily.chart.dot.setAttribute('cy', point.y.toFixed(2))
    daily.chart.cursor.setAttribute('x1', point.x.toFixed(2))
    daily.chart.cursor.setAttribute('x2', point.x.toFixed(2))
  }

  const setDailyIndex = (value, updateScene) => {
    const days = state.dailyDays
    if (!days || !days.length) return
    const next = math.clamp(Math.round(value), 0, days.length - 1)
    state.dailyIndex = next
    if (updateScene !== false && state.dailyScene) state.dailyScene.setSelected(next)
    renderDailyCard()
    renderDailySlider()
    renderDailyChart()
  }

  const setDailyDays = (days) => {
    if (!days || !days.length) return
    state.dailyDays = days.slice()
    state.dailyIndex = state.dailyDays.length - 1
    if (state.dailyScene) state.dailyScene.setDays(state.dailyDays)
    rebuildDailyChart()
    setDailyIndex(state.dailyIndex, false)
  }

  const ensureDailyScene = () => {
    if (state.dailyBuilt || state.groups.length === 0) return
    const latest = state.groups[state.groups.length - 1].days
    state.dailyDays = latest.slice()
    state.dailyIndex = state.dailyDays.length - 1
    state.dailyScene = root.FD3D.scene.createScene(dailyStage, {
      days: state.dailyDays,
      selected: state.dailyIndex,
      reducedMotion,
      onSelect: (index) => {
        if (state.phase !== 'showcase') return
        stopDailyAutoplay()
        setDailyIndex(index, false)
      },
    })
    state.dailyBuilt = true
    rebuildDailyChart()
    renderDailyCard()
    renderDailySlider()
    renderDailyChart()
  }

  /* 自动播放 */
  const stopDailyAutoplay = () => {
    if (state.dailyTimer) {
      clearInterval(state.dailyTimer)
      state.dailyTimer = 0
    }
    daily.play.setAttribute('aria-pressed', 'false')
    daily.playIcon.textContent = '▶'
    daily.playLabel.textContent = '自动播放'
  }

  const startDailyAutoplay = () => {
    if (!state.dailyDays || !state.dailyDays.length) return
    if (state.dailyIndex >= state.dailyDays.length - 1) setDailyIndex(0)
    daily.play.setAttribute('aria-pressed', 'true')
    daily.playIcon.textContent = '❚❚'
    daily.playLabel.textContent = '暂停'
    state.dailyTimer = setInterval(() => {
      if (!state.dailyDays || state.dailyIndex >= state.dailyDays.length - 1) {
        stopDailyAutoplay()
        return
      }
      setDailyIndex(state.dailyIndex + 1)
    }, 1200)
  }

  /* 展示：日期段选择 / 查看 -------------------------------------------- */

  const openGroupView = () => {
    if (state.phase !== 'ready') return
    if (!state.groups.length) return
    state.phase = 'group'
    app.dataset.phase = 'group'
    app.classList.add('has-back')
    ensureGroupScene()
    ensureDailyScene()
    renderGroupHud()

    setStep(3)
    setTransitioning(true)
    app.classList.add('is-group')
    progressPanel.hidden = true

    groupView.hidden = false
    groupView.setAttribute('aria-hidden', 'false')
    groupView.classList.add('is-visible', 'is-entering')
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        groupView.classList.remove('is-entering')
        groupView.classList.add('is-entered')
        window.setTimeout(() => setTransitioning(false), 2000)
      })
    })
  }

  const backToReady = () => {
    if (state.phase !== 'group') return
    state.phase = 'ready'
    app.dataset.phase = 'ready'
    app.classList.remove('is-group', 'has-back', 'is-transitioning')
    setTransitioning(false)
    groupView.hidden = true
    groupView.classList.remove('is-visible', 'is-entered', 'is-entering', 'is-leaving')
    groupView.setAttribute('aria-hidden', 'true')
    setStep(2)
    progressPanel.hidden = false
    nextBtn.disabled = false
    nextBtn.textContent = '展示 →'
    setHint('预处理完成 · 可以展示了')
  }

  const backToGroup = () => {
    if (state.phase !== 'showcase') return
    stopDailyAutoplay()
    state.phase = 'group'
    app.dataset.phase = 'group'
    app.classList.remove('is-showcase', 'is-done', 'is-transitioning')
    app.classList.add('is-group', 'has-back')
    setTransitioning(false)
    showcase.classList.remove('is-visible', 'is-entering', 'is-entered')
    showcase.setAttribute('aria-hidden', 'true')
    showcase.setAttribute('inert', '')
    groupView.hidden = false
    groupView.setAttribute('aria-hidden', 'false')
    groupView.classList.add('is-visible', 'is-entered')
    renderGroupHud()
    document.querySelectorAll('.fdflow-chrome').forEach((node) => {
      node.removeAttribute('aria-hidden')
    })
    document.title = 'FakeDream · 新 UI · 数据准备'
    setStep(3)
  }

  const startDaily = () => {
    if (state.phase !== 'group' || !state.selectedGroup) return
    state.phase = 'showcase'
    app.dataset.phase = 'showcase'
    state.showcaseStarted = true
    ensureDailyScene()
    if (!dailyMatchesGroup(state.selectedGroup)) setDailyDays(state.selectedGroup.days)

    setTransitioning(true)
    app.classList.add('is-showcase', 'has-back')
    app.classList.remove('is-group')
    groupView.classList.add('is-leaving')
    groupView.setAttribute('aria-hidden', 'true')
    window.setTimeout(() => {
      groupView.hidden = true
      groupView.classList.remove('is-visible', 'is-entered', 'is-leaving')
    }, 500)

    showcase.removeAttribute('inert')
    showcase.setAttribute('aria-hidden', 'false')
    showcase.classList.add('is-entering')
    window.requestAnimationFrame(() => {
      showcase.classList.add('is-visible')
      window.requestAnimationFrame(() => {
        showcase.classList.remove('is-entering')
        showcase.classList.add('is-entered')
        window.setTimeout(() => {
          app.classList.add('is-done')
          setTransitioning(false)
          document.querySelectorAll('.fdflow-chrome').forEach((node) => {
            node.setAttribute('aria-hidden', 'true')
          })
          document.title = 'FakeDream · 交易日切片'
        }, reducedMotion ? 250 : 2600)
      })
    })
  }

  /* 日线交互绑定 ------------------------------------------------------- */

  daily.slider.addEventListener('input', () => {
    stopDailyAutoplay()
    setDailyIndex(Number(daily.slider.value))
  })

  daily.play.addEventListener('click', () => {
    if (state.dailyTimer) stopDailyAutoplay()
    else startDailyAutoplay()
  })

  daily.chart.plot.addEventListener('pointermove', (event) => {
    if (state.phase !== 'showcase' && !app.classList.contains('is-done')) return
    const rect = daily.chart.plot.getBoundingClientRect()
    if (rect.width === 0) return
    stopDailyAutoplay()
    setDailyIndex(
      math.nearestIndexFromRatio((event.clientX - rect.left) / rect.width, (state.dailyDays || []).length),
    )
  })

  document.addEventListener('keydown', (event) => {
    if (state.phase !== 'showcase' && !app.classList.contains('is-done')) return
    if (event.target === daily.slider) return
    if (event.altKey || event.ctrlKey || event.metaKey) return
    if (event.key === 'ArrowLeft') {
      stopDailyAutoplay()
      setDailyIndex(state.dailyIndex - 1)
      event.preventDefault()
    } else if (event.key === 'ArrowRight') {
      stopDailyAutoplay()
      setDailyIndex(state.dailyIndex + 1)
      event.preventDefault()
    } else if (event.key === 'Home') {
      stopDailyAutoplay()
      setDailyIndex(0)
      event.preventDefault()
    } else if (event.key === 'End') {
      stopDailyAutoplay()
      setDailyIndex((state.dailyDays || []).length - 1)
      event.preventDefault()
    }
  })

  /* 上传与流程事件 ----------------------------------------------------- */

  dropZone.addEventListener('click', pickFile)
  dropZone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      pickFile()
    }
  })
  pickBtn.addEventListener('click', pickFile)
  replaceBtn.addEventListener('click', pickFile)
  fileInput.addEventListener('change', () => {
    const file = fileInput.files && fileInput.files[0]
    if (file) handleFile(file)
  })

  ;['dragenter', 'dragover'].forEach((type) => {
    dropZone.addEventListener(type, (event) => {
      event.preventDefault()
      dropZone.classList.add('is-over')
    })
  })
  ;['dragleave', 'dragend'].forEach((type) => {
    dropZone.addEventListener(type, () => dropZone.classList.remove('is-over'))
  })
  dropZone.addEventListener('drop', (event) => {
    event.preventDefault()
    dropZone.classList.remove('is-over')
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0]
    handleFile(file)
  })
  window.addEventListener('dragover', (event) => event.preventDefault())
  window.addEventListener('drop', (event) => event.preventDefault())

  const loadSample = async () => {
    try {
      setNotice('正在读取示例 CSV…')
      const response = await fetch('../../demo/sample_ohlcv.csv', { cache: 'no-store' })
      if (!response.ok) throw new Error('示例 CSV 不存在')
      const blob = await response.blob()
      const sample = new File([blob], 'sample_ohlcv.csv', { type: 'text/csv' })
      handleFile(sample)
    } catch (error) {
      setNotice('示例加载失败：' + (error && error.message ? error.message : error))
      if (window.FD && window.FD.showError) window.FD.showError(error)
    }
  }

  demoBtn.addEventListener('click', loadSample)

  optionButtons.forEach((button) => {
    button.addEventListener('click', () => {
      optionButtons.forEach((node) => node.classList.toggle('is-selected', node === button))
      beginPreprocess(button.dataset.mode)
    })
  })

  nextBtn.addEventListener('click', () => {
    if (state.phase === 'loaded') beginPreprocess(state.mode)
    else if (state.phase === 'ready') openGroupView()
  })

  backBtn.addEventListener('click', () => {
    if (state.phase === 'preprocess' || state.phase === 'ready') restoreUploadState()
  })

  backArrow.addEventListener('click', () => {
    if (state.phase === 'group') backToReady()
    else if (state.phase === 'showcase') backToGroup()
  })

  groupSlider.addEventListener('input', () => {
    if (state.phase !== 'group') return
    selectGroup(Number(groupSlider.value))
  })

  viewBtn.addEventListener('click', startDaily)

  /* 启动 --------------------------------------------------------------- */

  buildStack(1)
  setStep(1)
  setHint('先放入一份 CSV 数据')
  nextBtn.disabled = true
  nextBtn.textContent = '下一步 →'
  backBtn.disabled = true
  progressPanel.hidden = true
  groupView.hidden = true

  const params = new URLSearchParams(root.location.search)
  const isEmbed = params.get('embed') === '1'
  if (isEmbed) document.documentElement.classList.add('sc-embed')
})(typeof globalThis !== 'undefined' ? globalThis : this)
