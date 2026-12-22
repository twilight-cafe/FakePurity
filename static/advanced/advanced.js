;(function () {
  'use strict'

  var STEPS = [
    { key: 'workspace', index: 1, label: '创建工作区' },
    { key: 'train', index: 5, label: '训练参数' },
    { key: 'progress', index: 6, label: '训练中' },
    { key: 'evaluate', index: 7, label: '评估 / 提交' },
    { key: 'infer', index: 8, label: '推理' },
    { key: 'report', index: 9, label: '记录 / 报告' },
  ]

  var body = document.body
  var screens = Array.prototype.slice.call(document.querySelectorAll('.adv-screen'))
  var counter = document.getElementById('adv-counter')
  var stepRail = document.getElementById('adv-steps')
  var current = 'workspace'
  var trainTimer = 0
  var waitTimer = 0
  var showcaseTimer = 0
  var fromShowcase = new URLSearchParams(window.location.search).get('from') === 'showcase'
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  var fxOff = new URLSearchParams(window.location.search).get('fx') === '0'
  var epochCanvas = document.getElementById('epoch-canvas')
  var epochCtx = epochCanvas ? epochCanvas.getContext('2d') : null
  var latticeCanvas = document.getElementById('lattice-canvas')
  var latticeCtx = latticeCanvas ? latticeCanvas.getContext('2d') : null
  var gateCanvas = document.getElementById('gate-canvas')
  var gateCtx = gateCanvas ? gateCanvas.getContext('2d') : null
  var spineCanvas = document.getElementById('spine-canvas')
  var gravityCanvas = document.getElementById('model-gravity-canvas')
  var gravityCtx = gravityCanvas ? gravityCanvas.getContext('2d') : null
  var spineCtx = spineCanvas ? spineCanvas.getContext('2d') : null
  var gateRaf = 0

  if (fxOff) body.classList.add('is-fx-off')

  // 前端静态演示用的训练目录。真实实现应来自
  // `train action=catalog` / `hyper-search action=catalog`，这里把参数表内置到页面里。
  function p(name, type, value, minimum, maximum, required, hint) {
    return {
      name: name,
      type: type,
      default: value,
      min: minimum === undefined ? null : minimum,
      max: maximum === undefined ? null : maximum,
      required: required === true,
      hint: hint || '',
    }
  }

  var STL_BASE = [
    p('period', 'integer', 7, 2, 1000000, false, '每个切分至少要两个周期'),
    p('columns', 'json', '[]', null, null, false, 'JSON 数组；不支持作为搜索轴'),
    p('keep_original', 'boolean', true, null, null, false, '保留原始列'),
    p('keep_trend', 'boolean', true, null, null, false, '追加趋势分量'),
    p('keep_seasonal', 'boolean', true, null, null, false, '追加季节分量'),
    p('keep_remainder', 'boolean', true, null, null, false, '追加残差分量'),
    p('append_stats', 'boolean', false, null, null, false, '追加滚动均值 / 标准差'),
    p('stats_window', 'integer', 0, 0, 1000000, false, '0 表示跟随 period'),
    p('robust', 'boolean', false, null, null, false, '鲁棒拟合，降低离群点影响'),
  ]

  var ARIMA_PARAMS = [
    p('arima_column', 'integer', 0, 0, 1000000),
    p('arima_ar', 'integer', 2, 0, 1000000),
    p('arima_differences', 'integer', 1, 0, 1000000),
    p('arima_ma', 'integer', 1, 0, 1000000),
    p('arima_keep_residual', 'boolean', true),
    p('arima_keep_forecast', 'boolean', false),
  ]

  var LSTM_PARAMS = [
    p('window', 'integer', 4, 1, 100000, false, '每次分类读取多少行历史'),
    p('hidden', 'integer', 16, 1, 4096),
    p('layers', 'integer', 1, 1, 8),
    p('epochs', 'integer', 20, 1, 10000),
    p('batch_size', 'integer', 32, 1, 100000),
    p('step_size', 'number', 0.01, 0.000001, 10),
    p('standardize', 'boolean', true),
  ]

  var TRANSFORMER_PARAMS = [
    p('window', 'integer', 4, 1, 100000),
    p('heads', 'integer', 1, 1, 4096, false, '通道数必须能被 heads 整除'),
    p('feed_forward', 'integer', 16, 1, 65536),
    p('blocks', 'integer', 1, 1, 16),
    p('epochs', 'integer', 20, 1, 10000),
    p('batch_size', 'integer', 32, 1, 100000),
    p('step_size', 'number', 0.01, 0.000001, 10),
    p('standardize', 'boolean', true),
  ]

  function stlWith(inner) {
    return STL_BASE.concat(inner)
  }

  var CATALOG = {
    baseline: {
      always_up: {
        params: [p('class', 'string', 'up', null, null, true, '标签词表里的一个类别')],
      },
      carry_forward: {
        params: [
          p('signal', 'string', 'change', null, null, true, '今天的数值信号列'),
          p('threshold', 'number', 0, null, null, false, '严格大于阈值算涨'),
          p('rise_class', 'string', 'up', null, null, true),
          p('fall_class', 'string', 'down', null, null, true),
        ],
      },
    },
    mlpack: {
      logistic_regression: {
        params: [p('lambda', 'number', 0, 0, null, false, 'L2 正则强度')],
      },
      knn: {
        params: [p('k', 'integer', 5, 1, 1000), p('leaf_size', 'integer', 20, 1, 100000)],
      },
      random_forest: {
        params: [
          p('num_trees', 'integer', 50, 1, 10000),
          p('min_leaf_size', 'integer', 1, 1, 100000),
          p('max_depth', 'integer', 0, 0, 1000, false, '0 表示不限'),
        ],
      },
      decision_tree: {
        params: [
          p('min_leaf_size', 'integer', 1, 1, 100000),
          p('max_depth', 'integer', 0, 0, 1000, false, '0 表示不限'),
        ],
      },
      naive_bayes: { params: [] },
    },
    xgboost: {
      gradient_boosting: {
        params: [
          p('rounds', 'integer', 100, 1, 100000),
          p('max_depth', 'integer', 6, 1, 100),
          p('learning_rate', 'number', 0.1, 0, 1),
          p('min_child_weight', 'number', 1, 0, 1000000),
          p('subsample', 'number', 1, 0, 1),
          p('colsample_bytree', 'number', 1, 0, 1),
        ],
      },
    },
    lightgbm: {
      gradient_boosting: {
        params: [
          p('rounds', 'integer', 100, 1, 100000),
          p('num_leaves', 'integer', 31, 2, 1000000),
          p('learning_rate', 'number', 0.1, 0, 1),
          p('min_data_in_leaf', 'integer', 20, 1, 100000000),
          p('feature_fraction', 'number', 1, 0, 1),
          p('bagging_fraction', 'number', 1, 0, 1),
        ],
      },
      random_forest: {
        params: [
          p('num_trees', 'integer', 50, 1, 10000),
          p('num_leaves', 'integer', 31, 2, 1000000),
          p('min_data_in_leaf', 'integer', 1, 1, 100000000),
          p('feature_fraction', 'number', 0.8, 0, 1),
          p('bagging_fraction', 'number', 0.8, 0, 1),
        ],
      },
    },
    stl: {
      xgboost: { params: stlWith(CATALOG_XGBOOST_HELPERS()) },
      lstm: { params: stlWith(LSTM_PARAMS) },
      transformer_arima: { params: stlWith(ARIMA_PARAMS.concat(TRANSFORMER_PARAMS)) },
    },
    fgdeep: {
      fg_linear: {
        params: [p('order', 'integer', 8, 1, 64), p('ridge_alpha', 'number', 1, 0, null)],
      },
      fg_deep: {
        params: [
          p('order', 'integer', 8, 1, 64),
          p('epochs', 'integer', 300, 1, 100000),
          p('eval_every', 'integer', 50, 1, 1000),
        ],
      },
    },
    prophet: {
      forecast: {
        params: [
          p('interval_width', 'number', 0.8, 0, 1),
          p('uncertainty_samples', 'integer', 0, 0, 10000),
        ],
      },
    },
  }

  function CATALOG_XGBOOST_HELPERS() {
    return [
      p('rounds', 'integer', 100, 1, 100000),
      p('max_depth', 'integer', 6, 1, 100),
      p('learning_rate', 'number', 0.1, 0, 1),
      p('min_child_weight', 'number', 1, 0, 1000000),
      p('subsample', 'number', 1, 0, 1),
      p('colsample_bytree', 'number', 1, 0, 1),
    ]
  }

  function shortHash(hash) {
    return hash.slice(0, 8)
  }

  var BATCH_OPTIONS = [
    { library: 'sklearn', algorithm: 'logistic_regression' },
    { library: 'sklearn', algorithm: 'random_forest' },
    { library: 'lightgbm', algorithm: 'gbdt' },
    { library: 'xgboost', algorithm: 'gbdt' },
    { library: 'torch', algorithm: 'lstm' },
  ]
  var BATCH_ALL_OPTIONS = BATCH_OPTIONS.slice()

  var SOURCE_LABELS = {
    preset: '预置模型',
    single: '单次训练',
    search: '超参搜索',
    batch: '批量训练',
    'single-search': '单次 + 搜索',
    'batch-search': '批量 + 搜索',
  }

  function modelSource(model) {
    return model && model.source ? model.source : 'preset'
  }

  function sourceLabel(model) {
    return SOURCE_LABELS[modelSource(model)] || '预置模型'
  }

  function sourceTag(model) {
    var source = modelSource(model)
    return '<span class="adv-source-tag ' + (source === 'batch' ? 'is-batch' : '') + '">' + sourceLabel(model) + '</span>'
  }

  function modelHash(seed, suffix) {
    var base = '20261023T1600-train-' + suffix
    var hex = ''
    for (var i = 0; i < 40; i++) hex += ((seed * 37 + i * 13) % 16).toString(16)
    return hex
  }

  function searchHash(index) {
    var hex = ''
    for (var i = 0; i < 40; i++) hex += ((index * 97 + i * 41 + 7) % 16).toString(16)
    return hex
  }

  var state = {
    trainMode: 'single',
    searchEnabled: false,
    searchConfigs: {},
    searchActiveKey: '',
    search: null,
    models: [
      {
        hash: '6d2f8b41c7a9d0e3f2a8b6c4',
        library: 'mlpack',
        algorithm: 'logistic_regression',
        search_id: null,
        is_best: false,
        committed: true,
        params: { lambda: 0 },
        verify: { accuracy: 0.562, balanced_accuracy: 0.548, f1_macro: 0.541, precision_macro: 0.552, recall_macro: 0.548 },
        test: { accuracy: 0.557 },
      },
      {
        hash: 'a1b2c3d4e5f60718293a4b5c',
        library: 'xgboost',
        algorithm: 'gradient_boosting',
        search_id: '20261023T1600-hyper-search-9f21',
        is_best: true,
        committed: true,
        params: { rounds: 180, max_depth: 5, learning_rate: 0.08 },
        verify: { accuracy: 0.571, balanced_accuracy: 0.563, f1_macro: 0.558, precision_macro: 0.566, recall_macro: 0.563 },
        test: { accuracy: 0.565 },
      },
      {
        hash: 'c3d4e5f60718293a4b5c6d7e',
        library: 'lightgbm',
        algorithm: 'random_forest',
        search_id: '20261023T1600-hyper-search-9f21',
        is_best: false,
        committed: false,
        params: { num_trees: 120, num_leaves: 31, feature_fraction: 0.8 },
        verify: { accuracy: 0.562, balanced_accuracy: 0.551, f1_macro: 0.546, precision_macro: 0.555, recall_macro: 0.551 },
        test: { accuracy: 0.558 },
      },
      {
        hash: 'e5f6a7b8c9d0e1f2a3b4c5d6',
        library: 'mlpack',
        algorithm: 'random_forest',
        search_id: null,
        is_best: false,
        committed: false,
        params: { num_trees: 80, min_leaf_size: 2 },
        verify: { accuracy: 0.557, balanced_accuracy: 0.544, f1_macro: 0.538, precision_macro: 0.549, recall_macro: 0.544 },
        test: { accuracy: 0.551 },
      },
      {
        hash: 'b7c8d9e0f1a2b3c4d5e6f7a8',
        library: 'baseline',
        algorithm: 'carry_forward',
        search_id: null,
        is_best: false,
        committed: false,
        params: { signal: 'change', threshold: 0, rise_class: 'up', fall_class: 'down' },
        verify: { accuracy: 0.531, balanced_accuracy: 0.522, f1_macro: 0.511, precision_macro: 0.529, recall_macro: 0.522 },
        test: { accuracy: 0.526 },
      },
    ],
    allModels: [],
    handoffColumns: [],
    handoffJob: '',
    modelBatchFilter: '',
    selected: [],
    selectionMode: 'manual',
    topN: 1,
    topMetric: 'verify.balanced_accuracy',
    voteHashes: ['6d2f8b41c7a9d0e3f2a8b6c4', 'a1b2c3d4e5f60718293a4b5c'],
    voteStrategy: 'majority',
    voteSource: 'table',
    voteRun: null,
    lastTrain: null,
    lastBatch: null,
    settlementModels: [],
    lastSearch: null,
    lastCommit: null,
    spaceRows: {},
    paramValues: {},
    paramPage: 0,
    axisPage: 0,
    searchId: '20261023T1600-hyper-search-9f21',
  }

  var backend = !!(window.FD && window.FD.api)
  var backendCatalog = null
  var backendWorkspace = ''
  var backendPromise = null
  var backendBusy = false

  function setBackendStatus(text) {
    var node = document.getElementById('workspace-status')
    if (node) node.textContent = text
  }

  function backendErrorMessage(error) {
    return window.FD && window.FD.errorText ? window.FD.errorText(error) : String(error && error.message || error)
  }

  function loadBackendWorkspaceSummary() {
    if (!backend || !backendWorkspace) return Promise.resolve()
    return Promise.all([
      window.FD.api.workspace(backendWorkspace),
      window.FD.api.inventory(backendWorkspace),
      window.FD.api.handoff(backendWorkspace, 'train', 1).catch(function () { return null }),
      window.FD.api.handoff(backendWorkspace, 'verify', 1).catch(function () { return null }),
      window.FD.api.handoff(backendWorkspace, 'test', 1).catch(function () { return null }),
    ]).then(function (pair) {
      var doc = pair[0] || {}
      var inventory = pair[1] || {}
      var handoffTrain = pair[2]
      var handoffVerify = pair[3]
      var handoffTest = pair[4]
      var dirs = inventory.directories || {}
      function dirCount(key) {
        var entry = dirs[key] || {}
        var files = entry.files || []
        return files.filter(function (file) { return !file.bookkeeping }).length
      }
      var dataFiles = (dirs.data && dirs.data.files) || []
      var handoffFiles = (dirs.preprocessed && dirs.preprocessed.files) || []
      var modelCount = dirCount('models')
      setText('workspace-stage', doc.stage ? doc.stage.name : '—')
      setText('workspace-stage-label', doc.stage ? doc.stage.summary : '—')
      setText('workspace-card-name', backendWorkspace)
      setText('workspace-card-stage', doc.stage ? doc.stage.summary : '后端工作区')
      setText('progress-workspace', backendWorkspace + ' · 训练')
      setText('workspace-datasets', String(dataFiles.length))
      setText('workspace-handoff', String(handoffFiles.filter(function (file) { return /handoff/.test(file.name) }).length))
      setText('workspace-models', String(modelCount))
      setText('workspace-shape', dataFiles[0] ? dataFiles[0].name : '—')
      setText('workspace-rows', handoffTrain && handoffVerify && handoffTest
        ? String((handoffTrain.total || 0) + (handoffVerify.total || 0) + (handoffTest.total || 0))
        : '—')
      setText('train-data-workspace', backendWorkspace)
      setText('train-data-workspace-label', backendWorkspace)
      setText('train-data-name', dataFiles[0] ? dataFiles[0].name.replace(/^data\//, '') : '—')
      setText('train-data-split', handoffTrain && handoffVerify && handoffTest
        ? handoffTrain.total + ' / ' + handoffVerify.total + ' / ' + handoffTest.total
        : '—')
      setText('train-data-label', handoffTrain && handoffTrain.label ? handoffTrain.label : '—')
      setText('train-data-handoff', handoffFiles.length ? 'preprocessed/handoff.sqlite' : '—')
      state.handoffColumns = handoffTest && handoffTest.columns
        ? handoffTest.columns.map(function (column) { return column.name })
        : []
      state.handoffJob = handoffTest && handoffTest.source_job
        ? String(handoffTest.source_job)
        : (handoffTrain && handoffTrain.source_job ? String(handoffTrain.source_job) : '')
      applyModelFilter()
      renderModelPool()
      renderVotePlan()
      renderDecision()
      renderOldModelPicker()
      var cubeName = document.getElementById('cube-workspace-name')
      if (cubeName) cubeName.textContent = backendWorkspace
      return doc
    }).catch(function (error) {
      window.__fdSummaryError = String(error && error.stack || error)
      if (window.console) console.warn('workspace summary failed', error)
      return null
    })
  }

  function setText(id, value) {
    var node = document.getElementById(id)
    if (node) node.textContent = value
  }

  function isSampleDataset(source) {
    return /(^|[\\/])sample_ohlcv\.csv$/i.test(String(source || ''))
  }

  function isModelCompatible(model) {
    if (!state.handoffColumns.length) return true
    if (state.handoffJob && model.applied_job && String(model.applied_job) !== state.handoffJob) return false
    var features = model.features || []
    return features.every(function (name) {
      return state.handoffColumns.indexOf(name) >= 0
    })
  }

  function applyModelFilter() {
    var candidates = (state.allModels || []).filter(function (model) {
      return !isSampleDataset(model.data_source)
    })
    if (state.modelBatchFilter) {
      state.models = candidates.filter(function (model) {
        return String(model.applied_job || '') === state.modelBatchFilter
      })
      state.incompatibleModels = candidates.filter(function (model) {
        return String(model.applied_job || '') !== state.modelBatchFilter
      })
    } else {
      state.models = candidates.filter(function (model) {
        return isModelCompatible(model)
      })
      state.incompatibleModels = candidates.filter(function (model) {
        return !isModelCompatible(model)
      })
    }
    var visibleHashes = state.models.map(function (model) { return model.hash })
    state.voteHashes = (state.voteHashes || []).filter(function (hash) {
      return visibleHashes.indexOf(hash) >= 0
    })
    if (!state.voteHashes.length) {
      state.voteHashes = state.models.filter(function (model) {
        return model.committed
      }).map(function (model) { return model.hash })
    }
    setText('workspace-models', String(state.models.length))
    var hidden = document.getElementById('model-pool-hidden')
    if (hidden) {
      if (state.modelBatchFilter) {
        hidden.textContent = '正在查看旧预处理批次 ' + state.modelBatchFilter + '；其他 ' +
          state.incompatibleModels.length + ' 个模型已隐藏'
      } else {
        hidden.textContent = state.incompatibleModels.length
          ? state.incompatibleModels.length + ' 个旧模型与当前预处理不一致，已隐藏；重新预处理后需要重新训练'
          : ''
      }
    }
    var inferButton = document.getElementById('to-infer')
    if (inferButton) inferButton.disabled = state.models.filter(function (model) { return model.committed }).length === 0
  }

  function oldModelBatches() {
    var counts = {}
    ;(state.allModels || []).forEach(function (model) {
      if (isSampleDataset(model.data_source)) return
      var key = String(model.applied_job || '')
      if (!key) return
      var entry = counts[key] || (counts[key] = { job: key, models: 0, committed: 0 })
      entry.models += 1
      if (model.committed) entry.committed += 1
    })
    return Object.keys(counts).map(function (key) { return counts[key] }).sort(function (a, b) {
      return a.job < b.job ? 1 : a.job > b.job ? -1 : 0
    })
  }

  function renderOldModelPicker() {
    var select = document.getElementById('old-model-batch')
    var summary = document.getElementById('old-model-summary')
    var status = document.getElementById('old-model-status')
    if (!select) return
    var batches = oldModelBatches()
    var current = state.handoffJob || ''
    var currentCount = (state.allModels || []).filter(function (model) {
      return !isSampleDataset(model.data_source) && isModelCompatible(model)
    }).length
    select.innerHTML = '<option value="">当前交接库（' + currentCount + ' 个兼容模型）</option>' +
      batches.map(function (batch) {
        var suffix = batch.job === current ? ' · 当前批次' : ''
        return '<option value="' + batch.job + '">' + batch.job +
          ' · ' + batch.models + ' 模型 · ' + batch.committed + ' 已提交' + suffix + '</option>'
      }).join('')
    select.value = state.modelBatchFilter || ''
    if (summary) {
      var oldCount = batches.filter(function (batch) { return batch.job !== current }).reduce(function (sum, batch) { return sum + batch.models }, 0)
      summary.textContent = oldCount ? oldCount + ' 个模型来自其他预处理批次' : '没有其他预处理批次'
    }
    if (status && !state.modelBatchFilter) {
      status.textContent = '当前显示：与当前交接库兼容的模型'
    }
  }

  function setOldModelBatch(job) {
    state.modelBatchFilter = job || ''
    var status = document.getElementById('old-model-status')
    applyModelFilter()
    renderModelPool()
    renderVotePlan()
    renderDecision()
    renderOldModelPicker()
    if (status) {
      status.textContent = state.modelBatchFilter
        ? '已显示批次 ' + state.modelBatchFilter + '；其他批次已隐藏'
        : '已恢复当前交接库兼容模型'
    }
  }

  function loadBackendModels() {
    if (!backend || !backendWorkspace) return Promise.resolve([])
    return window.FD.api.models(backendWorkspace).then(function (data) {
      state.allModels = (data.models || []).map(window.FD.normalizeModel)
      applyModelFilter()
      var focus = state.models.filter(function (model) { return model.committed })[0] || state.models[0]
      if (focus) {
        setText('eval-accuracy', formatMetric(focus.verify.accuracy))
        setText('eval-auc', focus.verify.roc_auc_ovr === null || focus.verify.roc_auc_ovr === undefined ? '—' : Number(focus.verify.roc_auc_ovr).toFixed(3))
        setText('eval-rows', String(focus.verify.rows || '—'))
      }
      renderModelPool()
      renderVotePlan()
      renderDecision()
      renderOldModelPicker()
      if (current === 'evaluate') {
        window.requestAnimationFrame(initGravity)
      }
      return state.models
    })
  }

  function autotuneDefaults() {
    return window.FD_AUTOTUNE_DEFAULTS || null
  }

  function autotuneParamsFor(library, algorithm) {
    var defaults = autotuneDefaults()
    if (!defaults || !defaults.algorithms) return null
    var entry = defaults.algorithms[library + '/' + algorithm]
    return entry && entry.params ? entry.params : null
  }

  function applyAutotuneDefaults() {
    var defaults = autotuneDefaults()
    if (!defaults) return
    var seed = String(defaults.seed === undefined ? 42 : defaults.seed)
    ;['train-seed', 'batch-seed', 'search-seed'].forEach(function (id) {
      var node = document.getElementById(id)
      if (node) node.value = seed
    })
    Object.keys(defaults.algorithms || {}).forEach(function (key) {
      var parts = key.split('/')
      var entry = CATALOG[parts[0]] && CATALOG[parts[0]][parts[1]]
      if (!entry) return
      var params = defaults.algorithms[key].params || {}
      entry.params.forEach(function (param) {
        if (Object.prototype.hasOwnProperty.call(params, param.name)) {
          param.default = params[param.name]
        }
      })
    })
  }

  function loadBackendCatalog() {
    if (!backend || backendCatalog) return Promise.resolve(backendCatalog)
    return window.FD.api.command('train', { workspace: backendWorkspace, action: 'catalog' }).then(function (data) {
      backendCatalog = data
      var combos = data.combinations || []
      if (!combos.length) return backendCatalog
      var byLibrary = {}
      combos.forEach(function (item) {
        byLibrary[item.library] = byLibrary[item.library] || []
        byLibrary[item.library].push(item)
        var entry = { params: (item.params || []).map(function (param) {
          var type = param.type === 'integer' ? 'integer' : param.type === 'number' ? 'number' : param.type === 'boolean' ? 'boolean' : 'string'
          var value = param.default !== undefined ? param.default : type === 'number' ? 0 : type === 'boolean' ? false : ''
          return p(param.name, type, value, param.minimum, param.maximum, false, param.description || '')
        }) }
        CATALOG[item.library] = CATALOG[item.library] || {}
        CATALOG[item.library][item.algorithm] = entry
      })
      applyAutotuneDefaults()
      var library = document.getElementById('train-library')
      if (library) {
        var libraries = Object.keys(byLibrary)
        library.innerHTML = libraries.map(function (name) {
          return '<option value="' + name + '">' + name + '</option>'
        }).join('')
        if (libraries.indexOf('sklearn') >= 0) library.value = 'sklearn'
        else if (libraries.length) library.value = libraries[0]
        renderAlgorithmSelect()
      }
      var preferred = [
        ['sklearn', 'logistic_regression'],
        ['sklearn', 'random_forest'],
        ['lightgbm', 'gbdt'],
        ['xgboost', 'gbdt'],
        ['torch', 'lstm'],
        ['sklearn', 'gradient_boosting'],
      ]
      var available = {}
      combos.forEach(function (item) { available[item.library + '/' + item.algorithm] = item })
      BATCH_OPTIONS = preferred.filter(function (pair) {
        return !!available[pair[0] + '/' + pair[1]]
      }).map(function (pair) {
        return { library: pair[0], algorithm: pair[1] }
      })
      BATCH_ALL_OPTIONS = combos.map(function (item) {
        return { library: item.library, algorithm: item.algorithm }
      })
      renderBatchOptions()
      return backendCatalog
    })
  }

  function modelMetricsToUi(model) {
    return window.FD.normalizeModel(model)
  }

  function backendTrainingRequest(kind, args) {
    if (!backendWorkspace) return Promise.reject(new Error('还没有工作区'))
    backendBusy = true
    return window.FD.api.command(kind, args).then(function (result) {
      return loadBackendModels().then(function () {
        var trained = []
        if (result && result.models) trained = result.models
        else if (result && result.model) trained = [result.model]
        var hashes = trained.map(function (model) { return model.hash }).filter(Boolean)
        state.settlementModels = state.models.filter(function (model) {
          return hashes.indexOf(model.hash) >= 0
        })
        backendBusy = false
        return result
      })
    }).catch(function (error) {
      backendBusy = false
      throw error
    })
  }

  function trainer() {
    var library = document.getElementById('train-library')
    var algorithm = document.getElementById('train-algorithm')
    return {
      library: library ? library.value : 'mlpack',
      algorithm: algorithm ? algorithm.value : 'logistic_regression',
    }
  }

  function catalogEntry(library, algorithm) {
    var lib = CATALOG[library]
    return lib ? lib[algorithm] : null
  }

  function parseScalar(type, text) {
    var value = String(text == null ? '' : text).trim()
    if (type === 'boolean') return value === 'true'
    if (type === 'integer') return parseInt(value, 10)
    if (type === 'number') return Number(value)
    if (type === 'json') {
      try {
        return JSON.parse(value)
      } catch (error) {
        return []
      }
    }
    return value
  }

  function scalarText(param) {
    if (param.type === 'json') return JSON.stringify(param.default)
    return String(param.default)
  }

  function renderAlgorithmSelect(preferred) {
    var librarySelect = document.getElementById('train-library')
    var algorithmSelect = document.getElementById('train-algorithm')
    if (!librarySelect || !algorithmSelect) return
    var library = librarySelect.value
    var algorithms = Object.keys(CATALOG[library] || {})
    state.paramValues = {}
    state.paramPage = 0
    state.axisPage = 0
    algorithmSelect.innerHTML = ''
    algorithms.forEach(function (name) {
      var option = document.createElement('option')
      option.value = name
      option.textContent = name
      algorithmSelect.appendChild(option)
    })
    if (preferred && algorithms.indexOf(preferred) >= 0) algorithmSelect.value = preferred
    renderTrainParams()
    ensureSpaceRows()
  }

  function captureTrainParamValues() {
    var selected = trainer()
    var entry = catalogEntry(selected.library, selected.algorithm)
    if (!entry) return
    entry.params.forEach(function (param) {
      var field = document.getElementById('train-param-' + param.name)
      if (!field) return
      state.paramValues[param.name] = field.value
    })
  }

  function renderTrainParams() {
    var container = document.getElementById('train-params')
    if (!container) return
    var selected = trainer()
    var entry = catalogEntry(selected.library, selected.algorithm)
    container.innerHTML = ''
    var pageLabel = document.getElementById('param-page')
    var prev = document.getElementById('param-prev')
    var next = document.getElementById('param-next')
    if (!entry) {
      container.innerHTML = '<p class="adv-param-empty">这个库还没有算法目录。</p>'
      if (pageLabel) pageLabel.textContent = '参数 0 / 0'
      return
    }
    if (entry.params.length === 0) {
      container.innerHTML = '<p class="adv-param-empty">这个算法没有可调参数。</p>'
      if (pageLabel) pageLabel.textContent = '参数 0 / 0'
      return
    }

    var pageSize = 6
    var pages = Math.max(1, Math.ceil(entry.params.length / pageSize))
    state.paramPage = Math.max(0, Math.min(state.paramPage, pages - 1))
    var start = state.paramPage * pageSize
    var visible = entry.params.slice(start, start + pageSize)

    visible.forEach(function (param) {
      var field = document.createElement('div')
      field.className = 'adv-param-field' + (param.type === 'json' ? ' is-wide' : '')
      var label = document.createElement('label')
      label.htmlFor = 'train-param-' + param.name
      label.innerHTML =
        param.name +
        ' <span>' +
        param.type +
        (param.required ? ' · 必填' : '') +
        (param.min !== null ? ' · ' + param.min + '..' + (param.max === null ? '∞' : param.max) : '') +
        '</span>'
      field.appendChild(label)

      var input
      if (param.type === 'boolean') {
        input = document.createElement('select')
        input.className = 'adv-select'
        ;['true', 'false'].forEach(function (value) {
          var option = document.createElement('option')
          option.value = value
          option.textContent = value
          input.appendChild(option)
        })
        input.value = state.paramValues[param.name] !== undefined ? state.paramValues[param.name] : String(param.default)
      } else {
        input = document.createElement('input')
        input.className = 'adv-input'
        input.value = state.paramValues[param.name] !== undefined ? state.paramValues[param.name] : scalarText(param)
      }
      input.id = 'train-param-' + param.name
      input.dataset.paramName = param.name
      input.dataset.paramType = param.type
      input.addEventListener('input', function () {
        state.paramValues[param.name] = this.value
      })
      input.addEventListener('change', function () {
        state.paramValues[param.name] = this.value
      })
      field.appendChild(input)

      if (param.hint) {
        var hint = document.createElement('p')
        hint.className = 'adv-param-hint'
        hint.textContent = param.hint
        field.appendChild(hint)
      }
      container.appendChild(field)
    })

    if (pageLabel) pageLabel.textContent = '参数 ' + (state.paramPage + 1) + ' / ' + pages
    if (prev) prev.disabled = state.paramPage <= 0
    if (next) next.disabled = state.paramPage >= pages - 1
  }

  function readTrainParams() {
    var selected = trainer()
    var entry = catalogEntry(selected.library, selected.algorithm)
    var params = {}
    if (!entry) return params
    entry.params.forEach(function (param) {
      var field = document.getElementById('train-param-' + param.name)
      if (!field) {
        var stored = state.paramValues[param.name]
        if (stored !== undefined && String(stored).trim() !== '') {
          params[param.name] = parseScalar(param.type, stored)
        } else if (param.default !== undefined) {
          params[param.name] = param.default
        }
        return
      }
      var text = field.value
      if (param.required || String(text).trim() !== '') {
        params[param.name] = parseScalar(param.type, text)
      }
    })
    return params
  }

  function formatParamValue(value) {
    if (value === null || value === undefined) return '—'
    if (typeof value === 'object') return JSON.stringify(value)
    return String(value)
  }

  function metricFromModel(model, path) {
    var parts = String(path || '').split('.')
    var value = model
    for (var i = 0; i < parts.length; i++) {
      if (value === null || value === undefined) return null
      value = value[parts[i]]
    }
    return typeof value === 'number' ? value : null
  }

  function formatMetric(value) {
    return value === null || value === undefined ? '—' : (value * 100).toFixed(1) + '%'
  }

  function defaultSpaceRow(param) {
    var numeric = param.type === 'integer' || param.type === 'number'
    var min = param.min === null ? (param.type === 'integer' ? 1 : 0.01) : param.min
    var max = param.max === null ? (param.type === 'integer' ? 100 : 1) : param.max
    if (max <= min) max = min + (param.type === 'integer' ? 10 : 1)
    return {
      mode: 'fixed',
      fixed: scalarText(param),
      list: '',
      min: String(min),
      max: String(max),
      count: '5',
      step: '',
      rangeType: param.type === 'integer' ? 'integer' : 'number',
      json: param.type === 'json',
    }
  }

  function ensureSpaceRows() {
    var selected = trainer()
    var entry = catalogEntry(selected.library, selected.algorithm)
    if (!entry) {
      state.spaceRows = {}
      renderSpaceRows()
      return
    }
    var next = {}
    entry.params.forEach(function (param) {
      var previous = state.spaceRows[param.name]
      if (previous) {
        next[param.name] = previous
        return
      }
      var row = defaultSpaceRow(param)
      // 默认演示：logistic_regression 的 lambda 给一个可变的列表，避免所有候选参数相同。
      if (param.name === 'lambda') {
        row.mode = 'list'
        row.list = '0, 0.01, 0.1'
      }
      next[param.name] = row
    })
    state.spaceRows = next
    renderSpaceRows()
    renderStrategyParams()
    var label = document.getElementById('search-trainer-label')
    if (label) label.textContent = selected.library + ' / ' + selected.algorithm + ' · 超参搜索'
  }

  function createInput(className, value, placeholder) {
    var input = document.createElement('input')
    input.className = 'adv-space-input ' + (className || '')
    input.value = value == null ? '' : value
    if (placeholder) input.placeholder = placeholder
    return input
  }

  function renderSpaceRows() {
    var container = document.getElementById('search-space-rows')
    if (!container) return
    var selected = trainer()
    var entry = catalogEntry(selected.library, selected.algorithm)
    container.innerHTML = ''
    if (!entry || entry.params.length === 0) {
      container.innerHTML = '<p class="adv-param-empty">这个算法没有可搜索的参数轴。</p>'
      updateSearchPreview()
      return
    }

    entry.params.forEach(function (param) {
      var row = state.spaceRows[param.name] || defaultSpaceRow(param)
      state.spaceRows[param.name] = row
    })
    var pageSize = 4
    var pages = Math.max(1, Math.ceil(entry.params.length / pageSize))
    state.axisPage = Math.max(0, Math.min(state.axisPage, pages - 1))
    var start = state.axisPage * pageSize
    var visible = entry.params.slice(start, start + pageSize)

    visible.forEach(function (param) {
      var row = state.spaceRows[param.name] || defaultSpaceRow(param)
      state.spaceRows[param.name] = row
      var rowEl = document.createElement('div')
      rowEl.className = 'adv-space-row'
      rowEl.dataset.param = param.name

      var name = document.createElement('div')
      name.className = 'adv-space-row__name'
      var title = document.createElement('b')
      title.textContent = param.name
      var meta = document.createElement('small')
      meta.textContent =
        param.type +
        ' · 默认 ' +
        scalarText(param) +
        (param.min !== null ? ' · ' + param.min + '..' + (param.max === null ? '∞' : param.max) : '')
      name.appendChild(title)
      name.appendChild(meta)
      rowEl.appendChild(name)

      var controls = document.createElement('div')
      var modes = document.createElement('div')
      modes.className = 'adv-space-modes'
      var allowedModes = param.type === 'json' ? ['fixed'] : ['fixed', 'list', 'range']
      if (param.type === 'string' || param.type === 'boolean') allowedModes = ['fixed', 'list']
      var modeLabels = { fixed: '固定', list: '列表', range: '区间' }
      allowedModes.forEach(function (mode) {
        var button = document.createElement('button')
        button.type = 'button'
        button.textContent = modeLabels[mode]
        button.title = mode
        if (row.mode === mode) button.classList.add('is-active')
        button.addEventListener('click', function () {
          row.mode = mode
          renderSpaceRows()
        })
        modes.appendChild(button)
      })
      controls.appendChild(modes)

      var inputs = document.createElement('div')
      inputs.className = 'adv-space-inputs'
      if (row.mode === 'fixed') {
        var fixed = createInput('', row.fixed, scalarText(param))
        fixed.addEventListener('input', function () {
          row.fixed = this.value
          updateSearchPreview()
        })
        inputs.appendChild(fixed)
      } else if (row.mode === 'list') {
        var list = createInput('adv-space-input--wide', row.list, '用逗号分隔，如 0.1, 1, 10')
        list.addEventListener('input', function () {
          row.list = this.value
          updateSearchPreview()
        })
        inputs.appendChild(list)
      } else {
        var min = createInput('', row.min, 'min')
        min.addEventListener('input', function () {
          row.min = this.value
          updateSearchPreview()
        })
        var max = createInput('', row.max, 'max')
        max.addEventListener('input', function () {
          row.max = this.value
          updateSearchPreview()
        })
        var count = createInput('', row.count, 'count')
        count.addEventListener('input', function () {
          row.count = this.value
          updateSearchPreview()
        })
        var step = createInput('', row.step || '', 'step')
        step.addEventListener('input', function () {
          row.step = this.value
          updateSearchPreview()
        })
        var rangeType = document.createElement('select')
        rangeType.className = 'adv-space-input'
        ;['number', 'integer', 'log'].forEach(function (type) {
          var option = document.createElement('option')
          option.value = type
          option.textContent = type === 'number' ? '数值 number' : type === 'integer' ? '整数 integer' : '对数 log'
          if (row.rangeType === type) option.selected = true
          rangeType.appendChild(option)
        })
        rangeType.addEventListener('change', function () {
          row.rangeType = this.value
          updateSearchPreview()
        })
        inputs.appendChild(min)
        inputs.appendChild(max)
        inputs.appendChild(count)
        inputs.appendChild(step)
        inputs.appendChild(rangeType)
      }
      controls.appendChild(inputs)
      rowEl.appendChild(controls)

      var axis = document.createElement('div')
      axis.className = 'adv-space-fixed'
      axis.dataset.axisPreview = param.name
      rowEl.appendChild(axis)
      container.appendChild(rowEl)
    })
    var pageLabel = document.getElementById('axis-page')
    var prev = document.getElementById('axis-prev')
    var next = document.getElementById('axis-next')
    if (pageLabel) pageLabel.textContent = '轴 ' + (state.axisPage + 1) + ' / ' + pages
    if (prev) prev.disabled = state.axisPage <= 0
    if (next) next.disabled = state.axisPage >= pages - 1
    updateSearchPreview()
  }

  function updateSearchPreview() {
    var preview = document.getElementById('search-preview')
    if (!preview) return
    var space = buildSearchSpace()
    preview.textContent = JSON.stringify(space, null, 2)
    document.querySelectorAll('[data-axis-preview]').forEach(function (node) {
      var name = node.dataset.axisPreview
      var row = state.spaceRows[name]
      var param = (catalogEntry(trainer().library, trainer().algorithm) || { params: [] }).params.find(function (item) {
        return item.name === name
      })
      if (!row || !param) {
        node.textContent = ''
        return
      }
      if (param.type === 'json') {
        node.textContent = 'fixed'
      } else if (row.mode === 'fixed') {
        node.textContent = '1 个值'
      } else if (row.mode === 'list') {
        node.textContent = row.list.split(',').filter(function (item) { return item.trim() !== '' }).length + ' 个值'
      } else {
        node.textContent = (row.count || '5') + ' 个值'
      }
    })
  }

  function buildSearchSpace() {
    var selected = trainer()
    var entry = catalogEntry(selected.library, selected.algorithm)
    var space = {}
    if (!entry) return space
    entry.params.forEach(function (param) {
      var row = state.spaceRows[param.name]
      if (!row || param.type === 'json') return
      if (row.mode === 'fixed') {
        if (String(row.fixed).trim() === '') return
        space[param.name] = parseScalar(param.type, row.fixed)
      } else if (row.mode === 'list') {
        var values = String(row.list || '')
          .split(',')
          .map(function (item) { return item.trim() })
          .filter(function (item) { return item !== '' })
          .map(function (item) { return parseScalar(param.type, item) })
        if (values.length > 0) space[param.name] = values
      } else {
        var min = Number(row.min)
        var max = Number(row.max)
        var count = parseInt(row.count, 10) || 5
        if (!isFinite(min) || !isFinite(max) || max < min) return
        var range = { type: row.rangeType || 'number', min: min, max: max, count: count }
        if (String(row.step || '').trim() !== '') {
          var step = Number(row.step)
          if (isFinite(step) && step > 0) range.step = step
        }
        if (param.type === 'integer' && range.type !== 'log') range.type = 'integer'
        space[param.name] = range
      }
    })
    return space
  }

  function renderStrategyParams() {
    var container = document.getElementById('search-strategy-params')
    var strategy = document.getElementById('search-strategy')
    if (!container || !strategy) return
    container.innerHTML = ''
    var value = strategy.value
    if (value === 'grid') {
      container.innerHTML =
        '<div class="adv-field"><label for="sp-grid-shuffle">洗牌 <span class="en">shuffle</span></label><select class="adv-select" id="sp-grid-shuffle"><option value="false">否 · 声明顺序</option><option value="true">是 · 按种子顺序</option></select></div>'
    } else if (value === 'random') {
      container.innerHTML =
        '<div class="adv-field"><label for="sp-random-distinct">不重复 <span class="en">distinct</span></label><select class="adv-select" id="sp-random-distinct"><option value="true">是 · 无放回</option><option value="false">否 · 可重复</option></select></div>'
    } else {
      container.innerHTML =
        '<div class="adv-field"><label for="sp-temp">初始温度 <span class="en">initial_temperature</span></label><input class="adv-input" id="sp-temp" value="0.05" /></div>' +
        '<div class="adv-field"><label for="sp-cooling">冷却率 <span class="en">cooling</span> · (0,1)</label><input class="adv-input" id="sp-cooling" value="0.95" /></div>' +
        '<div class="adv-field"><label for="sp-min-temp">最低温度 <span class="en">min_temperature</span></label><input class="adv-input" id="sp-min-temp" value="0.001" /></div>' +
        '<div class="adv-field"><label for="sp-neighbor">邻域跨度 <span class="en">neighbor_span</span></label><input class="adv-input" id="sp-neighbor" value="1" /></div>' +
        '<div class="adv-field is-wide" style="grid-column:1/-1"><label for="sp-start">起点 <span class="en">start</span> · JSON</label><input class="adv-input" id="sp-start" value="{}" /></div>'
    }
  }

  function buildStrategyParams() {
    var strategy = document.getElementById('search-strategy').value
    if (strategy === 'grid') {
      return { shuffle: document.getElementById('sp-grid-shuffle').value === 'true' }
    }
    if (strategy === 'random') {
      return { distinct: document.getElementById('sp-random-distinct').value === 'true' }
    }
    var start = {}
    try {
      start = JSON.parse(document.getElementById('sp-start').value || '{}')
    } catch (error) {
      start = {}
    }
    return {
      initial_temperature: Number(document.getElementById('sp-temp').value) || 0.05,
      cooling: Number(document.getElementById('sp-cooling').value) || 0.95,
      min_temperature: Number(document.getElementById('sp-min-temp').value) || 0.001,
      neighbor_span: parseInt(document.getElementById('sp-neighbor').value, 10) || 1,
      start: start,
    }
  }

  function axisCandidate(space, key, index) {
    var axis = space[key]
    if (Array.isArray(axis)) return axis[index % axis.length]
    if (axis && typeof axis === 'object' && axis.min !== undefined) {
      var count = Math.max(1, Number(axis.count) || 5)
      if (count === 1) return axis.min
      var ratio = (index % count) / (count - 1)
      if (axis.type === 'log') {
        var low = Math.max(Number(axis.min), 0.000001)
        return Math.exp(Math.log(low) + (Math.log(Number(axis.max)) - Math.log(low)) * ratio)
      }
      var value = Number(axis.min) + (Number(axis.max) - Number(axis.min)) * ratio
      return axis.type === 'integer' ? Math.round(value) : value
    }
    return axis
  }

  function candidateParams(space, index) {
    var out = {}
    Object.keys(space).forEach(function (key) {
      out[key] = axisCandidate(space, key, index)
    })
    return out
  }

  function runSearch() {
    if (!document.getElementById('run-search')) return
    var selected = trainer()
    var entry = catalogEntry(selected.library, selected.algorithm)
    var status = document.getElementById('search-status')
    if (!entry) {
      status.textContent = '先选择可用的 library / algorithm'
      return
    }
    var maxTrials = parseInt(document.getElementById('search-max-trials').value, 10) || 24
    if (maxTrials < 1 || maxTrials > 2048) {
      status.textContent = 'max-trials 必须在 1..2048'
      return
    }
    var seed = parseInt(document.getElementById('search-seed').value, 10) || 0
    var threads = parseInt(document.getElementById('search-threads').value, 10) || 0
    if (threads < 0 || threads > 256) {
      status.textContent = 'threads 必须在 0..256'
      return
    }
    var metric = document.getElementById('search-metric').value
    var strategy = document.getElementById('search-strategy').value
    var space = buildSearchSpace()
    var strategyParams = buildStrategyParams()
    var trialCount = Math.min(5, maxTrials)
    var baseScores = [0.563, 0.555, 0.552, 0.547, 0.541]
    var trials = []
    var models = []
    var searchId = state.searchId

    for (var i = 0; i < trialCount; i++) {
      var succeeded = trialCount === 1 || i !== trialCount - 1
      var trial = {
        index: i,
        params: candidateParams(space, i),
        score: succeeded ? baseScores[i % baseScores.length] : null,
        succeeded: succeeded,
        reused: i === 2,
        is_best: i === 0,
        error: succeeded ? '' : '训练器拒绝了这组参数',
        model_hash: '',
      }
      if (succeeded) {
        var hash = searchHash(i)
        trial.model_hash = hash
        var score = baseScores[i % baseScores.length]
        var model = {
          hash: hash,
          library: selected.library,
          algorithm: selected.algorithm,
          search_id: searchId,
          is_best: i === 0,
          committed: false,
          source: 'search',
          params: trial.params,
          verify: {
            accuracy: score + 0.007,
            balanced_accuracy: score,
            f1_macro: score - 0.006,
            precision_macro: score + 0.002,
            recall_macro: score - 0.006,
          },
          test: { accuracy: score + 0.001 },
        }
        trial.score = typeof model.verify[metric] === 'number' ? model.verify[metric] : score
        models.push(model)
      }
      trials.push(trial)
    }

    state.models = state.models.filter(function (model) {
      return model.search_id !== searchId
    }).concat(models)
    state.lastSearch = {
      searchId: searchId,
      library: selected.library,
      algorithm: selected.algorithm,
      strategy: strategy,
      strategyParams: strategyParams,
      metric: metric,
      space: space,
      maxTrials: maxTrials,
      seed: seed,
      threads: threads,
      trials: trials,
      models: models,
      winner: models[0] || null,
      duration: 3800,
      failureCount: trialCount - models.length,
    }
    status.textContent = '完成 · ' + models.length + ' 个模型 · ' + (trialCount - models.length) + ' 个失败'
    document.getElementById('search-results').hidden = false
    state.voteRun = null
    renderSearchResults()
    renderModelPool()
    renderVotePlan()
    setSearchPane('result')
  }

  function renderSearchResults() {
    var search = state.lastSearch
    if (!search) return
    var summary = document.getElementById('search-result-summary')
    var meta = document.getElementById('search-result-meta')
    var rows = document.getElementById('search-result-rows')
    if (!summary || !rows) return
    summary.innerHTML = ''
    ;[
      search.library + ' / ' + search.algorithm,
      search.strategy + ' · ' + search.metric,
      '空间 ' + Object.keys(search.space).length + ' 轴',
      '试了 ' + search.trials.length + ' / ' + search.maxTrials,
      '失败 ' + search.failureCount,
      'seed ' + search.seed + ' · threads ' + search.threads,
    ].forEach(function (text) {
      var pill = document.createElement('span')
      pill.className = 'adv-pill'
      pill.textContent = text
      summary.appendChild(pill)
    })
    if (search.winner) {
      var winner = document.createElement('span')
      winner.className = 'adv-pill is-best'
      winner.textContent = '★ ' + shortHash(search.winner.hash) + ' · ' + formatMetric(search.winner.verify[search.metric])
      summary.appendChild(winner)
    }
    if (meta) meta.textContent = search.searchId + ' · ' + (search.duration / 1000).toFixed(1) + 's'
    rows.innerHTML = ''
    search.trials.forEach(function (trial) {
      var tr = document.createElement('tr')
      var paramsText = Object.keys(trial.params).map(function (key) {
        return key + '=' + formatParamValue(trial.params[key])
      }).join(' · ')
      tr.innerHTML =
        '<td>' + (trial.index + 1) + (trial.is_best ? ' ★' : '') + '</td>' +
        '<td>' + (paramsText || '默认参数') + '</td>' +
        '<td>' + (trial.succeeded ? formatMetric(trial.score) : '失败') + '</td>'
      rows.appendChild(tr)
    })
  }

  function renderModelPool() {
    var body = document.getElementById('model-pool-rows')
    var count = document.getElementById('model-pool-count')
    var meta = document.getElementById('model-pool-meta')
    if (!body) return
    body.innerHTML = ''
    state.models.forEach(function (model) {
      var tr = document.createElement('tr')
      var checked = state.selected.indexOf(model.hash) >= 0 ? ' checked' : ''
      var status = []
      if (model.is_best) status.push('最优')
      status.push(model.committed ? '已提交' : '已训练')
      tr.innerHTML =
        '<td><input class="adv-check" type="checkbox" data-model-hash="' + model.hash + '"' + checked + ' aria-label="选择 ' + shortHash(model.hash) + '" /></td>' +
        '<td><b class="adv-hash">' + shortHash(model.hash) + '</b>' + sourceTag(model) + '<small class="adv-model-alg">' + model.algorithm + '</small></td>' +
        '<td>' + model.library + ' / ' + model.algorithm + '</td>' +
        '<td>' + (model.search_id ? shortHash(model.search_id) : '—') + '</td>' +
        '<td>' + formatMetric(model.verify.accuracy) + '</td>' +
        '<td>' + formatMetric(model.verify.balanced_accuracy) + '</td>' +
        '<td>' + formatMetric(model.verify.f1_macro) + '</td>' +
        '<td><span class="adv-model-status ' + (model.committed ? 'is-committed' : '') + ' ' + (model.is_best ? 'is-best' : '') + '"><i></i>' + status.join(' / ') + '</span></td>'
      body.appendChild(tr)
    })
    body.querySelectorAll('[data-model-hash]').forEach(function (checkbox) {
      checkbox.addEventListener('change', function () {
        var hash = this.dataset.modelHash
        if (this.checked) {
          if (state.selected.indexOf(hash) < 0) state.selected.push(hash)
        } else {
          state.selected = state.selected.filter(function (item) { return item !== hash })
        }
        updateSelectHint()
        syncGravitySelection()
      })
    })
    if (count) {
      count.textContent = state.models.length + ' 个模型 · ' + state.models.filter(function (m) { return m.committed }).length + ' 已提交'
    }
    if (meta) meta.textContent = '模型 · 仅验证集'
    var inferButton = document.getElementById('to-infer')
    if (inferButton) inferButton.disabled = committedModels().length === 0
    updateSelectHint()
  }

  function updateSelectHint() {
    var hint = document.getElementById('select-hint')
    if (!hint) return
    if (state.selectionMode === 'manual') {
      hint.textContent = state.selected.length + ' 个已勾选'
    } else if (state.selectionMode === 'filter') {
      hint.textContent = '条件命中后由后端 filter 提交'
    } else {
      hint.textContent = '按前端排序取前 ' + state.topN + ' 个'
    }
  }

  function setSelectionMode(mode) {
    state.selectionMode = mode
    document.querySelectorAll('#select-mode [data-select-mode]').forEach(function (button) {
      var active = button.dataset.selectMode === mode
      button.classList.toggle('is-active', active)
      button.setAttribute('aria-selected', active ? 'true' : 'false')
    })
    document.querySelectorAll('[data-select-pane]').forEach(function (pane) {
      pane.hidden = pane.dataset.selectPane !== mode
    })
    updateSelectHint()
  }

  function filterMatch(model, expression) {
    var match = String(expression || '').trim().match(/^([A-Za-z0-9_.]+)\s*(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?)$/)
    if (!match) return false
    var path = match[1]
    if (path.indexOf('.') < 0) path = 'verify.' + path
    var value = metricFromModel(model, path)
    if (value === null) return false
    var target = Number(match[3])
    if (match[2] === '>') return value > target
    if (match[2] === '>=') return value >= target
    if (match[2] === '<') return value < target
    if (match[2] === '<=') return value <= target
    if (match[2] === '==') return value === target
    return value !== target
  }

  function commitSelectedModels() {
    var hashes = []
    var label = ''
    var status = document.getElementById('commit-status')
    if (state.selectionMode === 'manual') {
      hashes = state.selected.slice()
      label = '手动 · ' + hashes.length + ' 个'
    } else if (state.selectionMode === 'filter') {
      var expression = document.getElementById('select-filter').value.trim()
      if (!expression) {
        status.textContent = 'filter_expression 不能为空'
        return
      }
      hashes = state.models.filter(function (model) { return filterMatch(model, expression) }).map(function (model) { return model.hash })
      label = '条件 · ' + expression
    } else {
      var metric = document.getElementById('select-top-metric').value
      var n = Math.max(1, parseInt(document.getElementById('select-top-n').value, 10) || 1)
      state.topN = n
      state.topMetric = metric
      hashes = state.models.slice().sort(function (left, right) {
        return (metricFromModel(right, metric) || -1) - (metricFromModel(left, metric) || -1)
      }).slice(0, n).map(function (model) { return model.hash })
      label = '前 ' + n + ' · ' + metric
    }

    if (hashes.length === 0) {
      status.textContent = '没有命中模型；换一个条件或勾选模型。'
      return
    }

    if (backend) {
      status.textContent = '正在提交到后端…'
      window.FD.api.command('commit', {
        workspace: backendWorkspace,
        mode: 'hashes',
        model_hashes: hashes,
      }).then(function () {
        return loadBackendModels()
      }).then(function () {
        var committedCount = state.models.filter(function (model) { return model.committed }).length
        state.lastCommit = { mode: state.selectionMode, hashes: hashes.slice(), label: label }
        state.voteHashes = state.models.filter(function (model) { return model.committed }).map(function (model) { return model.hash })
        state.voteRun = null
        status.textContent = '提交完成 · 共 ' + committedCount + ' 个已提交'
        var infer = document.getElementById('to-infer')
        if (infer) infer.disabled = false
        renderModelPool()
        renderVotePlan()
      }).catch(function (error) {
        status.textContent = '提交失败：' + backendErrorMessage(error)
      })
      return
    }

    var committedNow = 0
    var already = 0
    state.models.forEach(function (model) {
      if (hashes.indexOf(model.hash) < 0) return
      if (model.committed) {
        already += 1
      } else {
        model.committed = true
        committedNow += 1
      }
    })
    state.lastCommit = { mode: state.selectionMode, hashes: hashes.slice(), label: label }
    state.voteHashes = state.models.filter(function (model) { return model.committed }).map(function (model) { return model.hash })
    state.voteRun = null
    status.textContent =
      '提交完成 · 新提交 ' + committedNow + ' 个 · 已提交 ' + already + ' 个 · 共 ' +
      state.models.filter(function (model) { return model.committed }).length + ' 个已提交'
    document.getElementById('to-infer').disabled = false
    renderModelPool()
    renderVotePlan()
  }

  function committedModels() {
    return state.models.filter(function (model) { return model.committed })
  }

  function renderVotePlan() {
    var list = document.getElementById('vote-model-list')
    var weights = document.getElementById('vote-weights')
    var note = document.getElementById('vote-note')
    var strategy = document.getElementById('vote-strategy')
    if (!list || !weights || !note || !strategy) return

    var models = committedModels()
    var available = models.map(function (model) { return model.hash })
    state.voteHashes = state.voteHashes.filter(function (hash) { return available.indexOf(hash) >= 0 })
    if (state.voteHashes.length === 0) state.voteHashes = available.slice()

    list.innerHTML = ''
    models.forEach(function (model) {
      var label = document.createElement('label')
      label.className = 'adv-vote-model' + (state.voteHashes.indexOf(model.hash) >= 0 ? ' is-selected' : '')
      label.innerHTML =
        '<input class="adv-check" type="checkbox" data-vote-hash="' + model.hash + '"' +
        (state.voteHashes.indexOf(model.hash) >= 0 ? ' checked' : '') +
        ' /><b>' + shortHash(model.hash) + '</b><span>' + model.algorithm + '</span>' +
        sourceTag(model) + '<small>' +
        formatMetric(model.verify.accuracy) + '</small>'
      label.querySelector('input').addEventListener('change', function () {
        var hash = this.dataset.voteHash
        if (this.checked) {
          if (state.voteHashes.indexOf(hash) < 0) state.voteHashes.push(hash)
        } else {
          state.voteHashes = state.voteHashes.filter(function (item) { return item !== hash })
        }
        label.classList.toggle('is-selected', this.checked)
        updateVoteSummary()
      })
      list.appendChild(label)
    })

    strategy.value = state.voteStrategy
    updateVoteSummary()
  }

  function updateVoteSummary() {
    var weights = document.getElementById('vote-weights')
    var note = document.getElementById('vote-note')
    var strategy = document.getElementById('vote-strategy')
    if (!weights || !note || !strategy) return
    state.voteStrategy = strategy.value
    var selected = state.models.filter(function (model) { return state.voteHashes.indexOf(model.hash) >= 0 })
    weights.innerHTML = ''
    selected.forEach(function (model) {
      if (state.voteStrategy !== 'weighted_average') return
      var weight = typeof model.test.accuracy === 'number' ? model.test.accuracy : model.verify.accuracy
      var pill = document.createElement('span')
      pill.className = 'adv-pill'
      pill.textContent = shortHash(model.hash) + ' · w=' + weight.toFixed(3)
      weights.appendChild(pill)
    })

    if (selected.length === 0) {
      note.textContent = '至少选择一个已提交模型。'
    } else if (state.voteStrategy === 'single' && selected.length > 1) {
      note.textContent = 'single 只会使用第一个模型，其余模型的答案不会参与；多模型请改用 majority。'
    } else if (state.voteStrategy === 'weighted_average') {
      note.textContent = 'weighted_average 是逐行加权多数票，不是概率平均；权重优先取 test.accuracy，没有 test 才用 verify.accuracy —— 这可能吃 test 信息。'
    } else if (state.voteStrategy === 'majority') {
      note.textContent = 'majority 逐行按类别投票；平票取模型列表里的第一个。'
    } else {
      note.textContent = 'single 只取第一个已选模型的逐行答案。'
    }
  }

  function renderBackendInferenceRows() {
    if (!backend || !backendWorkspace) return
    var body = document.getElementById('latest-rows')
    var source = document.getElementById('latest-rows-source')
    window.FD.api.inferences(backendWorkspace).then(function (data) {
      var latest = (data.inferences || [])[0]
      if (!latest) return
      if (source) source.textContent = 'infer/result/' + String(latest.result_hash || '').slice(0, 8)
      return window.FD.api.inferenceRows(backendWorkspace, latest.result_hash).then(function (result) {
        var rows = result.rows || []
        var columns = result.columns || []
        var dateKey = columns.indexOf('date') >= 0 ? 'date' : null
        var closeKey = columns.indexOf('close') >= 0 ? 'close' : null
        if (body) {
          body.innerHTML = rows.slice(0, 5).map(function (row) {
            var prediction = String(row.model_prediction === undefined ? row.prediction : row.model_prediction)
            var up = prediction === '1' || prediction.toLowerCase() === 'up'
            return '<tr><td>' + (dateKey ? String(row[dateKey]).slice(0, 10) : '—') + '</td>' +
              '<td>' + (closeKey ? row[closeKey] : '—') + '</td>' +
              '<td>—</td>' +
              '<td class="' + (up ? 'is-up' : 'is-down') + '">' + (up ? '↑ 涨' : '↓ 跌') + '</td></tr>'
          }).join('')
        }
        setText('infer-up-ratio', rows.length
          ? Math.round(rows.filter(function (row) { return String(row.model_prediction) === '1' }).length / rows.length * 100) + '%'
          : '—')
        setText('infer-batch', rows.length ? rows.length + ' 行 → 批次' : '—')
      })
    }).catch(function () { /* no inference yet */ })
  }

  function runInferSimulation() {
    var strategy = document.getElementById('vote-strategy').value
    var source = document.getElementById('vote-source').value
    var selected = state.models.filter(function (model) { return state.voteHashes.indexOf(model.hash) >= 0 })
    var status = document.getElementById('infer-status')
    if (selected.length === 0) {
      status.textContent = '没有可用的已提交模型'
      return
    }
    if (backend) {
      status.textContent = '正在调用后端推理…'
      window.FD.api.command('infer', {
        workspace: backendWorkspace,
        table: 'test',
        model_hashes: selected.map(function (model) { return model.hash }),
        voting_strategy: strategy,
      }).then(function (result) {
        state.voteRun = {
          strategy: strategy,
          source: 'table',
          sourceLabel: '交接库测试集',
          hashes: selected.map(function (model) { return model.hash }),
          rows: result.row_count || 0,
          file: 'handoff:test',
        }
        status.textContent = '完成 · ' + (result.row_count || 0) + ' 行 · ' + strategy
        setText('infer-rows', String(result.row_count || '—'))
        setText('infer-latency', result.duration_ms ? Math.round(result.duration_ms / Math.max(1, result.row_count || 1)) + ' ms' : '—')
        document.getElementById('vote-note').textContent = '已运行 ' + strategy + '；结果写入 infer/result/。'
        renderBackendInferenceRows()
      }).catch(function (error) {
        status.textContent = '推理失败：' + backendErrorMessage(error)
      })
      return
    }
    state.voteRun = {
      strategy: strategy,
      source: source,
      sourceLabel: source === 'table' ? '交接库测试集' : '上传文件',
      hashes: selected.map(function (model) { return model.hash }),
      rows: 425,
      file: source === 'file' ? document.getElementById('vote-file').value : 'handoff:test',
    }
    var effective = strategy === 'single' ? 1 : selected.length
    status.textContent = '完成 · ' + state.voteRun.rows + ' 行 · 实际 ' + effective + ' 个模型 · ' + strategy
    document.getElementById('vote-note').textContent =
      state.voteStrategy === 'weighted_average'
        ? '已运行 weighted_average；权重见上方，注意 test 权重泄漏风险。'
        : state.voteStrategy === 'single' && selected.length > 1
          ? '已运行 single；实际只使用第一个模型。'
          : '已运行 ' + strategy + '；结果写入 infer/result/。'
  }

  function renderDecision() {
    var container = document.getElementById('report-decision')
    if (!container) return
    var search = state.lastSearch
    var commit = state.lastCommit
    var run = state.voteRun
    var reportHash = document.getElementById('report-model-hash')
    if (reportHash) {
      var focusHash = commit && commit.hashes.length > 0
        ? commit.hashes[0]
        : search && search.winner
          ? search.winner.hash
          : '6d2f8b41c7a9d0e3f2a8b6c4'
      reportHash.textContent = focusHash
    }
    var rows = [
      ['搜索', search ? search.library + ' / ' + search.algorithm + ' · ' + search.strategy + ' · ' + search.metric : '未运行超参搜索'],
      ['搜索赢家', search && search.winner ? shortHash(search.winner.hash) + ' · ' + formatMetric(search.winner.verify[search.metric]) : '—'],
      ['取优', commit ? commit.label : '尚未提交'],
      ['已提交', committedModels().length + ' 个模型'],
      ['投票', run ? run.strategy + ' · ' + run.hashes.length + ' 个模型 · ' + run.sourceLabel : '尚未运行推理'],
      ['测试输入', run ? run.file : '—'],
    ]
    container.innerHTML = ''
    rows.forEach(function (row) {
      var node = document.createElement('div')
      node.className = 'adv-decision-row'
      node.innerHTML = '<span>' + row[0] + '</span><b>' + row[1] + '</b>'
      container.appendChild(node)
    })
  }



  function drawSpine() {
    if (!spineCtx) return
    var labels = ['工作区', '上传', '预处理', '3D 展示', '训练', '评估', '推理']
    spineCtx.clearRect(0, 0, 760, 190)
    spineCtx.font = '400 9px "JetBrains Mono", Consolas, monospace'
    spineCtx.textAlign = 'left'

    for (var i = 0; i < labels.length; i++) {
      var x = 92 + i * 66
      var y = 142 - i * 15
      var w = 142
      var h = 10
      var skew = 16
      spineCtx.beginPath()
      spineCtx.moveTo(x, y)
      spineCtx.lineTo(x + w, y)
      spineCtx.lineTo(x + w + skew, y - h)
      spineCtx.lineTo(x + skew, y - h)
      spineCtx.closePath()
      spineCtx.fillStyle = i === labels.length - 1 ? 'rgba(244,241,232,.10)' : 'rgba(244,241,232,.035)'
      spineCtx.fill()
      spineCtx.strokeStyle = i === labels.length - 1 ? 'rgba(244,241,232,.46)' : 'rgba(244,241,232,.18)'
      spineCtx.lineWidth = 1
      spineCtx.stroke()

      spineCtx.fillStyle = i === labels.length - 1 ? 'rgba(244,241,232,.86)' : 'rgba(244,241,232,.48)'
      spineCtx.fillText(labels[i], x + 10, y - 2)

      if (i > 0) {
        spineCtx.beginPath()
        spineCtx.moveTo(x - 50, y + 2)
        spineCtx.lineTo(x + 3, y + 2)
        spineCtx.strokeStyle = 'rgba(244,241,232,.12)'
        spineCtx.stroke()
      }
    }

    spineCtx.fillStyle = 'rgba(244,241,232,.26)'
    spineCtx.font = '400 8px "JetBrains Mono", Consolas, monospace'
    spineCtx.fillText('Z →', 680, 166)
  }

  function drawLattice() {
    if (!latticeCtx) return
    var w = 760
    var h = 300
    var cx = 380
    var cy = 224
    var s = 108
    var rx = -0.28
    var ry = 0.66
    var cosY = Math.cos(ry)
    var sinY = Math.sin(ry)
    var cosX = Math.cos(rx)
    var sinX = Math.sin(rx)

    function project(x, y, z) {
      var x1 = x * cosY + z * sinY
      var z1 = -x * sinY + z * cosY
      var y1 = y * cosX - z1 * sinX
      var z2 = y * sinX + z1 * cosX
      var k = 1 / (1 - z2 * 0.18)
      return [cx + x1 * s * k, cy - y1 * s * k]
    }

    function ring(radius, y, count, color, start) {
      var pts = []
      for (var i = 0; i < count; i++) {
        var angle = start + (i / count) * Math.PI * 2
        pts.push(project(Math.cos(angle) * radius, y, Math.sin(angle) * radius))
      }
      latticeCtx.beginPath()
      pts.forEach(function (p, index) {
        if (index === 0) latticeCtx.moveTo(p[0], p[1])
        else latticeCtx.lineTo(p[0], p[1])
      })
      latticeCtx.closePath()
      latticeCtx.strokeStyle = color
      latticeCtx.lineWidth = 1
      latticeCtx.stroke()
      return pts
    }

    var libs = Object.keys(CATALOG)
    var library = document.getElementById('train-library')
    var algorithm = document.getElementById('train-algorithm')
    var seedInput = document.getElementById('train-seed')
    var libraryIndex = Math.max(0, libs.indexOf(library ? library.value : 'mlpack'))
    var algos = Object.keys(CATALOG[libs[libraryIndex]] || {})
    var algorithmIndex = Math.max(0, algos.indexOf(algorithm ? algorithm.value : 'logistic_regression'))
    var seedN = seedInput ? Number(seedInput.value) || 0 : 0
    var seedNodes = [0, 25, 50, 75, 100]
    var seedIndex = seedNodes.reduce(function (best, value, index) {
      return Math.abs(value - seedN) < Math.abs(seedNodes[best] - seedN) ? index : best
    }, 0)
    var pos = {}

    latticeCtx.clearRect(0, 0, w, h)

    // soft floor shadow
    var shadow = project(0, 0, 0)
    latticeCtx.save()
    latticeCtx.translate(shadow[0], shadow[1])
    latticeCtx.scale(1, 0.34)
    var glow = latticeCtx.createRadialGradient(0, 0, 2, 0, 0, 230)
    glow.addColorStop(0, 'rgba(210,185,141,.11)')
    glow.addColorStop(1, 'rgba(210,185,141,0)')
    latticeCtx.fillStyle = glow
    latticeCtx.beginPath()
    latticeCtx.arc(0, 0, 230, 0, Math.PI * 2)
    latticeCtx.fill()
    latticeCtx.restore()

    // tower heights and rings
    var baseRing = ring(2.02, 0, libs.length, 'rgba(244,241,232,.2)', 0.2)
    var algoRing = ring(0.98, 1.65, Math.max(algos.length, 3), 'rgba(244,241,232,.16)', 0.55)
    var seedRing = ring(0.56, 2.9, seedNodes.length, 'rgba(244,241,232,.14)', 0.9)

    // axes through the selected branch
    var baseSelected = baseRing[libraryIndex]
    var algoSelected = algoRing[algorithmIndex % algoRing.length]
    var seedSelected = seedRing[seedIndex % seedRing.length]
    ;[baseSelected, algoSelected, seedSelected].forEach(function (p, index) {
      if (index > 0) {
        var prev = [baseSelected, algoSelected][index - 1]
        latticeCtx.beginPath()
        latticeCtx.moveTo(prev[0], prev[1])
        latticeCtx.lineTo(p[0], p[1])
        latticeCtx.strokeStyle = 'rgba(210,185,141,.5)'
        latticeCtx.lineWidth = 1
        latticeCtx.stroke()
      }
    })

    // pillars down to the base
    ;[algoSelected, seedSelected].forEach(function (p) {
      var foot = project(0, 0, 0)
      latticeCtx.beginPath()
      latticeCtx.setLineDash([2, 5])
      latticeCtx.moveTo(p[0], p[1])
      latticeCtx.lineTo(foot[0], foot[1])
      latticeCtx.strokeStyle = 'rgba(190,196,188,.12)'
      latticeCtx.lineWidth = 1
      latticeCtx.stroke()
      latticeCtx.setLineDash([])
    })

    // library nodes
    libs.forEach(function (name, index) {
      var p = baseRing[index]
      var active = index === libraryIndex
      latticeCtx.beginPath()
      latticeCtx.arc(p[0], p[1], active ? 7 : 3.4, 0, Math.PI * 2)
      latticeCtx.fillStyle = active ? '#d2b98d' : 'rgba(244,241,232,.35)'
      latticeCtx.fill()
      if (active) {
        latticeCtx.beginPath()
        latticeCtx.arc(p[0], p[1], 13, 0, Math.PI * 2)
        latticeCtx.strokeStyle = 'rgba(210,185,141,.4)'
        latticeCtx.stroke()
      }
      latticeCtx.fillStyle = active ? 'rgba(231,225,212,.95)' : 'rgba(185,177,162,.58)'
      latticeCtx.font = (active ? '500 ' : '400 ') + '10px "JetBrains Mono", Consolas, monospace'
      var label = name
      if (label.length > 9) label = label.slice(0, 8) + '…'
      latticeCtx.fillText(label, p[0] + 9, p[1] + 3)
    })

    // algorithm nodes
    algos.forEach(function (name, index) {
      var p = algoRing[index % algoRing.length]
      var active = index === algorithmIndex
      latticeCtx.beginPath()
      latticeCtx.arc(p[0], p[1], active ? 6.2 : 3, 0, Math.PI * 2)
      latticeCtx.fillStyle = active ? '#d2b98d' : 'rgba(244,241,232,.32)'
      latticeCtx.fill()
      if (active) {
        latticeCtx.beginPath()
        latticeCtx.arc(p[0], p[1], 11, 0, Math.PI * 2)
        latticeCtx.strokeStyle = 'rgba(210,185,141,.35)'
        latticeCtx.stroke()
        latticeCtx.fillStyle = 'rgba(231,225,212,.95)'
        latticeCtx.font = '500 10px "JetBrains Mono", Consolas, monospace'
        latticeCtx.fillText(name, p[0] + 9, p[1] + 3)
      }
    })

    // seed nodes, current seed is the active height
    seedNodes.forEach(function (value, index) {
      var p = seedRing[index]
      var active = index === seedIndex
      latticeCtx.beginPath()
      latticeCtx.arc(p[0], p[1], active ? 5.4 : 2.6, 0, Math.PI * 2)
      latticeCtx.fillStyle = active ? '#d2b98d' : 'rgba(244,241,232,.28)'
      latticeCtx.fill()
      latticeCtx.fillStyle = active ? 'rgba(231,225,212,.8)' : 'rgba(185,177,162,.4)'
      latticeCtx.font = '400 8.5px "JetBrains Mono", Consolas, monospace'
      latticeCtx.fillText(String(value), p[0] + 7, p[1] + 3)
    })

    // labels
    latticeCtx.font = '400 10px "JetBrains Mono", Consolas, monospace'
    latticeCtx.fillStyle = 'rgba(185,177,162,.52)'
    latticeCtx.fillText('LIBRARY · 库', 18, 22)
    latticeCtx.fillText('ALGORITHM · 算法', 18, 158)
    latticeCtx.fillText('SEED · 种子', 18, 258)
    latticeCtx.fillStyle = 'rgba(210,185,141,.85)'
    latticeCtx.font = '500 10px "JetBrains Mono", Consolas, monospace'
    latticeCtx.fillText((library ? library.value : 'mlpack') + ' / ' + (algorithm ? algorithm.value : 'logistic_regression') + ' · seed ' + seedN, 18, 286)
  }

  function drawGate(progress) {
    if (!gateCtx) return
    var w = 760
    var h = 180
    var p = Math.max(0, Math.min(1, progress))
    gateCtx.clearRect(0, 0, w, h)

    function frame(cx, size, diamond) {
      gateCtx.beginPath()
      if (diamond) {
        gateCtx.moveTo(cx, 42)
        gateCtx.lineTo(cx + size / 2, 90)
        gateCtx.lineTo(cx, 138)
        gateCtx.lineTo(cx - size / 2, 90)
      } else {
        gateCtx.rect(cx - size / 2, 90 - size / 2, size, size)
      }
      gateCtx.closePath()
      gateCtx.strokeStyle = 'rgba(244,241,232,.3)'
      gateCtx.lineWidth = 1
      gateCtx.stroke()
      gateCtx.beginPath()
      if (diamond) {
        gateCtx.moveTo(cx, 58)
        gateCtx.lineTo(cx + size / 3.2, 90)
        gateCtx.lineTo(cx, 122)
        gateCtx.lineTo(cx - size / 3.2, 90)
      } else {
        gateCtx.rect(cx - size / 3.2, 90 - size / 3.2, size / 1.6, size / 1.6)
      }
      gateCtx.closePath()
      gateCtx.strokeStyle = 'rgba(244,241,232,.12)'
      gateCtx.stroke()
    }

    frame(212, 100, false)
    frame(548, 110, true)

    for (var i = 0; i < 5; i++) {
      var x = 90 + p * 470 + i * 18
      var y = 58 + i * 15
      gateCtx.beginPath()
      gateCtx.rect(x, y, 34, 5)
      gateCtx.fillStyle = 'rgba(244,241,232,' + (0.16 + i * 0.04).toFixed(2) + ')'
      gateCtx.fill()
    }

    gateCtx.fillStyle = 'rgba(244,241,232,.34)'
    gateCtx.font = '400 9px "JetBrains Mono", Consolas, monospace'
    gateCtx.fillText('输入 INPUT', 180, 168)
    gateCtx.fillText('KNOT 门', 510, 168)
    gateCtx.fillStyle = 'rgba(192,138,82,.75)'
    gateCtx.fillText('涨 UP', 690, 168)
  }

  function animateGate() {
    if (!gateCtx || fxOff) return
    if (gateRaf) cancelAnimationFrame(gateRaf)
    if (reduced) {
      drawGate(1)
      return
    }
    var start = performance.now()
    function tick(now) {
      var p = Math.min(1, (now - start) / 1400)
      drawGate(p)
      if (p < 1) gateRaf = requestAnimationFrame(tick)
    }
    gateRaf = requestAnimationFrame(tick)
  }

  function drawEpoch(progress) {
    if (!epochCtx) return
    var w = 520
    var h = 360
    var pct = Math.max(0, Math.min(1, progress))
    var write = Math.max(0, Math.min(1, (pct - 0.65) / 0.35))
    epochCtx.clearRect(0, 0, w, h)
    epochCtx.lineCap = 'round'

    function ring(rx, ry, value, color, width, offset, yOffset) {
      var centerY = 180 + yOffset
      epochCtx.beginPath()
      epochCtx.ellipse(260, centerY, rx, ry, 0, 0, Math.PI * 2)
      epochCtx.strokeStyle = 'rgba(244,241,232,.10)'
      epochCtx.lineWidth = 1
      epochCtx.stroke()

      epochCtx.beginPath()
      epochCtx.ellipse(260, centerY, rx, ry, 0, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * value)
      epochCtx.strokeStyle = color
      epochCtx.lineWidth = width
      epochCtx.stroke()

      if (value > 0.002) {
        var angle = -Math.PI / 2 + Math.PI * 2 * value
        var x = 260 + Math.cos(angle) * rx
        var y = centerY + Math.sin(angle) * ry
        epochCtx.beginPath()
        epochCtx.arc(x, y, 2.2, 0, Math.PI * 2)
        epochCtx.fillStyle = offset
        epochCtx.fill()
      }
    }

    ring(196, 92, 1, 'rgba(244,241,232,.26)', 1, 'rgba(244,241,232,.6)', -22)
    ring(154, 70, pct, 'rgba(244,241,232,.82)', 1.6, 'rgba(244,241,232,.95)', 0)
    ring(112, 48, write, 'rgba(192,138,82,.78)', 1.6, 'rgba(192,138,82,.95)', 24)

    epochCtx.textAlign = 'center'
    epochCtx.fillStyle = 'rgba(244,241,232,.92)'
    epochCtx.font = '400 34px Georgia, "Noto Serif SC", serif'
    epochCtx.fillText(Math.round(pct * 100) + '%', 260, 188)
    epochCtx.fillStyle = 'rgba(244,241,232,.34)'
    epochCtx.font = '400 9px "JetBrains Mono", Consolas, monospace'
    epochCtx.fillText('EPOCH · DATA / TRAIN / WRITE', 260, 208)
  }


  function stepMeta(key) {
    for (var i = 0; i < STEPS.length; i++) {
      if (STEPS[i].key === key) return STEPS[i]
    }
    return STEPS[0]
  }

  function buildRail() {
    stepRail.innerHTML = ''
    for (var i = 1; i <= 9; i++) {
      var dot = document.createElement('span')
      dot.className = 'adv-step-dot'
      dot.dataset.index = String(i)
      stepRail.appendChild(dot)
    }
  }

  function updateChrome(key) {
    var meta = stepMeta(key)
    var screen = screens.find(function (item) {
      return item.dataset.step === key
    })
    var index = screen ? Number(screen.dataset.index) : meta.index
    counter.textContent = String(index).padStart(2, '0') + ' / 09'
    document.getElementById('adv-counter-label').textContent = meta.label
    Array.prototype.forEach.call(stepRail.children, function (dot) {
      var n = Number(dot.dataset.index)
      dot.classList.toggle('is-done', n < index)
      dot.classList.toggle('is-current', n === index)
    })
  }

  var gravity = { bodies: [], raf: 0 }

  function gravityColor(source) {
    if (source === 'single' || source === 'single-search') return '#d2b98d'
    if (source === 'batch') return '#9eb6a8'
    if (source === 'batch-search' || source === 'search') return '#b39d86'
    return '#8f8a7f'
  }

  function gravityShape(model) {
    var hash = String(model.hash || '')
    var sum = 0
    for (var i = 0; i < hash.length; i++) sum += hash.charCodeAt(i)
    return sum % 5
  }

  function drawGravityScene() {
    if (!gravityCtx) return
    var ctx = gravityCtx
    var w = 760
    var h = 500
    var floor = 430
    var left = 70
    var right = 690
    ctx.clearRect(0, 0, w, h)

    // basin
    var basin = ctx.createLinearGradient(0, 300, 0, h)
    basin.addColorStop(0, 'rgba(210,185,141,.04)')
    basin.addColorStop(1, 'rgba(210,185,141,.015)')
    ctx.fillStyle = basin
    ctx.beginPath()
    ctx.moveTo(26, 350)
    ctx.lineTo(734, 350)
    ctx.lineTo(700, floor)
    ctx.lineTo(60, floor)
    ctx.closePath()
    ctx.fill()
    ctx.strokeStyle = 'rgba(190,196,188,.13)'
    ctx.lineWidth = 1
    ctx.stroke()

    // perspective floor grid
    for (var i = 0; i <= 6; i++) {
      var t = i / 6
      var x1 = 26 + t * 708
      var x2 = 60 + t * 640
      ctx.beginPath()
      ctx.moveTo(x1, 350)
      ctx.lineTo(x2, floor)
      ctx.strokeStyle = 'rgba(190,196,188,.08)'
      ctx.stroke()
    }
    for (var j = 1; j <= 4; j++) {
      var y = 350 + (j / 4) * (floor - 350)
      var inset = (y - 350) * 0.085
      ctx.beginPath()
      ctx.moveTo(26 + inset, y)
      ctx.lineTo(734 - inset, y)
      ctx.strokeStyle = 'rgba(190,196,188,.07)'
      ctx.stroke()
    }

    gravity.bodies.slice().sort(function (a, b) { return a.y - b.y }).forEach(function (body) {
      var r = body.r
      ctx.save()
      ctx.translate(body.x, body.y)
      if (body.selected) {
        ctx.save()
        ctx.strokeStyle = 'rgba(210,185,141,.9)'
        ctx.lineWidth = 2
        ctx.beginPath()
        ctx.arc(0, 0, r + 8, 0, Math.PI * 2)
        ctx.stroke()
        ctx.restore()
        ctx.scale(1.13, 1.13)
      }
      ctx.fillStyle = 'rgba(0,0,0,.28)'
      ctx.beginPath()
      ctx.ellipse(0, r * 0.9, r * 0.9, r * 0.28, 0, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = gravityColor(body.source)
      ctx.strokeStyle = 'rgba(231,225,212,.5)'
      ctx.lineWidth = 1
      var shape = body.shape
      if (shape === 0) {
        ctx.beginPath()
        ctx.moveTo(-r * .7, -r * .35)
        ctx.lineTo(0, -r * .78)
        ctx.lineTo(r * .7, -r * .35)
        ctx.lineTo(r * .7, r * .38)
        ctx.lineTo(0, r * .75)
        ctx.lineTo(-r * .7, r * .38)
        ctx.closePath()
        ctx.globalAlpha = .78
        ctx.fill()
        ctx.globalAlpha = 1
        ctx.stroke()
        ctx.beginPath()
        ctx.moveTo(-r * .7, -r * .35)
        ctx.lineTo(0, 0)
        ctx.lineTo(r * .7, -r * .35)
        ctx.lineTo(0, -r * .78)
        ctx.strokeStyle = 'rgba(8,11,13,.55)'
        ctx.stroke()
      } else if (shape === 1) {
        ctx.beginPath()
        ctx.moveTo(0, -r)
        ctx.lineTo(r, r * .65)
        ctx.lineTo(-r, r * .65)
        ctx.closePath()
        ctx.globalAlpha = .82
        ctx.fill()
        ctx.globalAlpha = 1
        ctx.stroke()
        ctx.beginPath()
        ctx.moveTo(0, -r)
        ctx.lineTo(0, r * .2)
        ctx.lineTo(r, r * .65)
        ctx.strokeStyle = 'rgba(8,11,13,.45)'
        ctx.stroke()
      } else if (shape === 2) {
        ctx.beginPath()
        ctx.moveTo(0, -r)
        ctx.lineTo(r * .75, 0)
        ctx.lineTo(0, r * .9)
        ctx.lineTo(-r * .75, 0)
        ctx.closePath()
        ctx.globalAlpha = .76
        ctx.fill()
        ctx.globalAlpha = 1
        ctx.stroke()
        ctx.beginPath()
        ctx.moveTo(0, -r)
        ctx.lineTo(0, r * .9)
        ctx.moveTo(-r * .75, 0)
        ctx.lineTo(r * .75, 0)
        ctx.strokeStyle = 'rgba(8,11,13,.5)'
        ctx.stroke()
      } else if (shape === 3) {
        var sphere = ctx.createRadialGradient(-r * .35, -r * .4, 1, 0, 0, r)
        sphere.addColorStop(0, 'rgba(231,225,212,.9)')
        sphere.addColorStop(.25, gravityColor(body.source))
        sphere.addColorStop(1, 'rgba(8,11,13,.8)')
        ctx.beginPath()
        ctx.arc(0, 0, r, 0, Math.PI * 2)
        ctx.fillStyle = sphere
        ctx.fill()
        ctx.stroke()
      } else {
        ctx.beginPath()
        ctx.ellipse(0, 0, r, r * .58, -0.3, 0, Math.PI * 2)
        ctx.lineWidth = Math.max(4, r * .28)
        ctx.strokeStyle = gravityColor(body.source)
        ctx.stroke()
        ctx.lineWidth = 1
        ctx.strokeStyle = 'rgba(231,225,212,.35)'
        ctx.stroke()
      }
      ctx.restore()
    })

    if (!gravity.bodies.length) {
      ctx.fillStyle = 'rgba(185,177,162,.45)'
      ctx.font = '11px "JetBrains Mono", Consolas, monospace'
      ctx.textAlign = 'center'
      ctx.fillText('还没有模型', 380, 260)
      ctx.textAlign = 'left'
    }
  }

  function buildGravityBodies() {
    var floor = 430
    var left = 70
    var right = 690
    var models = state.models || []
    var presets = models.filter(function (model) { return modelSource(model) === 'preset' })
    var freshModels = models.filter(function (model) { return modelSource(model) !== 'preset' })
    var total = Math.max(models.length, 1)
    var cols = Math.max(1, Math.min(5, Math.ceil(Math.sqrt(total * 1.3))))
    var rows = Math.max(1, Math.ceil(presets.length / cols))
    var cellW = (right - left) / cols
    var cellH = (floor - 70) / rows
    var r = Math.max(26, Math.min(78, Math.min(cellW * 0.44, cellH * 0.44)))
    var presetBodies = presets.map(function (model, index) {
      var shape = gravityShape(model)
      var row = Math.floor(index / cols)
      var col = index % cols
      var rowCount = Math.min(cols, presets.length - row * cols)
      return {
        model: model,
        source: 'preset',
        shape: shape,
        r: r,
        x: 380 + (col - (rowCount - 1) / 2) * cellW,
        y: floor - r - row * (r * 1.86),
        vx: 0,
        vy: 0,
        delay: 0,
        settled: true,
        selected: state.selected.indexOf(model.hash) >= 0,
      }
    })
    var newBodies = freshModels.map(function (model, index) {
      var shape = gravityShape(model)
      return {
        model: model,
        source: modelSource(model),
        shape: shape,
        r: r,
        x: 380 + ((index % 3) - 1) * 34,
        y: -r - 30 - index * (r * 2.2),
        vx: (index % 2 ? 1 : -1) * 0.35,
        vy: 0,
        delay: index * 7,
        settled: false,
        selected: state.selected.indexOf(model.hash) >= 0,
      }
    })
    gravity.bodies = presetBodies.concat(newBodies)
    var count = document.getElementById('gravity-count')
    if (count) count.textContent = models.length + ' 个模型 · ' + freshModels.length + ' 个新落体'
  }

  function syncGravitySelection() {
    if (!gravity.bodies.length) return
    gravity.bodies.forEach(function (body) {
      body.selected = state.selected.indexOf(body.model.hash) >= 0
    })
    drawGravityScene()
  }

  function stepGravity() {
    var floor = 430
    var left = 70
    var right = 690
    var moving = false
    gravity.bodies.forEach(function (body) {
      if (body.delay > 0) { body.delay -= 1; moving = true; return }
      if (body.settled) return
      body.vy += 0.55
      body.x += body.vx
      body.y += body.vy
      if (body.x - body.r < left) { body.x = left + body.r; body.vx = Math.abs(body.vx) * .45 }
      if (body.x + body.r > right) { body.x = right - body.r; body.vx = -Math.abs(body.vx) * .45 }
      if (body.y + body.r > floor) {
        body.y = floor - body.r
        body.vy = -body.vy * .24
        body.vx *= .82
        if (Math.abs(body.vy) < .7) body.settled = true
      }
      if (body.y < -160) body.y = -160
      if (!body.settled) moving = true
    })
    for (var i = 0; i < gravity.bodies.length; i++) {
      for (var j = i + 1; j < gravity.bodies.length; j++) {
        var a = gravity.bodies[i]
        var b = gravity.bodies[j]
        var dx = b.x - a.x
        var dy = b.y - a.y
        var dist = Math.sqrt(dx * dx + dy * dy) || 1
        var min = a.r + b.r
        if (dist < min) {
          var push = (min - dist) / 2
          var nx = dx / dist
          var ny = dy / dist
          a.x -= nx * push
          a.y -= ny * push
          b.x += nx * push
          b.y += ny * push
          if (a.y > floor - a.r - 2) a.y = floor - a.r
          if (b.y > floor - b.r - 2) b.y = floor - b.r
          moving = true
        }
      }
    }
    drawGravityScene()
    if (moving) gravity.raf = window.requestAnimationFrame(stepGravity)
    else gravity.raf = 0
  }

  function initGravity() {
    if (!gravityCtx) return
    if (gravity.raf) window.cancelAnimationFrame(gravity.raf)
    gravity.raf = 0
    buildGravityBodies()
    if (reduced) {
      gravity.bodies.forEach(function (body) {
        body.settled = true
        body.delay = 0
      })
      drawGravityScene()
      return
    }
    gravity.raf = window.requestAnimationFrame(stepGravity)
  }

  function loadBackendReport() {
    if (!backend || !backendWorkspace) return
    var focus = state.models.filter(function (model) { return model.committed })[0] || state.models[0]
    if (focus) {
      setText('report-verify-acc', formatMetric(focus.verify.accuracy))
      setText('report-test-rows', String(focus.test.rows || focus.verify.rows || '—'))
      setText('report-model-hash', focus.hash || '—')
    }
    window.FD.api.showcase(backendWorkspace).then(function (data) {
      var selected = (data.models || []).filter(function (model) { return model.selected })[0]
      var block = selected && selected.metrics ? (selected.metrics.test || selected.metrics.verify) : null
      if (block) {
        setText('report-verify-acc', block.accuracy === null || block.accuracy === undefined ? '—' : formatMetric(block.accuracy))
        setText('report-test-rows', String(block.rows || '—'))
      }
      if (data.splits && data.splits.test) setText('report-test-rows', String(data.splits.test.rows || '—'))
      if (data.selected_model) setText('report-model-hash', data.selected_model)
    }).catch(function () { /* no showcase yet */ })
    window.FD.api.inferences(backendWorkspace).then(function (data) {
      var total = (data.inferences || []).reduce(function (sum, item) { return sum + (item.row_count || 0) }, 0)
      setText('report-infer-rows', total ? total + ' 行' : '—')
      setText('infer-batch', total ? total + ' 行 → 批次' : '—')
    }).catch(function () { /* no inference yet */ })
    window.FD.api.jobs(backendWorkspace).then(function (data) {
      var slowest = null
      ;(data.jobs || []).forEach(function (job) {
        var result = job.result || {}
        var duration = Number(result.duration_ms || job.duration_ms || 0)
        if (duration > 0 && (!slowest || duration > slowest.duration)) {
          slowest = { duration: duration, operation: job.operation || 'job' }
        }
      })
      if (slowest) setText('report-slowest', slowest.operation + ' · ' + (slowest.duration / 1000).toFixed(1) + 's')
    }).catch(function () { /* no jobs yet */ })
  }

  function showStep(key, options) {
    var next = screens.find(function (item) {
      return item.dataset.step === key
    })
    if (!next) return
    if (key === 'progress' && current !== 'progress') {
      resetProgress()
    }
    screens.forEach(function (screen) {
      screen.hidden = screen !== next
      screen.classList.remove('is-switching')
    })
    current = key
    updateChrome(key)
    var logo = document.querySelector('.adv-logo')
    if (logo && !fxOff && !reduced) {
      logo.classList.remove('is-morphing')
      void logo.offsetWidth
      logo.classList.add('is-morphing')
      window.setTimeout(function () {
        logo.classList.remove('is-morphing')
      }, 520)
    }
    if (key === 'infer') {
      renderVotePlan()
      animateGate()
    }
    if (key === 'train') {
      renderTrainParams()
      ensureSpaceRows()
      drawLattice()
    }
    if (key === 'evaluate') {
      renderModelPool()
      setSelectionMode(state.selectionMode)
      window.requestAnimationFrame(initGravity)
    }
    if (key === 'infer') {
      window.requestAnimationFrame(renderBackendInferenceRows)
    }
    if (key === 'report') {
      window.requestAnimationFrame(loadBackendReport)
    }
    if (key === 'report') {
      renderDecision()
      drawSpine()
      if (!fromShowcase && !showcaseTimer) {
        showcaseTimer = window.setTimeout(function () {
          window.location.replace('../showcase/index.html?mode=advanced')
        }, 1600)
        document.addEventListener('click', function () {
          if (showcaseTimer) {
            window.clearTimeout(showcaseTimer)
            showcaseTimer = 0
          }
        }, { once: true })
      }
    }
    void next.offsetWidth
    next.classList.add('is-switching')
    if (options && options.replace !== false) {
      try {
        var url = new URL(window.location.href)
        url.searchParams.set('step', key)
        history.replaceState(null, '', url.pathname + url.search + url.hash)
      } catch (error) {
        /* file:// 下忽略 */
      }
    }
    if (key === 'progress') startTraining()
  }

  var WAIT_TEXTS = ['快了', '程序全速运行中', '放心，没卡死']

  function startWaitHint() {
    var node = document.getElementById('progress-wait')
    if (!node) return
    if (waitTimer) window.clearInterval(waitTimer)
    var index = 0
    node.hidden = false
    node.textContent = WAIT_TEXTS[index]
    waitTimer = window.setInterval(function () {
      index = (index + 1) % WAIT_TEXTS.length
      node.textContent = WAIT_TEXTS[index]
    }, 3000)
  }

  function stopWaitHint() {
    var node = document.getElementById('progress-wait')
    if (waitTimer) window.clearInterval(waitTimer)
    waitTimer = 0
    if (node) node.hidden = true
  }

  function resetProgress() {
    if (trainTimer) window.clearTimeout(trainTimer)
    trainTimer = 0
    stopWaitHint()
    document.getElementById('progress-pct').textContent = '0%'
    document.getElementById('progress-fill').style.width = '0%'
    document.getElementById('progress-stage').textContent = '读取交接库'
    var actions = document.getElementById('progress-actions')
    if (actions) actions.hidden = true
    closeSettlement()
    drawEpoch(0)
    var items = document.querySelectorAll('#train-log li')
    Array.prototype.forEach.call(items, function (item, index) {
      item.classList.toggle('is-active', index === 0)
      item.classList.remove('is-done')
    })
  }

  function setTrainingStage(progress) {
    var pct = Math.min(100, Math.round(progress * 100))
    document.getElementById('progress-pct').textContent = pct + '%'
    document.getElementById('progress-fill').style.width = pct + '%'
    var info = state.lastTrain || trainer()
    var batch = state.settlementModels.length > 1
    var stage = batch
      ? (progress < 0.12 ? '读取交接库' : progress < 0.94 ? '批量训练 / 写入候选模型' : '批量训练完成')
      : (progress < 0.2 ? '读取交接库' : progress < 0.65 ? '训练 ' + info.library + ' / ' + info.algorithm : '写模型与任务记录')
    document.getElementById('progress-stage').textContent = stage
    drawEpoch(progress)
    if (batch) {
      setBatchProgress(progress)
      return
    }
    var items = document.querySelectorAll('#train-log li')
    var active = progress < 0.2 ? 0 : progress < 0.65 ? 1 : 2
    Array.prototype.forEach.call(items, function (item, index) {
      item.classList.toggle('is-active', index === active && progress < 1)
      item.classList.toggle('is-done', index < active || progress >= 1)
    })
  }

  function renderBatchProgress(models) {
    var box = document.getElementById('batch-progress')
    var single = document.querySelector('.adv-progress')
    if (!box) return
    if (!models || models.length <= 1) {
      box.hidden = true
      if (single) single.hidden = false
      return
    }
    if (single) single.hidden = true
    box.hidden = false
    box.innerHTML = models.map(function (model, index) {
      return '<div class="adv-batch-progress__row" data-batch-progress="' + index + '">' +
        '<div class="adv-batch-progress__head"><b>' + model.library + ' / ' + model.algorithm + '</b><span data-batch-pct="' + index + '">0%</span></div>' +
        '<div class="adv-batch-progress__bar"><span class="adv-batch-progress__fill"></span></div>' +
      '</div>'
    }).join('')
  }

  function setBatchProgress(progress) {
    var models = state.settlementModels
    var count = models.length
    var cursor = Math.min(count - 1, Math.floor(progress * count))
    for (var i = 0; i < count; i++) {
      var row = document.querySelector('[data-batch-progress="' + i + '"]')
      if (!row) continue
      var fill = row.querySelector('.adv-batch-progress__fill')
      var pctNode = row.querySelector('[data-batch-pct]')
      var local = progress * count - i
      var value = local >= 1 ? 100 : local <= 0 ? 0 : Math.round(local * 100)
      if (fill) fill.style.width = value + '%'
      if (pctNode) pctNode.textContent = value + '%'
      row.classList.toggle('is-done', value >= 100)
      row.classList.toggle('is-current', i === cursor && value < 100)
    }
  }

  function settlementModelMarkup(model) {
    var seal = '<div class="adv-seal" aria-hidden="true">' +
      '<img class="adv-seal__half is-left" src="../showcase-3d/assets/knot-mark.png" alt="" />' +
      '<img class="adv-seal__half is-right" src="../showcase-3d/assets/knot-mark.png" alt="" />' +
      '<span class="adv-seal__ring"></span>' +
    '</div>'
    return '<article class="settlement-card">' +
      '<div class="settlement-card__head"><b>' + shortHash(model.hash) + '</b><span>' + sourceLabel(model) + '</span></div>' +
      '<div class="settlement-card__algo">' + model.library + ' / ' + model.algorithm + '</div>' +
      '<div class="settlement-card__body">' +
        '<div class="settlement-card__seal">' + seal + '</div>' +
        '<div class="settlement-card__metrics">' +
          '<div class="settlement-card__metric"><b>' + formatMetric(model.verify.accuracy) + '</b><span>verify acc</span></div>' +
          '<div class="settlement-card__metric"><b>' + formatMetric(model.verify.balanced_accuracy) + '</b><span>verify balanced</span></div>' +
          '<div class="settlement-card__metric"><b>' + formatMetric(model.test.accuracy) + '</b><span>test acc</span></div>' +
          '<div class="settlement-card__metric"><b>' + (model.source === 'batch-search' ? 'WINNER' : model.source === 'single-search' ? 'WINNER' : 'READY') + '</b><span>result</span></div>' +
        '</div>' +
      '</div>' +
    '</article>'
  }

  function showSettlement() {
    var backlog = document.getElementById('settlement-backdrop')
    var results = document.getElementById('settlement-results')
    if (!backlog || !results) return
    var models = state.settlementModels.length ? state.settlementModels : [{ hash: '6d2f8b41c7a9d0e3f2a8b6c4', library: 'mlpack', algorithm: 'logistic_regression', source: 'single', verify: { accuracy: 0.562, balanced_accuracy: 0.548 }, test: { accuracy: 0.557 } }]
    results.innerHTML = models.map(settlementModelMarkup).join('')
    var actions = document.getElementById('progress-actions')
    if (actions) actions.hidden = true
    backlog.hidden = false
    window.requestAnimationFrame(function () {
      results.querySelectorAll('.adv-seal').forEach(function (seal) { seal.classList.add('is-sealing') })
    })
  }

  function closeSettlement() {
    var backdrop = document.getElementById('settlement-backdrop')
    if (!backdrop || backdrop.hidden) return
    backdrop.hidden = true
    var actions = document.getElementById('progress-actions')
    if (actions) actions.hidden = false
  }

  function startTraining() {
    resetProgress()
    var info = Object.assign({ hash: '6d2f8b41c7a9d0e3f2a8b6c4' }, state.lastTrain || trainer())
    var models = state.settlementModels
    var log = document.getElementById('train-log')
    if (log) log.hidden = models.length > 1
    document.getElementById('progress-library').textContent = info.library
    document.getElementById('progress-algorithm').textContent = info.algorithm
    document.getElementById('train-log-model').textContent = '训练 ' + info.library + ' / ' + info.algorithm
    renderBatchProgress(models)
    var started = performance.now()
    var duration = reduced ? 300 : (models.length > 1 ? 2600 + models.length * 650 : 3600)
    var pending = backend && state.backendPromise ? state.backendPromise : null
    if (pending) pending.catch(function () { /* handled below */ })
    var cap = pending ? 0.99 : 1
    var waiting = false

    function finish(progress) {
      setTrainingStage(progress)
      stopWaitHint()
      trainTimer = window.setTimeout(function () {
        showSettlement()
      }, reduced ? 120 : 420)
    }

    function waitForBackend() {
      if (waiting) return
      waiting = true
      setTrainingStage(0.99)
      startWaitHint()
      var waitPromise = pending
      state.backendPromise = null
      waitPromise.then(function () {
        if (state.settlementModels.length) {
          finish(1)
        } else {
          var stage = document.getElementById('progress-stage')
          if (stage) stage.textContent = '后端没有返回新模型'
          finish(1)
        }
      }).catch(function (error) {
        stopWaitHint()
        var stage = document.getElementById('progress-stage')
        if (stage) stage.textContent = '训练失败：' + backendErrorMessage(error)
        showStep('train')
      })
    }

    function tick(now) {
      var progress = Math.min(cap, (now - started) / duration)
      setTrainingStage(progress)
      if (progress < cap) {
        requestAnimationFrame(tick)
      } else if (pending) {
        waitForBackend()
      } else {
        trainTimer = window.setTimeout(function () {
          finish(1)
        }, reduced ? 120 : 420)
      }
    }
    requestAnimationFrame(tick)
  }

  function setTrainPane(pane) {
    document.querySelectorAll('#train-pane-tabs [data-train-pane]').forEach(function (button) {
      var active = button.dataset.trainPane === pane
      button.classList.toggle('is-active', active)
      button.setAttribute('aria-selected', active ? 'true' : 'false')
    })
    document.querySelectorAll('.adv-pane[data-train-pane]').forEach(function (node) {
      var active = node.dataset.trainPane === pane
      node.classList.toggle('is-active', active)
      node.hidden = !active
    })
  }

  function setSearchPane(pane) {
    document.querySelectorAll('#search-pane-tabs [data-search-pane]').forEach(function (button) {
      var active = button.dataset.searchPane === pane
      button.classList.toggle('is-active', active)
      button.setAttribute('aria-selected', active ? 'true' : 'false')
    })
    document.querySelectorAll('.adv-pane[data-search-pane]').forEach(function (node) {
      var active = node.dataset.searchPane === pane
      node.classList.toggle('is-active', active)
      node.hidden = !active
    })
  }

  function renderBatchOptions() {
    var wrap = document.getElementById('batch-options')
    if (!wrap) return
    wrap.innerHTML = ''
    BATCH_OPTIONS.forEach(function (item, index) {
      var label = document.createElement('label')
      label.className = 'adv-batch-item'
      label.innerHTML =
        '<input class="adv-check" type="checkbox" data-batch-index="' + index + '" checked />' +
        '<b>' + item.library + '</b><span>/ ' + item.algorithm + '</span>'
      label.querySelector('input').addEventListener('change', updateBatchSummary)
      wrap.appendChild(label)
    })
    renderBatchMoreOptions()
    updateBatchSummary()
  }

  function renderBatchMoreOptions() {
    var wrap = document.getElementById('batch-more-options')
    if (!wrap) return
    var defaultKeys = {}
    BATCH_OPTIONS.forEach(function (item) {
      defaultKeys[item.library + '/' + item.algorithm] = true
    })
    var extras = BATCH_ALL_OPTIONS.filter(function (item) {
      return !defaultKeys[item.library + '/' + item.algorithm]
    })
    wrap.innerHTML = ''
    extras.forEach(function (item, index) {
      var label = document.createElement('label')
      label.className = 'adv-batch-item'
      label.innerHTML =
        '<input class="adv-check" type="checkbox" data-batch-extra-index="' + index + '"' +
        ' /><b>' + item.library + '</b><span>/ ' + item.algorithm + '</span>'
      label.querySelector('input').addEventListener('change', updateBatchSummary)
      wrap.appendChild(label)
    })
    var toggle = document.getElementById('batch-more-toggle')
    if (toggle) {
      toggle.hidden = extras.length === 0
      toggle.textContent = (wrap.hidden ? '更多算法 +' + extras.length : '收起算法')
      toggle.setAttribute('aria-expanded', String(!wrap.hidden))
    }
  }

  function batchSelection() {
    var picked = []
    document.querySelectorAll('#batch-options [data-batch-index]').forEach(function (checkbox) {
      if (checkbox.checked) picked.push(BATCH_OPTIONS[Number(checkbox.dataset.batchIndex)])
    })
    var defaultKeys = {}
    BATCH_OPTIONS.forEach(function (item) {
      defaultKeys[item.library + '/' + item.algorithm] = true
    })
    var extras = BATCH_ALL_OPTIONS.filter(function (item) {
      return !defaultKeys[item.library + '/' + item.algorithm]
    })
    document.querySelectorAll('#batch-more-options [data-batch-extra-index]').forEach(function (checkbox) {
      if (checkbox.checked) picked.push(extras[Number(checkbox.dataset.batchExtraIndex)])
    })
    return picked.filter(Boolean)
  }

  function updateBatchSummary() {
    var picked = batchSelection()
    var summary = document.getElementById('train-summary-label')
    if (summary && state.trainMode === 'batch') {
      summary.textContent = '批量训练 · ' + picked.length + ' 个算法'
    }
    var status = document.getElementById('batch-status')
    if (status) status.textContent = picked.length ? '将生成 ' + picked.length + ' 个候选模型' : '至少选择一个算法'
  }

  function newSearchConfig() {
    return {
      strategy: 'random',
      metric: 'balanced_accuracy',
      trials: 8,
      seed: 0,
      threads: 0,
      trainTable: 'train',
      verifyTable: 'verify',
      rows: {},
    }
  }

  function searchKey(item) {
    return item.library + '/' + item.algorithm
  }

  function searchItemLabel(item) {
    return item.library + ' / ' + item.algorithm
  }

  function searchConfigFor(item) {
    var key = searchKey(item)
    if (!state.searchConfigs[key]) state.searchConfigs[key] = newSearchConfig()
    return state.searchConfigs[key]
  }

  function defaultSearchRow(param) {
    if (param.type === 'string' || param.type === 'boolean' || param.type === 'json') {
      return { mode: 'fixed', values: scalarText(param) }
    }
    var base = Number(param.default)
    if (!isFinite(base)) base = param.min !== null ? Number(param.min) : 0
    if (param.type === 'integer') {
      var low = Math.max(1, Math.round(base * 0.7))
      return { mode: 'list', values: [low, Math.round(base || 1), Math.round(base * 1.3) || 1].join(', ') }
    }
    if (base === 0) return { mode: 'list', values: '0, 0.01, 0.1' }
    return { mode: 'list', values: [Number((base * 0.8).toFixed(4)), base, Number((base * 1.2).toFixed(4))].join(', ') }
  }

  function searchRowFor(config, param) {
    if (!config.rows[param.name]) config.rows[param.name] = defaultSearchRow(param)
    return config.rows[param.name]
  }

  function searchRowSpace(param, row) {
    if (param.type === 'json') return undefined
    if (row.mode === 'fixed') {
      if (String(row.values).trim() === '') return undefined
      return parseScalar(param.type, row.values)
    }
    if (row.mode === 'list') {
      var values = String(row.values || '').split(',').map(function (part) {
        return part.trim()
      }).filter(Boolean).map(function (part) {
        return parseScalar(param.type, part)
      })
      return values.length ? values : undefined
    }
    var parts = String(row.values || '').split(',').map(function (part) { return Number(part.trim()) })
    if (!parts.length || !isFinite(parts[0]) || !isFinite(parts[1]) || !isFinite(parts[2])) return undefined
    return { type: param.type === 'integer' ? 'integer' : 'number', min: parts[0], max: parts[1], count: Math.max(1, Math.round(parts[2])) }
  }

  function searchSpaceFor(item, config) {
    var entry = catalogEntry(item.library, item.algorithm)
    var space = {}
    if (!entry) return space
    entry.params.forEach(function (param) {
      var value = searchRowSpace(param, searchRowFor(config, param))
      if (value !== undefined) space[param.name] = value
    })
    return space
  }

  function searchAlgorithms() {
    var items = state.trainMode === 'batch' ? batchSelection() : [trainer()]
    return items.filter(function (item) { return catalogEntry(item.library, item.algorithm) })
  }

  function simulateSearch(item, config, source, seedOffset) {
    var score = 0.548 + (Number(seedOffset || 0) % 5) * 0.006
    var hash = modelHash((Number(config.seed) || 0) + Number(seedOffset || 0) * 17 + 9, source)
    return {
      hash: hash,
      library: item.library,
      algorithm: item.algorithm,
      search_id: 'search-' + (Number(config.seed) || 0),
      is_best: true,
      committed: false,
      source: source,
      params: searchSpaceFor(item, config),
      verify: {
        accuracy: score + 0.01,
        balanced_accuracy: score,
        f1_macro: score - 0.006,
        precision_macro: score + 0.002,
        recall_macro: score - 0.006,
      },
      test: { accuracy: score + 0.002 },
    }
  }

  function startSingleSearch() {
    var item = trainer()
    if (!catalogEntry(item.library, item.algorithm)) return
    var config = searchConfigFor(item)
    if (backend) {
      state.lastTrain = {
        library: 'search',
        algorithm: '1 algorithm · ' + (Number(config.trials) || 8) + ' trials',
        params: {},
        seed: Number(config.seed) || 0,
      }
      state.settlementModels = []
      state.backendPromise = backendTrainingRequest('hyper-search', {
        workspace: backendWorkspace,
        library: item.library,
        algorithm: item.algorithm,
        strategy: config.strategy || 'random',
        trials: Number(config.trials) || 8,
        metric: config.metric || 'balanced_accuracy',
        seed: Number(config.seed) || 0,
      })
      showStep('progress')
      return
    }
    var model = simulateSearch(item, config, 'single-search', 1)
    if (!state.models.some(function (existing) { return existing.hash === model.hash })) state.models.push(model)
    state.settlementModels = state.models.filter(function (existing) { return existing.hash === model.hash })
    state.lastTrain = {
      library: 'search',
      algorithm: '1 algorithm · ' + (Number(config.trials) || 8) + ' trials',
      params: model.params,
      seed: Number(config.seed) || 0,
      hash: model.hash,
    }
    showStep('progress')
  }

  function startBatchSearch(picked) {
    if (backend) {
      var chain = Promise.resolve()
      var results = []
      picked.forEach(function (item) {
        var config = searchConfigFor(item)
        chain = chain.then(function () {
          return window.FD.api.command('hyper-search', {
            workspace: backendWorkspace,
            library: item.library,
            algorithm: item.algorithm,
            strategy: config.strategy || 'random',
            trials: Number(config.trials) || 8,
            metric: config.metric || 'balanced_accuracy',
            seed: Number(config.seed) || 0,
          }).then(function (result) { results.push(result) })
        })
      })
      state.backendPromise = chain.then(function () {
        return loadBackendModels().then(function () {
          var hashes = []
          results.forEach(function (result) {
            if (result && result.model && result.model.hash) hashes.push(result.model.hash)
          })
          state.settlementModels = state.models.filter(function (model) { return hashes.indexOf(model.hash) >= 0 })
        })
      })
      state.lastBatch = {
        count: picked.length,
        algorithms: picked.map(searchItemLabel),
        search: true,
        models: [],
      }
      state.lastTrain = {
        library: 'search',
        algorithm: picked.length + ' algorithms · search',
        params: {},
        seed: 0,
      }
      state.settlementModels = picked.map(function (item) {
        return { library: item.library, algorithm: item.algorithm, hash: 'pending-search-' + item.library + '-' + item.algorithm, source: 'batch-search', verify: {}, test: {} }
      })
      return true
    }
    var created = []
    picked.forEach(function (item, index) {
      var config = searchConfigFor(item)
      var model = simulateSearch(item, config, 'batch-search', index + 1)
      if (state.models.some(function (existing) { return existing.hash === model.hash })) return
      state.models.push(model)
      created.push(model)
    })
    if (!created.length) return false
    state.settlementModels = created
    state.lastBatch = {
      count: created.length,
      algorithms: picked.map(searchItemLabel),
      search: true,
      models: created,
    }
    state.lastTrain = {
      library: 'search',
      algorithm: created.length + ' algorithms · search',
      params: {},
      seed: 0,
      hash: 'batch-search-' + created.length,
    }
    return true
  }

  function renderSearchDebug() {
    var tabs = document.getElementById('search-debug-tabs')
    var body = document.getElementById('search-debug-body')
    if (!tabs || !body) return
    var items = state.searchAlgorithms || []
    tabs.innerHTML = ''
    body.innerHTML = ''
    if (!items.length) {
      body.innerHTML = '<p class="adv-faint">先在批量训练里选择至少一个算法。</p>'
      return
    }
    if (!items.some(function (item) { return searchKey(item) === state.searchActiveKey })) {
      state.searchActiveKey = searchKey(items[0])
    }
    items.forEach(function (item) {
      var key = searchKey(item)
      var button = document.createElement('button')
      button.type = 'button'
      button.textContent = searchItemLabel(item)
      button.className = key === state.searchActiveKey ? 'is-active' : ''
      button.addEventListener('click', function () {
        state.searchActiveKey = key
        renderSearchDebug()
      })
      tabs.appendChild(button)
    })
    var active = items.filter(function (item) { return searchKey(item) === state.searchActiveKey })[0] || items[0]
    var config = searchConfigFor(active)
    var entry = catalogEntry(active.library, active.algorithm)
    body.innerHTML =
      '<div class="sd-grid">' +
        '<div class="sd-field"><label>策略 strategy</label><select data-sd="strategy">' +
          ['random', 'grid', 'annealing', 'annealing-multi', 'perpetual-csa'].map(function (value) {
            return '<option value="' + value + '"' + (config.strategy === value ? ' selected' : '') + '>' + value + '</option>'
          }).join('') + '</select></div>' +
        '<div class="sd-field"><label>指标 metric</label><select data-sd="metric">' +
          ['balanced_accuracy', 'accuracy', 'f1_macro', 'precision_macro', 'recall_macro'].map(function (value) {
            return '<option value="' + value + '"' + (config.metric === value ? ' selected' : '') + '>' + value + '</option>'
          }).join('') + '</select></div>' +
        '<div class="sd-field"><label>trial 数 trials</label><input type="number" min="1" data-sd="trials" value="' + config.trials + '"></div>' +
        '<div class="sd-field"><label>种子 seed</label><input type="number" min="0" data-sd="seed" value="' + config.seed + '"></div>' +
        '<div class="sd-field"><label>线程 threads</label><input type="number" min="0" data-sd="threads" value="' + config.threads + '"></div>' +
        '<div class="sd-field"><label>训练表 train-table</label><input data-sd="trainTable" value="' + config.trainTable + '"></div>' +
        '<div class="sd-field"><label>验证表 verify-table</label><input data-sd="verifyTable" value="' + config.verifyTable + '"></div>' +
      '</div>' +
      '<div class="sd-space"><div class="sd-space__title">搜索空间 / SPACE · ' + searchItemLabel(active) + '</div>' +
        (entry && entry.params.length ? entry.params.map(function (param) {
          var row = searchRowFor(config, param)
          return '<div class="sd-param"><b>' + param.name + '</b>' +
            '<select data-row-mode="' + param.name + '">' +
              ['fixed', 'list', 'range'].map(function (mode) {
                return '<option value="' + mode + '"' + (row.mode === mode ? ' selected' : '') + '>' + mode + '</option>'
              }).join('') +
            '</select><input data-row-values="' + param.name + '" value="' + String(row.values).replace(/"/g, '&quot;') + '"></div>'
        }).join('') : '<p class="adv-faint">这个算法没有可搜索参数。</p>') +
      '</div>'
    body.querySelectorAll('[data-sd]').forEach(function (input) {
      input.addEventListener('change', function () {
        var key = input.dataset.sd
        config[key] = input.type === 'number' ? Number(input.value) : input.value
      })
      input.addEventListener('input', function () {
        var key = input.dataset.sd
        config[key] = input.type === 'number' ? Number(input.value) : input.value
      })
    })
    body.querySelectorAll('[data-row-mode]').forEach(function (select) {
      select.addEventListener('change', function () {
        searchRowFor(config, entry.params.filter(function (param) { return param.name === select.dataset.rowMode })[0]).mode = select.value
      })
    })
    body.querySelectorAll('[data-row-values]').forEach(function (input) {
      input.addEventListener('input', function () {
        searchRowFor(config, entry.params.filter(function (param) { return param.name === input.dataset.rowValues })[0]).values = input.value
      })
    })
  }

  function openSearchDebug() {
    state.searchAlgorithms = searchAlgorithms()
    var backdrop = document.getElementById('search-debug-backdrop')
    if (!backdrop) return
    if (!state.searchAlgorithms.length) return
    state.searchActiveKey = searchKey(state.searchAlgorithms[0])
    renderSearchDebug()
    backdrop.hidden = false
  }

  function closeSearchDebug() {
    var backdrop = document.getElementById('search-debug-backdrop')
    if (backdrop) backdrop.hidden = true
  }

  function startBatchTraining() {
    var picked = batchSelection()
    var status = document.getElementById('batch-status')
    if (!picked.length) {
      if (status) status.textContent = '至少选择一个算法'
      return
    }
    var seed = parseInt(document.getElementById('batch-seed').value, 10) || 0
    if (backend && !state.searchEnabled) {
      var algorithms = picked.map(function (entry) {
        return { library: entry.library, algorithm: entry.algorithm, params: autotuneParamsFor(entry.library, entry.algorithm) || {} }
      })
      state.lastBatch = {
        count: algorithms.length,
        algorithms: picked.map(function (entry) { return entry.library + ' / ' + entry.algorithm }),
        models: [],
      }
      state.lastTrain = {
        library: 'batch',
        algorithm: algorithms.length + ' algorithms',
        params: { algorithms: state.lastBatch.algorithms },
        seed: seed,
      }
      state.settlementModels = picked.map(function (entry) {
        return { library: entry.library, algorithm: entry.algorithm, hash: 'pending-' + entry.library + '-' + entry.algorithm, source: 'batch', verify: {}, test: {} }
      })
      state.backendPromise = backendTrainingRequest('train', {
        workspace: backendWorkspace,
        algorithms: algorithms,
        seed: seed,
      })
      if (status) status.textContent = '提交批量训练…'
      showStep('progress')
      return
    }
    if (state.searchEnabled) {
      if (startBatchSearch(picked)) {
        if (status) status.textContent = '已生成 ' + picked.length + ' 个搜索赢家，进入训练流程'
        showStep('progress')
      } else {
        if (status) status.textContent = '搜索赢家已存在，没有新增候选'
      }
      return
    }
    var created = []
    picked.forEach(function (entry, index) {
      var hash = modelHash(seed + index * 13 + 5, 'batch')
      if (state.models.some(function (model) { return model.hash === hash })) return
      var score = 0.535 + (index % 4) * 0.008
      var model = {
        hash: hash,
        library: entry.library,
        algorithm: entry.algorithm,
        search_id: null,
        is_best: false,
        committed: false,
        source: 'batch',
        params: { seed: seed + index },
        verify: {
          accuracy: score + 0.012,
          balanced_accuracy: score,
          f1_macro: score - 0.006,
          precision_macro: score + 0.002,
          recall_macro: score - 0.006,
        },
        test: { accuracy: score + 0.003 },
      }
      state.models.push(model)
      created.push(model)
    })
    if (!created.length) {
      if (status) status.textContent = '这些参数已经训练过，没有新增候选'
      return
    }
    state.lastBatch = {
      count: created.length,
      algorithms: picked.map(function (entry) { return entry.library + ' / ' + entry.algorithm }),
      models: created,
    }
    state.settlementModels = created
    state.lastTrain = {
      library: 'batch',
      algorithm: created.length + ' algorithms',
      params: { algorithms: state.lastBatch.algorithms },
      seed: seed,
      hash: 'batch-' + created.length,
    }
    if (status) status.textContent = '已生成 ' + created.length + ' 个候选模型，进入训练流程'
    showStep('progress')
  }

  function setTrainMode(mode) {
    closeSearchDebug()
    state.trainMode = mode === 'batch' ? 'batch' : 'single'
    document.querySelectorAll('#train-mode [data-train-mode]').forEach(function (button) {
      var active = button.dataset.trainMode === state.trainMode
      button.classList.toggle('is-active', active)
      button.setAttribute('aria-selected', active ? 'true' : 'false')
    })
    var panel = document.getElementById('train-search')
    var dataCard = document.getElementById('train-data-card')
    var start = document.getElementById('start-training')
    var batchTab = document.querySelector('#train-pane-tabs [data-train-pane="batch"]')
    if (panel) panel.hidden = true
    if (dataCard) dataCard.hidden = false
    if (start) {
      start.hidden = false
      start.innerHTML = state.trainMode === 'batch'
        ? '开始批量训练 <span class="en">BATCH</span> →'
        : '开始训练 <span class="en">TRAIN</span> →'
    }
    if (batchTab) batchTab.hidden = state.trainMode !== 'batch'
    if (state.trainMode === 'batch') {
      renderBatchOptions()
      setTrainPane('batch')
    } else if (document.querySelector('.adv-pane[data-train-pane].is-active[data-train-pane="search"], .adv-pane[data-train-pane].is-active[data-train-pane="batch"]')) {
      setTrainPane('base')
    }
    var center = document.getElementById('train-center-label')
    if (center) center.textContent = state.trainMode === 'batch' ? '批量训练' : '单次训练'
    var summary = document.getElementById('train-summary-label')
    if (summary) {
      if (state.trainMode === 'batch') {
        updateBatchSummary()
      } else {
        var current = trainer()
        summary.textContent = '单次训练 · ' + current.library + ' / ' + current.algorithm
      }
    }
    drawLattice()
  }

  function refreshWorkspaceOptions(selected) {
    if (!backend) return Promise.resolve()
    var select = document.getElementById('workspace-existing')
    var button = document.getElementById('switch-workspace')
    if (!select) return Promise.resolve()
    return window.FD.api.workspaces().then(function (data) {
      var list = data.workspaces || []
      select.innerHTML = list.map(function (item) {
        return '<option value="' + String(item.name).replace(/"/g, '&quot;') + '">' +
          String(item.name) + (item.description ? ' · ' + item.description : '') + '</option>'
      }).join('')
      if (!list.length) {
        select.innerHTML = '<option value="">暂无已有工作区</option>'
        select.disabled = true
        if (button) button.disabled = true
        return
      }
      select.disabled = false
      var target = selected || backendWorkspace || list[0].name
      var exists = list.some(function (item) { return item.name === target })
      select.value = exists ? target : list[0].name
      if (button) button.disabled = false
    }).catch(function (error) {
      if (select) select.innerHTML = '<option value="">读取工作区失败</option>'
      if (button) button.disabled = true
      setText('switch-status', '读取工作区失败：' + backendErrorMessage(error))
    })
  }

  function switchWorkspace(name) {
    if (!backend || !name) return
    var select = document.getElementById('workspace-existing')
    var status = document.getElementById('switch-status')
    var item = null
    if (status) status.textContent = '正在切换工作区…'
    window.FD.api.workspaces().then(function (data) {
      item = (data.workspaces || []).filter(function (entry) { return entry.name === name })[0] || null
      backendWorkspace = name
      window.FD.setWorkspace(name, item ? item.description || '' : '')
      state.models = []
      state.allModels = []
      state.voteHashes = []
      state.selected = []
      state.settlementModels = []
      state.handoffColumns = []
      state.handoffJob = ''
      state.modelBatchFilter = ''
      var picker = document.getElementById('old-model-picker')
      if (picker) picker.hidden = true
      setText('old-model-status', '')
      var input = document.getElementById('workspace-name')
      if (input) input.value = name
      var cubeName = document.getElementById('cube-workspace-name')
      if (cubeName) cubeName.textContent = name
      document.getElementById('enter-flow').hidden = false
      renderModelPool()
      renderVotePlan()
      renderDecision()
      return loadBackendCatalog()
        .then(function () { return loadBackendWorkspaceSummary() })
        .then(function () { return loadBackendModels() })
        .then(function () {
          setBackendStatus('后端已连接 · ' + name)
          if (status) status.textContent = '已切换到工作区 ' + name
        })
    }).catch(function (error) {
      setBackendStatus('切换失败：' + backendErrorMessage(error))
      if (status) status.textContent = '切换失败：' + backendErrorMessage(error)
    })
  }

  function bind() {
    document.getElementById('use-old-models').addEventListener('click', function () {
      var picker = document.getElementById('old-model-picker')
      if (!picker) return
      picker.hidden = !picker.hidden
      if (!picker.hidden) renderOldModelPicker()
    })
    document.getElementById('apply-old-model-batch').addEventListener('click', function () {
      var select = document.getElementById('old-model-batch')
      if (!select) return
      setOldModelBatch(select.value)
    })
    document.getElementById('reset-old-model-batch').addEventListener('click', function () {
      setOldModelBatch('')
    })
    document.getElementById('create-workspace').addEventListener('click', function () {
      var input = document.getElementById('workspace-name')
      var desc = document.getElementById('workspace-desc')
      var name = (input.value || '').trim() || 'csi300'
      if (!/^[A-Za-z0-9_-]+$/.test(name)) {
        document.getElementById('workspace-status').textContent = '名称只允许 A-Z a-z 0-9 _ -'
        return
      }
      input.value = name
      try {
        sessionStorage.setItem('fd.workspace', JSON.stringify({ name: name, description: desc.value }))
      } catch (error) {
        /* ignore */
      }
      function reveal() {
        document.getElementById('workspace-status').textContent = '已创建工作区 ' + name
        document.getElementById('enter-flow').hidden = false
        document.getElementById('enter-flow').focus()
        var cube = document.getElementById('workspace-cube')
        var cubeName = document.getElementById('cube-workspace-name')
        if (cubeName) cubeName.textContent = name
        if (cube) cube.classList.add('is-created')
      }
      if (!backend) {
        reveal()
        return
      }
      setBackendStatus('正在创建工作区…')
      window.FD.ensureWorkspace(name, desc.value).then(function () {
        backendWorkspace = name
        window.FD.setWorkspace(name, desc.value)
        return Promise.all([loadBackendCatalog(), loadBackendModels()])
      }).then(function () {
        reveal()
        setBackendStatus('后端已连接 · ' + name)
        refreshWorkspaceOptions(name)
      }).catch(function (error) {
        setBackendStatus('创建失败：' + backendErrorMessage(error))
      })
    })

    document.getElementById('switch-workspace').addEventListener('click', function () {
      var select = document.getElementById('workspace-existing')
      if (!select || !select.value) return
      switchWorkspace(select.value)
    })
    document.getElementById('workspace-existing').addEventListener('change', function () {
      document.getElementById('switch-workspace').disabled = !this.value
    })

    var enter = document.getElementById('enter-flow')
    enter.addEventListener('click', function () {
      try {
        var raw = sessionStorage.getItem('fd.workspace')
        if (!raw) sessionStorage.setItem('fd.workspace', JSON.stringify({ name: 'csi300' }))
      } catch (error) {
        /* ignore */
      }
    })

    document.getElementById('start-training').addEventListener('click', function () {
      if (state.trainMode === 'batch') {
        startBatchTraining()
        return
      }
      if (state.searchEnabled) {
        startSingleSearch()
        return
      }
      var selected = trainer()
      var seed = parseInt(document.getElementById('train-seed').value, 10) || 0
      if (backend) {
        state.lastTrain = {
          library: selected.library,
          algorithm: selected.algorithm,
          params: readTrainParams(),
          seed: seed,
        }
        state.settlementModels = []
        state.backendPromise = backendTrainingRequest('train', {
          workspace: backendWorkspace,
          library: selected.library,
          algorithm: selected.algorithm,
          params: readTrainParams(),
          seed: seed,
        })
        showStep('progress')
        return
      }
      var hash = selected.library === 'mlpack' && selected.algorithm === 'logistic_regression'
        ? '6d2f8b41c7a9d0e3f2a8b6c4'
        : modelHash(seed + 3, 'single')
      state.lastTrain = {
        library: selected.library,
        algorithm: selected.algorithm,
        params: readTrainParams(),
        seed: seed,
        hash: hash,
      }
      if (!state.models.some(function (model) { return model.hash === hash })) {
        state.models.push({
          hash: hash,
          library: selected.library,
          algorithm: selected.algorithm,
          search_id: null,
          is_best: false,
          committed: false,
          source: 'single',
          params: state.lastTrain.params,
          verify: { accuracy: 0.562, balanced_accuracy: 0.548, f1_macro: 0.541, precision_macro: 0.552, recall_macro: 0.548 },
          test: { accuracy: 0.557 },
        })
      }
      state.settlementModels = state.models.filter(function (model) { return model.hash === hash })
      showStep('progress')
    })

    var batchRun = document.getElementById('batch-run')
    if (batchRun) batchRun.addEventListener('click', startBatchTraining)

    var batchMore = document.getElementById('batch-more-toggle')
    var batchMoreOptions = document.getElementById('batch-more-options')
    if (batchMore && batchMoreOptions) {
      batchMore.addEventListener('click', function () {
        batchMoreOptions.hidden = !batchMoreOptions.hidden
        batchMore.textContent = batchMoreOptions.hidden
          ? '更多算法 +' + batchMoreOptions.querySelectorAll('[data-batch-extra-index]').length
          : '收起算法'
        batchMore.setAttribute('aria-expanded', String(!batchMoreOptions.hidden))
      })
    }

    var searchToggle = document.getElementById('search-enabled')
    var searchDebug = document.getElementById('search-debug')
    if (searchToggle) {
      searchToggle.addEventListener('change', function () {
        state.searchEnabled = this.checked
        if (searchDebug) searchDebug.hidden = !this.checked
        if (!this.checked) closeSearchDebug()
      })
    }
    if (searchDebug) searchDebug.addEventListener('click', openSearchDebug)
    var searchBackdrop = document.getElementById('search-debug-backdrop')
    var searchClose = document.getElementById('search-debug-close')
    var searchDone = document.getElementById('search-debug-done')
    if (searchClose) searchClose.addEventListener('click', closeSearchDebug)
    if (searchDone) searchDone.addEventListener('click', closeSearchDebug)
    if (searchBackdrop) {
      searchBackdrop.addEventListener('click', function (event) {
        if (event.target === searchBackdrop) closeSearchDebug()
      })
    }

    var settlementBackdrop = document.getElementById('settlement-backdrop')
    var settlementClose = document.getElementById('settlement-close')
    if (settlementClose) settlementClose.addEventListener('click', closeSettlement)
    if (settlementBackdrop) {
      settlementBackdrop.addEventListener('click', function (event) {
        if (event.target === settlementBackdrop) closeSettlement()
      })
    }

    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') closeSearchDebug()
      if (settlementBackdrop && !settlementBackdrop.hidden) closeSettlement()
    })

    var trainModeBar = document.getElementById('train-mode')
    if (trainModeBar) {
      trainModeBar.addEventListener('click', function (event) {
        var button = event.target.closest ? event.target.closest('[data-train-mode]') : null
        if (button) setTrainMode(button.dataset.trainMode)
      })
    }

    document.querySelectorAll('#train-pane-tabs [data-train-pane]').forEach(function (button) {
      button.addEventListener('click', function () {
        if (button.dataset.trainPane === 'search' && state.trainMode !== 'search') return
        if (button.dataset.trainPane === 'batch' && state.trainMode !== 'batch') return
        setTrainPane(button.dataset.trainPane)
      })
    })

    var paramPrev = document.getElementById('param-prev')
    var paramNext = document.getElementById('param-next')
    if (paramPrev) {
      paramPrev.addEventListener('click', function () {
        captureTrainParamValues()
        state.paramPage = Math.max(0, state.paramPage - 1)
        renderTrainParams()
      })
    }
    if (paramNext) {
      paramNext.addEventListener('click', function () {
        captureTrainParamValues()
        state.paramPage += 1
        renderTrainParams()
      })
    }

    var axisPrev = document.getElementById('axis-prev')
    var axisNext = document.getElementById('axis-next')
    if (axisPrev) {
      axisPrev.addEventListener('click', function () {
        state.axisPage = Math.max(0, state.axisPage - 1)
        renderSpaceRows()
      })
    }
    if (axisNext) {
      axisNext.addEventListener('click', function () {
        state.axisPage += 1
        renderSpaceRows()
      })
    }

    document.querySelectorAll('#search-pane-tabs [data-search-pane]').forEach(function (button) {
      button.addEventListener('click', function () {
        setSearchPane(button.dataset.searchPane)
      })
    })

    document.getElementById('train-library').addEventListener('change', function () {
      renderAlgorithmSelect(null)
      var current = trainer()
      var summary = document.getElementById('train-summary-label')
      if (summary) summary.textContent = (state.trainMode === 'search' ? '超参搜索' : '单次训练') + ' · ' + current.library + ' / ' + current.algorithm
      drawLattice()
    })
    document.getElementById('train-algorithm').addEventListener('change', function () {
      renderTrainParams()
      ensureSpaceRows()
      var current = trainer()
      var summary = document.getElementById('train-summary-label')
      if (summary) summary.textContent = (state.trainMode === 'search' ? '超参搜索' : '单次训练') + ' · ' + current.library + ' / ' + current.algorithm
      drawLattice()
    })
    ;['train-seed'].forEach(function (id) {
      var field = document.getElementById(id)
      if (field) field.addEventListener('input', drawLattice)
      if (field) field.addEventListener('change', drawLattice)
    })

    document.getElementById('search-strategy').addEventListener('change', function () {
      renderStrategyParams()
    })
    ;['search-max-trials', 'search-seed', 'search-threads', 'search-train-table', 'search-verify-table'].forEach(function (id) {
      var field = document.getElementById(id)
      if (field) field.addEventListener('input', updateSearchPreview)
    })
    document.getElementById('run-search').addEventListener('click', runSearch)
    document.getElementById('use-search-best').addEventListener('click', function () {
      if (state.lastSearch && state.lastSearch.winner) {
        state.selected = [state.lastSearch.winner.hash]
        state.selectionMode = 'manual'
      }
      showStep('evaluate')
    })

    document.querySelectorAll('#select-mode [data-select-mode]').forEach(function (button) {
      button.addEventListener('click', function () {
        setSelectionMode(button.dataset.selectMode)
      })
    })
    document.getElementById('select-filter').addEventListener('input', updateSelectHint)
    document.getElementById('select-top-n').addEventListener('input', function () {
      state.topN = Math.max(1, parseInt(this.value, 10) || 1)
      updateSelectHint()
    })
    document.getElementById('select-top-metric').addEventListener('change', function () {
      state.topMetric = this.value
      updateSelectHint()
    })

    document.getElementById('commit-model').addEventListener('click', commitSelectedModels)

    document.getElementById('vote-strategy').addEventListener('change', updateVoteSummary)
    document.getElementById('vote-source').addEventListener('change', function () {
      document.getElementById('vote-file-field').hidden = this.value !== 'file'
    })
    document.getElementById('run-infer').addEventListener('click', runInferSimulation)

    document.querySelectorAll('[data-next]').forEach(function (button) {
      button.addEventListener('click', function () {
        showStep(button.dataset.next)
      })
    })
    document.querySelectorAll('[data-prev]').forEach(function (button) {
      button.addEventListener('click', function () {
        showStep(button.dataset.prev)
      })
    })

    document.getElementById('restart-flow').addEventListener('click', function () {
      showStep('workspace')
    })

    document.getElementById('adv-bg').addEventListener('error', function () {
      this.style.display = 'none'
    })
  }

  function init() {
    buildRail()
    renderAlgorithmSelect('logistic_regression')
    bind()
    setTrainMode('single')
    renderModelPool()
    renderVotePlan()
    renderDecision()
    drawEpoch(0)
    drawLattice()
    drawGate(0)
    drawSpine()

    try {
      var snapshot = sessionStorage.getItem('fd.knot.chart')
      if (snapshot) document.getElementById('adv-bg').src = snapshot
    } catch (error) {
      /* ignore */
    }

    try {
      if (sessionStorage.getItem('fd.workspace')) {
        document.getElementById('enter-flow').hidden = false
        document.getElementById('workspace-status').textContent = '后端工作区已就绪'
      }
    } catch (error) {
      /* ignore */
    }

    if (backend) {
      backendWorkspace = window.FD.workspaceName()
      state.models = []
      state.voteHashes = []
      renderModelPool()
      renderVotePlan()
      renderDecision()
      setBackendStatus(backendWorkspace ? '连接后端 · ' + backendWorkspace : '未选择工作区')
      var input = document.getElementById('workspace-name')
      if (input && backendWorkspace) input.value = backendWorkspace
      if (backendWorkspace) {
        window.FD.api.workspace(backendWorkspace).then(function () {
          return Promise.all([loadBackendCatalog(), loadBackendModels()])
        }).then(function () {
          window.setTimeout(loadBackendWorkspaceSummary, 300)
          setBackendStatus('后端已连接 · ' + backendWorkspace)
          document.getElementById('enter-flow').hidden = false
          var cubeName = document.getElementById('cube-workspace-name')
          if (cubeName) cubeName.textContent = backendWorkspace
        }).catch(function (error) {
          setBackendStatus('后端连接失败：' + backendErrorMessage(error))
        })
      } else {
        window.FD.api.workspaces().then(function (data) {
          var list = data.workspaces || []
          if (!list.length) {
            setBackendStatus('后端已连接 · 尚未创建工作区')
            return
          }
          var chosen = list.filter(function (item) { return item.is_default })[0] || list[0]
          backendWorkspace = chosen.name
          window.FD.setWorkspace(backendWorkspace, chosen.description || '')
          var inputNode = document.getElementById('workspace-name')
          if (inputNode) inputNode.value = backendWorkspace
          var cubeName = document.getElementById('cube-workspace-name')
          if (cubeName) cubeName.textContent = backendWorkspace
          document.getElementById('enter-flow').hidden = false
          return Promise.all([loadBackendCatalog(), loadBackendModels()]).then(function () {
            window.setTimeout(loadBackendWorkspaceSummary, 300)
            setBackendStatus('后端已连接 · ' + backendWorkspace + ' · ' + list.length + ' 个工作区')
          })
        }).catch(function (error) {
          setBackendStatus('后端连接失败：' + backendErrorMessage(error))
        })
      }
    }

    if (backend) refreshWorkspaceOptions(backendWorkspace)

    var query = new URLSearchParams(window.location.search)
    if (query.get('from') === 'knot') {
      var panel = document.querySelector('.adv-screen[data-step="workspace"] .adv-panel')
      if (panel) {
        panel.classList.add('is-entering')
        window.setTimeout(function () {
          panel.classList.remove('is-entering')
        }, 1000)
      }
    }

    var requested = query.get('step')
    var allowed = STEPS.some(function (step) {
      return step.key === requested
    })
    showStep(allowed ? requested : 'workspace', { replace: false })
  }

  init()
})()
