/* Additive V3 controls for the static workbench.
 * The existing 9-step pages and animations stay untouched; this panel only
 * exposes the options the Python host grew in FakePurity.
 */
;(function () {
  'use strict'
  if (!window.FD || !window.FD.api) return

  var TABS = [
    ['data', '数据'],
    ['preprocess', '预处理'],
    ['train', '训练'],
    ['search', '搜索'],
    ['commit', '提交'],
    ['infer', '推理'],
    ['settings', '设置'],
  ]
  var state = {
    tab: 'data',
    workspace: '',
    trainCatalog: null,
    preprocessCatalog: null,
    preChain: [],
    preset: 'best',
    jobs: [],
    output: '',
  }
  var root = null
  var body = null
  var status = null

  function $(id) { return document.getElementById(id) }
  function esc(value) {
    return String(value === undefined || value === null ? '' : value)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
  }
  function workspace() {
    state.workspace = window.FD.workspaceName() || state.workspace || 'default'
    return state.workspace
  }
  function setStatus(text, kind) {
    if (!status) return
    status.textContent = text || ''
    status.className = 'v3-status' + (kind ? ' is-' + kind : '')
  }
  function fail(error) {
    setStatus(window.FD.errorText ? window.FD.errorText(error) : String(error), 'error')
  }
  function ok(text) { setStatus(text || '完成', 'ok') }
  function command(name, args) {
    return window.FD.api.command(name, args).then(function (result) {
      var text = result && result.text ? result.text : JSON.stringify(result, null, 2).slice(0, 3000)
      state.output = text
      ok(text)
      return result
    }).catch(function (error) { fail(error); throw error })
  }
  function field(label, id, value, extra) {
    return '<label class="v3-field' + (extra || '') + '"><span>' + label + '</span>' +
      '<input id="' + id + '" value="' + esc(value) + '" /></label>'
  }
  function select(label, id, options, value, extra) {
    return '<label class="v3-field' + (extra || '') + '"><span>' + label + '</span><select id="' + id + '">' +
      options.map(function (item) {
        var v = Array.isArray(item) ? item[0] : item
        var t = Array.isArray(item) ? item[1] : item
        return '<option value="' + esc(v) + '"' + (String(v) === String(value) ? ' selected' : '') + '>' + esc(t) + '</option>'
      }).join('') + '</select></label>'
  }
  function textarea(label, id, value, extra) {
    return '<label class="v3-field ' + (extra || 'v3-field--full') + '"><span>' + label + '</span>' +
      '<textarea id="' + id + '">' + esc(value) + '</textarea></label>'
  }
  function json(id) {
    var node = $(id)
    if (!node || !node.value.trim()) return undefined
    return JSON.parse(node.value)
  }
  function val(id, fallback) {
    var node = $(id)
    return node ? node.value : (fallback === undefined ? '' : fallback)
  }
  function num(id, fallback) {
    var value = Number(val(id, fallback))
    return Number.isFinite(value) ? value : fallback
  }
  function bool(id) { return !!(val(id) === 'true') }

  function open(tab) {
    if (tab) state.tab = tab
    workspace()
    if (root) { root.hidden = false; render(); return }
    root = document.createElement('div')
    root.className = 'search-debug-backdrop'
    root.id = 'v3-backdrop'
    root.innerHTML =
      '<section class="search-debug v3-panel" role="dialog" aria-modal="true" aria-label="V3 高级选项">' +
        '<header class="search-debug__head"><div><div class="adv-kicker">V3 · ADVANCED OPTIONS</div>' +
        '<h2>高级选项 <span class="en">BACKEND</span></h2>' +
        '<p class="v3-note">现有 9 步页面与动画不变；这里补齐新后端的可调选项。</p></div>' +
        '<button class="search-debug__close" id="v3-close" type="button" aria-label="关闭">×</button></header>' +
        '<div class="v3-tabs" id="v3-tabs"></div>' +
        '<div class="v3-preset-row"><span>预设 PRESET</span>' +
          '<button type="button" data-v3-preset="best">最佳</button>' +
          '<button type="button" data-v3-preset="default">默认</button>' +
        '</div>' +
        '<div class="v3-body" id="v3-body"></div>' +
        '<div class="v3-status" id="v3-status"></div>' +
        '<footer class="search-debug__foot"><span class="v3-note" id="v3-workspace"></span>' +
        '<button class="adv-button" id="v3-done" type="button">关闭</button></footer>' +
      '</section>'
    document.body.appendChild(root)
    body = $('v3-body')
    status = $('v3-status')
    $('v3-close').addEventListener('click', close)
    $('v3-done').addEventListener('click', close)
    root.addEventListener('click', function (event) { if (event.target === root) close() })
    $('v3-tabs').addEventListener('click', function (event) {
      var button = event.target.closest('[data-v3-tab]')
      if (!button) return
      state.tab = button.dataset.v3Tab
      render()
    })
    root.addEventListener('click', function (event) {
      var preset = event.target.closest('[data-v3-preset]')
      if (!preset) return
      state.preset = preset.dataset.v3Preset
      render()
      setStatus(state.preset === 'best' ? '已应用最佳预设' : '已应用默认预设', 'ok')
    })
    body.addEventListener('click', onClick)
    render()
  }
  function close() { if (root) root.hidden = true }

  function render() {
    if (!root) return
    $('v3-workspace').textContent = '工作区 · ' + workspace()
    $('v3-tabs').innerHTML = TABS.map(function (tab) {
      return '<button type="button" data-v3-tab="' + tab[0] + '" class="' + (state.tab === tab[0] ? 'is-active' : '') + '">' + tab[1] + '</button>'
    }).join('')
    root.querySelectorAll('[data-v3-preset]').forEach(function (button) {
      button.classList.toggle('is-active', button.dataset.v3Preset === state.preset)
    })
    if (state.tab === 'data') renderData()
    else if (state.tab === 'preprocess') renderPreprocess()
    else if (state.tab === 'train') renderTrain()
    else if (state.tab === 'search') renderSearch()
    else if (state.tab === 'commit') renderCommit()
    else if (state.tab === 'infer') renderInfer()
    else renderSettings()
  }

  function renderData() {
    body.innerHTML = '<div class="v3-section"><div class="v3-section__title">当前工作区文件</div>' +
      '<div id="v3-file-list" class="v3-note">读取中…</div></div>' +
      '<div class="v3-section"><div class="v3-section__title">上传数据文件</div>' +
      '<input id="v3-upload-file" type="file" accept=".csv,.tsv,.tab,.txt,.json,.jsonl,.ndjson,.parquet" />' +
      '<div class="v3-actions"><button class="adv-button adv-button--primary" data-v3-action="upload" type="button">上传</button>' +
      '<span class="v3-note">CSV / TSV / JSON / JSONL / NDJSON / Parquet</span></div></div>' +
      '<div class="v3-section"><div class="v3-section__title">预览</div><div id="v3-preview" class="v3-pre">选择文件后查看列与示例值。</div></div>'
    window.FD.api.inventory(workspace()).then(function (data) {
      var files = (data.directories && data.directories.data && data.directories.data.files) || []
      files = files.filter(function (file) { return !file.bookkeeping })
      $('v3-file-list').innerHTML = files.length ? files.map(function (file) {
        var name = file.name.replace(/^data\//, '')
        return '<div class="v3-file-row"><b>' + esc(name) + '</b><span>' + file.bytes + ' B</span>' +
          '<span class="v3-file-actions"><button class="adv-text-button" data-v3-preview="' + esc(name) + '" type="button">预览</button>' +
          '<button class="adv-text-button" data-v3-delete="' + esc(name) + '" type="button">删除</button></span></div>'
      }).join('') : '<span class="v3-note">还没有数据集</span>'
    }).catch(fail)
  }

  function renderPreprocess() {
    body.innerHTML =
      '<div class="v3-section"><div class="v3-section__title">数据与切分</div><div class="v3-grid">' +
        field('源文件 source', 'v3-pre-source', '') +
        field('source_table（SQLite）', 'v3-pre-source-table', '') +
        field('标签 label', 'v3-pre-label', 'next_day_up') +
        select('切分方式', 'v3-pre-by', [['column', '按列取值'], ['random', '按比例随机'], ['stratified', '分层'], ['time', '时间序列'], ['group', '按组']], 'column') +
        field('切分列 column', 'v3-pre-column', '') +
        textarea('assign JSON', 'v3-pre-assign', '') +
        field('train', 'v3-pre-train', '0.7') +
        field('verify', 'v3-pre-verify', '0.15') +
        field('test', 'v3-pre-test', '0.15') +
        field('seed', 'v3-pre-seed', '0') +
        select('未知值', 'v3-pre-unknown', [['error', 'error'], ['unknown', 'unknown'], ['ignore', 'ignore'], ['other', 'other']], 'error') +
        field('unknown_value', 'v3-pre-unknown-value', '-1') +
      '</div></div>' +
      '<div class="v3-section"><div class="v3-section__title">schema</div>' +
        textarea('schema JSON', 'v3-pre-schema', '') +
      '</div>' +
      '<div class="v3-section"><div class="v3-section__title">显式流程 steps（留空则按切分生成）</div>' +
        textarea('steps JSON', 'v3-pre-steps', '') +
        '<div class="v3-note">示例：[{"type":"sort","params":{"by":["date"]}}, {"type":"split","params":{"split":{"by":"column","column":"part","assign":{"train":"train","verify":"verify","test":"test"}}}}]</div>' +
      '</div>' +
      '<div class="v3-section"><div class="v3-section__title">步骤链（全部 61 个内置步骤）</div>' +
        '<div class="v3-grid"><label class="v3-field v3-field--wide"><span>步骤 type / name</span><select id="v3-pre-step-type"></select></label>' +
        textarea('参数 params JSON', 'v3-pre-step-params', '{}') + '</div>' +
        '<div class="v3-actions"><button class="adv-button" data-v3-action="pre-add-step" type="button">添加步骤</button></div>' +
        '<div id="v3-pre-chain" class="v3-pre">尚未添加步骤</div>' +
      '</div>' +
      '<div class="v3-section"><div class="v3-grid">' +
        field('ignored（逗号）', 'v3-pre-ignored', '') +
        field('ids（逗号）', 'v3-pre-ids', '') +
        field('max_rows', 'v3-pre-maxrows', '0') +
        field('delimiter', 'v3-pre-delimiter', '') +
        field('null_token', 'v3-pre-null', '') +
        select('kind', 'v3-pre-kind', [['', '自动'], ['numeric', 'numeric'], ['category', 'category'], ['boolean', 'boolean'], ['datetime', 'datetime'], ['text', 'text']], '') +
      '</div></div>' +
      '<div class="v3-actions">' +
        '<button class="adv-button adv-button--primary" data-v3-action="preprocess-run" type="button">执行预处理</button>' +
        '<button class="adv-button" data-v3-action="preprocess-plan" type="button">生成计划</button>' +
        '<button class="adv-button" data-v3-action="preprocess-auto" type="button">自动预处理</button>' +
        '<button class="adv-button" data-v3-action="preprocess-catalog" type="button">查看步骤目录</button>' +
      '</div><div id="v3-pre-result" class="v3-pre" style="margin-top:8px">尚未运行</div>'
    loadStepCatalog()
    renderPreChain()
    applyPreprocessDefaults()
  }

  function autotuneDefaults() {
    if (state.preset === 'default') return window.FD_DEFAULT_PRESET || null
    return window.FD_AUTOTUNE_DEFAULTS || null
  }
  function applyPreprocessDefaults() {
    var d = autotuneDefaults()
    if (!d) return
    var split = d.split || {}
    if ($('v3-pre-by')) $('v3-pre-by').value = split.by || 'column'
    if ($('v3-pre-column')) $('v3-pre-column').value = split.column || 'split'
    if ($('v3-pre-train')) $('v3-pre-train').value = split.train === undefined ? 0.7 : split.train
    if ($('v3-pre-verify')) $('v3-pre-verify').value = split.verify === undefined ? 0.15 : split.verify
    if ($('v3-pre-test')) $('v3-pre-test').value = split.test === undefined ? 0.15 : split.test
    if ($('v3-pre-seed')) $('v3-pre-seed').value = d.seed === undefined ? 0 : d.seed
    if ($('v3-pre-label')) $('v3-pre-label').value = 'next_day_up'
    if ($('v3-pre-assign')) $('v3-pre-assign').value = JSON.stringify({ train: 'train', valid: 'verify', test: 'test' })
  }
  function applyTrainDefaults() {
    var d = autotuneDefaults()
    if (!d) return
    if ($('v3-train-seed')) $('v3-train-seed').value = d.seed === undefined ? 0 : d.seed
    if ($('v3-train-library')) $('v3-train-library').value = 'sklearn'
    if ($('v3-train-algorithm')) $('v3-train-algorithm').value = 'logistic_regression'
    var entry = (d.algorithms || {})['sklearn/logistic_regression']
    if (entry && $('v3-train-params')) $('v3-train-params').value = JSON.stringify(entry.params || {}, null, 2)
    if ($('v3-train-algorithms')) {
      $('v3-train-algorithms').value = JSON.stringify(Object.keys(d.algorithms || {}).map(function (key) {
        var parts = key.split('/')
        return { library: parts[0], algorithm: parts[1], params: (d.algorithms[key] || {}).params || {} }
      }), null, 2)
    }
    var library = $('v3-train-library')
    var algorithm = $('v3-train-algorithm')
    if (library && algorithm && $('v3-train-params')) {
      var sync = function () {
        var key = library.value + '/' + algorithm.value
        var found = (d.algorithms || {})[key]
        if (found) $('v3-train-params').value = JSON.stringify(found.params || {}, null, 2)
      }
      library.addEventListener('change', sync)
      algorithm.addEventListener('change', sync)
    }
  }

  function loadStepCatalog() {
    if (state.preprocessCatalog) { fillStepSelect(); return }
    window.FD.api.command('preprocess', { workspace: workspace(), action: 'catalog' }).then(function (data) {
      state.preprocessCatalog = data
      fillStepSelect()
    }).catch(function () {})
  }
  function fillStepSelect() {
    var selectNode = $('v3-pre-step-type')
    if (!selectNode || !state.preprocessCatalog) return
    selectNode.innerHTML = (state.preprocessCatalog.steps || []).map(function (step) {
      return '<option value="' + esc(step.type + ':' + step.name) + '">' + esc(step.category + ' / ' + step.name + ' — ' + step.title) + '</option>'
    }).join('')
  }
  function renderPreChain() {
    var box = $('v3-pre-chain')
    if (!box) return
    box.innerHTML = state.preChain.length ? state.preChain.map(function (step, index) {
      return '<div class="v3-file-row"><b>' + esc(step.type + (step.op ? '/' + step.op : '') + (step.name ? '/' + step.name : '')) + '</b>' +
        '<span class="v3-file-actions"><button class="adv-text-button" data-v3-remove-step="' + index + '" type="button">移除</button></span></div>'
    }).join('') : '尚未添加步骤'
  }

  function renderTrain() {
    body.innerHTML =
      '<div class="v3-section"><div class="v3-section__title">训练参数</div><div class="v3-grid">' +
        select('library', 'v3-train-library', [['sklearn', 'sklearn'], ['lightgbm', 'lightgbm'], ['xgboost', 'xgboost'], ['torch', 'torch']], 'sklearn') +
        field('algorithm', 'v3-train-algorithm', 'logistic_regression') +
        field('seed', 'v3-train-seed', '0') +
        field('threads', 'v3-train-threads', '0') +
        select('device', 'v3-train-device', [['auto', 'auto'], ['cpu', 'cpu'], ['cuda', 'cuda']], 'auto') +
        field('params JSON', 'v3-train-params', '{}', 'v3-field--wide') +
      '</div></div>' +
      '<div class="v3-section"><div class="v3-section__title">批量 algorithms</div>' +
        textarea('algorithms JSON', 'v3-train-algorithms', '') +
        '<div class="v3-note">示例：[{"library":"sklearn","algorithm":"logistic_regression","params":{}}]</div>' +
      '</div>' +
      '<div class="v3-actions"><button class="adv-button adv-button--primary" data-v3-action="train-run" type="button">开始训练</button>' +
        '<button class="adv-button" data-v3-action="train-catalog" type="button">算法目录</button>' +
        '<button class="adv-button" data-v3-action="train-stop" type="button">停止最近训练</button></div>' +
      '<div id="v3-train-result" class="v3-pre" style="margin-top:8px">尚未运行</div>'
    applyTrainDefaults()
  }

  function renderSearch() {
    body.innerHTML =
      '<div class="v3-section"><div class="v3-section__title">搜索参数</div><div class="v3-grid">' +
        select('library', 'v3-search-library', [['sklearn', 'sklearn'], ['lightgbm', 'lightgbm'], ['xgboost', 'xgboost'], ['torch', 'torch']], 'sklearn') +
        field('algorithm', 'v3-search-algorithm', 'logistic_regression') +
        select('strategy', 'v3-search-strategy', [['random', 'random'], ['grid', 'grid'], ['bayesian', 'bayesian'], ['annealing', 'annealing'], ['annealing-multi', 'annealing-multi'], ['perpetual-csa', 'perpetual-csa'], ['quantum-annealing', 'quantum-annealing']], 'random') +
        field('trials', 'v3-search-trials', '8') +
        field('metric', 'v3-search-metric', 'balanced_accuracy') +
        field('time_limit_seconds', 'v3-search-time', '0') +
        field('seed', 'v3-search-seed', '0') +
        field('threads', 'v3-search-threads', '0') +
        select('device', 'v3-search-device', [['auto', 'auto'], ['cpu', 'cpu'], ['cuda', 'cuda']], 'auto') +
      '</div></div>' +
      '<div class="v3-section"><div class="v3-section__title">高级空间</div><div class="v3-grid">' +
        textarea('space JSON', 'v3-search-space', '') +
        textarea('options JSON', 'v3-search-options', '') +
      '</div></div>' +
      '<div class="v3-actions"><button class="adv-button adv-button--primary" data-v3-action="search-run" type="button">开始搜索</button>' +
        '<button class="adv-button" data-v3-action="search-stop" type="button">停止最近搜索</button></div>' +
      '<div id="v3-search-result" class="v3-pre" style="margin-top:8px">尚未运行</div>'
  }

  function renderCommit() {
    body.innerHTML =
      '<div class="v3-section"><div class="v3-section__title">提交模式</div><div class="v3-grid">' +
        select('mode', 'v3-commit-mode', [['hashes', '手动 hashes'], ['best', '每个算法最佳'], ['all', '全部'], ['filter', '表达式筛选'], ['uncommit', '撤回提交']], 'hashes') +
        field('model_hashes（逗号）', 'v3-commit-hashes', '', 'v3-field--wide') +
        field('filter_expression', 'v3-commit-filter', '', 'v3-field--wide') +
      '</div></div>' +
      '<div class="v3-actions"><button class="adv-button adv-button--primary" data-v3-action="commit-run" type="button">执行提交</button></div>' +
      '<div id="v3-commit-result" class="v3-pre" style="margin-top:8px">尚未运行</div>'
  }

  function renderInfer() {
    body.innerHTML =
      '<div class="v3-section"><div class="v3-section__title">输入与模型</div><div class="v3-grid">' +
        select('来源', 'v3-infer-source', [['table', '交接库切分'], ['file', '数据文件']], 'table') +
        select('table', 'v3-infer-table', [['train', 'train'], ['verify', 'verify'], ['test', 'test']], 'test') +
        field('input_file', 'v3-infer-file', '', 'v3-field--wide') +
        select('voting_strategy', 'v3-infer-strategy', [['single', 'single'], ['majority', 'majority'], ['weighted_average', 'weighted_average']], 'majority') +
        field('model_hashes（逗号）', 'v3-infer-hashes', '') +
      '</div></div>' +
      '<div class="v3-section"><div class="v3-section__title">权重与重训</div><div class="v3-grid">' +
        textarea('weights JSON', 'v3-infer-weights', '') +
        select('teacher_forcing', 'v3-infer-teacher', [['true', 'true'], ['false', 'false']], 'true') +
        field('retrain_every_days', 'v3-infer-retrain', '0') +
        select('retrain_include_train', 'v3-infer-include-train', [['true', 'true'], ['false', 'false']], 'true') +
        select('retrain_include_verify', 'v3-infer-include-verify', [['true', 'true'], ['false', 'false']], 'true') +
      '</div></div>' +
      '<div class="v3-actions"><button class="adv-button adv-button--primary" data-v3-action="infer-run" type="button">运行推理</button>' +
        '<button class="adv-button" data-v3-action="infer-stop" type="button">停止最近推理</button></div>' +
      '<div id="v3-infer-result" class="v3-pre" style="margin-top:8px">尚未运行</div>'
  }

  function renderSettings() {
    body.innerHTML =
      '<div class="v3-section"><div class="v3-section__title">工作区设置</div>' +
        textarea('settings JSON', 'v3-settings-json', '{}') +
        '<div class="v3-actions"><button class="adv-button" data-v3-action="settings-load" type="button">读取</button>' +
        '<button class="adv-button adv-button--primary" data-v3-action="settings-save" type="button">保存</button></div></div>' +
      '<div class="v3-section"><div class="v3-section__title">后端能力</div><div id="v3-capabilities" class="v3-pre">读取中…</div></div>'
    window.FD.api.capabilities().then(function (data) {
      $('v3-capabilities').textContent = JSON.stringify(data, null, 2)
    }).catch(function () { if ($('v3-capabilities')) $('v3-capabilities').textContent = '读取失败' })
    window.FD.api.settings(workspace()).then(function (data) {
      if ($('v3-settings-json')) $('v3-settings-json').value = JSON.stringify(data.settings || {}, null, 2)
    }).catch(function () {})
  }

  function listArg(id) {
    return val(id).split(',').map(function (item) { return item.trim() }).filter(Boolean)
  }

  function show(selector, result) {
    var node = $(selector)
    if (!node) return
    node.textContent = result && result.text ? result.text : JSON.stringify(result, null, 2).slice(0, 6000)
  }

  function buildSplit() {
    var by = val('v3-pre-by')
    var split = { by: by, train: num('v3-pre-train', 0.7), verify: num('v3-pre-verify', 0.15), test: num('v3-pre-test', 0.15), seed: num('v3-pre-seed', 0) }
    if (by === 'column') {
      split.column = val('v3-pre-column') || val('v3-pre-source').replace(/\.[^.]+$/, '')
      if (!split.column) split.column = 'part'
      try {
        var assign = json('v3-pre-assign')
        if (assign) split.assign = assign
      } catch (error) { /* reported by the command */ }
    }
    return split
  }
  function preprocessArgs(action) {
    var args = {
      workspace: workspace(),
      action: action,
      source: val('v3-pre-source'),
      label: val('v3-pre-label'),
      seed: num('v3-pre-seed', 0),
    }
    if (val('v3-pre-source-table')) args.source_table = val('v3-pre-source-table')
    var steps = json('v3-pre-steps')
    if (state.preChain.length) args.steps = state.preChain.map(function (step) { return Object.assign({}, step) })
    else if (steps && steps.length) args.steps = steps
    else if (action === 'run') args.steps = [{ type: 'split', params: { split: buildSplit() } }]
    if (val('v3-pre-ignored')) args.ignored = listArg('v3-pre-ignored')
    if (val('v3-pre-ids')) args.ids = listArg('v3-pre-ids')
    args.on_unknown = val('v3-pre-unknown') || 'error'
    args.unknown_value = num('v3-pre-unknown-value', -1)
    try { var schema = json('v3-pre-schema'); if (schema) args.schema = schema } catch (error) { throw error }
    if (val('v3-pre-maxrows')) args.max_rows = num('v3-pre-maxrows', 0)
    if (val('v3-pre-delimiter')) args.delimiter = val('v3-pre-delimiter')
    if (val('v3-pre-null')) args.null_token = val('v3-pre-null')
    if (val('v3-pre-kind')) args.kind = val('v3-pre-kind')
    return args
  }

  function onClick(event) {
    var button = event.target.closest('[data-v3-action],[data-v3-preview],[data-v3-delete],[data-v3-remove-step]')
    if (!button) return
    if (button.dataset.v3Preview) {
      window.FD.api.dataset(workspace(), 'name=' + encodeURIComponent(button.dataset.v3Preview) + '&rows=20').then(function (data) {
        $('v3-preview').textContent = JSON.stringify(data.columns || [], null, 2)
      }).catch(fail)
      return
    }
    if (button.dataset.v3Delete) {
      window.FD.api.removeFile(workspace(), button.dataset.v3Delete).then(function () { ok('已删除'); renderData() }).catch(fail)
      return
    }
    var action = button.dataset.v3Action
    if (button.dataset.v3RemoveStep !== undefined) {
      state.preChain.splice(Number(button.dataset.v3RemoveStep), 1)
      renderPreChain()
      ok('已移除步骤')
      return
    }
    if (!action) return
    setStatus('执行中…')
    if (action === 'upload') {
      var input = $('v3-upload-file')
      var file = input && input.files && input.files[0]
      if (!file) { fail('请选择文件'); return }
      window.FD.api.upload(workspace(), file, 'data', true).then(function (result) {
        ok('已上传 ' + result.name)
        renderData()
      }).catch(fail)
      return
    }
    if (action === 'pre-add-step') {
      var selected = val('v3-pre-step-type').split(':')
      var stepType = selected[0]
      var stepName = selected[1]
      var params
      try { params = json('v3-pre-step-params') || {} } catch (error) { fail(error); return }
      var step = stepType === 'builtin' ? { type: stepName, params: params } : { type: stepType, params: params }
      if (stepType === 'pandas') step.op = stepName
      if (stepType === 'split') step = { type: 'split', params: { split: params.split || buildSplit() } }
      state.preChain.push(step)
      renderPreChain()
      ok('已添加步骤')
      return
    }
    if (button.dataset.v3RemoveStep !== undefined) {
      state.preChain.splice(Number(button.dataset.v3RemoveStep), 1)
      renderPreChain()
      ok('已移除步骤')
      return
    }
    if (action === 'preprocess-run' || action === 'preprocess-plan') {
      command('preprocess', preprocessArgs(action === 'preprocess-plan' ? 'plan' : 'run')).then(function (r) { show('v3-pre-result', r) })
    } else if (action === 'preprocess-auto') {
      window.FD.api.command('preprocess', { workspace: workspace(), action: 'auto', mode: 'split', source: val('v3-pre-source'), split: { by: val('v3-pre-by'), column: val('v3-pre-column') || undefined } })
        .then(function (r) { show('v3-pre-result', r) }).catch(fail)
    } else if (action === 'preprocess-catalog') {
      command('preprocess', { workspace: workspace(), action: 'catalog' }).then(function (r) { show('v3-pre-result', r) })
    } else if (action === 'train-run' || action === 'train-catalog') {
      var args = { workspace: workspace(), action: action === 'train-catalog' ? 'catalog' : 'run', library: val('v3-train-library'), algorithm: val('v3-train-algorithm'), seed: num('v3-train-seed', 0), threads: num('v3-train-threads', 0), device: val('v3-train-device') }
      try { var params = json('v3-train-params'); if (params) args.params = params } catch (error) { fail(error); return }
      try { var algorithms = json('v3-train-algorithms'); if (algorithms && algorithms.length) { args.algorithms = algorithms; delete args.library; delete args.algorithm } } catch (error) { fail(error); return }
      command('train', args).then(function (r) { show('v3-train-result', r) })
    } else if (action === 'train-stop') {
      stopLatest('train', 'v3-train-result')
    } else if (action === 'search-run') {
      var searchArgs = { workspace: workspace(), library: val('v3-search-library'), algorithm: val('v3-search-algorithm'), strategy: val('v3-search-strategy'), trials: num('v3-search-trials', 8), metric: val('v3-search-metric'), time_limit_seconds: num('v3-search-time', 0), seed: num('v3-search-seed', 0), threads: num('v3-search-threads', 0), device: val('v3-search-device') }
      try { var space = json('v3-search-space'); if (space) searchArgs.space = space } catch (error) { fail(error); return }
      try { var options = json('v3-search-options'); if (options) searchArgs.options = options } catch (error) { fail(error); return }
      command('hyper-search', searchArgs).then(function (r) { show('v3-search-result', r) })
    } else if (action === 'search-stop') {
      stopLatest('hyper-search', 'v3-search-result')
    } else if (action === 'commit-run') {
      var commitArgs = { workspace: workspace(), mode: val('v3-commit-mode') }
      if (val('v3-commit-hashes')) commitArgs.model_hashes = listArg('v3-commit-hashes')
      if (val('v3-commit-filter')) commitArgs.filter_expression = val('v3-commit-filter')
      command('commit', commitArgs).then(function (r) { show('v3-commit-result', r) })
    } else if (action === 'infer-run') {
      var inferArgs = { workspace: workspace(), voting_strategy: val('v3-infer-strategy'), teacher_forcing: bool('v3-infer-teacher'), retrain_every_days: num('v3-infer-retrain', 0), retrain_include_train: bool('v3-infer-include-train'), retrain_include_verify: bool('v3-infer-include-verify') }
      if (val('v3-infer-source') === 'file') inferArgs.input_file = val('v3-infer-file')
      else inferArgs.table = val('v3-infer-table')
      if (val('v3-infer-hashes')) inferArgs.model_hashes = listArg('v3-infer-hashes')
      try { var weights = json('v3-infer-weights'); if (weights) inferArgs.weights = weights } catch (error) { fail(error); return }
      command('infer', inferArgs).then(function (r) { show('v3-infer-result', r) })
    } else if (action === 'infer-stop') {
      stopLatest('infer', 'v3-infer-result')
    } else if (action === 'settings-load') {
      window.FD.api.settings(workspace()).then(function (data) { $('v3-settings-json').value = JSON.stringify(data.settings || {}, null, 2); ok('已读取') }).catch(fail)
    } else if (action === 'settings-save') {
      var document = json('v3-settings-json')
      window.FD.api.saveSettings(workspace(), document || {}).then(function () { ok('已保存') }).catch(fail)
    }
  }

  function stopLatest(operation, target) {
    window.FD.api.jobs(workspace()).then(function (data) {
      var jobs = data.jobs || []
      var latest = jobs.filter(function (job) { return job.operation === operation && job.status === 'running' })[0]
      if (!latest) { setStatus('没有运行中的 ' + operation, 'error'); return }
      return window.FD.api.cancelJob(workspace(), latest.job_id).then(function () { ok('已请求停止 ' + latest.job_id); show(target, { text: '已请求停止 ' + latest.job_id }) })
    }).catch(fail)
  }

  function install() {
    var host = document.querySelector('.adv-meta')
    if (!host || $('v3-panel-open')) return
    var button = document.createElement('button')
    button.className = 'adv-text-button'
    button.id = 'v3-panel-open'
    button.type = 'button'
    button.textContent = 'V3 高级选项'
    host.insertBefore(button, host.querySelector('.adv-badge'))
    button.addEventListener('click', open)
  }

  window.FD_V3 = { open: open, close: close }
  document.addEventListener('click', function (event) {
    var trigger = event.target.closest('[data-v3-open]')
    if (!trigger) return
    event.preventDefault()
    open(trigger.dataset.v3Open)
  })

  /* Entry points are inline bars in the original pages; no header pill. */
})();
