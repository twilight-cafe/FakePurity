/* FakeDream local API client. Same-origin by default; no framework. */
;(function (global) {
  'use strict'

  var BASE = (global.FD_API_BASE || '').replace(/\/$/, '')

  var errorBox = null
  var errorTimer = 0

  function ensureErrorBox() {
    if (errorBox && document.body.contains(errorBox)) return errorBox
    errorBox = document.createElement('div')
    errorBox.setAttribute('role', 'alert')
    errorBox.style.cssText = [
      'position:fixed', 'top:12px', 'left:50%', 'transform:translateX(-50%)',
      'z-index:99999', 'max-width:min(760px,92vw)', 'box-sizing:border-box',
      'padding:8px 34px 8px 12px', 'border:1px solid #b84a45',
      'background:rgba(74,19,22,.96)', 'color:#ffd9d2',
      'font:11px/1.55 "JetBrains Mono",Consolas,monospace',
      'box-shadow:0 6px 24px rgba(0,0,0,.45)', 'display:none',
    ].join(';')
    var text = document.createElement('div')
    text.setAttribute('data-fd-error-text', '')
    errorBox.appendChild(text)
    var close = document.createElement('button')
    close.type = 'button'
    close.textContent = '×'
    close.style.cssText = 'position:absolute;right:6px;top:5px;border:0;background:transparent;color:#ffd9d2;font-size:16px;line-height:1;cursor:pointer'
    close.addEventListener('click', clearError)
    errorBox.appendChild(close)
    document.body.appendChild(errorBox)
    return errorBox
  }

  function showError(error) {
    if (!document.body) return
    var box = ensureErrorBox()
    var message = error && error.message ? error.message : String(error || '后端请求失败')
    var detail = error && error.detail ? ' · ' + error.detail : ''
    var text = box.querySelector('[data-fd-error-text]')
    if (text) text.textContent = '后端错误：' + message + detail
    box.style.display = 'block'
    if (errorTimer) global.clearTimeout(errorTimer)
    errorTimer = global.setTimeout(function () {
      box.style.display = 'none'
    }, 12000)
  }

  function clearError() {
    if (errorTimer) global.clearTimeout(errorTimer)
    errorTimer = 0
    if (errorBox) errorBox.style.display = 'none'
  }


  function ApiError(message, detail, status) {
    this.name = 'ApiError'
    this.message = message || 'API request failed'
    this.detail = detail || ''
    this.status = status || 0
  }
  ApiError.prototype = Object.create(Error.prototype)
  ApiError.prototype.constructor = ApiError

  function request(path, options) {
    options = options || {}
    var init = {
      method: options.method || 'GET',
      headers: options.headers || {},
    }
    if (options.body !== undefined) {
      if (options.raw) {
        init.body = options.body
      } else {
        init.headers['Content-Type'] = 'application/json'
        init.body = JSON.stringify(options.body)
      }
    }
    return fetch(BASE + path, init).then(function (response) {
      return response.text().then(function (text) {
        var payload = null
        try { payload = text ? JSON.parse(text) : null } catch (error) { payload = null }
        if (!response.ok || (payload && payload.ok === false)) {
          var err = (payload && payload.error) || {}
          var apiError = new ApiError(
            err.message || ('HTTP ' + response.status),
            err.detail || err.code || '',
            response.status
          )
          showError(apiError)
          throw apiError
        }
        return payload && payload.ok === true ? payload.data : payload
      })
    }).catch(function (error) {
      if (error instanceof ApiError) throw error
      var networkError = new ApiError(
        '无法连接后端',
        error && error.message ? error.message : '',
        0
      )
      showError(networkError)
      throw networkError
    })
  }

  function workspacePath(workspace, suffix) {
    return '/v1/workspaces/' + encodeURIComponent(workspace) + (suffix || '')
  }

  var SPLIT_ALIASES = {
    train: 'train', verify: 'verify', valid: 'verify', validation: 'verify',
    val: 'verify', dev: 'verify', test: 'test',
  }

  function columnNames(probe) {
    return (probe && probe.columns ? probe.columns : []).map(function (column) {
      return column.name
    })
  }

  function findColumn(probe, names) {
    var lower = {}
    ;(probe && probe.columns ? probe.columns : []).forEach(function (column) {
      lower[String(column.name).toLowerCase()] = column
    })
    for (var i = 0; i < names.length; i++) {
      if (lower[names[i]]) return lower[names[i]]
    }
    return null
  }

  function autoLabel(probe) {
    var preferred = ['next_day_up', 'next_day_ret', 'label', 'target', 'y', 'up', 'direction']
    for (var i = 0; i < preferred.length; i++) {
      var found = findColumn(probe, [preferred[i]])
      if (found) return found.name
    }
    for (var j = (probe.columns || []).length - 1; j >= 0; j--) {
      var column = probe.columns[j]
      if (column.kind === 'numeric' || column.kind === 'category') return column.name
    }
    return ''
  }

  function list(value) {
    return Array.isArray(value) ? value.slice() : (value ? [value] : [])
  }

  function autoPreprocess(args) {
    args = args || {}
    var workspace = args.workspace
    var source = args.source
    if (!workspace || !source) return Promise.reject(new ApiError('自动预处理缺少工作区或文件'))
    var probeUrl = workspacePath(workspace, '/dataset') +
      '?name=' + encodeURIComponent(source) + '&rows=2000'
    return request(probeUrl).then(function (probe) {
      var requested = args.split && typeof args.split === 'object' ? args.split : {}
      var label = args.label || autoLabel(probe)
      var splitColumn = requested.column ? findColumn(probe, [String(requested.column).toLowerCase()]) : null
      if (!splitColumn) splitColumn = findColumn(probe, ['part', 'split', 'set'])
      var dateColumn = findColumn(probe, ['date', 'datetime', 'timestamp', 'time'])
      var by = requested.by || (splitColumn ? 'column' : (dateColumn ? 'time' : 'random'))
      if (by === 'column' && !splitColumn) by = dateColumn ? 'time' : 'random'
      var split = { by: by }
      var ignored = list(args.ignored)
      if (by === 'column') {
        split.column = splitColumn.name
        var sourceValues = (splitColumn.distinct || []).map(function (value) {
          return String(value).trim().toLowerCase()
        })
        var mapping = {}
        if (requested.assign && typeof requested.assign === 'object') {
          Object.keys(requested.assign).forEach(function (key) {
            mapping[key] = SPLIT_ALIASES[String(requested.assign[key]).toLowerCase()] || requested.assign[key]
          })
        } else {
          var targets = ['train', 'verify', 'test']
          var seen = {}
          var cursor = 0
          sourceValues.concat(['train', 'verify', 'valid', 'validation', 'val', 'dev', 'test']).forEach(function (value) {
            if (!value || seen[value]) return
            seen[value] = true
            mapping[value] = SPLIT_ALIASES[value] || targets[Math.min(cursor, 2)]
            cursor += 1
          })
        }
        split.assign = mapping
        if (Object.keys(mapping).length < 2) {
          by = dateColumn ? 'time' : 'random'
          split = { by: by }
        }
      }
      if (by === 'time' && dateColumn) split.column = dateColumn.name
      if (by !== 'column' && splitColumn) ignored = list(ignored).concat([splitColumn.name])
      split.train = requested.train !== undefined ? requested.train : 0.7
      split.verify = requested.verify !== undefined ? requested.verify : 0.15
      split.test = requested.test !== undefined ? requested.test : 0.15
      if (requested.seed !== undefined) split.seed = requested.seed
      var sortBy = dateColumn ? [dateColumn.name] : []
      var symbolColumn = findColumn(probe, ['symbol'])
      if (symbolColumn) sortBy.push(symbolColumn.name)
      var steps = []
      if (sortBy.length) steps.push({ type: 'sort', params: { by: sortBy } })
      steps.push({ type: 'split', params: { split: split } })
      var actual = {
        workspace: workspace,
        source: source,
        label: label,
        steps: steps,
        ignored: ignored,
        seed: args.seed || 0,
      }
      ;['schema', 'on_unknown', 'unknown_value', 'max_rows', 'delimiter', 'null_token', 'kind', 'ids'].forEach(function (key) {
        if (args[key] !== undefined) actual[key] = args[key]
      })
      return request('/v1/command', { method: 'POST', body: { command: 'preprocess', args: actual } })
    })
  }

  function handoffHistory(workspace, split) {
    var base = workspacePath(workspace, '/handoff') + '?table=' + encodeURIComponent(split)
    var items = []
    function page(offset) {
      return request(base + '&limit=5000&offset=' + offset).then(function (data) {
        var rows = data.rows || []
        rows.forEach(function (row) {
          var item = Object.assign({}, row)
          item.split = split
          items.push(item)
        })
        var total = Number(data.total !== undefined ? data.total : items.length)
        if (rows.length && items.length < total) return page(items.length)
        return items
      })
    }
    return page(0)
  }

  function historyAll(workspace) {
    return Promise.all(['train', 'verify', 'test'].map(function (split) {
      return handoffHistory(workspace, split).catch(function () { return [] })
    })).then(function (groups) {
      var items = []
      groups.forEach(function (group) { items = items.concat(group) })
      return { items: items }
    }).catch(function () { return { items: [] } })
  }

  function modelsAll(workspace) {
    var base = workspacePath(workspace, '/models')
    var items = []
    function page(offset) {
      return request(base + '?limit=500&offset=' + offset).then(function (data) {
        var rows = data.models || []
        items = items.concat(rows)
        var total = data.matched !== undefined ? Number(data.matched) : Number(data.count || items.length)
        if (rows.length && items.length < total) return page(items.length)
        return {
          count: data.count,
          committed_count: data.committed_count,
          matched: total,
          offset: 0,
          limit: items.length,
          models: items,
        }
      })
    }
    return page(0)
  }

  function baselineMetrics(history, algorithm) {
    var rows = history.filter(function (row) { return String(row.split || '').toLowerCase() === 'test' })
    if (!rows.length) return null
    var labels = history.map(function (row) {
      var value = row.next_day_up !== undefined ? row.next_day_up : row.label
      return value === undefined || value === null ? null : Number(value)
    })
    var testIndexes = []
    history.forEach(function (row, index) {
      if (String(row.split || '').toLowerCase() === 'test') testIndexes.push(index)
    })
    var matrix = [[0, 0], [0, 0]]
    var correct = 0
    testIndexes.forEach(function (index) {
      var actual = labels[index]
      if (actual !== 0 && actual !== 1) return
      var predicted = algorithm === 'always_up' ? 1 : (labels[index - 1] === 1 ? 1 : 0)
      matrix[actual][predicted] += 1
      if (actual === predicted) correct += 1
    })
    var total = matrix[0][0] + matrix[0][1] + matrix[1][0] + matrix[1][1]
    if (!total) return null
    var tn = matrix[0][0], fp = matrix[0][1], fn = matrix[1][0], tp = matrix[1][1]
    return {
      accuracy: correct / total,
      balanced_accuracy: 0.5 * ((tp / (tp + fn || 1)) + (tn / (tn + fp || 1))),
      confusion_matrix: matrix,
      rows: total,
    }
  }

  function showcaseCompat(workspace, model) {
    return Promise.all([
      api.modelsAll(workspace),
      historyAll(workspace),
      api.handoff(workspace, 'train', 1).catch(function () { return null }),
      api.handoff(workspace, 'verify', 1).catch(function () { return null }),
      api.handoff(workspace, 'test', 1).catch(function () { return null }),
      api.inferences(workspace).catch(function () { return { inferences: [] } }),
    ]).then(function (values) {
      var models = (values[0] && values[0].models) || []
      var history = (values[1] && values[1].items) || []
      var selected = model || (models.filter(function (item) { return item.committed })[0] || models[0] || {}).hash || ''
      var selectedModel = models.filter(function (item) { return item.hash === selected })[0]
      var alwaysUp = baselineMetrics(history, 'always_up')
      var carryForward = baselineMetrics(history, 'carry_forward')
      var baselines = []
      if (alwaysUp) baselines.push({ algorithm: 'always_up', metrics: { test: alwaysUp } })
      if (carryForward) baselines.push({ algorithm: 'carry_forward', metrics: { test: carryForward } })
      var payload = {
        workspace: workspace,
        selected_model: selected,
        selected_label: selectedModel ? selectedModel.algorithm : selected.slice(0, 8),
        locked: true,
        split: {
          train: values[2] ? values[2].total : 0,
          valid: values[3] ? values[3].total : 0,
          test: values[4] ? values[4].total : 0,
        },
        splits: {
          train: { rows: values[2] ? values[2].total : 0 },
          verify: { rows: values[3] ? values[3].total : 0 },
          test: { rows: values[4] ? values[4].total : 0 },
        },
        baselines: baselines,
        history: history.map(function (row) {
          return {
            date: row.date || '',
            close: row.close || 0,
            split: row.split || '',
            label: row.next_day_up !== undefined ? row.next_day_up : row.label,
          }
        }),
        replay: [],
        ensemble: { available: false },
        models: selected ? [{ hash: selected, selected: true, library: selectedModel ? selectedModel.library : '', algorithm: selectedModel ? selectedModel.algorithm : '' }] : [],
      }
      var latest = ((values[5] && values[5].inferences) || [])[0]
      if (latest && latest.result_hash) {
        return api.inferenceRows(workspace, latest.result_hash).then(function (result) {
          var summary = result.summary || {}
          var metrics = summary.metrics || summary
          payload.replay = (result.rows || []).map(function (row) {
            var actual = row.next_day_up !== undefined ? row.next_day_up : row.label
            var predicted = row.model_prediction !== undefined ? row.model_prediction : row.prediction
            return {
              date: row.date || '',
              split: row.split || 'test',
              close: row.close !== undefined ? Number(row.close) : 0,
              return: 0,
              actual: actual === undefined ? 0 : Number(actual),
              predicted: predicted === undefined ? 0 : Number(predicted),
              confidence: row.probability !== undefined ? Number(row.probability) : 1,
            }
          })
          if (metrics.accuracy !== undefined) {
            payload.ensemble = {
              available: true,
              metrics: {
                test: {
                  accuracy: metrics.accuracy,
                  balanced_accuracy: metrics.balanced_accuracy,
                  confusion_matrix: metrics.confusion_matrix,
                },
              },
            }
          }
          return payload
        }).catch(function () { return payload })
      }
      return payload
    })
  }

  var api = {
    base: BASE,
    ApiError: ApiError,
    request: request,
    health: function () { return request('/v1/health') },
    version: function () { return request('/v1/version') },
    commands: function () { return request('/v1/commands') },
    capabilities: function () { return request('/v1/capabilities') },
    workspaces: function () { return request('/v1/workspaces') },
    createWorkspace: function (name, description) {
      return request('/v1/workspaces', {
        method: 'POST',
        body: { name: name, description: description || '' },
      })
    },
    workspace: function (name) { return request(workspacePath(name)) },
    inventory: function (name) { return request(workspacePath(name, '/inventory')) },
    removeWorkspace: function (name, force) {
      return request(workspacePath(name) + (force ? '?force=1' : ''), { method: 'DELETE' })
    },
    upload: function (workspace, file, target, overwrite) {
      target = target || 'data'
      var url = workspacePath(workspace, '/files') +
        '?target=' + encodeURIComponent(target) +
        '&name=' + encodeURIComponent(file.name) +
        (overwrite ? '&overwrite=1' : '')
      return request(url, {
        method: 'POST',
        raw: true,
        headers: { 'Content-Type': 'application/octet-stream' },
        body: file,
      })
    },
    command: function (command, args) {
      if (command === 'preprocess' && args && args.action === 'auto') {
        return autoPreprocess(args)
      }
      return request('/v1/command', { method: 'POST', body: { command: command, args: args || {} } })
    },
    models: function (workspace, query) {
      return request(workspacePath(workspace, '/models') + (query ? '?' + query : ''))
    },
    modelsAll: function (workspace) { return modelsAll(workspace) },
    files: function (workspace, target) {
      return request(workspacePath(workspace, '/files') + '?target=' + encodeURIComponent(target || 'data'))
    },
    evaluation: function (workspace, hash, split) {
      return request(workspacePath(workspace, '/models/' + encodeURIComponent(hash) + '/evaluation') +
        '?split=' + encodeURIComponent(split || 'test'))
    },
    jobs: function (workspace) { return request(workspacePath(workspace, '/jobs')) },
    cancelJob: function (workspace, jobId) {
      return request(workspacePath(workspace, '/jobs/' + encodeURIComponent(jobId) + '/cancel'), { method: 'POST', body: {} })
    },
    history: function (workspace, query) {
      return request('/v1/history?workspace=' + encodeURIComponent(workspace) + (query ? '&' + query : ''))
    },
    removeFile: function (workspace, name) {
      return request(workspacePath(workspace, '/files') + '?target=data&name=' + encodeURIComponent(name), { method: 'DELETE' })
    },
    settings: function (workspace) {
      return request('/v1/command', { method: 'POST', body: { command: 'settings', args: { workspace: workspace, action: 'get' } } })
    },
    saveSettings: function (workspace, document) {
      return request('/v1/command', { method: 'POST', body: { command: 'settings', args: { workspace: workspace, action: 'set', document: document } } })
    },
    dataset: function (workspace, query) {
      return request(workspacePath(workspace, '/dataset') + '?' + (query || 'rows=20'))
    },
    handoff: function (workspace, table, limit) {
      return request(workspacePath(workspace, '/handoff') +
        '?table=' + encodeURIComponent(table || 'test') +
        '&limit=' + encodeURIComponent(limit || 300))
    },
    inferences: function (workspace) { return request(workspacePath(workspace, '/inferences')) },
    inferenceRows: function (workspace, hash) {
      return request(workspacePath(workspace, '/inferences/' + encodeURIComponent(hash)))
    },
    showcase: function (workspace, model) {
      return showcaseCompat(workspace, model)
    },
    lockShowcase: function () {
      return Promise.resolve({ locked: true })
    },
  }

  function workspaceName() {
    try {
      var raw = sessionStorage.getItem('fd.workspace') || localStorage.getItem('fd.workspace')
      if (!raw) return ''
      var parsed = JSON.parse(raw)
      return parsed && parsed.name ? String(parsed.name) : ''
    } catch (error) {
      return ''
    }
  }

  function setWorkspace(name, description) {
    var doc = { name: name || '', description: description || '' }
    try {
      sessionStorage.setItem('fd.workspace', JSON.stringify(doc))
      localStorage.setItem('fd.workspace', JSON.stringify(doc))
    } catch (error) { /* ignore */ }
    return doc
  }

  function ensureWorkspace(name, description) {
    return api.workspaces().then(function (data) {
      var found = (data.workspaces || []).some(function (item) {
        return item.name === name
      })
      if (found) return api.workspace(name)
      return api.createWorkspace(name, description).catch(function (error) {
        if (error.status === 409) return api.workspace(name)
        throw error
      })
    })
  }

  function metricBlock(model, split) {
    var metrics = model && model.metrics ? model.metrics : (model && model.verify ? { verify: model.verify, test: model.test } : {})
    return metrics[split] || {}
  }

  function normalizeModel(model) {
    var verify = model.verify || metricBlock(model, 'verify')
    var test = model.test || metricBlock(model, 'test')
    return Object.assign({}, model, {
      hash: model.hash || '',
      library: model.library || (model.is_baseline ? 'baseline' : 'sklearn'),
      algorithm: model.algorithm || '',
      search_id: model.search_id || model.search_job || null,
      is_best: !!model.is_best,
      committed: !!model.committed,
      params: model.params || {},
      verify: verify || {},
      test: test || {},
      source: model.source || (model.is_baseline ? 'baseline' : (model.committed ? 'preset' : 'single')),
    })
  }

  function errorText(error) {
    if (!error) return ''
    return error.detail ? error.message + '（' + error.detail + '）' : error.message
  }

  global.FD = global.FD || {}
  global.FD.api = api
  global.FD.ApiError = ApiError
  global.FD.workspaceName = workspaceName
  global.FD.setWorkspace = setWorkspace
  global.FD.ensureWorkspace = ensureWorkspace
  global.FD.normalizeModel = normalizeModel
  global.FD.errorText = errorText
  global.FD.showError = showError
  global.FD.clearError = clearError
})(typeof globalThis !== 'undefined' ? globalThis : this)
