/* Global 9-step rail for the advanced and data-prep pages. Display-only. */
(function () {
  'use strict'

  var STEPS = [
    { index: 1, key: 'workspace', label: '工作区' },
    { index: 2, key: 'upload', label: '上传数据' },
    { index: 3, key: 'preprocess', label: '预处理' },
    { index: 4, key: 'display', label: '数据展示' },
    { index: 5, key: 'train', label: '训练参数' },
    { index: 6, key: 'progress', label: '训练中' },
    { index: 7, key: 'evaluate', label: '评估 / 提交' },
    { index: 8, key: 'infer', label: '推理' },
    { index: 9, key: 'report', label: '记录 / 报告' },
  ]

  var params = new URLSearchParams(location.search)
  if (params.get('embed') === '1') return
  var path = location.pathname
  var isAdvanced = path.indexOf('/advanced/') >= 0
  var isFlow = path.indexOf('/showcase-3d/flow/') >= 0
  if (!isAdvanced && !isFlow) return

  var bar = null
  var items = []
  var current = 0

  function build() {
    bar = document.createElement('nav')
    bar.className = 'global-steps ' + (isAdvanced ? 'global-steps--panel' : 'global-steps--flow')
    bar.setAttribute('aria-label', '十步流程')
    STEPS.forEach(function (step) {
      var item = document.createElement('div')
      item.className = 'global-steps__item'
      item.dataset.step = String(step.index)
      item.title = step.label
      var dot = document.createElement('span')
      dot.className = 'global-steps__dot'
      dot.textContent = String(step.index).padStart(2, '0')
      var label = document.createElement('span')
      label.className = 'global-steps__label'
      label.textContent = step.label
      item.appendChild(dot)
      item.appendChild(label)
      if (step.index === 4) {
        var subs = document.createElement('span')
        subs.className = 'global-steps__subs'
        ;[
          ['group', '时间段回看'],
          ['daily', '按日回看'],
        ].forEach(function (pair) {
          var sub = document.createElement('span')
          sub.className = 'global-steps__sub'
          sub.dataset.sub = pair[0]
          sub.textContent = pair[1]
          subs.appendChild(sub)
        })
        item.appendChild(subs)
      }
      bar.appendChild(item)
      items.push(item)
    })
    document.body.appendChild(bar)
  }

  function placeInAdvancedPanel() {
    if (!isAdvanced || !bar) return
    var screen = document.querySelector('.adv-screen:not([hidden])')
    var panel = screen && screen.querySelector('.adv-panel')
    if (!panel || bar.parentElement === panel) return
    var line = panel.querySelector('.adv-line')
    if (line && line.parentElement === panel) {
      line.insertAdjacentElement('afterend', bar)
    } else {
      panel.insertBefore(bar, panel.firstChild)
    }
  }

  function setStep(index, submode) {
    current = index
    if (!bar) return
    bar.classList.toggle('has-display', index === 4)
    items.forEach(function (item) {
      var n = Number(item.dataset.step)
      item.classList.toggle('is-done', n < index)
      item.classList.toggle('is-current', n === index)
      if (n === index) item.setAttribute('aria-current', 'step')
      else item.removeAttribute('aria-current')
      if (n === 4) {
        Array.prototype.forEach.call(item.querySelectorAll('.global-steps__sub'), function (sub) {
          var active = index === 4 && sub.dataset.sub === submode
          sub.classList.toggle('is-active', active)
        })
      }
    })
  }

  function activeAdvanced() {
    var screen = document.querySelector('.adv-screen:not([hidden])')
    var key = screen && screen.dataset.step
    var found = STEPS.filter(function (step) { return step.key === key })[0]
    placeInAdvancedPanel()
    setStep(found ? found.index : 1, '')
  }

  function activeFlow() {
    var app = document.querySelector('#flow-app')
    var phase = app && app.dataset.phase
    var index = 2
    var submode = ''
    if (phase === 'preprocess') index = 3
    else if (phase === 'ready' || phase === 'group' || phase === 'showcase') index = 4
    if (phase === 'ready' || phase === 'group') submode = 'group'
    if (phase === 'showcase') submode = 'daily'
    setStep(index, submode)
  }

  function watch(node, callback) {
    if (!node || !window.MutationObserver) return
    new MutationObserver(callback).observe(node, {
      attributes: true,
      attributeFilter: isAdvanced ? ['hidden'] : ['data-phase'],
      subtree: isAdvanced,
    })
  }

  build()
  if (isAdvanced) {
    activeAdvanced()
    watch(document.querySelector('.adv-main') || document.body, activeAdvanced)
  } else {
    activeFlow()
    watch(document.querySelector('#flow-app'), activeFlow)
  }
})()
