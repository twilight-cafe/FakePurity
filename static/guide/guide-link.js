/* Adds a small operation-guide entry without changing the original layouts. */
(function () {
  'use strict'
  if (document.querySelector('.fd-guide-entry')) return
  var path = location.pathname
  var href = path.indexOf('/start-ui/') >= 0 ? '../../guide/index.html' : (path.indexOf('/showcase-3d/') >= 0 ? '../../guide/index.html' : '../guide/index.html')
  if (!document.querySelector('style[data-fd-guide-style]')) {
    var style = document.createElement('style')
    style.setAttribute('data-fd-guide-style', 'true')
    style.textContent = [
      '.fd-guide-entry{font:10px/1.2 "JetBrains Mono",Consolas,monospace;letter-spacing:.06em;color:#b9b1a2;text-decoration:none;border:1px solid rgba(190,196,188,.24);padding:5px 8px;white-space:nowrap}',
      '.fd-guide-entry:hover{color:#d2b98d;border-color:#8d7b5c}',
      '.fd-guide-entry--float{position:fixed;right:22px;top:18px;z-index:70;background:rgba(8,11,13,.82)}',
      '.adv-meta .fd-guide-entry,.fdflow-meta .fd-guide-entry{margin-left:10px}',
      '@media(max-width:680px){.fd-guide-entry--float{top:auto;bottom:16px}}'
    ].join('')
    document.head.appendChild(style)
  }
  var link = document.createElement('a')
  link.className = 'fd-guide-entry'
  link.href = href
  link.textContent = '操作指南 GUIDE'
  var meta = document.querySelector('.adv-meta') || document.querySelector('.fdflow-meta')
  if (meta) {
    meta.appendChild(link)
  } else {
    link.className += ' fd-guide-entry--float'
    document.body.appendChild(link)
  }
})()
