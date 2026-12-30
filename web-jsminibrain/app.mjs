// Standalone Browser Workspace UI for jsMiniBrain (`web-jsminibrain/app.mjs`) — jsMiniBrain.md §9.
// Renders request conversation, structured visible examples editor, live JavaScript & SOPLang `js-ir` source,
// per-node intermediate expression preview & native JS check trace, and "How did you get that?" decision inspector.

const statusBadge = document.getElementById('status-badge')
const assetBadge = document.getElementById('asset-badge')
const parityBadge = document.getElementById('parity-badge')
const resetBtn = document.getElementById('reset-btn')
const chatLog = document.getElementById('chat-log')
const requestForm = document.getElementById('request-form')
const requestInput = document.getElementById('request-input')
const sendBtn = document.getElementById('send-btn')
const addExampleBtn = document.getElementById('add-example-btn')
const examplesList = document.getElementById('examples-list')
const tabJsBtn = document.getElementById('tab-js-btn')
const tabSopBtn = document.getElementById('tab-sop-btn')
const downloadJsBtn = document.getElementById('download-js-btn')
const codeView = document.getElementById('code-view')
const checksView = document.getElementById('checks-view')
const decisionsList = document.getElementById('decisions-list')
const evidenceDetail = document.getElementById('evidence-detail')

const worker = new Worker(new URL('./worker.mjs', import.meta.url), {type: 'module'})

let activeTab = 'js'
let latestJsCode = '// Generated JavaScript export appears here as the policy edits the typed graph.'
let latestSopText = '# Generated SOPLang js-ir circuit appears here.'
let latestExchange = null

function createExampleRow(inputsJson = '[[4, 9, 2, 9, 7]]', outputJson = '7') {
  const row = document.createElement('div')
  row.className = 'example-row'

  const inBox = document.createElement('input')
  inBox.type = 'text'
  inBox.value = inputsJson
  inBox.placeholder = 'Args JSON array, e.g. [[4, 9, 2]]'

  const outBox = document.createElement('input')
  outBox.type = 'text'
  outBox.value = outputJson
  outBox.placeholder = 'Expected JSON, e.g. 7'

  const delBtn = document.createElement('button')
  delBtn.type = 'button'
  delBtn.className = 'btn small'
  delBtn.textContent = '×'
  delBtn.addEventListener('click', () => {
    row.remove()
    worker.postMessage({type: 'recheck', examples: readEditorExamples()})
  })

  row.append(inBox, outBox, delBtn)
  examplesList.appendChild(row)
}

function readEditorExamples() {
  const out = []
  const rows = examplesList.querySelectorAll('.example-row')
  for (const row of rows) {
    const inputs = row.querySelectorAll('input')
    const inRaw = inputs[0]?.value?.trim() ?? ''
    const outRaw = inputs[1]?.value?.trim() ?? ''
    if (!inRaw) continue
    try {
      const parsedIn = JSON.parse(inRaw)
      const parsedOut = outRaw ? JSON.parse(outRaw) : null
      out.push({
        inputs: Array.isArray(parsedIn) ? parsedIn : [parsedIn],
        output: parsedOut
      })
    } catch {}
  }
  return out
}

function appendChatBubble(role, text) {
  const hint = chatLog.querySelector('.empty-hint')
  if (hint) hint.remove()
  const div = document.createElement('div')
  div.className = `msg ${role}`
  div.textContent = text
  chatLog.appendChild(div)
  chatLog.scrollTop = chatLog.scrollHeight
}

function refreshCodePane() {
  codeView.textContent = activeTab === 'js' ? latestJsCode : latestSopText
}

function renderChecksPane(lastCheck) {
  if (!lastCheck) {
    parityBadge.textContent = 'Preview ↔ Native: —'
    parityBadge.className = 'badge neutral'
    checksView.innerHTML = '<div class="empty-hint">No checks executed yet.</div>'
    return
  }

  parityBadge.textContent = lastCheck.previewNativeParity
    ? 'Preview ↔ Native: 100% Match'
    : 'Preview ↔ Native: Diverged'
  parityBadge.className = `badge ${lastCheck.previewNativeParity ? 'ok' : 'err'}`

  const lines = []
  lines.push(
    `<div><strong>Status:</strong> ${lastCheck.status} (${lastCheck.passedCount ?? 0} passed, ${lastCheck.failedCount ?? 0} failed)</div>`
  )

  if (Array.isArray(lastCheck.traces) && lastCheck.traces.length > 0) {
    lines.push('<table class="trace-table"><thead><tr><th>Handle</th><th>Type</th><th>Observed Intermediate Value</th><th>Relation</th></tr></thead><tbody>')
    for (const tr of lastCheck.traces) {
      lines.push(
        `<tr><td>@${tr.nodeId}</td><td>${tr.valueType}</td><td>${escapeHtml(tr.observedPreview)}</td><td>${tr.relationToExpected}</td></tr>`
      )
    }
    lines.push('</tbody></table>')
  }

  if (Array.isArray(lastCheck.mismatches) && lastCheck.mismatches.length > 0) {
    for (const m of lastCheck.mismatches) {
      lines.push(
        `<div>Mismatch (${m.kind}): observed <code>${escapeHtml(m.actualPreview)}</code> vs expected <code>${escapeHtml(m.expectedPreview)}</code></div>`
      )
    }
  }
  checksView.innerHTML = lines.join('')
}

function renderDecisionsPane(exchange) {
  decisionsList.innerHTML = ''
  const decs = exchange?.decisions ?? []
  decs.forEach((d, idx) => {
    const li = document.createElement('li')
    const label = d.stop
      ? `STOP (${d.latencyMs}ms)`
      : d.call
        ? `${d.call.type} ${JSON.stringify(d.call.args)} (${d.latencyMs}ms)`
        : `incomplete (${d.latencyMs}ms)`
    li.textContent = label
    li.addEventListener('click', () => {
      for (const el of decisionsList.querySelectorAll('li')) el.classList.remove('selected')
      li.classList.add('selected')
      showDecisionEvidence(exchange, idx)
    })
    decisionsList.appendChild(li)
  })
  if (decs.length > 0) {
    decisionsList.querySelector('li')?.classList.add('selected')
    showDecisionEvidence(exchange, 0)
  }
}

function showDecisionEvidence(exchange, idx) {
  const dec = exchange?.decisions?.[idx] ?? null
  const out = exchange?.outcomes?.[idx] ?? null
  const payload = {
    decision: dec,
    outcome: out,
    readingCodeSpans: (exchange?.reading?.codeSpans ?? []).map(s => ({
      spanId: s.spanId,
      kind: s.kind,
      raw: s.raw,
      role: s.syntacticRole,
      excluded: s.excludedOrPreserved
    })),
    automaticKbRecords: (exchange?.workingMemory?.retrievedRecords ?? []).map(r => ({
      id: r.id,
      type: r.type,
      promptedBy: r.promptedBy,
      source: r.fields?.source
    })),
    deductions: exchange?.workingMemory?.deductions ?? [],
    ambiguities: exchange?.workingMemory?.ambiguities ?? []
  }
  evidenceDetail.textContent = JSON.stringify(payload, null, 2)
}

function escapeHtml(s) {
  return String(s ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
}

tabJsBtn.addEventListener('click', () => {
  activeTab = 'js'
  tabJsBtn.classList.add('active')
  tabSopBtn.classList.remove('active')
  refreshCodePane()
})

tabSopBtn.addEventListener('click', () => {
  activeTab = 'sop'
  tabSopBtn.classList.add('active')
  tabJsBtn.classList.remove('active')
  refreshCodePane()
})

downloadJsBtn.addEventListener('click', () => {
  const blob = new Blob([latestJsCode], {type: 'text/javascript;charset=utf-8'})
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = 'solution.mjs'
  a.click()
  URL.revokeObjectURL(url)
})

addExampleBtn.addEventListener('click', () => createExampleRow('', ''))

requestForm.addEventListener('submit', ev => {
  ev.preventDefault()
  const text = requestInput.value.trim()
  if (!text) return
  sendBtn.disabled = true
  appendChatBubble('visitor', text)
  worker.postMessage({
    type: 'send',
    text,
    examples: readEditorExamples()
  })
  requestInput.value = ''
})

resetBtn.addEventListener('click', () => {
  worker.postMessage({type: 'reset'})
})

worker.addEventListener('message', event => {
  const msg = event.data ?? {}
  if (msg.type === 'ready') {
    const a = msg.assets
    statusBadge.textContent = a.untrained ? 'Ready (Bootstrap Untrained Archive)' : 'Ready (Trained jsMiniBrain)'
    statusBadge.className = `badge ${a.untrained ? 'warn' : 'ok'}`
    assetBadge.textContent = `${a.mode} · ${(a.policyBytes / 1024).toFixed(0)} KB · ${a.kbRecords} k-js records`
  } else if (msg.type === 'turn-result') {
    sendBtn.disabled = false
    latestExchange = msg.exchange
    appendChatBubble('policy', msg.replyText)
    latestJsCode = msg.exchange.finalCode || '// Program incomplete (no exportable body yet).'
    latestSopText = msg.exchange.sopCircuit || '# Empty SOPLang js-ir circuit.'
    refreshCodePane()
    renderChecksPane(msg.exchange.lastCheck)
    renderDecisionsPane(msg.exchange)
  } else if (msg.type === 'recheck-result') {
    renderChecksPane(msg.lastCheck)
  } else if (msg.type === 'reset-done') {
    chatLog.innerHTML = '<div class="empty-hint">Project reset. Enter a new request above.</div>'
    latestJsCode = '// Generated JavaScript export appears here as the policy edits the typed graph.'
    latestSopText = '# Generated SOPLang js-ir circuit appears here.'
    latestExchange = null
    refreshCodePane()
    renderChecksPane(null)
    decisionsList.innerHTML = ''
    evidenceDetail.textContent = 'Project reset.'
  } else if (msg.type === 'error') {
    sendBtn.disabled = false
    statusBadge.textContent = 'Worker Error'
    statusBadge.className = 'badge err'
    appendChatBubble('policy', `Error: ${msg.error}`)
  }
})

createExampleRow('[[4, 9, 2, 9, 7]]', '7')
createExampleRow('[[6, 6]]', 'null')
worker.postMessage({type: 'init'})
