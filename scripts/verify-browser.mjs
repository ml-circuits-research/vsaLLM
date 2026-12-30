// Headless Chromium Verification for `/nlu-demo/vsaLLM/` (`scripts/verify-browser.mjs`) — vsaLLM-proposal.md §1 & §7.
// Serves the staged `vsaLLM/` directory over an ephemeral localhost HTTP server, opens it in headless Chromium,
// exercises message sending, `"How did you get that?"` details drawer, and `"New chat"` reset, and asserts:
//   1. `0` page errors, `0` console errors, `0` HTTP 4xx/5xx responses.
//   2. `0` network requests to ANY WebMeet archive (`starts162.zip`, `smalltalk.zip`, `reasoning.zip`,
//      `rvss.zip`, `brainvss.zip`, `toolVSS`, `wireVSS`).
//   3. Lazy `knowledgeBase` domain shards (`assets/knowledge/*.json.gz`) are NOT eagerly fetched on cold start.

import assert from 'node:assert/strict'
import {createServer} from 'node:http'
import {existsSync, readFileSync, statSync} from 'node:fs'
import {extname, join, normalize, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.zip': 'application/zip',
  '.gz': 'application/gzip'
}

const FORBIDDEN_ARCHIVES = [
  'starts162',
  'smalltalk',
  'reasoning.zip',
  'rvss',
  'brainvss',
  'toolVSS',
  'wireVSS'
]

function startStaticServer(rootDir, urlMount = '/nlu-demo/vsaLLM/') {
  const server = createServer((req, res) => {
    const rawUrl = new URL(req.url ?? '/', 'http://127.0.0.1')
    let pathname = decodeURIComponent(rawUrl.pathname)
    if (pathname === '/favicon.ico') {
      res.writeHead(204)
      res.end()
      return
    }
    if (!pathname.startsWith(urlMount)) {
      res.writeHead(404)
      res.end('Not found')
      return
    }
    let rel = pathname.slice(urlMount.length)
    if (!rel || rel.endsWith('/')) rel += 'index.html'
    const safeRel = normalize(rel).replace(/^(\.\.(\/|\\|$))+/, '')
    const full = join(rootDir, safeRel)
    if (!existsSync(full) || !statSync(full).isFile()) {
      res.writeHead(404)
      res.end('Missing: ' + safeRel)
      return
    }
    const mime = MIME_TYPES[extname(full).toLowerCase()] ?? 'application/octet-stream'
    const body = readFileSync(full)
    res.writeHead(200, {
      'Content-Type': mime,
      'Content-Length': body.length,
      'Cache-Control': 'no-store'
    })
    res.end(body)
  })
  return new Promise((res, rej) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      res({server, port: addr.port, url: `http://127.0.0.1:${addr.port}${urlMount}`})
    })
    server.on('error', rej)
  })
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const stagedDir = resolve(opt('--dir', resolve(SOPWORLDS, 'nlu-demo/docs/vsaLLM')))
  const playwrightPath =
    process.env.PLAYWRIGHT_PATH ||
    resolve(SOPWORLDS, 'external-data/wirevm/browser-tools/node_modules/playwright-core/index.mjs')
  const chromiumBin = process.env.CHROMIUM || '/usr/bin/chromium'

  assert(existsSync(join(stagedDir, 'index.html')), `Missing staged index.html in ${stagedDir}`)
  const pwMod = await import(pathToFileURL(playwrightPath).href)
  const chromium = pwMod.chromium ?? pwMod.default?.chromium
  assert(chromium, 'Failed to load playwright-core chromium')

  const {server, url} = await startStaticServer(stagedDir)
  const networkRequests = []
  const failedResponses = []
  const pageErrors = []
  const consoleErrors = []

  let browser = null
  try {
    browser = await chromium.launch({
      executablePath: chromiumBin,
      headless: true,
      args: ['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage']
    })
    const context = await browser.newContext()
    const page = await context.newPage()

    page.on('request', req => {
      networkRequests.push(req.url())
    })
    page.on('response', resp => {
      if (resp.status() >= 400) {
        failedResponses.push({url: resp.url(), status: resp.status()})
      }
    })
    page.on('pageerror', err => {
      pageErrors.push(err?.message ?? String(err))
    })
    page.on('console', msg => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text())
      }
    })

    await page.goto(url, {waitUntil: 'networkidle'})
    await page.waitForFunction(() => {
      const badge = document.getElementById('status-badge')?.textContent ?? ''
      return badge.includes('Ready') || badge.includes('ready')
    }, {timeout: 30000})

    const initialBadge = await page.textContent('#status-badge')
    const coldStartRequests = [...networkRequests]

    // Verify zero eager downloads of `assets/knowledge/*.json.gz` on cold start!
    const eagerKbShards = coldStartRequests.filter(u => u.includes('/assets/knowledge/'))
    assert.equal(eagerKbShards.length, 0, `KB shards must be lazy-loaded, not eager: ${eagerKbShards.join(', ')}`)

    const expectTrained = args.includes('--expect-trained')
    if (expectTrained) {
      assert.equal(
        (initialBadge ?? '').trim(),
        'Local model ready',
        `Expected trained badge "Local model ready", got "${initialBadge}"`
      )
    }

    async function sendChatTurn(visitorMsg) {
      const beforeCount = (await page.$$('article.turn.assistant .bubble')).length
      await page.fill('#message-input', visitorMsg)
      await page.click('#send-btn')
      await page.waitForFunction(
        prev => document.querySelectorAll('article.turn.assistant .bubble').length > prev,
        beforeCount,
        {timeout: 15000}
      )
      const bubbles = await page.$$('article.turn.assistant .bubble')
      const reply = (await bubbles.at(-1).textContent()) ?? ''
      assert(reply && !reply.includes('Local worker error'), `Unexpected worker error reply on "${visitorMsg}": ${reply}`)
      return reply.trim()
    }

    // Exercise real multi-turn conversation in headless Chromium:
    //   1) Quantities -> 2) Comparison -> 3) Reversal ("Sorry, I got them backwards.") -> 4) Confirmation ("Yes. So which was longer?")
    //   -> 5) Public KB question after told quantities ("What is the capital of Peru?") -> 6) Justified abstention ("And where did I have better food?")
    const transcriptTrace = []
    const r1 = await sendChatTurn('I spent three nights in Bergen and six in Cork.')
    transcriptTrace.push({say: 'I spent three nights in Bergen and six in Cork.', reply: r1})

    if (expectTrained) {
      const r2 = await sendChatTurn('Which one did I stay in longer?')
      transcriptTrace.push({say: 'Which one did I stay in longer?', reply: r2})
      assert(/cork/i.test(r2), `Expected "Cork" before reversal, got: ${r2}`)

      const r3 = await sendChatTurn('Sorry, I got them backwards.')
      transcriptTrace.push({say: 'Sorry, I got them backwards.', reply: r3})
      assert(/do you mean/i.test(r3), `Expected confirmation offer on reversal, got: ${r3}`)

      const r4 = await sendChatTurn('Yes. So which was longer?')
      transcriptTrace.push({say: 'Yes. So which was longer?', reply: r4})
      assert(/bergen/i.test(r4), `Expected "Bergen" after accepting reversal, got: ${r4}`)

      const r5 = await sendChatTurn('What is the capital of Peru?')
      transcriptTrace.push({say: 'What is the capital of Peru?', reply: r5})
      assert(/lima/i.test(r5), `Expected "Lima" on public KB question after told quantities, got: ${r5}`)

      const r6 = await sendChatTurn('And between Bergen and Cork, where did I feel happier?')
      transcriptTrace.push({say: 'And between Bergen and Cork, where did I feel happier?', reply: r6})
      assert(
        /does not establish/i.test(r6) && /bergen/i.test(r6) && /cork/i.test(r6),
        `Expected justified compositional abstention on unestablished trip question, got: ${r6}`
      )
    }

    const replyText = transcriptTrace.at(-1)?.reply ?? r1

    // Toggle "How did you get that?" drawer on the latest reply
    const drawers = await page.$$('article.turn.assistant details.how-drawer summary')
    await drawers.at(-1).click()
    const panels = await page.$$('article.turn.assistant details.how-drawer .how-panel')
    const howText = (await panels.at(-1).textContent()) ?? ''
    assert(howText.includes('reader=syntacticChunker'), `Expected real syntacticChunker in provenance: ${howText}`)
    assert(howText.includes('op_ppl=') && howText.includes('slot_ppl='), `Expected separated op_ppl/slot_ppl VSA perplexity diagnostics in drawer: ${howText}`)

    // Click "New chat" and verify transcript resets to empty state
    await page.click('#new-chat-btn')
    await page.waitForSelector('#empty-state', {timeout: 10000})
    const turnsAfterReset = await page.$$('article.turn')
    assert.equal(turnsAfterReset.length, 0, 'Expected transcript to clear after New chat')

    // Assert zero errors and zero forbidden WebMeet archive downloads!
    assert.deepEqual(pageErrors, [], `Page errors detected: ${JSON.stringify(pageErrors)}`)
    assert.deepEqual(consoleErrors, [], `Console errors detected: ${JSON.stringify(consoleErrors)}`)
    assert.deepEqual(failedResponses, [], `HTTP 4xx/5xx responses detected: ${JSON.stringify(failedResponses)}`)

    for (const reqUrl of networkRequests) {
      for (const forbidden of FORBIDDEN_ARCHIVES) {
        assert(!reqUrl.includes(forbidden), `Forbidden WebMeet asset requested by browser: ${reqUrl}`)
      }
    }

    const report = {
      ok: true,
      stagedDir,
      statusBadge: initialBadge,
      sampleReply: replyText,
      transcriptTrace,
      sampleDrawerProvenance: howText.slice(0, 320),
      totalNetworkRequests: networkRequests.length,
      downloadedAssets: networkRequests
        .filter(u => u.includes('/assets/'))
        .map(u => u.split('/nlu-demo/vsaLLM/')[1] ?? u),
      pageErrors: pageErrors.length,
      consoleErrors: consoleErrors.length,
      failedResponses: failedResponses.length,
      forbiddenArchiveRequests: 0
    }
    console.log(JSON.stringify(report, null, 2))
  } finally {
    if (browser) await browser.close()
    server.close()
  }
}

await main()
