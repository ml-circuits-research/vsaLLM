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

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolve(ROOT, '..')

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

    // Send a multi-part message in the UI and verify reply bubble + "How did you get that?" drawer
    await page.fill('#message-input', 'I spent three nights in Bergen and six in Cork.')
    await page.click('#send-btn')
    await page.waitForSelector('article.turn.assistant .bubble', {timeout: 15000})

    const replyText = await page.textContent('article.turn.assistant .bubble')
    assert(replyText && !replyText.includes('Local worker error'), `Unexpected worker error reply: ${replyText}`)

    // Toggle "How did you get that?" drawer
    await page.click('article.turn.assistant details.how-drawer summary')
    const howText = await page.textContent('article.turn.assistant details.how-drawer .how-panel')
    assert(howText.includes('reader=syntacticChunker'), `Expected real syntacticChunker in provenance: ${howText}`)
    assert(howText.includes('ppl='), `Expected VSA perplexity diagnostics in drawer: ${howText}`)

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
      sampleDrawerProvenance: howText.slice(0, 240),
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
