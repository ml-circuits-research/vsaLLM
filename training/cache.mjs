// Reuse completed fits only. Callers still validate all external inputs and
// supply their digests (including other models, browser assets and datasets).
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import fs from 'node:fs'
import {isBuiltin} from 'node:module'
import {relative, resolve, sep} from 'node:path'
import {fileURLToPath, pathToFileURL} from 'node:url'
import vm from 'node:vm'
import {gunzipSync} from 'node:zlib'
import {REPO_ROOT} from '../scripts/workspace-root.mjs'

const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const self = fileURLToPath(import.meta.url)

function stable(x) {
  if (Array.isArray(x)) return [...x].map(stable)
  if (x === null || ['boolean','string'].includes(typeof x) || Number.isFinite(x)) return x
  if (typeof x !== 'object' || ![Object.prototype,null].includes(Object.getPrototypeOf(x))) {
    throw Error('Fit identity requires plain JSON values')
  }
  return Object.fromEntries(Object.keys(x).sort().map(k => [k, stable(x[k])]))
}

function graph(root, entries) {
  // Node exposes its own static import parser behind a flag. One short-lived
  // process per graph when needed. Never link or execute any inspected module.
  if (!vm.SourceTextModule) {
    return JSON.parse(execFileSync(process.execPath,
      ['--experimental-vm-modules','--no-warnings',self,'--module-graph'],
      {input:JSON.stringify([root,entries]),stdio:'pipe'}))
  }
  const files = new Map()
  function visit(file) {
    const key = relative(root,file).split(sep).join('/')
    if (files.has(key)) return
    if (!file.startsWith(root+sep) || !/\.m?js$/.test(file) || fs.realpathSync(file) !== file) {
      throw Error('Expected a local JS module: '+key)
    }
    const bytes = fs.readFileSync(file)
    const source = bytes.toString('utf8')
    // Deliberately conservative for trusted ESM sources. A false positive
    // disables reuse. This is not a sandbox for arbitrary JavaScript.
    if (/\b(?:import|require|createRequire|eval|Function|Worker|getBuiltinModule|compileFunction|runIn(?:This|New)?Context)\s*[(\/]/.test(source)) {
      throw Error('Untracked dynamic code in '+key)
    }
    files.set(key,sha(bytes))
    const mod = new vm.SourceTextModule(source)
    for (const name of mod.moduleRequests?.map(r=>r.specifier) ?? mod.dependencySpecifiers) {
      if (isBuiltin(name)) continue
      if (!/^\.{1,2}\//.test(name)) throw Error('Untracked import in '+key)
      visit(fileURLToPath(new URL(name,pathToFileURL(file))))
    }
  }
  for (const entry of entries) visit(resolve(root,entry))
  return Object.fromEntries(files)
}

if (process.argv[1] === self && process.argv[2] === '--module-graph') {
  process.stdout.write(JSON.stringify(graph(...JSON.parse(fs.readFileSync(0)))))
}

export function fitKey({root=REPO_ROOT, entries, inputs, options={}}) {
  if (!Array.isArray(entries) || !entries.length ||
      !inputs || typeof inputs !== 'object' || !Object.keys(inputs).length) {
    throw Error('Fit identity needs entry modules and input hashes')
  }
  root = fs.realpathSync(root)
  const paths = [...new Set(entries.map(e => relative(root,resolve(root,e))))].sort()
  const detail = stable({entries:paths,files:graph(root,paths),inputs,options,node:process.version})
  return {sha256:sha(JSON.stringify(detail)),...detail}
}

export function reusableFit(folder,key) {
  try {
    const {sha256,...detail} = key
    if (!detail.files || !detail.inputs || sha(JSON.stringify(stable(detail))) !== sha256) return false
    function read(name) {
      const path = resolve(folder,name)
      if (!path.startsWith(resolve(REPO_ROOT,'runs')+sep) || fs.realpathSync(path) !== path ||
          !fs.statSync(path).isFile()) throw Error('Invalid run path')
      return fs.readFileSync(path)
    }
    const report = JSON.parse(read('results.json'))
    if (report.trial !== false || report.provenance.fitKey.sha256 !== sha256) return false
    const archive = read('pilot.json.gz')
    if (report.profile.bytes !== archive.length || report.profile.sha256 !== sha(archive)) return false
    const {provenance,model,library} = JSON.parse(gunzipSync(archive))
    return provenance.fitKey.sha256 === sha256 &&
      JSON.stringify(stable(provenance.fitKey)) === JSON.stringify(stable(key)) &&
      JSON.stringify(stable(provenance)) === JSON.stringify(stable(report.provenance)) &&
      Array.isArray(library) && Array.isArray(model.weights) && model.weights.length > 0 &&
      model.weights.length === model.blocks * model.width && model.weights.every(Number.isFinite)
  } catch {
    // Missing, legacy, incomplete or corrupt artifacts are cache misses.
    return false
  }
}
