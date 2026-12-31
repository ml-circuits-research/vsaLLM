// No model is run by this check. A changed runtime requires an explicit,
// reviewed lock diff. Nothing in inference reads or regenerates this lock.
import assert from 'node:assert/strict'
import {readdirSync, readFileSync, realpathSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {fitKey} from '../training/cache.mjs'
import {REPO_ROOT} from './workspace-root.mjs'

export function checkSource(file, text) {
  if (file.startsWith('src/vendor/nlu/')) return
  assert.doesNotMatch(text,/\b(?:visitorText|sourceText|joinedLow|expectedVerdict|goldAnswers|rivalAnswers|sourceItemId)\b/,file)
  assert.doesNotMatch(text,/\b(?:process|fetch|require|Worker|Function|eval)\s*[.(]|['"]node:|\.\s*(?:test|exec|match(?:All)?|split)\s*\(|\bRegExp\b/,file)
  assert.doesNotMatch(text,/\b(?:words|tokens)\s*\[[^\]]+\]\s*[!=]==?\s*['"][a-zA-Z]/,file)
  if (file.startsWith('src/execution/')) {
    assert.doesNotMatch(text,/\b(?:reply|verdict|utterance|rawText|intent|readerInput|wordsOf)\b[^\n]*[=(]|['"](?:yes|no|unknown|decline)['"]/,file)
  }
}
export function runtimeFiles() {
  const {files}=fitKey({entries:['scripts/circuit-runtime.mjs'],inputs:{purpose:'audit'}})
  const entries=Object.keys(files)
  const infrastructure=['circuit-runtime','workspace-root','fit-assets','load-catalog'].map(s=>'scripts/'+s+'.mjs')
  assert.deepEqual(entries.filter(k=>!k.startsWith('src/')).sort(),infrastructure.sort())
  const root=join(REPO_ROOT,'src')
  for (const name of readdirSync(root,{recursive:true,withFileTypes:true})) {
    if (name.isDirectory()) continue
    const path=join(name.parentPath,name.name)
    assert.equal(path,realpathSync(path))
    const file=path.slice(REPO_ROOT.length+1)
    assert(file in files, 'Unreachable or unexpected runtime source '+file)
    checkSource(file,readFileSync(path,'utf8'))
  }
  return files
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href===import.meta.url) {
  const files=runtimeFiles()
  if (process.argv.includes('--print')) console.log(JSON.stringify(files,null,2))
  else {
    assert.deepEqual(files,JSON.parse(readFileSync(new URL('./runtime-lock.json',import.meta.url))),
      'Review changes in the complete runtime graph before accepting a new lock')
    console.log('Verified '+Object.keys(files).length+' runtime modules')
  }
}
