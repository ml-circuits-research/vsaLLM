import {test} from 'node:test'
import assert from 'node:assert/strict'
import {checkSource} from '../scripts/audit.mjs'
import {openSyntaxReader} from '../src/reading/reader.mjs'
import {openReader} from '../scripts/fit-assets.mjs'
import {frame} from '../src/models/vsaLLM/choices.mjs'

test('non-linguistic execution never routes text or returns an answer label',()=>{
  for (const example of ["words[1] === 'synthetic'", "text.match(/x/)", "return 'yes'", "const x=visitorText", "process.env.X"]) {
    assert.throws(()=>checkSource('src/execution/example.mjs',example))
  }
})
test('mandatory syntax model and parity between the serving and training reading',async()=>{
  await assert.rejects(openSyntaxReader(undefined,{allowTestChunker:true}),/Missing/)
  const {reader}=await openReader()
  const reading=reader.read('A leaf fell. A second leaf followed.')
  const opaque={...reading,text:'',visitorText:'',sourceText:''}
  const {resolve:unused,...original}=frame(reading)
  const {resolve:ignored,...blank}=frame(opaque)
  assert.deepEqual(blank,original)
  assert.deepEqual(reader.readWords(reading.text,reading.words,reading.gaps).chunks,reading.chunks)
})

test('reading controls only withhold model outputs and always invoke the same reader',async()=>{
  const {syntaxView}=await import('../scripts/circuit-runtime.mjs')
  const calls=[]
  const raw={words:['A','B'],gaps:['',' ','.'],chunks:[{kind:'nominal',first:0,last:1}],wires:['private']}
  const reader={read(text){calls.push(text);return raw}}
  const full=syntaxView(reader,'full').read('A B.')
  assert.deepEqual(full,raw)
  const {words,gaps}=raw
  assert.deepEqual(syntaxView(reader,'boundaries').read('A B.'),{words,gaps,chunks:[{first:0,last:1}]})
  assert.deepEqual(syntaxView(reader,'tokens').read('A B.'),{words,gaps,chunks:[]})
  assert.deepEqual(calls,['A B.','A B.','A B.'])
  assert.throws(()=>syntaxView(reader,'unexpected'))
})
