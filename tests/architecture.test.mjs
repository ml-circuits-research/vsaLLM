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
