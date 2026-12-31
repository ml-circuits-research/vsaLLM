import {loadChunker} from '../vendor/nlu/chunker.mjs'

export async function openSyntaxReader(bytes, {wasm}={}) {
  if (!bytes?.byteLength) throw Error('Missing syntacticChunker weights')
  const chunker=await loadChunker(bytes, {wasm})
  return {readerName:'syntacticChunker', readerByteLength:bytes.byteLength,
    read:text=>chunker.read(text),readWords:(text,words,gaps)=>chunker.readWords(text,words,gaps)}
}
