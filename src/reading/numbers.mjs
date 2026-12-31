// SOP language inputs are already tokenized. A literal is either a finite
// decimal token or a cardinal supplied by the shared syntactic vocabulary.
import {numberOf} from '../vendor/nlu/words.mjs'

export function parseNumberToken(token) {
  if (typeof token==='number') return Number.isFinite(token) ? token : null
  if (typeof token!=='string' || !token.trim()) return null
  const n=Number(token)
  if (Number.isFinite(n)) return n
  const entry=numberOf(token)
  return entry && ['cardinal','numeral'].includes(entry.kind) && Number.isFinite(entry.value)
    ? entry.value : null
}
