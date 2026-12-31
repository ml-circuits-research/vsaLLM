import {parseNumberToken} from './numbers.mjs'

// Only soplang-nlu's emitted tokens and syntactic chunks are consumed here.
export function goalView({words, chunks}) {
  const amounts = []
  const tokens = words.map((word, index) => {
    const value = parseNumberToken(word)
    if (!Number.isFinite(value)) return word.toLowerCase()
    amounts.push({index, value})
    return '#'
  })
  const keys = new Set(['bias', 'arity=' + amounts.length])
  for (let i = 0; i < tokens.length; i++) {
    keys.add('lex=' + tokens[i])
    if (i) keys.add('pair=' + tokens[i - 1] + '/' + tokens[i])
  }
  for (const chunk of chunks) {
    const role = [chunk.kind, chunk.role, chunk.marker, chunk.form, chunk.negated].join('/')
    for (let i = chunk.first; i <= chunk.last; i++) keys.add(role + '=' + tokens[i])
  }
  return {tokens, amounts, keys:[...keys]}
}
