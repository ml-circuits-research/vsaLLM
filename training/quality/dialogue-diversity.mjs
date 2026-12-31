// Offline diagnostics only. No action, answer, mask or position is a model input.
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'

const bump = (map, key) => map.set(key, (map.get(key) ?? 0) + 1)
const share = (count, total) => total ? count / total : null
const sorted = map => [...map].sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)

function frequencies(histogram) {
  let total = 0, largest = 0, repeatedRows = 0
  for (const count of histogram.values()) {
    total += count
    largest = Math.max(largest, count)
    if (count > 1) repeatedRows += count
  }
  return {distinct: histogram.size, repeatedRows, largest, largestShare: share(largest, total)}
}

function describe(row, vocab) {
  if (!row.turns?.length || row.turns.some(t => typeof t?.say !== 'string' || !t.say.trim())) {
    throw new Error('Missing dialogue wording')
  }
  if (typeof row.action !== 'string' || !row.action || typeof row.sourceDataset !== 'string' ||
      !row.sourceDataset || row.group == null || row.group === '') throw new Error('Missing label or source group')
  if (row.answer != null && typeof row.answer !== 'string') throw new Error('Expected a string or null answer')
  const tokenize = s => wordsOf(s.normalize('NFKC').toLowerCase()).map(({text}) => {
    if (!vocab.ids.has(text)) {
      const id = vocab.ids.size + 1
      vocab.ids.set(text, id)
      if (Number.isFinite(Number(text))) vocab.numbers.add(id)
    }
    return vocab.ids.get(text)
  })
  const turns = row.turns.map(t => tokenize(t.say))
  const answer = row.answer == null ? null : tokenize(row.answer)
  const last = turns.length - 1
  const firstTurn = new Map(), shared = new Set()
  for (const [t, tokens] of turns.entries()) {
    for (const token of tokens) {
      if (!firstTurn.has(token)) firstTurn.set(token, t)
      else if (firstTurn.get(token) !== t) shared.add(token)
    }
  }

  // Whole-token, case-insensitive matches within one turn. Preserve all
  // alternatives, including overlaps. A match is not proof of support.
  const positions = []
  let inFinalTurn = false
  const answerTokens = turns.map((tokens, t) => {
    const covered = new Set()
    if (answer?.length) {
      for (let i = 0; i + answer.length <= tokens.length; i++) {
        if (tokens[i] !== answer[0] || !answer.every((a, j) => tokens[i + j] === a)) continue
        if (t === last) inFinalTurn = true
        else positions.push([last - t, i, answer.length])
        for (let j = 0; j < answer.length; j++) covered.add(i + j)
      }
    }
    return covered
  })
  // Equality across turns is a proxy. It also hides repeated grammar words,
  // misses aliases and singletons, and does not resolve a name or pronoun.
  const aliases = new Map()
  const numberMasked = turns.map(tokens => tokens.map(id => vocab.numbers.has(id) ? 0 : id))
  const sharedMasked = numberMasked.map(tokens => tokens.map(id => {
    if (!shared.has(id)) return id
    if (!aliases.has(id)) aliases.set(id, -aliases.size - 1)
    return aliases.get(id)
  }))
  const answerMasked = sharedMasked.map((tokens, t) => tokens.map((id, i) =>
    answerTokens[t].has(i) ? null : id))
  const roles = new Map()
  const question = numberMasked[last].map(id => {
    if (!shared.has(id)) return id
    if (!roles.has(id)) roles.set(id, -roles.size - 1)
    return roles.get(id)
  })
  return {
    lastTurn: JSON.stringify(turns[last]), lastTurnSharedMasked: JSON.stringify(question),
    normalized: JSON.stringify(turns), numberMasked: JSON.stringify(numberMasked),
    sharedMasked: JSON.stringify(sharedMasked), answerMasked: JSON.stringify(answerMasked),
    group: JSON.stringify([row.sourceDataset, row.group]),
    answer: answer == null ? null : JSON.stringify(answer), unmatchable: answer?.length === 0,
    positions, inFinalTurn
  }
}

function aggregate() {
  const forms = {lastTurn: new Map(), lastTurnSharedMasked: new Map(), normalized: new Map(), numberMasked: new Map(), sharedMasked: new Map(), answerMasked: new Map()}
  const groups = new Map(), answers = new Map(), shapes = new Map()
  const evidence = {noAnswer: 0, noAnswerTokens: 0, earlierOnly: 0, finalOnly: 0, both: 0,
    absent: 0, uniqueEarlier: 0, multipleEarlier: 0}
  let rows = 0
  return {
    add(example) {
      rows++
      for (const key of Object.keys(forms)) bump(forms[key], example[key])
      bump(groups, example.group)
      if (example.answer == null) { evidence.noAnswer++; return }
      if (example.unmatchable) { evidence.noAnswerTokens++; return }
      bump(answers, example.answer)
      if (!example.positions.length) {
        if (example.inFinalTurn) evidence.finalOnly++
        else evidence.absent++
        return
      }
      if (example.inFinalTurn) evidence.both++
      else evidence.earlierOnly++
      if (example.positions.length === 1) evidence.uniqueEarlier++
      else evidence.multipleEarlier++
      // Shape = all [turns back from final turn, zero-based token offset,
      // span length] triples. Its denominator is rows with earlier matches.
      bump(shapes, JSON.stringify(example.positions))
    },
    summary() {
      return {rows, groups: frequencies(groups),
        prompts: Object.fromEntries(Object.entries(forms).map(([k, v]) => [k, frequencies(v)])),
        answers: frequencies(answers), evidence: {...evidence, positionShapes: frequencies(shapes)}}
    }
  }
}

// Group by the existing supervised action only. The final turn is treated as
// the current request, even when the source places evidence in that turn.
export function dialogueDiversity(rows) {
  const all = aggregate(), actions = new Map(), sources = new Map()
  const vocab = {ids: new Map(), numbers: new Set()}
  for (const row of rows) {
    const example = describe(row, vocab)
    all.add(example)
    if (!actions.has(row.action)) actions.set(row.action, aggregate())
    actions.get(row.action).add(example)
    if (!sources.has(row.sourceDataset)) sources.set(row.sourceDataset, new Map())
    bump(sources.get(row.sourceDataset), row.action)
  }
  return {...all.summary(),
    byAction: Object.fromEntries(sorted(actions).map(([k, v]) => [k, v.summary()])),
    actionsBySource: Object.fromEntries(sorted(sources).map(([k, v]) => [k, Object.fromEntries(sorted(v))]))}
}
