// One learned conversation policy. A menu describes legal continuations,
// never which words to look for. Only Reading supplies linguistic information.
import {goalView} from './specialists.mjs'
import {shapeOf} from '../vendor/nlu/chunker.mjs'

const bind = (role,keys) => keys.map(k=>[role,k])
function menu(role,actions,keys) {
  return {candidates:actions,alternatives:actions.map(action=>bind(role+'/'+action,keys))}
}

export function frame(reading) {
  const {words,chunks,gaps} = reading
  const {tokens,amounts:candidates} = goalView(reading)
  const amounts = candidates.filter(a=>!a.implicit)
  const slots = new Array(words.length)
  for (const chunk of chunks) slots.fill(chunk,chunk.first,chunk.last+1)
  return {words,chunks,gaps,tokens,amounts,slots,
    resolve:(first,last)=>words.slice(first,last+1).join(' ')}
}

export function intentChoices(history,current,{knowledge=false,updates=false,collections=false,completed=[]}={}) {
  const {tokens,amounts,slots,gaps} = current
  const past = history.flatMap(t=>t.reading.tokens)
  const keys = new Set(['bias','first='+!past.length,'now='+amounts.length,
    'given='+history.reduce((n,t)=>n+t.reading.amounts.length,0),'end='+gaps.at(-1)])
  for (const token of past) keys.add('prior='+token)
  for (const [i,token] of tokens.entries()) {
    const c = slots[i]
    keys.add('word='+token)
    keys.add('at='+i+'/'+token)
    keys.add('pair='+tokens[i-1]+'/'+token)
    keys.add('class='+[c?.kind,c?.role,c?.form,c?.marker,c?.negated].join('/'))
    keys.add('repeat='+past.includes(token)+'/'+token)
  }
  const actions = ['stop','assert','query']
  if (past.length) actions.push('recall','solveHistory')
  actions.push('solve')
  if (knowledge) actions.push('lookup')
  if (updates) actions.push('update')
  if (collections) actions.push('solveRelation')
  // A write enumerates its own full set of bindings. Reissuing that same
  // whole-turn operation would duplicate a transaction. STOP competes with
  // every remaining legal continuation, including other kinds of writes.
  if (completed.length) {
    for (const kind of completed) keys.add('done='+kind)
    return menu('next',actions.filter(a=>!completed.includes(a)),[...keys])
  }
  return menu('act',actions,[...keys])
}

// Candidate references are generated uniformly from the exchange record.
// The start and end are chosen separately. A span cannot cross a turn.
export function recallChoices(history,current,anchor=null,state=[]) {
  const candidates = [null], role = anchor ? 'finish' : 'start'
  const alternatives = [[[role,'none']]]
  const request = new Set(current.tokens)
  for (const [turn,t] of history.entries()) {
    if (anchor && anchor.turn !== turn) continue
    const {words,tokens,slots} = t.reading
    const age = history.length-turn
    const matches = tokens.map(w=>request.has(w))
    const count = matches.filter(Boolean).length
    const links = state.filter(s=>s.turn===turn)
    for (let i=anchor?.index ?? 0; i<words.length; i++) {
      const c = slots[i]
      const from = anchor?.index ?? i
      const features = ['word='+tokens[i], 'shape='+shapeOf(words[i]), 'age='+age,
        'before='+tokens[i-1], 'after='+tokens[i+1], 'first='+i, 'last='+(words.length-i),
        'role='+c?.role, 'kind='+c?.kind, 'marker='+c?.marker, 'fromEnd='+(c?.last-i),
        'fromStart='+(i-c?.first), 'matches='+count, 'inQuestion='+matches[i],
        'boundary='+(i===c?.last)+'/'+(i===c?.first), 'length='+(i-from+1)]
      // All source spans stay eligible, including historical values. The
      // selector learns the relevance of a version to this particular query.
      for (const s of links) {
        if (from!==s.first || (anchor && i!==s.last)) continue
        features.push('active='+s.active,'changed='+(s.previous!==null),'field='+s.slot,
          'scope='+s.service,'stateSize='+(s.last-s.first+1))
        for (const w of request) features.push('ask='+w+'/'+s.slot,'version='+w+'/'+s.active)
      }
      if (anchor) {
        features.push('chunk='+(c===slots[from]),'size='+(c?.last-from),
          'start='+tokens[from]+'/'+(i-from),'left='+tokens[from-1]+'/'+(i-from))
      } else {
        for (const w of request) {
          features.push('cue='+w+'/'+tokens[i-1], 'position='+w+'/'+age, 'type='+w+'/'+shapeOf(words[i]))
        }
        for (let j=0;j<tokens.length;j++) if (matches[j]) features.push('shared='+(i-j))
      }
      candidates.push({turn,index:i})
      alternatives.push(bind(role,features))
    }
  }
  return {candidates,alternatives}
}

// Typed equality is a feature. The model can decline a reading, including
// one that shares participants with an assertion but reverses their roles.
export function responseChoices(action,{query,facts=[],derived=[],value,observation}={}) {
  const keys = new Set(['bias','after='+action,'available='+(value!=null),'question='+query?.rel])
  if (query) {
    for (const [source,rows] of [['direct',facts],['derived',derived]]) {
      for (const f of rows) {
        const pattern = ['rel','subject','object','prop'].map(k=>+(f[k]===query[k])).join('')
        const reverse = +(f.subject===query.object && f.object===query.subject)
        keys.add(source+'='+pattern+'/'+reverse)
        keys.add(query.rel+'='+pattern+'/'+reverse)
        keys.add('sign='+pattern+'/'+f.polarity)
        keys.add('pair='+f.rel+'/'+query.rel+'/'+pattern)
      }
    }
  }
  const predicate = typeof observation === 'boolean'
  if (predicate) keys.add('predicate='+observation)
  if (observation?.empty) keys.add('empty-result')
  const legal = ['stop','unknown']
  if (query || predicate) legal.push('yes','no')
  if (value!=null) legal.push('answer')
  return menu('response',legal,[...keys])
}
