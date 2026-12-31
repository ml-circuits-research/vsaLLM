// Controlled experiment only. Each soplang-nlu segment receives the same
// policy and session. No scope is designated as a premise or a question.
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'

export function bySegment(session) {
  let turn = 0
  return {async turn(text) {
    const {segments} = readerInput(text,{segments:true})
    // Keep punctuation and list prefixes. Partition at the next start so
    // not a single character is dropped or introduced before inference.
    const parts = []
    const count = Math.max(segments.length,1)
    for (let i=0;i<count;i++) {
      const start = i ? segments[i].start : 0
      const end = segments[i+1]?.start ?? text.length
      const {reply,trace} = await session.turn(text.slice(start,end))
      if (typeof reply!=='string'||!trace) throw Error('Invalid segment response')
      parts.push({start,end,reply,trace})
    }
    return {reply:parts.map(p=>p.reply).filter(Boolean).join('\n'),
      trace:{turn:turn++,identity:parts[0].trace.identity,unit:'soplang-nlu/segment',parts}}
  }}
}
