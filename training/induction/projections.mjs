// Infer a field projection only from the cited training records. Keep the
// intersection of compatible slots and discard the text and values.
export const signature=({source,field,direction})=>JSON.stringify([source,field,direction])

export async function learnProjections(rows,kb) {
  const groups=new Map()
  const counts={examples:0,unavailable:0,inconsistent:0,unresolved:0}
  for (const row of rows) {
    if (row.split!=='train'||row.action!=='lookup'||!row.lookup.field) continue
    counts.examples++
    const {lookup,answer,evidenceId}=row
    const key=signature(lookup)
    if (!groups.has(key)) groups.set(key,{slots:null,records:new Set()})
    const group=groups.get(key)
    const hit=await kb.find(lookup.query,lookup.source)
    const record=hit.status==='found' && !hit.degraded &&
      hit.records.find(r=>r.id===evidenceId && r.source)
    if (!record || answer==null) {counts.unavailable++;continue}
    const slots=Object.entries(record.fields).filter(([,values])=>[values].flat().some(value=>
      value!=null && typeof value!=='object' && String(value).trim()===String(answer).trim())).map(([name])=>name)
    if (!slots.length) counts.inconsistent++
    group.slots=group.slots===null ? slots : group.slots.filter(k=>slots.includes(k))
    group.records.add(record.id)
  }
  const bindings=new Map()
  const support=[]
  for (const [key,{slots,records}] of groups) {
    const resolved=slots?.length===1
    if (resolved) bindings.set(key,slots[0])
    else counts.unresolved++
    support.push({signature:JSON.parse(key),slot:resolved?slots[0]:null,records:records.size})
  }
  return {bindings,coverage:{...counts,support}}
}
