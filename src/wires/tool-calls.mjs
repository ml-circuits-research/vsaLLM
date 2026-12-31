// The legal actions exposed to the conversation model. This vocabulary
// has no access to message text or expected answers. It does not pick a tool.
export function legalActions({hasHistory,knowledge,updates,collections,completed}) {
  const actions = ['stop','assert','query']
  if (hasHistory) actions.push('recall','solveHistory')
  actions.push('solve')
  if (knowledge) actions.push('lookup')
  if (updates) actions.push('update')
  if (collections) actions.push('solveRelation')
  // A write enumerates its own full set of bindings. Reissuing that same
  // whole-turn operation would duplicate a transaction. STOP competes with
  // every remaining legal continuation, including other kinds of writes.
  return actions.filter(a=>!completed.includes(a))
}
