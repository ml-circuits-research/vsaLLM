// Legacy dataset batch label mapper (`training/batch-contract.mjs`) — vsaLLM-proposal.md §6.3.
// Kept inside `training/` (outside browser `src/`) so browser runtime bundles carry zero
// legacy WebMeet operation strings.

import {VSA_LLM_OPS} from '../src/tools/menu.mjs'

const SLOT_PREFIX_DEFAULTS = Object.freeze({
  'tool.reason-calc': {op: 'calcop.'},
  'tool.reason-scope': {mode: 'scope.'},
  'tool.reason-assert': {rel: 'rel.', polarity: 'mod.', weight: 'wt.'},
  'tool.reason-kb': {domain: 'kbdom.', rel: 'rel.'},
  'tool.reason-query': {op: 'rop.', rel: 'rel.'},
  'tool.reason-render': {format: 'rout.'},
  'tool.knowledge-find': {source: 'knowledge.'},
  'tool.knowledge-get': {field: 'kb.', direction: 'direction.'}
})

function ensurePrefixedArgs(type, rawArgs) {
  const out = {...rawArgs}
  const map = SLOT_PREFIX_DEFAULTS[type]
  if (!map) return out
  for (const [slot, pref] of Object.entries(map)) {
    const v = out[slot]
    if (typeof v === 'string' && v.trim() && v !== 'arg.none' && !v.startsWith(pref)) {
      out[slot] = pref + v.trim()
    }
  }
  return out
}

export function mapLegacyBatchCall(rawCall) {
  if (!rawCall || typeof rawCall.type !== 'string') {
    return {supported: false, reason: 'malformed-call'}
  }
  const {type, args = {}} = rawCall
  if (type === 'tool.draw-sketch') return {supported: false, reason: 'story-sketch-excluded'}
  if (type.startsWith('tool.draw-')) return {supported: false, reason: 'diagram-tool-excluded'}
  if (type === 'tool.profile-infer' || type.startsWith('tool.profile-')) {
    return {supported: false, reason: 'personality-profiling-excluded'}
  }
  if (type === 'tool.reason-render' && String(args.format ?? '').endsWith('proof_graph')) {
    return {supported: false, reason: 'proof-graph-excluded'}
  }
  if (type === 'tool.dialog-say' && String(args.topic ?? '').replace(/^topic\./, '') === 'drawing') {
    return {supported: false, reason: 'drawing-topic-excluded'}
  }

  // frame-confirm compares a proposed value and reports yes/no/unknown.
  // session-recall has no comparison argument, and a confirmation must never write.
  if (type === 'tool.frame-confirm') return {supported: false, reason: 'unsupported-op:tool.frame-confirm'}
  if (type === 'tool.frame-set') {
    return {
      supported: true,
      call: {
        type: 'tool.session-remember',
        args: {
          subject: args.subject ?? 'party.user',
          field: args.field,
          value: args.value,
          ...(args.role ? {role: args.role} : {}),
          ...(args.unit ? {unit: args.unit} : {})
        }
      }
    }
  }
  if (type === 'tool.frame-lookup') {
    return {
      supported: true,
      call: {
        type: 'tool.session-recall',
        args: {
          subject: args.subject ?? 'party.user',
          field: args.field,
          ...(args.role ? {role: args.role} : {})
        }
      }
    }
  }
  if (VSA_LLM_OPS.includes(type)) {
    return {supported: true, call: {type, args: ensurePrefixedArgs(type, args)}}
  }
  return {supported: false, reason: 'unsupported-op:' + type}
}
