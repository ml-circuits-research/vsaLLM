// Legacy dataset batch label mapper (`training/batch-contract.mjs`) — vsaLLM-proposal.md §6.3.
// Kept inside `training/` (outside browser `src/`) so browser runtime bundles carry zero
// legacy WebMeet operation strings.

import {VSA_LLM_OPS} from '../src/tools/menu.mjs'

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

  if (type === 'tool.frame-set' || type === 'tool.frame-confirm') {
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
    return {supported: true, call: {type, args: {...args}}}
  }
  return {supported: false, reason: 'unsupported-op:' + type}
}
