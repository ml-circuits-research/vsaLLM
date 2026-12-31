// Sparse block VSA. Each block binds a role and value by circular shift,
// combines bindings by addition, and reads a learned linear preference.
// This module has no vocabulary of actions, language or problem types.
import {seed} from './encoder.mjs'

function mix(x) {
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d)
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b)
  return (x ^ (x >>> 16)) >>> 0
}

export function encodeChoice(pairs, {blocks, width}) {
  const vector = new Int32Array(pairs.length * blocks)
  let offset = 0
  for (const [role, value] of pairs) {
    const r = seed('r' + role)
    const v = seed('v' + value)
    for (let i = 0; i < blocks; i++) {
      const a = mix(r + i)
      const b = mix(v + i)
      const index = 1 + width * i + ((a + b) % width)
      vector[offset++] = (a ^ b) < 0 ? -index : index
    }
  }
  return vector
}

export function scoreVector(vector, weights) {
  let sum = 0
  for (const x of vector) sum += x > 0 ? weights[x - 1] : -weights[-x - 1]
  return sum / Math.sqrt(vector.length || 1)
}

export function choose(model, alternatives) {
  if (!alternatives.length) throw Error('Decision requires alternatives')
  const scores = alternatives.map(pairs => scoreVector(encodeChoice(pairs, model), model.weights))
  let best = 0
  for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i
  if (!Number.isFinite(scores[best])) throw Error('Non-finite policy score')
  return {best, scores}
}
