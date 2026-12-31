// Train a sparse VSA memory with grouped softmax. Equivalent choices share
// probability mass. The aggregate target is independent of reference order.
import assert from 'node:assert/strict'
import {encodeChoice, scoreVector} from '../src/models/common/choice-memory.mjs'

function normalize(xs) {
  const max = Math.max(...xs)
  const exps = xs.map(x => Math.exp(x - max))
  const sum = exps.reduce((a, b) => a + b)
  return exps.map(p => p / sum)
}

export function fitChoices(rows, {seed = 731, passes = 8, rate = 0.12,
    width = 65536, blocks = 4, maxSteps = Infinity} = {}) {
  const weights = new Float32Array(width * blocks)
  const squares = new Float32Array(weights.length)
  const model = {blocks, width, weights}
  const samples = Array.from(rows, ({alternatives, targets}) => {
    assert(targets.length && targets.every(t => t >= 0 && t < alternatives.length))
    return {vectors: alternatives.map(features => encodeChoice(features, model)), targets: new Set(targets)}
  })
  assert(samples.length > 0)
  let state = seed, steps = 0
  const history = []
  for (let pass = 0; pass < passes && steps < maxSteps; pass++) {
    for (let i = samples.length - 1; i > 0; i--) {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0
      const j = Math.floor(state * (i + 1) / 4294967296)
      const tmp = samples[j]
      samples[j] = samples[i]
      samples[i] = tmp
    }
    let n = 0, right = 0, loss = 0
    for (const {vectors, targets} of samples) {
      if (steps >= maxSteps) break
      const logits = vectors.map(v => scoreVector(v, weights))
      const probs = normalize(logits)
      const desired = normalize(logits.map((v, i) => targets.has(i) ? v : -Infinity))
      right += Number(targets.has(logits.indexOf(Math.max(...logits))))
      loss -= Math.log([...targets].reduce((s, j) => s + probs[j], 0))
      const gradients = new Map()
      for (const [i, vector] of vectors.entries()) {
        const g = (desired[i] - probs[i]) / Math.sqrt(vector.length || 1)
        for (const x of vector) {
          const k = Math.abs(x) - 1
          gradients.set(k, (gradients.get(k) ?? 0) + (x > 0 ? g : -g))
        }
      }
      for (const [k, g] of gradients) {
        squares[k] += g * g
        weights[k] += rate * g / Math.sqrt(1e-6 + squares[k])
      }
      steps++
      n++
    }
    assert(Number.isFinite(loss))
    history.push({pass: pass + 1, n, right, meanLoss: loss / n})
  }
  return {model, history, steps, settings: {seed, passes, rate, width, blocks}}
}
