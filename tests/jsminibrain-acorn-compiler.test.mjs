// Unit Tests for Offline `acorn` JS-AST -> `js-ir` SOPLang Compiler (`tests/jsminibrain-acorn-compiler.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'
import {compileJavaScriptToSop} from '../training/compile-js-ast-to-sop.mjs'
import {parseProgramFromSop} from '../src/jsminibrain/ir.mjs'
import {verifyDecompositionReplay} from '../src/jsminibrain/decompose.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const SCHEMA_MJS_PATH = resolve(SOPWORLDS, 'soplang-nlu/lib/schema.mjs')

test('acorn JS-AST -> js-ir compiler produces valid checkCircuit .sop wires with 100% 3-way replay equivalence', async () => {
  const {loadSchema, checkCircuit} = await import(SCHEMA_MJS_PATH)
  const jsIrSchema = loadSchema(readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/js-ir/schema.sop'), 'utf8'))

  const cases = [
    {
      name: 'imperative for-loop with early return (isPrime)',
      js: `
        export function solve(n) {
          if (n < 2) return false;
          for (let d = 2; d * d <= n; d++) {
            if (n % d === 0) return false;
          }
          return true;
        }
      `,
      tests: [
        {inputs: [1], output: false},
        {inputs: [2], output: true},
        {inputs: [17], output: true},
        {inputs: [21], output: false}
      ]
    },
    {
      name: 'multi-variable while loop (Euclidean gcd + step count)',
      js: `
        export function solve(a, b) {
          let x = Math.abs(a);
          let y = Math.abs(b);
          while (y !== 0) {
            const r = x % y;
            x = y;
            y = r;
          }
          return x;
        }
      `,
      tests: [
        {inputs: [48, 18], output: 6},
        {inputs: [7, 13], output: 1}
      ]
    },
    {
      name: 'lexical closure filter + map + reduce pipeline',
      js: `
        export function solve(nums, k) {
          return nums
            .filter(x => x >= k)
            .map(x => x * 2)
            .reduce((acc, x) => acc + x, 0);
        }
      `,
      tests: [
        {inputs: [[1, 5, 3, 8], 4], output: 26},
        {inputs: [[1, 2], 5], output: 0}
      ]
    },
    {
      name: 'imperative dict frequency accumulator + regex matchAll',
      js: `
        export function solve(text) {
          const words = text.toLowerCase().match(/[a-z]+/g);
          let freq = {};
          for (const w of words) {
            freq[w] = (freq[w] ?? 0) + 1;
          }
          return freq;
        }
      `,
      tests: [
        {inputs: ['Red blue RED!'], output: {red: 2, blue: 1}}
      ]
    },
    {
      name: '1D dynamic programming array update (arr[i] = val)',
      js: `
        export function solve(n) {
          if (n <= 1) return n;
          let dp = [0, 1];
          for (let i = 2; i <= n; i++) {
            dp.push(dp[i - 1] + dp[i - 2]);
          }
          return dp[n];
        }
      `,
      tests: [
        {inputs: [0], output: 0},
        {inputs: [1], output: 1},
        {inputs: [8], output: 21}
      ]
    }
  ]

  for (const c of cases) {
    const sop = compileJavaScriptToSop(c.js)
    const findings = checkCircuit(sop, jsIrSchema, {order: true, complete: true})
    assert.deepEqual(findings, [], `checkCircuit errors on ${c.name}: ${JSON.stringify(findings)}\n${sop}`)
    const prog = parseProgramFromSop(sop)
    const replay = await verifyDecompositionReplay(prog, c.tests)
    assert.equal(replay.ok, true, `Replay failed on ${c.name}: ${JSON.stringify(replay)}`)
    assert.equal(replay.previewNativeParity, true)
    assert.equal(replay.readableJsParity, true)
  }
})
