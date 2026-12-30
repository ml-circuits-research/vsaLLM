// Compositional `acorn`-Compiled JavaScript Algorithmic Curriculum Generator (`training/generate-jsminibrain-v2-corpus.mjs`).
// Offline build tool ONLY (`acorn` AST -> formal closed SOPLang `js-ir` `.sop` -> `checkCircuit` (`0` errors) ->
// 100.00% 3-way equivalence `SOPLang wires <-> clean readable JS <-> instrumented JS` -> canonical decomposition).
//
// Strictly ZERO inspection of `jsminibrain-dev`, sealed `MBPP 11..510`, or `MultiPL-E`!
// Enforces 0 5-word overlap against `jsminibrain-dev` prompts before emitting any record.

import assert from 'node:assert/strict'
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs'
import {resolve} from 'node:path'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'
import {compileJavaScriptToSop} from './compile-js-ast-to-sop.mjs'
import {parseProgramFromSop, serializeProgramToSop} from '../src/jsminibrain/ir.mjs'
import {openSyntaxReader, readProgrammingRequest} from '../src/jsminibrain/reading.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {exportProgramToJavaScript} from '../src/jsminibrain/exporter.mjs'
import {runCleanReadableJsStandalone, runProgramChecks} from '../src/jsminibrain/runner.mjs'
import {
  verifyDecompositionReplay,
  generateDraftCheckRepairTrajectories
} from '../src/jsminibrain/decompose.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const SCHEMA_MJS_PATH = resolve(SOPWORLDS, 'soplang-nlu/lib/schema.mjs')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const MBPP_PATH = resolve(SOPWORLDS, 'external-data/mbpp/mbpp.jsonl')

export function fiveGramsOfText(text) {
  const toks = String(text ?? '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean)
  const out = new Set()
  for (let i = 0; i + 5 <= toks.length; i++) {
    out.add(toks.slice(i, i + 5).join(' '))
  }
  return out
}

function hasAnyGramOverlap(text, bannedGrams) {
  for (const g of fiveGramsOfText(text)) {
    if (bannedGrams.has(g)) return true
  }
  return false
}

// Build compositional JS program templates across 14 core algorithmic families, each evaluated dynamically
// by `runCleanReadableJsStandalone` on diverse test inputs to produce 100%-ground-truth oracle I/O pairs!
function buildCompositionalSpecs() {
  const specs = []
  let seq = 0
  const add = (family, prompts, jsCode, testInputsList) => {
    for (const prompt of prompts) {
      seq++
      specs.push({
        id: `comp-v2-${String(seq).padStart(4, '0')}`,
        family,
        prompt,
        jsCode,
        testInputsList
      })
    }
  }

  // 1. Arithmetic, mensuration & numeric formulas
  for (const k of [2, 3, 4, 5, 7, 10]) {
    add(
      'arithmetic',
      [
        `Write a JavaScript function that multiplies a number by ${k} and adds 1.`,
        `Given an integer n, compute ${k} times n plus 1 in JavaScript.`
      ],
      `export function solve(n) { return n * ${k} + 1; }`,
      [[0], [3], [-2], [11]]
    )
    add(
      'arithmetic',
      [
        `Write a JavaScript function returning the remainder when n is divided by ${k}.`,
        `Compute n modulo ${k} as a non-negative remainder in JavaScript.`
      ],
      `export function solve(n) { return ((n % ${k}) + ${k}) % ${k}; }`,
      [[0], [k + 2], [2 * k + 1], [17]]
    )
    add(
      'arithmetic',
      [
        `Write a JavaScript function that computes floor division of n by ${k}.`
      ],
      `export function solve(n) { return Math.floor(n / ${k}); }`,
      [[0], [k], [2 * k + 1], [25]]
    )
  }

  add(
    'mensuration',
    [
      'Write a JavaScript function to compute the perimeter of a rectangle with side lengths a and b.',
      'Given width a and height b, return twice their sum in JavaScript.',
      'Calculate 2 * (a + b) for two numbers a and b in JavaScript.'
    ],
    'export function solve(a, b) { return 2 * (a + b); }',
    [[3, 5], [10, 2], [1, 1], [7, 4]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function to compute the area of a rectangle given length a and width b.',
      'Return the product of two numbers a and b in JavaScript.'
    ],
    'export function solve(a, b) { return a * b; }',
    [[3, 5], [10, 2], [0, 8], [7, 4]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function to compute the area of a triangle with base b and height h.',
      'Given base b and altitude h, return 0.5 * b * h in JavaScript.'
    ],
    'export function solve(b, h) { return 0.5 * b * h; }',
    [[6, 4], [10, 5], [3, 8], [7, 2]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function to compute the area of a trapezoid with parallel bases a, b and height h.',
      'Given bases a and b and altitude h, return 0.5 * (a + b) * h in JavaScript.'
    ],
    'export function solve(a, b, h) { return 0.5 * (a + b) * h; }',
    [[3, 5, 4], [2, 8, 6], [10, 10, 3]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function to compute the Euclidean hypotenuse for legs a and b.',
      'Given dx and dy, return Math.hypot(dx, dy) in JavaScript.'
    ],
    'export function solve(a, b) { return Math.hypot(a, b); }',
    [[3, 4], [5, 12], [0, 7], [8, 15]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function that computes the absolute difference between two numbers a and b.',
      'Given a and b, return |a - b| in JavaScript.'
    ],
    'export function solve(a, b) { return Math.abs(a - b); }',
    [[10, 3], [3, 10], [-4, 5], [7, 7]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function that converts an angle in degrees to radians using 180.',
      'Convert degrees d into radians d * Math.PI / 180 in JavaScript.'
    ],
    'export function solve(d) { return (d * Math.PI) / 180; }',
    [[0], [90], [180], [45]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function to compute the area of a circle of radius r.',
      'Given radius r, return Math.PI * r * r in JavaScript.'
    ],
    'export function solve(r) { return Math.PI * r * r; }',
    [[1], [2], [5], [0]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function that clamps x into the closed interval [lo, hi].',
      'Given x, lo, and hi, bound x below by lo and above by hi in JavaScript.'
    ],
    'export function solve(x, lo, hi) { return Math.min(Math.max(x, lo), hi); }',
    [[5, 0, 10], [-3, 0, 10], [15, 0, 10], [4, 4, 8]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function returning the arithmetic mean of two numbers a and b.',
      'Compute (a + b) / 2 for two numeric inputs a and b in JavaScript.'
    ],
    'export function solve(a, b) { return (a + b) / 2; }',
    [[4, 8], [1, 2], [-5, 5], [10, 20]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function returning the sum of the first n positive integers n * (n + 1) / 2.',
      'Given non-negative integer n, compute triangular number n * (n + 1) / 2 in JavaScript.'
    ],
    'export function solve(n) { return (n * (n + 1)) / 2; }',
    [[0], [1], [5], [10], [20]]
  )
  add(
    'mensuration',
    [
      'Write a JavaScript function returning the sum of squares from 1 to n using n * (n + 1) * (2 * n + 1) / 6.'
    ],
    'export function solve(n) { return (n * (n + 1) * (2 * n + 1)) / 6; }',
    [[0], [1], [3], [5]]
  )

  // 2. Number theory, divisibility & bitwise operations
  add(
    'number_theory',
    [
      'Write a JavaScript function returning true when integer n is even and false otherwise.',
      'Check whether an integer n is divisible by 2 in JavaScript.'
    ],
    'export function solve(n) { return n % 2 === 0; }',
    [[0], [4], [7], [12], [15]]
  )
  add(
    'number_theory',
    [
      'Write a JavaScript function returning true when non-negative integer n is odd.',
      'Test if a non-negative integer n leaves remainder 1 modulo 2 in JavaScript.'
    ],
    'export function solve(n) { return n % 2 !== 0; }',
    [[0], [1], [4], [9], [14]]
  )
  add(
    'number_theory',
    [
      'Write a JavaScript function checking whether integer a is divisible by non-zero integer b.',
      'Given integers a and b, return true if b divides a evenly in JavaScript.'
    ],
    'export function solve(a, b) { return a % b === 0; }',
    [[12, 3], [12, 5], [0, 7], [25, 5]]
  )
  add(
    'number_theory',
    [
      'Write a JavaScript function computing the greatest common divisor of two integers a and b.',
      'Return the Euclidean GCD of integers a and b in JavaScript.'
    ],
    `export function solve(a, b) {
      let x = Math.abs(a);
      let y = Math.abs(b);
      while (y !== 0) {
        const r = x % y;
        x = y;
        y = r;
      }
      return x;
    }`,
    [[48, 18], [7, 13], [0, 9], [100, 25]]
  )
  add(
    'number_theory',
    [
      'Write a JavaScript function testing whether an integer n is a prime number.',
      'Return true if integer n >= 2 has no divisor other than 1 and itself, else false.'
    ],
    `export function solve(n) {
      if (n < 2) return false;
      for (let d = 2; d * d <= n; d++) {
        if (n % d === 0) return false;
      }
      return true;
    }`,
    [[0], [1], [2], [3], [4], [17], [21], [29]]
  )
  add(
    'number_theory',
    [
      'Write a JavaScript function checking whether positive integer n is a power of 2.',
      'Return true when integer n > 0 satisfies (n & (n - 1)) === 0 in JavaScript.'
    ],
    'export function solve(n) { return n > 0 && (n & (n - 1)) === 0; }',
    [[0], [1], [2], [6], [8], [16], [18]]
  )
  for (const opInfo of [
    ['bitwise AND', '&'],
    ['bitwise OR', '|'],
    ['bitwise XOR', '^']
  ]) {
    add(
      'bitwise',
      [
        `Write a JavaScript function returning the ${opInfo[0]} of two integers a and b.`
      ],
      `export function solve(a, b) { return a ${opInfo[1]} b; }`,
      [[12, 10], [7, 3], [0, 15], [25, 19]]
    )
  }

  // 3. Digits & radix conversion
  add(
    'digits',
    [
      'Write a JavaScript function computing the sum of decimal digits of a non-negative integer n.',
      'Given non-negative integer n, add all its base-10 digits and return the sum.'
    ],
    `export function solve(n) {
      return [...String(Math.abs(n))].reduce((acc, ch) => acc + Number(ch), 0);
    }`,
    [[0], [7], [1234], [905]]
  )
  add(
    'digits',
    [
      'Write a JavaScript function counting how many decimal digits non-negative integer n has.',
      'Return the character length of integer n written in base 10.'
    ],
    'export function solve(n) { return String(Math.abs(n)).length; }',
    [[0], [9], [42], [10005]]
  )
  for (const radix of [2, 8, 16]) {
    add(
      'digits',
      [
        `Write a JavaScript function converting non-negative integer n to its base-${radix} string representation.`
      ],
      `export function solve(n) { return n.toString(${radix}); }`,
      [[0], [5], [15], [42]]
    )
    add(
      'digits',
      [
        `Write a JavaScript function parsing a base-${radix} digit string s into an integer.`
      ],
      `export function solve(s) { return Number.parseInt(s, ${radix}); }`,
      radix === 2 ? [['0'], ['101'], ['1111']] : radix === 8 ? [['0'], ['17'], ['77']] : [['0'], ['ff'], ['2a']]
    )
  }

  // 4. Array selection, slicing & k-th order statistics
  add(
    'selection',
    [
      'Write a JavaScript function returning the length of an array or string xs.',
      'Given sequence xs, return the number of elements in xs.'
    ],
    'export function solve(xs) { return xs.length; }',
    [[[]], [[1, 2, 3]], [['a', 'b']]]
  )
  add(
    'selection',
    [
      'Write a JavaScript function returning the first element of array xs, or null if xs is empty.',
      'Return index 0 of list xs or null when empty in JavaScript.'
    ],
    'export function solve(xs) { return xs.length > 0 ? xs[0] : null; }',
    [[[9, 4, 2]], [[]], [['x']]]
  )
  add(
    'selection',
    [
      'Write a JavaScript function returning the last element of array xs, or null if xs is empty.',
      'Given list xs, return its final element or null when xs has length 0.'
    ],
    'export function solve(xs) { return xs.length > 0 ? xs[xs.length - 1] : null; }',
    [[[9, 4, 2]], [[]], [['x']]]
  )
  add(
    'selection',
    [
      'Write a JavaScript function taking array xs and integer k and returning the first k elements.',
      'Return the prefix slice of length k from list xs in JavaScript.'
    ],
    'export function solve(xs, k) { return xs.slice(0, k); }',
    [[[1, 2, 3, 4, 5], 3], [[10, 20], 5], [[7, 8], 0]]
  )
  add(
    'selection',
    [
      'Write a JavaScript function dropping the first k elements of array xs and returning the rest.',
      'Return xs.slice(k) for array xs and start index k in JavaScript.'
    ],
    'export function solve(xs, k) { return xs.slice(k); }',
    [[[1, 2, 3, 4, 5], 2], [[10, 20], 0], [[7, 8], 5]]
  )
  add(
    'selection',
    [
      'Write a JavaScript function returning the sub-array of xs from index start up to end (exclusive).'
    ],
    'export function solve(xs, start, end) { return xs.slice(start, end); }',
    [[[10, 20, 30, 40, 50], 1, 4], [[1, 2, 3], 0, 2]]
  )
  for (const rank of [1, 2, 3]) {
    const ordWord = rank === 1 ? 'largest' : rank === 2 ? 'second largest' : 'third largest'
    const smallWord = rank === 1 ? 'smallest' : rank === 2 ? 'second smallest' : 'third smallest'
    add(
      'order_statistic',
      [
        `Write a JavaScript function returning the ${ordWord} distinct number in array xs, or null if fewer than ${rank} distinct values exist.`,
        `Find the rank-${rank} greatest unique value in numeric list xs (or null if unavailable).`
      ],
      `export function solve(xs) {
        const uniq = Array.from(new Set(xs)).sort((a, b) => b - a);
        return uniq.length >= ${rank} ? uniq[${rank - 1}] : null;
      }`,
      [[[4, 9, 2, 9, 7]], [[5, 5]], [[10, 20, 30, 40]]]
    )
    add(
      'order_statistic',
      [
        `Write a JavaScript function returning the ${smallWord} distinct number in array xs, or null if fewer than ${rank} distinct values exist.`
      ],
      `export function solve(xs) {
        const uniq = Array.from(new Set(xs)).sort((a, b) => a - b);
        return uniq.length >= ${rank} ? uniq[${rank - 1}] : null;
      }`,
      [[[4, 9, 2, 9, 7]], [[5, 5]], [[10, 20, 30, 40]]]
    )
  }
  add(
    'order_statistic',
    [
      'Write a JavaScript function returning the top k largest numbers from array xs in descending order.',
      'Given numeric list xs and count k, sort descending and return the first k items.'
    ],
    'export function solve(xs, k) { return [...xs].sort((a, b) => b - a).slice(0, k); }',
    [[[4, 1, 9, 3, 7], 2], [[5, 2, 8], 3], [[10], 1]]
  )
  add(
    'order_statistic',
    [
      'Write a JavaScript function returning the k smallest numbers from array xs in ascending order.'
    ],
    'export function solve(xs, k) { return [...xs].sort((a, b) => a - b).slice(0, k); }',
    [[[4, 1, 9, 3, 7], 2], [[5, 2, 8], 3], [[10], 1]]
  )
  add(
    'order_statistic',
    [
      'Write a JavaScript function returning the difference between the maximum and minimum values in non-empty numeric array xs.',
      'Compute the range max(xs) - min(xs) of a non-empty array of numbers in JavaScript.'
    ],
    'export function solve(xs) { return Math.max(...xs) - Math.min(...xs); }',
    [[[3, 10, 2, 8]], [[5, 5, 5]], [[-4, 6, 1]]]
  )

  // 5. Filtering & predicate counting (including lexical closures!)
  add(
    'filter',
    [
      'Write a JavaScript function filtering array xs to keep only even integers.',
      'Return a new list containing only the even numbers from xs in JavaScript.'
    ],
    'export function solve(xs) { return xs.filter(x => ((x % 2) + 2) % 2 === 0); }',
    [[[1, 2, 3, 4, 5, 6]], [[7, 9]], [[-4, -3, 0, 2]]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function filtering array xs to keep only odd integers.',
      'Return all odd integers from numeric array xs preserving order.'
    ],
    'export function solve(xs) { return xs.filter(x => ((x % 2) + 2) % 2 !== 0); }',
    [[[1, 2, 3, 4, 5]], [[2, 4]], [[-3, 0, 7]]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function filtering numeric array xs to keep only strictly positive numbers (> 0).',
      'Remove zeros and negative numbers from array xs in JavaScript.'
    ],
    'export function solve(xs) { return xs.filter(x => x > 0); }',
    [[[-3, 0, 4, -1, 9]], [[0, -2]], [[1, 5]]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function filtering numeric array xs to keep only negative numbers (< 0).'
    ],
    'export function solve(xs) { return xs.filter(x => x < 0); }',
    [[[-3, 0, 4, -1, 9]], [[2, 5]], [[-8]]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function keeping all elements in numeric array xs strictly greater than threshold k.',
      'Given array xs and number k, return elements of xs that exceed k.'
    ],
    'export function solve(xs, k) { return xs.filter(x => x > k); }',
    [[[2, 8, 5, 11, 3], 5], [[1, 2], 10], [[4, 6], 0]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function keeping all elements in numeric array xs less than or equal to bound k.',
      'Filter list xs to values at most k in JavaScript.'
    ],
    'export function solve(xs, k) { return xs.filter(x => x <= k); }',
    [[[2, 8, 5, 11, 3], 5], [[9, 12], 5], [[1, 4], 10]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function keeping numbers in xs that lie within the closed range [lo, hi].',
      'Given numeric list xs and bounds lo and hi, filter to lo <= x <= hi.'
    ],
    'export function solve(xs, lo, hi) { return xs.filter(x => x >= lo && x <= hi); }',
    [[[1, 5, 8, 12, 3], 3, 8], [[10, 20], 1, 5]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function keeping all multiples of divisor k from integer array xs.',
      'Filter integer list xs to numbers divisible by k in JavaScript.'
    ],
    'export function solve(xs, k) { return xs.filter(x => x % k === 0); }',
    [[[3, 6, 10, 12, 14], 3], [[5, 10, 11], 5]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function filtering an array of strings words to those whose length exceeds k.',
      'Given string list words and integer k, return words longer than k characters.'
    ],
    'export function solve(words, k) { return words.filter(w => w.length > k); }',
    [[['hi', 'planet', 'sun', 'galaxy'], 3], [['a', 'bb'], 5]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function counting how many elements in numeric array xs are strictly greater than k.',
      'Given numbers xs and threshold k, return the count of items > k.'
    ],
    'export function solve(xs, k) { return xs.filter(x => x > k).length; }',
    [[[1, 7, 4, 9, 2], 4], [[1, 2], 5], [[], 0]]
  )
  add(
    'filter',
    [
      'Write a JavaScript function counting how many times target value v occurs in array xs.',
      'Count occurrences of element v inside array xs in JavaScript.'
    ],
    'export function solve(xs, v) { return xs.filter(x => x === v).length; }',
    [[[1, 3, 2, 3, 3, 5], 3], [['a', 'b', 'a'], 'a'], [[1, 2], 9]]
  )

  // 6. Elementwise transformations & mapping
  add(
    'transform',
    [
      'Write a JavaScript function squaring every number in array xs.',
      'Map each element x of numeric list xs to x * x in JavaScript.'
    ],
    'export function solve(xs) { return xs.map(x => x * x); }',
    [[[1, 2, 3, 4]], [[-3, 0, 5]], [[]]]
  )
  add(
    'transform',
    [
      'Write a JavaScript function multiplying every number in array xs by factor k.',
      'Scale each element of numeric list xs by k in JavaScript.'
    ],
    'export function solve(xs, k) { return xs.map(x => x * k); }',
    [[[1, 3, -2], 4], [[5, 10], 0], [[], 3]]
  )
  add(
    'transform',
    [
      'Write a JavaScript function adding offset k to every number in array xs.'
    ],
    'export function solve(xs, k) { return xs.map(x => x + k); }',
    [[[1, 3, -2], 10], [[], 5]]
  )
  add(
    'transform',
    [
      'Write a JavaScript function mapping an array of strings to their character lengths.',
      'Return a list containing the length of each string in words.'
    ],
    'export function solve(words) { return words.map(w => w.length); }',
    [[['cat', 'elephant', '']], [[]]]
  )
  add(
    'transform',
    [
      'Write a JavaScript function converting every string in array words to lowercase and trimming whitespace.'
    ],
    'export function solve(words) { return words.map(w => w.trim().toLowerCase()); }',
    [[['  Hello ', 'WORLD', ' Js ']], [[]]]
  )
  add(
    'transform',
    [
      'Write a JavaScript function flattening a one-level nested array of arrays into a single array.',
      'Concatenate sub-arrays of 2D list matrix one level deep in JavaScript.'
    ],
    'export function solve(matrix) { return matrix.flat(1); }',
    [[[[1, 2], [3], [4, 5]]], [[[], [1]]], [[]]]
  )
  add(
    'transform',
    [
      'Write a JavaScript function reversing an array xs without mutating the input array.',
      'Return a reversed copy of list xs in JavaScript.'
    ],
    'export function solve(xs) { return [...xs].reverse(); }',
    [[[1, 2, 3, 4]], [['a', 'b']], [[]]]
  )

  // 7. Filter -> Map -> Aggregate pipelines
  add(
    'pipeline',
    [
      'Write a JavaScript function computing the sum of all numbers in array xs (returning 0 for an empty array).',
      'Add all numeric elements in list xs in JavaScript.'
    ],
    'export function solve(xs) { return xs.reduce((acc, x) => acc + x, 0); }',
    [[[1, 2, 3, 4]], [[-5, 5, 10]], [[]]]
  )
  add(
    'pipeline',
    [
      'Write a JavaScript function computing the product of all numbers in array xs (returning 1 when empty).'
    ],
    'export function solve(xs) { return xs.reduce((acc, x) => acc * x, 1); }',
    [[[2, 3, 4]], [[5, 0, 9]], [[]]]
  )
  add(
    'pipeline',
    [
      'Write a JavaScript function computing the sum of all even numbers in integer array xs.',
      'Filter integer list xs to even numbers and return their sum in JavaScript.'
    ],
    'export function solve(xs) { return xs.filter(x => ((x % 2) + 2) % 2 === 0).reduce((acc, x) => acc + x, 0); }',
    [[[1, 2, 3, 4, 6]], [[1, 3, 5]], [[-2, 4, 7]]]
  )
  add(
    'pipeline',
    [
      'Write a JavaScript function computing the sum of squares of all positive numbers in array xs.',
      'Keep numbers > 0 in xs, square each, and return their total sum.'
    ],
    'export function solve(xs) { return xs.filter(x => x > 0).map(x => x * x).reduce((acc, x) => acc + x, 0); }',
    [[[-3, 2, 0, 4]], [[-1, -2]], [[1, 3, 5]]]
  )
  add(
    'pipeline',
    [
      'Write a JavaScript function computing the sum of elements in xs that are strictly greater than k.'
    ],
    'export function solve(xs, k) { return xs.filter(x => x > k).reduce((acc, x) => acc + x, 0); }',
    [[[2, 7, 4, 10], 5], [[1, 2], 5]]
  )
  add(
    'pipeline',
    [
      'Write a JavaScript function returning true if every number in array xs is strictly positive (> 0).',
      'Check whether all items in numeric list xs exceed 0 in JavaScript.'
    ],
    'export function solve(xs) { return xs.every(x => x > 0); }',
    [[[1, 4, 9]], [[1, 0, 3]], [[]]]
  )
  add(
    'pipeline',
    [
      'Write a JavaScript function returning true if every number in array xs is at least threshold k.'
    ],
    'export function solve(xs, k) { return xs.every(x => x >= k); }',
    [[[5, 8, 10], 5], [[5, 3, 10], 5]]
  )
  add(
    'pipeline',
    [
      'Write a JavaScript function returning true if any number in array xs is divisible by k.'
    ],
    'export function solve(xs, k) { return xs.some(x => x % k === 0); }',
    [[[4, 7, 9, 11], 3], [[4, 7, 11], 3], [[], 3]]
  )
  add(
    'pipeline',
    [
      'Write a JavaScript function returning the index of the first element in xs greater than k, or -1 if none.'
    ],
    'export function solve(xs, k) { return xs.findIndex(x => x > k); }',
    [[[2, 4, 9, 7], 5], [[1, 2, 3], 10]]
  )

  // 8. Sorting & custom key ordering
  add(
    'sorting',
    [
      'Write a JavaScript function sorting an array of numbers xs in ascending order without mutating xs.',
      'Return a non-mutating ascending numeric sort of list xs in JavaScript.'
    ],
    'export function solve(xs) { return [...xs].sort((a, b) => a - b); }',
    [[[10, 2, 30, -5, 2]], [[]], [[1]]]
  )
  add(
    'sorting',
    [
      'Write a JavaScript function sorting an array of numbers xs in descending order without mutating xs.',
      'Return a copy of numeric list xs ordered from largest to smallest.'
    ],
    'export function solve(xs) { return [...xs].sort((a, b) => b - a); }',
    [[[10, 2, 30, -5, 2]], [[]], [[1]]]
  )
  add(
    'sorting',
    [
      'Write a JavaScript function sorting an array of strings words by ascending string length (preserving relative order on ties).',
      'Order string list words from shortest to longest in JavaScript.'
    ],
    'export function solve(words) { return [...words].sort((a, b) => a.length - b.length); }',
    [[['pear', 'fig', 'banana', 'kiwi']], [['a', 'bb']], [[]]]
  )
  add(
    'sorting',
    [
      'Write a JavaScript function sorting an array of strings words from longest to shortest.'
    ],
    'export function solve(words) { return [...words].sort((a, b) => b.length - a.length); }',
    [[['pear', 'fig', 'banana', 'kiwi']], [[]]]
  )
  add(
    'sorting',
    [
      'Write a JavaScript function sorting an array of [key, score] pairs in ascending order by score (index 1).'
    ],
    'export function solve(pairs) { return [...pairs].sort((a, b) => a[1] - b[1]); }',
    [[[['a', 30], ['b', 10], ['c', 20]]], [[]]]
  )
  add(
    'sorting',
    [
      'Write a JavaScript function sorting an array of [key, score] pairs in descending order by score (index 1).'
    ],
    'export function solve(pairs) { return [...pairs].sort((a, b) => b[1] - a[1]); }',
    [[[['a', 30], ['b', 10], ['c', 20]]], [[]]]
  )
  add(
    'sorting',
    [
      'Write a JavaScript function sorting numbers in xs by ascending absolute value.'
    ],
    'export function solve(xs) { return [...xs].sort((a, b) => Math.abs(a) - Math.abs(b)); }',
    [[[-10, 3, -1, 7, 0]], [[5, -2]]]
  )

  // 9. Deduplication, frequency histograms & records
  add(
    'grouping',
    [
      'Write a JavaScript function removing duplicate elements from array xs while preserving first-seen order.',
      'Return unique values of list xs in order of first appearance.'
    ],
    'export function solve(xs) { return Array.from(new Set(xs)); }',
    [[[3, 1, 3, 2, 1, 4]], [['a', 'a', 'b']], [[]]]
  )
  add(
    'grouping',
    [
      'Write a JavaScript function returning sorted distinct numbers from numeric array xs in ascending order.',
      'Deduplicate numeric list xs and sort ascending in JavaScript.'
    ],
    'export function solve(xs) { return Array.from(new Set(xs)).sort((a, b) => a - b); }',
    [[[5, 2, 5, 1, 9, 2]], [[]]]
  )
  add(
    'grouping',
    [
      'Write a JavaScript function checking whether all elements in array xs are distinct.',
      'Return true if array xs contains no duplicate values, false otherwise.'
    ],
    'export function solve(xs) { return Array.from(new Set(xs)).length === xs.length; }',
    [[[1, 2, 3, 4]], [[1, 2, 1]], [[]]]
  )
  add(
    'grouping',
    [
      'Write a JavaScript function building a frequency object mapping each item in xs to its occurrence count.',
      'Count occurrences of every element in list xs as a plain object.'
    ],
    `export function solve(xs) {
      let freq = {};
      for (const x of xs) {
        freq[x] = (freq[x] ?? 0) + 1;
      }
      return freq;
    }`,
    [[['a', 'b', 'a', 'c', 'a']], [[]], [[1, 2, 1]]]
  )
  add(
    'grouping',
    [
      'Write a JavaScript function returning the sum of all numeric values in a plain record obj.',
      'Given an object mapping keys to numbers, sum Object.values(obj) in JavaScript.'
    ],
    'export function solve(obj) { return Object.values(obj).reduce((acc, v) => acc + v, 0); }',
    [[{a: 10, b: 25, c: 5}], [{}]]
  )
  add(
    'grouping',
    [
      'Write a JavaScript function returning the sorted keys of a plain object obj.'
    ],
    'export function solve(obj) { return Object.keys(obj).sort(); }',
    [[{z: 1, a: 2, m: 3}], [{}]]
  )

  // 10. Set algebra & two-array combinations
  add(
    'set_algebra',
    [
      'Write a JavaScript function returning the distinct intersection of arrays a and b preserving order from a.',
      'Find common unique elements present in both list a and list b in JavaScript.'
    ],
    'export function solve(a, b) { return Array.from(new Set(a.filter(x => b.includes(x)))); }',
    [[[1, 2, 2, 3, 4], [2, 4, 6]], [[1, 3], [2, 4]]]
  )
  add(
    'set_algebra',
    [
      'Write a JavaScript function returning elements of array a that do not appear in array b.',
      'Compute the list difference a minus b in JavaScript.'
    ],
    'export function solve(a, b) { return a.filter(x => !b.includes(x)); }',
    [[[1, 2, 3, 4, 2], [2, 5]], [[1, 2], [1, 2]]]
  )
  add(
    'set_algebra',
    [
      'Write a JavaScript function returning the distinct union of arrays a and b in first-seen order.',
      'Concatenate lists a and b and keep unique elements in order.'
    ],
    'export function solve(a, b) { return Array.from(new Set([...a, ...b])); }',
    [[[1, 2, 3], [2, 4, 5]], [[], [1, 1]]]
  )
  add(
    'set_algebra',
    [
      'Write a JavaScript function computing the dot product of two equal-length numeric arrays a and b.',
      'Sum a[i] * b[i] across all indices i of arrays a and b in JavaScript.'
    ],
    `export function solve(a, b) {
      let total = 0;
      for (let i = 0; i < a.length; i++) {
        total += a[i] * b[i];
      }
      return total;
    }`,
    [[[1, 2, 3], [4, 5, 6]], [[2, -3], [3, 2]], [[], []]]
  )
  add(
    'set_algebra',
    [
      'Write a JavaScript function computing the elementwise sum of two equal-length numeric arrays a and b.'
    ],
    `export function solve(a, b) {
      let out = [];
      for (let i = 0; i < a.length; i++) {
        out.push(a[i] + b[i]);
      }
      return out;
    }`,
    [[[1, 2, 3], [10, 20, 30]], [[], []]]
  )

  // 11. String processing & character classification
  add(
    'strings',
    [
      'Write a JavaScript function reversing a string s.',
      'Return the characters of string s in reverse order in JavaScript.'
    ],
    'export function solve(s) { return [...s].reverse().join(""); }',
    [['hello'], [''], ['racecar'], ['ab12']]
  )
  add(
    'strings',
    [
      'Write a JavaScript function testing whether string s is a case-insensitive palindrome (after trimming whitespace).',
      'Check if trimmed lowercase string s reads the same forwards and backwards.'
    ],
    `export function solve(s) {
      const clean = s.trim().toLowerCase();
      return clean === [...clean].reverse().join("");
    }`,
    [['Level'], ['hello'], ['  Madam '], ['']]
  )
  add(
    'strings',
    [
      'Write a JavaScript function reversing the order of whitespace-separated words in string s.',
      'Split string s on whitespace, reverse the words, and join them with single spaces.'
    ],
    'export function solve(s) { return s.trim().split(/\\s+/).reverse().join(" "); }',
    [['the sky is blue'], ['hello world'], ['single']]
  )
  add(
    'strings',
    [
      'Write a JavaScript function counting the number of whitespace-separated words in string s.',
      'Return 0 for blank strings and otherwise the count of whitespace-delimited tokens in s.'
    ],
    'export function solve(s) { return s.trim() === "" ? 0 : s.trim().split(/\\s+/).length; }',
    [['one two three'], ['   '], ['hello']]
  )
  for (const [sepName, sep] of [
    ['comma', ','],
    ['hyphen', '-'],
    ['underscore', '_']
  ]) {
    add(
      'strings',
      [
        `Write a JavaScript function splitting string s on "${sep}" and returning the parts.`,
        `Split text s by ${sepName} "${sep}" into an array of substrings.`
      ],
      `export function solve(s) { return s.split(${JSON.stringify(sep)}); }`,
      [[`a${sep}b${sep}c`], ['single']]
    )
    add(
      'strings',
      [
        `Write a JavaScript function joining an array of strings items with "${sep}".`
      ],
      `export function solve(items) { return items.join(${JSON.stringify(sep)}); }`,
      [[['alpha', 'beta', 'gamma']], [['solo']], [[]]]
    )
  }
  add(
    'strings',
    [
      'Write a JavaScript function replacing every occurrence of target substring oldSub with newSub in string s.'
    ],
    'export function solve(s, oldSub, newSub) { return s.replaceAll(oldSub, newSub); }',
    [['a-b-c', '-', '_'], ['hello world', 'world', 'JS']]
  )
  add(
    'strings',
    [
      'Write a JavaScript function checking whether string s starts with prefix pre.'
    ],
    'export function solve(s, pre) { return s.startsWith(pre); }',
    [['typescript', 'type'], ['javascript', 'py']]
  )
  add(
    'strings',
    [
      'Write a JavaScript function checking whether string s ends with suffix suf.'
    ],
    'export function solve(s, suf) { return s.endsWith(suf); }',
    [['solution.mjs', '.mjs'], ['index.html', '.js']]
  )
  add(
    'strings',
    [
      'Write a JavaScript function repeating string s n times (returning "" when n <= 0).'
    ],
    'export function solve(s, n) { return s.repeat(Math.max(0, n)); }',
    [['ab', 3], ['x', 0], ['hi', 2]]
  )

  // 12. Regular expression extraction, validation & substitution
  add(
    'regex',
    [
      'Write a JavaScript function extracting all contiguous unsigned integer substrings from text s as an array of numbers.',
      'Find every digit sequence /\\d+/g in string s and convert each match to a number.'
    ],
    'export function solve(s) { return (s.match(/\\d+/g) || []).map(x => Number(x)); }',
    [['item 12 costs 450 and 7'], ['no numbers here'], ['2026-12-30']]
  )
  add(
    'regex',
    [
      'Write a JavaScript function extracting all alphabetic words /[A-Za-z]+/g from string s in lowercase.'
    ],
    'export function solve(s) { return (s.toLowerCase().match(/[a-z]+/g) || []); }',
    [['Hello, World! 123'], ['---'], ['One_Two Three']]
  )
  add(
    'regex',
    [
      'Write a JavaScript function removing all non-alphanumeric characters from string s.',
      'Strip every character outside [A-Za-z0-9] from string s using a regular expression.'
    ],
    'export function solve(s) { return s.replace(/[^A-Za-z0-9]+/g, ""); }',
    [['a1-b2_c3!'], ['***'], ['Clean42']]
  )
  add(
    'regex',
    [
      'Write a JavaScript function collapsing runs of whitespace in string s into a single space and trimming ends.'
    ],
    'export function solve(s) { return s.trim().replace(/\\s+/g, " "); }',
    [['  too   many   spaces  '], ['clean'], ['\tline\nbreak ']]
  )
  add(
    'regex',
    [
      'Write a JavaScript function testing whether string s consists solely of ASCII digits /^\\d+$/.'
    ],
    'export function solve(s) { return /^\\d+$/.test(s); }',
    [['12345'], ['12a45'], ['']]
  )
  add(
    'regex',
    [
      'Write a JavaScript function counting vowels (a, e, i, o, u, case-insensitive) in string s.'
    ],
    'export function solve(s) { return (s.match(/[aeiou]/gi) || []).length; }',
    [['Education'], ['rhythm'], ['AEIOU']]
  )

  // 13. Conditionals, boundary guards & piecewise logic
  add(
    'conditionals',
    [
      'Write a JavaScript function returning -1 if n < 0, 0 if n === 0, and 1 if n > 0.',
      'Implement the three-way sign function for number n in JavaScript.'
    ],
    `export function solve(n) {
      if (n < 0) return -1;
      if (n > 0) return 1;
      return 0;
    }`,
    [[-8], [0], [15]]
  )
  add(
    'conditionals',
    [
      'Write a JavaScript function returning a / b when b !== 0, and null when b === 0.',
      'Safely divide a by b in JavaScript, returning null on division by zero.'
    ],
    `export function solve(a, b) {
      if (b === 0) return null;
      return a / b;
    }`,
    [[10, 2], [7, 0], [0, 5]]
  )
  add(
    'conditionals',
    [
      'Write a JavaScript function returning the arithmetic average of numeric array xs, or null if xs is empty.'
    ],
    `export function solve(xs) {
      if (xs.length === 0) return null;
      return xs.reduce((acc, x) => acc + x, 0) / xs.length;
    }`,
    [[[2, 4, 6, 8]], [[]], [[10]]]
  )
  add(
    'conditionals',
    [
      'Write a JavaScript function returning the maximum of three numbers a, b, and c.'
    ],
    'export function solve(a, b, c) { return Math.max(a, b, c); }',
    [[3, 9, 5], [-1, -5, -2], [7, 7, 4]]
  )
  add(
    'conditionals',
    [
      'Write a JavaScript function returning the median of three numbers a, b, and c.'
    ],
    `export function solve(a, b, c) {
      return [a, b, c].sort((x, y) => x - y)[1];
    }`,
    [[9, 1, 5], [3, 3, 8], [-2, 0, -5]]
  )
  add(
    'conditionals',
    [
      'Write a JavaScript function checking whether year y is a Gregorian leap year (divisible by 400, or divisible by 4 and not 100).'
    ],
    'export function solve(y) { return y % 400 === 0 || (y % 4 === 0 && y % 100 !== 0); }',
    [[2000], [1900], [2024], [2023]]
  )

  // 14. Imperative loops & dynamic programming recurrences
  add(
    'loops_dp',
    [
      'Write a JavaScript function computing n! (factorial of non-negative integer n).',
      'Return the factorial product 1 * 2 * ... * n (with 0! = 1) in JavaScript.'
    ],
    `export function solve(n) {
      let prod = 1;
      for (let i = 2; i <= n; i++) {
        prod *= i;
      }
      return prod;
    }`,
    [[0], [1], [5], [7]]
  )
  add(
    'loops_dp',
    [
      'Write a JavaScript function computing the n-th Fibonacci number F(n) with F(0) = 0 and F(1) = 1.',
      'Given non-negative integer n, return Fibonacci number F(n) iteratively in JavaScript.'
    ],
    `export function solve(n) {
      if (n <= 1) return n;
      let a = 0;
      let b = 1;
      for (let i = 2; i <= n; i++) {
        const next = a + b;
        a = b;
        b = next;
      }
      return b;
    }`,
    [[0], [1], [2], [7], [10]]
  )
  add(
    'loops_dp',
    [
      'Write a JavaScript function computing the prefix sums array of numeric list xs.',
      'Return running cumulative totals for array xs in JavaScript.'
    ],
    `export function solve(xs) {
      let out = [];
      let sum = 0;
      for (const x of xs) {
        sum += x;
        out.push(sum);
      }
      return out;
    }`,
    [[[1, 2, 3, 4]], [[5, -2, 7]], [[]]]
  )
  add(
    'loops_dp',
    [
      'Write a JavaScript function finding the maximum contiguous subarray sum of non-empty numeric array xs (Kadane algorithm).'
    ],
    `export function solve(xs) {
      let best = xs[0];
      let cur = xs[0];
      for (let i = 1; i < xs.length; i++) {
        cur = Math.max(xs[i], cur + xs[i]);
        best = Math.max(best, cur);
      }
      return best;
    }`,
    [[[-2, 1, -3, 4, -1, 2, 1, -5, 4]], [[-5, -2, -9]], [[3, 4, 5]]]
  )
  add(
    'loops_dp',
    [
      'Write a JavaScript function counting how many Collatz steps positive integer n takes to reach 1 (even -> n / 2, odd -> 3 * n + 1).'
    ],
    `export function solve(n) {
      let cur = n;
      let steps = 0;
      while (cur > 1) {
        cur = cur % 2 === 0 ? Math.floor(cur / 2) : 3 * cur + 1;
        steps++;
      }
      return steps;
    }`,
    [[1], [6], [7], [16]]
  )
  add(
    'loops_dp',
    [
      'Write a JavaScript function performing binary search for target in sorted numeric array xs, returning its index or -1.'
    ],
    `export function solve(xs, target) {
      let lo = 0;
      let hi = xs.length - 1;
      while (lo <= hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (xs[mid] === target) return mid;
        if (xs[mid] < target) lo = mid + 1;
        else hi = mid - 1;
      }
      return -1;
    }`,
    [[[1, 3, 5, 7, 9, 11], 7], [[1, 3, 5, 7], 4], [[], 1]]
  )

  // Parametric sweeps across constants & operators to teach smooth argument/literal binding across the VSA space!
  for (const c of [2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 20]) {
    add(
      'sweep_arith_linear',
      [
        `Write a JavaScript function computing ${c} * x - 1 for number x.`,
        `Given number x, return ${c} times x minus 1 in JavaScript.`,
        `Implement solve(x) returning x multiplied by ${c} minus 1.`
      ],
      `export function solve(x) { return ${c} * x - 1; }`,
      [[0], [2], [-3], [10]]
    )
    add(
      'sweep_arith_two_arg',
      [
        `Write a JavaScript function computing ${c} * a + b for numbers a and b.`,
        `Given numbers a and b, return ${c} * a + b in JavaScript.`
      ],
      `export function solve(a, b) { return ${c} * a + b; }`,
      [[2, 3], [0, 7], [-1, 5]]
    )
    add(
      'sweep_filter_map',
      [
        `Write a JavaScript function keeping numbers in xs greater than ${c} and multiplying each kept number by ${c}.`,
        `Filter numeric array xs to items > ${c}, then scale each by ${c}.`,
        `Given array xs, select values exceeding ${c} and multiply every selected value by ${c}.`
      ],
      `export function solve(xs) { return xs.filter(x => x > ${c}).map(x => x * ${c}); }`,
      [[[1, c, c + 1, c + 4, 0]], [[c - 1, c - 2]]]
    )
    add(
      'sweep_filter_sum',
      [
        `Write a JavaScript function summing all numbers in array xs that are divisible by ${c}.`,
        `Return the total of multiples of ${c} in integer list xs.`,
        `Add up every integer in xs whose remainder modulo ${c} is 0.`
      ],
      `export function solve(xs) { return xs.filter(x => x % ${c} === 0).reduce((acc, x) => acc + x, 0); }`,
      [[[c, 2 * c, c + 1, 3 * c]], [[1, c - 1]]]
    )
    add(
      'sweep_count_cmp',
      [
        `Write a JavaScript function counting how many elements in array xs are less than ${c}.`,
        `Return the number of items in numeric list xs strictly below ${c}.`
      ],
      `export function solve(xs) { return xs.filter(x => x < ${c}).length; }`,
      [[[0, c - 1, c, c + 2, -3]], [[c + 1, c + 5]]]
    )
    add(
      'sweep_slice_top',
      [
        `Write a JavaScript function returning the ${c} smallest numbers from xs sorted ascending.`,
        `Sort numeric array xs ascending and take at most ${c} elements.`
      ],
      `export function solve(xs) { return [...xs].sort((a, b) => a - b).slice(0, ${c}); }`,
      [[[9, 1, 5, 3, 8, 2, 7, 4, 6]], [[10, 2]]]
    )
  }

  for (const [tag, delim] of [
    ['colon', ':'],
    ['pipe', '|'],
    ['semicolon', ';'],
    ['slash', '/']
  ]) {
    add(
      'sweep_strings_delim',
      [
        `Write a JavaScript function splitting string s by ${tag} "${delim}", trimming each part, and filtering out empty strings.`,
        `Tokenize string s on "${delim}", trim whitespace on every piece, and drop blank items.`
      ],
      `export function solve(s) { return s.split(${JSON.stringify(delim)}).map(p => p.trim()).filter(p => p.length > 0); }`,
      [[` a ${delim} b ${delim}${delim} c `], ['solo'], ['']]
    )
  }

  return specs
}

export async function generateCompositionalV2Corpus({
  verifiedPublicCorpusPath = resolve(ROOT, 'runs/jsminibrain-verified-corpus.json'),
  outPath = resolve(ROOT, 'runs/jsminibrain-v2-compositional.json')
} = {}) {
  const {loadSchema, checkCircuit} = await import(SCHEMA_MJS_PATH)
  const jsIrSchema = loadSchema(readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/js-ir/schema.sop'), 'utf8'))
  const config = await compileJsMiniBrainMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: readFileSync(WASM_PATH)
  })

  // Collect banned 5-grams from ALL `jsminibrain-dev` tasks AND sealed `MBPP 11..510` prompt texts (prompt text ONLY for leak prevention; solutions NEVER read!)
  const bannedFiveGrams = new Set()
  const publicCorpus = JSON.parse(readFileSync(verifiedPublicCorpusPath, 'utf8'))
  for (const dt of publicCorpus.devTasks ?? []) {
    for (const g of fiveGramsOfText(dt.prompt)) bannedFiveGrams.add(g)
  }
  const splitDoc = JSON.parse(readFileSync(resolve(ROOT, 'training/data/mbpp-train-split.json'), 'utf8'))
  const devIdSet = new Set(splitDoc.devIds)
  for (const line of readFileSync(MBPP_PATH, 'utf8').split('\n')) {
    if (!line.trim()) continue
    const m = /"task_id"\s*:\s*(\d+)/.exec(line)
    const tid = m ? Number(m[1]) : -1
    if ((tid >= 11 && tid <= 510) || devIdSet.has(tid)) {
      const tm = /"text"\s*:\s*("(?:[^"\\]|\\.)*")/.exec(line)
      if (tm) {
        const txt = JSON.parse(tm[1])
        for (const g of fiveGramsOfText(txt)) bannedFiveGrams.add(g)
        for (const g of fiveGramsOfText(txt.replace(/\bpython\b/gi, 'JavaScript'))) bannedFiveGrams.add(g)
      }
    }
  }

  const rawSpecs = buildCompositionalSpecs()
  const cleanTasks = []
  const draftRepairEpisodes = []
  let skippedOverlap = 0

  for (const sp of rawSpecs) {
    if (hasAnyGramOverlap(sp.prompt, bannedFiveGrams)) {
      skippedOverlap++
      continue
    }

    // 1. Evaluate ground-truth JS standalone on `testInputsList` to build oracle tests
    const allTests = []
    for (let ti = 0; ti < sp.testInputsList.length; ti++) {
      const inputs = sp.testInputsList[ti]
      const res = runCleanReadableJsStandalone(sp.jsCode, inputs, {entryName: 'solve'})
      assert.equal(res.status, 'ok', `Compositional spec ${sp.id} failed standalone JS run: ${res.errorMessage}`)
      assert.equal(res.mutatedInput, false)
      allTests.push({
        id: `ex.${ti + 1}`,
        origin: 'editor',
        inputs,
        output: res.output
      })
    }

    // 2. Compile via `acorn` (`compileJavaScriptToSop`) -> verify `checkCircuit` === 0 errors!
    const sop = compileJavaScriptToSop(sp.jsCode, {entryName: 'solve'})
    const findings = checkCircuit(sop, jsIrSchema, {order: true, complete: true})
    assert.deepEqual(findings, [], `checkCircuit errors on ${sp.id}: ${JSON.stringify(findings)}\n${sop}`)

    // 3. Verify 3-way equivalence & canonical decomposition replay!
    const prog = parseProgramFromSop(sop)
    const visibleExamples = allTests.slice(0, Math.min(2, allTests.length))
    const reading = readProgrammingRequest(sp.prompt, reader, {examples: visibleExamples})
    const replay = await verifyDecompositionReplay(prog, allTests, {reading, visibleExamples, config})
    assert.equal(replay.ok, true, `Decomposition replay failed on ${sp.id}: ${JSON.stringify(replay)}`)
    assert.equal(replay.previewNativeParity, true)
    assert.equal(replay.readableJsParity, true)

    const reserializedSop = serializeProgramToSop(replay.replayedProgram, {reading})
    assert.deepEqual(checkCircuit(reserializedSop, jsIrSchema, {order: true, complete: true}), [])
    const rtExport = exportProgramToJavaScript(replay.replayedProgram)
    assert(rtExport.ok)
    const rtChk = runProgramChecks(replay.replayedProgram, allTests)
    assert.equal(rtChk.status, 'all_passed')

    cleanTasks.push({
      id: sp.id,
      dataset: 'compositional-js-v2',
      license: 'MIT',
      split: 'jsminibrain-train',
      family: sp.family,
      entryName: 'solve',
      prompt: sp.prompt,
      sop: reserializedSop,
      exportedJs: rtExport.code,
      visibleExamples,
      allTests: allTests.map(({id, inputs, output}) => ({id, inputs, output})),
      calls: replay.calls,
      decisionCount: replay.decisionCount
    })

    // 4. Generate verified 1-to-2-wire draft-check-repair trajectories!
    // Split right BEFORE the entry `op.return` (or at `tool.js-run-checks`) so `setupCalls` holds the imperfect
    // draft in `sessionState` (zero supervision on making the mistake!) and `supervisedCalls` supervises
    // `[op.return ->] run-checks (fails!) -> 1..2 repairs -> run-checks (passes!) -> submit -> STOP`!
    const drafts = await generateDraftCheckRepairTrajectories(replay.replayedProgram, visibleExamples, {
      reading,
      maxVariants: 3
    })
    drafts.forEach((dr, di) => {
      const firstChkIdx = dr.calls.findIndex(c => c.type === 'tool.js-run-checks')
      const splitIdx = firstChkIdx >= 2 ? firstChkIdx - 1 : firstChkIdx
      if (splitIdx > 0) {
        draftRepairEpisodes.push({
          id: `${sp.id}-draft-repair-${di + 1}`,
          parentId: sp.id,
          dataset: 'compositional-js-v2',
          license: 'MIT',
          split: 'jsminibrain-train',
          episodeKind: 'draft_check_repair',
          mutationKind: dr.mutationKind,
          repairSteps: dr.repairSteps,
          prompt: sp.prompt,
          visibleExamples,
          setupCalls: dr.calls.slice(0, splitIdx),
          supervisedCalls: dr.calls.slice(splitIdx),
          decisionCount: dr.calls.length - splitIdx + 1
        })
      }
    })
  }

  // Also generate verified natural rephrasings + draft-check-repair trajectories for public `jsminibrain-train` tasks!
  const publicTrainRephrased = []
  const publicDraftRepair = []

  for (const pt of publicCorpus.trainTasks ?? []) {
    const prog = parseProgramFromSop(pt.sop)
    const reading = readProgrammingRequest(pt.prompt, reader, {examples: pt.visibleExamples})

    // Draft-check-repair on public train tasks (`setupCalls` = imperfect draft prior to entry `op.return`!)
    const drafts = await generateDraftCheckRepairTrajectories(prog, pt.visibleExamples, {
      reading,
      maxVariants: 3
    })
    drafts.forEach((dr, di) => {
      const firstChkIdx = dr.calls.findIndex(c => c.type === 'tool.js-run-checks')
      const splitIdx = firstChkIdx >= 2 ? firstChkIdx - 1 : firstChkIdx
      if (splitIdx > 0 && dr.calls.length + 1 <= 80) {
        publicDraftRepair.push({
          id: `${pt.id}-draft-repair-${di + 1}`,
          parentId: pt.id,
          dataset: pt.dataset,
          license: pt.license,
          split: 'jsminibrain-train',
          episodeKind: 'draft_check_repair',
          mutationKind: dr.mutationKind,
          repairSteps: dr.repairSteps,
          prompt: pt.prompt,
          visibleExamples: pt.visibleExamples,
          setupCalls: dr.calls.slice(0, splitIdx),
          supervisedCalls: dr.calls.slice(splitIdx),
          decisionCount: dr.calls.length - splitIdx + 1
        })
      }
    })

    // Concise alternative phrasings on public train tasks (`<= 48` decisions) when zero 5-gram overlap!
    if (pt.decisionCount <= 48) {
      const stripped = pt.prompt
        .replace(/^Write a JavaScript function\s+(?:`[^`]+`:\s*|to\s+|that\s+)?/i, '')
        .trim()
      const templates =
        pt.dataset === 'mbpp'
          ? [
              `Implement a pure JavaScript function for this specification: ${stripped}`,
              `Create a JavaScript solution function satisfying: ${stripped}`,
              `Given the inputs in the examples, write a JavaScript function to ${stripped}`
            ]
          : [
              `Implement a pure JavaScript function solving: ${stripped}`,
              `Create a JavaScript function meeting this specification: ${stripped}`
            ]
      templates.forEach((altPrompt, ai) => {
        if (!hasAnyGramOverlap(altPrompt, bannedFiveGrams)) {
          const altReading = readProgrammingRequest(altPrompt, reader, {examples: pt.visibleExamples})
          // Reuse verified calls when no literal `code.span` count shifted, or re-verify decomposition cleanly!
          publicTrainRephrased.push({
            pt,
            prog,
            altPrompt,
            altReading,
            suffix: ai + 1
          })
        }
      })
    }
  }

  const verifiedRephrased = []
  for (const cand of publicTrainRephrased) {
    const altReplay = await verifyDecompositionReplay(cand.prog, cand.pt.allTests, {
      reading: cand.altReading,
      visibleExamples: cand.pt.visibleExamples,
      config
    })
    if (altReplay.ok && altReplay.decisionCount <= 72) {
      verifiedRephrased.push({
        id: `${cand.pt.id}-rephrase-${cand.suffix}`,
        dataset: cand.pt.dataset,
        license: cand.pt.license,
        split: 'jsminibrain-train',
        entryName: cand.pt.entryName,
        prompt: cand.altPrompt,
        sop: cand.pt.sop,
        exportedJs: cand.pt.exportedJs,
        visibleExamples: cand.pt.visibleExamples,
        allTests: cand.pt.allTests,
        calls: altReplay.calls,
        decisionCount: altReplay.decisionCount
      })
    }
  }

  const summary = {
    compositionalCleanTasks: cleanTasks.length,
    compositionalDraftRepairEpisodes: draftRepairEpisodes.length,
    publicTrainRephrasedTasks: verifiedRephrased.length,
    publicTrainDraftRepairEpisodes: publicDraftRepair.length,
    skipped5GramOverlaps: skippedOverlap
  }

  mkdirSync(resolve(outPath, '..'), {recursive: true})
  writeFileSync(
    outPath,
    JSON.stringify(
      {
        summary,
        compositionalTasks: cleanTasks,
        compositionalDraftRepairs: draftRepairEpisodes,
        publicTrainRephrased: verifiedRephrased,
        publicDraftRepair
      },
      null,
      2
    ) + '\n'
  )
  return summary
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const s = await generateCompositionalV2Corpus()
  console.log(JSON.stringify(s, null, 2))
}
