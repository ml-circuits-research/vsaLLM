// Measurement units, physical/temporal scales, and comparative degree lexicon for vsaLLM.
// Supports unit conversion (e.g. weeks <-> days, hours <-> minutes, km <-> m) while preserving
// exact surface units when quantities share the same unit (e.g. "two nights" vs "five nights" -> "by three nights").

import {NUMBER_WORDS} from './grammar.mjs'

export const UNIT_TABLE = Object.freeze({
  second: {unit: 'second', plural: 'seconds', scale: 'duration', baseUnit: 'day', factor: 1 / 86400},
  sec: {unit: 'second', plural: 'seconds', scale: 'duration', baseUnit: 'day', factor: 1 / 86400},
  seconds: {unit: 'second', plural: 'seconds', scale: 'duration', baseUnit: 'day', factor: 1 / 86400},
  minute: {unit: 'minute', plural: 'minutes', scale: 'duration', baseUnit: 'day', factor: 1 / 1440},
  min: {unit: 'minute', plural: 'minutes', scale: 'duration', baseUnit: 'day', factor: 1 / 1440},
  mins: {unit: 'minute', plural: 'minutes', scale: 'duration', baseUnit: 'day', factor: 1 / 1440},
  minutes: {unit: 'minute', plural: 'minutes', scale: 'duration', baseUnit: 'day', factor: 1 / 1440},
  hour: {unit: 'hour', plural: 'hours', scale: 'duration', baseUnit: 'day', factor: 1 / 24},
  hr: {unit: 'hour', plural: 'hours', scale: 'duration', baseUnit: 'day', factor: 1 / 24},
  hrs: {unit: 'hour', plural: 'hours', scale: 'duration', baseUnit: 'day', factor: 1 / 24},
  hours: {unit: 'hour', plural: 'hours', scale: 'duration', baseUnit: 'day', factor: 1 / 24},
  night: {unit: 'night', plural: 'nights', scale: 'duration', baseUnit: 'day', factor: 1},
  nights: {unit: 'night', plural: 'nights', scale: 'duration', baseUnit: 'day', factor: 1},
  day: {unit: 'day', plural: 'days', scale: 'duration', baseUnit: 'day', factor: 1},
  days: {unit: 'day', plural: 'days', scale: 'duration', baseUnit: 'day', factor: 1},
  week: {unit: 'week', plural: 'weeks', scale: 'duration', baseUnit: 'day', factor: 7},
  weeks: {unit: 'week', plural: 'weeks', scale: 'duration', baseUnit: 'day', factor: 7},
  month: {unit: 'month', plural: 'months', scale: 'duration', baseUnit: 'day', factor: 30},
  months: {unit: 'month', plural: 'months', scale: 'duration', baseUnit: 'day', factor: 30},
  year: {unit: 'year', plural: 'years', scale: 'duration', baseUnit: 'day', factor: 365},
  years: {unit: 'year', plural: 'years', scale: 'duration', baseUnit: 'day', factor: 365},

  mm: {unit: 'mm', plural: 'mm', scale: 'length', baseUnit: 'm', factor: 0.001},
  cm: {unit: 'cm', plural: 'cm', scale: 'length', baseUnit: 'm', factor: 0.01},
  m: {unit: 'm', plural: 'm', scale: 'length', baseUnit: 'm', factor: 1},
  meter: {unit: 'meter', plural: 'meters', scale: 'length', baseUnit: 'm', factor: 1},
  meters: {unit: 'meter', plural: 'meters', scale: 'length', baseUnit: 'm', factor: 1},
  metre: {unit: 'metre', plural: 'metres', scale: 'length', baseUnit: 'm', factor: 1},
  metres: {unit: 'metre', plural: 'metres', scale: 'length', baseUnit: 'm', factor: 1},
  km: {unit: 'km', plural: 'km', scale: 'length', baseUnit: 'm', factor: 1000},
  kilometer: {unit: 'kilometer', plural: 'kilometers', scale: 'length', baseUnit: 'm', factor: 1000},
  kilometers: {unit: 'kilometer', plural: 'kilometers', scale: 'length', baseUnit: 'm', factor: 1000},
  mile: {unit: 'mile', plural: 'miles', scale: 'length', baseUnit: 'm', factor: 1609.344},
  miles: {unit: 'mile', plural: 'miles', scale: 'length', baseUnit: 'm', factor: 1609.344},

  g: {unit: 'g', plural: 'g', scale: 'mass', baseUnit: 'kg', factor: 0.001},
  gram: {unit: 'gram', plural: 'grams', scale: 'mass', baseUnit: 'kg', factor: 0.001},
  grams: {unit: 'gram', plural: 'grams', scale: 'mass', baseUnit: 'kg', factor: 0.001},
  kg: {unit: 'kg', plural: 'kg', scale: 'mass', baseUnit: 'kg', factor: 1},
  kilogram: {unit: 'kilogram', plural: 'kilograms', scale: 'mass', baseUnit: 'kg', factor: 1},
  kilograms: {unit: 'kilogram', plural: 'kilograms', scale: 'mass', baseUnit: 'kg', factor: 1}
})

export const COMPARATIVE_TABLE = Object.freeze({
  longer: {label: 'longer', way: 'up', scales: ['duration', 'length', 'amount']},
  longest: {label: 'longest', way: 'up', scales: ['duration', 'length', 'amount'], superlative: true},
  shorter: {label: 'shorter', way: 'down', scales: ['duration', 'length', 'amount']},
  shortest: {label: 'shortest', way: 'down', scales: ['duration', 'length', 'amount'], superlative: true},
  more: {label: 'more', way: 'up', scales: ['duration', 'length', 'mass', 'amount']},
  most: {label: 'most', way: 'up', scales: ['duration', 'length', 'mass', 'amount'], superlative: true},
  less: {label: 'less', way: 'down', scales: ['duration', 'length', 'mass', 'amount']},
  fewer: {label: 'fewer', way: 'down', scales: ['duration', 'amount']},
  least: {label: 'least', way: 'down', scales: ['duration', 'length', 'mass', 'amount'], superlative: true},
  fewest: {label: 'fewest', way: 'down', scales: ['duration', 'amount'], superlative: true},
  larger: {label: 'larger', way: 'up', scales: ['length', 'mass', 'amount']},
  bigger: {label: 'bigger', way: 'up', scales: ['length', 'mass', 'amount']},
  smaller: {label: 'smaller', way: 'down', scales: ['length', 'mass', 'amount']},
  higher: {label: 'higher', way: 'up', scales: ['length', 'amount']},
  lower: {label: 'lower', way: 'down', scales: ['length', 'amount']},
  heavier: {label: 'heavier', way: 'up', scales: ['mass', 'amount']},
  lighter: {label: 'lighter', way: 'down', scales: ['mass', 'amount']},
  older: {label: 'older', way: 'up', scales: ['duration', 'age', 'amount']},
  younger: {label: 'younger', way: 'down', scales: ['duration', 'age', 'amount']},
  earlier: {label: 'earlier', way: 'down', scales: ['time', 'duration']},
  later: {label: 'later', way: 'up', scales: ['time', 'duration']},
  farther: {label: 'farther', way: 'up', scales: ['length']},
  further: {label: 'further', way: 'up', scales: ['length']},
  closer: {label: 'closer', way: 'down', scales: ['length']}
})

const SMALL_NUMBER_NAMES = Object.freeze({
  0: 'zero',
  1: 'one',
  2: 'two',
  3: 'three',
  4: 'four',
  5: 'five',
  6: 'six',
  7: 'seven',
  8: 'eight',
  9: 'nine',
  10: 'ten',
  11: 'eleven',
  12: 'twelve'
})

export function lookupUnit(word) {
  const k = String(word ?? '').trim().toLowerCase()
  return Object.hasOwn(UNIT_TABLE, k) ? UNIT_TABLE[k] : null
}

export function comparativeOf(word) {
  const k = String(word ?? '').trim().toLowerCase()
  return Object.hasOwn(COMPARATIVE_TABLE, k) ? COMPARATIVE_TABLE[k] : null
}

export function parseNumberToken(raw) {
  if (typeof raw === 'number') return Number.isFinite(raw) ? raw : null
  const s = String(raw ?? '').trim().toLowerCase().replace(/,/g, '')
  if (!s) return null
  if (/^[+-]?\d+(?:\.\d+)?$/.test(s)) {
    const n = Number(s)
    return Number.isFinite(n) ? n : null
  }
  if (Object.hasOwn(NUMBER_WORDS, s)) return NUMBER_WORDS[s]
  const parts = s.replace(/-/g, ' ').split(/\s+/).filter(Boolean)
  if (
    parts.length === 2 &&
    Object.hasOwn(NUMBER_WORDS, parts[0]) &&
    Object.hasOwn(NUMBER_WORDS, parts[1]) &&
    NUMBER_WORDS[parts[0]] >= 20 &&
    NUMBER_WORDS[parts[1]] < 10
  ) {
    return NUMBER_WORDS[parts[0]] + NUMBER_WORDS[parts[1]]
  }
  return null
}

export function parseQuantityPhrase(raw) {
  const s = String(raw ?? '').trim()
  if (!s) return null
  const tokens = s
    .toLowerCase()
    .replace(/[.,;!?]+$/g, '')
    .split(/\s+/)
    .filter(Boolean)
  if (!tokens.length) return null

  if (tokens.length === 1) {
    const n = parseNumberToken(tokens[0])
    if (n !== null) return {value: n, unit: '', scale: 'amount', canonicalValue: n, baseUnit: '', raw: s}
    const u = lookupUnit(tokens[0])
    if (u) return {value: 1, unit: u.unit, plural: u.plural, scale: u.scale, canonicalValue: u.factor, baseUnit: u.baseUnit, raw: s}
    return null
  }

  // e.g. "two nights", "a week", "25 days", "twenty-five km"
  const lastU = lookupUnit(tokens.at(-1))
  if (lastU) {
    const numPart = tokens.slice(0, -1).join(' ')
    const n = parseNumberToken(numPart)
    if (n !== null) {
      return {
        value: n,
        unit: lastU.unit,
        plural: lastU.plural,
        scale: lastU.scale,
        canonicalValue: n * lastU.factor,
        baseUnit: lastU.baseUnit,
        raw: s
      }
    }
  }
  // Plain multi-token number ("twenty five") without unit
  const plainNum = parseNumberToken(tokens.join(' '))
  if (plainNum !== null) {
    return {value: plainNum, unit: '', scale: 'amount', canonicalValue: plainNum, baseUnit: '', raw: s}
  }
  return null
}

export function convertQuantity(value, fromUnit, toUnit) {
  const uFrom = lookupUnit(fromUnit)
  const uTo = lookupUnit(toUnit)
  if (!uFrom || !uTo || uFrom.scale !== uTo.scale) return null
  return (Number(value) * uFrom.factor) / uTo.factor
}

export function humanizeNumber(n, {prose = false} = {}) {
  const rounded = Math.round(Number(n) * 1e6) / 1e6
  if (prose && Number.isInteger(rounded) && Object.hasOwn(SMALL_NUMBER_NAMES, rounded)) {
    return SMALL_NUMBER_NAMES[rounded]
  }
  return String(rounded)
}

export function humanizeQuantity(value, unit, {prose = false} = {}) {
  const rounded = Math.round(Number(value) * 1e6) / 1e6
  const numText = humanizeNumber(rounded, {prose})
  if (!unit) return numText
  const info = lookupUnit(unit)
  if (!info) return rounded === 1 ? `${numText} ${unit}` : `${numText} ${unit}s`
  return Math.abs(rounded) === 1 ? `${numText} ${info.unit}` : `${numText} ${info.plural}`
}
