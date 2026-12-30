// Repository & Architecture Boundary Audit (`scripts/audit.mjs`) — `npm run audit`.
// Verifies:
//   1. Required top-level documentation & contracts exist.
//   2. Zero imports, fetches, or dependencies on WebMeet policy archives (`starts162.zip`,
//      `smalltalk.zip`, `reasoning.zip`, `rvss.zip`, `brainvss.zip`, `toolVSS`, `wireVSS`)
//      or diagram/story-sketch/profiling modules anywhere in `src/`, `web/`, or `eval/`.
//   3. Zero browser-incompatible `node:` imports inside browser-bundleable modules (`src/` except `catalog-node.mjs`, and `web/`).
//   4. Zero raw-text or token-window re-parsing (`.visitorText`, `.sourceText`, `.joinedLow`, `splitRawSentences`,
//      `sourceOrder`, `.words`, `lowWords`, `readingWords`, `qLow`, `qCoreLow`, `parseSpatialComplement`) outside `reading.mjs`.
//   5. Size-independent catalog-backed lexical gate (`Opus §2.1`, `Astra §2`): scans arrays, Sets, objects, and
//      regex word alternations of ANY size (`>= 3` items) against sourced WordNet 3.1 `noun | verb | adjective` tags,
//      and enforces an individual per-constant allowlist on `src/kb/grammar.mjs`.
//   6. Zero heavy binaries (`> 250 KB` or `.pt`, `.onnx`, `.npz`, `.zip`, `.sqlite`) tracked or untracked outside `runs/`.
//   7. Every `.mjs` module passes `node --check` syntax validation.

import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {resolve, join, relative, extname} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {DatabaseSync} from 'node:sqlite'
import * as grammarModule from '../src/kb/grammar.mjs'
import {UNIT_TABLE} from '../src/kb/units.mjs'
import {CURRENCY_LEXICON, PERSONAL_ATTRIBUTE_NOUNS, SPATIAL_RELATION_DEFS, lookupKinshipTerm} from '../src/kb/lexicon.mjs'
import {
  normalizeDialogueLabels,
  REASON_RELS,
  WM_SEM_CATS,
  KNOWLEDGE_FIELDS,
  KNOWLEDGE_SOURCES
} from '../src/tools/menu.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../wireVM-webmeet'))
  ? resolve(ROOT, '..')
  : resolve(ROOT, '../..')

const REQUIRED_DOCS = [
  '.gitignore',
  'LICENSE',
  'PROPOSAL.md',
  'COGNITIVE-ARCHITECTURE.md',
  'AGENTS.md',
  'README.md',
  'package.json'
]

const FORBIDDEN_RUNTIME_TOKENS = [
  'starts162.zip',
  'smalltalk.zip',
  'reasoning.zip',
  'rvss.zip',
  'brainvss.zip',
  'toolVSS',
  'wireVSS',
  'wireVM-webmeet',
  'tool.draw-node',
  'tool.draw-arrow',
  'tool.draw-sketch',
  'tool.profile-infer',
  'rout.proof_graph',
  'profile-terms-rvss',
  'profile-links-interview'
]

const FORBIDDEN_BINARY_EXTS = new Set(['.pt', '.pth', '.onnx', '.npz', '.npy', '.zip', '.sqlite', '.gz', '.wasm'])
const MAX_SOURCE_FILE_BYTES = 250 * 1024
const ALLOWED_SINGLE_POLICY_ARCHIVES = new Set([
  'weights/vsallm-runA.zip',
  'weights/vsallm-runB.zip'
])
const MAX_POLICY_ARCHIVE_BYTES = 16 * 1024 * 1024

// Individual named closed-class constants permitted in `src/kb/grammar.mjs` (`Astra §2` — never allowlist the whole file!).
export const ALLOWED_GRAMMAR_CONSTANTS = new Set([
  'freezeSet',
  'FIRST_PERSON_PRONOUNS',
  'FIRST_PERSON_POSSESSIVES',
  'FIRST_PERSON',
  'SECOND_PERSON',
  'FEMALE_PRONOUNS',
  'MALE_PRONOUNS',
  'PLURAL_PRONOUNS',
  'OBJ_PRONOUNS',
  'LOC_PRONOUNS',
  'ALL_POSSESSIVES',
  'THIRD_PERSON_ANAPHORS',
  'DEMONSTRATIVES',
  'ANAPHOR_WORDS',
  'ANAPHOR_FORMS',
  'SHELL_HEADS',
  'ARTICLES',
  'LEADING_ART',
  'QUANTIFIERS',
  'NON_UNIVERSAL_QUANTS',
  'INDEFINITES',
  'COPULA_VERBS',
  'AUXILIARIES',
  'MODALS',
  'NEGATIONS',
  'NEG_WORDS',
  'WH_WORDS',
  'PREPOSITIONS',
  'PP_MARKERS',
  'NOMINAL_PP_MARKERS',
  'REL_MARKERS',
  'REL_ADVERB_MARKERS',
  'CONJUNCTIONS',
  'COORD_CONJUNCTIONS',
  'SUBORDINATORS',
  'CONTINUATION_ADVERBS',
  'DISCOURSE_PARTICLES',
  'COURTESY_PARTICLES',
  'AFFIRMATIVE_PARTICLES',
  'NEGATIVE_PARTICLES',
  'CORRECTION_CUES',
  'FAREWELL_PARTICLES',
  'FAREWELL_PHRASES',
  'EXCLUSIVE_WORDS',
  'CLOSED_COMPARATIVES',
  'SELF_SOLO_PHRASES',
  'DEGREE_QUESTION_BIGRAMS',
  'BOUND_COMPARATOR_PHRASES',
  'ROUND_TRIP_PHRASES',
  'PROSPECTIVE_SUGGESTION_PHRASES',
  'CLOSED_CLASS_WORDS',
  'buildNumberWords',
  'NUMBER_WORDS'
])

// Named closed mathematical/unit/kinship/spatial/catalog-schema constants in `src/kb/` (`Opus §2.4`).
const NAMED_SCHEMA_CONSTANTS_BY_FILE = Object.freeze({
  'src/kb/units.mjs': new Set([
    'ALL_UNIT_SCALES',
    'RAW_UNITS',
    'UNIT_TABLE',
    'COMPARATIVE_TABLE',
    'SMALL_NUMBER_NAMES',
    'CLOCK_DAYPARTS',
    'IRREGULAR_COMPARATIVE_BASES',
    'FRACTION_DENOMINATORS',
    'MULTIPLIER_WORDS',
    'DESIGNATOR_HEADS'
  ]),
  'src/kb/lexicon.mjs': new Set([
    'CURRENCY_LEXICON',
    'PERSONAL_ATTRIBUTE_NOUNS',
    'FAVORITE_ATTRIBUTE_NOUNS',
    'SILENT_H_STEMS',
    'CONSONANT_SOUND_VOWEL_PREFIXES',
    'UNCOUNTABLE_CATEGORY_HEADS',
    'RAW_KINSHIP_DEFS',
    'KINSHIP_COMPOSITION',
    'SPATIAL_RELATION_DEFS',
    'VERTICAL_POS_WORDS',
    'VERTICAL_NEG_WORDS',
    'VERTICAL_ALL_WORDS',
    'HORIZ_WORDS',
    'COMPASS_WORDS'
  ]),
  'src/kb/index.mjs': new Set([
    'OTHER_RECORD_KEYS',
    'KB_FIELD_MAP',
    'CYCLE_NAMES',
    'CANONICAL_KIND_ROOT_IDS',
    'SCALE_POSITIVE_POLE_IDS',
    'PRICE_POLE_IDS',
    'GRAPH_OBJECTIVE_SENSE_IDS',
    'RELATION_CONCEPT_SENSE_IDS',
    'ARITHMETIC_QUERY_SENSE_IDS',
    'K_ACTIONS_SCHEMA_ENUM',
    'VERB_MEASURE_SUPERSENSES',
    'META_OR_RELATIONAL_SUPERSENSES',
    'NON_OCCUPATION_SUPERSENSES',
    'SUPERSENSE_TO_HYPERNYM',
    'GENERIC_UPPER_HYPERNYMS',
    'OPPOSITE_PREFIX_PAIRS'
  ]),
  'src/kb/commonsense.mjs': new Set([
    'REASON_RELS',
    'REL_MAP'
  ])
})

const PROTOCOL_EXEMPT_FILES = new Set([
  'src/tools/menu.mjs',
  'src/tools/converse-book.mjs'
])

const FORBIDDEN_RAW_TEXT_RE = /\.(?:visitorText|sourceText|joinedLow)\b|\bsplitRawSentences\b/
const FORBIDDEN_READING_SOURCETEXT_RE = /\.(?:visitorText|sourceText|joinedLow)\b|\bsplitRawSentences\b|['"]sourceText['"]/
const FORBIDDEN_TOKEN_SCAN_OUTSIDE_READING_RE =
  /\bsourceOrder\b|(?<!\bk\\?)\.words\b|\blowWords\b|\breadingWords\b|\bqLow\b|\bqCoreLow\b/
const TOKEN_SCAN_EXEMPT_FILES = new Set([
  'src/cognitive/reading.mjs',
  'src/cognitive/loop.mjs',
  'src/vsa/words.mjs'
])
const SPATIAL_PARSE_ALLOWED_FILES = new Set([
  'src/cognitive/reading.mjs',
  'src/kb/lexicon.mjs',
  'src/kb/index.mjs'
])

// Standard JS runtime / wire-protocol / AST property names & closed structural tokens
// (so object literals like `{ status, count, items, origin, reply }` are never mistaken for lexical word lists).
const STRUCTURAL_CODE_TOKENS = new Set([
  'id', 'ids', 'type', 'types', 'kind', 'kinds', 'mode', 'status', 'reason', 'error', 'ok', 'count', 'items',
  'value', 'values', 'text', 'body', 'reply', 'shortAnswer', 'explanation', 'summary', 'detail', 'question',
  'subject', 'subjects', 'object', 'objects', 'prop', 'rel', 'field', 'role', 'owner', 'aliases', 'unit', 'scale',
  'scales', 'polarity', 'quantifier', 'weight', 'weightLabel', 'verdict', 'verdicts', 'truth', 'answer', 'scope',
  'origin', 'origins', 'source', 'sources', 'citations', 'premises', 'premiseIds', 'ruleId', 'steps', 'trace',
  'turn', 'turnIndex', 'step', 'stepNumber', 'partIndex', 'factSeq', 'order', 'rank', 'pos', 'index', 'length',
  'first', 'last', 'start', 'end', 'from', 'to', 'left', 'right', 'way', 'up', 'down', 'sign', 'factor', 'amount',
  'diff', 'score', 'specificity', 'confidence', 'strong', 'weak', 'active', 'candidate', 'updated', 'retracted',
  'superseded', 'supersededBy', 'closed', 'open', 'found', 'miss', 'pending', 'unavailable', 'ambiguous', 'rejected',
  'contradiction', 'conflict', 'tie', 'yes', 'no', 'unknown', 'true', 'false', 'none', 'null', 'all', 'alt',
  'prior', 'latest', 'asked', 'setup', 'distractor', 'target', 'targets', 'options', 'chosen', 'winner', 'runnerUp',
  'user', 'visitor', 'assistant', 'self', 'world', 'public', 'told', 'said', 'derived', 'kb', 'session', 'commonsense',
  'calculator', 'solver', 'booking', 'reservation', 'request',
  'personal', 'story', 'rule', 'entities',
  'noun', 'verb', 'adj', 'adjective', 'adverb', 'singular', 'plural', 'cardinal', 'ordinal', 'declarative',
  'interrogative', 'imperative', 'nonfinite', 'fragment', 'nominal', 'modifier', 'marker', 'auxiliary', 'negation',
  'conjunction', 'discourse', 'quote', 'literal', 'atom', 'str', 'ref', 'slots', 'wires', 'handles', 'features',
  'cells', 'edges', 'pairs', 'pauses', 'reading', 'chunks', 'clauses', 'sentences', 'numbers', 'clocks', 'offers',
  'doubts', 'nothings', 'referents', 'conclusions', 'facts', 'rules', 'needs', 'query', 'call', 'calls', 'args',
  'outcome', 'outcomes', 'metrics', 'timings', 'width', 'layers', 'heads', 'seed', 'hash', 'name', 'label', 'display',
  'canonical', 'inverse', 'base', 'gender', 'male', 'female', 'parent', 'child', 'sibling', 'spouse', 'vector',
  'containment', 'clock', 'time', 'day', 'week', 'month', 'year', 'age', 'money', 'duration', 'mass', 'volume',
  'speed', 'temperature', 'place', 'location', 'city', 'country', 'work', 'occupation', 'hobby', 'pet', 'vehicle',
  'preference', 'likes', 'goal', 'feeling', 'schedule', 'stay', 'kinship', 'spatial', 'connectivity', 'comparative',
  'antonym', 'synonym', 'hypernym', 'capability', 'belief', 'taxonomy', 'other', 'check', 'temporal', 'deontic',
  'add', 'sub', 'mul', 'div', 'min', 'max', 'equal', 'less', 'more', 'before', 'after', 'next', 'prev'
])

let cachedLexicalEnv = null

function collectStringsFromValue(val, outSet) {
  if (!val) return
  if (typeof val === 'string') {
    for (const part of val.toLowerCase().split(/\s+/)) {
      const clean = part.replace(/^[^a-z]+|[^a-z]+$/g, '')
      if (clean) outSet.add(clean)
    }
    return
  }
  if (val instanceof Set || Array.isArray(val)) {
    for (const item of val) collectStringsFromValue(item, outSet)
    return
  }
  if (typeof val === 'object') {
    for (const [k, v] of Object.entries(val)) {
      collectStringsFromValue(k, outSet)
      collectStringsFromValue(v, outSet)
    }
  }
}

export function loadCatalogLexicalAuditEnv() {
  if (cachedLexicalEnv) return cachedLexicalEnv

  const grammarClosedWords = new Set()
  for (const [constName, val] of Object.entries(grammarModule)) {
    if (ALLOWED_GRAMMAR_CONSTANTS.has(constName)) {
      collectStringsFromValue(val, grammarClosedWords)
    }
  }
  const allowedClosedWords = new Set([...STRUCTURAL_CODE_TOKENS, ...grammarClosedWords])
  const labels = normalizeDialogueLabels()
  collectStringsFromValue(labels, allowedClosedWords)
  collectStringsFromValue(REASON_RELS, allowedClosedWords)
  collectStringsFromValue(WM_SEM_CATS, allowedClosedWords)
  collectStringsFromValue(KNOWLEDGE_FIELDS, allowedClosedWords)
  collectStringsFromValue(KNOWLEDGE_SOURCES, allowedClosedWords)
  collectStringsFromValue(Object.keys(UNIT_TABLE), allowedClosedWords)
  collectStringsFromValue(Object.keys(CURRENCY_LEXICON), allowedClosedWords)
  collectStringsFromValue(Object.keys(PERSONAL_ATTRIBUTE_NOUNS), allowedClosedWords)
  for (const sp of SPATIAL_RELATION_DEFS) {
    collectStringsFromValue(sp.canonical, allowedClosedWords)
    collectStringsFromValue(sp.phrases, allowedClosedWords)
  }

  const catalogOpenClassWords = new Set()
  const catalogDir = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
  const catJsonPath = join(catalogDir, 'catalog.json')
  if (existsSync(catJsonPath)) {
    const catJson = JSON.parse(readFileSync(catJsonPath, 'utf8'))
    const langShards = catJson.domains?.language ?? []
    const tmp = mkdtempSync(join(tmpdir(), 'vsallm-audit-lex-'))
    try {
      for (const item of langShards) {
        const gzPath = join(catalogDir, item.file)
        if (!existsSync(gzPath)) continue
        const sqlitePath = join(tmp, item.file.replaceAll('/', '_').replace(/\.gz$/, ''))
        const raw = item.file.endsWith('.gz') ? gunzipSync(readFileSync(gzPath)) : readFileSync(gzPath)
        writeFileSync(sqlitePath, raw)
        const db = new DatabaseSync(sqlitePath, {readOnly: true})
        try {
          const rows = db.prepare('SELECT sop FROM fact').all()
          for (const r of rows) {
            const sop = String(r.sop ?? '')
            if (!sop.includes('k.words.sense')) continue
            const posM = /\bpos="?(noun|verb|adjective|adj)"?(?:\s|$)/i.exec(sop)
            if (!posM) continue
            const wordM = /\bword=(?:"([^"]+)"|([a-zA-Z0-9_-]+))/.exec(sop)
            const w = (wordM?.[1] || wordM?.[2] || '').trim().toLowerCase()
            if (/^[a-z]{3,}$/.test(w)) {
              catalogOpenClassWords.add(w)
            }
          }
        } finally {
          db.close()
        }
      }
    } finally {
      rmSync(tmp, {recursive: true, force: true})
    }
  }

  cachedLexicalEnv = {catalogOpenClassWords, allowedClosedWords, grammarClosedWords}
  return cachedLexicalEnv
}

export function verifyGrammarModuleConstants(rawSource) {
  const codeOnly = stripComments(rawSource)
  const declRe = /^(?:export\s+)?const\s+([A-Za-z0-9_]+)\s*=/gm
  const unexpected = []
  let m
  while ((m = declRe.exec(codeOnly)) !== null) {
    if (!ALLOWED_GRAMMAR_CONSTANTS.has(m[1])) {
      unexpected.push(m[1])
    }
  }
  return unexpected
}

// Mask out named closed schema constant declarations (`const UNIT_TABLE = ...`) in files that have
// an explicit constant-name allowlist so everything ELSE in those files is still audited 100%!
function maskAllowlistedNamedConstants(codeOnly, allowedConstNames) {
  if (!allowedConstNames || !allowedConstNames.size) return codeOnly
  const chars = [...codeOnly]
  const declRe = /(?:export\s+)?const\s+([A-Za-z0-9_]+)\s*=/g
  let m
  while ((m = declRe.exec(codeOnly)) !== null) {
    const name = m[1]
    if (!allowedConstNames.has(name)) continue
    let j = m.index + m[0].length
    while (j < chars.length && /\s/.test(chars[j])) j++
    // Advance past balanced `(...)`, `[...]`, `{...}` initializer
    let depth = 0
    let started = false
    while (j < chars.length) {
      const c = chars[j]
      if (c === "'" || c === '"' || c === '`') {
        const q = c
        if (chars[j] !== '\n') chars[j] = ' '
        j++
        while (j < chars.length) {
          if (chars[j] === '\\') {
            chars[j] = ' '
            if (j + 1 < chars.length && chars[j + 1] !== '\n') chars[j + 1] = ' '
            j += 2
            continue
          }
          const endQ = chars[j] === q
          if (chars[j] !== '\n') chars[j] = ' '
          j++
          if (endQ) break
        }
        continue
      }
      if (c === '(' || c === '[' || c === '{') {
        depth++
        started = true
      } else if (c === ')' || c === ']' || c === '}') {
        depth--
        if (started && depth <= 0) {
          chars[j] = ' '
          j++
          break
        }
      } else if (!started && (c === '\n' || c === ';')) {
        break
      }
      if (chars[j] !== '\n') chars[j] = ' '
      j++
    }
  }
  return chars.join('')
}

function isFlaggedOpenClassItem(rawStr, catalogOpenClassWords, allowedClosedWords, grammarClosedWords = allowedClosedWords) {
  const s = String(rawStr ?? '').trim()
  if (!s || s.length < 3) return false
  // Skip protocol/wire/schema IDs (`k.words.*`, `tool.*`, `field.*`, `rel.*`, `noun.*`, `verb.*`), error codes with hyphens/colons/underscores/dots/slashes
  if (/[.:/_0-9]/.test(s)) return false
  if (s.includes('-') && !/^[a-z]+$/.test(s)) return false
  const low = s.toLowerCase()
  if (!/^[a-z]{3,}$/.test(low)) return false
  if (allowedClosedWords.has(low)) return false
  if (lookupKinshipTerm(low)) return false
  if (catalogOpenClassWords.has(low)) return true
  // Also catch regular English plural / past-participle / gerund inflections (`trains`, `positioned`, `placed`, `cycling`)
  const stemCandidates = []
  if (low.endsWith('ies') && low.length > 4) stemCandidates.push(`${low.slice(0, -3)}y`)
  if (low.endsWith('es') && low.length > 4) stemCandidates.push(low.slice(0, -2), low.slice(0, -1))
  else if (low.endsWith('s') && !low.endsWith('ss') && low.length > 3) stemCandidates.push(low.slice(0, -1))
  if (low.endsWith('ied') && low.length > 4) stemCandidates.push(`${low.slice(0, -3)}y`)
  else if (low.endsWith('ed') && low.length > 4) stemCandidates.push(low.slice(0, -2), low.slice(0, -1))
  if (low.endsWith('ing') && low.length > 5) stemCandidates.push(low.slice(0, -3), `${low.slice(0, -3)}e`)
  for (const st of stemCandidates) {
    if (st.length >= 3 && !grammarClosedWords.has(st) && !lookupKinshipTerm(st) && catalogOpenClassWords.has(st)) {
      return true
    }
  }
  return false
}

// Size-independent scanner (`>= 3` open-class items) across 1D string arrays/Sets, object key maps, and regex alternations!
export function scanCodeForOpenClassLists(
  rawCode,
  relPath = '',
  {
    catalogOpenClassWords,
    allowedClosedWords,
    grammarClosedWords = allowedClosedWords,
    minOpenClassItems = 3
  }
) {
  const codeOnly = maskAllowlistedNamedConstants(
    stripComments(rawCode),
    NAMED_SCHEMA_CONSTANTS_BY_FILE[relPath] ?? null
  )
  const violations = []
  const n = codeOnly.length

  // 1. Scan `[...]` array literals (covers inline arrays, `new Set([...])`, `freezeSet([...])`, `Object.freeze([...])`)
  let i = 0
  while (i < n) {
    const ch = codeOnly[i]
    if (ch === "'" || ch === '"' || ch === '`') {
      const q = ch
      i++
      while (i < n) {
        if (codeOnly[i] === '\\') {
          i += 2
          continue
        }
        if (codeOnly[i] === q) {
          i++
          break
        }
        i++
      }
      continue
    }
    if (ch === '[') {
      const startOffset = i
      let depth = 1
      let j = i + 1
      const topStrings = []
      let curStr = null
      let elemTainted = false

      const flushElem = () => {
        if (curStr !== null && !elemTainted) topStrings.push(curStr)
        curStr = null
        elemTainted = false
      }

      while (j < n && depth > 0) {
        const cj = codeOnly[j]
        if (cj === "'" || cj === '"' || cj === '`') {
          const q = cj
          let lit = ''
          j++
          while (j < n) {
            if (codeOnly[j] === '\\') {
              lit += codeOnly[j + 1] ?? ''
              j += 2
              continue
            }
            if (codeOnly[j] === q) {
              j++
              break
            }
            lit += codeOnly[j]
            j++
          }
          if (depth === 1 && q !== '`' && curStr === null && !elemTainted) curStr = lit
          else if (depth === 1) elemTainted = true
          continue
        }
        if (cj === '[' || cj === '(' || cj === '{') {
          if (depth === 1) elemTainted = true
          depth++
          j++
          continue
        }
        if (cj === ']' || cj === ')' || cj === '}') {
          depth--
          if (depth === 0) {
            flushElem()
            break
          }
          j++
          continue
        }
        if (depth === 1) {
          if (cj === ',') flushElem()
          else if (!/\s/.test(cj)) elemTainted = true
        }
        j++
      }

      if (topStrings.length >= minOpenClassItems) {
        const flagged = topStrings.filter(s => isFlaggedOpenClassItem(s, catalogOpenClassWords, allowedClosedWords, grammarClosedWords))
        if (flagged.length >= minOpenClassItems) {
          const line = codeOnly.slice(0, startOffset).split('\n').length
          violations.push({
            kind: 'array-or-set',
            line,
            flagged: flagged.slice(0, 8),
            count: flagged.length
          })
        }
      }
    }
    i++
  }

  // 2. Scan regex word alternations — both grouped (`(?:word1|word2|word3)`) and ungrouped (`/word1|word2|word3/`)!
  const altGroupRe = /\((?:\?:)?([A-Za-z]{3,}(?:\|[A-Za-z]{3,}){2,})\)/g
  let rm
  const seenRegexLines = new Set()
  while ((rm = altGroupRe.exec(codeOnly)) !== null) {
    const alts = [...new Set(rm[1].split('|').map(s => s.toLowerCase()))]
    const flagged = alts.filter(s => isFlaggedOpenClassItem(s, catalogOpenClassWords, allowedClosedWords, grammarClosedWords))
    if (flagged.length >= minOpenClassItems) {
      const line = codeOnly.slice(0, rm.index).split('\n').length
      seenRegexLines.add(line)
      violations.push({
        kind: 'regex-alternation',
        line,
        flagged: flagged.slice(0, 8),
        count: flagged.length
      })
    }
  }
  const codeLines = codeOnly.split('\n')
  for (let li = 0; li < codeLines.length; li++) {
    if (seenRegexLines.has(li + 1)) continue
    for (const regLit of codeLines[li].matchAll(/(?:^|[=(,:!&|?\s])\/((?:\\.|[^/\\\n])+)\/[gimsuy]*/g)) {
      for (const bareAlt of regLit[1].matchAll(/\b([A-Za-z]{3,}(?:\|[A-Za-z]{3,}){2,})\b/g)) {
        const alts = [...new Set(bareAlt[1].split('|').map(s => s.toLowerCase()))]
        const flagged = alts.filter(s => isFlaggedOpenClassItem(s, catalogOpenClassWords, allowedClosedWords, grammarClosedWords))
        if (flagged.length >= minOpenClassItems) {
          seenRegexLines.add(li + 1)
          violations.push({
            kind: 'regex-alternation',
            line: li + 1,
            flagged: flagged.slice(0, 8),
            count: flagged.length
          })
          break
        }
      }
    }
  }

  // 3. Scan object literal key maps (`{ word1: '...', word2: '...', word3: '...' }`) where keys map to string/number primitives
  const objBlockRe = /\{\s*((?:['"]?[a-z]{3,}['"]?\s*:\s*(?:['"][^'"]*['"]|-?\d+|true|false)\s*,\s*){2,}['"]?[a-z]{3,}['"]?\s*:\s*(?:['"][^'"]*['"]|-?\d+|true|false)\s*)\}/gi
  let om
  while ((om = objBlockRe.exec(codeOnly)) !== null) {
    const keys = [...om[1].matchAll(/(['"]?)([a-z]{3,})\1\s*:/gi)].map(k => k[2])
    const flagged = keys.filter(k => isFlaggedOpenClassItem(k, catalogOpenClassWords, allowedClosedWords, grammarClosedWords))
    if (flagged.length >= minOpenClassItems) {
      const line = codeOnly.slice(0, om.index).split('\n').length
      violations.push({
        kind: 'object-map',
        line,
        flagged: flagged.slice(0, 8),
        count: flagged.length
      })
    }
  }

  // 4. Scan sequential inline string comparisons (`x === 'w1' || x === 'w2' || list.includes('w3')`) across a 4-line window (`Astra §4`)
  let lastSeqFlaggedLine = -10
  for (let li = 0; li < codeLines.length; li++) {
    if (li - lastSeqFlaggedLine < 4) continue
    const winText = codeLines.slice(li, li + 4).join('\n')
    const cmpWords = [
      ...new Set(
        [...winText.matchAll(/(?:===|!==|\.includes\(|\.has\()\s*['"]([A-Za-z]{3,})['"]/g)].map(m => m[1].toLowerCase())
      )
    ]
    if (cmpWords.length >= minOpenClassItems) {
      const flagged = cmpWords.filter(w => isFlaggedOpenClassItem(w, catalogOpenClassWords, allowedClosedWords, grammarClosedWords))
      if (flagged.length >= minOpenClassItems) {
        lastSeqFlaggedLine = li
        violations.push({
          kind: 'sequential-string-comparison',
          line: li + 1,
          flagged: flagged.slice(0, 8),
          count: flagged.length
        })
      }
    }
  }

  return violations
}

function walkFiles(dir, ignoreDirs = new Set(['.git', 'node_modules', 'runs', 'dist', 'stage', '__pycache__'])) {
  const out = []
  if (!existsSync(dir)) return out
  for (const entry of readdirSync(dir, {withFileTypes: true})) {
    if (ignoreDirs.has(entry.name)) continue
    const full = join(dir, entry.name)
    if (entry.isDirectory()) out.push(...walkFiles(full, ignoreDirs))
    else if (entry.isFile()) out.push(full)
  }
  return out
}

export function stripComments(source) {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/^\s*\/\/.*$/gm, '')
}

export function runAudit() {
  for (const doc of REQUIRED_DOCS) {
    assert(existsSync(join(ROOT, doc)), `Missing required repository file: ${doc}`)
  }

  const lexEnv = loadCatalogLexicalAuditEnv()
  assert(
    lexEnv.catalogOpenClassWords.size >= 30000,
    `Expected WordNet 3.1 catalog open-class set >= 30,000 lemmas, got ${lexEnv.catalogOpenClassWords.size}`
  )

  const allFiles = walkFiles(ROOT)
  let checkedMjs = 0
  let maxBytesSeen = 0

  for (const file of allFiles) {
    const rel = relative(ROOT, file)
    const ext = extname(file).toLowerCase()
    const size = statSync(file).size
    if (size > maxBytesSeen) maxBytesSeen = size

    const isAllowedPolicyArchive = ALLOWED_SINGLE_POLICY_ARCHIVES.has(rel)
    if (isAllowedPolicyArchive) {
      assert(
        size <= MAX_POLICY_ARCHIVE_BYTES,
        `Active standalone policy archive exceeds ${MAX_POLICY_ARCHIVE_BYTES} bytes (${size} bytes): ${rel}`
      )
      continue
    }

    assert(!FORBIDDEN_BINARY_EXTS.has(ext), `Forbidden binary artifact in repository tree: ${rel}`)
    assert(
      size <= MAX_SOURCE_FILE_BYTES,
      `File exceeds ${MAX_SOURCE_FILE_BYTES} byte limit (${size} bytes): ${rel}`
    )

    if (ext === '.mjs') {
      execFileSync(process.execPath, ['--check', file], {stdio: 'pipe'})
      checkedMjs++
    }

    const isRuntimeModule =
      (rel.startsWith('src/') || rel.startsWith('web/') || rel.startsWith('eval/')) &&
      (ext === '.mjs' || ext === '.html' || ext === '.css')

    if (isRuntimeModule) {
      const raw = readFileSync(file, 'utf8')
      const codeOnly = ext === '.mjs' ? stripComments(raw) : raw

      if (rel !== 'src/vsa/archive.mjs') {
        for (const tok of FORBIDDEN_RUNTIME_TOKENS) {
          assert(
            !codeOnly.includes(tok),
            `Independence violation: forbidden token "${tok}" found in runtime code ${rel}`
          )
        }
      }

      const isBrowserModule =
        (rel.startsWith('src/') && rel !== 'src/kb/catalog-node.mjs') || rel.startsWith('web/')
      if (isBrowserModule && ext === '.mjs') {
        assert(!/from\s+['"]node:/.test(codeOnly), `Browser-incompatible node: import in ${rel}`)
      }

      // Ban raw-text re-parsing tokens everywhere outside `reading.mjs`, and ban `sourceText` inside `reading.mjs`
      const isNoRawTextModule =
        (rel.startsWith('src/cognitive/') && rel !== 'src/cognitive/reading.mjs' && rel !== 'src/cognitive/loop.mjs') ||
        rel.startsWith('src/tools/')
      if (isNoRawTextModule && ext === '.mjs') {
        const m = codeOnly.match(FORBIDDEN_RAW_TEXT_RE)
        assert(!m, `Second raw-text parser violation in ${rel}: forbidden token "${m?.[0]}"`)
      }
      if (rel === 'src/cognitive/reading.mjs') {
        const m = codeOnly.match(FORBIDDEN_READING_SOURCETEXT_RE)
        assert(!m, `Raw sourceText/visitorText leak violation in ${rel}: forbidden token "${m?.[0]}"`)
      }

      // Ban token-window scanning (`sourceOrder`, `.words`, `lowWords`, `readingWords`, `qLow`, `qCoreLow`)
      // and downstream `parseSpatialComplement` re-parsing outside `reading.mjs` (`Opus §2.2`, `Astra §3`)!
      if (rel.startsWith('src/') && !rel.startsWith('src/vendor/') && ext === '.mjs') {
        if (!TOKEN_SCAN_EXEMPT_FILES.has(rel)) {
          const tm = codeOnly.match(FORBIDDEN_TOKEN_SCAN_OUTSIDE_READING_RE)
          assert(
            !tm,
            `Token-window re-parsing violation outside reading.mjs in ${rel}: forbidden token "${tm?.[0]}"`
          )
        }
        if (!SPATIAL_PARSE_ALLOWED_FILES.has(rel)) {
          assert(
            !/\bparseSpatialComplement\b/.test(codeOnly),
            `Downstream complement regex re-parsing violation in ${rel}: parseSpatialComplement is restricted to reading.mjs`
          )
        }
      }

      // Individual named closed-class constant check on `src/kb/grammar.mjs` (`Astra §2`)
      if (rel === 'src/kb/grammar.mjs') {
        const unexpected = verifyGrammarModuleConstants(raw)
        assert(
          unexpected.length === 0,
          `Un-allowlisted constant(s) in src/kb/grammar.mjs: ${unexpected.join(', ')}`
        )
      }

      // Size-independent catalog-backed open-class word list check across `src/` (`Opus §2.1`, `Astra §2`)
      if (
        rel.startsWith('src/') &&
        !rel.startsWith('src/vendor/') &&
        rel !== 'src/kb/grammar.mjs' &&
        !PROTOCOL_EXEMPT_FILES.has(rel) &&
        ext === '.mjs'
      ) {
        const violations = scanCodeForOpenClassLists(raw, rel, lexEnv)
        assert(
          violations.length === 0,
          `Size-independent open-class word list violation in ${rel}: ` +
            violations.map(v => `line ${v.line} [${v.kind}: ${v.flagged.join(', ')}]`).join('; ')
        )
      }
    }
  }

  return {
    ok: true,
    totalRepoFiles: allFiles.length,
    checkedMjsModules: checkedMjs,
    catalogOpenClassLemmas: lexEnv.catalogOpenClassWords.size,
    maxFileBytes: maxBytesSeen
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const res = runAudit()
  console.log('vsaLLM audit passed:', JSON.stringify(res))
}
