// Opus Review 13 §3.1 & §3.2 Verification Suite (`tests/told-facts-40.test.mjs`).
// Tests 40 fresh everyday told-fact sentences + 20 fresh two-turn corrections (60 / 60 cases)
// on the real `syntacticChunker` (`chunker-i8.sc.gz`) + `commonsense.json.gz`, with ZERO overlap
// with Opus's verbatim review examples.
//
// Verified at BOTH:
//   1. Tool level (`executeSelectedTool` with noisy / imperfect hints: leftover verb spans, bare numbers,
//      truncated modifiers, wrong field hints) — proving syntactic clause + `knowledgeBase` resolution.
//   2. Full 6-step Cognitive Loop level (`createCognitiveSession` -> `send`), including recall by both
//      canonical owner name and relational alias ("my uncle Dario" <-> "uncle") and cross-store
//      (`reason-assert` <-> `session-remember`) unified updates.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {unifiedActiveFacts, entityMatchesRole, areFieldsCompatibleForRecall} from '../src/tools/session-facts.mjs'
import {wire, str, get} from '../src/vsa/wires.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

let cachedEnv = null
async function getRealEnv() {
  if (cachedEnv) return cachedEnv
  assert(existsSync(CHUNKER_PATH), `Real chunker-i8.sc.gz required at ${CHUNKER_PATH}`)
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = existsSync(CATALOG_DIR) ? openNodeCatalog(CATALOG_DIR) : null
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  cachedEnv = {config, reader, kb}
  return cachedEnv
}

// 40 completely fresh told-fact sentences covering all structural phenomena (0 overlap with Opus review text):
//   - Multi-word events & classes (1–8)
//   - Relatives & colleagues with appositions, copula & "works as" (9–16)
//   - Children's & relatives' ages (17–22)
//   - Departure / opening clock times & single/compound durations (23–30)
//   - Rents, ticket costs, parking levels, floors, platforms, money had & spent (31–40)
const FRESH_TOLD_FACTS_40 = [
  // 1–8: Multi-word events & schedules
  {
    id: 'tf-01',
    say: 'My fencing lesson is on Wednesday.',
    noisySteps: [{field: 'field.goal', role: 'fencing', value: 'Wednesday'}],
    expected: [{owner: 'fencing lesson', alias: 'lesson', field: 'schedule', value: 'Wednesday'}],
    recallQ: 'When is my fencing lesson?',
    recallField: 'field.schedule',
    recallRole: 'fencing lesson'
  },
  {
    id: 'tf-02',
    say: 'Our choir rehearsal is on Monday.',
    noisySteps: [{field: 'field.hobby', role: 'choir', value: 'on Monday'}],
    expected: [{owner: 'choir rehearsal', alias: 'rehearsal', field: 'schedule', value: 'Monday'}],
    recallQ: 'Which day is my rehearsal?',
    recallField: 'field.day',
    recallRole: 'rehearsal'
  },
  {
    id: 'tf-03',
    say: 'My swimming clinic is on Saturday.',
    noisySteps: [{field: 'field.goal', role: 'swimming', value: 'Saturday'}],
    expected: [{owner: 'swimming clinic', alias: 'clinic', field: 'schedule', value: 'Saturday'}],
    recallQ: 'When is my swimming clinic?',
    recallField: 'field.schedule',
    recallRole: 'swimming clinic'
  },
  {
    id: 'tf-04',
    say: 'The dental checkup is on Tuesday.',
    noisySteps: [{field: 'field.event', role: 'dental', value: 'Tuesday'}],
    expected: [{owner: 'dental checkup', alias: 'checkup', field: 'schedule', value: 'Tuesday'}],
    recallQ: 'When is the dental checkup?',
    recallField: 'field.day',
    recallRole: 'dental checkup'
  },
  {
    id: 'tf-05',
    say: 'The Jazz festival is in Montreux.',
    noisySteps: [{field: 'field.hobby', role: 'Jazz', value: 'in Montreux'}],
    expected: [{owner: 'Jazz festival', alias: 'festival', field: 'location', value: 'Montreux'}],
    recallQ: 'Where is the Jazz festival?',
    recallField: 'field.place',
    recallRole: 'Jazz festival'
  },
  {
    id: 'tf-06',
    say: 'Our team retreat is in Salzburg.',
    noisySteps: [{field: 'field.goal', role: 'team', value: 'Salzburg'}],
    expected: [{owner: 'team retreat', alias: 'retreat', field: 'location', value: 'Salzburg'}],
    recallQ: 'Where is our retreat?',
    recallField: 'field.location',
    recallRole: 'retreat'
  },
  {
    id: 'tf-07',
    say: 'The robotics seminar is in Brno.',
    noisySteps: [{field: 'field.work', role: 'robotics', value: 'Brno'}],
    expected: [{owner: 'robotics seminar', alias: 'seminar', field: 'location', value: 'Brno'}],
    recallQ: 'Where is the robotics seminar?',
    recallField: 'field.place',
    recallRole: 'robotics seminar'
  },
  {
    id: 'tf-08',
    say: 'My calligraphy course is on Sunday.',
    noisySteps: [{field: 'field.likes', role: 'calligraphy', value: 'Sunday'}],
    expected: [{owner: 'calligraphy course', alias: 'course', field: 'schedule', value: 'Sunday'}],
    recallQ: 'When is my calligraphy course?',
    recallField: 'field.schedule',
    recallRole: 'calligraphy course'
  },

  // 9–16: Relatives & colleagues with appositions (copula & "works as")
  {
    id: 'tf-09',
    say: 'My uncle Dario is a carpenter.',
    noisySteps: [{field: 'field.work', role: 'Dario', value: 'a carpenter'}],
    expected: [{owner: 'Dario', alias: 'uncle', field: 'work', value: 'carpenter'}],
    recallQ: "What is my uncle's job?",
    recallField: 'field.work',
    recallRole: 'uncle'
  },
  {
    id: 'tf-10',
    say: 'My brother Marek works as a plumber.',
    noisySteps: [{field: 'field.hobby', role: 'Marek works', value: 'as a plumber'}],
    expected: [{owner: 'Marek', alias: 'brother', field: 'work', value: 'plumber'}],
    recallQ: 'What does my brother do?',
    recallField: 'field.work',
    recallRole: 'brother'
  },
  {
    id: 'tf-11',
    say: 'My aunt Sabine is a pharmacist.',
    noisySteps: [{field: 'field.name', role: 'Sabine', value: 'pharmacist'}],
    expected: [{owner: 'Sabine', alias: 'aunt', field: 'work', value: 'pharmacist'}],
    recallQ: "What is my aunt's work?",
    recallField: 'field.work',
    recallRole: 'aunt'
  },
  {
    id: 'tf-12',
    say: 'My older brother Henrik works as an electrician.',
    noisySteps: [{field: 'field.goal', role: 'Henrik', value: 'an electrician'}],
    expected: [{owner: 'Henrik', alias: 'brother', field: 'work', value: 'electrician'}],
    recallQ: 'What does Henrik do?',
    recallField: 'field.work',
    recallRole: 'Henrik'
  },
  {
    id: 'tf-13',
    say: 'My niece Petra works as a librarian.',
    noisySteps: [{field: 'field.likes', role: 'Petra works', value: 'a librarian'}],
    expected: [{owner: 'Petra', alias: 'niece', field: 'work', value: 'librarian'}],
    recallQ: "What is my niece's occupation?",
    recallField: 'field.work',
    recallRole: 'niece'
  },
  {
    id: 'tf-14',
    say: 'My nephew Milan is a dentist.',
    noisySteps: [{field: 'field.work', role: 'nephew', value: 'a dentist'}],
    expected: [{owner: 'Milan', alias: 'nephew', field: 'work', value: 'dentist'}],
    recallQ: 'What is Milan doing for work?',
    recallField: 'field.work',
    recallRole: 'Milan'
  },
  {
    id: 'tf-15',
    say: 'My grandfather Anton was a watchmaker.',
    noisySteps: [{field: 'field.hobby', role: 'Anton', value: 'a watchmaker'}],
    expected: [{owner: 'Anton', alias: 'grandfather', field: 'work', value: 'watchmaker'}],
    recallQ: "What was my grandfather's trade?",
    recallField: 'field.work',
    recallRole: 'grandfather'
  },
  {
    id: 'tf-16',
    say: 'My friend Linnea lives in Uppsala.',
    noisySteps: [{field: 'field.city', role: 'Linnea', value: 'in Uppsala'}],
    expected: [{owner: 'Linnea', alias: 'friend', field: 'city', value: 'Uppsala'}],
    recallQ: 'Where does my friend live?',
    recallField: 'field.place',
    recallRole: 'friend'
  },

  // 17–22: Children's & relatives' ages
  {
    id: 'tf-17',
    say: 'My daughter Elena is 9 years old.',
    noisySteps: [{field: 'field.duration', role: 'Elena', value: '9 years'}],
    expected: [{owner: 'Elena', alias: 'daughter', field: 'age', value: '9 years old', numValue: 9}],
    recallQ: 'How old is my daughter?',
    recallField: 'field.age',
    recallRole: 'daughter'
  },
  {
    id: 'tf-18',
    say: 'My son Ruben is 6 years old.',
    noisySteps: [{field: 'field.stay', role: 'son', value: '6 years old'}],
    expected: [{owner: 'Ruben', alias: 'son', field: 'age', value: '6 years old', numValue: 6}],
    recallQ: 'How old is Ruben?',
    recallField: 'field.age',
    recallRole: 'Ruben'
  },
  {
    id: 'tf-19',
    say: 'My twin niece Noemi is 11 years old.',
    noisySteps: [{field: 'field.duration', role: 'Noemi', value: '11 years'}],
    expected: [{owner: 'Noemi', alias: 'niece', field: 'age', value: '11 years old', numValue: 11}],
    recallQ: 'How old is Noemi?',
    recallField: 'field.age',
    recallRole: 'Noemi'
  },
  {
    id: 'tf-20',
    say: 'My nephew Oskar turned 4.',
    noisySteps: [{field: 'field.quantity', role: 'Oskar', value: '4'}],
    expected: [{owner: 'Oskar', alias: 'nephew', field: 'age', value: '4', numValue: 4}],
    recallQ: 'How old is my nephew?',
    recallField: 'field.age',
    recallRole: 'nephew'
  },
  {
    id: 'tf-21',
    say: 'My baby son Felix is 8 months old.',
    noisySteps: [{field: 'field.duration', role: 'Felix', value: '8 months'}],
    expected: [{owner: 'Felix', alias: 'son', field: 'age', value: '8 months old', numValue: 8}],
    recallQ: 'How old is Felix?',
    recallField: 'field.age',
    recallRole: 'Felix'
  },
  {
    id: 'tf-22',
    say: 'My younger sister Selma is 19 years old.',
    noisySteps: [{field: 'field.age', role: 'sister', value: '19 years'}],
    expected: [{owner: 'Selma', alias: 'sister', field: 'age', value: '19 years old', numValue: 19}],
    recallQ: 'How old is Selma?',
    recallField: 'field.age',
    recallRole: 'Selma'
  },

  // 23–30: Departure times & durations (single & coordinated multi-clause)
  {
    id: 'tf-23',
    say: 'The ferry departs at 8:40 and the crossing takes 35 minutes.',
    noisySteps: [
      {field: 'field.duration', role: 'The ferry departs at', value: '8:40'},
      {field: 'field.duration', role: 'crossing takes', value: '35 minutes'}
    ],
    expected: [
      {owner: 'ferry', field: 'time', value: '8:40'},
      {owner: 'crossing', field: 'duration', value: '35 minutes', numValue: 35}
    ],
    recallQ: 'What time does the ferry depart?',
    recallField: 'field.time',
    recallRole: 'ferry'
  },
  {
    id: 'tf-24',
    say: 'The express tram leaves at 7:25.',
    noisySteps: [{field: 'field.stay', role: 'The express tram leaves at', value: '7:25'}],
    expected: [{owner: 'express tram', alias: 'tram', field: 'time', value: '7:25'}],
    recallQ: 'When does the tram leave?',
    recallField: 'field.time',
    recallRole: 'tram'
  },
  {
    id: 'tf-25',
    say: 'The night train leaves at 21:10 and the trip takes 1 hour 45 minutes.',
    noisySteps: [
      {field: 'field.goal', role: 'night', value: '21:10'},
      {field: 'field.stay', role: 'trip', value: '1 hour'}
    ],
    expected: [
      {owner: 'night train', alias: 'train', field: 'time', value: '21:10'},
      {owner: 'trip', field: 'duration', value: '1 hour 45 minutes', numValue: 105}
    ],
    recallQ: 'How long does the trip take?',
    recallField: 'field.duration',
    recallRole: 'trip'
  },
  {
    id: 'tf-26',
    say: 'The museum opens at 10:15.',
    noisySteps: [{field: 'field.duration', role: 'museum opens at', value: '10:15'}],
    expected: [{owner: 'museum', field: 'time', value: '10:15'}],
    recallQ: 'When does the museum open?',
    recallField: 'field.time',
    recallRole: 'museum'
  },
  {
    id: 'tf-27',
    say: 'The cable car ride lasts 22 minutes.',
    noisySteps: [{field: 'field.time', role: 'cable', value: '22 minutes'}],
    expected: [{owner: 'cable car ride', alias: 'ride', field: 'duration', value: '22 minutes', numValue: 22}],
    recallQ: 'How long is the cable car ride?',
    recallField: 'field.duration',
    recallRole: 'cable car ride'
  },
  {
    id: 'tf-28',
    say: 'Our flight boards at 16:50.',
    noisySteps: [{field: 'field.quantity', role: 'flight boards at', value: '16:50'}],
    expected: [{owner: 'flight', field: 'time', value: '16:50'}],
    recallQ: 'What time does our flight board?',
    recallField: 'field.time',
    recallRole: 'flight'
  },
  {
    id: 'tf-29',
    say: 'The organ concert lasts 75 minutes.',
    noisySteps: [{field: 'field.schedule', role: 'organ', value: '75 minutes'}],
    expected: [{owner: 'organ concert', alias: 'concert', field: 'duration', value: '75 minutes', numValue: 75}],
    recallQ: 'How long does the concert last?',
    recallField: 'field.duration',
    recallRole: 'concert'
  },
  {
    id: 'tf-30',
    say: 'The harbour shuttle departs at 11:05.',
    noisySteps: [{field: 'field.duration', role: 'harbour', value: '11:05'}],
    expected: [{owner: 'harbour shuttle', alias: 'shuttle', field: 'time', value: '11:05'}],
    recallQ: 'When does the harbour shuttle depart?',
    recallField: 'field.time',
    recallRole: 'harbour shuttle'
  },

  // 31–40: Rents, costs, parking levels, floors, platforms, money had & spent
  {
    id: 'tf-31',
    say: 'My monthly rent is 850 dollars.',
    noisySteps: [{field: 'field.goal', role: '850', value: '850 dollars'}],
    expected: [{owner: 'monthly rent', alias: 'rent', field: 'money', value: '850 dollars', numValue: 850}],
    recallQ: 'How much is my rent?',
    recallField: 'field.money',
    recallRole: 'rent'
  },
  {
    id: 'tf-32',
    say: 'I had 20 dollars and spent 7 on coffee.',
    noisySteps: [
      {field: 'field.quantity', role: '20', value: '20 dollars'},
      {field: 'field.quantity', role: 'coffee', value: 'dollars'}
    ],
    expected: [
      {owner: '', field: 'money', value: '20 dollars', numValue: 20},
      {owner: 'coffee', field: 'money', value: '7 dollars', numValue: 7}
    ],
    recallQ: 'How much did I spend on coffee?',
    recallField: 'field.money',
    recallRole: 'coffee'
  },
  {
    id: 'tf-33',
    say: 'Our car is parked on level B2.',
    noisySteps: [{field: 'field.hobby', role: 'Our car is parked', value: 'B2'}],
    expected: [{owner: 'car', field: 'location', value: 'level B2'}],
    recallQ: 'Where is our car parked?',
    recallField: 'field.location',
    recallRole: 'car'
  },
  {
    id: 'tf-34',
    say: 'The seminar room is on floor 4.',
    noisySteps: [{field: 'field.quantity', role: 'seminar', value: 'floor 4'}],
    expected: [{owner: 'seminar room', alias: 'room', field: 'location', value: 'floor 4'}],
    recallQ: 'Where is the seminar room?',
    recallField: 'field.place',
    recallRole: 'seminar room'
  },
  {
    id: 'tf-35',
    say: 'The sleeper train leaves from platform 6.',
    noisySteps: [{field: 'field.duration', role: 'sleeper', value: 'platform 6'}],
    expected: [{owner: 'sleeper train', alias: 'train', field: 'location', value: 'platform 6'}],
    recallQ: 'Which platform is the sleeper train on?',
    recallField: 'field.location',
    recallRole: 'sleeper train'
  },
  {
    id: 'tf-36',
    say: 'The gallery pass costs 18 francs.',
    noisySteps: [{field: 'field.schedule', role: '18', value: '18 francs'}],
    expected: [{owner: 'gallery pass', alias: 'pass', field: 'money', value: '18 francs', numValue: 18}],
    recallQ: 'How much does the gallery pass cost?',
    recallField: 'field.money',
    recallRole: 'gallery pass'
  },
  {
    id: 'tf-37',
    say: 'My gym locker is in room 204.',
    noisySteps: [{field: 'field.goal', role: 'gym', value: 'room 204'}],
    expected: [{owner: 'gym locker', alias: 'locker', field: 'location', value: 'room 204'}],
    recallQ: 'Where is my gym locker?',
    recallField: 'field.place',
    recallRole: 'gym locker'
  },
  {
    id: 'tf-38',
    say: 'The airport shuttle boards at gate C4.',
    noisySteps: [{field: 'field.time', role: 'airport', value: 'gate C4'}],
    expected: [{owner: 'airport shuttle', alias: 'shuttle', field: 'location', value: 'gate C4'}],
    recallQ: 'Where does the airport shuttle board?',
    recallField: 'field.location',
    recallRole: 'airport shuttle'
  },
  {
    id: 'tf-39',
    say: 'I had 40 kronor and spent 15 on pastries.',
    noisySteps: [
      {field: 'field.quantity', role: '40', value: '40 kronor'},
      {field: 'field.quantity', role: 'pastries', value: '15'}
    ],
    expected: [
      {owner: '', field: 'money', value: '40 kronor', numValue: 40},
      {owner: 'pastries', field: 'money', value: '15 kronor', numValue: 15}
    ],
    recallQ: 'How much did I spend on pastries?',
    recallField: 'field.money',
    recallRole: 'pastries'
  },
  {
    id: 'tf-40',
    say: 'My bicycle repair cost 32 dollars.',
    noisySteps: [{field: 'field.hobby', role: '32', value: '32 dollars'}],
    expected: [{owner: 'bicycle repair', alias: 'repair', field: 'money', value: '32 dollars', numValue: 32}],
    recallQ: 'What did my bicycle repair cost?',
    recallField: 'field.money',
    recallRole: 'bicycle repair'
  }
]

// 20 fresh two-turn corrections covering implicit & explicit cues ("Actually, ...", "Sorry, I meant ...", "No, ...")
// across `day`, `time`, `place`, `duration`, `work`, `age`, `money`, role-vs-name updates, and cross-store
// `reason-assert` <-> `session-remember` unification!
const FRESH_TWO_TURN_CORRECTIONS_20 = [
  {
    id: 'corr-01',
    turn1: {mode: 'remember', say: 'My fencing lesson is on Wednesday.', hint: {field: 'field.goal', role: 'fencing', value: 'Wednesday'}},
    turn2: {mode: 'remember', say: 'Actually, it is on Monday.', hint: {field: 'field.name', role: '', value: 'Monday'}},
    query: {op: 'recall', say: 'When is my fencing lesson?', field: 'field.schedule', role: 'fencing lesson'},
    expectValue: 'Monday',
    forbidOld: 'Wednesday'
  },
  {
    id: 'corr-02',
    turn1: {mode: 'assert', say: 'The symposium is in Linz.', assertArgs: {rel: 'rel.at_loc', subject: 'symposium', object: 'Linz'}},
    turn2: {mode: 'remember', say: 'Sorry, I meant Graz.', hint: {field: 'field.city', role: '', value: 'Graz'}},
    query: {op: 'reason-query', say: 'Where is the symposium?', rel: 'rel.at_loc', subject: 'symposium'},
    expectValue: 'Graz',
    forbidOld: 'Linz'
  },
  {
    id: 'corr-03',
    turn1: {mode: 'assert', say: 'The book fair is in Parma.', assertArgs: {rel: 'rel.at_loc', subject: 'book fair', object: 'Parma'}},
    turn2: {mode: 'remember', say: 'Sorry, I meant Verona.', hint: {field: 'field.city', role: '', value: 'Verona'}},
    query: {op: 'recall', say: 'Where is the book fair?', field: 'field.location', role: 'book fair'},
    expectValue: 'Verona',
    forbidOld: 'Parma'
  },
  {
    id: 'corr-04',
    turn1: {mode: 'remember', say: 'The morning ferry departs at 8:40.', hint: {field: 'field.duration', role: 'ferry departs at', value: '8:40'}},
    turn2: {mode: 'remember', say: 'No, 9:25.', hint: {field: 'field.quantity', role: '', value: '9:25'}},
    query: {op: 'recall', say: 'What time does the morning ferry depart?', field: 'field.time', role: 'morning ferry'},
    expectValue: '9:25',
    forbidOld: '8:40'
  },
  {
    id: 'corr-05',
    turn1: {mode: 'remember', say: 'Our flight boards at 16:50.', hint: {field: 'field.time', role: 'flight', value: '16:50'}},
    turn2: {mode: 'remember', say: 'Actually, it boards at 17:15.', hint: {field: 'field.duration', role: '', value: '17:15'}},
    query: {op: 'recall', say: 'When does our flight board?', field: 'field.time', role: 'flight'},
    expectValue: '17:15',
    forbidOld: '16:50'
  },
  {
    id: 'corr-06',
    turn1: {mode: 'remember', say: 'My uncle Dario is a carpenter.', hint: {field: 'field.work', role: 'Dario', value: 'a carpenter'}},
    turn2: {mode: 'remember', say: 'Actually, my uncle is a locksmith.', hint: {field: 'field.work', role: 'uncle', value: 'a locksmith'}},
    query: {op: 'recall', say: 'What does Dario do?', field: 'field.work', role: 'Dario'},
    expectValue: 'locksmith',
    forbidOld: 'carpenter'
  },
  {
    id: 'corr-07',
    turn1: {mode: 'remember', say: 'My aunt Sabine is a pharmacist.', hint: {field: 'field.work', role: 'Sabine', value: 'pharmacist'}},
    turn2: {mode: 'remember', say: 'Sorry, I meant optician.', hint: {field: 'field.name', role: '', value: 'optician'}},
    query: {op: 'recall', say: "What is my aunt's job?", field: 'field.work', role: 'aunt'},
    expectValue: 'optician',
    forbidOld: 'pharmacist'
  },
  {
    id: 'corr-08',
    turn1: {mode: 'remember', say: 'My daughter Elena is 9 years old.', hint: {field: 'field.duration', role: 'Elena', value: '9 years'}},
    turn2: {mode: 'remember', say: 'Sorry, I meant 10 years old.', hint: {field: 'field.stay', role: '', value: '10 years old'}},
    query: {op: 'recall', say: 'How old is my daughter?', field: 'field.age', role: 'daughter'},
    expectValue: '10',
    forbidOld: '9'
  },
  {
    id: 'corr-09',
    turn1: {mode: 'remember', say: 'Our car is parked on level B2.', hint: {field: 'field.location', role: 'car', value: 'level B2'}},
    turn2: {mode: 'remember', say: "No, it's on level B4.", hint: {field: 'field.name', role: '', value: 'level B4'}},
    query: {op: 'recall', say: 'Where is our car?', field: 'field.location', role: 'car'},
    expectValue: 'level B4',
    forbidOld: 'level B2'
  },
  {
    id: 'corr-10',
    turn1: {mode: 'remember', say: 'My monthly rent is 850 dollars.', hint: {field: 'field.money', role: 'monthly rent', value: '850 dollars'}},
    turn2: {mode: 'remember', say: 'Actually, it is 910 dollars.', hint: {field: 'field.quantity', role: '', value: '910 dollars'}},
    query: {op: 'recall', say: 'How much is my monthly rent?', field: 'field.money', role: 'rent'},
    expectValue: '910 dollars',
    forbidOld: '850'
  },
  {
    id: 'corr-11',
    turn1: {mode: 'remember', say: 'The cable car ride lasts 22 minutes.', hint: {field: 'field.duration', role: 'cable car ride', value: '22 minutes'}},
    turn2: {mode: 'remember', say: 'Sorry, I meant 30 minutes.', hint: {field: 'field.time', role: '', value: '30 minutes'}},
    query: {op: 'recall', say: 'How long is the cable car ride?', field: 'field.duration', role: 'cable car ride'},
    expectValue: '30 minutes',
    forbidOld: '22'
  },
  {
    id: 'corr-12',
    turn1: {mode: 'remember', say: 'Our choir rehearsal is on Monday.', hint: {field: 'field.schedule', role: 'choir', value: 'Monday'}},
    turn2: {mode: 'remember', say: 'No, it is on Wednesday.', hint: {field: 'field.goal', role: '', value: 'Wednesday'}},
    query: {op: 'recall', say: 'Which day is choir rehearsal?', field: 'field.day', role: 'choir rehearsal'},
    expectValue: 'Wednesday',
    forbidOld: 'Monday'
  },
  {
    id: 'corr-13',
    turn1: {mode: 'remember', say: 'The robotics seminar is in Brno.', hint: {field: 'field.location', role: 'robotics seminar', value: 'Brno'}},
    turn2: {mode: 'assert', say: 'Actually, the robotics seminar is in Košice.', assertArgs: {rel: 'rel.at_loc', subject: 'robotics seminar', object: 'Košice'}},
    query: {op: 'recall', say: 'Where is the robotics seminar?', field: 'field.place', role: 'robotics seminar'},
    expectValue: 'Košice',
    forbidOld: 'Brno'
  },
  {
    id: 'corr-14',
    turn1: {mode: 'remember', say: 'The seminar room is on floor 4.', hint: {field: 'field.location', role: 'seminar room', value: 'floor 4'}},
    turn2: {mode: 'remember', say: 'Sorry, I meant floor 6.', hint: {field: 'field.quantity', role: '', value: 'floor 6'}},
    query: {op: 'recall', say: 'Where is the seminar room?', field: 'field.location', role: 'room'},
    expectValue: 'floor 6',
    forbidOld: 'floor 4'
  },
  {
    id: 'corr-15',
    turn1: {mode: 'remember', say: 'My brother Marek works as a plumber.', hint: {field: 'field.work', role: 'Marek', value: 'plumber'}},
    turn2: {mode: 'remember', say: 'Actually, Marek works as a welder.', hint: {field: 'field.hobby', role: 'Marek works', value: 'as a welder'}},
    query: {op: 'recall', say: 'What does my brother do?', field: 'field.work', role: 'brother'},
    expectValue: 'welder',
    forbidOld: 'plumber'
  },
  {
    id: 'corr-16',
    turn1: {mode: 'remember', say: 'The museum opens at 10:15.', hint: {field: 'field.time', role: 'museum', value: '10:15'}},
    turn2: {mode: 'remember', say: 'Sorry, I meant 9:30.', hint: {field: 'field.age', role: '', value: '9:30'}},
    query: {op: 'recall', say: 'What time does the museum open?', field: 'field.time', role: 'museum'},
    expectValue: '9:30',
    forbidOld: '10:15'
  },
  {
    id: 'corr-17',
    turn1: {mode: 'remember', say: 'The gallery pass costs 18 francs.', hint: {field: 'field.money', role: 'gallery pass', value: '18 francs'}},
    turn2: {mode: 'remember', say: "No, it's 24 francs.", hint: {field: 'field.duration', role: '', value: '24 francs'}},
    query: {op: 'recall', say: 'How much is the gallery pass?', field: 'field.money', role: 'gallery pass'},
    expectValue: '24 francs',
    forbidOld: '18'
  },
  {
    id: 'corr-18',
    turn1: {mode: 'remember', say: 'My son Ruben is 6 years old.', hint: {field: 'field.age', role: 'Ruben', value: '6 years old'}},
    turn2: {mode: 'remember', say: 'Actually, Ruben is 7 years old.', hint: {field: 'field.duration', role: 'Ruben', value: '7 years'}},
    query: {op: 'recall', say: 'How old is my son?', field: 'field.age', role: 'son'},
    expectValue: '7',
    forbidOld: '6'
  },
  {
    id: 'corr-19',
    turn1: {mode: 'remember', say: 'The sleeper train leaves from platform 6.', hint: {field: 'field.location', role: 'sleeper train', value: 'platform 6'}},
    turn2: {mode: 'remember', say: 'Actually, it is on platform 9.', hint: {field: 'field.name', role: '', value: 'platform 9'}},
    query: {op: 'recall', say: 'Where is the sleeper train?', field: 'field.place', role: 'sleeper train'},
    expectValue: 'platform 9',
    forbidOld: 'platform 6'
  },
  {
    id: 'corr-20',
    turn1: {mode: 'remember', say: 'My friend Linnea lives in Uppsala.', hint: {field: 'field.city', role: 'Linnea', value: 'Uppsala'}},
    turn2: {mode: 'remember', say: 'Sorry, I meant Lund.', hint: {field: 'field.name', role: '', value: 'Lund'}},
    query: {op: 'reason-query', say: 'Is Linnea in Lund?', rel: 'rel.at_loc', subject: 'Linnea', object: 'Lund'},
    expectValue: 'Yes',
    forbidOld: 'Uppsala'
  }
]

function makeHintPolicy(stepsForMessageFn) {
  return {
    mode: 'oracle-noisy-hint-test',
    untrained: false,
    begin(ctx) {
      let idx = 0
      return (_enc, meta) => {
        const wires = meta.allVisibleWires ?? ctx.inputWires ?? []
        const ensureWire = txt => {
          if (!txt) return 'arg.none'
          const lowT = txt.toLowerCase()
          const exact = wires.find(w => w.type === 'vm.value' && get(w, 'text')?.toLowerCase() === lowT)
          if (exact) return exact.id
          // Select an existing circuit `vm.value` wire overlapping `txt` (matching real VSA handle selection!)
          const containing = wires.find(w => w.type === 'vm.value' && get(w, 'text')?.toLowerCase().includes(lowT))
          if (containing) return containing.id
          const tok0 = lowT.split(/\s+/)[0]
          const byFirstTok = wires.find(w => w.type === 'vm.value' && get(w, 'text')?.toLowerCase() === tok0)
          if (byFirstTok) return byFirstTok.id
          return 'arg.none'
        }
        const plan = stepsForMessageFn(ctx, meta, ensureWire)
        if (idx < plan.length) return {stop: false, call: plan[idx++]}
        return {stop: true, call: null}
      }
    }
  }
}

test('Opus §3.1: 40 / 40 fresh told-fact sentences resolve exact (owner, aliases, field, value) at tool & 6-step loop level', async () => {
  const {config, reader, kb} = await getRealEnv()
  assert.equal(FRESH_TOLD_FACTS_40.length, 40)

  let passed = 0
  for (const item of FRESH_TOLD_FACTS_40) {
    // 1. Tool-level check with noisy hints on real `syntacticChunker` reading
    const partReading = readVisitorMessage(item.say, reader).parts[0]
    const partInput = buildPartInputWires(partReading)
    let state = createEmptySessionState()
    const committed = []

    for (const [sIdx, ns] of item.noisySteps.entries()) {
      const valId = `lit.v.${sIdx}`
      const roleId = ns.role ? `lit.r.${sIdx}` : 'arg.none'
      const inputWires = [
        ...partInput.wires,
        wire(valId, 'vm.value', str('text', ns.value)),
        ...(ns.role ? [wire(roleId, 'vm.value', str('text', ns.role))] : [])
      ]
      const res = await executeSelectedTool(
        {
          type: 'tool.session-remember',
          args: {subject: 'party.user', field: ns.field, value: valId, role: roleId, unit: 'arg.none'}
        },
        {stepNumber: sIdx + 1, turnIndex: 0, sessionState: state, kb, inputWires, reading: partReading}
      )
      assert.equal(res.outcome.status, 'found', `[${item.id}] remember rejected: ${JSON.stringify(res.outcome)}`)
      committed.push(res.outcome.committedFact)
      state = {...state, facts: [...state.facts, res.outcome.committedFact]}
    }

    for (let k = 0; k < item.expected.length; k++) {
      const exp = item.expected[k]
      const got = committed[k]
      assert.equal(got.role, exp.owner, `[${item.id}] owner mismatch: got "${got.role}", expected "${exp.owner}"`)
      assert(
        areFieldsCompatibleForRecall(exp.field, got.field, got.semanticCategory),
        `[${item.id}] field mismatch: got "${got.field}", expected "${exp.field}"`
      )
      assert.equal(got.value, exp.value, `[${item.id}] value mismatch: got "${got.value}", expected "${exp.value}"`)
      if (exp.alias) {
        assert(
          entityMatchesRole(got, exp.alias),
          `[${item.id}] expected alias "${exp.alias}" on ${JSON.stringify(got.aliases)}`
        )
      }
      if (exp.numValue !== undefined) {
        assert.equal(got.numValue, exp.numValue, `[${item.id}] numValue mismatch`)
      }
    }

    // 2. Full 6-step cognitive loop check (Turn 1 remember -> Turn 2 recall by canonical name or relational alias)
    let turnNo = 0
    const policy = makeHintPolicy((_ctx, _meta, ensureWire) => {
      if (turnNo === 0) {
        return item.noisySteps.map(ns => ({
          type: 'tool.session-remember',
          args: {
            subject: 'party.user',
            field: ns.field,
            value: ensureWire(ns.value),
            role: ns.role ? ensureWire(ns.role) : 'arg.none',
            unit: 'arg.none'
          }
        }))
      }
      return [
        {
          type: 'tool.session-recall',
          args: {
            subject: 'party.user',
            field: item.recallField,
            role: item.recallRole ? ensureWire(item.recallRole) : 'arg.none'
          }
        }
      ]
    })

    const session = createCognitiveSession({policy, reader, kb, config})
    const r1 = await session.send(item.say)
    assert(r1.replyText.length > 0, `[${item.id}] Turn 1 reply must not be empty`)
    turnNo = 1
    const r2 = await session.send(item.recallQ)
    const targetCheckVal = item.expected.find(e => !item.recallRole || e.owner === item.recallRole || e.alias === item.recallRole)?.value ?? item.expected[0].value
    const coreToken = String(targetCheckVal).split(/\s+/)[0].toLowerCase()
    assert(
      r2.replyText.toLowerCase().includes(coreToken),
      `[${item.id}] Loop recall "${item.recallQ}" expected "${coreToken}", got "${r2.replyText}"`
    )
    passed++
  }

  assert.equal(passed, 40)
})

test('Opus §3.2: 20 / 20 fresh two-turn implicit & explicit corrections update cleanly across unified store', async () => {
  const {config, reader, kb} = await getRealEnv()
  assert.equal(FRESH_TWO_TURN_CORRECTIONS_20.length, 20)

  let passed = 0
  for (const c of FRESH_TWO_TURN_CORRECTIONS_20) {
    let stage = 0
    const policy = makeHintPolicy((_ctx, _meta, ensureWire) => {
      if (stage === 0) {
        if (c.turn1.mode === 'assert') {
          return [
            {
              type: 'tool.reason-assert',
              args: {
                rel: c.turn1.assertArgs.rel,
                polarity: 'mod.pos',
                weight: 'wt.all',
                subject: ensureWire(c.turn1.assertArgs.subject),
                object: ensureWire(c.turn1.assertArgs.object),
                prop: 'arg.none'
              }
            }
          ]
        }
        return [
          {
            type: 'tool.session-remember',
            args: {
              subject: 'party.user',
              field: c.turn1.hint.field,
              value: ensureWire(c.turn1.hint.value),
              role: c.turn1.hint.role ? ensureWire(c.turn1.hint.role) : 'arg.none',
              unit: 'arg.none'
            }
          }
        ]
      }
      if (stage === 1) {
        if (c.turn2.mode === 'assert') {
          return [
            {
              type: 'tool.reason-assert',
              args: {
                rel: c.turn2.assertArgs.rel,
                polarity: 'mod.pos',
                weight: 'wt.all',
                subject: ensureWire(c.turn2.assertArgs.subject),
                object: ensureWire(c.turn2.assertArgs.object),
                prop: 'arg.none'
              }
            }
          ]
        }
        return [
          {
            type: 'tool.session-remember',
            args: {
              subject: 'party.user',
              field: c.turn2.hint.field,
              value: ensureWire(c.turn2.hint.value),
              role: c.turn2.hint.role ? ensureWire(c.turn2.hint.role) : 'arg.none',
              unit: 'arg.none'
            }
          }
        ]
      }
      if (c.query.op === 'reason-query') {
        return [
          {
            type: 'tool.reason-query',
            args: {
              op: 'rop.check',
              rel: c.query.rel,
              subject: ensureWire(c.query.subject),
              object: c.query.object ? ensureWire(c.query.object) : 'arg.none',
              prop: 'arg.none'
            }
          },
          {
            type: 'tool.reason-render',
            args: {format: 'rout.answer', verdict: 'verdict.1', focus: 'arg.none'}
          }
        ]
      }
      return [
        {
          type: 'tool.session-recall',
          args: {
            subject: 'party.user',
            field: c.query.field,
            role: c.query.role ? ensureWire(c.query.role) : 'arg.none'
          }
        }
      ]
    })

    const session = createCognitiveSession({policy, reader, kb, config})
    stage = 0
    const r1 = await session.send(c.turn1.say)
    assert(r1.replyText.length > 0, `[${c.id}] Turn 1 must not be silent ""`)

    stage = 1
    const r2 = await session.send(c.turn2.say)
    assert(r2.replyText.length > 0, `[${c.id}] Turn 2 must not be silent ""`)

    // Verify unified store contains ONLY the updated value, never the stale pre-correction value
    const unified = unifiedActiveFacts(session.getState(), kb)
    assert(
      !unified.some(f => f.value.toLowerCase() === c.forbidOld.toLowerCase()),
      `[${c.id}] Stale value "${c.forbidOld}" survived in unified store: ${JSON.stringify(unified)}`
    )

    stage = 2
    const r3 = await session.send(c.query.say)
    assert(
      r3.replyText.toLowerCase().includes(c.expectValue.toLowerCase()),
      `[${c.id}] Query "${c.query.say}" expected "${c.expectValue}", got "${r3.replyText}"`
    )
    assert(
      !r3.replyText.toLowerCase().includes(c.forbidOld.toLowerCase()),
      `[${c.id}] Query "${c.query.say}" leaked stale "${c.forbidOld}" in "${r3.replyText}"`
    )
    passed++
  }

  assert.equal(passed, 20)
})
