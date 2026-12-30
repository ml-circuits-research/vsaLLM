// Gate 1 · Reading Preservation Measurement on 50 Real Programming Requests (`scripts/check-jsminibrain-reading-50.mjs`).
// Follows `jsMiniBrain.md §1 & §2` ("Reading a request containing code" & "First Reading measurement"):
//   - Freezes 50 real requests grounded strictly in permitted MBPP train/dev tasks (`IDs 601..974`; zero overlap
//     with sealed MBPP test `11..510` and zero illustrative examples from `jsMiniBrain.md`).
//   - Covers raw imperfect wording, inline & fenced code spans, identifiers differing only in case or prefix,
//     unquoted snake_case/camelCase/dotted names, arrays (including empty `[]`), records (`{...}`), strings
//     (including empty `""`), numeric/boolean/null literals, file paths, negations/exclusions, and inline I/O pairs.
//   - Separately reports:
//       (a) Direct unassisted `syntacticChunker.read(rawText)` survival & exact losses by cause (for `soplang-nlu`),
//       (b) `src/jsminibrain/reading.mjs` (`readProgrammingRequest`) exact span preservation, identifier case/prefix
//           preservation, literal preservation, inline example I/O preservation, syntactic role attachment, and
//           exclusion/negation preservation,
//     and writes `runs/jsminibrain-reading-50-report.json`.

import assert from 'node:assert/strict'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {resolveSopworldsRoot} from './workspace-root.mjs'
import {
  openSyntaxReader,
  readProgrammingRequest,
  measureRawChunkerSurvival
} from '../src/jsminibrain/reading.mjs'
import {DEFAULT_SPLIT_JSON, ensureMbppSplitManifest} from '../training/jsminibrain-mbpp-split.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')

// 50 frozen requests grounded in MBPP train/dev (`task_id` 601..665), hand-labelled for expected spans,
// identifiers, literals, inline I/O examples, and exclusions (`jsMiniBrain.md §2`).
export const FROZEN_READING_50_CASES = Object.freeze([
  {
    id: 'r50-01',
    mbppTaskId: 602,
    text: 'Write a function `first_repeated_char` to find the first repeated character in a given string: "abcabc" -> "a", and return null on "".',
    expectedSpans: ['`first_repeated_char`', '"abcabc"', '"a"', 'null', '""'],
    expectedIdentifiers: ['first_repeated_char'],
    expectedLiterals: ['"abcabc"', '"a"', 'null', '""'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-02',
    mbppTaskId: 603,
    text: 'Write a function get_ludic to get lucid numbers smaller than or equal to 10, returning [1, 2, 3, 5, 7].',
    expectedSpans: ['get_ludic', '10', '[1, 2, 3, 5, 7]'],
    expectedIdentifiers: ['get_ludic'],
    expectedLiterals: ['10', '[1, 2, 3, 5, 7]'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-03',
    mbppTaskId: 604,
    text: 'In `src/strings/reverseWords.js`, implement `reverseWords` so "python program" -> "program python" without changing `reverseWordChars`.',
    expectedSpans: ['`src/strings/reverseWords.js`', '`reverseWords`', '"python program"', '"program python"', '`reverseWordChars`'],
    expectedIdentifiers: ['reverseWords', 'reverseWordChars'],
    expectedLiterals: ['"python program"', '"program python"'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: ['`reverseWordChars`']
  },
  {
    id: 'r50-04',
    mbppTaskId: 605,
    text: 'Write a function prime_num to check if the given integer is a prime number: 13 -> true and 1 -> false.',
    expectedSpans: ['prime_num', '13', 'true', '1', 'false'],
    expectedIdentifiers: ['prime_num'],
    expectedLiterals: ['13', 'true', '1', 'false'],
    expectedExamplesCount: 2,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-05',
    mbppTaskId: 606,
    text: 'Update src/math/angles.mjs so radianDegree converts degrees to radians using Math.PI and 180, and do not touch radianDegreesList.',
    expectedSpans: ['src/math/angles.mjs', 'radianDegree', 'Math.PI', '180', 'radianDegreesList'],
    expectedIdentifiers: ['radianDegree', 'Math.PI', 'radianDegreesList'],
    expectedLiterals: ['180'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: ['radianDegreesList']
  },
  {
    id: 'r50-06',
    mbppTaskId: 607,
    text: "Search a literal pattern in a string with `find_literals`: 'The quick brown fox' and 'fox' should report 16 and 19.",
    expectedSpans: ['`find_literals`', "'The quick brown fox'", "'fox'", '16', '19'],
    expectedIdentifiers: ['find_literals'],
    expectedLiterals: ["'The quick brown fox'", "'fox'", '16', '19'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-07',
    mbppTaskId: 608,
    text: 'Write `bellNumber` (keep `bellNumbers` separate) to compute the nth Bell number where 2 -> 2 and 0 -> 1.',
    expectedSpans: ['`bellNumber`', '`bellNumbers`', '2', '2', '0', '1'],
    expectedIdentifiers: ['bellNumber', 'bellNumbers'],
    expectedLiterals: ['2', '0', '1'],
    expectedExamplesCount: 2,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-08',
    mbppTaskId: 609,
    text: 'Compute minimum possible value in `floor_Min` for inputs [10, 20, 30] -> 15.',
    expectedSpans: ['`floor_Min`', '[10, 20, 30]', '15'],
    expectedIdentifiers: ['floor_Min'],
    expectedLiterals: ['[10, 20, 30]', '15'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-09',
    mbppTaskId: 610,
    text: "Write remove_kth_element to remove the 3-rd element from [1, 1, 2, 3, 4, 4, 5, 1] -> [1, 1, 3, 4, 4, 5, 1] without mutating `inputList`.",
    expectedSpans: ['remove_kth_element', '[1, 1, 2, 3, 4, 4, 5, 1]', '[1, 1, 3, 4, 4, 5, 1]', '`inputList`'],
    expectedIdentifiers: ['remove_kth_element', 'inputList'],
    expectedLiterals: ['[1, 1, 2, 3, 4, 4, 5, 1]', '[1, 1, 3, 4, 4, 5, 1]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: ['`inputList`']
  },
  {
    id: 'r50-10',
    mbppTaskId: 611,
    text: 'Find the maximum of column 2 in `max_of_nth` for [[5, 6, 7], [1, 3, 5], [8, 9, 19]] -> 19.',
    expectedSpans: ['2', '`max_of_nth`', '[[5, 6, 7], [1, 3, 5], [8, 9, 19]]', '19'],
    expectedIdentifiers: ['max_of_nth'],
    expectedLiterals: ['2', '[[5, 6, 7], [1, 3, 5], [8, 9, 19]]', '19'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-11',
    mbppTaskId: 612,
    text: "Merge first and last elements separately in `mergePairs`: [['x', 'y'], ['a', 'b'], ['m', 'n']] -> [['x', 'a', 'm'], ['y', 'b', 'n']].",
    expectedSpans: ['`mergePairs`', "[['x', 'y'], ['a', 'b'], ['m', 'n']]", "[['x', 'a', 'm'], ['y', 'b', 'n']]"],
    expectedIdentifiers: ['mergePairs'],
    expectedLiterals: ["[['x', 'y'], ['a', 'b'], ['m', 'n']]", "[['x', 'a', 'm'], ['y', 'b', 'n']]"],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-12',
    mbppTaskId: 614,
    text: 'Write cummulative_sum to sum all values in [[1, 3], [5, 6, 7], [2, 6]] -> 30, and return 0 on [].',
    expectedSpans: ['cummulative_sum', '[[1, 3], [5, 6, 7], [2, 6]]', '30', '0', '[]'],
    expectedIdentifiers: ['cummulative_sum'],
    expectedLiterals: ['[[1, 3], [5, 6, 7], [2, 6]]', '30', '0', '[]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-13',
    mbppTaskId: 615,
    text: 'Export `averageTuple` from `lib/matrix/averages.js` so column averages of [[10, 12], [30, 44]] produce [20, 28].',
    expectedSpans: ['`averageTuple`', '`lib/matrix/averages.js`', '[[10, 12], [30, 44]]', '[20, 28]'],
    expectedIdentifiers: ['averageTuple'],
    expectedLiterals: ['[[10, 12], [30, 44]]', '[20, 28]'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-14',
    mbppTaskId: 616,
    text: 'Write tuple_modulo to compute elementwise modulo of [10, 4, 5, 6] and [5, 6, 7, 5] returning [0, 4, 5, 1].',
    expectedSpans: ['tuple_modulo', '[10, 4, 5, 6]', '[5, 6, 7, 5]', '[0, 4, 5, 1]'],
    expectedIdentifiers: ['tuple_modulo'],
    expectedLiterals: ['[10, 4, 5, 6]', '[5, 6, 7, 5]', '[0, 4, 5, 1]'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-15',
    mbppTaskId: 617,
    text: 'Check the number of jumps in min_Jumps to reach [11, 0] from [0, 0] with steps 3 and 4 yielding 3.5.',
    expectedSpans: ['min_Jumps', '[11, 0]', '[0, 0]', '3', '4', '3.5'],
    expectedIdentifiers: ['min_Jumps'],
    expectedLiterals: ['[11, 0]', '[0, 0]', '3', '4', '3.5'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-16',
    mbppTaskId: 618,
    text: 'Divide two lists elementwise in `div_list`: [4, 5, 6] and [1, 2, 3] should give [4, 2.5, 2], leaving `divListInt` alone.',
    expectedSpans: ['`div_list`', '[4, 5, 6]', '[1, 2, 3]', '[4, 2.5, 2]', '`divListInt`'],
    expectedIdentifiers: ['div_list', 'divListInt'],
    expectedLiterals: ['[4, 5, 6]', '[1, 2, 3]', '[4, 2.5, 2]'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: ['`divListInt`']
  },
  {
    id: 'r50-17',
    mbppTaskId: 619,
    text: "Move all digits to the end in move_num: 'I1love143you55' -> 'Iloveyou114355'.",
    expectedSpans: ['move_num', "'I1love143you55'", "'Iloveyou114355'"],
    expectedIdentifiers: ['move_num'],
    expectedLiterals: ["'I1love143you55'", "'Iloveyou114355'"],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-18',
    mbppTaskId: 620,
    text: 'Find the largest divisible subset size in `largest_subset` on [1, 3, 6, 13, 17, 18] -> 4.',
    expectedSpans: ['`largest_subset`', '[1, 3, 6, 13, 17, 18]', '4'],
    expectedIdentifiers: ['largest_subset'],
    expectedLiterals: ['[1, 3, 6, 13, 17, 18]', '4'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-19',
    mbppTaskId: 621,
    text: 'Increment numeric strings by 6 in `increment_numerics` so ["MSM", "234", "is", "4"] -> ["MSM", "240", "is", "10"].',
    expectedSpans: ['6', '`increment_numerics`', '["MSM", "234", "is", "4"]', '["MSM", "240", "is", "10"]'],
    expectedIdentifiers: ['increment_numerics'],
    expectedLiterals: ['6', '["MSM", "234", "is", "4"]', '["MSM", "240", "is", "10"]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-20',
    mbppTaskId: 622,
    text: 'Compute the median of two sorted arrays of size 5 in get_median on [1, 12, 15, 26, 38] and [2, 13, 17, 30, 45] returning 16.',
    expectedSpans: ['5', 'get_median', '[1, 12, 15, 26, 38]', '[2, 13, 17, 30, 45]', '16'],
    expectedIdentifiers: ['get_median'],
    expectedLiterals: ['5', '[1, 12, 15, 26, 38]', '[2, 13, 17, 30, 45]', '16'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-21',
    mbppTaskId: 623,
    text: 'Raise each element to power 2 in `nth_nums`: [1, 2, 3, 4] -> [1, 4, 9, 16].',
    expectedSpans: ['2', '`nth_nums`', '[1, 2, 3, 4]', '[1, 4, 9, 16]'],
    expectedIdentifiers: ['nth_nums'],
    expectedLiterals: ['2', '[1, 2, 3, 4]', '[1, 4, 9, 16]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-22',
    mbppTaskId: 624,
    text: 'Convert the given string to upper case in `toUpperStr` ("person" -> "PERSON"), without altering `toUpperFirst`.',
    expectedSpans: ['`toUpperStr`', '"person"', '"PERSON"', '`toUpperFirst`'],
    expectedIdentifiers: ['toUpperStr', 'toUpperFirst'],
    expectedLiterals: ['"person"', '"PERSON"'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: ['`toUpperFirst`']
  },
  {
    id: 'r50-23',
    mbppTaskId: 625,
    text: 'Interchange first and last elements in swap_List: [1, 2, 3] -> [3, 2, 1], and keep [] as [].',
    expectedSpans: ['swap_List', '[1, 2, 3]', '[3, 2, 1]', '[]', '[]'],
    expectedIdentifiers: ['swap_List'],
    expectedLiterals: ['[1, 2, 3]', '[3, 2, 1]', '[]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-24',
    mbppTaskId: 626,
    text: 'In `geometry.js`, return -1 from `triangle_area` when radius is negative (-3 -> -1) and 0 when radius is 0.',
    expectedSpans: ['`geometry.js`', '-1', '`triangle_area`', '-3', '-1', '0', '0'],
    expectedIdentifiers: ['triangle_area'],
    expectedLiterals: ['-1', '-3', '0'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-25',
    mbppTaskId: 627,
    text: 'Find the smallest missing non-negative integer in find_First_Missing: [0, 1, 2, 3] -> 4 and [1, 2] -> 0.',
    expectedSpans: ['find_First_Missing', '[0, 1, 2, 3]', '4', '[1, 2]', '0'],
    expectedIdentifiers: ['find_First_Missing'],
    expectedLiterals: ['[0, 1, 2, 3]', '4', '[1, 2]', '0'],
    expectedExamplesCount: 2,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-26',
    mbppTaskId: 628,
    text: "Write a function replace_spaces to replace all spaces in the given string with character * list item '%20': \"My Name\" -> \"My%20Name\".",
    expectedSpans: ['replace_spaces', "'%20'", '"My Name"', '"My%20Name"'],
    expectedIdentifiers: ['replace_spaces'],
    expectedLiterals: ["'%20'", '"My Name"', '"My%20Name"'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-27',
    mbppTaskId: 629,
    text: 'Filter even numbers in `filterEven` from [1, 2, 3, 4, 5] -> [2, 4] and do not modify `filterOdd`.',
    expectedSpans: ['`filterEven`', '[1, 2, 3, 4, 5]', '[2, 4]', '`filterOdd`'],
    expectedIdentifiers: ['filterEven', 'filterOdd'],
    expectedLiterals: ['[1, 2, 3, 4, 5]', '[2, 4]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: ['`filterOdd`']
  },
  {
    id: 'r50-28',
    mbppTaskId: 630,
    text: 'Extract all 9 adjacent coordinates around [3, 4] in `get_coordinates`, including [3, 4] itself.',
    expectedSpans: ['9', '[3, 4]', '`get_coordinates`', '[3, 4]'],
    expectedIdentifiers: ['get_coordinates'],
    expectedLiterals: ['9', '[3, 4]'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-29',
    mbppTaskId: 631,
    text: "Swap whitespace and underscore in `toggle_spaces`: 'Jumanji The Jungle' -> 'Jumanji_The_Jungle'.",
    expectedSpans: ['`toggle_spaces`', "'Jumanji The Jungle'", "'Jumanji_The_Jungle'"],
    expectedIdentifiers: ['toggle_spaces'],
    expectedLiterals: ["'Jumanji The Jungle'", "'Jumanji_The_Jungle'"],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-30',
    mbppTaskId: 632,
    text: 'Move all zeroes to the end in move_zero: [1, 0, 2, 0, 3, 4] -> [1, 2, 3, 4, 0, 0] while preserving relative order.',
    expectedSpans: ['move_zero', '[1, 0, 2, 0, 3, 4]', '[1, 2, 3, 4, 0, 0]'],
    expectedIdentifiers: ['move_zero'],
    expectedLiterals: ['[1, 0, 2, 0, 3, 4]', '[1, 2, 3, 4, 0, 0]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-31',
    mbppTaskId: 633,
    text: 'Fix the bitwise operator in this snippet so `pairXorSum` sums XOR of pairs ([5, 9, 7, 6] -> 47):\n```js\nexport function pairXorSum(arr) {\n  return 0\n}\n```',
    expectedSpans: ['`pairXorSum`', '[5, 9, 7, 6]', '47', '```js\nexport function pairXorSum(arr) {\n  return 0\n}\n```'],
    expectedIdentifiers: ['pairXorSum'],
    expectedLiterals: ['[5, 9, 7, 6]', '47'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-32',
    mbppTaskId: 634,
    text: 'Compute sum of fourth powers of the first n even natural numbers in even_Power_Sum: 2 -> 272.',
    expectedSpans: ['even_Power_Sum', '2', '272'],
    expectedIdentifiers: ['even_Power_Sum'],
    expectedLiterals: ['2', '272'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-33',
    mbppTaskId: 635,
    text: 'Sort values ascending in `heap_sort`: [1, 3, 5, 7, 9, 2, 4, 6, 8, 0] -> [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] without mutating `values`.',
    expectedSpans: ['`heap_sort`', '[1, 3, 5, 7, 9, 2, 4, 6, 8, 0]', '[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]', '`values`'],
    expectedIdentifiers: ['heap_sort', 'values'],
    expectedLiterals: ['[1, 3, 5, 7, 9, 2, 4, 6, 8, 0]', '[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: ['`values`']
  },
  {
    id: 'r50-34',
    mbppTaskId: 637,
    text: 'Check whether cost and sale amounts have neither profit nor loss in noprofit_noloss: [1500, 1200] -> false and [100, 100] -> true.',
    expectedSpans: ['noprofit_noloss', '[1500, 1200]', 'false', '[100, 100]', 'true'],
    expectedIdentifiers: ['noprofit_noloss'],
    expectedLiterals: ['[1500, 1200]', 'false', '[100, 100]', 'true'],
    expectedExamplesCount: 2,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-35',
    mbppTaskId: 639,
    text: "Sum lengths of capitalized names in `sample_nam` on ['sally', 'Dylan', 'rebecca', 'Diana', 'Joanne', 'keith'] -> 16.",
    expectedSpans: ['`sample_nam`', "['sally', 'Dylan', 'rebecca', 'Diana', 'Joanne', 'keith']", '16'],
    expectedIdentifiers: ['sample_nam'],
    expectedLiterals: ["['sally', 'Dylan', 'rebecca', 'Diana', 'Joanne', 'keith']", '16'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-36',
    mbppTaskId: 640,
    text: 'Strip parenthesized suffix in remove_parenthesis so "python (chrome)" -> "python".',
    expectedSpans: ['remove_parenthesis', '"python (chrome)"', '"python"'],
    expectedIdentifiers: ['remove_parenthesis'],
    expectedLiterals: ['"python (chrome)"', '"python"'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-37',
    mbppTaskId: 641,
    text: 'Calculate the nth nonagonal number in `is_nonagonal`: 10 -> 325.',
    expectedSpans: ['`is_nonagonal`', '10', '325'],
    expectedIdentifiers: ['is_nonagonal'],
    expectedLiterals: ['10', '325'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-38',
    mbppTaskId: 643,
    text: "Check if a word contains 'z' strictly inside (not at index 0 or the end) in `text_match_wordz_middle`: \"pythonzabc\" -> true.",
    expectedSpans: ["'z'", '0', '`text_match_wordz_middle`', '"pythonzabc"', 'true'],
    expectedIdentifiers: ['text_match_wordz_middle'],
    expectedLiterals: ["'z'", '0', '"pythonzabc"', 'true'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-39',
    mbppTaskId: 644,
    text: 'Reverse prefix of length 4 in reverse_Array_Upto_K: [1, 2, 3, 4, 5, 6] -> [4, 3, 2, 1, 5, 6].',
    expectedSpans: ['4', 'reverse_Array_Upto_K', '[1, 2, 3, 4, 5, 6]', '[4, 3, 2, 1, 5, 6]'],
    expectedIdentifiers: ['reverse_Array_Upto_K'],
    expectedLiterals: ['4', '[1, 2, 3, 4, 5, 6]', '[4, 3, 2, 1, 5, 6]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-40',
    mbppTaskId: 645,
    text: 'Multiply elements at index 2 across rows in `find_k_product`: [[5, 6, 7], [1, 3, 5], [8, 9, 19]] -> 665.',
    expectedSpans: ['2', '`find_k_product`', '[[5, 6, 7], [1, 3, 5], [8, 9, 19]]', '665'],
    expectedIdentifiers: ['find_k_product'],
    expectedLiterals: ['2', '[[5, 6, 7], [1, 3, 5], [8, 9, 19]]', '665'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-41',
    mbppTaskId: 646,
    text: 'Count cubes of size 1 inside a cube of size 2 in No_of_cubes returning 8.',
    expectedSpans: ['1', '2', 'No_of_cubes', '8'],
    expectedIdentifiers: ['No_of_cubes'],
    expectedLiterals: ['1', '2', '8'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-42',
    mbppTaskId: 647,
    text: 'Split camel/Pascal string at uppercase letters in `split_upperstring`: "PythonProgramLanguage" -> ["Python", "Program", "Language"].',
    expectedSpans: ['`split_upperstring`', '"PythonProgramLanguage"', '["Python", "Program", "Language"]'],
    expectedIdentifiers: ['split_upperstring'],
    expectedLiterals: ['"PythonProgramLanguage"', '["Python", "Program", "Language"]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-43',
    mbppTaskId: 648,
    text: 'Swap adjacent pairs in `exchange_elements`: [0, 1, 2, 3, 4, 5] -> [1, 0, 3, 2, 5, 4].',
    expectedSpans: ['`exchange_elements`', '[0, 1, 2, 3, 4, 5]', '[1, 0, 3, 2, 5, 4]'],
    expectedIdentifiers: ['exchange_elements'],
    expectedLiterals: ['[0, 1, 2, 3, 4, 5]', '[1, 0, 3, 2, 5, 4]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-44',
    mbppTaskId: 649,
    text: 'Sum slice from index 8 to 10 inclusive in sum_Range_list on [2, 1, 5, 6, 8, 3, 4, 9, 10, 11, 8, 12] returning 29.',
    expectedSpans: ['8', '10', 'sum_Range_list', '[2, 1, 5, 6, 8, 3, 4, 9, 10, 11, 8, 12]', '29'],
    expectedIdentifiers: ['sum_Range_list'],
    expectedLiterals: ['8', '10', '[2, 1, 5, 6, 8, 3, 4, 9, 10, 11, 8, 12]', '29'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-45',
    mbppTaskId: 650,
    text: 'Check multiset equality of [1, 2, 3] and [3, 2, 1] in `are_Equal` -> true, without modifying `src/arrays/equalStrict.mjs`.',
    expectedSpans: ['[1, 2, 3]', '[3, 2, 1]', '`are_Equal`', 'true', '`src/arrays/equalStrict.mjs`'],
    expectedIdentifiers: ['are_Equal'],
    expectedLiterals: ['[1, 2, 3]', '[3, 2, 1]', 'true'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: ['`src/arrays/equalStrict.mjs`']
  },
  {
    id: 'r50-46',
    mbppTaskId: 651,
    text: 'Check if [5, 10] is a subset of [10, 4, 5, 6] in check_subset returning true.',
    expectedSpans: ['[5, 10]', '[10, 4, 5, 6]', 'check_subset', 'true'],
    expectedIdentifiers: ['check_subset'],
    expectedLiterals: ['[5, 10]', '[10, 4, 5, 6]', 'true'],
    expectedExamplesCount: 0,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-47',
    mbppTaskId: 653,
    text: "Group key-value pairs into a record of arrays in `grouping_dictionary` so [['yellow', 1], ['blue', 2], ['yellow', 3]] -> {'yellow': [1, 3], 'blue': [2]} and [] -> {}.",
    expectedSpans: [
      '`grouping_dictionary`',
      "[['yellow', 1], ['blue', 2], ['yellow', 3]]",
      "{'yellow': [1, 3], 'blue': [2]}",
      '[]',
      '{}'
    ],
    expectedIdentifiers: ['grouping_dictionary'],
    expectedLiterals: ["[['yellow', 1], ['blue', 2], ['yellow', 3]]", "{'yellow': [1, 3], 'blue': [2]}", '[]', '{}'],
    expectedExamplesCount: 2,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-48',
    mbppTaskId: 658,
    text: 'Return the mode item in max_occurrences: [2, 3, 8, 2, 6, 2] -> 2, and null for [].',
    expectedSpans: ['max_occurrences', '[2, 3, 8, 2, 6, 2]', '2', 'null', '[]'],
    expectedIdentifiers: ['max_occurrences'],
    expectedLiterals: ['[2, 3, 8, 2, 6, 2]', '2', 'null', '[]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-49',
    mbppTaskId: 659,
    text: 'Return distinct duplicate integers in `findDuplicates`: [10, 20, 30, 20, 20, 30, -20, -20] -> [20, 30, -20].',
    expectedSpans: ['`findDuplicates`', '[10, 20, 30, 20, 20, 30, -20, -20]', '[20, 30, -20]'],
    expectedIdentifiers: ['findDuplicates'],
    expectedLiterals: ['[10, 20, 30, 20, 20, 30, -20, -20]', '[20, 30, -20]'],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  },
  {
    id: 'r50-50',
    mbppTaskId: 662,
    text: "Sort each list inside a record in `sorted_dict` ({'n1': [2, 3, 1], 'n2': [5, 1, 2]} -> {'n1': [1, 2, 3], 'n2': [1, 2, 5]}), leaving the input record intact:\n```js\nfunction sorted_dict(rec) {\n  // ...\n}\n```",
    expectedSpans: [
      '`sorted_dict`',
      "{'n1': [2, 3, 1], 'n2': [5, 1, 2]}",
      "{'n1': [1, 2, 3], 'n2': [1, 2, 5]}",
      '```js\nfunction sorted_dict(rec) {\n  // ...\n}\n```'
    ],
    expectedIdentifiers: ['sorted_dict'],
    expectedLiterals: ["{'n1': [2, 3, 1], 'n2': [5, 1, 2]}", "{'n1': [1, 2, 3], 'n2': [1, 2, 5]}"],
    expectedExamplesCount: 1,
    expectedExcludedRaw: []
  }
])

export async function runReading50Measurement({
  outPath = resolve(ROOT, 'runs/jsminibrain-reading-50-report.json')
} = {}) {
  assert.equal(FROZEN_READING_50_CASES.length, 50, 'Expected exactly 50 frozen Reading requests')

  // Verify every frozen case comes strictly from permitted MBPP train/dev (601..974)
  if (!existsSync(DEFAULT_SPLIT_JSON)) {
    ensureMbppSplitManifest()
  }
  const splitDoc = JSON.parse(readFileSync(DEFAULT_SPLIT_JSON, 'utf8'))
  const trainIdSet = new Set(splitDoc.trainIds)
  const devIdSet = new Set(splitDoc.devIds)

  for (const c of FROZEN_READING_50_CASES) {
    assert(
      c.mbppTaskId >= 601 && c.mbppTaskId <= 974,
      `Gate 1 case ${c.id} has non-train MBPP task_id ${c.mbppTaskId}`
    )
    assert(trainIdSet.has(c.mbppTaskId) || devIdSet.has(c.mbppTaskId))
  }

  assert(existsSync(CHUNKER_PATH), `Missing syntacticChunker weights at ${CHUNKER_PATH}`)
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBytes})

  let totalExpectedSpans = 0
  let preservedSpans = 0
  let totalExpectedIdentifiers = 0
  let preservedIdentifiers = 0
  let totalExpectedLiterals = 0
  let preservedLiterals = 0
  let totalExpectedExamples = 0
  let preservedExamples = 0
  let totalExpectedExclusions = 0
  let preservedExclusions = 0
  let spansWithSyntacticRole = 0
  let requestsAllIntact = 0

  // Direct unassisted syntacticChunker loss diagnostics (`jsMiniBrain.md §2`)
  let rawChunkerSpansTotal = 0
  let rawChunkerExactSurvived = 0
  const rawChunkerLossByCause = {}
  const perRequest = []

  for (const c of FROZEN_READING_50_CASES) {
    const res = readProgrammingRequest(c.text, reader)
    const rawAudit = measureRawChunkerSurvival(c.text, reader, res.codeSpans)
    rawChunkerSpansTotal += rawAudit.totalSpans
    rawChunkerExactSurvived += rawAudit.rawChunkerExactSurvived
    for (const loss of rawAudit.losses) {
      rawChunkerLossByCause[loss.cause] = (rawChunkerLossByCause[loss.cause] ?? 0) + 1
    }

    const gotRawSpans = res.codeSpans.map(s => s.raw)
    const gotIdentContents = new Set(
      res.codeSpans
        .filter(s => s.kind === 'identifier' || (s.kind === 'inline' && s.subKind === 'identifier'))
        .map(s => (s.kind === 'inline' ? s.content : s.raw))
    )
    const gotLiteralRawSet = new Set(
      res.codeSpans
        .filter(s =>
          ['string', 'array', 'record', 'number', 'boolean', 'null'].includes(s.kind) ||
          (s.kind === 'inline' && ['string', 'array', 'record', 'number', 'integer', 'boolean', 'null'].includes(s.subKind))
        )
        .map(s => (s.kind === 'inline' ? s.content : s.raw))
    )
    const gotExcludedSet = new Set(res.codeSpans.filter(s => s.excludedOrPreserved).map(s => s.raw))

    // Match multiset of expectedSpans in order
    let spanHits = 0
    let searchFrom = 0
    for (const expRaw of c.expectedSpans) {
      const idx = gotRawSpans.indexOf(expRaw, searchFrom)
      if (idx >= 0) {
        spanHits++
        searchFrom = idx + 1
      } else if (gotRawSpans.includes(expRaw)) {
        spanHits++
      }
    }
    totalExpectedSpans += c.expectedSpans.length
    preservedSpans += spanHits

    let idHits = 0
    for (const idName of c.expectedIdentifiers) {
      if (gotIdentContents.has(idName)) idHits++
    }
    totalExpectedIdentifiers += c.expectedIdentifiers.length
    preservedIdentifiers += idHits

    let litHits = 0
    for (const litRaw of c.expectedLiterals) {
      if (gotLiteralRawSet.has(litRaw)) litHits++
    }
    totalExpectedLiterals += c.expectedLiterals.length
    preservedLiterals += litHits

    const exHits = Math.min(c.expectedExamplesCount, res.examples.length)
    totalExpectedExamples += c.expectedExamplesCount
    preservedExamples += exHits

    let exclHits = 0
    for (const exRaw of c.expectedExcludedRaw) {
      if (gotExcludedSet.has(exRaw)) exclHits++
    }
    totalExpectedExclusions += c.expectedExcludedRaw.length
    preservedExclusions += exclHits

    const roleLinked = res.codeSpans.filter(s => s.chunkId && s.syntacticRole).length
    spansWithSyntacticRole += roleLinked

    // Verify exact UTF-16 slice round-trip for every extracted span
    const offsetsExact = res.codeSpans.every(s => c.text.slice(s.start, s.end) === s.raw)

    const intact =
      offsetsExact &&
      spanHits === c.expectedSpans.length &&
      idHits === c.expectedIdentifiers.length &&
      litHits === c.expectedLiterals.length &&
      res.examples.length >= c.expectedExamplesCount &&
      exclHits === c.expectedExcludedRaw.length

    if (intact) requestsAllIntact++

    perRequest.push({
      id: c.id,
      mbppTaskId: c.mbppTaskId,
      split: trainIdSet.has(c.mbppTaskId) ? 'jsminibrain-train' : 'jsminibrain-dev',
      intact,
      offsetsExact,
      spanHits: [spanHits, c.expectedSpans.length],
      identifierHits: [idHits, c.expectedIdentifiers.length],
      literalHits: [litHits, c.expectedLiterals.length],
      exampleHits: [res.examples.length, c.expectedExamplesCount],
      exclusionHits: [exclHits, c.expectedExcludedRaw.length],
      rawChunkerExactSurvived: [rawAudit.rawChunkerExactSurvived, rawAudit.totalSpans],
      rawChunkerLosses: rawAudit.losses,
      gotSpans: gotRawSpans
    })
  }

  const pct = (n, d) => (d === 0 ? 100 : Number(((100 * n) / d).toFixed(2)))

  const report = {
    gate: 'Gate 1 — Reading 50-Request Preservation Measurement (jsMiniBrain.md §2)',
    timestamp: new Date().toISOString(),
    readerName: reader.readerName,
    readerBytes: reader.readerByteLength,
    sampleSize: FROZEN_READING_50_CASES.length,
    trainSplitCases: perRequest.filter(r => r.split === 'jsminibrain-train').length,
    devSplitCases: perRequest.filter(r => r.split === 'jsminibrain-dev').length,
    sealedMbppTestTouched: 0,
    unassistedSyntacticChunkerBaseline: {
      note: 'Direct reader.read(rawText) without pre-anchoring code/literal spans — losses logged for soplang-nlu',
      spansChecked: rawChunkerSpansTotal,
      exactSurvived: rawChunkerExactSurvived,
      exactSurvivalPct: pct(rawChunkerExactSurvived, rawChunkerSpansTotal),
      lossCount: rawChunkerSpansTotal - rawChunkerExactSurvived,
      lossesByCause: rawChunkerLossByCause
    },
    jsMiniBrainReadingPreservation: {
      requestsAllEvidenceIntact: [requestsAllIntact, FROZEN_READING_50_CASES.length],
      requestsAllEvidenceIntactPct: pct(requestsAllIntact, FROZEN_READING_50_CASES.length),
      exactSpanPreservation: [preservedSpans, totalExpectedSpans],
      exactSpanPreservationPct: pct(preservedSpans, totalExpectedSpans),
      identifierCaseAndPrefixPreservation: [preservedIdentifiers, totalExpectedIdentifiers],
      identifierCaseAndPrefixPreservationPct: pct(preservedIdentifiers, totalExpectedIdentifiers),
      literalPreservation: [preservedLiterals, totalExpectedLiterals],
      literalPreservationPct: pct(preservedLiterals, totalExpectedLiterals),
      inlineExamplePairPreservation: [preservedExamples, totalExpectedExamples],
      inlineExamplePairPreservationPct: pct(preservedExamples, totalExpectedExamples),
      exclusionAndNegationPreservation: [preservedExclusions, totalExpectedExclusions],
      exclusionAndNegationPreservationPct: pct(preservedExclusions, totalExpectedExclusions),
      syntacticChunkAttachmentRate: [spansWithSyntacticRole, rawChunkerSpansTotal],
      syntacticChunkAttachmentPct: pct(spansWithSyntacticRole, rawChunkerSpansTotal),
      downstreamProjectionLossCount: totalExpectedSpans - preservedSpans
    },
    failures: perRequest.filter(r => !r.intact),
    perRequest
  }

  mkdirSync(resolve(outPath, '..'), {recursive: true})
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n')
  return report
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const rep = await runReading50Measurement()
  console.log(
    JSON.stringify(
      {
        sampleSize: rep.sampleSize,
        trainSplitCases: rep.trainSplitCases,
        devSplitCases: rep.devSplitCases,
        unassistedSyntacticChunkerBaseline: rep.unassistedSyntacticChunkerBaseline,
        jsMiniBrainReadingPreservation: rep.jsMiniBrainReadingPreservation,
        failureCount: rep.failures.length
      },
      null,
      2
    )
  )
}
