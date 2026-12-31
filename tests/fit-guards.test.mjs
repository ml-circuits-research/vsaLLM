import test from 'node:test'
import {execFileSync} from 'node:child_process'
import {existsSync} from 'node:fs'
import {homedir} from 'node:os'
import {join} from 'node:path'
import {REPO_ROOT} from '../scripts/workspace-root.mjs'

test('fit inputs require actual pairs for positive weight and reject unsupported workingMemory refresh', () => {
  const venv = join(homedir(), 'nlp-venv/bin/python')
  const python = process.env.PYTHON || (existsSync(venv) ? venv : 'python3')
  // Exercise only the input guard, without initializing a training device or fitting a policy.
  execFileSync(python, ['-B', '-c', `
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from training.fit_vsallm import _load_fit_inputs

check = TestCase()
with TemporaryDirectory() as tmp:
    pack = Path(tmp)
    menu = pack / 'menu.json'
    menu.write_text('{"menu": {}}')
    prefs = pack / 'prefs'
    prefs.mkdir()
    manifest = prefs / 'manifest.json'
    check.assertIsNone(_load_fit_inputs(pack, None, 0, None)[1])
    for path in (None, prefs):
        check.assertRaisesRegex(ValueError, 'pref-shards', _load_fit_inputs, pack, path, 0.15, False)
    manifest.write_text('{"shards": [], "preferencesPacked": 0}')
    check.assertRaisesRegex(ValueError, 'nonempty', _load_fit_inputs, pack, prefs, 0.15, None)
    manifest.write_text('{"shards": [{}], "preferencesPacked": 1}')
    with patch('training.fit_vsallm.PreferenceShardDataset') as load:
        load.return_value = []
        check.assertRaisesRegex(ValueError, 'nonempty', _load_fit_inputs, pack, prefs, 0.15, None)
        load.return_value = [object()]
        check.assertIs(_load_fit_inputs(pack, prefs, 0.15, False)[1], load.return_value)
    check.assertRaisesRegex(ValueError, 'refresh', _load_fit_inputs, pack, None, 0, True)
    for path in (menu, pack / 'manifest.json', manifest):
        path.write_text('{"enableStepWmRefresh": true}')
        for override in (None, False):
            check.assertRaisesRegex(ValueError, 'refresh', _load_fit_inputs, pack, prefs, 0.15, override)
        path.write_text('{}')
  `], {cwd: REPO_ROOT})
})
