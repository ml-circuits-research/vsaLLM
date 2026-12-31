// Worktree-safe workspace root resolver for Node scripts, tests, and training tools.
// Never imported by browser-bundleable `src/` or `web/` modules.

import {existsSync} from 'node:fs'
import {join, resolve} from 'node:path'

export const REPO_ROOT = resolve(import.meta.dirname, '..')

export function resolveSopworldsRoot(repoRoot = REPO_ROOT) {
  if (process.env.SOPWORLDS_ROOT && existsSync(process.env.SOPWORLDS_ROOT)) {
    return resolve(process.env.SOPWORLDS_ROOT)
  }
  const parent1 = resolve(repoRoot, '..')
  if (existsSync(join(parent1, 'sop-llm-dataset'))) return parent1
  const parent2 = resolve(repoRoot, '../..')
  if (existsSync(join(parent2, 'sop-llm-dataset'))) return parent2
  return parent1
}

export const SOPWORLDS_ROOT = resolveSopworldsRoot(REPO_ROOT)
