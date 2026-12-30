// Worktree-safe workspace root locator (`scripts/workspace-root.mjs`).
// Works identically whether the repository is checked out at `<sopworlds>/vsaLLM`
// or inside an isolated git worktree `<sopworlds>/.worktrees/<name>`.

import {existsSync} from 'node:fs'
import {dirname, resolve} from 'node:path'

export function resolveSopworldsRoot(startDir = import.meta.dirname) {
  let cur = resolve(startDir)
  for (let depth = 0; depth < 5; depth++) {
    if (
      existsSync(resolve(cur, 'sop-llm-dataset')) ||
      existsSync(resolve(cur, 'wireVM-webmeet'))
    ) {
      return cur
    }
    const parent = dirname(cur)
    if (parent === cur) break
    cur = parent
  }
  return resolve(startDir, '../..')
}

export function resolveSharedSyntaxAssetPaths(startDir = import.meta.dirname) {
  const sopworlds = resolveSopworldsRoot(startDir)
  return {
    sopworldsRoot: sopworlds,
    chunkerPath: resolve(sopworlds, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz'),
    wasmPath: resolve(sopworlds, 'wireVM-webmeet/models/common/assets/kernels.wasm')
  }
}
