const utf8 = new TextEncoder()
const hashes = new Map()

export function seed(text) {
  const cached = hashes.get(text)
  if (cached !== undefined) return cached
  let h = 2166136261
  for (const b of utf8.encode(text)) h = Math.imul(h ^ b, 16777619) >>> 0
  if (hashes.size >= 65536) hashes.clear()
  const out = h || 1
  hashes.set(text, out)
  return out
}
