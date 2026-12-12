/**
 * N-of-M 门（用户 2026-12-13 定制）：
 *
 *   - 取余弦最高的 num / den 条（默认 7 / 10 = 前 7 条）；
 *   - 这 7 条里至少 minHit / hitDen 条 ≥ scoreThreshold（默认 1 / 1 = 至少 1 条 ≥ 0.7）才注入；
 *   - 注入哪些用 injectThreshold（默认 0.5）：接近但低于 0.7 的仍可能被带上，
 *     只是不能单独把这一轮推开——这就是「0.5 质量线 + 0.7 入场线」的组合语义；
 *   - maxItems 是注入条数上限，同样受 maxChars 约束。
 */

export const N_OF_M = {
  /** 候选集合：余弦最高的 num / den 条 */
  num: 7,
  den: 10,
  /** 候选中至少 minHit / hitDen 条过 scoreThreshold（5 条 ≥0.7 等价于 7/10 窗口 + 5/7） */
  minHit: 1,
  hitDen: 1,
  /** 入场线：至少一条余弦 ≥ 这个值，这一轮才会注入 */
  scoreThreshold: 0.7,
  /** 注入线：过这条线的才有资格被注入 */
  injectThreshold: 0.5,
  /** 与常驻记忆的重叠上限 */
  residentOverlap: 0.6,
}

/** 取候选集合（按比例，最少 1 条） */
export function sieveCandidates(ranked, config = N_OF_M) {
  const list = Array.isArray(ranked) ? ranked : []
  if (!list.length) return []
  const size = Math.max(1, Math.round((list.length * config.num) / config.den))
  return list.slice(0, size)
}

/**
 * 判定这一轮注不注入。
 * @returns {{admitted:boolean, reason:string, hits:number, size:number, needed:number, top1:number}}
 */
export function sieve(ranked, config = N_OF_M) {
  const candidates = sieveCandidates(ranked, config)
  const size = candidates.length
  const top1 = size ? candidates[0].score : -1
  const hits = candidates.filter((item) => item.score >= config.scoreThreshold).length
  // 所需命中数：minHit 按「满窗 num/den」定义（默认满窗=7 条，minHit=1 → 至少 1 条 ≥ 入场线；
  // 设 minHit=5 则要求 5/7 命中）。候选不满窗口时按同比例向下折算，避免小库永远达不到门槛。
  const minHit = Math.max(1, config.minHit || 1)
  const ratio = minHit > 1 ? minHit / Math.max(1, Math.round((config.num || 7) * (config.den || 10) / 10)) : 0 // 例如 5/7
  const needed = minHit > 1 ? Math.max(1, Math.round(size * ratio)) : 1
  const admitted = size > 0 && hits >= needed
  return {
    admitted,
    reason: !size ? 'empty' : admitted ? 'admitted' : 'not-enough-hits',
    hits,
    size,
    needed,
    top1,
    candidates,
  }
}

/**
 * 在候选集合里挑出要注入的条目。
 * 只看 injectThreshold（可低于入场线），并受 maxItems / maxChars / 去重 / 常驻重叠约束。
 */
export function selectFromSieve(result, ranked, config, exclude = new Set(), residentText = '') {
  if (!result.admitted) return []
  const limit = Math.min(config.maxItems === undefined ? 3 : config.maxItems, result.size || 1)
  const rankOf = (id) => ranked.findIndex((row) => row.id === id)
  const items = []
  let used = 0
  for (const row of result.candidates) {
    if (items.length >= limit) break
    if (row.score < config.injectThreshold) continue
    if (exclude.has(row.id)) continue
    if (residentText && residentOverlapOf(row.text, residentText) >= config.residentOverlap) continue
    const excerpt = oneLineOf(row.text, config.excerptChars)
    if (used + excerpt.length > config.maxChars && items.length > 0) break
    items.push({ id: row.id, score: row.score, excerpt, source: row.source || 'vector', rank: rankOf(row.id) })
    used += excerpt.length
  }
  return items.sort((a, b) => a.rank - b.rank).map(({ rank, ...rest }) => rest)
}

/** 常驻记忆重叠度（抽取式），供 index.js 与测试共用 */
export function residentOverlapOf(excerpt, residentText) {
  const norm = (s) => String(s || '').toLowerCase().replace(/\s+/gu, ' ')
  const resident = norm(residentText)
  const text = norm(excerpt)
  if (!resident || !text) return 0
  const grams = new Set()
  for (let i = 0; i < text.length - 3; i++) grams.add(text.slice(i, i + 4))
  if (!grams.size) return 0
  let hit = 0
  for (const g of grams) if (resident.includes(g)) hit += 1
  return hit / grams.size
}

function oneLineOf(text, limit) {
  const flat = String(text).replace(/\s+/gu, ' ').trim()
  if (flat.length <= limit) return flat
  return flat.slice(0, limit - 1).trimEnd() + '…'
}
