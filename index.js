/**
 * dsh-auto-memories-doll —— mnemon × DSH 自动记忆：召回 + 压缩边界写回。
 *
 * 这一层只补 mnemon 自己不做、而 DSH 这边又缺的两件事：
 *
 *   1) 召回（recall）：每轮第一步，用本地 embedding 对 mnemon 累积记忆
 *      （insights，mnemon 自己维护的向量）做余弦初筛，只有过阈值、且不与
 *      「常驻记忆」重复的 1-3 条才注入。常驻的 MEMORY.md/USER.md 由 mnemon
 *      自己注入一次；近几轮对话原文由宿主自己带；本层只补中间那一档。
 *
 *   2) 消化（digests）：检测到压缩边界（本轮上下文明显比上轮短）时，在后台
 *      用宿主自己的 LLM 把被压掉的那段提炼成一条记忆，以估算生命周期写进
 *      mnemon（import 草稿 → 正常写路径；不付嵌入调用，下次用户提问时
 *      mnemon 自己重嵌）。
 *
 * 可选地把本层登记成 dsh-mnemon 的一个 Source（classifier），让它的记忆
 * 组合视图也能覆盖 mnemon 累积记忆；dsh-mnemon 不在时自动跳过。
 *
 * 所有失败都静默降级：对话永远不该因为记忆层出错而变慢或中断。
 */
import fs from 'node:fs'
import path from 'node:path'
import { randomUUID } from 'node:crypto'

import {
  normalizeConfig as gateConfig,
  userTextOfMessages,
  isFollowUp,
  rank,
  lexicalRank,
  formatInjection,
  embedTexts,
} from './gate.js'
import {
  dbPath,
  dbStats,
  readRows,
  recallViaCli,
  remember,
  mnemonDataDir,
} from './store.js'
import {
  messagesChars,
  isCompactionBoundary,
  transcriptFor,
  digestTranscript,
} from './digest.js'
import { N_OF_M, sieve, selectFromSieve, residentOverlapOf } from './sieve.js'

export const name = 'dsh-auto-memories-doll'
export const inject = ['llm', 'tools']
/** mnemon 的 Source 登记是可选的：dsh-mnemon 不在时只跑召回与消化 */
export const optional = ['mnemonMemory']

const SOURCE_KIND = 'auto-memories-doll'
const DB_POLL_MS = 30_000
const FAIL_LOG_MS = 300_000
const RESIDENT_DUP = 0.6
const SOURCE_TYPE_ID = 'mnemon-fusion'
const PACKAGE_NAME = 'dsh-auto-memories-doll'
const MEMORY_SOURCE_METADATA = Symbol.for('dsh-mnemon.memory-source')

/** JSON 安全的插件描述：dsh-mnemon 的记忆组合面板校验未激活 Entry 时也会读它 */
export const memoryPlugin = {
  packageName: PACKAGE_NAME,
  label: { en: 'mnemon fusion', 'zh-CN': 'mnemon 融合层' },
  description: {
    en: 'Vector-gated recall over mnemon insights, plus estimated digests of compacted conversations.',
    'zh-CN': '对 mnemon 累积记忆做向量门控召回，并把压缩掉的对话提炼成估算记忆写回 mnemon。',
  },
  roles: ['source'],
  provides: [{ id: 'source' }, { id: 'source.mnemon-fusion' }],
}

export const DEFAULT_CONFIG = {
  recall: {
    ...gateConfig({}),
    /**
     * N-of-M 门：默认取前 7/10 条，其中至少 1 条 ≥ 0.7 才触发注入，
     * 注入内容用 0.5 注入线。只写一个阈值时等价于 minHit=非0 且两线都等于它。
     */
    sieve: { ...N_OF_M },
    /** 与常驻记忆（MEMORY.md/USER.md 之类）重叠的条目不再注入 */
    residentDedupe: true,
    /** 向量不可用时交给 mnemon 自己的检索 */
    mnemonFallback: true,
    /** 无任何记忆可读时，本层不生效（绝不凭空回忆） */
    requireDb: true,
  },
  digests: {
    enabled: true,
    provider: '',
    model: '',
    reasoningEffort: 'off',
    cooldownMs: 60_000,
    maxTranscriptChars: 12000,
    maxTokens: 500,
    minTranscriptChars: 600,
    category: 'context',
    boundary: { ratio: 0.55, minDropChars: 8000 },
  },
  classifier: { enabled: false, instanceId: 'mnemon-fusion' },
}

/**
 * N-of-M 门配置。只给一个 threshold 时按「单一阈值」处理：
 * 两线等同，minHit=1 —— 也就是原来的行为，便于按需调 0.5/0.6/0.7。
 */
export function resolveSieve(input) {
  const raw = asObject(input)
  const single = raw.threshold
  const hasSingle = single !== undefined && single !== null
  const scoreThreshold = hasSingle
    ? Number(single)
    : raw.scoreThreshold === undefined ? N_OF_M.scoreThreshold : Number(raw.scoreThreshold)
  const injectThreshold = hasSingle
    ? Number(single)
    : raw.injectThreshold === undefined ? N_OF_M.injectThreshold : Number(raw.injectThreshold)
  const clamp = (v, fallback) => (Number.isFinite(v) && v >= 0 && v <= 1 ? v : fallback)
  return {
    num: toInt(raw.num, N_OF_M.num, { min: 1, max: 100 }),
    den: toInt(raw.den, N_OF_M.den, { min: 1, max: 100 }),
    minHit: toInt(raw.minHit, hasSingle ? 1 : N_OF_M.minHit, { min: 1, max: 100 }),
    hitDen: toInt(raw.hitDen, N_OF_M.hitDen, { min: 1, max: 100 }),
    scoreThreshold: clamp(scoreThreshold, N_OF_M.scoreThreshold),
    injectThreshold: clamp(injectThreshold, N_OF_M.injectThreshold),
    residentOverlap: clamp(raw.residentOverlap, N_OF_M.residentOverlap),
  }
}

function asObject(value) {
  return value && typeof value === 'object' && !Array.isArray(value) ? value : {}
}

function toInt(value, fallback, { min = 0, max = Number.MAX_SAFE_INTEGER } = {}) {
  const n = Number(value)
  if (!Number.isFinite(n)) return fallback
  return Math.min(max, Math.max(min, Math.floor(n)))
}

/** 组装运行配置：非法值就地钳到边界，插件不会因为一条配置起不来 */
export function resolveConfig(raw = {}) {
  const src = asObject(raw)
  const recallRaw = asObject(src.recall)
  const digestsRaw = asObject(src.digests)
  const classifierRaw = asObject(src.classifier)
  const boundaryRaw = asObject(digestsRaw.boundary)

  const recall = {
    ...gateConfig(recallRaw),
    residentDedupe: recallRaw.residentDedupe === undefined ? true : Boolean(recallRaw.residentDedupe),
    mnemonFallback: recallRaw.mnemonFallback === undefined ? true : Boolean(recallRaw.mnemonFallback),
    requireDb: recallRaw.requireDb === undefined ? true : Boolean(recallRaw.requireDb),
    dataDir: String(recallRaw.dataDir || '').trim(),
    store: String(recallRaw.store || '').trim(),
    dbPath: String(recallRaw.dbPath || '').trim(),
    cliPath: String(recallRaw.cliPath || '').trim(),
    embedModel: String(recallRaw.embedModel || '').trim(),
    sieve: resolveSieve(recallRaw.sieve),
  }

  const digests = {
    enabled: digestsRaw.enabled === undefined ? DEFAULT_CONFIG.digests.enabled : Boolean(digestsRaw.enabled),
    provider: String(digestsRaw.provider || DEFAULT_CONFIG.digests.provider).trim(),
    model: String(digestsRaw.model || DEFAULT_CONFIG.digests.model).trim(),
    reasoningEffort: String(digestsRaw.reasoningEffort || DEFAULT_CONFIG.digests.reasoningEffort).trim(),
    cooldownMs: toInt(digestsRaw.cooldownMs, DEFAULT_CONFIG.digests.cooldownMs, { min: 5_000, max: 3_600_000 }),
    maxTranscriptChars: toInt(digestsRaw.maxTranscriptChars, DEFAULT_CONFIG.digests.maxTranscriptChars, { min: 200, max: 20_000 }),
    maxTokens: toInt(digestsRaw.maxTokens, DEFAULT_CONFIG.digests.maxTokens, { min: 64, max: 4000 }),
    minTranscriptChars: toInt(digestsRaw.minTranscriptChars, DEFAULT_CONFIG.digests.minTranscriptChars, { min: 200, max: 8000 }),
    category: String(digestsRaw.category || DEFAULT_CONFIG.digests.category).trim() || DEFAULT_CONFIG.digests.category,
    boundary: {
      ratio: Number.isFinite(Number(boundaryRaw.ratio))
        ? Math.min(0.95, Math.max(0.2, Number(boundaryRaw.ratio)))
        : DEFAULT_CONFIG.digests.boundary.ratio,
      minDropChars: toInt(boundaryRaw.minDropChars, DEFAULT_CONFIG.digests.boundary.minDropChars, { min: 500, max: 500_000 }),
    },
  }
  // 没有配置生成方就不能消化：宁可关掉也不在运行期报错
  if (digests.enabled && (!digests.provider || !digests.model)) digests.enabled = false

  const classifier = {
    enabled: classifierRaw.enabled === undefined ? DEFAULT_CONFIG.classifier.enabled : Boolean(classifierRaw.enabled),
    instanceId:
      String(classifierRaw.instanceId || DEFAULT_CONFIG.classifier.instanceId).trim() || DEFAULT_CONFIG.classifier.instanceId,
  }
  return { recall, digests, classifier }
}

function mnemonConfigOf(recall) {
  return {
    dataDir: recall.dataDir,
    store: recall.store,
    dbPath: recall.dbPath,
    cliPath: recall.cliPath,
    embedModel: recall.embedModel,
  }
}

/** 常驻记忆（USER.md / MEMORY.md）的正文：用来判断某条是否已经躺在上下文里 */
export function readResidentText(config = {}) {
  try {
    const dir = path.join(mnemonDataDir(config), 'runtime')
    const parts = []
    for (const file of ['USER.md', 'MEMORY.md']) {
      const full = path.join(dir, file)
      if (fs.existsSync(full)) parts.push(String(fs.readFileSync(full, 'utf8')))
    }
    return parts.join('\n')
  } catch {
    return ''
  }
}

function normalizeText(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/\s+/gu, ' ')
}

/** 抽取式重叠：摘要的 4 字片段有多少比例已经出现在常驻记忆里 */
export function residentOverlap(excerpt, residentText) {
  const resident = normalizeText(residentText)
  const excerptNorm = normalizeText(excerpt)
  if (!resident || !excerptNorm) return 0
  const grams = new Set()
  for (let i = 0; i < excerptNorm.length - 3; i++) grams.add(excerptNorm.slice(i, i + 4))
  if (!grams.size) return 0
  let hit = 0
  for (const g of grams) if (resident.includes(g)) hit += 1
  return hit / grams.size
}

/**
 * 会话身份对象：0.2.2 的 Session 有 snapshotEvents()；0.3.0 起该出口不再公开，
 * 会话头元数据（含 delegationDepth）改由 header()/requestHeader() 暴露。
 */
function sessionEntityOf(agent) {
  const session = agent && agent.session
  if (!session) return null
  if (typeof session.snapshotEvents === 'function') return { kind: 'snapshot', entity: session }
  if (typeof session === 'object') return { kind: 'header', entity: session }
  return null
}

/** 从任意形状的会话头里取 delegationDepth：props / Map 都认，meta 里也认 */
export function delegationDepthOf(header) {
  if (!header || typeof header !== 'object') return 0
  const read = (target, key) => {
    if (!target || typeof target !== 'object') return undefined
    if (target instanceof Map) return target.get(key)
    return target[key]
  }
  const meta = read(header, 'meta')
  const candidate = read(meta, 'delegationDepth')
  const value = candidate === undefined ? read(header, 'delegationDepth') : candidate
  const n = Number(value)
  return Number.isFinite(n) && n > 0 ? n : 0
}

/**
 * 子代理会话不注入。
 * 先试 0.2.2 的 snapshotEvents()（会话头是第一个 'session' 事件）；
 * 再试 0.3.0 的 header()/requestHeader() 或会话对象上的 meta；
 * 都拿不到就按「不是子代理」处理——宁可多注入，也不因版本差异静默丢掉召回。
 */
export function isSubagentSession(agent) {
  try {
    const found = sessionEntityOf(agent)
    if (!found) return false
    const session = found.entity
    if (found.kind === 'snapshot') {
      const events = session.snapshotEvents()
      const head = Array.isArray(events) ? events.find((event) => event && event.type === 'session') : null
      const depth = head && head.data ? Number(head.data.delegationDepth) || 0 : 0
      if (depth > 0) return true
      // 0.2.2 的会话头一定存在；不存在说明这不是主会话，继续按 0.3.0 路径探测
    }
    for (const fn of ['header', 'requestHeader', 'meta']) {
      if (typeof session[fn] !== 'function') continue
      const value = session[fn]()
      if (!value) continue
      if (delegationDepthOf(value) > 0) return true
      // 会话头可能把元数据放在 header.meta / header.data 之下
      for (const key of ['meta', 'data']) {
        const nested = value && typeof value === 'object' && !(value instanceof Map) ? value[key] : undefined
        if (nested && delegationDepthOf(nested) > 0) return true
      }
    }
    const direct = delegationDepthOf(session)
    return direct > 0
  } catch {
    return false
  }
}

function createNotice(text, summary) {
  return {
    id: randomUUID(),
    role: 'user',
    content: [{ type: 'text', text }],
    source: { kind: SOURCE_KIND, form: 'notice', summary: String(summary).slice(0, 120) },
  }
}

/**
 * 安装：召回与消化都挂在 agent/pre-step 上；可选地把本层登记为 mnemon 的 Source。
 */
/** 依赖注入口：测试可替换 digest / 写库实现，生产永远指向真实模块 */
export const deps = {
  digestTranscript,
  remember,
  readRows,
  recallViaCli,
  messagesChars,
  isCompactionBoundary,
  transcriptFor,
  dbPath,
  dbStats,
}

export function apply(ctx, rawConfig = {}) {
  const config = resolveConfig(rawConfig)
  const mnemonConfig = mnemonConfigOf(config.recall)
  const logger = ctx.logger('auto-memories-doll')
  const log = {
    info: (msg) => {
      try {
        logger.info(String(msg))
      } catch {}
    },
    warn: (msg) => {
      try {
        logger.warn(String(msg))
      } catch {}
    },
  }

  const state = {
    rows: null,
    dbMtimeMs: 0,
    lastCheckAt: 0,
    inflight: null,
    failedAt: 0,
    queryCache: new Map(),
    residentText: '',
    residentLoadedAt: 0,
    digests: { attempted: 0, written: 0, skipped: 0, failed: 0, lastAt: 0 },
    stats: { checks: 0, injected: 0, skipped: 0, failures: 0, fallbacks: 0, residentDup: 0 },
  }
  const agentState = new WeakMap()
  const turnState = new WeakMap()

  function noteFailure(error) {
    state.stats.failures += 1
    const now = Date.now()
    if (now - state.failedAt > FAIL_LOG_MS) {
      state.failedAt = now
      log.warn('检索暂不可用（将静默跳过）：' + String((error && error.message) || error))
    }
  }

  /** 按 mtime 缓存记忆行；mnemon 自己写库，本层只读 */
  async function currentRows() {
    const file = dbPath(mnemonConfig)
    if (state.rows && Date.now() - state.lastCheckAt < DB_POLL_MS) return state.rows
    if (state.inflight) return state.inflight
    state.inflight = (async () => {
      try {
        const stat = fs.statSync(file)
        state.lastCheckAt = Date.now()
        if (!state.rows || stat.mtimeMs !== state.dbMtimeMs) {
          state.rows = readRows(file)
          state.dbMtimeMs = stat.mtimeMs
          log.info('已载入 ' + String(state.rows.length) + ' 条记忆（其中 ' + String(state.rows.filter((r) => r.hasVector).length) + ' 条带向量）')
        }
        return state.rows
      } finally {
        state.inflight = null
      }
    })()
    return state.inflight
  }

  function currentResident() {
    const now = Date.now()
    if (state.residentText && now - state.residentLoadedAt < DB_POLL_MS) return state.residentText
    state.residentText = readResidentText(mnemonConfig)
    state.residentLoadedAt = now
    return state.residentText
  }

  async function queryVector(text, signal) {
    const cached = state.queryCache.get(text)
    if (cached) return cached
    const [vector] = await embedTexts(config.recall, [text], signal)
    if (state.queryCache.size > 32) state.queryCache.clear()
    state.queryCache.set(text, vector)
    return vector
  }

  /** 召回决策：向量 → mnemon 检索 → 词法，逐级降级；拿不到任何源就返回 null（绝不凭空回忆） */
  async function plan(text, agent, signal) {
    const rows = (await currentRows()) || []
    const memory = agentState.get(agent) || { injected: new Set() }
    agentState.set(agent, memory)
    const exclude = config.recall.sessionDedupe ? memory.injected : new Set()

    let ranked = null
    let rankedSource = ''
    const withVector = rows.filter((row) => row.hasVector)
    if (withVector.length) {
      try {
        const vector = await queryVector(text, signal)
        if (withVector[0].vector && withVector[0].vector.length === vector.length) {
          ranked = rank(withVector, vector)
          rankedSource = 'vector'
        }
      } catch (error) {
        noteFailure(error)
      }
    }

    if ((!ranked || !ranked.length) && config.recall.mnemonFallback) {
      const res = await recallViaCli(text, { config: mnemonConfig, limit: config.recall.maxItems + 2, signal })
      if (res.ok && res.items.length) {
        ranked = res.items.map((item, index) => ({
          id: item.id || 'cli-' + String(index),
          text: item.text,
          score: Math.max(0, 0.9 - index * 0.05),
          source: 'mnemon',
        }))
        rankedSource = 'mnemon'
        state.stats.fallbacks += 1
      }
    }

    if (!ranked || !ranked.length) {
      const textOnly = rows.filter((row) => !row.hasVector)
      if (textOnly.length) {
        ranked = lexicalRank(textOnly, text)
        rankedSource = 'lexical'
        state.stats.fallbacks += 1
      }
    }
    if (!ranked || !ranked.length) return null

    // 词法兜底的分数量纲与余弦不同，沿用词法自己的门槛
    const sieveConfig =
      rankedSource === 'lexical'
        ? { ...config.recall.sieve, scoreThreshold: config.recall.lexical.threshold, injectThreshold: config.recall.lexical.threshold, num: config.recall.sieve.num, den: config.recall.sieve.den }
        : config.recall.sieve
    const maxItems =
      rankedSource === 'lexical' ? config.recall.lexical.maxItems : config.recall.maxItems
    const decision = sieve(ranked, sieveConfig)
    if (!decision.admitted) {
      state.stats.skipped += 1
      state.stats.lastSieve = { reason: decision.reason, hits: decision.hits, needed: decision.needed, size: decision.size, top1: decision.top1 }
      if (typeof logger.debug === 'function') {
        logger.debug('[auto-memories-doll] 不注入：' + decision.reason + '（' + decision.hits + '/' + decision.needed + ' 条 ≥ ' + sieveConfig.scoreThreshold + '，候选 ' + decision.size + ' 条，top1=' + decision.top1.toFixed(3) + '）')
      }
      return null
    }

    const resident = config.recall.residentDedupe ? currentResident() : ''
    const items = selectFromSieve(decision, ranked, {
      maxItems,
      injectThreshold: sieveConfig.injectThreshold,
      maxChars: config.recall.maxChars,
      excerptChars: config.recall.excerptChars,
      residentOverlap: sieveConfig.residentOverlap,
    }, exclude, resident)
    for (const item of decision.candidates) {
      if (item.score < sieveConfig.injectThreshold) continue
      if (exclude.has(item.id)) continue
      if (resident && residentOverlap(item.text, resident) >= sieveConfig.residentOverlap) state.stats.residentDup += 1
    }
    state.stats.lastSieve = { reason: 'admitted', hits: decision.hits, needed: decision.needed, size: decision.size, top1: decision.top1, injected: items.length }
    if (!items.length) {
      state.stats.skipped += 1
      return null
    }
    if (config.recall.sessionDedupe) for (const item of items) memory.injected.add(item.id)
    state.stats.injected += 1
    return items
  }

  /** 消化：后台生成 + 写库；任何失败都只记数，绝不影响对话 */
  async function runDigest(transcript) {
    const d = config.digests
    if (!d.enabled) return
    if (Date.now() - state.digests.lastAt < d.cooldownMs) {
      state.digests.skipped += 1
      return
    }
    state.digests.lastAt = Date.now()
    state.digests.attempted += 1
    if (!transcript || transcript.length < d.minTranscriptChars) {
      state.digests.skipped += 1
      return
    }
    try {
      const claim = await deps.digestTranscript(ctx, transcript, {
        provider: d.provider,
        model: d.model,
        maxTokens: d.maxTokens,
        reasoningEffort: d.reasoningEffort === 'off' ? undefined : d.reasoningEffort,
      })
      if (!claim) {
        state.digests.skipped += 1
        return
      }
      const res = await deps.remember(claim, { config: mnemonConfig, category: d.category })
      if (res.ok) {
        state.digests.written += 1
        log.info('消化条目已写入 mnemon：' + claim.slice(0, 60) + '…')
      } else {
        state.digests.failed += 1
        log.warn('消化写入失败（已丢弃）：' + String(res.error || 'unknown'))
      }
    } catch (error) {
      state.digests.failed += 1
      log.warn('消化失败（已丢弃）：' + String((error && error.message) || error))
    }
  }

  const offPreStep = ctx.on('agent/pre-step', async (payload, next) => {
    const decision = await next()
    if (!decision || decision.kind === 'reject') return decision
    const agent = payload.agent
    const messages = decision.messages || payload.messages || []

    // ── 消化：本轮上下文比上轮明显短 → 上轮有一截被压掉了，拿旧快照做素材 ──
    if (config.digests.enabled) {
      const previous = turnState.get(agent)
      const charsNow = messagesChars(messages)
      if (previous && previous.chars > 0 && deps.isCompactionBoundary(previous.chars, charsNow, config.digests.boundary)) {
        const transcript = deps.transcriptFor(previous, config.digests.maxTranscriptChars)
        runDigest(transcript).catch(() => {})
      }
      turnState.set(agent, { chars: charsNow, messages: Array.isArray(messages) ? messages.slice() : [], at: Date.now() })
    }

    // ── 召回：只在第一步、非子代理、真人输入 ──
    if (!config.recall.enabled) return decision
    if (payload.step !== 1 || (payload.signal && payload.signal.aborted)) return decision
    if (config.recall.skipSubagents && isSubagentSession(agent)) return decision
    const text = userTextOfMessages(messages)
    if (!text || isFollowUp(text, config.recall)) return decision

    state.stats.checks += 1
    let items
    try {
      items = await plan(text, agent, payload.signal)
    } catch (error) {
      noteFailure(error)
      return decision
    }
    if (!items) return decision
    const notice = createNotice(
      formatInjection(items),
      items.length + ' 条 mnemon 记忆 · top1 ' + items[0].score.toFixed(2),
    )
    return { ...decision, messages: [...messages, notice] }
  })

  // ── 可选：登记为 dsh-mnemon 的一个 Source（只投影状态，不重复召回） ──
  if (config.classifier.enabled) {
    ctx.inject(['mnemonMemory'], (memoryCtx) => {
      memoryCtx.effect(() => {
        const dispose = memoryCtx.mnemonMemory.installContributions(
          {
            plugin: memoryPlugin,
            sources: [
              {
                manifest: {
                  apiVersion: 'dsh-mnemon/v1',
                  kind: 'source',
                  typeId: SOURCE_TYPE_ID,
                  packageName: PACKAGE_NAME,
                  role: 'narrative',
                  capabilities: ['project'],
                  consistency: 'namespace-pinned-live-read',
                },
                create(context) {
                  return {
                    facts() {
                      const rows = state.rows || []
                      const stats = dbStats(mnemonConfig)
                      return {
                        sourceInstanceKey: context.sourceInstanceKey,
                        sourceTypeId: SOURCE_TYPE_ID,
                        role: 'narrative',
                        availability: stats.exists ? 'ready' : 'unavailable',
                        revision: String(stats.rows || rows.length),
                        capabilities: ['project'],
                        routeIds: [],
                        actionIds: [],
                        hints: { captured: rows.length, embedded: stats.embedded },
                      }
                    },
                    project(request) {
                      const captured = state.rows || []
                      const text = captured.length
                        ? 'mnemon 累积记忆 ' + String(captured.length) + ' 条（本视图由记忆融合层按需召回，不在此常驻）。'
                        : 'mnemon 累积记忆为空。'
                      return {
                        fragments: request.includeProjection
                          ? [{ id: 'status', sourceInstanceKey: context.sourceInstanceKey, revision: String(captured.length), mode: request.mode, text: text.slice(0, request.maxCharacters) }]
                          : [],
                      }
                    },
                  }
                },
              },
            ],
          },
          { instanceId: config.classifier.instanceId },
        )
        return () => {
          try {
            dispose && dispose()
          } catch {}
        }
      }, 'auto-memories-doll: install source contribution')
    })
  }

  log.info(
    '已启用：recall=' + (config.recall.enabled ? 'on' : 'off') +
      ' digests=' + (config.digests.enabled ? config.digests.provider + '/' + config.digests.model : 'off') +
      ' source=' + (config.classifier.enabled ? 'on' : 'off') +
      ' db=' + dbPath(mnemonConfig),
  )

  return {
    config,
    stats: () => ({ ...state.stats, digests: { ...state.digests }, db: dbStats(mnemonConfig) }),
    dispose: () => offPreStep && typeof offPreStep === 'function' && offPreStep(),
  }
}

export { dbStats, dbPath, mnemonDataDir }
