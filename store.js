/**
 * mnemon 存储层：融合层与 mnemon.db 的唯一入口。
 *
 * 设计约束（来自 mnemon 实际表结构与历史教训）：
 *   - insights 是累积记忆的唯一权威表；embedding 列由 mnemon 自己维护，
 *     本层只读，绝不代写向量（不同模型/维度的向量混在库里会让余弦比较失效）；
 *     缺向量时调用 mnemon（让它用自己的模型现算并落库），失败才退回词法打分。
 *   - 写库走 mnemon CLI 的 import 草稿格式：与 remember 走同一条正常写路径
 *     （去重置、建边、重嵌、生命周期全部由 mnemon 处理），并且 draft 里带
 *     lifecycle_mode=estimated 的记录会被 mnemon 按「估算」生命周期对待——
 *     也就是本次不用付嵌入调用，下次该用户发出消息时 mnemon 自己重嵌。
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { execFile } from 'node:child_process'
import { DatabaseSync } from 'node:sqlite'

const CLAIM_WIN = /^\s*(?:\[(?:fact|decision|preference|constraint|context|task|insight)\])?\s*/iu

/** 数据目录：显式配置 → MNEMON_DATA_DIR → ~/.mnemon */
export function mnemonDataDir(config = {}) {
  const explicit = String(config.dataDir || '').trim()
  if (explicit) return path.resolve(explicit)
  const env = String(process.env.MNEMON_DATA_DIR || '').trim()
  if (env) return path.resolve(env)
  return path.join(os.homedir(), '.mnemon')
}

export function storeName(config = {}) {
  const explicit = String(config.store || '').trim()
  if (explicit) return explicit
  return String(process.env.MNEMON_STORE || 'default').trim() || 'default'
}

/** mnemon.db 路径：显式 dbPath 优先，否则按 mnemon 默认布局推导 */
export function dbPath(config = {}) {
  const explicit = String(config.dbPath || '').trim()
  if (explicit) return path.resolve(explicit)
  return path.join(mnemonDataDir(config), 'data', storeName(config), 'mnemon.db')
}

/** mnemon CLI：显式配置 → 全局安装的 mnemon.cmd → 裸 mnemon */
export function cliPath(config = {}) {
  const explicit = String(config.cliPath || '').trim()
  if (explicit) return explicit
  const candidates = [
    path.join(os.homedir(), 'AppData', 'Roaming', 'npm', 'mnemon.cmd'),
    path.join(os.homedir(), '.npm-global', 'bin', 'mnemon'),
    path.join(os.homedir(), '.local', 'bin', 'mnemon'),
  ]
  for (const c of candidates) if (fs.existsSync(c)) return c
  return 'mnemon'
}

function toFloat32(blob) {
  const src = new Uint8Array(blob)
  const copy = new Uint8Array(src.byteLength)
  copy.set(src)
  return new Float32Array(copy.buffer, 0, Math.floor(copy.byteLength / 4))
}

export function normalize(vector) {
  let n = 0
  for (let i = 0; i < vector.length; i++) n += vector[i] * vector[i]
  n = Math.sqrt(n)
  if (!(n > 0)) return vector
  for (let i = 0; i < vector.length; i++) vector[i] /= n
  return vector
}

function withDb(file, fn) {
  const db = new DatabaseSync(file, { readOnly: true })
  try {
    return fn(db)
  } finally {
    db.close()
  }
}

/** 去掉 mnemon 正文开头的说明前缀（[fact] / [decision] 之类），只用于摘要 */
export function stripClaim(text) {
  return String(text).replace(CLAIM_WIN, '').trim()
}

/** 列出可用记忆：未删除且有正文；有向量就带上，没有就标 hasVector=false */
export function readRows(file) {
  return withDb(file, (db) => {
    const cols = db.prepare('PRAGMA table_info(insights)').all().map((c) => String(c.name))
    const has = (name) => cols.includes(name)
    const sql = [
      'select id, content, ',
      has('category') ? 'category' : "'' as category",
      ', ',
      has('importance') ? 'importance' : '0 as importance',
      ', ',
      has('tags') ? 'tags' : "'' as tags",
      ', ',
      has('entities') ? 'entities' : "'' as entities",
      ', ',
      has('embedding') ? 'embedding' : 'null as embedding',
      ', ',
      has('created_at') ? 'created_at' : "'' as created_at",
      ' from insights ',
      has('deleted_at') ? 'where deleted_at is null' : '',
      'order by created_at',
    ].join(' ')
    const rows = db.prepare(sql).all()
    return rows.map((row) => {
      const vector = row.embedding ? normalize(toFloat32(row.embedding)) : null
      return {
        id: String(row.id),
        content: stripClaim(String(row.content || '')),
        category: String(row.category || ''),
        importance: Number(row.importance) || 0,
        tags: String(row.tags || ''),
        entities: String(row.entities || ''),
        hasVector: !!vector && vector.length > 0,
        vector,
        createdAt: String(row.created_at || ''),
      }
    })
  })
}

/** 库统计：条数、有向量条数、维度、mtime（状态页与健康检查用） */
export function dbStats(config = {}) {
  const file = dbPath(config)
  if (!fs.existsSync(file)) return { file, exists: false, rows: 0, embedded: 0, dim: 0, mtimeMs: 0 }
  try {
    const stat = fs.statSync(file)
    return withDb(file, (db) => {
      const cols = db.prepare('PRAGMA table_info(insights)').all().map((c) => String(c.name))
      const total = db.prepare('select count(*) c from insights').get().c
      let embedded = 0
      let dim = 0
      if (cols.includes('embedding')) {
        const where = cols.includes('deleted_at') ? 'and (deleted_at is null)' : ''
        embedded = Number(
          db
            .prepare('select count(*) c from insights where embedding is not null and length(embedding) > 0 ' + where)
            .get().c,
        )
        const sample = db
          .prepare('select length(embedding) l from insights where embedding is not null and length(embedding) > 0 limit 1')
          .get()
        dim = sample ? Math.floor(Number(sample.l) / 4) : 0
      }
      return { file, exists: true, rows: Number(total), embedded, dim, mtimeMs: stat.mtimeMs, sizeBytes: stat.size }
    })
  } catch (error) {
    return { file, exists: true, error: String((error && error.message) || error) }
  }
}

/** 调 mnemon CLI：超时与失败都返回结构化结果，绝不抛 */
export function runCli(args, { config = {}, timeoutMs = 20000, signal } = {}) {
  const bin = cliPath(config)
  return new Promise((resolve) => {
    const env = { ...process.env }
    if (config.dataDir) env.MNEMON_DATA_DIR = String(config.dataDir)
    if (config.store) env.MNEMON_STORE = String(config.store)
    if (config.embedModel) env.MNEMON_EMBED_MODEL = String(config.embedModel)
    if (signal && signal.aborted) return resolve({ ok: false, status: 0, stdout: '', stderr: '', error: 'aborted' })
    const child = execFile(
      bin,
      args,
      { env, timeout: timeoutMs, windowsHide: true, maxBuffer: 4 * 1024 * 1024, signal },
      (error, stdout, stderr) => {
        resolve({
          ok: !error,
          status: error && typeof error.code === 'number' ? error.code : error ? -1 : 0,
          stdout: String(stdout || ''),
          stderr: String(stderr || ''),
          error: error ? String(error.message || error) : '',
        })
      },
    )
    child.on('error', () => {})
  })
}

/** 从 CLI 输出里尽力解析 JSON（mnemon 可能在前面的行打印提示） */
export function extractJson(text) {
  const s = String(text || '')
  const first = s.search(/[\[{]/)
  if (first < 0) return null
  const close = s[first] === '{' ? s.lastIndexOf('}') : s.lastIndexOf(']')
  if (close <= first) return null
  try {
    return JSON.parse(s.slice(first, close + 1))
  } catch {
    return null
  }
}

/** mnemon 自己的检索（直觉模式）：问题理解与打分归 mnemon，顺带补待重嵌的行 */
export async function recallViaCli(query, { config = {}, limit = 3, timeoutMs = 8000, signal } = {}) {
  const res = await runCli(
    ['recall', String(query), '--limit', String(Math.max(1, Math.min(10, limit))), '--brief', '--excerpt-chars', '320'],
    { config, timeoutMs, signal },
  )
  if (!res.ok) return { ok: false, error: res.error || res.stderr.slice(0, 200), items: [] }
  return { ok: true, items: parseRecallText(res.stdout, limit) }
}

/** 解析 mnemon recall 的文本输出（尽力而为）：条目头带 id，其余行归并到同一摘要 */
export function parseRecallText(stdout, limit = 3) {
  const lines = String(stdout || '').split(/\r?\n/)
  const items = []
  let current = null
  for (const raw of lines) {
    const line = raw.replace(/\s+$/u, '')
    if (!line.trim()) continue
    const head = /^\s*(?:[-*]\s*)?(?:\S+\.\s*)?\d{2,16}\s{2,}/.test(line) || /\b\d{2,16}\b/ && /^[\s\-*]*\[\d{2,16}\]/.test(line)
    if (head && line.length > 16) {
      if (current && current.text.trim()) items.push({ id: '', text: current.text.replace(/\s+/gu, ' ').trim() })
      current = { text: line.trim() }
      continue
    }
    if (current) current.text += ' ' + line.trim()
  }
  if (current && current.text.trim()) items.push({ id: '', text: current.text.replace(/\s+/gu, ' ').trim() })
  if (!items.length && stdout) {
    const paras = String(stdout)
      .split(/\r?\n\r?\n/u)
      .map((s) => s.replace(/\s+/gu, ' ').trim())
      .filter((s) => s.length > 20)
    for (const p of paras.slice(0, limit)) items.push({ id: '', text: p })
  }
  return items.slice(0, limit)
}

/**
 * 写入一条「估算」记忆：import 草稿格式走 mnemon 正常写入路径，
 * lifecycle_mode=estimated 让 mnemon 把重嵌推迟到下一次用户提问。
 */
export async function remember(claim, { config = {}, category = 'context', timeoutMs = 20000, signal, tmpDir } = {}) {
  const text = String(claim || '').trim()
  if (!text) return { ok: false, error: 'empty claim' }
  const dataDir = mnemonDataDir(config)
  const dir = tmpDir || path.join(dataDir, 'fusion-drafts')
  try {
    fs.mkdirSync(dir, { recursive: true })
  } catch (error) {
    return { ok: false, error: String((error && error.message) || error) }
  }
  const file = path.join(dir, 'fusion-' + Date.now() + '-' + Math.random().toString(36).slice(2, 8) + '.json')
  const draft = {
    schema_version: '1',
    export_meta: { source: 'dsh-auto-memories-doll', created_at: new Date().toISOString(), generator: 'dsh-auto-memories-doll' },
    insights: [
      {
        content: text,
        category: category || 'context',
        importance: 3,
        source: 'agent',
        tags: ['dsh-auto-memories-doll', 'estimate'],
        lifecycle_mode: 'estimated',
      },
    ],
  }
  try {
    fs.writeFileSync(file, JSON.stringify(draft, null, 2), { encoding: 'utf8', mode: 0o600 })
  } catch (error) {
    return { ok: false, error: String((error && error.message) || error) }
  }
  const res = await runCli(['import', file], { config, timeoutMs, signal })
  try {
    fs.rmSync(file, { force: true })
  } catch {}
  if (!res.ok) return { ok: false, error: res.error || res.stderr.slice(0, 300) || 'mnemon import failed' }
  return { ok: true, out: res.stdout.slice(0, 400) }
}
