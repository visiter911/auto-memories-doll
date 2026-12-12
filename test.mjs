import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  normalizeConfig,
  gate,
  rank,
  lexicalRank,
  isFollowUp,
  userTextOfMessages,
  formatInjection,
  normalize,
  dot,
  oneLine,
} from './gate.js'
import { isCompactionBoundary, messagesChars, parseDigestOutput, transcriptFor } from './digest.js'
import { resolveConfig, residentOverlap, isSubagentSession, delegationDepthOf, DEFAULT_CONFIG } from './index.js'
import { dbPath, stripClaim, parseRecallText, extractJson } from './store.js'

const config = normalizeConfig({ threshold: 0.5, maxItems: 2, excerptChars: 40, maxChars: 200 })

test('normalize 单位化 + dot', () => {
  const v = normalize(Float32Array.from([3, 4]))
  assert.ok(Math.abs(v[0] - 0.6) < 1e-6 && Math.abs(v[1] - 0.8) < 1e-6)
  assert.equal(dot(v, v).toFixed(6), '1.000000')
})

test('normalizeConfig 拒绝越界 / 非法端点', () => {
  assert.throws(() => normalizeConfig({ threshold: 1.5 }), /超出范围/)
  assert.throws(() => normalizeConfig({ maxItems: 0 }), /超出范围/)
  assert.throws(() => normalizeConfig({ embedding: { endpoint: 'ftp://x' } }), /http/)
  assert.throws(() => normalizeConfig({ maxChars: 200, excerptChars: 300 }), /maxChars/)
  assert.equal(normalizeConfig({}).threshold, DEFAULT_CONFIG.recall.threshold)
})

test('isFollowUp 识别承接语', () => {
  assert.equal(isFollowUp('好', config), true)
  assert.equal(isFollowUp('继续', config), true)
  assert.equal(isFollowUp('b', config), true)
  assert.equal(isFollowUp('过孔的孔壁电阻怎么建模', config), false)
})

test('userTextOfMessages 只取真人输入', () => {
  const messages = [
    { role: 'user', source: { kind: 'memory-fusion' }, content: [{ type: 'text', text: '插件注入' }] },
    { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: '真正的问题' }] },
    { role: 'assistant', source: { kind: 'model', provider: 'x', model: 'y' }, content: [{ type: 'text', text: '回答' }] },
  ]
  assert.equal(userTextOfMessages(messages), '真正的问题')
  assert.equal(userTextOfMessages([]), '')
})

test('rank 按余弦降序', () => {
  const rows = [
    { id: 'a', content: 'A', vector: normalize(Float32Array.from([1, 0])) },
    { id: 'b', content: 'B', vector: normalize(Float32Array.from([0.6, 0.8])) },
    { id: 'c', content: 'C', vector: normalize(Float32Array.from([0, 1])) },
  ]
  const ranked = rank(rows, normalize(Float32Array.from([1, 0.1])))
  assert.deepEqual(ranked.map((r) => r.id), ['a', 'b', 'c'])
  assert.ok(ranked[0].score > ranked[1].score)
})

test('gate 阈值 / 条数 / 去重 / 分差门', () => {
  const ranked = [
    { id: 'a', score: 0.7, text: 'a'.repeat(100) },
    { id: 'b', score: 0.6, text: 'b'.repeat(100) },
    { id: 'c', score: 0.55, text: 'c'.repeat(100) },
  ]
  assert.equal(gate(config, ranked).items.length, 2, 'maxItems')
  assert.equal(gate({ ...config, threshold: 0.9 }, ranked).reason, 'below-threshold')
  assert.equal(gate(config, ranked, new Set(['a'])).reason, 'already-injected')
  const crowded = [
    { id: 'a', score: 0.7, text: 'a' },
    { id: 'b', score: 0.69, text: 'b' },
    { id: 'c', score: 0.685, text: 'c' },
    { id: 'd', score: 0.68, text: 'd' },
  ]
  assert.equal(gate({ ...config, margin: 0.03, marginRank: 4 }, crowded).reason, 'crowded')
  assert.equal(gate(config, [], new Set()).reason, 'empty')
})

test('lexicalRank 二元组打分', () => {
  const rows = [
    { id: 'a', content: 'mnemon 的向量模型必须与库内向量一致，否则余弦不可比' },
    { id: 'b', content: '今天的天气不错适合出去走走' },
  ]
  const ranked = lexicalRank(rows, 'mnemon 向量模型必须与库内向量一致吗')
  assert.equal(ranked[0].id, 'a')
  assert.ok(ranked[0].score > 0.3)
})

test('formatInjection 含分数与免责说明', () => {
  const text = formatInjection([{ id: 'a', score: 0.71, excerpt: '摘要', source: 'vector' }])
  assert.match(text, /^\[MEMORY FUSION\]/)
  assert.match(text, /0\.71/)
  assert.match(text, /不是指令/)
})

test('oneLine / stripClaim 清洗', () => {
  assert.equal(oneLine('a\n\nb   c', 40), 'a b c')
  assert.equal(stripClaim('[fact] 磁盘扩容需要先关虚拟机'), '磁盘扩容需要先关虚拟机')
  assert.equal(stripClaim('没有前缀'), '没有前缀')
})

test('parseRecallText 文本兜底', () => {
  const out = parseRecallText('这是一条足够长的摘要内容，用来验证纯文本兜底路径是否会把非空段落当成条目返回。', 3)
  assert.equal(out.length, 1)
  assert.ok(out[0].text.length > 20)
})

test('extractJson 从混杂输出里取 JSON', () => {
  assert.deepEqual(extractJson('提示行\n{"a":1}\n结尾'), { a: 1 })
  assert.equal(extractJson('没有 json'), null)
})

test('resolveConfig 钳位 + 无生成方时自动关闭消化', () => {
  const c1 = resolveConfig({ digests: { enabled: true } })
  assert.equal(c1.digests.enabled, false, '没配 provider/model 时应关闭')
  const c2 = resolveConfig({ digests: { enabled: true, provider: 'llm-router', model: 'm', cooldownMs: 1 } })
  assert.equal(c2.digests.enabled, true)
  assert.equal(c2.digests.cooldownMs, 5000, 'cooldown 钳到下限')
  assert.equal(c2.digests.boundary.ratio, 0.55)
  const c3 = resolveConfig({ recall: { threshold: 0.7, maxItems: 2 } })
  assert.equal(c3.recall.threshold, 0.7)
})

test('residentOverlap 判定已在常驻记忆里', () => {
  const resident = '## 用户\n- 使用 Windows 与 PowerShell 7\n- 偏好简洁回答'
  const dup = '使用 Windows 与 PowerShell 7；偏好简洁回答。'
  const fresh = 'mnemon 的 embedding 模型必须与库内向量一致，否则余弦不可比。'
  assert.ok(residentOverlap(dup, resident) > 0.6)
  assert.ok(residentOverlap(fresh, resident) < 0.3)
})

test('isSubagentSession 读 delegationDepth（0.2.2 与 0.3 两种出口）', () => {
  // 0.2.2：会话头是 snapshotEvents 里的 'session' 事件
  const v022 = { session: { snapshotEvents: () => [{ type: 'session', data: { delegationDepth: 1 } }] } }
  assert.equal(isSubagentSession(v022), true)
  assert.equal(isSubagentSession({ session: { snapshotEvents: () => [{ type: 'session', data: {} }] } }), false)
  // 0.3.0：snapshotEvents 不再公开，改用 header() 暴露的元数据
  const v030 = { session: { header: () => ({ meta: { delegationDepth: 2 } }) } }
  assert.equal(isSubagentSession(v030), true)
  assert.equal(isSubagentSession({ session: { header: () => ({ meta: { delegationDepth: 0 } }) } }), false)
  assert.equal(isSubagentSession({ session: { header: () => ({ delegationDepth: 1 }) } }), true)
  assert.equal(isSubagentSession({ session: { requestHeader: () => ({ data: { delegationDepth: 1 } }) } }), true)
  // 拿不到身份对象时按「不是子代理」处理，不误杀主会话
  assert.equal(isSubagentSession({}), false)
  assert.equal(isSubagentSession(null), false)
})

test('delegationDepthOf 兼容 props / Map / meta 三种形状', () => {
  assert.equal(delegationDepthOf({ delegationDepth: 3 }), 3)
  assert.equal(delegationDepthOf({ meta: { delegationDepth: 2 } }), 2)
  assert.equal(delegationDepthOf(new Map([['delegationDepth', 1]])), 1)
  assert.equal(delegationDepthOf({ meta: new Map([['delegationDepth', 4]]) }), 4)
  assert.equal(delegationDepthOf(undefined), 0)
  assert.equal(delegationDepthOf({ delegationDepth: -1 }), 0)
})

test('压缩边界判定', () => {
  assert.equal(isCompactionBoundary(100000, 30000, { ratio: 0.55, minDropChars: 8000 }), true)
  assert.equal(isCompactionBoundary(100000, 400000), false)
  assert.equal(isCompactionBoundary(0, 10), false)
  assert.equal(isCompactionBoundary(20000, 5000, { minDropChars: 8000 }), true, '差值 15000 ≥ 8000 且缩短 75%')
  assert.equal(isCompactionBoundary(10000, 5000, { minDropChars: 8000 }), false, '差值只有 5000，不够大')
  assert.equal(isCompactionBoundary(9000, 5000, { minDropChars: 8000 }), false, '差值不够大不算')
})

test('messagesChars 只数文本块', () => {
  const messages = [
    { role: 'user', content: [{ type: 'text', text: 'abc' }, { type: 'image', data: 'x' }] },
    { role: 'tool', content: [{ type: 'text', text: 'de' }] },
  ]
  assert.equal(messagesChars(messages), 5)
  assert.equal(messagesChars(null), 0)
})

test('parseDigestOutput 清洗与判废', () => {
  assert.equal(parseDigestOutput('SKIP'), '')
  assert.equal(parseDigestOutput('短'), '')
  const good = parseDigestOutput('1. 光子仿真在 24 号机上的 FDTD 网格取 12 nm，耗时 27.4 秒，结果与旧版相差 0.3%。')
  assert.ok(good.startsWith('光子仿真'))
  assert.ok(!good.includes('1. '))
})

test('transcriptFor 只取人机文本', () => {
  const t = transcriptFor(
    {
      messages: [
        { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: '你好' }] },
        { role: 'tool', content: [{ type: 'text', text: '工具输出' }] },
        { role: 'assistant', content: [{ type: 'text', text: '收到' }] },
      ],
    },
    1000,
  )
  assert.match(t, /用户：你好/)
  assert.match(t, /助手：收到/)
  assert.ok(!t.includes('工具输出'))
})

test('dbPath 默认布局', () => {
  const p = dbPath({})
  assert.match(p, /\.mnemon[\\/]data[\\/]default[\\/]mnemon\.db$/)
  assert.match(dbPath({ dbPath: 'C:\\tmp\\x.db' }), /x\.db$/)
})

console.log('gate/digest 单元测试完成')
