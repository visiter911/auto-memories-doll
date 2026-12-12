import assert from 'node:assert'

// 用桩替换 digest 与 store，验证「压缩边界 → 生成 → 写库」的接线
import { apply, deps } from './index.js'

const written = []
const llmCalls = []
deps.digestTranscript = async (ctx, transcript, options) => {
  llmCalls.push({ len: transcript.length, options })
  return '对话把混合检索的门槛拍在 0.42：二元组 Jaccard 的几何平均在口语问句上普遍偏低，所以词法兜底只取 top2，并在向量可用时立即让位。'
}
deps.remember = async (claim, opts) => {
  written.push({ claim, opts })
  return { ok: true }
}

function makeCtx() {
  const handlers = []
  const logs = []
  const ctx = {
    logger: () => ({ info: (m) => logs.push(String(m)), warn: (m) => logs.push('WARN ' + String(m)) }),
    on: (event, fn) => {
      if (event === 'agent/pre-step') handlers.push(fn)
      return () => {}
    },
    inject: () => {},
    llm: { prepareCall: async () => ({}) },
  }
  return { ctx, handlers, logs }
}

function userMessage(text) {
  return { id: 'u' + Math.random(), role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text }] }
}

const big = []
for (let i = 0; i < 40; i++) big.push(userMessage('这是一段较长的历史对话内容，用来撑大上下文。'.repeat(20)))
big.push({ role: 'assistant', source: { kind: 'model', provider: 'p', model: 'm' }, content: [{ type: 'text', text: '好的。'.repeat(100) }] })

const small = [userMessage('继续'), userMessage('现在总结一下刚才的结论')]

const { ctx, handlers } = makeCtx()
apply(ctx, {
  recall: { enabled: false },
  digests: { enabled: true, provider: 'llm-router', model: 'deepseek-v4.1-flash-eco', cooldownMs: 5000, boundary: { ratio: 0.55, minDropChars: 8000 } },
})
const agent = { id: 'a', session: { snapshotEvents: () => [] } }

const fn = handlers[0]
const run = async (messages) => await fn({ agent, messages, step: 1 }, async () => ({ kind: 'enter', messages }))

await run(big)
console.log('第一轮上下文 chars:', deps.messagesChars(big))
await run(small)
console.log('第二轮上下文 chars:', deps.messagesChars(small))

// 消化在后台跑，等它完成
await new Promise((r) => setTimeout(r, 150))
console.log('LLM 调用次数:', llmCalls.length, '写入次数:', written.length)
if (written.length) console.log('写入 category:', written[0].opts.category, '\n内容:', written[0].claim.slice(0, 50) + '…')

// 没有压缩边界的下一轮不应触发
await run(small)
await new Promise((r) => setTimeout(r, 100))
console.log('无压缩边界的轮次后，写入次数仍为:', written.length)
assert.equal(written.length, 1, '恰好写一条')
console.log('digest 接线通过')
