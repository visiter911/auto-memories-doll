import assert from 'node:assert'
import { apply } from './index.js'

function makeCtx() {
  const handlers = []
  const logs = { info: [], warn: [] }
  const ctx = {
    logger(name) {
      return {
        info: (m) => logs.info.push(String(m)),
        warn: (m) => logs.warn.push(String(m)),
        debug: (m) => logs.info.push(String(m)),
      }
    },
    on(event, fn) {
      if (event === 'agent/pre-step') handlers.push(fn)
      return () => {
        const i = handlers.indexOf(fn)
        if (i >= 0) handlers.splice(i, 1)
      }
    },
    inject(name, fn) {
      return fn({ effect: (f) => f(), mnemonMemory: { installContributions: () => () => {} } })
    },
    effect: (f) => f(),
  }
  return { ctx, handlers, logs }
}

const bots = { calls: [] }
const fakeLlm = {
  prepareCall: async () => ({ config: { provider: 'p', model: 'm' }, stream: async function* () {} }),
}
const fakeMemory = { remember: async () => ({ ok: true }) }

function userMessage(text) {
  return {
    id: 'u-' + Math.random().toString(36).slice(2),
    role: 'user',
    source: { kind: 'user' },
    content: [{ type: 'text', text }],
  }
}

const agent = { id: 'agent-test', session: { snapshotEvents: () => [{ type: 'session', data: { delegationDepth: 0 } }] } }

const preStep = async (messages, step = 1, signal) => {
  const { ctx, handlers } = host
  const fn = handlers[0]
  assert(fn, 'pre-step handler 已安装')
  let injected = false
  const orig = ctx.logger
  const decision = await fn({ agent, messages, step, signal, modelSelection: { provider: 'x', model: 'y' } }, async () => {
    injected = true
    return { kind: 'enter', messages }
  })
  return decision
}

const host = makeCtx()
const { ctx, logs } = host
const plugin = apply(ctx, {
  recall: { threshold: 0.5, maxItems: 3, embedding: { timeoutMs: 60000 }, mnemonFallback: true },
  digests: { enabled: false },
})

let injected = 0
let skipped = 0

async function turn(messages, step = 1) {
  const decision = await preStep(messages, step)
  const extra = decision.messages.length - messages.length
  if (extra > 0) {
    injected += 1
    const injectedMsg = decision.messages[decision.messages.length - 1]
    console.log('  [注入] ' + injectedMsg.source.summary + ' :: ' + injectedMsg.content[0].text.slice(0, 60).replace(/\n/g, ' '))
  } else skipped += 1
}

console.log('=== 场景 1：真实问题，应命中 ===')
await turn([userMessage('mnemon 的 embedding 模型必须和库里的向量一致吗')])

console.log('=== 场景 2：同一问题再来一次，top1 已注入 → 整轮跳过 ===')
await turn([userMessage('mnemon 的 embedding 模型必须和库里的向量一致吗')])

console.log('=== 场景 3：库外闲聊，应跳过 ===')
await turn([userMessage('今天中午吃什么比较好呢随便推荐几个菜')])

console.log('=== 场景 4：承接语「继续」不检索 ===')
await turn([userMessage('继续')])

console.log('=== 场景 5：第二步不注入 ===')
await turn([userMessage('mnemon 的 embedding 模型必须和库里的向量一致吗'), { role: 'tool', source: { kind: 'tool' }, content: [{ type: 'text', text: 'x' }] }], 2)

console.log('=== 场景 6：子代理会话不注入 ===')
const subAgent = { id: 'sub', session: { snapshotEvents: () => [{ type: 'session', data: { delegationDepth: 2 } }] } }
const fn = host.handlers[0]
const dec = await fn(
  { agent: subAgent, messages: [userMessage('mnemon 的 embedding 模型必须和库里的向量一致吗')], step: 1 },
  async () => ({ kind: 'enter', messages: [userMessage('mnemon 的 embedding 模型必须和库里的向量一致吗')] }),
)
assert.equal(dec.messages.length, 1, '子代理不注入')
console.log('  [跳过]')

const stats = plugin.stats()
console.log('\nstats:', JSON.stringify(stats))
assert(injected >= 1, '至少有一次注入')
console.log('\nlogs:'); for (const l of logs.info.slice(0, 6)) console.log('  ' + l)
console.log('\ne2e 通过')
