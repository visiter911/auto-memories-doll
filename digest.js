/**
 * 消化：把「压缩掉的那段对话」提炼成一条 mnemon 记忆。
 *
 * 只有一种触发方式有意义——压缩边界：当本轮送入模型的上下文明显比上一轮短
 * （对话被裁剪/摘要），说明有一段内容被压掉，它是最该被记住的部分。
 * 本层不去扫描会话日志、不依赖会话落盘格式，只在 pre-step 看得到的两组
 * messages 之间做长度对比，然后用宿主自己的 LLM 服务异步生成摘要。
 *
 * 原则：
 *   - 只产生一条陈述式记忆，不复制对话原文，不臆造；
 *   - 生成方与写库方都在后台进行，主对话不等它；
 *   - 任何一步失败都丢弃，绝不影响正在进行的对话。
 */

/** 估算一组消息的文本字符数（只数正文，不数工具调用参数） */
export function messagesChars(messages) {
  let total = 0
  for (const message of Array.isArray(messages) ? messages : []) {
    for (const block of Array.isArray(message && message.content) ? message.content : []) {
      if (block && typeof block.text === 'string') total += block.text.length
      else if (block && typeof block.content === 'string') total += block.content.length
    }
  }
  return total
}

/**
 * 压缩边界判定：上一轮上下文比本轮显著更长才认为发生了压缩。
 * ratio 默认 0.55：上下文缩短超过 45% 且绝对差值超过 minDropChars 才算。
 */
export function isCompactionBoundary(previousChars, nextChars, options = {}) {
  const ratio = Number(options.ratio === undefined ? 0.55 : options.ratio)
  const minDropChars = Number(options.minDropChars === undefined ? 8000 : options.minDropChars)
  const prev = Number(previousChars) || 0
  const next = Number(nextChars) || 0
  if (prev <= 0) return false
  if (next >= prev * ratio) return false
  return prev - next >= minDropChars
}

const DIGEST_SYSTEM = [
  '你在为一个本地记忆库写「消化条目」。输入是一段刚刚离开上下文（被压缩掉）的对话片段。',
  '任务：把这段对话里值得长期记住的部分写成 1 条陈述。',
  '要求：',
  '- 只写事实、决定、约束或结论；对话里的寒暄、复述、失败的尝试都不要写；',
  '- 用中文，第三人称陈述，不要第一人称口头禅；',
  '- 120-400 字，信息密度高，保留具体的名称、路径、版本号、数字；',
  '- 不要写「用户说了」「助手回答」这类对话流程描述；',
  '- 如果这段内容没有任何值得记住的东西，只输出 SKIP。',
  '只输出这一条陈述本身，不要编号、不要加引号、不要解释。',
].join('\n')

/** 从模型输出里取出一条干净的陈述；判废返回空串 */
export function parseDigestOutput(text) {
  const raw = String(text || '').trim()
  if (!raw) return ''
  if (/^SKIP$/iu.test(raw) || /^skip[。.]?$/iu.exec(raw)) return ''
  const fence = String.fromCharCode(96, 96, 96)
  let out = raw
    .replace(new RegExp('^[^\\n]*' + fence + '[^\\n]*\\n?', 'u'), '')
    .replace(fence, '')
    .replace(/^\s*(?:[-*]|\d+\.)\s*/u, '')
    .replace(/^[「“"']+|[」”"']+$/gu, '')
    .replace(/\s+/gu, ' ')
    .trim()
  if (!out) return ''
  if (out.length > 600) out = out.slice(0, 600).trimEnd() + '…'
  if (out.length < 24) return ''
  if (/^SKIP/u.test(out) || /^跳过/u.test(out)) return ''
  return out
}

/** 把一组消息压成给摘要模型的纯文本片段，裁掉工具结果与图片 */
export function transcriptFor(snapshot, maxChars = 6000) {
  const lines = []
  for (const message of Array.isArray(snapshot && snapshot.messages) ? snapshot.messages : []) {
    const role = String((message && message.role) || '')
    if (role !== 'user' && role !== 'assistant') continue
    const text = (Array.isArray(message && message.content) ? message.content : [])
      .filter((block) => block && block.type === 'text' && typeof block.text === 'string')
      .map((block) => block.text)
      .join('\n')
      .trim()
    if (!text) continue
    lines.push((role === 'user' ? '用户：' : '助手：') + oneLine(text, 900))
  }
  const joined = lines.join('\n')
  return joined.length > maxChars ? joined.slice(joined.length - maxChars) : joined
}

/** 生成一条消化陈述；模型返回废稿或超时就返回空串 */
export async function digestTranscript(ctx, transcript, options = {}) {
  const system = String(options.system || DIGEST_SYSTEM)
  const provider = String(options.provider || '').trim()
  const model = String(options.model || '').trim()
  if (!provider || !model) throw new Error('auto-memories-doll: digests.provider / digests.model 未配置')
  if (!transcript || transcript.length < 200) return ''

  const llm = await import('@deepseek-ai/dsh-llm')
  const signal = options.signal
  const messages = [
    llm.createUserMessage({ content: [{ type: 'text', text: transcript }], source: { kind: 'auto-memories-doll' } }),
  ]
  const call = await ctx.llm.prepareCall({ provider, model, maxTokens: Number(options.maxTokens) || 500 }, signal, (controls) =>
    options.reasoningEffort ? { ...controls, reasoningEffort: options.reasoningEffort } : controls,
  )
  const assembler = new llm.BlockAssembler()
  const callOptions = {
    ...call.config,
    messages,
    system,
    purpose: 'auto-memories-doll-digest',
    temperature: 0.2,
    signal,
  }
  for await (const chunk of call.stream(callOptions)) {
    if (signal && signal.aborted) throw new Error('aborted')
    assembler.push(chunk)
  }
  const blocks = assembler.blocks()
  const text = blocks
    .filter((block) => block && block.type === 'text' && typeof block.text === 'string')
    .map((block) => block.text)
    .join('')
  return parseDigestOutput(text)
}

/** 短文本单行化（与 gate.oneLine 同一规则，独立一份避免循环依赖） */
function oneLine(text, limit) {
  const flat = String(text).replace(/\s+/gu, ' ').trim()
  if (flat.length <= limit) return flat
  return flat.slice(0, limit - 1).trimEnd() + '…'
}
