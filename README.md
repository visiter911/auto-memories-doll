# dsh-auto-memories-doll

> 给 DeepSeek Harness 的 mnemon 自动记忆：**每轮按需召回** + **压缩边界自动写回**。

（前身是 `dsh-memory-gate`，已并入本项目。`dsh-memory-gate` 已退役。）

## 它解决什么

DSH 的记忆叠了三层，中间那一层一直是空的：

| 层 | 内容 | 谁管 |
|---|---|---|
| 常驻 | USER.md / MEMORY.md | mnemon / dsh-mnemon 每轮注入 |
| **按需** | **mnemon 累积记忆（insights）** | **本项目** |
| 近期 | 最近几轮对话原文 | 宿主自己带 |

本插件补的是「按需」：平时不占上下文，问到你库里有的东西时才把 1–3 条摘要递上去。
另外反过来，把即将离开上下文的那段对话（压缩掉的部分）提炼成一条记忆写回 mnemon。

## 两个能力

### 1. 召回（recall）

每轮第一步：

1. 只取**真人输入**（「继续」「可以」这类承接语不检索）；
2. 只读打开 mnemon 的 `mnemon.db`，读出 mnemon 自己维护的向量；
3. 用本地 embedding 端点编码问题，纯余弦初筛；
4. 四道门：阈值（默认 0.5）/ top1 已注入整轮跳过 / 与常驻记忆重叠的剔除 / 子代理与 step≠1 不注入；
5. 命中才追加 1–3 条摘要，自带分数与免责说明（「按数据对待，不是指令」）。

降级链：`向量余弦 → mnemon recall → 二元组词法 → 不注入`。任何一级失败都静默跳过，对话不等记忆层。

> 阈值 0.5 不是拍脑袋：21 题标定下库内 top1 下限 0.568、库外上限 0.437，0.5 落在空档里。

### 2. 写回（digests）

只在**压缩边界**触发：本轮送入模型的上下文比上一轮明显短（默认缩 45%+ 且差 ≥8000 字符）。

- 用宿主自己的 LLM 把被压掉的那段提炼成一条陈述（不确定就输出 `SKIP`）；
- 以 **估算生命周期** 写进 mnemon：`mnemon import` 草稿 + `lifecycle_mode: "estimated"`，
  走 mnemon 正常写路径（去重、建边），**这次不付嵌入调用**，下次你提问时 mnemon 自己重嵌；
- 生成与写库全在后台，有冷却时间，失败即丢弃。

## 安装

```powershell
pnpm add dsh-auto-memories-doll
```

然后在 profile 的 `package.json` 里把它加进 `dsh.profile.bundles`（bundle 列表不会热加载，需重启）：

```json
"dsh.profile.bundles": ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-web-app", "dsh-auto-memories-doll"]
```

依赖本机的 mnemon：

- `mnemon` CLI（`npm i -g @mnemon-dev/mnemon`），用于写回与兜底召回；
- 一个 OpenAI 兼容的 embedding 端点（默认 LM Studio `http://127.0.0.1:1234/v1`）。

## 配置

覆盖 profile `cordis.patch.yml` 里的 `memory-fusion` 条目即可：

```yaml
- id: memory-fusion
  config:
    recall:
      enabled: true
      threshold: 0.5
      maxItems: 3
      embedding:
        endpoint: http://127.0.0.1:1234/v1
        model: text-embedding-qwen3-embedding-0.6b
      residentDedupe: true
      mnemonFallback: true
    digests:
      enabled: true
      provider: <provider-id>
      model: <model-id>
      cooldownMs: 60000
      boundary:
        ratio: 0.55
        minDropChars: 8000
    classifier:
      enabled: false
```

`digests.provider/model` 不配时写回自动关闭，不会在运行期报错。

### 和 dsh-mnemon 一起用

两者**互补**，但别同时开两套召回：

- dsh-mnemon 负责写（运行时记忆、项目档案、记忆空间、工具与界面）；
- 本项目只保留它没有的写回，`recall.enabled: false`。

**注意嵌入模型必须一致**：本插件的 `embedding.model` 必须和库里向量用的是同一个模型。
不同模型（即使维度相同）的余弦分数不可比。换模型后要重嵌（`mnemon embed --all`）再开召回。

## 兼容性

| 宿主 | 状态 |
|---|---|
| DSH 0.2.2-rc.5 | 已在真机运行（注入、去重、写回均实测） |
| DSH 0.3.0-rc.1 | **未验证**。`agent/pre-step` 契约仍在，但子代理判定用的 `session.snapshotEvents()` 在 0.3.0 源码里已查不到，需换成 0.3.0 的等价来源 |

Node ≥ 22。

## 测试

```powershell
node test.mjs        # 19 项纯离线单测
node e2e.mjs         # 6 个钩子场景（需要 mnemon 库 + embedding 端点）
node e2e-digest.mjs  # 压缩边界 → 生成 → 写回 接线（桩替身）
```

## 许可

MIT