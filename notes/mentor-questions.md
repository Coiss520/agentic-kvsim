# 需要 Mentor/主办方书面确认的问题

按优先级排序。前 5 个会直接改变仿真器语义，必须在 W3 前确认；其余可在
W4–W5 确认。不要在没有答复时自行硬编码。

## 2026-12-21 补充：本地真实 server 4×3 网格已完成

本机（RTX 5060 8GB）用 Qwen2.5-0.5B + SGLang v1.0.0 真实 GPU server，与
官方 v1.0.0 CPU HiSim 在同一个 142-request AgentX 派生 Autobench workload
（max_prompt≤40960、page_size64、输出长度1、容量 65,536/131,072/183,360、
四策略）上比较：12 个组合中 10 个完全一致；183,360 容量下 SLRU 差
0.066704pp、TLRU 差 0.081126pp；平均绝对误差 0.012319pp、最差
0.081126pp（达到 pass/excellent gate）。

本地模型 config 上限为 32,768，实验通过
`SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` 允许 context 40960；这不是
官方隐藏模型验收。请确认：官方固定 model/tokenizer、context、page_size、
容量网格和 SGLang commit；以及是否接受/需要我们在这个本地网格基础上按
官方配置复测。

## 2026-12-21 补充：上游多轮 chat Simulator PR 与目标版本

公开 PR [sgl-project/sglang#38423](https://github.com/sgl-project/sglang/pull/38423)
（ykdcai）标题为 “Support simulating multi-turn conversations and session
radix cache”。截至 2026-12-21 检索时状态为 **open、未合并**，基于 main，
报告支持离线多轮 chat 仿真、`--simulator-mode=offline`、
`--backend=sglang-oai-chat`、`--session-per-conversation` 与 session radix
cache。PR 描述中的 mocked sampler 会发出可承受 re-tokenization 的 filler
token；没有明确声称支持记录的 assistant 输出 token；其实验使用
generated-shared-prefix 32×10-turn workload。

请确认：

1. Track 3.2 的验收固定 SGLang 版本/commit 是 v1.0.0，还是 main / 含
   PR #38423 的版本？我们的 v1.0.0 镜像没有该多轮 chat 仿真能力。
2. 如果目标是更新版本，是否希望我们以该 PR 为基础扩展 AgentX/recorded
   assistant 支持，而不是另起实现？
3. 验收是否要求 recorded assistant 输出 token 的 KV；若是，PR 当前的
   mocked sampler 是否足够，还是需要 trace 扩展？

证据：`results/upstream_pr38423_multiturn_simulator_probe.json`。

## 2026-12-21 补充：官方 v1.0.0 Simulator 与 agentic-trace 的适配边界

源码检查（SGLang v1.0.0）显示：

- `benchmark/simulator/bench_serving.py` 强制 `--backend sglang`，注册/示例使用
  token-ID 的 `autobench` 数据集；
- `python/sglang/benchmark/datasets/agentic_trace.py` 接受 message deltas，
  docstring 明确 `--backend sglang-oai-chat`，并把服务端真实 assistant 回复
  加入下一轮历史；
- 因此 v1.0.0 的 stock Simulator serving adapter 的明确文档路径是 token-ID
  路径；直接把 message 型 agentic-trace 放进这个 adapter 不是现有文档路径。

请确认：官方验收是要求把 HiSim 扩展到能直接仿真 agentic-trace messages，
还是接受我们当前把 trace 转换为 token-ID Autobench 后交给 HiSim 的方式？
如果必须支持消息，是否希望我们向 SGLang Simulator 提 PR/扩展，且固定
model/tokenizer 是什么？

## 2026-12-21 更新：flat-agent 会话切分

公开 [AIPerf Weka trace 指南](https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/weka-trace.md)
的 “Flattened-Agent Detection” 说明：许多 AgentX 捕获把并行 agent 作为
平铺的顶层请求交错记录，没有 `type: "subagent"`。我们已实现 hash-prefix
chain / join-seam / spawn 的简化子集（`<trace>::fa:NNN`），并将主层 `n`
与 `s` 请求都视为 turn；6-trace sample 从 30 个显式 session 组切分出 74 个
会话。

请确认：

1. 隐藏 trace 是否包含这类 flat agents，是否要使用 AIPerf 的会话切分口径？
2. 是否要复现 AIPerf 的 worker-group、auxiliary/reduction 分类，以及真实
   parent/SPAWN/JOIN DAG 依赖（影响闭环等待与并发）？
3. 如果不使用 AIPerf，而使用 `bench_serving` agentic-trace 消息，flat agents
   是否仍应各自成为独立 conversation？

我们当前只做了简化会话切分，保留原请求顺序；未实现完整 AIPerf 语义。

## 2026-12-17 更新：新的最高优先级问题

我们已从公开代码确认了两条重要线索：

- SGLang roadmap 把 `tools/sglang-simulator` 称为 **HiSim**；它是零 GPU 的
  CPU 仿真器，复用 SGLang 的真实 scheduler 和 KV cache。
- SGLang PR #38812 新增了
  `python/sglang/test/agentic_trace_utils.py` 和
  `agentic_trace_replay.py`：它用 `in/out` token 数合成长度匹配的对话，
  不使用 `hash_ids`；每条 conversation 的合成文本唯一，以模拟
  `--cache-bust first_turn_prefix`；replay 时服务端生成的 assistant 回复
  进入下一轮历史，并通过 `return_cached_tokens_details` 取缓存命中。

2026-12-18 补充（来自 GitHub API 公开源码）：PR #38812 当前是
**closed、未合入**；模块只在 PR head 中。其 `agentic_trace_utils.py` 的
具体语义是：只取主 agent 的 `type="s"` 请求（subagent 需显式开启）；每轮
`new_tokens = max(in_k - (in_{k-1}+out_{k-1}), 32)`；prompt 相比 replay
长度缩水超过 10% 就切成新的 conversation；每轮用 tokenizer 生成确定性
filler，filler key 包含 trace id/segment/turn，因此每条 conversation 前缀
唯一；保留每轮 `output_tokens`；replay 代码以
`sum(cached_tokens)/sum(server-reported prompt_tokens)` 计算 cache_report。
PR #47050（`timed-trace`）当前是 **open、未合入**，它保留 hash chunks 与
精确 token 长度/到达时间。两者都还没在 v1.0.0 镜像中。
2026-12-18 进一步的 PR 评论显示：#38812 已被 #49534 取代；#49534 基于
#49443，使用 InferenceX 自己的 AgentX harness，而不是消息式 filler 桥。
请确认隐藏评测采用哪一个、由哪一版代码产生真实命中率。

这会产生和我们现在 v0.6 raw-hash 仿真不同的命中率曲线。请首先确认：

**Q-A（P0）官方隐藏评测的 AgentX → agentic-trace 转换协议是哪一种？**

1. 使用原始 `hash_ids` 的真实前缀结构（类似 AIPerf 的 Weka loader）；
2. 使用 SGLang PR #38812 的 length-synthetic 转换（只保留每轮 token 数、
   会话内前缀增长，跨 conversation 唯一）？

官方是否把该 PR 作为参考实现？隐藏 trace 的文件/格式在哪里可以取得？

另见 2026-12-17 新发现的 SGLang PR #47050（`timed-trace`）：它把 AgentX
的 `hash_ids` 按 hash 展开为 token IDs，并保留精确 `input_length` 与到达
时间戳；这正是我们当前 `export-autobench` 的 hash-faithful 路径。请确认
隐藏评测是否采用这种 token-exact 回放，还是 #38812 的 length-synthetic。

**Q-B（P0）HiSim 是否就是 `tools/sglang-simulator`？固定哪个 SGLang commit /
release？** 我们已准备好 v1.0.0 的 CPU HiSim 环境（`lmsysorg/sglang:v1.0.0-xeon`）；
如果官方使用 main 或另一个 commit，需要切换。

**Q-C（P0）真实命中率的唯一定义是什么？** 是否就是每个请求的
`cached_tokens / prompt_tokens` 全量加权？是否把输出 token 的 KV、服务端
生成的 assistant 历史都计入？`sglang:cache_hit_rate` gauge 只是 Prefill
batch 级，不应作为全量口径，请确认。

**Q-D（P0）SLRU/TLRU 应以哪个 SGLang 版本的节点 hit_count 语义为准？**
我们在 `lmsysorg/sglang:v1.0.0-xeon` 官方 HiSim 上发现：
142 请求、65536-token 容量、串行、page_size=64 时，
官方 LRU `prefix_cache_reused_ratio=0.865240`；
官方 SLRU 默认（protected_threshold=2）为 `0.866340`，接近 LRU；
官方 SLRU threshold=1 恰好等于 LRU；关闭 chunked prefill 后默认 SLRU
仍为 `0.870522`。我们自定义 SLRU 在旧的整节点驱逐下为 `0.074222`；
v0.9 页面级驱逐下为 `0.175612`，仍远低于官方。LRU/TLRU/priority 在页面
默认下已接近官方（LRU 65,536 为 `0.866304` vs 官方 `0.865240`）。
请确认隐藏验收固定的 SGLang commit/release，以及应以 `v1.0.0` 的实际行为
还是 main 的后续修复行为为准；四策略是否应直接使用官方 HiSim 计算？
我们已实现 `simulate-hisim`/`sweep-hisim` 直接调用官方 HiSim 的后端，待版本
确认后重跑。我们已用 v1.0.0 跑完 142 请求的四策略×3 容量网格，但该版本
与隐藏验收版本是否一致仍需确认。

2026-12-18 补充源码核对：官方 v1.0.0 的 Python `SLRUStrategy` 与
Rust `SlruStrategy` 排序键均为 `(hit_count >= protected_threshold, last_access)`；
Rust 树节点创建时 `hit_count=0`，插入/匹配路径会递增，官方
`test_tree_core_inspection.py` 的脚本化检查期望两次 insert 后 prefix=2、
decode=1。仅把自定义新节点初始 `hit_count` 从 1 改为 0 的实验仍为
0.190286（142 请求、65536 容量、threshold=2），远低于官方 0.866340，
因此差异更可能在 UnifiedRadixCache 的页面驱逐与命中计数细节；仍请
确认隐藏验收固定的版本。

## P0：会直接改变验收结果

1. **“HiSim”指哪个版本/仓库？**
   2026-12-17 查到 SGLang roadmap 和文档把 `tools/sglang-simulator` 称为
   HiSim；请确认这就是官方验收基础，并给出固定 commit/release。若不是，
   请指出 Tair/Hisim 或其他仓库的准确版本。

2. **隐藏评测的固定模型、tokenizer 与上下文长度是什么？**
   验收要求“模型、缓存配额、负载都相同”。请确认是哪一个模型/tokenizer，
   以及 AgentX 的 64-token 块如何映射到该 tokenizer 下真实 server 看到的
   token 序列。

3. **命中率口径是什么？**
   是每个请求的 `cached_tokens / prompt_tokens` 按 token 加权，还是
   `sglang:cache_hit_rate` 的某个统计值？是否包含输出 token 的 KV？是否包含
   多轮里服务端返回的历史 assistant token？是否只统计 prefix cache？

4. **AgentX 的 `hash_id_scope: local` 在评测里如何处理？**
   官方摘要里的 `cachedPct≈0.980` 是否按 trace 隔离局部 hash id 后计算？
   我们在 6 条样本上看到：正确隔离时任意历史块复用率 0.9459；直接跨 trace
   混用会虚增到 0.98155。请确认评测/基线使用的口径。

5. **四策略 × 容量的具体网格？**
   - 容量单位：tokens 还是 64-token pages？具体档位？
   - `lru/slru/tlru/priority` 是否严格对应 SGLang
     `--radix-eviction-policy`？
   - `slru.protected_threshold`、`tlru.threshold`、
     `tlru.next_prompt_estimate` 取什么值？是否每个策略/容量单独调参？
   - `priority` 的请求优先级来源是什么？隐藏 trace 会带 `priority` 字段吗？

6. **驱逐粒度是 radix node 还是 page/block？**
   SGLang `RadixCache._insert_helper` 新建节点持有剩余的变长 key，匹配时还会
   split。验收仿真器的命中率是按这套真实 radix node 的 leaf/split 粒度，还是
   按 HiSim 的固定 page/block 粒度？如果是前者，请确认 page size 与 split
   规则，我们需要把 v0 的“一 block 一节点”参考模型升级为变长节点模型。

## P1：数据与格式

7. **AgentX 没有文本，bench_serving 的 agentic-trace 怎么跑？**（见顶部
   Q-A：公开代码里至少存在 hash-faithful 与 length-synthetic 两种协议。）
   是允许新增 `token_ids`/`cache_keys` 字段并改 loader，还是要求合成
   messages？如果合成，如何保证 tokenizer 后与给定 block hash/token 数
   完全一致？我们的一个候选方案是按 block id 生成确定性的 64-token
   `input_ids`（只保留前缀相等关系，不依赖词表语义），直接用 `input_ids`
   入口压测；这条路是否被官方接受，还是必须走真实的聊天文本？

8. **输出 token 的 KV 如何记入 trace？**
   隐藏 trace 是否包含 assistant 回复、输出 token block hash 或生成 token
   ids？如果没有，仿真器应使用什么确定性规则？

9. **多模型 trace 如何处理？**
   AgentX 同一 trace 可能出现多个模型。验收是固定单模型后过滤 trace，还是
   需要 per-model cache pool？如果是后者，每个模型是否各自拥有完整容量？

10. **闭环回放与并发调度。**
   完成上一轮后再发下一轮时，工具等待按 `think_time` 还是 trace 时间差？
   多 session 的排队/并发上限是多少？是否以真实 server 的完成时间为虚拟
    时钟推进依据？请求在 server 内的排队是否也由仿真器模拟？是否与 SGLang
    PR #38812 的 replay driver 一样，把服务端生成的 assistant 回复作为下一
    轮历史，并支持“记录的 assistant 回复”用于对账？另外，活跃请求的
   匹配 prefix 是否在生成期间全程加锁、容量不足时是排队还是抢占？我们
   的 `--schedule recorded` 仅按 `arrival + api_time` 固定 pin prompt block，
   没有模拟这个 admission 策略，请确认是否需要。

11. **提交格式与扩展字段。**
    官方提交是否接受在现有 `agentic-trace` 上**新增**字段？是否需要同时
    提交我们扩展后的 loader 作为 patch？是否要求 benchmark 的某个固定命令
    能直接加载我们的 trace？

## P2：资源与流程

12. **入围后的单卡 GPU/Token 资源如何申请？** 我们本地已有 WSL2 Ubuntu +
    RTX 5060 8GB（sm_120），可运行小模型短上下文微校准和 CPU HiSim；但
    AgentX 的 256K 上下文无法本地复现。需要至少多大的远程 GPU、如何申请、
    是否支持 SGLang 长上下文校准？
13. **两次进度检查的日期、形式和交付要求？** 是否只需 repo/日志，还是要
    演示/报告？
14. **开题时是否指定固定基线模型、缓存容量与评测脚本？** 我们可以提前
    在自己的环境对齐流程，但需要知道哪些配置应冻结。
15. **独立仓库与 PR 的关系。** 3.2 要求独立仓库且可 pip install；如果
    HiSim 集成需要改上游，是允许 fork 还是必须插件式扩展？

16. **魔搭公开仓库形式。** 本项目是工具/仿真器仓库，不发布训练模型权重；
    ModelScope 的模型仓库因缺少权重/模型结构文件被标记为“预发布”。对于
    3.2 的公开魔搭仓库要求，是否接受这种预发布模型页 + 公开数据集页，还是
    必须使用正式发布的创空间/数据集/模型仓库？如果必须使用创空间，是否
    要求提供可运行 demo？

## 建议的一次性邮件/飞书消息结构

```text
老师好，我是已经提交报名、正在等待审核的 3.2 单人参赛者[姓名]。目前已完成
v0 trace/仿真骨架，本地只有 RTX 5060 8GB，正在准备真实 SGLang 对齐和
算力申请。开题前想确认 5 个会直接影响验收口径的问题：
1) HiSim 对应哪个仓库/commit；2) 固定模型与 tokenizer；3) 命中率统计
是否含输出 token；4) AgentX 局部 hash id 的评测口径；5) 四策略 × 容量
的具体网格和参数；另外想确认 8GB 本地卡无法覆盖长上下文时，应优先申请
哪种远程 GPU。问题清单与我们的 v0 结果已整理在项目仓库：
[GitHub URL]。如果方便，我可以在本周答疑前发一份 1 页说明。
```
