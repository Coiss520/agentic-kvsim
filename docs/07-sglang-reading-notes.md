# W2 阅读笔记：SGLang trace / radix cache / eviction

核对日期：2026-12-17。以下内容来自 SGLang 公开仓库及官方文档，用于确定
后续实现与校准顺序，不是声称已经与真实 server 对齐。

参考入口：

- `python/sglang/benchmark/datasets/agentic_trace.py`
- `python/sglang/benchmark/server_traffic.py`
- `python/sglang/srt/mem_cache/radix_cache.py`
- `python/sglang/srt/mem_cache/evict_policy.py`
- `docs/docs/advanced_features/radix_eviction_policy.mdx`
- `tools/sglang-simulator/README.md`

## 1. AgenticTraceDataset 与多轮 replay

当前 loader 接受的 trace 形状：

```json
{
  "metadata": {...},
  "conversations": [
    [
      {"messages": [...], "prompt_tokens": 73821},
      {"messages": [...], "prompt_tokens": 74894}
    ]
  ]
}
```

要点：

- 每个 turn 的 `messages` 只放该轮**新增的非 assistant 消息**；
  本轮 prompt 的完整历史由多轮 replay 客户端累积；
- `prompt_tokens` 在当前实现中只是信息字段，多轮 replay 的命中长度由
  server 返回的实际 usage 决定；
- 没有给 `sharegpt_output_len` 时，默认输出长度是 220；
- `server_traffic` 将“round 列表”识别为 multi-turn，只支持 chat backend；
- 闭环逻辑是：发送本轮新增消息 → 收 server 回复 → 把
  `{"role": "assistant", ...}` 加回历史 → 再发下一轮；
- 因此验收要求“用记录的 assistant 回复作为历史”不是可选项：否则仿真器和
  server 看到的后续 prompt token 不同，命中率必然漂移；
- 当前 loader 不读取 arrival timestamp、工具调用间隔、session id、priority；
  这些需要作为向后兼容的扩展字段由我们的回放层消费。

对 v0 的直接结论：

- 现有 `metadata` + `conversations` 顶层形状要保留；
- 纯 AgentX hash 行没有文本，必须有 token/text bridge 才能走 chat replay；
- 我们的 `cache_keys` 目前是离线仿真字段，不能假装成 bench_serving 已能
  直接消费的 messages；
- 闭环回放不能简单按 trace 的 `t` 排序后全部立即发；必须按
  session/request 完成事件推进。

## 2. RadixCache 的真实结构

关键事实来自 `radix_cache.py` 的 `TreeNode` / `RadixCache`：

- 节点 key 是**变长**的 `RadixKey`（token 序列按 page 对齐），不是固定
  64-token block；
- 同一前缀路径由 child key 的第一个 page 索引；匹配时比较 child key，
  命中但不完全相同时调用 `_split_node`；
- `match_prefix` 会更新被访问节点的 `last_access_time`；
- `insert` 会在已有路径上继续走，剩余部分创建新节点；节点记录
  `hit_count`、`priority`、`creation_time`、`last_access_time`；
- 节点的 `priority` 在路径更新时取 `max`；初始优先级的默认值是 `0`；
- `lock_ref` 用于保护活跃/被引用节点；被锁节点不可驱逐；
- 驱逐只考虑 `evictable_leaves`：KV 存在、未被锁、且没有仍持有 KV 的
  child；根永远不可驱逐；
- `evict()` 先把叶子按 policy score 放入 heap，逐个删除直到释放足够
  token；删除一个叶子后，父节点可能变成新叶子并重新入堆；
- policy 只提供 score，不决定释放多少；即使被策略“保护”的节点，在空间
  不足时也可能最终被驱逐。

**对 v0 的最大偏差**：v0 是一 block 一节点、按 block 粒度驱逐。真实
RadixCache 节点可以包含多个 page，匹配时 split，驱逐整个 leaf node。
如果官方验收使用真实 RadixCache 的节点粒度，这会是系统性误差，必须在
W4–W6 前通过 Mentor 确认并修正。不能把“block 级 LRU 命中率接近”直接
当成“与 server 对齐”。

## 3. 四种策略的 score

公开 `evict_policy.py` 及策略文档给出的形式：

| 策略 | score（越低越先驱逐） | 备注 |
| --- | --- | --- |
| `lru` | `last_access_time` | 默认策略 |
| `slru` | `(hit_count >= protected_threshold, last_access_time)` | probationary 先于 protected；默认 threshold=2 |
| `priority` | `(request_priority, last_access_time)` | 节点在同一前缀上取请求 priority 的 max |
| `tlru` | `(-1 if tel_safe else 0, last_access_time)` | 参数为 token 数；需要 `threshold > next_prompt_estimate` |

`slru` 的 `hit_count`：

- 代码中匹配路径与插入路径都会影响 hit_count；新节点在 insert 路径中
  可能从 0 增加到 1；主要看节点的 `hit_count` 与 `protected_threshold`；
- 不要把“新节点第一次插入”与“被后续请求命中”混为一谈；
- 这个细节会直接影响 `protected_threshold=2` 时何时进入 protected 段，
  实现时必须和 server 版本一致。

`tlru` 的细节：

- `threshold`、`next_prompt_estimate` 都是 **token 数**，不是 block 数；
- 判断使用 `_tlru_cached_prefix_len - len(node.key) >=
  max(_tlru_history_len + next_prompt_estimate - threshold, 0)`；
- `_tlru_history_len` 是分支历史高水位，**不会因为裁剪尾部而缩小**；
- `cached_prefix_len` 是从 root 到当前节点的已缓存长度；
- TEL-safe 的尾部节点先被驱逐；之后按普通 LRU；
- 官方文档建议用真实的 TTFT 目标换算 threshold，再取 trace 的经验
  next_prompt_estimate；直接用拍脑袋参数不能用于最终验收。

## 4. v0 与目标的差距

| 项目 | v0 | SGLang / 验收要求 | 风险 |
| --- | --- | --- | --- |
| 节点粒度 | 一 64-token block 一节点 | 变长 RadixKey + split + leaf evict | 高；影响所有容量档 |
| 命中计数 | 单节点匹配更新 | 精确的 insert/split/hit 生命周期 | 中 |
| 锁与在途请求 | 无 | `lock_ref`，活跃 KV 不可驱逐 | 高，容量紧张时 |
| 多轮顺序 | 按记录到达时间 open-loop | 完成后再发下一轮的闭环 | 高 |
| assistant 历史 | 没有文本/未使用 | 记录回复或输出 token，保证同 token | 高 |
| 输出 token | 不插入 | 实际生成 token 进入 radix cache | 中高 |
| 多模型 | 单一 cache pool | per-model 或过滤固定模型 | 中 |
| 页面/尾块 | 统一 64 token | page_size、partial page 处理 | 中 |
| 指标 | 自己算 hit blocks | `cached_tokens` / `sglang:cache_hit_rate` | 高 |

## 5. 建议的实现顺序

1. **先问清官方粒度**：验收用真实 RadixCache node 粒度，还是 HiSim 的
   固定 page 粒度？这决定是否必须重写缓存核心。
2. **保留当前 block 模式**作为诊断/快速验证；新增一个可切换的
   变长节点模式，不要偷偷替换旧结果。
3. 实现 `lock/unlock` 和显式请求生命周期，再做容量网格。
4. 接入真实 server 的 `cached_tokens` 与指标抓取，统一 hit 定义。
5. 最后加 output/token bridge、多模型、partial page 等误差项；每加一项
   都跑一次回归，保存前后误差。

## 6. 仍需 Mentor 确认的问题

见 `notes/mentor-questions.md` 的 P0；最关键的是：

1. HiSim 具体仓库/commit；
2. 固定模型、tokenizer、page size；
3. 命中率定义和是否含输出 token；
4. 局部 hash id 的评测口径；
5. 四策略 × 容量的精确网格与参数；
6. 验收的 cache node 粒度。

## 7. v0.2 更新（2026-12-17）

- 已新增 `src/agentic_kvsim/radix_cache.py`：变长节点、匹配时 split、
  整叶节点驱逐；
- `radix` 成为默认模式，`block` 保留为 ablation；
- 30 项测试通过；
- 6 条 AgentX 样本、LRU、4096 blocks：radix 0.7462 vs block 0.8221，
  节点粒度差异 7.59pp；
- 仍未与真实 SGLang server 对齐；下一步是 locks/pinning、闭环与 server
  calibration。
