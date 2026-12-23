# 实验记录（v0.16.0）

记录日期：2026-12-15；v0.11.0 更新于 2026-12-17；真实 server 微验证与消息桥更新于 2026-12-18；flat-agent 会话切分、recorded pinning、派生 trace 样本与 error-grid 工具更新于 2026-12-21（Asia/Shanghai）；当前 v0.16.0

## 环境

- Windows + CPython 3.13.9
- 代码：`agentic-kvsim 0.16.0`（当前工作区）
- v0 运行时只依赖 Python 标准库
- 测试依赖：`pytest`（65 项）
- 真实 SGLang server：**已完成本地微验证（2026-12-18）**（LRU token-ID 与
  聊天回放）以及 **本地 4×3 四策略网格（2026-12-21）**（Qwen2.5-0.5B，
  142-request AgentX 派生 workload，均值 0.012319pp、最差 0.081126pp）；
  官方固定模型、长上下文和官方隐藏协议仍未对齐，见
  [docs/13-real-server-calibration.md](13-real-server-calibration.md)
- 本地 GPU：RTX 5060 8GB（sm_120，CUDA 12.8 toolkit）；仅适合短上下文
  微校准，见 `docs/06-hardware-and-calibration.md`

## 1. 自动化测试

命令：

```powershell
python -m pytest -q
```

结果：

```text
30 passed
```

覆盖：

- leaf-only radix 前缀树；
- LRU 叶节点驱逐与前缀保留；
- SLRU 的 probationary/protected 语义；
- priority 的“低优先级先驱逐”；
- TLRU 的 TEL-safe 预算与尾部优先驱逐；
- AgentX main/subagent 展开、timestamps、think_time；
- **每条 trace 的局部 hash id 命名空间隔离**；
- 扩展 JSON 的 trace round-trip；
- session 内到达时间单调性校验；
- 容量扫描的确定性；
- v0.2 新增：变长 radix 节点、匹配时 split、整节点驱逐、短请求前缀命中。
- v0.3 新增：本地 fake HTTP server 上的闭环回放、下一轮历史拼接、录制
  assistant 回复优先、OpenAI/native usage 字段提取。
- v0.4 新增：trace 级哈希切分、逐字节保留原始行、source SHA-256、split
  manifest 与请求/token 统计。
- v0.5 新增：Weka block ID 改用 32-bit `array('I')` 紧凑存储、全量文件
  checksum 下载、全量 LRU/SLRU/priority 容量扫描。
- v0.6 新增：`cache_scope=per_model`（默认）/`global`（ablation）；
  不同 model 的 KV 缓存隔离，full 数据重跑。
- v0.7 新增：AgentX block → Autobench token-ID 导出（唯一首 token 保证
  block 前缀保真）；与官方 HiSim 的 16 请求试点在 page_size=1/64、容量
  8192 tokens 下得到 0.0000pp 误差。

## 2. 合成数据 smoke run

数据：`data/fixtures/synthetic_agentx.jsonl`（3 条手写 Weka 风格 trace，
4 个 conversation、13 个请求）。这些数据只验证管线，不代表竞争表现。

结果文件：`results/smoke_synthetic_capacity_sweep.json`

```text
policy     capacity_blocks   hit_rate  evicted_blocks
lru                      4     0.0000              80
lru                      8     0.0119              75
lru                     16     0.2976              43
lru                     32     0.6548               0
lru                     64     0.6548               0
slru                     4     0.0000              80
slru                     8     0.0357              73
slru                    16     0.4405              31
...
```

用途：确认“局部 block id 跨 trace 不共享”“TLRU 尾部优先”“SLRU 保护重用
前缀”这些机制在端到端管线中可运行。

## 3. AgentX 真实样本 smoke run

### 数据

- 来源：`semianalysisai/cc-traces-weka-062126-256k`（Apache-2.0）
- 本地样本：前 6 条完整 trace（约 4.8 MB），不提交到 Git
- 样本 SHA-256：
  `a25026dcb30fb81a374546de11e6094a101ce9d8e9cb89ff627cc55e1a85f7de`
- 原始数据：393 条 trace、568,864,747 bytes

样本规模：

| 指标 | 值 |
| --- | ---: |
| trace 数 | 6 |
| 请求数 | 658 |
| conversation 数 | 30 |
| prompt tokens | 60,821,888 |
| prompt blocks（64-token） | 950,342 |
| 唯一 blocks | 51,442 |

### 容量扫描

配置：`experiments/configs/agentx_sample.json`。容量单位为 **64-token
KV blocks**。TLRU 参数是未调参的 smoke 值：
`threshold=32768, next_prompt_estimate=2048`。

下面这组是 **block ablation**（v0.1 的默认；一个 block 一个节点），保留
用于衡量节点粒度的影响。

结果文件：`results/agentx_weka_sample_capacity_sweep.json`

| policy | 2048 | 4096 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lru | 0.6079 | 0.8221 | 0.8980 | 0.9367 | 0.9459 |
| slru | 0.0923 | 0.1489 | 0.2287 | 0.3999 | 0.6651 |
| priority | 0.6079 | 0.8221 | 0.8980 | 0.9367 | 0.9459 |
| tlru | 0.4592 | 0.6117 | 0.6995 | 0.7806 | 0.9286 |

整张 4×5 网格耗时约 **14.6 秒**（本机、首次运行，未做性能优化）。SQLite/
缓存预热/其他负载未测，不作为性能承诺。

### Radix 节点模式（v0.2 默认）

配置：`experiments/configs/agentx_sample_radix.json`。与上表相同的 trace、
策略、容量和 TLRU 参数，只把节点粒度换成 SGLang `RadixCache` 风格的
**变长节点 + split + 整叶节点驱逐**。

结果文件：`results/agentx_weka_sample_radix_capacity_sweep.json`

| policy | 2048 | 4096 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lru | 0.3573 | 0.7462 | 0.8912 | 0.9355 | 0.9459 |
| slru | 0.1355 | 0.1892 | 0.2744 | 0.4038 | 0.6248 |
| priority | 0.3573 | 0.7462 | 0.8912 | 0.9355 | 0.9459 |
| tlru | 0.3482 | 0.7285 | 0.8610 | 0.8757 | 0.9310 |

整张 4×5 网格耗时约 **1.8 秒**（同样本、本机、未优化）。因为节点更少，
遍历速度更快；这不是“更准”的证明。

**关键观察**：

- 在 LRU、4096 blocks 下，block 0.8221 vs radix 0.7462，相差 **7.59pp**；
- 在 LRU、2048 blocks 下，block 0.6079 vs radix 0.3573，相差 **25.06pp**；
- 无限容量/32768 blocks 下两者都接近 0.9459，说明差距主要来自**容量压力
  下的驱逐粒度**；
- 这说明“节点粒度”本身就足以决定是否能通过 2pp 验收线。v0.2 把默认切到
  `radix`，但**仍必须用真实 SGLang server 的指标确认哪一种粒度与官方一致**。

### 无限容量基线

`lru`、`capacity_blocks=1,000,000`：

- 命中率：**0.945870**
- 期间没有驱逐；最终占用 51,442 blocks

### 局部 hash 命名空间检查

同一份样本、同一请求顺序：

- 正确按 trace namespace：任意历史 block 复用率 = **0.945870**
- 把局部 hash id 直接跨 trace 混用（错误诊断）：任意历史 block 复用率 =
  **0.98155**

这个差异全部来自**不同 trace 恰好用了相同局部编号**，不是真实复用。
`hash_id_scope: local` 必须被正确实现，否则会把命中率凭空抬高约 3.6pp，
足以把误差验收线冲穿。

重要：AgentX/InferenceX 摘要里报告的 `cachedPct` 约为 0.980。
**目前不能确定该摘要是否已经按 trace 隔离局部 hash id**；这也是
`notes/mentor-questions.md` 中需要确认的问题。仿真器的验收基准应是
真实 SGLang server 的 `cached_tokens` / 命中率，而不是直接拿摘要百分比
当 ground truth。

### 当前能得出的结论

- v0 能处理真实 AgentX 形状、main/subagent 会话、工具间隔和 64-token
  局部 block；
- 局部 hash namespace 是实际误差源，不是理论风险；
- 6 条样本上，prefix-only 无限缓存命中与任意位置复用的结果一致，说明
  这批样本的复用基本是前缀复用；
- `priority` 结果与 `lru` 完全相同，是因为 AgentX 请求没有 `priority`
  字段（全部为 0），**不是** priority 策略无效的证据；
- `slru`/`tlru` 的数值只是 v0 语义下的 smoke 结果，**不能**用于判断真实
  SGLang 中哪个策略更好。

### Trace 级切分（v0.4）

命令与规则见 `README.md` 和 `docs/09-data-split.md`。6 条样本、seed=2027、
holdout≈1/3 的结果：

- train：4 traces、471 requests、40,283,136 input tokens、3,248,693 bytes；
- holdout：2 traces、187 requests、20,538,752 input tokens、1,554,042 bytes；
- holdout trace IDs：
  `002001296e8a8c38ad9d7cc436d691afc602`、
  `0196085d85d2075a50b74cd8795ffbdcea9a`；
- 按 trace 切分，turn 不会跨 train/holdout；两个子集没有重复 ID，原始 JSONL
  行逐字节保留；
- 源文件 SHA-256 已写入 manifest。

全量文件下载与切分（2026-12-17）：

- 下载：568,864,747 bytes，SHA-256
  `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`，
  与 Hugging Face LFS oid 一致；
- 解析统计：**393 traces、68,266 requests、6,891,228,864 input tokens、
  58,728,807 output tokens**，与官方数据说明一致；
- seed=2027、holdout=0.2：train **314 traces / 52,730 requests**，holdout
  **79 traces / 15,536 requests**；
- train 4,531,791,103 bytes；holdout 115,685,644 bytes；两个输出文件逐行数
  分别为 314 / 79；
- 完整 manifest（含 source hash、全部 trace ID、各 split 统计）：
  `results/agentx_weka_full_split_manifest.json`。

全量紧凑加载与仿真（v0.5）：

- block ID 改为 32-bit `array('I')`，避免 1.08 亿个 Python int 的元组开销；
- 全量加载耗时约 **33.7s**，进程 RSS 约 **0.81GB**；
- 读取后为 **68,266 turns、2,090 conversations**；
- radix LRU 在 5 档容量上的单次仿真约 8–14s，RSS 维持约 0.82GB；
- 15 个配置（lru/slru/priority × 5 capacities）整批约 **177s**（包含加载）。

全量 radix 结果（`cache_scope=global`，旧 ablation）：

| capacity blocks | LRU | SLRU | priority |
| ---: | ---: | ---: | ---: |
| 32,768 | 0.5480 | 0.0445 | 0.5480 |
| 65,536 | 0.6561 | 0.0618 | 0.6561 |
| 131,072 | 0.7903 | 0.0942 | 0.7903 |
| 262,144 | 0.9035 | 0.1534 | 0.9035 |
| 524,288 | 0.9443 | 0.2445 | 0.9443 |

结果文件：
`results/agentx_weka_full_radix_capacity_sweep.json`。priority 与 LRU 相同，
仍是因为 AgentX 没有 priority 输入；SLRU 在该全量并发 workload 下显著偏低，
可能与 protected 段被旧前缀占满有关，数值仍需真实 server 验证。TLru 需要 TTFT/next-prompt
目标，本轮不把拍脑袋参数混入全量主表。

### 多模型隔离（v0.6 默认）

AgentX 的简单统计显示：393 条 trace 中有 **186 条包含多个模型**。同一
deployment 中不同模型的 KV 不能共享；v0.6 将 `cache_scope` 默认设为
`per_model`（每个模型各自拥有完整容量），`global` 仅作为消融。

全量 `per_model` 结果：

| capacity blocks | LRU | SLRU | priority |
| ---: | ---: | ---: | ---: |
| 32,768 | 0.6951 | 0.0985 | 0.6951 |
| 65,536 | 0.8051 | 0.1420 | 0.8051 |
| 131,072 | 0.8998 | 0.2547 | 0.8998 |
| 262,144 | 0.9413 | 0.4686 | 0.9413 |
| 524,288 | 0.9567 | 0.6465 | 0.9567 |

以上是 v0.6–v0.8 的整节点驱逐结果。v0.9 改为页面级默认后，仅 LRU 用
当前默认重跑了全量 393 traces（68,266 requests）：

| capacity blocks | LRU (page) |
| ---: | ---: |
| 32,768 | 0.6998 |
| 65,536 | 0.8078 |
| 131,072 | 0.9005 |
| 262,144 | 0.9414 |
| 524,288 | 0.9567 |

证据：`results/agentx_weka_full_radix_per_model_page_lru_capacity_sweep.json`。

在 524,288 blocks 的 per-model cache 下，按模型的 LRU 命中率：

| model | requests | hit rate |
| --- | ---: | ---: |
| claude-fable-5 | 12,176 | 0.9717 |
| claude-haiku-4-5-20251001 | 7,973 | 0.9224 |
| claude-opus-4-6 | 5,450 | 0.9746 |
| claude-opus-4-7 | 6,080 | 0.9763 |
| claude-opus-4-8 | 35,904 | 0.9477 |
| claude-sonnet-4-5 | 107 | 0.9103 |
| claude-sonnet-4-6 | 576 | 0.9665 |

结果文件：
`results/agentx_weka_full_radix_per_model_capacity_sweep.json`。这组比
global 高 1.2–14.9pp，说明模型隔离是重大语义差异。实际验收如果固定单模型，
应明确该模型与 per-model 容量；如果使用当前混合 trace，需要官方确认
per-model 的解释。

## 4. 官方 HiSim 环境打通（2026-12-17）

- 本地条件：WSL2 Ubuntu 已确认可用（Python 3.12、RTX 5060 8GB 可见），
  Docker Desktop 4.70 的 Linux engine 可用；
- 拉取并运行官方 **`lmsysorg/sglang:v1.0.0-xeon`** CPU 镜像；
- 安装 `tools/sglang-simulator[aisimulate]` 后，官方 simulator 的
  Autobench smoke 通过；
- smoke 结果：3 请求 / 12 input tokens / `prefix_cache_reused_ratio=0.25`，
  第 2 个请求的 `before_adder_device_hit_len=3`；
- 该次 server 配置：**page_size=1**、`radix_eviction_policy=lru`、
  Unified Radix Cache、max_total_num_tokens=183,385、context_len=40,960；
- 这证明官方 CPU HiSim 可以作为缓存基线使用，且明确暴露了一个新误差源：
  官方 token/page 粒度与本项目当前的 64-token block 粒度不同；
- 详细命令与 Autobench token-ID 格式见 `docs/11-hisim-runbook.md`。

仍不是“真实模型 server 对照”：HiSim 是缓存/调度参考，不能替代官方固定
模型、tokenizer 和真实 GPU 的最终验收。

### Autobench 对齐试点（v0.7）

为了与官方 HiSim 比较缓存模型，新增 `export-autobench`：

- 从 6-trace 样本中选取 prompt ≤ 8192 tokens 的 16 个请求；
- 展开后总输入 67,840 tokens，max prompt 7,744；346 个唯一 block；
- 每个 block 分配唯一首 token，其余 63 个 token 由确定性 RNG 生成，因此
  page_size=1 时也不能发生非 block 对齐的假前缀匹配；
- 生成 Autobench JSONL（timestamp 每 100ms 一个，output_len=1）。

官方 HiSim 使用服务端 `--max-running-requests 1` 串行化，不使用客户端
`--max-concurrency 1`（后者会与 simulator 等待“预期全部请求”屏障僵持）。
结果：

| 配置 | 自定义仿真 | HiSim | 误差 |
| --- | ---: | ---: | ---: |
| page_size=64，默认容量 | 0.673584906 | 0.673584906 | 0.0000pp |
| page_size=1，默认容量 | 0.673584906 | 0.673584906 | 0.0000pp |
| page_size=64，max_total_tokens=8192 | 0.673584906 | 0.673584906 | 0.0000pp |

官方 page_size=64/1 的默认 `max_total_num_tokens` 分别为 183,360/183,385，
自定义对齐侧使用 183,360；三者都远大于该工作负载的 22,144 个唯一 token。

注意：这是 16 请求、LRU、串行、单一模型的高/低容量试点，不是完整四策略
容量网格；输出 token 只有 1 个且未发现其对命中率的影响。结果见
`results/hisim_agentx_8192_lru_alignment.json`、`results/hisim_agentx_8192_lru_cap8192_alignment.json`
及 `results/hisim_agentx_8192_p64_metrics.json` 等。

### 驱逐策略探针（v1.0.0，2026-12-17）

把试点扩大到 prompt ≤40960 tokens 的 142 个请求（3,550,016 input tokens，
6405 个唯一 block），page_size=64、服务端串行、缓存容量 65536 tokens
（自定义容量 1024 blocks），运行四种官方/自定义策略探针：

> 本节的自定义结果使用 v0.8 及更早的整节点驱逐；v0.9 页面级默认的
> 重新对比见后面的“页面级驱逐默认”小节。

| 方法 | 自定义仿真 | 官方 HiSim v1.0.0 | 误差 |
| --- | ---: | ---: | ---: |
| LRU | 0.863509348 | 0.865240044 | **-0.1731pp** |
| SLRU 默认 (`protected_threshold=2`) | 0.074221637 | 0.866339757 | **-79.21pp** |
| SLRU threshold=1 | 0.863509348 | 0.865240044 | -0.1731pp |

额外观察：

- 官方 v1.0.0 的 SLRU 在 threshold=1 时**恰好等于 LRU**（0.865240044）；
- 官方默认 SLRU 也接近 LRU（差 0.11pp），而自定义 SLRU 因 later-match
  hit_count 被大量提升而出现严重 protected 段污染；
- 关闭 chunked prefill（`--chunked-prefill-size 40960`）后官方 SLRU 为
  0.870522274，仍与自定义 0.074221637 完全不同，故差异不只是 chunk 边界；
- 结论：**v1.0.0 的 hit_count 生命周期与我们的模型不一致**。官方
  `_assert_every_node_hit_once` 测试只验证了“一个请求结束后每个节点
  hit_count=1”；它没有覆盖后续请求如何更新命中计数。当前不能把自定义
  SLRU 当作已校准结果，必须以官方指定版本的行为为准。

证据：`results/hisim_agentx_40960_policy_probe.json` 与
`results/hisim_agentx_40960_{lru,slru,slru_th1,slru_nochunk}_cap65536_metrics.json`。

### 官方 HiSim 后端（v0.8，2026-12-17）

- 新增 `src/agentic_kvsim/hisim.py`、`simulate-hisim` 与 `sweep-hisim`：
  自动从 trace 导出前缀保真的 Autobench token workload，在
  `agentic-kvsim-hisim:v1.0.0` 容器中启动官方 HiSim，解析
  `prefix_cache_reused_ratio` 及 `total_input/total_new_input`。
- 后端在 Docker 前校验 workload 请求数与 `num_prompts` 一致，避免
  expected-request 屏障死锁；仍使用服务端 `--max-running-requests 1`。
- 16 请求 LRU 端到端验证：`cache_hit_rate=0.6735849056603773`，与先前手动
  官方运行及自定义 LRU 完全一致。证据：
  `results/hisim_backend_probe.json`。
- 新增测试覆盖 Docker 命令契约、策略配置文件、workload 数量检查、
  官方 metrics→summary 映射、dry-run 和 CLI 集成；当时 **39 passed**
  （v0.9 页面驱逐后为 41 passed）。
- 官方四策略网格（142 请求、page_size=64、串行；LRU/SLRU/priority 默认，
  TLRU `threshold=4096`, `next_prompt_estimate=512`）：

  | 策略 | 65536 tokens | 131072 tokens | 183360 tokens |
  | --- | ---: | ---: | ---: |
  | LRU | 0.865240044 | 0.884530098 | 0.884530098 |
  | SLRU | 0.866339757 | 0.877895762 | 0.877895762 |
  | priority | 0.865240044 | 0.884530098 | 0.884530098 |
  | TLRU | 0.856316141 | 0.873875498 | 0.873262543 |

  priority 在 AgentX 无优先级字段时等于 LRU。证据：
  `results/hisim_agentx_40960_policy_grid.json` 与
  `results/hisim_agentx_40960_policy_grid_131072_183360.json`。
- 该后端需要本仓库的 Docker runner 与镜像；纯 `pip install` 的自定义
  仿真器仍是可移植的快速路径。

官方后端已具备运行“四策略 × 多容量”官方网格的能力；隐藏验收能否接受
官方 Docker 后端仍取决于 Mentor 对交付/运行环境的确认。SLRU/TLRU 最终
数值必须以锁定版本后的官方后端为准。

### 驱逐粒度观察（2026-12-17）

在 142 请求、page_size=64、串行 LRU 探针中：

| 缓存容量 | 官方 HiSim LRU | 自定义 radix（整节点驱逐） | 自定义 block（页面级） |
| ---: | ---: | ---: | ---: |
| 65,536 | 0.865240044 | 0.863509348 | 0.866303701 |
| 131,072 | 0.884530098 | 0.882619121 | 0.884530098 |

官方在 131,072 容量下与 block 模式完全一致，而 radix 模式因整节点驱逐
多丢了一部分可复用前缀。这说明官方 Unified Radix Cache 的有效驱逐粒度
更接近页面/block。v0.9 据此把自定义 radix 的默认驱逐改为按页进行（见下）。

### 页面级驱逐默认（v0.9，2026-12-17）

- `CacheConfig.eviction_granularity` 新增 `page`（默认）与 `node` 选项；
  默认 `page` 从被选中的叶节点尾部逐块驱逐，保留其可复用前缀；`node`
  保留旧的整叶驱逐 ablation。CLI 已同步到 `simulate`/`sweep`。
- 页面级默认下的自定义对比（同 142 请求、page_size=64、串行、
  `cache_scope=global`，`tlru` 使用 threshold=4096/next=512）：

  | 策略 | 65536 tokens | 131072 tokens | 183360 tokens |
  | --- | ---: | ---: | ---: |
  | LRU | 0.866303701 | 0.884530098 | 0.884530098 |
  | SLRU | 0.175611603 | 0.480538679 | 0.597739278 |
  | priority | 0.866303701 | 0.884530098 | 0.884530098 |
  | TLRU | 0.854891922 | 0.873767329 | 0.874019723 |

  与官方 v1.0.0 相比，LRU/TLRU/priority 已明显更接近；SLRU 仍差
  数十个百分点，不能用于官方四策略误差。证据：
  `results/hisim_agentx_40960_custom_page_policy_grid.json`。
- 新增页面驱逐和 granularity 接线测试；当时测试 **41 passed**（v0.10 为 46）。
- page_size 敏感性：同一 142 请求、65536-token 容量下，官方
  page_size=1 的 LRU 仍为 `0.865240044`，与 page_size=64 完全一致。
  证据：`results/hisim_agentx_40960_page1_lru_65536.json`。这只是
  块对齐合成 workload 的对照，不能替代隐藏评测的 page_size 确认。

### 官方后端资产打包（v0.10，2026-12-17）

- 把容器 runner 与固定 SGLang v1.0.0 Dockerfile 放入
  `src/agentic_kvsim/hisim_assets/`，通过 `package-data`/`MANIFEST.in`
  随 wheel/sdist 分发；
- 新增 `build-hisim-image` CLI 直接构建固定镜像；`simulate-hisim`/
  `sweep-hisim` 支持 `--workdir` 持久工作区；省略时优先使用当前源码
  checkout，否则使用 `~/.agentic-kvsim/hisim`（可用
  `AGENTIC_KVSIM_HISIM_WORKSPACE` 覆盖）；
- 新增资产同步、工作区物化、回退路径、镜像 build 命令和 CLI 测试；
  当时测试 **46 passed**（v0.11 为 48）。
- 已构建 wheel 并在全新 venv 中安装；wheel 包含两个 `hisim_assets` 文件，
  安装后的 console script 能物化 Docker 资产并完成
  `build-hisim-image --dry-run` / `simulate-hisim --dry-run`。证据：
  `results/packaging_verification_v0.10.0.json`。
- 这使官方 HiSim 精度路径不再要求克隆仓库：`pip install` 后只需 Docker
  和 `agentic-kvsim build-hisim-image`；真实 Docker build 仍取决于本机
  Docker/网络。

### Token-ID 回放器（v0.11，2026-12-17）

- 新增 `token_replay.py` 与 CLI `replay-autobench`：直接读取官方 Autobench
  JSONL（`prompt`/`prompt_len`/`output_len`/`timestamp`），向 SGLang 原生
  `/generate` 发送 `input_ids`，按文件顺序串行请求，聚合
  `meta_info.cached_tokens`；
- 输出逐请求 `cached_tokens`、服务端 `prompt_tokens`、延迟和总
  `cached_tokens / prompt_tokens`，可与官方 HiSim 的
  `prefix_cache_reused_ratio` 在同一 token workload 上直接对照；
- 现有聊天回放器现在在 OpenAI-compatible 请求中发送
  `return_cached_tokens_details: true`，以配合 SGLang cache report；
- 新增两个 fake-server 测试；当时测试 **48 passed**。真实 SGLang server
  验证随后在 2026-12-18 完成，见下方 v0.12/真实 server 小节。

### 真实 SGLang server 微验证（2026-12-18）

- 环境：`lmsysorg/sglang:v1.0.0-cu130-runtime` GPU 镜像，镜像 digest
  `lmsysorg/sglang@sha256:3770a68e212566200004d4f526fc1d518762a59f281e83817b8e1220a61ebec0`；
  本地 `Qwen2.5-0.5B-Instruct`；RTX 5060 8GB，driver 610.88；
  `--max-running-requests 1`、`--enable-cache-report`、context 16,384。
- 16 请求、67,840 输入 tokens 的 AgentX Autobench token-ID 工作负载：
  官方 v1.0.0 CPU HiSim 在 page_size=64/1 的默认容量
  （183,360/183,385 tokens）以及 page_size=64、8,192-token 容量下，
  真实 server 在 page_size=64/1、65,536-token 容量以及 page_size=64、
  8,192-token 容量下，均给出 `0.6735849056603773`，三组对照绝对误差
  **0.0000pp**。官方另有 page_size=64、65,536-token 的后端探针也复现了
  该值。8,192 容量低于 22,144 个唯一 token，官方对齐文件记录 15 个
  evicted blocks；这说明 token 级缓存记账与分页/容量控制一致，但本工作
  负载的命中率在该容量下恰好不变，不能当作完整驱逐误差基准。
- 闭环聊天 fixture（2 session、3 请求）：page_size=1 命中
  `65/131`（0.496183），page_size=64 因短 prompt 小于一个页为 `0/131`；
  3 个请求均成功，验证了 session 依赖、服务端 assistant 回复进入下一轮、
  OpenAI usage 的 `cached_tokens` 字段。该 fixture 是短文本，不是 AgentX
  长上下文。
- 结论边界：这是**本地、单模型、LRU、短上下文/合成 token** 微验证，不是
  官方固定模型/隐藏 trace/四策略网格的验收。完整说明与产物见
  [docs/13-real-server-calibration.md](13-real-server-calibration.md)。

### v0.12：AgentX agentic-trace 消息桥（2026-12-18）

- 从 GitHub API 取得公开上游参考：
  - SGLang PR #38812（closed，未合入）实现
    `sglang/test/agentic_trace_utils.py` / `agentic_trace_replay.py`：用只含
    `in/out` 的长度合成消息，主 agent 默认只取 `type="s"`；确定性 filler
    使每轮历史 token 长度跟踪记录值，每 conversation 唯一前缀
    （对应 `--cache-bust first_turn_prefix`）；context 缩水超过 10% 切新
    conversation；每轮可带记录 `output_tokens`；`--recorded-output-len`
    语义。
  - SGLang PR #47050（open，`timed-trace`）：用 hash chunks 展开 token ID，
    保留 exact token counts、到达时间和 hash 前缀；是 hash-faithful 的
    候选官方回放协议。
  - 进一步评论显示 #38812 已被 #49534 取代，#49534 基于 #49443 使用
    InferenceX 自己的 AgentX harness（hash-based）；当前 SGLang AgentX
    基准倾向 InferenceX，但这仍不等于 Track 3.2 官方确认。
- 本项目实现可选 `agentic_bridge.py` / `export-agentic-trace`：
  - 保留任务要求的 `arrival_ts_ms`、`tool_wait_ms`、`session_id`、`model`
    等字段；
  - 新增消息式 trace 的 live replay 支持（无需 cache_keys）；
  - replay 支持 `--recorded-output-len` 逐轮设置 `max_tokens`；
  - 新增 fake tokenizer 测试，当时 **53 passed**。
- 真实 server 小烟雾：一个由合成 Weka 记录生成的 2 turn 消息式 trace 在
  `Qwen2.5-0.5B-Instruct` + SGLang v1.0.0 上 2/2 成功，实际请求输出长度
  4/6，服务端 prompt lengths 93/167（规划 64/128），第二轮 cached 64/260；
  证据 `results/real_server_message_bridge_smoke.json`。
- 该桥按 SGLang recipe 做**长度合成**，不保留原始 hash 块跨轨迹复用；它与
  `export-autobench`/`simulate-hisim` 的 hash-faithful 路径不可混用。隐藏
  Track 3.2 采用哪种协议仍需 Mentor 确认。
- 打包：v0.12.0 wheel 在全新 venv 安装成功，安装后的新模块、CLI 帮助、
  `--recorded-output-len`、HiSim 资产 dry-run 和消息桥 smoke 均通过；
  证据 `results/packaging_verification_v0.12.0.json`，当时测试 **53 passed**。
- 本地开源仓库：`registration/`、`data/raw/`、`data/cache/`、`results/runs/`
  和构建缓存被 `.gitignore` 排除；首个本地提交 `98bd7ff` 包含 108 个文件，
  绝对值结果路径已清洗为 `<REPO_ROOT>`。从该提交重新 clone 到无
  `data/raw` 的干净目录，53 项测试全部通过，证据
  `results/clean_checkout_test_v0.12.0.json`。GitHub/魔搭远端仍需用户本人
  创建和推送。

### v0.13：flat-agent 会话切分与主层 n/s（2026-12-21）

- 根据公开 [AIPerf Weka trace 指南](https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/weka-trace.md)
  中 “Flattened-Agent Detection” 规则，确认 AgentX 主层请求可能交错多个
  未显式标注的 agent；直接按单一 main session 回放会伪造巨大 prompt 跳变。
- 新增 `sessionize.py`，实现该算法的简化子集：
  - hash 列表完整延续、在 tail interval 结束后且同 model → 同链下一轮；
  - 只保留 tail 前缀时，若更长状态之后不再被触碰 → join seam 同链；否则
    记为 spawn 独立链；
  - 无前缀证据（或 timing/prefix 不满足）→ 新链；spawn 链命名
    `<base>::fa:NNN`。
  - worker-group、auxiliary/sidecar 分类和完整 DAG 父子依赖尚未实现。
- Weka loader 与 AgentX 消息桥都已接入；消息桥把主层 `n`（non-streaming）
  和 `s`（streaming）请求都作为 turn（样本主层确实含 16 个 `n` 请求）。
- 6-trace sample：658 请求，显式 session 组 30 个，切分派生 44 个 flat-agent
  session，总 conversation 74 个；与旧显式 session 加载器的 658-turn 指纹序列
  逐项比较一致（通过 `replay_sequence` 保留同到达时间排序）。
- 新增 flat-agent fixture（交错主链、join seam、subagent 内部交错链）及
  消息桥/序列化/顺序回归测试；当时 **56 passed**，版本 **0.13.0**。
- 打包：v0.13.0 wheel 在全新 venv 安装成功，确认含 `sessionize.py`、
  `agentic_bridge.py`、`token_replay.py` 与 HiSim 资产；安装后的
  sessionization smoke、CLI 帮助和 HiSim dry-run 均通过，证据
  `results/packaging_verification_v0.13.0.json`。
- 提交 `d865a2d` 的本地 clone 在不含 `data/raw` 的环境中运行 56 项测试
  全部通过，证据 `results/clean_checkout_test_v0.13.0.json`。
- 仍待 Mentor 确认：官方隐藏 trace 是否含 flat agents、是否要复现 AIPerf
  的完整 worker/auxiliary/DAG 语义。若真实 server 的调度依赖这些关系，
  当前简化会话只足以作为近似。

### v0.14：recorded 固定调度与 active-request pinning（2026-12-21）

- 在 `cache.py` / `radix_cache.py` 增加 block pin/unpin：page 驱逐跳过被 pin
  的尾块，node 驱逐跳过含 pinned block 的整节点，候选在后续解锁后仍可被驱逐。
- `simulate` / `sweep` 增加 `schedule`：默认 `serialized` 保持旧结果；
  `recorded` 按记录到达时间处理请求，并把每个请求的 prompt block 从到达
  一直 pin 到 `arrival + api_time_ms`，之后才释放。CLI 暴露
  `--schedule serialized|recorded`。
- 4-turn、capacity=3 blocks 微 trace：serialized 命中 64 tokens，recorded
  命中 128 tokens；新增 `results/pinning_probe.json` 记录。
- 6-trace sample 上：
  - capacity=2048 blocks 时 recorded 会触发
    `cache is over capacity but every evictable leaf is pinned by an active request`
    ——当前 fixed schedule 缺少 admission/queueing，不能把全部活跃前缀同时
    装入容量；
  - capacity=8192 blocks 时 recorded 与 serialized 命中率均为
    `0.9400184354684945`，说明 pinning 在宽容量下不改变结果。
- 新增 4 个 pinning/调度测试，当前 **60 passed**，版本 **0.14.0**。
- 打包：v0.14.0 wheel 在全新 venv 安装成功，安装后的
  `simulate/sweep --schedule`、pinning smoke 与 HiSim dry-run 均通过，
  证据 `results/packaging_verification_v0.14.0.json`。
- 提交 `97841ff` 的本地 clone 在不含 `data/raw` 的环境中运行 60 项测试
  全部通过，证据 `results/clean_checkout_test_v0.14.0.json`。
- 仍未建模：容量不足时的排队/抢占、动态闭环重排、output-token KV、完整
  请求锁语义和 AIPerf parent/join DAG。recorded 是近似而非官方调度器。
- 2026-12-21 官方 HiSim 适配边界补充（源码检查 v1.0.0）：simulator 的
  `bench_serving.py` 强制 `--backend sglang` 并使用 Autobench token-ID
  路径；`agentic_trace.py` 的 message 数据需要 chat backend。因此直接用
  stock v1.0.0 Simulator 仿真 message 型 agentic-trace 仍需要上游扩展；
  我们当前官方后端继续使用 Autobench conversion。证据
  `results/hisim_v1.0.0_agentic_trace_support.json`（注意是源码检查，
  检查时 Docker daemon 未运行）。

### v0.15：按 session 选取并生成派生 agentic-trace 样本（2026-12-21）

- `export-agentic-trace` 增加可重复的 `--session-prefix`，按会话切分后的
  session id 过滤，便于从公开 AgentX 样本构造派生小集。
- 生成并提交 `data/samples/agentx_agentic_trace_sample.json`：
  - 从 6-trace 公开样本选取 3 个 main/flat session，11 turns；
  - 492,067 bytes，SHA-256
    `f3161fc86050f37534d55375df9ec63680c0678ae9d7498087182bc7d15874e1`；
  - 使用本地 `Qwen2.5-0.5B-Instruct` tokenizer；只包含合成长度匹配 filler 和
    派生 metadata，不含原始 hash 行；样本不是完整 trace 集；
  - 3 个 session 的 prompt tokens 合计 655,040，输出 tokens 6,667，
    最大 prompt 84,800；
  - stock v1.0.0 `AgenticTraceDataset` 会忽略我们新增的 per-turn 字段并使用
    服务端回复和固定输出长度，详见数据 README/sample README。
- 新增 sample 装载 + session filter 测试，当前 **61 passed**，版本 **0.15.0**。
- 新增提交材料工作稿 `submissions/trace-format.md`：归纳源 Weka schema、
  flat-agent session recovery、`replay_sequence`、扩展 cache trace、
  agentic-trace message trace、Autobench token-ID workload、许可证/脱敏与
  待确认问题。
- 打包：v0.15.0 wheel 在全新 venv 安装成功，`--session-prefix` 选项、
  sample 装载 3 conversations/11 turns、schedule 与 HiSim dry-run 均通过，
  证据 `results/packaging_verification_v0.15.0.json`。
- 提交 `e24da22` 的本地 clone 在不含 `data/raw` 的环境中运行 61 项测试
  全部通过，证据 `results/clean_checkout_test_v0.15.0.json`。 
- 仍未完成：用官方固定 tokenizer 生成完整 trace 集、原始数据发布策略、
  message trace 与官方 v1.0.0 Simulator 的直接对接。

### v0.16：官方误差线与合格/优秀判定工具（2026-12-21）

- 新增 `error_grid.py` 和 CLI `error-grid`：
  - 输入 CSV 字段：`policy`, `capacity_tokens`, `simulated_hit_rate`,
    `real_hit_rate`；可选容量块、页大小、来源和备注；
  - 命中率以 [0,1] 分数计，误差以百分点 pp 输出：
    `signed_error_pp=(sim-real)*100`；
  - 计算逐组合绝对误差、均值、最大组合、按策略/容量聚合；
  - `pass`：平均绝对误差 ≤2pp 且最大组合 ≤5pp；
    `excellent`：pass 且平均绝对误差 ≤1pp；
  - 通过 `--require-policies`/`--require-capacities-tokens` 检查完整性；
    `--require-complete` 在缺失组合时报错；
  - 输出 CSV（逐行误差）与 JSON（总体/分组汇总）。
- 新增 4 个测试覆盖阈值、缺失、重复/非法输入及 CLI/CSV 往返；当前
  **65 passed**，版本 **0.16.0**。
- 打包：v0.16.0 wheel 在全新 venv 安装成功，安装后的 `error-grid` 测试
  输出 pass=True/excellent=True，sample 装载与 HiSim dry-run 通过，证据
  `results/packaging_verification_v0.16.0.json`。
- 提交 `8edd29a` 的本地 clone 在不含 `data/raw` 的环境中运行 65 项测试
  全部通过，证据 `results/clean_checkout_test_v0.16.0.json`。
- 2026-12-21 真实 server 四策略×三容量本地网格（142-request AgentX 派生
  workload，`max_prompt<=40960`，page_size64，输出长度1，容量
  65,536/131,072/183,360）：
  - official CPU HiSim 与真实 GPU SGLang v1.0.0 使用相同 token-ID workload、
    容量、页大小、输出长度和策略配置；本地真实 server 使用 Qwen2.5-0.5B，
    因模型 config 上限32,768，用 `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`
    允许 context40960；
  - 12 个组合中 10 个完全一致；183,360 容量下 SLRU 差 0.066704pp、TLRU
    差 0.081126pp，其余（含所有 LRU/priority 组合）0；
  - 均值绝对误差 **0.012319pp**，最差组合 **0.081126pp**；通过 gate
    （≤2pp/≤5pp）并达到 excellent（均值≤1pp）；
  - 证据 `submissions/error-grid.md`、`submissions/error-grid.csv`、
    `submissions/error-grid-summary.json`、
    `results/real_server_agentx_40960_grid_manifest.json`、
    `results/agentx_40960_error_grid_input.csv`，以及12个
    `results/real_server_agentx_40960_<policy>_cap<capacity>.json`。
- 官方 `AgenticTraceDataset` 实测（SGLang v1.0.0 镜像内）：加载提交的
  message sample 得到 3 rows / 11 turns（9/1/1；prompt_len
  63,744/448/640），默认 output_len=220；附带 session/timing/output_tokens
  字段被忽略而非报错。脚本 `scripts/validate_official_agentic_trace.py`，
  证据 `results/agentic_trace_sample_official_load.json`。
- 上游调研补充（2026-12-21）：公开 PR `sgl-project/sglang#38423` 报告
  Simulator 离线多轮 chat/session radix cache 支持，检索时仍为
  open/unmerged，基于 main；其 mocked sampler 用填充 token，PR 描述未明确
  支持 recorded assistant 输出。该能力不在我们 v1.0.0 镜像中，需确认
  Track 3.2 固定版本；证据
  `results/upstream_pr38423_multiturn_simulator_probe.json`。
- 新增 `data/release/agentx_weka_6trace_agentic_trace_qwen.json`：公开六
  trace 样本的完整派生 message release（74 conversations/658 turns，
  41,083,542 bytes，SHA-256
  `53b509337c8b9e94b693b83a72ae94307a25252f3f08343779799aee8c1556bb`），
  官方 v1.0.0 `AgenticTraceDataset` 实际加载为 74 rows/658 turns；使用本地
  Qwen tokenizer，非官方隐藏模型；完整 393-trace 语料未提交，需自行获取
  后按同一命令生成/托管。证据
  `results/agentic_trace_full_release_official_load.json`。
- 该网格是本地模型/上下文覆盖实验，不是官方隐藏模型/协议验收；官方
  model/tokenizer、message-based 路径和 output-token KV 仍待确认。
- 提交材料工作稿补充：`submissions/project-abstract.md`、
  `submissions/results.md`、`submissions/error-grid.md`、
  `submissions/reproduction.md`、`submissions/demo.md` 与
  `submissions/upstream-pr.md`，并在主 README 增加 Submission materials
  索引；另新增 `submissions/assets/` 的架构图与本地误差网格 SVG/PNG。
  上游 PR 尚未提交，仍需用户账号授权与最终定稿。
- 新增 8 页答辩 deck：`submissions/presentation/agentic-kvsim-track3.2-demo.pptx`
  与 PDF；含 embedded speaker notes、架构图、误差网格和限制页，已用
  LibreOffice 渲染逐页检查文字/图像无溢出。
- 新增顶部 `HANDOFF.md`：汇总可交付成果、用户必须完成的 mentor 确认/
  报名审核/公开仓库/官方配置复测/上游 PR，以及 competition definition
  of done 和禁止提交项。
- 真实 server `recorded-assistant` 冒烟：用本地 Qwen 生成两轮 synthetic fixture
  的 assistant 回复，再在全新 server 上以 `--recorded-assistant`/`--recorded-output-len`
  重放；两轮 `recorded_assistant_used=true`，prompt tokens 93/167、cached
  0/64、completion 4/6 与 generation pass 全部一致。新增
  `scripts/record_message_assistants.py`，可直接把真实 chat 回复和 observed
  token 数记录回 trace；HF Qwen chat template 对 recorded fixture 得到
  93/167 prompt tokens，与 server 观测一致。证据
  `results/real_server_recorded_assistant_{generation,replay}.json`、
  `results/chat_prompt_tokenization_probe.json`、
  `results/recorded_assistant_smoke_comparison.json`、
  `data/fixtures/message_recorded_smoke.json`。
  该 fixture 为 synthetic/test-bridge，不是 AgentX 或官方模型。
- 新增 `scripts/run_demo.py` 一键最小 demo（fixture simulation、message
  sample、error-grid recheck；无需 Docker/GPU/tokenizer），实际运行输出
  pass=True/excellent=True；已写入 README/demo/reproduction。
- 公共发布审计：新增 `scripts/audit_public_release.py` 并接入 CI，检查
  tracked 路径与敏感模式；163 个 tracked files 未发现 registration/raw/
  cache/runs/private-key/个人绝对路径等问题。清理 reproduction/release
  README 中硬编码的本地 workspace 路径，改为占位符。
- 干净 checkout 复验（提交 `a4e5932`，含 41MB 派生 release，但无 raw/
  registration）：65 tests 通过，public-release audit 与最小 demo 通过，
  release 文件 41,083,542 bytes、SHA-256 匹配；证据
  `results/clean_checkout_test_v0.16.0_full_release.json`。
- 最终干净 checkout（提交 `847efe7`，含完整 release、recorded-assistant
  fixture、答辩 PPTX/PDF 与录制脚本）：65 tests、public-release audit、
  最小 demo、录制脚本 `--help` 均通过；175 tracked files，无 raw/
  registration/runs。证据 `results/clean_checkout_test_v0.16.0_final.json`。
- 公开交付：GitHub 仓库 <https://github.com/Coiss520/agentic-kvsim> 已推送
  （首轮 CI 通过）；ModelScope 项目页
  <https://modelscope.cn/models/Coiss520/agentic-kvsim> 与数据集页
  <https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace>
  已创建。本地补充 ModelScope 项目/数据集卡片与双链，等待用户 push；
  数据集 release 文件与 README 是否已上传需在魔搭页面核实。
- ModelScope 页面状态：模型页因没有模型权重/结构文件被标记“预发布”；
  本项目是工具库，不伪造权重。数据集页目前只有默认 README，需上传
  `results/runs/modelscope_upload/agentx_weka_6trace_agentic_trace_qwen.zip`
  （27,068,221 bytes，内含 canonical JSON）和数据集 README。已准备 zip
  并校验解压后 JSON SHA-256 与 release 一致。
- 用户已将数据集 zip（27.07MB）上传；数据集页的 README 为 4.77KB，大小与
  模型项目卡一致，怀疑误传了 `model-repo/README.md`，导致“README yaml 缺失
  license/task”提示。已给正确的 `dataset-repo/README.md` 增加 YAML
  front matter（license + tasks），需在数据集页替换。模型页仍为“预发布”
  （缺模型权重/结构），不是 README 问题。
- 2026-12-23 官方 SGLang 直播 3.2 slides（44–49）进一步明确流程：
  HiSim 扩展、第一轮 LRU 逐容量找首个 per-request `cached_tokens` 偏差、
  第二轮四策略、recorded assistant 双侧同 history、整页匹配。
  新增 `simulate-messages`：用 chat template 重建 message history、对完整
  page 做前缀匹配、插入 recorded assistant 产生的完整页，并按请求顺序
  pin 活跃请求页面；新增 `compare-requests` 按 session/turn 对齐并报告
  首个 cached-token 分歧。本地 Qwen recorded fixture 结果
  prompt 93/167、cached 0/64 与真实 server 一致；对比结果 aligned=2，
  prompt_mismatches=0，cached_mismatches=0，first_divergence=none。
  该模块是自研 page-cache 参考实现，**尚非 SGLang HiSim 上游扩展**；
  assistant 模板 span 为 6/8 tokens，server completion 为 4/6，官方
  output-token 语义仍需确认。证据：`results/message_simulator_recorded_smoke.json`、
  `results/message_simulator_replay_comparison.json`、`docs/14-message-simulation.md`。

## 5. 已知模型缺口（必须在 W4–W7 解决或明确放弃）

| 缺口 | 当前 v0 | 对误差的潜在影响 |
| --- | --- | --- |
| 真实 server 对照 | 已完成本地微验证（LRU，Qwen2.5-0.5B，16 请求）及本地 4×3 四策略网格（142 请求、page_size64、容量 65,536/131,072/183,360；均值 0.012319pp、最差 0.081126pp）；官方固定模型和隐藏协议未做 | 本地结果满足 gate，但需在官方固定模型/协议上复测，不能当作官方验收成绩 |
| 四策略语义校准 | 官方后端已实现；page 默认下 LRU/TLRU/priority 接近，SLRU 仍差数十 pp | 必须锁定 SGLang commit/tag；四策略预测使用官方后端 |
| 回放器真实 server 验证 | 已对真实 SGLang v1.0.0 运行 3 请求闭环 fixture，并用消息式 AgentX 桥生成 trace 做 2-turn smoke（输出 4/6，第二轮 cached 64/260） | 官方 AgentX 桥协议（length-synthetic vs timed-trace）和长上下文仍待确认 |
| flat-agent 会话切分 | v0.13 实现 hash-prefix-chain 简化子集；6-trace 样本由 30 个显式组扩为 74 个会话 | 未实现 AIPerf worker-group/auxiliary 与完整 parent/DAG 语义，若官方隐藏依赖这些关系仍会有偏差 |
| 闭环回放 | 按记录到达时间 open-loop | 并发/排队/完成顺序会改变缓存 |
| active request pinning | v0.14 可选 `recorded` 固定调度：prompt block pin 到 `arrival+api_time`；默认仍 serialized | 未建模 admission/queue/preemption；容量装不下活跃前缀时会报错，不能直接用于官方并发网格 |
| 输出 token 入缓存 | 不插入 | 占据缓存容量并影响后续前缀 |
| 多模型 | 已实现 per_model（默认）/ global ablation | 官方是否先按固定模型过滤、以及每模型容量口径仍需确认 |
| partial page | 固定 64-token 块 | 非 64 对齐 prompt 的尾块会有偏差 |
| radix 节点语义 | 变长节点/split；v0.9 默认按页驱逐，node mode 保留为 ablation | 剩余 hit_count、lock/pinning、page_size=1/64 细节仍需真实 server 对齐 |
| 文本/token 桥接 | v0.13 已实现长度合成消息桥（含主层 n/s 与 flat-agent 会话切分）；hash-faithful 的 timed-trace 路径尚未定 | 消息式回放可用，但丢失 hash 跨轨迹前缀；官方隐藏协议未确认 |
| trace 集交付 | v0.15 提交了 3 个真实 AgentX 会话的派生 message sample（Qwen tokenizer）；原始数据仍由获取脚本提供 | 仍是样本；完整 trace 集需要官方固定 tokenizer/model 和分发渠道，且官方 hidden protocol 未确认 |
| 全量加载 | 已用 array('I') 紧凑化；全量 RSS 0.81GB | 仍是全量内存模型，不是严格流式 |
| 全量数据运行 | 已跑 393 traces × 3 policies × 5 capacities（node 历史）及 v0.9 page LRU 5 容量 | 尚未跑 TLRU 全量；模型未与 server 对齐 |
| 性能 | 全量 15 配置约 177s（含加载） | 规模可接受；尚未做更细优化 |

## 6. 下一步（按计划 W1–W4）

1. 等 Mentor/审核确认并锁定 SGLang commit、模型/tokenizer、page size、
   命中率定义和四策略网格；
2. 已完成 v1.0.0 官方 4×3 网格；版本确认后按官方镜像重跑，并补
   page_size=1/64 对照；
3. 分析官方 SLRU hit_count 生命周期并补 page_size=1 对照，判断自定义 SLRU
   能否安全近似；
4. 把 open-loop 请求顺序替换成闭环调度，并加入 active request
   lock/pinning；
5. 本地真实 server 的 LRU `cached_tokens` 对照已完成（2026-12-18）；后续
   在官方固定模型、page size 和四策略网格上重做并保留 run 证据；
6. 处理输出 token、多模型 cache pool、partial page；每项都做误差归因；
7. 将 6-trace smoke 扩展为 trace-level 80/20 切分与全量实验。

**本页所有数字都标注了 v0/未校准状态。正式提交材料中不得把它们写成已经
达到官方验收线。**
