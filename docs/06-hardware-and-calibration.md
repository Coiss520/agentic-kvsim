# 8GB 本地卡与真实 server 校准方案

记录日期：2026-12-15。硬件由本机 `nvidia-smi`/`nvcc` 探测得到。

## 本机事实

| 项 | 值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 |
| 显存 | 8,151 MiB，查询时空闲约 5,660 MiB（Chrome/QQ/Zotero 等占用约 2.2GB） |
| Compute capability | 12.0（Blackwell，sm_120） |
| 驱动 | 610.88 |
| CUDA toolkit | 12.8（nvcc 12.8.93） |
| CUDA UMD | 13.3 |
| 系统 | Windows；原生 Windows 不是 SGLang 的支持路径 |
| WSL | **Ubuntu 已确认可用**：Python 3.12.3、7.6GB RAM、954GB 空闲、RTX 5060 可见 |
| Docker | Docker Desktop 4.70 已启动，Linux engine 可用；DSH 沙箱默认禁止 named pipe，需要一次性授权 |

SGLang 的部署前提按“Linux 或 WSL2”处理。2026-12-17 已在 WSL Ubuntu 中
确认 `nvidia-smi` 可见 RTX 5060；官方
`lmsysorg/sglang:v1.0.0-xeon` CPU 镜像 + `tools/sglang-simulator` 的
Autobench smoke 已通过（详见 [docs/11-hisim-runbook.md](11-hisim-runbook.md)）。
本地 8GB 卡不应当被假设为能运行 AgentX 的 256K 上下文。

## 8GB 能做什么、不能做什么

### 能做

- 缓存逻辑的正确性验证：单个主模型、短上下文、小容量；
- 请求生命周期/usage 返回校验：`prompt_tokens`、`prompt_tokens_details`、
  `cached_tokens`；
- 单个 tiny model 的对齐 smoke：验证“相同前缀第二轮是否命中”；
- 用极短 prompt、四策略、2–3 个容量的微网格检查我们的仿真器语义；
- 离线 CPU 仿真器本身不消耗显存，可以继续跑全量 trace（内存另算）。

### 不能做

- 不应期望 8GB 复现 AgentX 的长上下文（样本中出现 256K 输入块）；
- 不能代表 H20/A100 等官方校准环境下的真实性能/TTFT；
- 不能因为 SGLang 在 sm_120 上出现 JIT/FlashInfer 问题就断定“仿真器
  对齐不了”——这属于环境问题，应改用远程 GPU 或官方镜像；
- 不能把“本地小上下文上的对齐”写成“全量 AgentX 已对齐”。

## 校准阶梯

| 级别 | 目标 | 环境 | 产物 | 当前状态 |
| --- | --- | --- | --- | --- |
| L0 | 离线缓存语义单测 | CPU | 65 项测试 | 已完成 |
| L1 | 起服务，确认 usage/cached_tokens 字段 | 8GB 或远程 | 1 个请求记录 | 已完成（2026-12-18，真实 SGLang v1.0.0） |
| L2 | 同一会话第二轮，验证前缀命中 | 8GB 或远程 | 2 请求记录 + 对比 | 已完成（page_size=1 命中 65/131；page_size=64 短 prompt 为 0） |
| L3 | LRU 小容量驱逐，对比 `cached_tokens` | 8GB 或远程 | 误差表 | 已完成（page_size=64、容量 8,192；与 HiSim 0.0000pp） |
| L4 | 四策略 × 2–3 容量微网格 | 8GB 或远程 | 微网格误差表 | 已完成本地网格（2026-12-21，Qwen2.5，142 请求，4 策略×3 容量；均值 0.012319pp、最差 0.081126pp） |
| L5 | AgentX 短上下文子集 | 更大显存或裁剪后明确标注 | 误差表 | 部分完成（本地 Qwen2.5，142-request AgentX 派生 token-ID 子集，max_prompt≤40960；非官方固定模型/消息文本） |
| L6 | 官方固定模型/容量上的长上下文 | 官方/学校/云 GPU | 最终误差表 | 未做 |

L1–L4 用于证明“缓存算法和指标口径”，L5–L6 才用于证明“AgentX 全量
保真”。不要在汇报中把 L4 的成果写成 L6。

## 环境选项（按优先级）

### 方案 A：官方/学校/云上远程 GPU（首选）

- 适合：L5/L6、最终验收误差表；
- 需要：1 张能跑固定模型的 Linux GPU，显存按官方模型配置；
- 时间：入围后立即申请；先用学校卡或按小时租用完成 L2–L4。
- 证据：GPU 型号、驱动/CUDA、SGLang commit、启动命令、`/metrics`、
  请求/响应记录。

### 方案 B：WSL2 + 本地 RTX 5060 8GB（微校准）

- **当前状态：官方 v1.0.0-xeon CPU HiSim 与 v1.0.0-cu130-runtime GPU 镜像
  均已跑通。2026-12-18 用本地 `Qwen2.5-0.5B-Instruct` 完成 L1–L3：
  page_size=1/64、真实 server 65,536-token 两档（官方默认容量
  183,360/183,385）以及两侧 page_size=64、8,192-token 驱逐档，
  LRU 与官方 HiSim 均 0.0000pp；聊天回放返回 `cached_tokens`。
  2026-12-21 又完成本地 L4 四策略×三容量网格（142 请求、max_prompt≤40960，
  Qwen2.5；结果与官方 CPU HiSim 的均值误差 0.012319pp、最差 0.081126pp）；
  L5 仅本地 token-ID 短上下文子集部分完成，L6 官方固定模型仍需远程/官方环境。**
- Ubuntu 24.04 + CUDA 12.8 生态 + Python 3.11/3.12 + SGLang 固定版本；
- 只跑 tiny model、短上下文、小容量；关闭浏览器/QQ 等占用显存的进程；
- RTX 50 系列是 sm_120，首次安装优先验证 JIT 与 attention backend，
  不要一上来就追求 256K；
- 可能需要在镜像/源码保留具体 commit；不要混用系统 CUDA 与 wheel 的
  CUDA 版本。
- 若正在跑的安装/实验占用 WSL 资源，WorkBuddy 截止前要与用户的其他任务错峰。

### 方案 C：Docker

- Docker Desktop 4.70 已启动，Linux engine 正常；WSL Ubuntu 是集成发行版；
- DSH 的 workspace-write 沙箱禁止 Docker named pipe，需要用户逐次批准
  `danger-full-access` 才能执行 `docker` 客户端命令；
- 优先直接用 WSL；Docker 只在需要隔离镜像时使用，且不要在未确认前拉大镜像。

### 方案 D：SGLang Simulator / Hisim / CPU 路径

- 已从公开 docs/roadmap 确认：**HiSim 对应 SGLang `tools/sglang-simulator`**，
  是零 GPU 的 CPU 调度/KV-cache 仿真器；
- **已跑通** `lmsysorg/sglang:v1.0.0-xeon` CPU 镜像 +
  `tools/sglang-simulator[aisimulate]`；官方 Autobench smoke 的
  `prefix_cache_reused_ratio=0.25`，可作为参考命中的 CPU 基线；
- 仍需 Mentor 确认官方固定 commit/release 以及 AgentX 转换协议（见
  [docs/10-agentx-replay-and-hisim.md](10-agentx-replay-and-hisim.md)）；
- 不作为“已经完成真实 server 对齐”的依据，除非指标本身来自官方认可的
  server/模拟器口径。

### 方案 E：Kaggle 普通 Notebook 的 RTX Pro 6000（待确认）

2026-12-15 的截图显示，GGA 的 Kaggle notebook 曾使用 `RTX Pro 6000`，
但当前两个 session 已 `Cancelled`，且该竞赛 notebook 的 `Internet: off`。
这不是可以直接复用的稳定环境，但可能作为 L2–L5 的临时远程 Linux GPU：

- 不要改动 GGA 竞赛 notebook；另开普通 Kaggle notebook，确认 GPU 型号和
  Internet 开关；
- 需要验证 SGLang 在该 Kaggle 镜像/驱动上的安装与 sm_120 兼容性；
- session 有生命周期，模型和结果要保存到 Kaggle 输出/再下载，不要假设服务
  长期在线；
- 只作为临时校准环境，**不替代**最终官方/学校 GPU 的 L6 验收；
- 如果 GGA 也需要同一张卡，优先保证 GGA 的 3 月 1 日截止，不要互相抢会话。

## 最小记录字段

每次真实 server 校准都写入一个 run 目录（先放 `results/runs/`，不提交大文件）：

```text
run_id:
date:
operator:
server:
  sglang_version_or_commit:
  model:
  tokenizer:
  gpu:
  driver_cuda:
  launch_command:
  page_size:
  total_kv_tokens_or_pages:
  eviction_policy:
  policy_config:
workload:
  trace_or_fixture:
  trace_sha256:
  request_count:
  max_prompt_tokens:
  concurrency:
metrics:
  request_jsonl:
  sglang_metrics_snapshot:
  cache_hit_definition:
analysis:
  simulator_commit:
  grid:
  mean_abs_pp:
  max_abs_pp:
  notes:
```

## 下一步

1. 向官方/Mentor 确认固定的 SGLang commit、模型/tokenizer、AgentX 转换协议
   与四策略容量网格；
2. 在获批远程 GPU 上完成 L4–L6（四策略真实 server、长上下文 AgentX、官方
   固定模型上的最终误差表）；
3. 本地继续用 L1–L3 做回归；不要将本地 0.5B/16K 微验证写成全量 AgentX 对齐；
4. 将真实 server 微验证的启动参数、请求记录和比较结果继续保留在
   [docs/13-real-server-calibration.md](13-real-server-calibration.md)。
