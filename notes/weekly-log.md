# Weekly log

## 2026-12-21

- **flat-agent 会话切分**：阅读公开 AIPerf Weka 指南，确认 AgentX 主层会
  交错多个未显式标注的 agent。新增 `sessionize.py`，实现 hash-prefix
  chain / join-seam / spawn 的简化子集，并接入 Weka loader 和消息桥；
  主层 `n` 与 `s` 请求都纳入消息桥。6-trace sample 从 30 个显式 session
  组切分到 74 个会话（派生 44 个 flat-agent session）。
- 新增 `replay_sequence`，保留会话切分前的同到达时间全局排序；与旧加载器
  逐项比较 658 个请求指纹序列一致。新增 flat-agent fixture、loader/消息桥/
  序列化回归测试；当时 **56 passed**，版本 **0.13.0**。CLI 用真实 Qwen
  tokenizer 转换 fixture 得到 6 conversations / 10 turns。
- **v0.13.0 打包验证**：wheel 在全新 venv 安装成功，含 `sessionize.py`
  等新模块与 HiSim 资产；安装后的 sessionization smoke、CLI 与 Hisim
  dry-run 通过，证据 `results/packaging_verification_v0.13.0.json`。
- 本地提交 `d865a2d` 的 clone 在无 `data/raw` 环境中 56 项测试通过，
  证据 `results/clean_checkout_test_v0.13.0.json`。
- **v0.14 active-request pinning**：`cache.py` / `radix_cache.py` 增加
  block pin/unpin，模拟器与 CLI 增加 `--schedule serialized|recorded`；
  recorded 按记录到达和 `api_time` pin prompt block。微 trace 命中由
  64 提升到 128 tokens；6-trace sample 在 capacity=2048 blocks 时会因
  活跃 pin 超过容量而报错，capacity=8192 时与 serialized 命中率相同。
  新增 4 测试，当前 **60 passed**，版本 **0.14.0**；证据
  `results/pinning_probe.json`。尚未实现 admission/queue/preemption。
- **v0.14.0 打包验证**：wheel 在全新 venv 安装成功，安装后 schedule
  smoke 64→128 tokens、CLI 与 Hisim dry-run 通过，证据
  `results/packaging_verification_v0.14.0.json`。
- 本地提交 `97841ff` 的 clone 在无 `data/raw` 环境中 60 项测试通过，
  证据 `results/clean_checkout_test_v0.14.0.json`。
- **官方 HiSim 适配边界核对**：检视 SGLang v1.0.0 源码，确认
  `benchmark/simulator/bench_serving.py` 强制 `--backend sglang` 并使用
  Autobench token-ID 路径；`agentic_trace.py` 的 message 数据需要
  `--backend sglang-oai-chat`。因此当前官方后端采用 Autobench 是有依据的
  工程选择，但直接把 message agentic-trace 交给 stock v1.0.0 Simulator
  仍需上游扩展；证据 `results/hisim_v1.0.0_agentic_trace_support.json`、
  docs/10 §9、notes/mentor-questions。
- **v0.15 派生 AgentX 样本**：消息桥新增可重复的 `--session-prefix`；从
  公开六 trace 样本选取 3 个 session（11 turns）生成
  `data/samples/agentx_agentic_trace_sample.json`（492,067 bytes，Qwen2.5
  tokenizer），记录 provenance/license/生成命令；无原始 hash 行。新增
  sample 装载测试，当前 **61 passed**，版本 **0.15.0**；仅样本，完整集
  仍需官方 tokenizer 和分发渠道。
- 新增提交材料工作稿 `submissions/trace-format.md`（源 schema、会话恢复、
  replay_sequence、扩展 trace、agentic-trace、Autobench、许可证与未决问题），
  并在 submissions/README 与主 README 中链接。
- **v0.15.0 打包验证**：wheel 在全新 venv 安装成功，安装后的
  `--session-prefix`、sample 装载（3 conversations/11 turns）、schedule
  与 Hisim dry-run 通过，证据
  `results/packaging_verification_v0.15.0.json`。
- 本地提交 `e24da22` 的 clone 在无 `data/raw` 环境中 61 项测试通过，
  证据 `results/clean_checkout_test_v0.15.0.json`。
- **v0.16 error-grid 工具**：新增 `error-grid` CLI，读取
  policy/capacity/simulated_hit_rate/real_hit_rate CSV，输出逐组合 pp 误差、
  平均/最大误差、按策略/容量聚合以及 pass（均值≤2pp、最大≤5pp）/
  excellent（均值≤1pp）判定；支持 required-completeness 检查。新增 4 测试，
  当前 **65 passed**，版本 **0.16.0**。真实四策略 server 网格仍需官方数据。
- **v0.16.0 打包验证**：wheel 在全新 venv 安装成功，安装后的 error-grid
  smoke、sample 装载与 Hisim dry-run 通过，证据
  `results/packaging_verification_v0.16.0.json`。
- 本地提交 `8edd29a` 的 clone 在无 `data/raw` 环境中 65 项测试通过，
  证据 `results/clean_checkout_test_v0.16.0.json`。
- **真实 server 本地 4×3 网格**：在 RTX 5060 + Qwen2.5-0.5B + SGLang
  v1.0.0 上用 142-request AgentX 派生 Autobench workload（max_prompt≤40960，
  page_size64，输出长度1，容量65,536/131,072/183,360）重放四策略。官方
  CPU HiSim 与真实 server 的12个组合中10个完全一致；183,360容量下 SLRU
  差0.066704pp、TLRU差0.081126pp；均值0.012319pp、最差0.081126pp，达到
  pass/excellent gate。证据 `submissions/error-grid.md`、
  `results/real_server_agentx_40960_grid_manifest.json` 等。注意：本地模型
  32,768 context 通过环境变量允许到40,960，不是官方隐藏模型验收。
- 同步更新 docs/13、docs/03、README、submissions/README 与 checklist。
- 提交材料工作稿：`submissions/project-abstract.md`、`results.md`、
  `error-grid.md`、`trace-format.md`、`reproduction.md`、`demo.md`、
  `upstream-pr.md`；README 增加 Submission materials 索引。另生成
  `submissions/assets/` 架构图与本地误差网格 SVG/PNG，并嵌入 demo/results。
  上游 PR 仍为设计稿、尚未提交；还需用户账号授权与最终定稿。
- 新增 `scripts/run_demo.py` 一键最小 demo：fixture simulation（13
  requests/hit_tokens=128）、message sample（3 conv/11 turns）、error-grid
  recheck（pass/excellent）；无需 Docker/GPU/tokenizer。README/demo/
  reproduction 与 checklist 已更新；GitHub Actions 测试工作流新增最小 demo 步骤。
- 公共发布审计：新增 `scripts/audit_public_release.py` 并接入 CI；当前
  tracked 文件审计通过（无 registration/raw/cache/runs/个人绝对路径/
  secret pattern）；修复 reproduction 与 release README 的本地路径硬编码。
- 干净 checkout 复验（`a4e5932`，含完整 release、无 raw/registration）：
  65 tests、public-release audit、最小 demo 均通过；证据
  `results/clean_checkout_test_v0.16.0_full_release.json`。
- 最终干净 checkout（`847efe7`，含完整 release、recorded-assistant
  fixture、答辩 PPTX/PDF、录制脚本）：65 tests、audit、demo、脚本 --help
  均通过；证据 `results/clean_checkout_test_v0.16.0_final.json`。
- **公开仓库**：GitHub `Coiss520/agentic-kvsim` 已推送（首轮 CI 通过）；
  ModelScope 项目页 `Coiss520/agentic-kvsim` 与数据集页
  `Coiss520/agentic-kvsim-agentx-trace` 已创建。ModelScope 卡片与双链已
  写入本地，待用户 push；数据集内容是否已上传需在页面确认。
- **魔搭预发布状态**：模型页因缺少模型权重/结构文件被标为预发布，本项目
  不伪造权重；数据集页只有默认 README，需上传 zip/JSONL 类数据文件和
  dataset README。已生成 `agentx_weka_6trace_agentic_trace_qwen.zip`
  （27,068,221 bytes；内含 41MB canonical JSON，解压 SHA 校验通过）。
- **数据集上传**：用户已上传 zip 与 README；README 为 4.77KB，疑似误传
  模型项目卡而非数据集卡，页面提示缺失 YAML license/task。已给专门的
  dataset card 增加 YAML front matter，需在魔搭页替换；模型页仍因缺权重
  保持“预发布”。
- **message 路径原型（2026-12-23）**：根据官方直播 3.2 slides 44–49，
  新增 `simulate-messages` 与 `compare-requests`：用 chat template 重建
  message 历史，整页匹配，插入 recorded assistant 页面，按 session/turn
  报告首个 cached-token 分歧。本地 Qwen recorded fixture 的 prompts 93/167、
  cached 0/64 与真实 server 一致；aligned=2、无 mismatch。测试 75。
  注意：仍是包内参考 cache，不是 HiSim 上游扩展；assistant 模板 span 6/8
  vs server completion 4/6，官方 output-token 语义待确认。
- 生成 8 页答辩 deck（`submissions/presentation/`，PPTX + PDF，embedded
  speaker notes）；已用 LibreOffice 逐页渲染检查布局。
- 新增 `HANDOFF.md`：整理用户侧的 mentor 确认、报名审核、公开仓库创建、
  官方配置复测、上游 PR 动作与最终完成定义。
- **recorded-assistant 真实 server 冒烟**：生成两轮 synthetic test-bridge 的
  Qwen assistant 回复并写入 fixture，在全新 server 上用 `--recorded-assistant`
  重放；2/2 成功、两轮均使用 recorded history，prompt/cached/completion
  与 generation pass 完全一致（93/167、0/64、4/6）。新增
  `scripts/record_message_assistants.py` 录制真实回复；HF chat template 对
  recorded fixture 的 prompt token 数 93/167 与 server observed 一致。证据
  `results/recorded_assistant_smoke_comparison.json`、
  `results/chat_prompt_tokenization_probe.json`。仅验证本地 Qwen 机制，
  非官方模型/AgentX/output-KV 对齐。
- **官方 AgenticTraceDataset 加载验证**：在 SGLang v1.0.0 镜像内实际
  运行官方 loader，加载提交的 message sample 得到 3 rows / 11 turns
  （9/1/1），默认 output_len=220，附带 session/timing/output_tokens 字段
  未破坏加载；脚本 `scripts/validate_official_agentic_trace.py`，证据
  `results/agentic_trace_sample_official_load.json`。
- **上游版本调研**：发现 open PR `sgl-project/sglang#38423`（2026-12-21
  仍 open/unmerged）报告 Simulator 离线多轮 chat + session radix cache；
  mocked sampler 填充 token，未明确支持 recorded assistant 输出；不在
  v1.0.0 镜像中。需要 Mentor 明确 Track 3.2 固定版本/是否目标 main 或该 PR；
  证据 `results/upstream_pr38423_multiturn_simulator_probe.json`。
- **完整派生 trace release**：生成并提交公开六 trace 样本的全量派生
  message 文件 `data/release/agentx_weka_6trace_agentic_trace_qwen.json`
  （74 conversations/658 turns，41,083,542 bytes）；官方 v1.0.0
  `AgenticTraceDataset` 加载为74 rows/658 turns；使用 Qwen tokenizer，
  非官方隐藏模型；完整393语料仍需用户获取/托管。证据
  `results/agentic_trace_full_release_official_load.json`、`data/release/README.md`。
- 仍未实现 AIPerf 的 worker-group/auxiliary 分类与完整 parent/join DAG；
  官方隐藏 trace 是否包含 flat agents 仍需 Mentor 确认。

## 2026-12-18

- **真实 SGLang server 微验证**：使用 `lmsysorg/sglang:v1.0.0-cu130-runtime`
  GPU 镜像和本地 `Qwen2.5-0.5B-Instruct`。16 请求 Autobench token-ID 工作负载：
  官方 v1.0.0 CPU HiSim 在 page_size=64/1 默认容量（183,360/183,385）及
  page_size=64、8,192-token 容量下，真实 server 在 page_size=64/1、
  65,536-token 容量及 page_size=64、8,192-token 容量下，均为
  `0.6735849056603773`，三组绝对误差 0.0000pp；官方另有 page_size=64、
  65,536-token 的后端探针也复现该值。8,192 容量低于 22,144 个唯一 token，
  触发过驱逐，但该工作负载命中率恰好不变。
- **真实闭环聊天回放**：3 请求 fixture 全部成功；page_size=1 命中
  65/131 cached tokens，page_size=64 因短 prompt 小于一页为 0/131。
  验证了 session 依赖、真实 assistant 回复进入下一轮及 OpenAI
  `prompt_tokens_details.cached_tokens`。
- 新增 [docs/13-real-server-calibration.md](../docs/13-real-server-calibration.md)
  并更新 README、提交清单、结果索引和校准方案。当时测试 48 passed。
- **v0.12 AgentX agentic-trace 消息桥**：从 GitHub API 读取公开 SGLang PR
  #38812（closed/未合入）和 #47050（open）实现，确认前者是只使用 in/out
  长度的确定性 filler 转换，后者是 hash chunk → token ID 的 timed-trace。
  #38812 随后被 #49534（基于 #49443 的 InferenceX harness）取代；当前
  SGLang AgentX 基准倾向 hash-based InferenceX harness，但仍不是本赛道官方
  协议的最终确认。
  新增可选 `agentic_bridge.py` / `export-agentic-trace`、消息式 agentic-trace
  装载、`--recorded-output-len` 逐轮输出长度；新增 5 个测试，当前 **53 passed**。
  真实 server 小烟雾：生成的 2-turn 消息 trace 成功回放，输出 max tokens
  4/6，第二轮 cached 64/260。证据
  `results/real_server_message_bridge_smoke.json`。该桥为长度合成，不保留
  hash 前缀；官方隐藏协议仍需 Mentor 确认。
- **v0.12.0 打包验证**：wheel 在全新 venv 安装成功，确认 wheel 含
  `agentic_bridge.py`、`token_replay.py` 和两个 HiSim 资产；安装后的 CLI
  帮助、`--recorded-output-len`、HiSim dry-run 和消息桥 smoke 均通过。
  证据 `results/packaging_verification_v0.12.0.json`。
- **开源仓库初始化**：在本地创建 Git `main`，首个提交 `98bd7ff` 含 108 个
  文件；报名材料、原始/缓存 trace、运行产物和构建目录均由 `.gitignore`
  排除，5 个结果 JSON 中的本机绝对路径已清洗。从该提交 clone 到无
  `data/raw` 的环境运行 53 项测试通过；证据
  `results/clean_checkout_test_v0.12.0.json`。GitHub/魔搭远端尚未创建
  （需用户账号操作）。

## 2026-12-17

- **v0.11 token-ID 回放器**：新增 `replay-autobench`，把 Autobench token
  workload 直接发给真实 SGLang `/generate`，汇总 `meta_info.cached_tokens`；
  聊天回放器补充 `return_cached_tokens_details`。新增两个 fake-server 测试，
  总测试 48 passed。正在准备本机 GPU 真实 server 验证。
- **v0.10 官方后端自包含打包**：把 `docker_hisim_autobench.sh` 与固定
  `HiSim.Dockerfile` 放入 wheel/sdist 的 `hisim_assets/`；新增
  `build-hisim-image`，默认工作区自动物化到当前 checkout 或
  `~/.agentic-kvsim/hisim`。新增 5 个打包/CLI 测试，总测试 46 passed。
  wheel 已在全新 venv 安装，打包资产与 CLI dry-run 验证通过。
- **v0.9 页面级驱逐**：官方 HiSim 对比表明 radix 整节点驱逐过粗；新增
  `eviction_granularity=page/node`，v0.9 默认 page。142 请求下 custom LRU/
  TLRU/priority 已接近官方；SLRU 仍差数十个百分点。新增测试共 41 passed。
  页面默认的 142 请求自定义四策略×3 容量结果：
  `results/hisim_agentx_40960_custom_page_policy_grid.json`。
  另补 page_size=1 的官方 LRU 对照（65536 tokens）：仍为 `0.865240044`，
  与 page_size=64 完全一致。
- **v0.8 官方 HiSim 后端**：新增 `simulate-hisim`/`sweep-hisim`（CLI→Autobench
  →Docker 官方 HiSim→metrics），端到端 16 请求 LRU 验证
  `0.6735849056603773`，与手动官方结果一致；新增 9 个后端/CLI 测试，共 39
  passed。四策略精度仍以官方 HiSim 为准，仍需锁定 SGLang commit 并跑官方
  四策略×多容量网格。
- **官方四策略探针（65536-token）**：LRU 0.865240044、SLRU 0.866339757、
  priority 0.865240044（等于 LRU）、TLRU 0.856316141（threshold=4096,
  next_prompt_estimate=512）。扩展到 131072/183360 后：LRU/priority
  均 0.884530098，SLRU 0.877895762，TLRU 0.873875498/0.873262543。
- **策略探针（v1.0.0）**：142 请求、3.55M input tokens、65536-token 容量、
  串行、page_size=64。官方 LRU=0.865240，自定义 LRU=0.863509（误差
  0.17pp）；官方 SLRU=0.866340（接近 LRU，threshold=1 恰等于 LRU），
  自定义 SLRU=0.074222（误差 79pp）。关闭 chunked prefill 仍未消除差异。
  结论：SGLang v1.0.0 的 hit_count 生命周期与自定义模型不一致，必须先锁定
  官方 SGLang commit；四策略很可能应直接用官方 HiSim 作为权威后端。
- **v0.7 Autobench 对齐**：新增 AgentX block→token-ID 导出（每个 block 唯一
  首 token，保持块前缀保真）；从 6-trace 样本取 16 个 ≤8192-token 请求，
  与官方 v1.0.0 HiSim 在 page_size=1/64、默认容量和 8192-token 容量下
  命中率均为 0.673584906，误差 0.0000pp。确认客户端
  `--max-concurrency 1` 会与 simulator 的预期请求屏障死锁，需用服务端
  `--max-running-requests 1`。30 项测试通过。
- **官方 HiSim 环境**：确认 WSL2 Ubuntu + RTX 5060 可用；Docker Desktop Linux
  engine 启动；拉取 `lmsysorg/sglang:v1.0.0-xeon` 并以
  `tools/sglang-simulator[aisimulate]` 跑通官方 Autobench smoke。官方
  `prefix_cache_reused_ratio=0.25`，第 2 请求命中 3 tokens；观察到
  page_size=1、Unified Radix Cache、radix policy=lru。详
  `docs/11-hisim-runbook.md`。
- **协议核实**：找到 SGLang PR #38812 的 AgentX→agentic-trace 转换与
  per-turn replay driver；它只保留长度/会话内前缀增长，不保留原始
  hash_ids 前缀结构。这可能是官方隐藏验收的协议，需 Mentor 确认
  hash-faithful 还是 length-synthetic。
- **v0.6 cache scope**：新增 `cache_scope=per_model`（默认）/`global`；
  186/393 AgentX traces 含多模型，按模型隔离后 full 数据 LRU 命中提升
  1.2–14.9pp（524288 blocks: 0.9443→0.9567）；27 项测试通过。
- **v0.5 全量数据**：下载并校验完整 AgentX 文件（568,864,747 bytes，
  SHA-256 与 LFS oid 一致）；393 traces / 68,266 requests / 6.89B input
  tokens；seed=2027, holdout=0.2 切成 314/79 traces。block ID 用
  `array('I')` 紧凑存储，全量加载约 33.7s、RSS 0.81GB；全量 radix
  LRU/SLRU/priority×5 容量已跑，RSS 0.82GB。26 项测试通过。
- **v0.4 数据切分**：新增 `split_weka_jsonl` / CLI `split`，按 trace ID 的
  sha256 排序切分，逐字节保留行，输出 source SHA、请求/token 统计与 manifest；
  25 项测试通过。6 条样本按 seed=2027 切成 4 train / 2 holdout traces。
- **v0.3 回放器**：新增闭环 chat replayer、usage 提取、工具等待、
  recorded-assistant 选项和 fake-server 测试；23 项测试通过。真实 SGLang
  server 尚未验证；AgentX 无文本 trace 仍会被拒绝，需 token/text bridge。
- **v0.2 技术推进**：新增变长 radix 节点模式（split + 整叶驱逐），设为默认；
  `block` 保留作 ablation。18 项测试通过。6 条 AgentX 样本 LRU/4096 blocks：
  radix 0.7462 vs block 0.8221，节点粒度差异 7.59pp；无限容量均为 0.9459。
  新增 `docs/07-sglang-reading-notes.md` 与两组 radix 结果文件。
- **Profile 完成**：`https://github.com/Coiss520` 已正常显示带标题/列表的
  README；报名信息反馈已修改完毕。注册与个人主页不再有未完成动作，等待初筛。
- 完成 W2 低强度阅读，新增 `docs/07-sglang-reading-notes.md`：记录
  AgenticTraceDataset 多轮 replay、RadixCache 变长节点/split/lock/leaf
  驱逐、四种 policy score、以及 v0 与真实 RadixCache 的差距。
- 主选课题 = 3.2；GitHub 用户名 = `Coiss520`，已创建同名 public 仓库；
- 过程中曾把内容上传成 `github-profile-README.md`、以及粘贴成无格式文本，
  现已修复；GitHub Profile 只认根目录 `README.md`；
- 看到“我的队伍/成绩”页面：已组队、已报名，队伍名 `Coiss`，队长 `Coiss520`，
 当前 1 人（可再邀 2 人，但按单人计划不邀请）；
- “我的成绩”为空；主选课题已另行确认 = 3.2；
- 报名页显示截止时间 2027-01-10 18:00，与早期活动接口的 10:00 不同；
- 当前仍缺：WSL2/Docker/远程 GPU 路线（GPU 决策可等 WorkBuddy 后处理）。
- 之前的截图显示 Kaggle GGA notebook 使用过 RTX Pro 6000（会话已取消，
  Internet: off）；已把“普通 Kaggle notebook 作为临时远程 GPU”列为备选，
  不改动 GGA notebook。

## 2026-12-15 更新（同一天稍晚）

- 报名已提交成功，页面显示“报名提交成功，请等待审核；”；
- 登录后的报名页显示截止时间 2027-01-10 18:00；
- 本人提供的 GitHub 链接是 `https://github.com/` 首页，不是个人主页，
  需要在审核前改为真实可审阅的 GitHub profile；
- 本机算力确认：RTX 5060 8GB（8151 MiB），驱动 610.88，compute capability
  12.0，nvcc 12.8；查询时约 5.7GB 可用；Docker daemon 未运行，当前会话
  WSL 访问被拒绝；
- 新增 `docs/06-hardware-and-calibration.md`：8GB 只做短上下文微校准，
  全量 AgentX 需要远程/官方 GPU。

**需要本人做的 3 个动作**

1. 在报名信息里确认主选课题=3.2，并把个人主页更新为真实 profile；
2. 给我 GitHub 用户名（或完整 profile URL）；
3. 确认是否能在本机启用 WSL2/Docker GPU；若不想折腾，后续直接用远程/官方
   GPU 做 L5–L6。

**下周计划**

- 继续 W2 的低强度阅读；
- 本地只做 CPU 侧开发，不把 8GB 卡当作全量校准环境；
- 审核结果出来后更新状态。

## 2026-12-15（W1）

**官方核实**

- 核实活动页、专题页、活动详情接口；
- 确认 1–3 人（支持单人）、25 个课题、滚动初筛、3 月上旬提交；
- 截止时间存在 10:00（活动接口/列表）与 18:00（专题页）冲突，按 10:00
  处理，建议 1 月 8 日前完成；
- 专题页按钮仍显示“报名暂未开放”，需登录后确认。

**选课题**

- 候选 9 个课题对比；
- 唯一主选：3.2 Agentic trace/回放器/离线 KV-cache 仿真器；
- 备选不填，不再并行准备第二题。

**实际产出**

- `docs/00-official-facts.md`
- `docs/01-track-decision.md`
- `docs/02-execution-plan.md`
- `docs/03-experiment-log.md`
- `docs/05-track-catalog.md`
- `data/fixtures/synthetic_agentx.jsonl`
- `data/fixtures/extended_agentic_trace.json`
- `src/agentic_kvsim/*.py`
- `tests/*.py`（13 项通过）
- `experiments/run_capacity_sweep.py`
- `experiments/any_block_baseline.py`
- `experiments/configs/*.json`
- `results/smoke_synthetic_capacity_sweep.json`
- `results/agentx_weka_sample_capacity_sweep.json`
- `results/agentx_weka_sample_infinite_lru.json`
- `results/agentx_weka_sample_any_block_baseline.json`
- `registration/proposal-draft.md`、`form-map.md`、主页骨架

**实验记录**

- 6 条 AgentX 样本：658 请求、30 conversations、60,821,888 prompt tokens、
  51,442 unique 64-token blocks；
- 无限容量 LRU 前缀命中：0.945870；
- 局部 hash 正确命名空间下，任意历史块复用率同样为 0.945870；
- 若错误跨 trace 混用局部 hash id，则任意历史块复用率变为 0.98155；
- 4×5 容量网格约 14.6 秒（Python，本机）；
- 尚未运行真实 SGLang server。

**阻塞**

- 还没有 GPU/真实 SGLang 对照；
- 报名入口状态与截止时间冲突需要确认；
- HiSim 具体版本、模型/tokenizer、命中率口径、四策略网格需 Mentor 确认。

**本人需要做的 3 个动作**

1. 登录魔搭，按 3.2 报名，粘贴提案草稿，完成 1 月 10 日前的报名；
2. 补全并发布 GitHub 个人主页，把 URL 发我；
3. 回复当前可用 GPU/算力与 12/29 前每周可投入时间。

**下周计划**

- WorkBuddy 优先；本赛只读 SGLang trace/cache/eviction/Simulator 代码，
  完成 design note 与 Mentor 问题清单；
- 12 月 29 日后开始全量数据与 LRU 阶段任务。
