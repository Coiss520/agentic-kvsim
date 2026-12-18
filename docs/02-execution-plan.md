# 6–8 周执行计划（单人）

**主线**：课题 3.2 —— Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器。
**核心交付**：`pip install` 的独立仓库、扩展 trace 格式、闭环回放器、CPU 仿真器、
四种策略、误差分析、文档与测试。
**目标**：先达到官方及格线（4 策略 × 若干容量的平均绝对误差 ≤2pp、单组合
≤5pp），再冲优秀线（平均 ≤1pp）。

## 时间假设与并行约束

- 当前：2026-12-15；**报名已提交成功，等待审核**。下一步是把个人主页改成
  真实可审阅主页，并确认主选课题为 3.2。
- WorkBuddy：2026-12-29 前提交，**优先**；12 月 29 日前主赛只做报名、环境、
  阅读和低强度样例，不排重实验。
- Kaggle Generalist Gaming Agent：2027-03-01 最终提交，后续每周只做固定维护，
  不与本赛题的“每周里程碑”抢时间。
- 本计划 8 周，核心窗口 **2026-12-15 → 2027-02-07**；之后到 3 月上旬是
  提交/答辩缓冲，不新增功能。

## 8 周里程碑

| 周 | 日期 | 本周目标 | 可交付/里程碑 | 可量化指标 | 主要风险与应对 |
| --- | --- | --- | --- | --- | --- |
| W1 | 12-15–12-20 | 报名与最小骨架 | 官方核实、项目骨架、v0 仿真器、报名提交 | 当前：30 项测试通过；6 条 AgentX sample 跑通；报名已提交（待审核）；Profile 已发布 | 个人主页链接若只有 GitHub 首页会被初筛弱化；已修复 |
| W2 | 12-21–12-27 | 低强度读代码（WorkBuddy 优先） | 读 SGLang `agentic_trace.py`、radix cache、eviction policy、Simulator/HiSim；写设计备忘 | 5 个上游文件读完；至少 10 个 Mentor 问题定稿 | 时间被 WorkBuddy 挤占；只读不写重代码 |
| W3 | 12-28–01-03 | 全量数据 + LRU 阶段任务 | 增加流式加载；先只跑 LRU；按 trace 做 80/20 切分 | 393 条 trace 不 OOM 跑完；输出 80/20 清单；启动时间/内存记录 | 569 MB 数据与内存；先做流式/采样，不一次性构造全部节点 |
| W4 | 01-04–01-10 | 第一次真实 server 对齐 | 固定模型；本地 8GB 做短上下文微校准；全量/长上下文走远程 GPU | 首轮 LRU 误差记录；server commit/命令/模型固定 | 本地仅 RTX 5060 8GB 且原生 Windows 不支持 SGLang；立刻申请官方/学校/云上 GPU |
| W5 | 01-11–01-17 | 闭环回放 + LRU 校准 | 会话依赖、工具等待、虚拟时钟；对账使用记录的 assistant 回复；加 pinning | LRU 在留出集上平均误差 ≤3pp | 请求顺序与真实调度不一致；和 3.1 口径对齐，记录每个请求 |
| W6 | 01-18–01-24 | 四策略 + 容量网格 | 实现并对齐 `lru/slru/tlru/priority`；容量扫描 | 4 策略 × ≥4 容量；平均 ≤2pp、单组合 ≤5pp（及格线） | SLRU/TLRU 参数/语义误读；以 SGLang 文档和源码为准，写单测 |
| W7 | 01-25–01-31 | 冲优秀线 + 找误差源 | 输出 token 入缓存、模型池、page/partial block、并发 pinning + 误差归因 | 留出集平均 ≤1pp（冲刺）；最大组合 ≤3pp；全量 4×5 网格 ≤30 分钟 | 隐藏口径不明；本周必须拿到 Mentor 书面确认，版本冻结 |
| W8 | 02-01–02-07 | 打包与提交演练 | GitHub/魔搭双仓库互链；trace 集/格式说明；pip install；复现脚本；demo；文档；PR 草稿 | 干净环境 1 条命令复现；3 次种子/环境一致；提交清单全绿 | 最后一刻改核心算法；冻结功能，只修 bug/文档 |
| Buffer | 02-08–03 月上旬 | 提交与答辩缓冲 | 交最终材料、回应 stage check、准备 5 分钟 demo/讲稿 | 不新增功能；核心误差报告可复现 | 赛期公告可能变化；每周看官网/群通知 |

## 每周拆解与停止条件

### W1：报名与可运行骨架（当前周）

已完成：

- 官方 25 个课题/8 个方向的核实；
- 项目目录、README、官方事实、选题决策、计划；
- v0：AgentX Weka 加载、局部 hash 命名空间隔离、leaf-only radix 缓存、
  `lru/slru/tlru/priority` 评分、CLI、实验脚本、回放器、split、Autobench 和 30 项测试；
- 6 条 AgentX sample：658 请求、60,821,888 prompt tokens 的 smoke run；
- 不含真实 SGLang 对照；结果只能当基线，不能当验收数据。

本周剩余动作：

1. 在“修改个人报名信息”里确认主选课题=3.2；
2. 把个人主页改成真实、可审阅的 GitHub profile（当前发来的
   `https://github.com/` 是首页，不是个人主页）；
3. 确认本机是否装/能开 WSL2 或 Docker GPU，以便判断 RTX 5060 8GB 能否做
   本地微校准；否则优先申请远程 GPU。

### W2：低强度读代码

- 目标不是“看懂整个 SGLang”，而是回答四个问题：
  1. `agentic_trace.py` 当前接收的字段和 replay 生命周期；
  2. radix cache 的 match / insert / evict / lock 状态机；
  3. 四种 eviction policy 的 score 公式及参数；
  4. HiSim/Simulator 哪里可以复用，哪些路径需要真实 GPU。
- 产出：一页 design note + 10 个必须由 Mentor 回答的问题。
- 停止条件：WorkBuddy 延期时本周不做任何重实验。

### W3：从 6 条样本走向全量

- 给 AgentX 数据加流式/分块加载，避免 393 条 trace 全部展开占内存；
- 先在 `lru` 上跑通官方阶段任务，不急着实现四个策略；
- 数据切分必须是 **trace 级**，不能把同一 conversation 的 turn 拆到训练和
  留出两侧，否则回放会泄漏未来前缀；
- 建立 `results/` 机器可读记录：模型、代码 commit、trace 哈希、缓存配置、
  请求数、错误片段。

### W4：真实 server 对齐（最高风险周）

- 固定：
  - SGLang commit、模型、tokenizer、page size、缓存容量单位；
  - server 启动命令与 GPU 型号；
  - AgentX trace 的桥接规则（block → token）。
- 收集：每个请求的 prompt_tokens、`cached_tokens`、延迟、并发、完成顺序。
- 对齐：先跑“单模型、单会话、无限容量”的最小案例，再扩大到并发会话。
- 本地只有 RTX 5060 8GB（实测约 5.7GB 空闲，Blackwell sm_120，CUDA 12.8
  toolkit）。它只能做小模型、短上下文的缓存机制微校准；不能假设能跑 AgentX
  的 256K 上下文。全量对齐需要官方/学校/云上的更大 GPU，或 SGLang CPU 路径
  的明确支持。不要在没有真实对照的情况下声称达到 2pp。

### W5：闭环

- 每个 session 必须满足：上一轮完成（用记录的 assistant 回复/长度）→
  等待工具调用间隔 → 下一轮到达；
- 虚拟时钟推进，记录未完成请求数量；缓存策略看到的信息必须与真实 server
  看到的信息一致；
- 开始实现 request pinning/lock（活跃请求的 KV 不可被驱逐），否则容量紧张时
  仿真会低估真实命中率。

### W6–W7：误差工程

按以下顺序定位误差，不要同时改多个变量：

1. page alignment / 尾块处理；
2. prefix radix 节点切分与叶节点驱逐顺序；
3. 输出 token 是否进入缓存；
4. active request 的 pinning、锁与并发；
5. 多模型是否共享缓存 / per-model 池；
6. 请求到达顺序与虚拟时钟。

每组实验固定其他变量，保存 diff 与前后误差；目标是平均绝对误差每轮有
可解释的下降，而不是只追一个总数字。

### W8：交付与提交

- 魔搭社区与 GitHub 两个仓库互附链接；
- 源数据不重新分发，提供获取脚本和 sha256；新增 trace 扩展部分确认可再分发；
- 复现脚本必须覆盖：环境安装、数据获取、单策略 demo、4×容量网格、误差表；
- 写清楚 `known limitations`，不要把“CPU 仿真”写成“真实服务性能预测”。

## 算力与环境

### 最低环境

- 本地 CPU：Python 3.11+；全量 trace 实测 RSS 约 0.81 GB（compact array），
  16 GB 内存足够，但 JSON 解析峰值仍建议留出几 GB 余量；
- 依赖：v0 只需标准库；开发测试用 `pytest`；真实复现另装 SGLang；
- 磁盘：数据 569 MB + 模型 + SGLang 镜像，至少预留 30 GB；
- 网络：可访问模型/数据镜像；中国网络可用 `HF_ENDPOINT=https://hf-mirror.com`。

### GPU 校准

- 本机：RTX 5060 8GB，驱动 610.88，compute capability 12.0（Blackwell
  sm_120），CUDA toolkit 12.8。当前桌面程序占用约 2.2GB，实际可用约 5.7GB。
- 据 SGLang 社区教程，原生 Windows 不支持，需要 Linux 或 WSL2；本机 Docker
  CLI 存在但 daemon 未运行，`wsl -l -v` 在当前会话返回访问拒绝，需本人确认。
- 8GB 本地卡只用于：小模型、短上下文、单步/小网格的缓存机制校准；
  全量 AgentX（最长 256K prompt）必须使用更大显存或主办方提供的环境；
- 具体显存/模型由官方开题固定，未确认前不要自行锁定；
- 资源申请顺序：
  1. 入围后立刻向主办方申请 AMD/魔搭算力；
  2. 同时准备备选方案：学校实验室 1 张 24GB+ 卡 / 云上单卡按时计费 /
     魔搭 Notebook / Kaggle 普通 RTX Pro 6000 notebook（待验证），或确认
     SGLang Simulator/Hisim 的 CPU-only 路径；
  3. 保留所有 server 启动命令、版本、GPU 型号和日志，作为可复现证据。

更细的 8GB 校准阶梯与环境选择见
`docs/06-hardware-and-calibration.md`。

### 不需要的资源

- 不需要多机训练、不需要 RL 训练集群、不需要长期占用多卡；
- 不把 569 MB 原始数据上传到公开仓库；只发布获取脚本和脱敏/扩展部分。

## 最低可交付版本（如果时间被压缩到 6 周）

如果 WorkBuddy 或 Kaggle 超出预期，必须主动砍范围：

- 保留：LRU 回放对齐、官方验收的 4 种策略中的 `lru` + 其余 3 种至少各一个
  正确实现、4 档容量误差表、trace 格式、测试、README、复现脚本；
- 暂缓：模型池/模型混合、输出 token 精细建模、性能优化、额外 demo；
- 不做的诱惑：另开 3.1/3.5、追全场大奖、在不清楚口径时堆复杂算法。

## 每周记录格式

每次迭代写入 `notes/weekly-log.md`：

```text
日期：
实际完成：
新增文件：
实验结果（含最小复现命令）：
风险/阻塞：
需要本人做的 1–3 个动作：
下周计划：
```
