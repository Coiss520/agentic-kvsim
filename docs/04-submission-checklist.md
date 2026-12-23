# 提交清单（官方要求 → 本项目对应物）

以官方专题页和开题后的 Mentor 公告为准。当前项目为 **v0.16**：已有官方
HiSim 后端、四策略 CLI、页面级驱逐默认、打包的 HiSim 容器资产、token-ID 回放器、AgentX→agentic-trace 消息桥与消息式回放/逐轮输出长度能力，flat-agent 前缀链会话切分与主层 `n`/`s` 纳入，可选的 recorded 固定调度 active-request prompt-block pinning，按 session 选取的派生 AgentX agentic-trace 样本，message-format 离线 page-cache 原型（`simulate-messages`/`compare-requests`），以及 error-grid 合格/优秀判定工具，75 个测试；2026-12-18 已完成本地真实 GPU SGLang v1.0.0 的 LRU token-ID 与聊天回放微验证（见 [docs/13-real-server-calibration.md](13-real-server-calibration.md)）；官方固定模型/版本/转换协议仍未确认，GitHub 与魔搭项目/数据集页面已创建；公开六 trace 的派生 message release 已提交（74 sessions/658 turns，官方 loader 加载通过），完整 393-trace 语料仍需获取后生成/托管；本地 Qwen2.5 四策略×三容量真实 server 网格已完成（均值 0.012319pp、最差 0.081126pp），但官方隐藏模型仍需复测；下面的未勾选项以最终验收为准。

## A. 最终仓库（Track 3.2）

- [x] 独立仓库，可 `pip install`（GitHub 公开仓库已创建；v0.16.0 wheel/clean-venv 已验证）
- [x] trace 集（扩展部分可再分发）与获取脚本（已提交 3-session 派生 sample 与公开六 trace 派生 release：74 sessions/658 turns；完整 393-trace 语料仍需获取后生成/托管；tokenizer 依赖已注明）
- [x] trace 格式说明（`submissions/trace-format.md` 工作稿；v1.0.0 官方 `AgenticTraceDataset` 已实际加载通过；官方隐藏协议/模型仍待确认）
- [x] 回放器：闭环、session 依赖、工具等待、记录的 assistant 回复（本地 Qwen 真实 server recorded-assistant 冒烟：2/2 成功；HF 重建的 prompt tokens 与 server observed 93/167 一致；已提供录制脚本）
- [ ] 离线 CPU 仿真器：`lru`、`slru`、`tlru`、`priority`
- [x] 四个策略 × 若干容量的误差表（本地 Qwen2.5 4×3 真实 server 网格完成：均值 0.012319pp、最差 0.081126pp；官方隐藏模型仍需复测）
- [x] 单元测试 + 集成测试 + CI（75 tests；CI 同时运行 `run_demo.py`；Docker/GPU 集成仍需人工）
- [ ] 误差分析：误差来源、失败案例、已验证边界
- [ ] README：安装、快速开始、复现命令、已知限制
- [ ] 代码 Apache-2.0；trace 遵循 AgentX 许可证；新增数据脱敏/可再分发
- [ ] GitHub 与魔搭社区双仓库互附链接（仓库已创建；本次把 ModelScope 双链写入 GitHub README 的提交待 push）
- [ ] 若提交到 SGLang：bench_serving/HiSim PR 链接（已有 `submissions/upstream-pr.md` 设计稿；尚未提交）

## B0. 本地真实 server 微验证（2026-12-18，非官方验收）

- [x] SGLang GPU image `v1.0.0-cu130-runtime`，记录 image digest
- [x] 本地模型 `Qwen2.5-0.5B-Instruct`（不是官方固定模型）、GPU 与 driver
- [x] server 启动命令、page_size=1/64、容量 65,536/8,192、串行设置
- [x] token-ID 工作负载与 SHA-256；逐请求 `cached_tokens` 输出
- [x] LRU 三配置：官方 HiSim 与真实 server 均为 `0.6735849056603773`，0.0000pp
- [x] 闭环聊天回放：3/3 成功；page_size=1 命中 65/131，page_size=64 因短 prompt 为 0
- [ ] 官方固定模型/commit/转换协议/四策略×容量网格上的真实 server 对齐

证据及限制见 [docs/13-real-server-calibration.md](13-real-server-calibration.md)。

## B. 与真实 server 对齐的证据

- [ ] SGLang 固定 commit/tag
- [ ] 模型与 tokenizer
- [ ] GPU 型号、显存、驱动/CUDA
- [ ] page size、缓存容量单位与档位
- [ ] server 启动命令
- [ ] 请求构造/桥接脚本
- [ ] 每个请求的 `prompt_tokens`、`cached_tokens`、`sglang:cache_hit_rate`
- [ ] 误差表 + 符号误差 + 每组合 pass/fail
- [ ] 留出集按 trace 切分，不泄漏前缀

## C. 可复现性

- [ ] 干净环境安装命令
- [ ] 数据获取命令 + sha256
- [x] 一次跑完的最小 demo（`python scripts/run_demo.py`，无需 Docker/GPU/tokenizer；重实验使用预计算证据）
- [ ] 完整 4×容量网格的命令与预期耗时
- [ ] 3 次重复运行结果一致（或已知的随机来源已固定）
- [ ] `results/` 中的每个数字能对应到脚本和命令

## D. 展示

- [x] 5 分钟演示脚本/录屏（脚本 `submissions/demo.md` + 8页 PPTX/PDF deck；录屏待补）
- [x] 一张架构图（`submissions/assets/architecture.svg` + `.png`）
- [x] 一页“问题-方法-结果-限制”总结（`submissions/project-abstract.md` 工作稿）
- [ ] 一个可解释的误差案例（为何某策略在某容量下差 X pp）

## E. 报名（已独立检查）

- [x] 魔搭登录后提交报名（2026-12-15，等待审核）
- [x] 主选课题已确认 3.2；备选不填
- [x] 个人主页公开、内容真实（`https://github.com/Coiss520` 已发布并更新报名信息）
- [ ] 保存报名成功截图/邮件

## F. 禁止项

- [ ] 不用“已对齐真实 server”描述未做对照的 v0 结果
- [ ] 不把 AgentX 摘要 `cachedPct` 直接当作自己仿真器的真实 server
  验收基准，先确认口径
- [ ] 不掩盖数据泄露、局部 hash 混用、测试集调参等问题
- [ ] 不提交未授权的数据/代码/模型
