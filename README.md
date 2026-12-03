# JitRL Plugin for Antigravity

> 基于论文 **JitRL** ([arXiv:2601.18510](https://arxiv.org/abs/2601.18510)) 的 Antigravity 跨平台测试时强化学习（Test-Time Reinforcement Learning）插件。无需微调模型权重，即可通过本地非参数轨迹记忆、实时优势估计（Advantage Estimation）、语言化动作重排（Verbalized Action Ranking）与生命周期钩子，持续提升 Agent 在重复性网页操作、桌面 GUI/游戏自动化以及工作区工程排障任务中的稳定性与成功率。
>
> Cross-platform test-time reinforcement learning (**JitRL**, [arXiv:2601.18510](https://arxiv.org/abs/2601.18510)) plugin for Antigravity: non-parametric trajectory memory, on-the-fly advantage estimation, verbalized action ranking, and lifecycle hooks—without modifying model weights.

- **Repository**: [github.com/BestQ-A/jitrl-plugin](https://github.com/BestQ-A/jitrl-plugin)
- **Paper**: [arXiv:2601.18510](https://arxiv.org/abs/2601.18510)
- **License**: [MIT](LICENSE)

---

## 核心特性 / Key Features

- **跨平台开箱即用（Windows / macOS / Linux）**：无需额外编译或平台专有配置，仅需本机安装 **Node.js** 与 **Python >= 3.9**。
- **零第三方依赖（Zero Third-Party Dependencies）**：不依赖 `pip install`；当环境未安装 `mcp` Python 包时，自动回退至内置纯 Python 标准库实现的 JSON-RPC 2.0 stdio MCP 服务。
- **零外部 LLM / Embedding API Key**：完全本地离线检索与打分——内置中英文混合分词 + Okapi BM25 + 2/3-gram Jaccard 相似度检索 + SQLite WAL 持久化存储，无任何外部网络调用或额外 API 费用。
- **三层一体化协同**：集成 MCP 记忆与重排服务、被动生命周期钩子（`PreInvocation` / `Stop`）以及结构化 Agent Skill。

---

## 安装指南 / Installation

前置要求（Prerequisites）：**Node.js** + **Python >= 3.9**（无需 `pip install`）。

### 方式一：Antigravity CLI 安装（推荐）

```bash
agy plugin install https://github.com/BestQ-A/jitrl-plugin
```

### 方式二：Git Clone 全局安装（Antigravity App / IDE / CLI 通用）

- **Windows (PowerShell)**：

```powershell
git clone https://github.com/BestQ-A/jitrl-plugin "$HOME\.gemini\config\plugins\jitrl"
```

- **macOS / Linux**：

```bash
git clone https://github.com/BestQ-A/jitrl-plugin ~/.gemini/config/plugins/jitrl
```

安装完成后重启或刷新 Antigravity 插件列表，即可自动加载 `jitrl-memory` MCP 服务、`jitrl-lifecycle` 钩子及 `jitrl` Skill。

---

## 升级 / Upgrading

- **macOS / Linux**：

```bash
git -C ~/.gemini/config/plugins/jitrl pull
```

- **Windows (PowerShell)**：

```powershell
git -C "$HOME\.gemini\config\plugins\jitrl" pull
```

---

## 架构概览 / Architecture Overview

插件由三层核心组件协同构成：

1. **MCP Server（`jitrl-memory`）**
   - 提供 5 个标准 MCP 工具：
     - `jitrl_retrieve_experience`：按领域、当前状态与任务目标检索高回报动作、已知陷阱（negative traps）与领域指导策略。
     - `jitrl_rank_actions`：对 Agent 提出的候选动作（附带置信度先验 `p(a)`）结合历史估计优势 `A_hat(a)` 进行重排（`score(a) = p(a) + w * A_hat(a)`），并支持自动注入历史高回报动作。
     - `jitrl_record_episode`：沉淀完整任务轨迹（状态、动作、奖励、错误与总结经验）并计算折扣回报（`gamma = 0.90`）。
     - `jitrl_update_guiding_prompt`：写入或更新跨会话持久生效的领域规则与避坑策略。
     - `jitrl_stats`：查询全局或单领域轨迹统计，以及在显式确认下清理指定领域记忆。
   - 底层全部由本地算法驱动：中英文混合分词、动作签名归一化、Okapi BM25 + 2/3-gram Jaccard 混合匹配与 SQLite WAL 存储；未安装 `mcp` 依赖时自动使用内置纯标准库 JSON-RPC 2.0 stdio 服务。

2. **生命周期钩子（Lifecycle Hooks：`PreInvocation` & `Stop`）**
   - **`PreInvocation`**：在命令或工具调用前，被动检索高置信度领域经验与避坑提示并轻量注入上下文，不阻塞正常对话。
   - **`Stop`**：在回合结束后，自动将工具与命令执行轨迹汇总写入本地记忆库，让日常排障自然沉淀经验。

3. **Agent Skill（`skills/jitrl/SKILL.md`）**
   - 指导 Agent 在重复性网页/桌面/游戏自动化和工作区排障场景中启用标准 3 步测试时强化学习闭环（`Retrieve -> Verbalize & Rank -> Record & Distill`），统一领域命名规范（`web:<host>`、`game:<name>`、`gui:<app>`、`workspace:<workspace>`），并在一次性简单问答中跳过不必要开销。

---

## 数据目录与隐私安全 / Data Directory & Privacy

- **默认数据目录**：`~/.gemini/antigravity/plugin_data/jitrl`
  - 环境变量覆盖优先级：`JITRL_DATA_DIR` -> `PLUGIN_DATA` -> 默认路径 `~/.gemini/antigravity/plugin_data/jitrl`。
  - 持久化内容：SQLite 数据库（`jitrl.db` 及 WAL 文件 `jitrl.db-wal` / `jitrl.db-shm`，包含 `episodes`、`steps`、`guiding_prompts`、`hook_state` 表）以及追加式审计日志 `episodes.jsonl`。
- **隐私与 Git 安全说明**：运行时轨迹数据库与经验日志始终保存在插件代码仓库之外的用户本地数据目录中，且 `.gitignore` 已显式忽略 `*.db`、`*.db-wal`、`*.db-shm`、`episodes.jsonl`，**绝不会被误提交到 Git 仓库**。

---

## 查看与清理领域记忆 / Inspecting & Clearing Domain Memory

可以直接让 Antigravity 调用 `jitrl_stats`（或点击插件卡片上的推荐提示词）：

- **查看全部领域统计**：`jitrl_stats()` —— 列出各领域的回合数、步数、成功率与当前生效的指导策略。
- **查看单个领域详情**：`jitrl_stats(domain="web:example.com")` 或 `jitrl_stats(domain="workspace:<workspace>")`。
- **清理指定领域记忆**：`jitrl_stats(clear_domain="web:example.com", confirm_clear=true)` —— 需显式传入 `confirm_clear=true` 才会删除该领域的轨迹与指导策略，防止误删。
