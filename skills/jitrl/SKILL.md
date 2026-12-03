---
name: jitrl
description: Apply JitRL (Just-in-Time Reinforcement Learning, arXiv:2601.18510) using the jitrl-memory MCP server for non-parametric trajectory memory, on-the-fly advantage estimation, and verbalized action ranking. Use for repeated browser/web tasks, desktop GUI or game automation (e.g. bd2-harness, agent-desktop), and recurring workspace build, CI, or environment troubleshooting.
---

# JitRL — Test-Time Reinforcement Learning Guide

JitRL improves agent decision-making at test time without updating model weights. It stores past state–action–reward trajectories in a local non-parametric memory (`jitrl-memory` MCP server), estimates action advantages on the fly, and modulates your verbalized action probabilities before execution.

## When to Activate / 何时启用

Activate the JitRL loop when the task benefits from cross-attempt or cross-session experience:

- **Repeated web / browser workflows**: multi-step login, form entry, dashboards, scraping, or flaky selectors on the same site.
- **Desktop GUI & game automation**: recurring routines via `bd2-harness`, `agent-desktop`, `codex-computer-use`, or Electron/CEF tools where click order, popups, or timing traps repeat.
- **Recurring workspace troubleshooting**: repeated build/test/CI failures, environment setup quirks, dependency conflicts, or deployment workflows in a repository.
- **Explicit user request**: whenever the user asks to inspect JitRL stats, rank candidate actions with JitRL, or record/update domain experience.

### When NOT to Use / 何时不要使用

- One-off factual Q&A, pure code explanations, or quick read-only lookups.
- Simple, isolated single-file edits with no repeated failure pattern or multi-step branching.

## Domain Naming Convention / 领域命名规范

Use consistent lowercase `domain` identifiers so trajectories retrieved across sessions match cleanly (aligned with `server/core.py`'s `infer_domain`):

| Scenario | Format | Example |
| :--- | :--- | :--- |
| Website / browser task | `web:<host>` | `web:github.com`, `web:console.cloud.google.com` |
| Game automation | `game:<name>` | `game:browndust2` |
| Desktop GUI app | `gui:<app>` | `gui:wechat-devtools`, `gui:cindy` |
| Repo / workspace engineering | `workspace:<norm_cwd_lower_fwd>` | `workspace:<workspace>` (e.g. `workspace:/projects/my-app`) |
| Unscoped fallback | `general` | `general` |

## 3-Step JitRL Verbalized Test-Time RL Loop

Use the `jitrl-memory` MCP tools (`jitrl_retrieve_experience`, `jitrl_rank_actions`, `jitrl_record_episode`, `jitrl_update_guiding_prompt`, `jitrl_stats`) as follows:

### Step 1 — Start of Task: Retrieve Experience (检索历史经验)

Before acting on a non-trivial recurring task, query the memory for the current domain, observed state, and goal:

```text
jitrl_retrieve_experience(
  domain="<domain>",
  state="<concise current UI/repo/error state>",
  goal="<task goal>",
  top_k=6,
  similarity_threshold=0.30
)
```

Read the returned `guiding_prompt`, `positive_actions` (proven high-advantage actions), and `negative_traps` (low-advantage actions or recurring errors to avoid) before choosing your plan.

### Step 2 — Decision Branches: Verbalize & Rank Actions (候选打分与优势重排)

At meaningful branching points (multiple selectors, recovery strategies, CLI fixes, or navigation routes):

1. Formulate **2–4 concrete candidate actions**, each with a **verbalized confidence (`0–100`)** and short `reasoning`.
2. Call `jitrl_rank_actions`:

```text
jitrl_rank_actions(
  domain="<domain>",
  state="<current state>",
  goal="<task goal>",
  candidates=[
    {"action": "<concrete action 1>", "confidence": 65, "reasoning": "..."},
    {"action": "<concrete action 2>", "confidence": 35, "reasoning": "..."}
  ],
  history_context="<recent steps summary>",
  top_k=8,
  similarity_threshold=0.20,
  inject_memory_actions=true
)
```

3. Execute the recommended action maximizing the JitRL modulated score:
   `score(a) = p(a) + w * A_hat(a)`
   where `p(a)` is the normalized verbalized prior, `w` is the episode-adaptive weight (`episode_weight`), and `A_hat(a)` is the estimated advantage over `baseline_reward`.
4. **Watch for memory-injected candidates**: `ranked_candidates` may include entries marked `from_memory: true` — previously proven actions from similar states that you did not list initially. Prefer them when their modulated score leads and they remain valid for the current state.

### Step 3 — End of Episode: Record & Distill (沉淀轨迹与更新策略)

Once the task succeeds, hits a dead end, or completes a meaningful troubleshooting cycle:

1. Call `jitrl_record_episode` with the key trajectory steps (`state`, `action`, `reward`, `reasoning`, `error`), `final_score`, `success`, and a crisp `lesson_learned` (plus optional `recommended_prompt`):

```text
jitrl_record_episode(
  domain="<domain>",
  task_goal="<goal>",
  steps=[
    {"state": "...", "action": "...", "reward": 0.2, "reasoning": "...", "error": ""},
    {"state": "...", "action": "...", "reward": 1.0, "reasoning": "...", "error": ""}
  ],
  final_score=1.0,
  success=true,
  lesson_learned="Concise takeaway on what worked and what trap to avoid."
)
```

2. When you uncover a durable rule or workflow invariant for a domain (for example, a required build flag, UI popup order, or site quirk), call `jitrl_update_guiding_prompt(domain, guiding_prompt, reason)` so future sessions inherit it immediately.

## Inspection & Maintenance / 统计查询与清理

Use `jitrl_stats` to inspect stored episodes, steps, success rates, and guiding prompts (stored locally under `~/.gemini/antigravity/plugin_data/jitrl`, or `JITRL_DATA_DIR` / `PLUGIN_DATA` if overridden):

- Overview across all domains: `jitrl_stats()`
- Single domain breakdown: `jitrl_stats(domain="workspace:<workspace>")`
- Reset a noisy or obsolete domain: `jitrl_stats(clear_domain="<domain>", confirm_clear=true)` (requires explicit confirmation; never clear without user intent).

## Passive Hooks Behavior / 被动钩子说明

When the JitRL plugin is enabled, its background `PreInvocation` and `Stop` hooks run automatically:

- **`PreInvocation` hook**: passively checks high-confidence domain experience for the active command/tool invocation and injects concise reminders when relevant, without blocking normal conversations.
- **`Stop` hook**: automatically summarizes and logs completed tool/command trajectories into the local JitRL store so routine troubleshooting builds memory even when you do not invoke the explicit 3-step loop.
- Use the explicit 3-step MCP loop above whenever you want active verbalized logit modulation (`jitrl_rank_actions`) or curated domain lessons (`jitrl_record_episode` / `jitrl_update_guiding_prompt`).
