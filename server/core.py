"""Pure-stdlib JitRL trajectory memory, retrieval, and advantage-ranking engine."""

from __future__ import annotations

import collections
import datetime
import json
import math
import os
import random
import re
import sqlite3
import statistics
import urllib.parse
import uuid
from typing import Any, Optional

DEFAULT_DATA_DIR = os.path.join(os.path.expanduser("~"), ".gemini", "antigravity", "plugin_data", "jitrl")

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_HEX_PREFIX_RE = re.compile(r"\b0x[0-9a-fA-F]{8,}\b")
_HEX_LONG_RE = re.compile(r"(?<![a-zA-Z0-9_])[0-9a-fA-F]{12,}(?![a-zA-Z0-9_])")
_FILE_LINE_COL_RE = re.compile(
    r"([a-zA-Z0-9_./\\-]+\.[a-zA-Z0-9]+):\d+(?::\d+)?(?=$|[\s,;\)\]\}'\"])"
)
_TRAILING_LINE_COL_RE = re.compile(r":\d+:\d+(?=$|[\s,;\)\]\}'\"])")
_MIXED_SEGMENT_RE = re.compile(r"[a-z0-9_./:-]+|[\u4e00-\u9fff]+")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def get_data_dir() -> str:
    """Resolve and ensure the JitRL persistent state directory."""
    path = (
        os.environ.get("JITRL_DATA_DIR")
        or os.environ.get("PLUGIN_DATA")
        or DEFAULT_DATA_DIR
    )
    os.makedirs(path, exist_ok=True)
    return path


def infer_domain(cwd: str = "", url: str = "", explicit_domain: str = "") -> str:
    """Infer a canonical domain identifier from explicit domain, URL, or CWD."""
    if explicit_domain and explicit_domain.strip():
        return explicit_domain.strip().lower()

    if url and url.strip():
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.netloc:
            return f"web:{parsed.netloc.lower()}"

    if cwd and cwd.strip():
        norm = cwd.strip().replace("\\", "/")
        if len(norm) > 1 and not re.fullmatch(r"[a-zA-Z]:/", norm):
            norm = norm.rstrip("/")
            if re.fullmatch(r"[a-zA-Z]:", norm):
                norm += "/"
        return f"workspace:{norm.lower()}"

    return "general"


def normalize_action_signature(action: str) -> str:
    """Normalize an action string by stripping volatile IDs, hashes, and line suffixes."""
    if not action:
        return ""

    text = str(action)
    text = _UUID_RE.sub("<uuid>", text)
    text = _HEX_PREFIX_RE.sub("<hex>", text)
    text = _HEX_LONG_RE.sub("<hex>", text)

    def _strip_file_line(match: re.Match[str]) -> str:
        prefix = match.group(1)
        start = match.start()
        window = text[max(0, start - 16) : match.end()]
        if "://" in window:
            return match.group(0)
        return prefix

    text = _FILE_LINE_COL_RE.sub(_strip_file_line, text)
    text = _TRAILING_LINE_COL_RE.sub("", text)
    return " ".join(text.split())


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize mixed English/code and CJK text into ASCII tokens + CJK 1/2-grams."""
    if not text:
        return []

    lowered = str(text).lower()
    tokens: list[str] = []
    for match in _MIXED_SEGMENT_RE.finditer(lowered):
        seg = match.group(0)
        first_ord = ord(seg[0])
        if 0x4E00 <= first_ord <= 0x9FFF:
            for ch in seg:
                tokens.append(ch)
            for idx in range(len(seg) - 1):
                tokens.append(seg[idx : idx + 2])
        else:
            tokens.append(seg)
    return tokens


def _ngram_set(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


class JitRLEngine:
    """SQLite-backed JitRL memory, retrieval, and advantage-based action ranker."""

    def __init__(
        self,
        data_dir: Optional[str] = None,
        gamma: float = 0.90,
        exploration_rate: float = 0.65,
        exploration_alpha: float = 1.0,
    ) -> None:
        self.data_dir = data_dir or get_data_dir()
        os.makedirs(self.data_dir, exist_ok=True)
        self.gamma = float(gamma)
        self.exploration_rate = float(exploration_rate)
        self.exploration_alpha = float(exploration_alpha)
        self.db_path = os.path.join(self.data_dir, "jitrl.db")
        self.jsonl_path = os.path.join(self.data_dir, "episodes.jsonl")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS episodes (
                        episode_id TEXT PRIMARY KEY,
                        domain TEXT,
                        episode_number INTEGER,
                        task_goal TEXT,
                        final_score REAL,
                        success INTEGER,
                        num_steps INTEGER,
                        created_at TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS steps (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        episode_id TEXT,
                        domain TEXT,
                        step_index INTEGER,
                        task_goal TEXT,
                        history_context TEXT,
                        state TEXT,
                        action TEXT,
                        normalized_action TEXT,
                        reward REAL,
                        discounted_reward REAL,
                        reasoning TEXT,
                        url TEXT,
                        error TEXT,
                        success INTEGER,
                        created_at TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS guiding_prompts (
                        domain TEXT PRIMARY KEY,
                        prompt TEXT,
                        history_json TEXT,
                        updated_at TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hook_state (
                        key TEXT PRIMARY KEY,
                        value_json TEXT,
                        updated_at TEXT
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_episodes_domain ON episodes(domain)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_steps_domain_id ON steps(domain, id)"
                )
        finally:
            conn.close()

    def _get_guiding_prompt_text(self, domain: str) -> str:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT prompt FROM guiding_prompts WHERE domain = ?", (domain,)
            ).fetchone()
            return str(row["prompt"]) if row and row["prompt"] else ""
        finally:
            conn.close()

    def get_hook_state(self, key: str, default: Any = None) -> Any:
        """Read a JSON-serialized value from the persistent hook_state table."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT value_json FROM hook_state WHERE key = ?", (str(key),)
            ).fetchone()
            if row is None:
                return default
            try:
                return json.loads(row["value_json"])
            except (TypeError, json.JSONDecodeError):
                return default
        finally:
            conn.close()

    def set_hook_state(self, key: str, value: Any) -> None:
        """Persist a JSON-serializable value into the hook_state table."""
        now = _utc_now_iso()
        payload = json.dumps(value, ensure_ascii=False)
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO hook_state (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (str(key), payload, now),
                )
        finally:
            conn.close()

    def update_guiding_prompt(
        self, domain: str, guiding_prompt: str, reason: str = ""
    ) -> dict[str, Any]:
        """Store or update the domain guiding prompt and append to its revision history."""
        norm_domain = infer_domain(explicit_domain=domain)
        prompt_text = (guiding_prompt or "").strip()
        reason_text = (reason or "").strip()
        now = _utc_now_iso()

        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT history_json FROM guiding_prompts WHERE domain = ?",
                    (norm_domain,),
                ).fetchone()
                history: list[dict[str, Any]] = []
                if row and row["history_json"]:
                    try:
                        parsed = json.loads(row["history_json"])
                        if isinstance(parsed, list):
                            history = parsed
                    except json.JSONDecodeError:
                        history = []

                history.append(
                    {
                        "prompt": prompt_text,
                        "reason": reason_text,
                        "updated_at": now,
                    }
                )
                history = history[-50:]

                conn.execute(
                    """
                    INSERT INTO guiding_prompts (domain, prompt, history_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(domain) DO UPDATE SET
                        prompt = excluded.prompt,
                        history_json = excluded.history_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        norm_domain,
                        prompt_text,
                        json.dumps(history, ensure_ascii=False),
                        now,
                    ),
                )
        finally:
            conn.close()

        return {
            "domain": norm_domain,
            "guiding_prompt": prompt_text,
            "updated_at": now,
            "reason": reason_text,
        }

    def record_episode(
        self,
        domain: str,
        task_goal: str,
        steps: list[dict[str, Any]],
        final_score: float = 0.0,
        success: bool = True,
        lesson_learned: Optional[str] = None,
        recommended_prompt: Optional[str] = None,
        episode_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Store an episode and its discounted step returns, updating guiding prompt if provided."""
        norm_domain = infer_domain(explicit_domain=domain)
        ep_id = (episode_id or "").strip() or str(uuid.uuid4())
        goal_text = str(task_goal or "")
        score_val = float(final_score)
        success_bool = bool(success)
        now = _utc_now_iso()

        raw_steps = list(steps or [])
        parsed_steps: list[dict[str, Any]] = []
        raw_rewards: list[Optional[float]] = []

        for step in raw_steps:
            if not isinstance(step, dict):
                continue
            action_str = str(step.get("action") or "")
            norm_action = (
                str(step.get("normalized_action") or "").strip()
                or normalize_action_signature(action_str)
            )
            r_raw = step.get("reward")
            r_val = float(r_raw) if r_raw is not None else None
            raw_rewards.append(r_val)
            parsed_steps.append(
                {
                    "state": str(step.get("state") or ""),
                    "action": action_str,
                    "normalized_action": norm_action,
                    "reasoning": str(step.get("reasoning") or ""),
                    "url": str(step.get("url") or ""),
                    "error": str(step.get("error") or ""),
                    "history_context": str(step.get("history_context") or ""),
                }
            )

        num_steps = len(parsed_steps)
        rewards: list[float] = []
        if num_steps > 0:
            all_none_or_zero = all(
                (r is None or r == 0.0) for r in raw_rewards
            )
            if all_none_or_zero:
                for ps in parsed_steps:
                    rewards.append(-1.0 if ps["error"].strip() else 0.0)
                terminal_delta = (1.0 if success_bool else -1.0) + 0.1 * score_val
                rewards[-1] += terminal_delta
                if parsed_steps[-1]["error"].strip() and not success_bool:
                    rewards[-1] = min(rewards[-1], -1.0)
            else:
                rewards = [float(r) if r is not None else 0.0 for r in raw_rewards]

        discounted_rewards = [0.0] * num_steps
        running_return = 0.0
        for idx in range(num_steps - 1, -1, -1):
            running_return = rewards[idx] + self.gamma * running_return
            discounted_rewards[idx] = running_return

        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT COALESCE(MAX(episode_number), 0) AS max_ep FROM episodes WHERE domain = ?",
                    (norm_domain,),
                ).fetchone()
                episode_number = int(row["max_ep"]) + 1 if row else 1

                conn.execute(
                    "DELETE FROM steps WHERE episode_id = ?",
                    (ep_id,),
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO episodes (
                        episode_id, domain, episode_number, task_goal,
                        final_score, success, num_steps, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ep_id,
                        norm_domain,
                        episode_number,
                        goal_text,
                        score_val,
                        int(success_bool),
                        num_steps,
                        now,
                    ),
                )

                step_rows = [
                    (
                        ep_id,
                        norm_domain,
                        idx,
                        goal_text,
                        ps["history_context"],
                        ps["state"],
                        ps["action"],
                        ps["normalized_action"],
                        rewards[idx],
                        discounted_rewards[idx],
                        ps["reasoning"],
                        ps["url"],
                        ps["error"],
                        int(success_bool),
                        now,
                    )
                    for idx, ps in enumerate(parsed_steps)
                ]
                if step_rows:
                    conn.executemany(
                        """
                        INSERT INTO steps (
                            episode_id, domain, step_index, task_goal,
                            history_context, state, action, normalized_action,
                            reward, discounted_reward, reasoning, url,
                            error, success, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        step_rows,
                    )
        finally:
            conn.close()

        audit_record = {
            "episode_id": ep_id,
            "domain": norm_domain,
            "episode_number": episode_number,
            "task_goal": goal_text,
            "final_score": score_val,
            "success": success_bool,
            "num_steps": num_steps,
            "lesson_learned": lesson_learned,
            "recommended_prompt": recommended_prompt,
            "created_at": now,
            "steps": [
                {
                    "step_index": idx,
                    "state": ps["state"],
                    "action": ps["action"],
                    "normalized_action": ps["normalized_action"],
                    "reward": rewards[idx],
                    "discounted_reward": discounted_rewards[idx],
                    "reasoning": ps["reasoning"],
                    "url": ps["url"],
                    "error": ps["error"],
                    "history_context": ps["history_context"],
                }
                for idx, ps in enumerate(parsed_steps)
            ],
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(audit_record, ensure_ascii=False) + "\n")

        guiding_prompt = ""
        if recommended_prompt and recommended_prompt.strip():
            updated = self.update_guiding_prompt(
                norm_domain, recommended_prompt.strip(), reason="episode_update"
            )
            guiding_prompt = updated["guiding_prompt"]
        elif lesson_learned and lesson_learned.strip():
            existing = self._get_guiding_prompt_text(norm_domain)
            bullet = f"- {lesson_learned.strip()}"
            lines = [ln for ln in existing.splitlines() if ln.strip()] if existing else []
            if bullet not in lines and lesson_learned.strip() not in existing:
                lines.append(bullet)
            while len("\n".join(lines)) > 1200 and len(lines) > 1:
                lines.pop(0)
            merged = "\n".join(lines)
            if len(merged) > 1200:
                merged = merged[:1197].rstrip() + "..."
            updated = self.update_guiding_prompt(
                norm_domain, merged, reason="lesson_learned"
            )
            guiding_prompt = updated["guiding_prompt"]
        else:
            guiding_prompt = self._get_guiding_prompt_text(norm_domain)

        return {
            "episode_id": ep_id,
            "domain": norm_domain,
            "episode_number": episode_number,
            "steps_stored": num_steps,
            "guiding_prompt": guiding_prompt,
        }

    def retrieve_similar(
        self,
        domain: str,
        state: str,
        goal: str = "",
        history_context: str = "",
        top_k: int = 8,
        similarity_threshold: float = 0.20,
    ) -> list[dict[str, Any]]:
        """Retrieve the most similar stored steps using hybrid Okapi BM25 + n-gram Jaccard."""
        norm_domain = infer_domain(explicit_domain=domain)
        query_text = f"{goal or ''}\n{history_context or ''}\n{state or ''}"
        query_tokens = tokenize_mixed(query_text)
        if not query_tokens or top_k <= 0:
            return []

        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT task_goal, history_context, state, action, normalized_action,
                       discounted_reward, reasoning, error, success
                FROM steps
                WHERE domain = ?
                ORDER BY id DESC
                LIMIT 2000
                """,
                (norm_domain,),
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            return []

        doc_tokens_list: list[list[str]] = []
        doc_tf_list: list[collections.Counter[str]] = []
        df: collections.Counter[str] = collections.Counter()
        total_len = 0

        for row in rows:
            doc_text = (
                f"{row['task_goal'] or ''}\n"
                f"{row['history_context'] or ''}\n"
                f"{row['state'] or ''}"
            )
            tokens = tokenize_mixed(doc_text)
            doc_tokens_list.append(tokens)
            tf = collections.Counter(tokens)
            doc_tf_list.append(tf)
            total_len += len(tokens)
            for term in tf.keys():
                df[term] += 1

        n_docs = len(rows)
        if total_len == 0:
            return []
        avgdl = total_len / n_docs

        k1 = 1.5
        b = 0.75
        unique_query_tokens = list(dict.fromkeys(query_tokens))
        idf: dict[str, float] = {}
        for term in unique_query_tokens:
            doc_freq = df.get(term, 0)
            idf[term] = math.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)

        query_set_1 = set(query_tokens)
        query_ng2 = _ngram_set(query_tokens, 2)
        query_ng3 = _ngram_set(query_tokens, 3)

        matches: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            doc_tokens = doc_tokens_list[idx]
            dl = len(doc_tokens)
            if dl == 0:
                continue

            tf = doc_tf_list[idx]
            bm25_raw = 0.0
            denom_norm = k1 * (1.0 - b + b * (dl / avgdl))
            for term in unique_query_tokens:
                freq = tf.get(term, 0)
                if freq > 0:
                    bm25_raw += idf[term] * ((freq * (k1 + 1.0)) / (freq + denom_norm))

            bm25_norm = (bm25_raw / (bm25_raw + 2.0)) if bm25_raw > 0.0 else 0.0

            if len(query_tokens) >= 2 and dl >= 2:
                doc_ng2 = _ngram_set(doc_tokens, 2)
                j2 = _jaccard(query_ng2, doc_ng2)
                doc_ng3 = _ngram_set(doc_tokens, 3)
                if query_ng3 or doc_ng3:
                    j3 = _jaccard(query_ng3, doc_ng3)
                    ngram_jaccard = 0.5 * j2 + 0.5 * j3
                else:
                    ngram_jaccard = j2
            else:
                ngram_jaccard = _jaccard(query_set_1, set(doc_tokens))

            similarity = max(0.0, min(1.0, 0.65 * bm25_norm + 0.35 * ngram_jaccard))
            if similarity >= similarity_threshold:
                matches.append(
                    {
                        "similarity": round(similarity, 6),
                        "discounted_reward": float(row["discounted_reward"]),
                        "action": str(row["action"] or ""),
                        "normalized_action": str(row["normalized_action"] or ""),
                        "state": str(row["state"] or ""),
                        "task_goal": str(row["task_goal"] or ""),
                        "reasoning": str(row["reasoning"] or ""),
                        "error": str(row["error"] or ""),
                        "success": bool(row["success"]),
                    }
                )

        matches.sort(
            key=lambda item: (item["similarity"], item["discounted_reward"]),
            reverse=True,
        )
        return matches[:top_k]

    def _calculate_exploration_prob(
        self, action_rewards: dict[str, list[float]]
    ) -> float:
        """Adaptive exploration probability mirroring Jericho/src/jitrl_agent.py."""
        if not action_rewards:
            return 0.8

        confidences: list[float] = []
        for rewards in action_rewards.values():
            n_samples = len(rewards)
            if n_samples < 2:
                continue
            mean_reward = statistics.mean(rewards)
            std_reward = statistics.pstdev(rewards)
            cv = (std_reward / mean_reward) if mean_reward > 0.0 else float("inf")
            perf = max(0.0, mean_reward)
            stab = 1.0 / (1.0 + cv)
            sample_conf = max(n_samples / 4.0, 1.0)
            conf = ((perf * stab) ** self.exploration_rate) * sample_conf
            confidences.append(conf)

        if not confidences:
            return 0.8

        max_conf = max(confidences)
        exploration_prob = 1.0 / (1.0 + max_conf)
        return max(0.05, min(0.80, exploration_prob))

    def _get_episode_count(self, domain: str) -> int:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM episodes WHERE domain = ?", (domain,)
            ).fetchone()
            return int(row["cnt"]) if row else 0
        finally:
            conn.close()

    def rank_actions(
        self,
        domain: str,
        state: str,
        goal: str,
        candidates: list[dict[str, Any]],
        history_context: str = "",
        top_k: int = 8,
        similarity_threshold: float = 0.20,
        inject_memory_actions: bool = True,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        """Rank candidate actions using JitRL trajectory advantage + adaptive exploration."""
        norm_domain = infer_domain(explicit_domain=domain)
        working_candidates: list[dict[str, Any]] = []
        candidate_norm_set: set[str] = set()

        for idx, cand in enumerate(candidates or []):
            if not isinstance(cand, dict):
                continue
            action_str = str(cand.get("action") or "")
            norm_act = (
                str(cand.get("normalized_action") or "").strip()
                or normalize_action_signature(action_str)
            )
            confidence = float(cand.get("confidence", 50.0))
            prior_prob = max(0.0, min(100.0, confidence)) / 100.0
            working_candidates.append(
                {
                    "action": action_str,
                    "normalized_action": norm_act,
                    "confidence": confidence,
                    "prior_prob": prior_prob,
                    "reasoning": str(cand.get("reasoning") or ""),
                    "from_memory": False,
                    "original_index": idx,
                }
            )
            candidate_norm_set.add(norm_act)

        nearest = self.retrieve_similar(
            domain=norm_domain,
            state=state,
            goal=goal,
            history_context=history_context,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

        action_rewards: dict[str, list[float]] = {}
        action_to_raw: dict[str, str] = {}
        action_best_key: dict[str, tuple[float, float]] = {}

        for item in nearest:
            norm_act = item["normalized_action"] or normalize_action_signature(
                item["action"]
            )
            dr = float(item["discounted_reward"])
            sim = float(item["similarity"])
            action_rewards.setdefault(norm_act, []).append(dr)
            key = (dr, sim)
            if norm_act not in action_best_key or key > action_best_key[norm_act]:
                action_best_key[norm_act] = key
                action_to_raw[norm_act] = item["action"]

        if inject_memory_actions:
            for norm_act, rewards in action_rewards.items():
                if norm_act not in candidate_norm_set and rewards:
                    if statistics.mean(rewards) > 0.0:
                        working_candidates.append(
                            {
                                "action": action_to_raw.get(norm_act, norm_act),
                                "normalized_action": norm_act,
                                "confidence": 0.0,
                                "prior_prob": 0.0,
                                "reasoning": "Injected from positive past experience",
                                "from_memory": True,
                                "original_index": -1,
                            }
                        )
                        candidate_norm_set.add(norm_act)

        exploration_prob = self._calculate_exploration_prob(action_rewards)
        action_avg_rewards: dict[str, float] = {
            na: statistics.mean(rews) for na, rews in action_rewards.items() if rews
        }
        all_rewards = [r for rews in action_rewards.values() for r in rews]
        total_samples = len(all_rewards)
        baseline_reward = statistics.mean(all_rewards) if all_rewards else 0.0
        guiding_prompt = self._get_guiding_prompt_text(norm_domain)

        if not nearest:
            episode_weight = 1.0
            for cand in working_candidates:
                cand["avg_reward"] = 0.0
                cand["raw_advantage"] = 0.0
                cand["normalized_advantage"] = 0.0
                cand["sample_count"] = 0
                cand["corrected_score"] = cand["prior_prob"]
        else:
            episode_count = self._get_episode_count(norm_domain)
            episode_weight = min(1.0 + (episode_count / 50.0) * 0.5, 1.5)

            new_actions_added = False
            for cand in working_candidates:
                na = cand["normalized_action"]
                if na not in action_avg_rewards:
                    ucb_val = baseline_reward + (
                        self.exploration_alpha / max(total_samples, 1)
                    )
                    if deterministic:
                        action_avg_rewards[na] = exploration_prob * ucb_val
                    else:
                        if random.random() < exploration_prob:
                            action_avg_rewards[na] = ucb_val
                        else:
                            action_avg_rewards[na] = 0.0
                    new_actions_added = True

            if new_actions_added and action_avg_rewards:
                baseline_reward = statistics.mean(action_avg_rewards.values())

            action_advantages = {
                na: avg - baseline_reward for na, avg in action_avg_rewards.items()
            }
            adv_values = list(action_advantages.values())
            positive_advs = [adv for adv in adv_values if adv > 0.0]

            if positive_advs:
                max_pos = max(positive_advs)
                normalized_advantages = {
                    na: max(-1.0, min(1.0, adv / max_pos))
                    for na, adv in action_advantages.items()
                }
            else:
                max_neg_abs = abs(min(adv_values)) if adv_values else 0.0
                if max_neg_abs > 0.0:
                    normalized_advantages = {
                        na: max(-1.0, min(1.0, adv / max_neg_abs))
                        for na, adv in action_advantages.items()
                    }
                else:
                    normalized_advantages = {na: 0.0 for na in action_advantages}

            for cand in working_candidates:
                na = cand["normalized_action"]
                norm_adv = normalized_advantages.get(na, 0.0)
                cand["avg_reward"] = round(action_avg_rewards.get(na, 0.0), 6)
                cand["raw_advantage"] = round(action_advantages.get(na, 0.0), 6)
                cand["normalized_advantage"] = round(norm_adv, 6)
                cand["sample_count"] = len(action_rewards.get(na, []))
                cand["corrected_score"] = round(
                    cand["prior_prob"] + episode_weight * norm_adv, 6
                )

        working_candidates.sort(
            key=lambda c: (
                c["corrected_score"],
                c["prior_prob"],
                -(c["original_index"] if c["original_index"] >= 0 else 10**9),
            ),
            reverse=True,
        )

        recommended_action = working_candidates[0]["action"] if working_candidates else ""
        recommended_index = (
            working_candidates[0]["original_index"] if working_candidates else -1
        )

        return {
            "domain": norm_domain,
            "recommended_action": recommended_action,
            "recommended_index": recommended_index,
            "exploration_prob": round(exploration_prob, 6),
            "episode_weight": round(episode_weight, 6),
            "baseline_reward": round(baseline_reward, 6),
            "matched_trajectories": len(nearest),
            "guiding_prompt": guiding_prompt,
            "ranked_candidates": working_candidates,
        }

    def summarize_experience_for_prompt(
        self,
        domain: str,
        state: str,
        goal: str = "",
        top_k: int = 6,
        similarity_threshold: float = 0.30,
    ) -> dict[str, Any]:
        """Summarize relevant prior experience and guiding prompt into concise markdown."""
        norm_domain = infer_domain(explicit_domain=domain)
        matches = self.retrieve_similar(
            domain=norm_domain,
            state=state,
            goal=goal,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

        grouped: dict[str, dict[str, Any]] = {}
        for item in matches:
            norm_act = item["normalized_action"] or normalize_action_signature(
                item["action"]
            )
            entry = grouped.setdefault(
                norm_act,
                {
                    "action": item["action"],
                    "normalized_action": norm_act,
                    "rewards": [],
                    "error": "",
                },
            )
            entry["rewards"].append(float(item["discounted_reward"]))
            if not entry["error"] and item["error"]:
                entry["error"] = item["error"].strip()[:120]

        positive_actions: list[dict[str, Any]] = []
        negative_traps: list[dict[str, Any]] = []

        for entry in grouped.values():
            mean_reward = statistics.mean(entry["rewards"])
            count = len(entry["rewards"])
            if mean_reward >= 0.25:
                positive_actions.append(
                    {
                        "action": entry["action"],
                        "normalized_action": entry["normalized_action"],
                        "mean_reward": round(mean_reward, 4),
                        "count": count,
                    }
                )
            elif mean_reward <= -0.25:
                negative_traps.append(
                    {
                        "action": entry["action"],
                        "normalized_action": entry["normalized_action"],
                        "mean_reward": round(mean_reward, 4),
                        "count": count,
                        "error": entry["error"],
                    }
                )

        positive_actions.sort(
            key=lambda x: (x["mean_reward"], x["count"]), reverse=True
        )
        positive_actions = positive_actions[:3]

        negative_traps.sort(key=lambda x: (x["mean_reward"], -x["count"]))
        negative_traps = negative_traps[:3]

        guiding_prompt = self._get_guiding_prompt_text(norm_domain)
        has_guidance = bool(guiding_prompt or positive_actions or negative_traps)

        formatted_markdown = ""
        if has_guidance:
            parts: list[str] = [f"### JitRL Guidance ({norm_domain})"]
            if guiding_prompt:
                gp_snippet = guiding_prompt.strip()
                if len(gp_snippet) > 450:
                    gp_snippet = gp_snippet[:447].rstrip() + "..."
                parts.append(f"**Guiding Prompt:**\n{gp_snippet}")
            if positive_actions:
                pos_lines = ["**High-Advantage Actions:**"]
                for item in positive_actions:
                    pos_lines.append(
                        f"- `{item['action'][:100]}` (avg return {item['mean_reward']:+.2f}, n={item['count']})"
                    )
                parts.append("\n".join(pos_lines))
            if negative_traps:
                neg_lines = ["**Failure Traps to Avoid:**"]
                for item in negative_traps:
                    err_part = f" — err: {item['error'][:80]}" if item["error"] else ""
                    neg_lines.append(
                        f"- `{item['action'][:100]}` (avg return {item['mean_reward']:+.2f}, n={item['count']}){err_part}"
                    )
                parts.append("\n".join(neg_lines))

            formatted_markdown = "\n\n".join(parts)
            if len(formatted_markdown) > 1200:
                formatted_markdown = formatted_markdown[:1197].rstrip() + "..."

        return {
            "has_guidance": has_guidance,
            "domain": norm_domain,
            "guiding_prompt": guiding_prompt,
            "positive_actions": positive_actions,
            "negative_traps": negative_traps,
            "formatted_markdown": formatted_markdown,
        }

    def get_stats(
        self,
        domain: Optional[str] = None,
        clear_domain: Optional[str] = None,
        confirm_clear: bool = False,
    ) -> dict[str, Any]:
        """Return memory statistics by domain, optionally clearing a domain when confirmed."""
        clear_result: Optional[dict[str, Any]] = None
        conn = self._connect()
        try:
            if clear_domain and clear_domain.strip():
                norm_clear = infer_domain(explicit_domain=clear_domain)
                if confirm_clear:
                    with conn:
                        cur_steps = conn.execute(
                            "DELETE FROM steps WHERE domain = ?", (norm_clear,)
                        )
                        cur_eps = conn.execute(
                            "DELETE FROM episodes WHERE domain = ?", (norm_clear,)
                        )
                        cur_gp = conn.execute(
                            "DELETE FROM guiding_prompts WHERE domain = ?",
                            (norm_clear,),
                        )
                    clear_result = {
                        "cleared": True,
                        "domain": norm_clear,
                        "episodes_deleted": cur_eps.rowcount,
                        "steps_deleted": cur_steps.rowcount,
                        "guiding_prompts_deleted": cur_gp.rowcount,
                    }
                else:
                    clear_result = {
                        "cleared": False,
                        "domain": norm_clear,
                        "message": "Set confirm_clear=True to permanently delete domain data.",
                    }

            filter_domain = (
                infer_domain(explicit_domain=domain)
                if domain and domain.strip()
                else None
            )

            if filter_domain:
                ep_rows = conn.execute(
                    """
                    SELECT domain,
                           COUNT(*) AS episodes,
                           SUM(CASE WHEN success != 0 THEN 1 ELSE 0 END) AS successes,
                           AVG(final_score) AS avg_score,
                           MAX(created_at) AS last_episode_at
                    FROM episodes
                    WHERE domain = ?
                    GROUP BY domain
                    """,
                    (filter_domain,),
                ).fetchall()
                step_rows = conn.execute(
                    "SELECT domain, COUNT(*) AS steps FROM steps WHERE domain = ? GROUP BY domain",
                    (filter_domain,),
                ).fetchall()
                gp_rows = conn.execute(
                    "SELECT domain, prompt, updated_at FROM guiding_prompts WHERE domain = ?",
                    (filter_domain,),
                ).fetchall()
            else:
                ep_rows = conn.execute(
                    """
                    SELECT domain,
                           COUNT(*) AS episodes,
                           SUM(CASE WHEN success != 0 THEN 1 ELSE 0 END) AS successes,
                           AVG(final_score) AS avg_score,
                           MAX(created_at) AS last_episode_at
                    FROM episodes
                    GROUP BY domain
                    ORDER BY episodes DESC, domain ASC
                    """
                ).fetchall()
                step_rows = conn.execute(
                    "SELECT domain, COUNT(*) AS steps FROM steps GROUP BY domain"
                ).fetchall()
                gp_rows = conn.execute(
                    "SELECT domain, prompt, updated_at FROM guiding_prompts"
                ).fetchall()
        finally:
            conn.close()

        step_map = {str(r["domain"]): int(r["steps"]) for r in step_rows}
        gp_map = {
            str(r["domain"]): {
                "prompt": str(r["prompt"] or ""),
                "updated_at": str(r["updated_at"] or ""),
            }
            for r in gp_rows
        }

        domains_summary: dict[str, dict[str, Any]] = {}
        total_episodes = 0
        total_steps = 0

        for r in ep_rows:
            d = str(r["domain"])
            ep_cnt = int(r["episodes"])
            st_cnt = step_map.get(d, 0)
            total_episodes += ep_cnt
            total_steps += st_cnt
            gp_info = gp_map.get(d)
            domains_summary[d] = {
                "episodes": ep_cnt,
                "steps": st_cnt,
                "successes": int(r["successes"] or 0),
                "avg_score": round(float(r["avg_score"] or 0.0), 4),
                "last_episode_at": str(r["last_episode_at"] or ""),
                "has_guiding_prompt": bool(gp_info and gp_info["prompt"]),
            }

        for d, gp_info in gp_map.items():
            if d not in domains_summary:
                st_cnt = step_map.get(d, 0)
                total_steps += st_cnt
                domains_summary[d] = {
                    "episodes": 0,
                    "steps": st_cnt,
                    "successes": 0,
                    "avg_score": 0.0,
                    "last_episode_at": "",
                    "has_guiding_prompt": bool(gp_info["prompt"]),
                }

        result: dict[str, Any] = {
            "data_dir": self.data_dir,
            "db_path": self.db_path,
            "jsonl_path": self.jsonl_path,
            "total_episodes": total_episodes,
            "total_steps": total_steps,
            "domains": domains_summary,
        }
        if clear_result is not None:
            result["clear_result"] = clear_result
        return result
