"""Integration and unit tests for the JitRL Antigravity plugin."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, PLUGIN_ROOT)

from server.core import DEFAULT_DATA_DIR, JitRLEngine, infer_domain  # noqa: E402
from server import mcp_server  # noqa: E402


EXPECTED_PLUGIN_KEYS = {
    "name",
    "displayName",
    "version",
    "author",
    "description",
    "logo",
    "homepage",
    "repository",
    "suggestedPrompts",
}

EXPECTED_MCP_TOOLS = {
    "jitrl_rank_actions",
    "jitrl_record_episode",
    "jitrl_retrieve_experience",
    "jitrl_update_guiding_prompt",
    "jitrl_stats",
}


class TestPluginConfigAndContracts(unittest.TestCase):
    """Verify cross-platform portability, plugin manifests, and config contracts."""

    def test_no_hardcoded_machine_paths(self) -> None:
        forbidden = [
            "Admin" + "istrator",
            "Python" + "313",
            "e:" + "\\" + "DevTools",
            "e:" + "\\\\" + "DevTools",
            "e:" + "/" + "devtools",
        ]
        violations: list[str] = []
        for dirpath, dirnames, filenames in os.walk(PLUGIN_ROOT):
            dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__")]
            for filename in filenames:
                file_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(file_path, PLUGIN_ROOT)
                try:
                    with open(file_path, "r", encoding="utf-8") as fh:
                        text = fh.read()
                except UnicodeDecodeError:
                    continue
                lowered = text.lower()
                for needle in forbidden:
                    if needle.lower() in lowered:
                        violations.append(f"{rel_path} matched forbidden string {needle!r}")

        self.assertEqual(
            violations,
            [],
            f"Hardcoded machine-specific paths found: {violations}",
        )

    def test_plugin_json_and_portable_configs(self) -> None:
        # 1. plugin.json
        plugin_json_path = os.path.join(PLUGIN_ROOT, "plugin.json")
        with open(plugin_json_path, "r", encoding="utf-8") as fh:
            plugin_data = json.loads(fh.read())

        self.assertIsInstance(plugin_data, dict)
        unknown_keys = set(plugin_data.keys()) - EXPECTED_PLUGIN_KEYS
        self.assertEqual(
            unknown_keys,
            set(),
            f"plugin.json contains disallowed top-level fields: {unknown_keys}",
        )
        self.assertEqual(plugin_data["name"], "jitrl")
        self.assertEqual(plugin_data["version"], "0.2.0")
        logo_rel = plugin_data.get("logo", "")
        self.assertTrue(logo_rel)
        self.assertTrue(
            os.path.isfile(os.path.join(PLUGIN_ROOT, logo_rel)),
            f"Referenced logo does not exist: {logo_rel}",
        )

        # 2. mcp_config.json
        mcp_config_path = os.path.join(PLUGIN_ROOT, "mcp_config.json")
        with open(mcp_config_path, "r", encoding="utf-8") as fh:
            mcp_data = json.loads(fh.read())

        server_cfg = mcp_data["mcpServers"]["jitrl-memory"]
        self.assertEqual(server_cfg["command"], "node")
        self.assertEqual(
            server_cfg["args"],
            [
                "${PLUGIN_ROOT}/scripts/run_py.mjs",
                "${PLUGIN_ROOT}/server/mcp_server.py",
            ],
        )
        self.assertNotIn("JITRL_DATA_DIR", server_cfg["env"])
        self.assertEqual(server_cfg["env"]["PYTHONIOENCODING"], "utf-8")
        self.assertEqual(server_cfg["env"]["PYTHONUTF8"], "1")

        # 3. hooks.json and deleted .cmd wrappers
        hooks_json_path = os.path.join(PLUGIN_ROOT, "hooks.json")
        with open(hooks_json_path, "r", encoding="utf-8") as fh:
            hooks_data = json.loads(fh.read())

        lifecycle = hooks_data["jitrl-lifecycle"]
        self.assertIn("PreInvocation", lifecycle)
        self.assertIn("Stop", lifecycle)
        self.assertEqual(
            lifecycle["PreInvocation"][0]["command"],
            "node ./scripts/run_py.mjs ./hooks/hook_runner.py pre_invocation",
        )
        self.assertEqual(
            lifecycle["Stop"][0]["command"],
            "node ./scripts/run_py.mjs ./hooks/hook_runner.py stop",
        )
        self.assertFalse(
            os.path.exists(os.path.join(PLUGIN_ROOT, "hooks", "pre_invocation.cmd")),
            "Legacy Windows hooks/pre_invocation.cmd must be deleted",
        )
        self.assertFalse(
            os.path.exists(os.path.join(PLUGIN_ROOT, "hooks", "stop.cmd")),
            "Legacy Windows hooks/stop.cmd must be deleted",
        )

        # 4. scripts/run_py.mjs
        launcher_path = os.path.join(PLUGIN_ROOT, "scripts", "run_py.mjs")
        self.assertTrue(os.path.isfile(launcher_path))
        with open(launcher_path, "r", encoding="utf-8") as fh:
            launcher_src = fh.read()
        self.assertIn("JITRL_PYTHON", launcher_src)
        self.assertIn("${PLUGIN_ROOT}", launcher_src)
        self.assertIn("PYTHONUTF8", launcher_src)
        self.assertIn("hook_runner.py", launcher_src)

        # 5. .gitignore
        gitignore_path = os.path.join(PLUGIN_ROOT, ".gitignore")
        self.assertTrue(os.path.isfile(gitignore_path))
        with open(gitignore_path, "r", encoding="utf-8") as fh:
            gitignore_text = fh.read()
        for expected_pattern in ("__pycache__/", "*.db", "*.db-wal", "*.db-shm", "episodes.jsonl"):
            self.assertIn(expected_pattern, gitignore_text)

        # 6. LICENSE
        license_path = os.path.join(PLUGIN_ROOT, "LICENSE")
        self.assertTrue(os.path.isfile(license_path))
        with open(license_path, "r", encoding="utf-8") as fh:
            license_text = fh.read()
        self.assertIn("MIT License", license_text)

        # 7. server/core.py DEFAULT_DATA_DIR uses expanduser("~")
        expected_default = os.path.join(
            os.path.expanduser("~"),
            ".gemini",
            "antigravity",
            "plugin_data",
            "jitrl",
        )
        self.assertEqual(DEFAULT_DATA_DIR, expected_default)


class TestJitRLEngine(unittest.TestCase):
    """Unit tests for JitRLEngine using isolated temporary JITRL_DATA_DIR."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.temp_dir = self._tmp.name
        self._env_patch = mock.patch.dict(
            os.environ,
            {"JITRL_DATA_DIR": self.temp_dir},
            clear=False,
        )
        self._env_patch.start()
        self.engine = JitRLEngine(gamma=0.90)

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_jitrl_engine_record_episode_discounted_returns_sqlite_wal_and_jsonl(self) -> None:
        self.assertEqual(self.engine.data_dir, self.temp_dir)

        res = self.engine.record_episode(
            domain="workspace:/projects/demo",
            task_goal="Fix UTF-8 build failure",
            steps=[
                {
                    "state": "initial build state",
                    "action": "run_command: build --legacy",
                    "reward": -1.0,
                    "error": "UnicodeDecodeError",
                },
                {
                    "state": "retrying with utf8 flag",
                    "action": "run_command: build --utf8",
                    "reward": 1.0,
                    "error": "",
                },
            ],
            final_score=1.0,
            success=True,
            lesson_learned="Always pass --utf8 flag on Windows.",
        )

        self.assertEqual(res["steps_stored"], 2)
        self.assertEqual(res["episode_number"], 1)

        # Verify SQLite WAL mode and stored backward discounted returns:
        # step 1: 1.0
        # step 0: -1.0 + 0.90 * 1.0 = -0.10
        conn = sqlite3.connect(self.engine.db_path)
        try:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(journal_mode).lower(), "wal")

            step_rows = conn.execute(
                "SELECT step_index, reward, discounted_reward, error FROM steps "
                "WHERE episode_id = ? ORDER BY step_index ASC",
                (res["episode_id"],),
            ).fetchall()
            self.assertEqual(len(step_rows), 2)
            self.assertAlmostEqual(step_rows[0][1], -1.0, places=6)
            self.assertAlmostEqual(step_rows[0][2], -0.1, places=6)
            self.assertEqual(step_rows[0][3], "UnicodeDecodeError")
            self.assertAlmostEqual(step_rows[1][1], 1.0, places=6)
            self.assertAlmostEqual(step_rows[1][2], 1.0, places=6)
        finally:
            conn.close()

        # Verify episodes.jsonl audit log
        self.assertTrue(os.path.isfile(self.engine.jsonl_path))
        with open(self.engine.jsonl_path, "r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["episode_id"], res["episode_id"])
        self.assertEqual(len(record["steps"]), 2)
        self.assertAlmostEqual(record["steps"][0]["discounted_reward"], -0.1, places=6)
        self.assertAlmostEqual(record["steps"][1]["discounted_reward"], 1.0, places=6)

    def test_jitrl_engine_retrieve_similar_english_and_chinese(self) -> None:
        domain = "workspace:/projects/i18n-app"
        self.engine.record_episode(
            domain=domain,
            task_goal="Resolve webpack memory limit crash during production bundle",
            steps=[
                {
                    "state": "node heap out of memory during webpack build",
                    "action": "run_command: NODE_OPTIONS=--max-old-space-size=4096 npm run build",
                    "reward": 1.0,
                }
            ],
            final_score=1.0,
            success=True,
        )
        self.engine.record_episode(
            domain=domain,
            task_goal="解决中文路径下单元测试乱码与编码报错问题",
            steps=[
                {
                    "state": "Windows 控制台 GBK 编码导致中文读取报错",
                    "action": "run_command: set PYTHONUTF8=1 && pytest",
                    "reward": 1.0,
                }
            ],
            final_score=1.0,
            success=True,
        )

        en_matches = self.engine.retrieve_similar(
            domain=domain,
            state="webpack heap out of memory crash",
            goal="fix webpack production bundle build",
            similarity_threshold=0.20,
        )
        self.assertTrue(len(en_matches) >= 1)
        self.assertIn("NODE_OPTIONS", en_matches[0]["action"])

        zh_matches = self.engine.retrieve_similar(
            domain=domain,
            state="中文路径单元测试编码报错",
            goal="修复中文乱码报错",
            similarity_threshold=0.20,
        )
        self.assertTrue(len(zh_matches) >= 1)
        self.assertIn("PYTHONUTF8=1", zh_matches[0]["action"])

        unrelated = self.engine.retrieve_similar(
            domain=domain,
            state="kubernetes helm chart ingress tls certificate",
            goal="deploy cluster",
            similarity_threshold=0.35,
        )
        self.assertEqual(unrelated, [])

    def test_jitrl_engine_rank_actions_flips_prior_and_injects_memory_action(self) -> None:
        domain = "workspace:/projects/rank-demo"
        state = "build failed with linker error on windows"
        goal = "compile native extension cleanly"

        bad_action = "run_command: pip install ."
        good_action = "run_command: pip install . --no-build-isolation"
        memory_action = "run_command: python -m pip install --use-pep517 ."

        # Seed historically failing action A and historically succeeding action B
        for _ in range(2):
            self.engine.record_episode(
                domain=domain,
                task_goal=goal,
                steps=[{"state": state, "action": bad_action, "reward": -1.0, "error": "linker error"}],
                final_score=-1.0,
                success=False,
            )
            self.engine.record_episode(
                domain=domain,
                task_goal=goal,
                steps=[{"state": state, "action": good_action, "reward": 1.0}],
                final_score=1.0,
                success=True,
            )

        # Part 1: Deterministic flip of confidence 85 (failing) -> confidence 45 (high reward)
        ranked_flip = self.engine.rank_actions(
            domain=domain,
            state=state,
            goal=goal,
            candidates=[
                {"action": bad_action, "confidence": 85, "reasoning": "Default command"},
                {"action": good_action, "confidence": 45, "reasoning": "Disable build isolation"},
            ],
            inject_memory_actions=False,
            deterministic=True,
        )
        self.assertEqual(ranked_flip["recommended_action"], good_action)
        self.assertEqual(ranked_flip["recommended_index"], 1)
        scores_by_act = {
            c["action"]: c["corrected_score"] for c in ranked_flip["ranked_candidates"]
        }
        self.assertGreater(scores_by_act[good_action], scores_by_act[bad_action])

        # Part 2: Seed a third positive-reward action C not in initial candidates and verify injection
        for _ in range(2):
            self.engine.record_episode(
                domain=domain,
                task_goal=goal,
                steps=[{"state": state, "action": memory_action, "reward": 1.5}],
                final_score=1.5,
                success=True,
            )

        ranked_injected = self.engine.rank_actions(
            domain=domain,
            state=state,
            goal=goal,
            candidates=[
                {"action": bad_action, "confidence": 85, "reasoning": "Default command"},
                {"action": good_action, "confidence": 45, "reasoning": "Disable build isolation"},
            ],
            inject_memory_actions=True,
            deterministic=True,
        )

        injected_entries = [
            c for c in ranked_injected["ranked_candidates"] if c.get("from_memory") is True
        ]
        self.assertTrue(
            any(c["action"] == memory_action for c in injected_entries),
            f"Expected {memory_action} to be injected with from_memory=True, got: {ranked_injected['ranked_candidates']}",
        )
        # Verify good_action still ranks ahead of bad_action
        order = [c["action"] for c in ranked_injected["ranked_candidates"]]
        self.assertLess(order.index(good_action), order.index(bad_action))

    def test_jitrl_engine_update_guiding_prompt_and_get_stats_safe_clear(self) -> None:
        domain = "web:example.com"
        gp = self.engine.update_guiding_prompt(
            domain=domain,
            guiding_prompt="Always dismiss the cookie banner before clicking login.",
            reason="Verified across 3 runs",
        )
        self.assertEqual(gp["domain"], domain)
        self.assertIn("cookie banner", gp["guiding_prompt"])

        self.engine.record_episode(
            domain=domain,
            task_goal="Login to portal",
            steps=[{"state": "login page", "action": "click #accept-cookies", "reward": 1.0}],
            final_score=1.0,
            success=True,
        )

        stats = self.engine.get_stats(domain=domain)
        self.assertEqual(stats["total_episodes"], 1)
        self.assertEqual(stats["total_steps"], 1)
        self.assertTrue(stats["domains"][domain]["has_guiding_prompt"])

        # Attempt clear WITHOUT confirm_clear=True -> must refuse
        refused = self.engine.get_stats(domain=domain, clear_domain=domain, confirm_clear=False)
        self.assertFalse(refused["clear_result"]["cleared"])
        self.assertEqual(refused["total_episodes"], 1)
        self.assertEqual(refused["total_steps"], 1)

        # Clear WITH confirm_clear=True -> must delete domain data
        cleared = self.engine.get_stats(domain=domain, clear_domain=domain, confirm_clear=True)
        self.assertTrue(cleared["clear_result"]["cleared"])
        self.assertEqual(cleared["clear_result"]["episodes_deleted"], 1)
        self.assertEqual(cleared["clear_result"]["steps_deleted"], 1)
        self.assertEqual(cleared["clear_result"]["guiding_prompts_deleted"], 1)
        self.assertEqual(cleared["total_episodes"], 0)
        self.assertEqual(cleared["total_steps"], 0)
        self.assertEqual(cleared["domains"], {})


class TestMcpServerTools(unittest.TestCase):
    """Test FastMCP tool functions and pure-stdlib JSON-RPC 2.0 fallback."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.temp_dir = self._tmp.name
        self._env_patch = mock.patch.dict(
            os.environ,
            {"JITRL_DATA_DIR": self.temp_dir},
            clear=False,
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_mcp_fastmcp_and_stdlib_jsonrpc_fallback(self) -> None:
        # Part 1: Verify Python callables and optional FastMCP registration
        for tool_name in EXPECTED_MCP_TOOLS:
            self.assertTrue(
                callable(getattr(mcp_server, tool_name, None)),
                f"Missing callable tool function on mcp_server: {tool_name}",
            )

        if mcp_server.mcp is not None:
            registered_tools = asyncio.run(mcp_server.mcp.list_tools())
            registered_names = {tool.name for tool in registered_tools}
            self.assertEqual(registered_names, EXPECTED_MCP_TOOLS)

        # Direct Python invocations of all 5 tool functions
        domain = "gui:sample-app"

        gp_data = json.loads(
            mcp_server.jitrl_update_guiding_prompt(
                domain=domain,
                guiding_prompt="Wait 500ms after opening modal dialog.",
                reason="UI race condition",
            )
        )
        self.assertEqual(gp_data["domain"], domain)
        self.assertIn("500ms", gp_data["guiding_prompt"])

        rec_data = json.loads(
            mcp_server.jitrl_record_episode(
                domain=domain,
                task_goal="Submit configuration modal",
                steps=[
                    {"state": "modal opening", "action": "click immediate", "reward": -1.0, "error": "element detached"},
                    {"state": "modal ready", "action": "wait 500ms then click confirm", "reward": 1.0},
                ],
                final_score=1.0,
                success=True,
                lesson_learned="Wait for modal animation to settle.",
            )
        )
        self.assertEqual(rec_data["steps_stored"], 2)
        self.assertTrue(rec_data["episode_id"])

        ret_data = json.loads(
            mcp_server.jitrl_retrieve_experience(
                domain=domain,
                state="modal opening",
                goal="Submit configuration modal",
                top_k=5,
                similarity_threshold=0.20,
            )
        )
        self.assertTrue(ret_data["has_guidance"])
        self.assertIn("matches", ret_data)
        self.assertGreaterEqual(len(ret_data["matches"]), 1)

        rank_data = json.loads(
            mcp_server.jitrl_rank_actions(
                domain=domain,
                state="modal opening",
                goal="Submit configuration modal",
                candidates=[
                    {"action": "click immediate", "confidence": 80, "reasoning": "Fastest"},
                    {"action": "wait 500ms then click confirm", "confidence": 40, "reasoning": "Safer"},
                ],
                deterministic=True,
            )
        )
        self.assertEqual(rank_data["recommended_action"], "wait 500ms then click confirm")
        self.assertGreaterEqual(len(rank_data["ranked_candidates"]), 2)

        stats_data = json.loads(mcp_server.jitrl_stats(domain=domain))
        self.assertEqual(stats_data["data_dir"], self.temp_dir)
        self.assertEqual(stats_data["total_episodes"], 1)
        self.assertEqual(stats_data["total_steps"], 2)

        # Part 2: Pure-stdlib JSON-RPC 2.0 request handler coverage
        init_resp = mcp_server._handle_jsonrpc_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            }
        )
        self.assertIsNotNone(init_resp)
        assert init_resp is not None
        self.assertEqual(init_resp["jsonrpc"], "2.0")
        self.assertEqual(init_resp["id"], 1)
        self.assertEqual(init_resp["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "jitrl-memory")
        self.assertEqual(init_resp["result"]["serverInfo"]["version"], "0.2.0")

        notif_resp = mcp_server._handle_jsonrpc_request(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        self.assertIsNone(notif_resp)

        ping_resp = mcp_server._handle_jsonrpc_request(
            {"jsonrpc": "2.0", "id": 2, "method": "ping"}
        )
        self.assertEqual(ping_resp, {"jsonrpc": "2.0", "id": 2, "result": {}})

        list_resp = mcp_server._handle_jsonrpc_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}
        )
        self.assertIsNotNone(list_resp)
        assert list_resp is not None
        listed_tools = list_resp["result"]["tools"]
        self.assertEqual(len(listed_tools), 5)
        self.assertEqual({t["name"] for t in listed_tools}, EXPECTED_MCP_TOOLS)

        rpc_domain = "gui:stdlib-rpc-app"

        def _call_tool_rpc(req_id: int, tool_name: str, arguments: dict) -> dict:
            resp = mcp_server._handle_jsonrpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }
            )
            self.assertIsNotNone(resp)
            assert resp is not None
            self.assertEqual(resp["jsonrpc"], "2.0")
            self.assertEqual(resp["id"], req_id)
            self.assertFalse(resp["result"]["isError"], f"RPC error for {tool_name}: {resp}")
            return json.loads(resp["result"]["content"][0]["text"])

        rpc_gp = _call_tool_rpc(
            10,
            "jitrl_update_guiding_prompt",
            {
                "domain": rpc_domain,
                "guiding_prompt": "Always verify button enabled before clicking submit.",
                "reason": "Avoid race condition",
            },
        )
        self.assertEqual(rpc_gp["domain"], rpc_domain)

        rpc_rec = _call_tool_rpc(
            11,
            "jitrl_record_episode",
            {
                "domain": rpc_domain,
                "task_goal": "Submit invoice form",
                "steps": [
                    {"state": "invoice form loading", "action": "click submit early", "reward": -1.0, "error": "disabled"},
                    {"state": "invoice form ready", "action": "wait enabled then click submit", "reward": 1.0},
                ],
                "final_score": 1.0,
                "success": True,
            },
        )
        self.assertEqual(rpc_rec["steps_stored"], 2)

        rpc_ret = _call_tool_rpc(
            12,
            "jitrl_retrieve_experience",
            {
                "domain": rpc_domain,
                "state": "invoice form loading",
                "goal": "Submit invoice form",
                "top_k": 5,
                "similarity_threshold": 0.20,
            },
        )
        self.assertTrue(rpc_ret["has_guidance"])
        self.assertGreaterEqual(len(rpc_ret["matches"]), 1)

        rpc_rank = _call_tool_rpc(
            13,
            "jitrl_rank_actions",
            {
                "domain": rpc_domain,
                "state": "invoice form loading",
                "goal": "Submit invoice form",
                "candidates": [
                    {"action": "click submit early", "confidence": 85, "reasoning": "Immediate"},
                    {"action": "wait enabled then click submit", "confidence": 40, "reasoning": "Wait first"},
                ],
                "deterministic": True,
            },
        )
        self.assertEqual(rpc_rank["recommended_action"], "wait enabled then click submit")

        rpc_stats = _call_tool_rpc(14, "jitrl_stats", {"domain": rpc_domain})
        self.assertEqual(rpc_stats["data_dir"], self.temp_dir)
        self.assertEqual(rpc_stats["total_episodes"], 1)
        self.assertEqual(rpc_stats["total_steps"], 2)


class TestCrossPlatformNodeLauncher(unittest.TestCase):
    """End-to-end tests of node scripts/run_py.mjs for hooks and stdlib MCP stdio."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.temp_dir = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_node_hook(self, mode: str, payload: dict) -> dict:
        env = os.environ.copy()
        env["JITRL_DATA_DIR"] = self.temp_dir
        raw_input = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        proc = subprocess.run(
            ["node", "./scripts/run_py.mjs", "./hooks/hook_runner.py", mode],
            input=raw_input,
            capture_output=True,
            cwd=PLUGIN_ROOT,
            env=env,
            timeout=20,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Hook mode={mode} exited with {proc.returncode}; stderr={proc.stderr.decode('utf-8', errors='replace')}",
        )
        stdout_text = proc.stdout.decode("utf-8", errors="strict").strip()
        self.assertTrue(stdout_text, f"Hook mode={mode} emitted empty stdout")
        return json.loads(stdout_text)

    def test_node_launcher_hooks_utf8_chinese(self) -> None:
        workspace_cwd = os.path.join(self.temp_dir, "mock-chinese-workspace")
        transcript_path = os.path.join(self.temp_dir, "transcript.jsonl")

        transcript_entries = [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "status": "DONE",
                "content": "<USER_REQUEST>\n修复中文编码报错并运行 pytest 测试\n</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {"CommandLine": json.dumps("pytest tests/test_encoding.py")},
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "status": "DONE",
                "content": (
                    "Command exited with code 1.\n"
                    "Command output:\n"
                    "UnicodeDecodeError: 'gbk' codec can't decode byte 0x80"
                ),
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {
                            "CommandLine": json.dumps(
                                "set PYTHONUTF8=1 && pytest tests/test_encoding.py"
                            )
                        },
                    }
                ],
            },
            {
                "step_index": 4,
                "type": "GENERIC",
                "status": "DONE",
                "content": (
                    "Command exited with code 0.\n"
                    "Command output:\n"
                    "3 passed in 0.18s"
                ),
            },
        ]

        with open(transcript_path, "w", encoding="utf-8") as fh:
            for entry in transcript_entries:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

        stop_payload = {
            "conversationId": "conv-stop-zh-001",
            "transcriptPath": transcript_path,
            "cwd": workspace_cwd,
            "terminationReason": "NO_TOOL_CALL",
        }

        # 1a. First stop hook invocation ingests the transcript and returns exact {"decision": ""}
        stop_out_1 = self._run_node_hook("stop", stop_payload)
        self.assertEqual(stop_out_1, {"decision": ""})

        engine = JitRLEngine(data_dir=self.temp_dir)
        domain = infer_domain(cwd=workspace_cwd)
        stats_after_1 = engine.get_stats(domain=domain)
        self.assertEqual(stats_after_1["total_episodes"], 1)
        self.assertEqual(stats_after_1["total_steps"], 2)

        # 1b. Second stop hook invocation on the same transcript must be idempotent
        stop_out_2 = self._run_node_hook("stop", stop_payload)
        self.assertEqual(stop_out_2, {"decision": ""})

        stats_after_2 = engine.get_stats(domain=domain)
        self.assertEqual(stats_after_2["total_episodes"], 1)
        self.assertEqual(stats_after_2["total_steps"], 2)

        # 2a. pre_invocation returns injectSteps schema for matching Chinese query in same workspace
        matching_query = "修复中文编码报错并运行 pytest 测试"
        pre_payload_match = {
            "conversationId": "conv-pre-zh-001",
            "lastUserInput": matching_query,
            "cwd": workspace_cwd,
        }
        pre_out_1 = self._run_node_hook("pre_invocation", pre_payload_match)
        self.assertEqual(set(pre_out_1.keys()), {"injectSteps"})
        self.assertIsInstance(pre_out_1["injectSteps"], list)
        self.assertEqual(len(pre_out_1["injectSteps"]), 1)
        step_obj = pre_out_1["injectSteps"][0]
        self.assertEqual(set(step_obj.keys()), {"systemMessage"})
        self.assertEqual(set(step_obj["systemMessage"].keys()), {"systemMessage"})
        injected_msg = step_obj["systemMessage"]["systemMessage"]
        self.assertIsInstance(injected_msg, str)
        self.assertIn("JitRL Guidance", injected_msg)
        self.assertIn("PYTHONUTF8=1", injected_msg)

        # 2b. Second pre_invocation call with same (conversationId, lastUserInput) deduplicates -> {}
        pre_out_2 = self._run_node_hook("pre_invocation", pre_payload_match)
        self.assertEqual(pre_out_2, {})

        # 2c. Unrelated Chinese query in the same workspace returns {}
        pre_payload_unrelated = {
            "conversationId": "conv-pre-zh-002",
            "lastUserInput": "请用动态规划解释背包问题的状态转移方程",
            "cwd": workspace_cwd,
        }
        pre_out_unrelated = self._run_node_hook("pre_invocation", pre_payload_unrelated)
        self.assertEqual(pre_out_unrelated, {})

    def test_node_launcher_mcp_stdio_stdlib_handshake(self) -> None:
        env = os.environ.copy()
        env["JITRL_DATA_DIR"] = self.temp_dir
        env["JITRL_FORCE_STDLIB_MCP"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        requests = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "jitrl-test-client", "version": "1.0.0"},
                },
            },
            {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "jitrl_stats", "arguments": {}},
            },
        ]
        stdin_payload = ("\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n").encode("utf-8")

        proc = subprocess.run(
            ["node", "./scripts/run_py.mjs", "${PLUGIN_ROOT}/server/mcp_server.py"],
            input=stdin_payload,
            capture_output=True,
            cwd=PLUGIN_ROOT,
            env=env,
            timeout=20,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"MCP stdio server exited with {proc.returncode}; stderr={proc.stderr.decode('utf-8', errors='replace')}",
        )

        stdout_lines = [
            line.strip()
            for line in proc.stdout.decode("utf-8", errors="strict").splitlines()
            if line.strip()
        ]
        self.assertEqual(
            len(stdout_lines),
            3,
            f"Expected 3 JSON-RPC responses (initialize, tools/list, tools/call), got {len(stdout_lines)}: {stdout_lines}",
        )

        responses = [json.loads(line) for line in stdout_lines]
        by_id = {resp["id"]: resp for resp in responses}
        self.assertEqual(set(by_id.keys()), {1, 2, 3})

        # Verify initialize response
        init_resp = by_id[1]
        self.assertEqual(init_resp["jsonrpc"], "2.0")
        self.assertEqual(init_resp["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "jitrl-memory")
        self.assertEqual(init_resp["result"]["serverInfo"]["version"], "0.2.0")

        # Verify tools/list response
        list_resp = by_id[2]
        self.assertEqual(list_resp["jsonrpc"], "2.0")
        tools = list_resp["result"]["tools"]
        self.assertEqual(len(tools), 5)
        self.assertEqual({t["name"] for t in tools}, EXPECTED_MCP_TOOLS)

        # Verify tools/call (jitrl_stats) response
        call_resp = by_id[3]
        self.assertEqual(call_resp["jsonrpc"], "2.0")
        self.assertFalse(call_resp["result"]["isError"])
        stats_payload = json.loads(call_resp["result"]["content"][0]["text"])
        self.assertEqual(stats_payload["data_dir"], self.temp_dir)
        self.assertEqual(stats_payload["total_episodes"], 0)
        self.assertEqual(stats_payload["total_steps"], 0)


if __name__ == "__main__":
    unittest.main()
