#!/usr/bin/env python3
"""JitRL lifecycle hook runner for PreInvocation and Stop hooks."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from typing import Any


ACTIONABLE_EXACT = frozenset(
    {
        "run_command",
        "edit_file",
        "write_file",
        "invoke_subagent",
        "call_mcp_tool",
    }
)
ACTIONABLE_PREFIXES = ("bd2_", "desktop_", "mcp_")
EXIT_CODE_RE = re.compile(r"Command exited with code ([1-9]\d*)")
ADDITIONAL_META_RE = re.compile(
    r"<ADDITIONAL_METADATA>[\s\S]*?</ADDITIONAL_METADATA>",
    re.IGNORECASE,
)
USER_REQUEST_TAG_RE = re.compile(r"</?USER_REQUEST>", re.IGNORECASE)


def _emit_json(data: dict[str, Any]) -> None:
    encoded = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


def _read_payload() -> dict[str, Any]:
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}


def _extract_cwd(payload: dict[str, Any]) -> str:
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip():
        return cwd.strip()
    workspace_paths = payload.get("workspacePaths")
    if isinstance(workspace_paths, list) and workspace_paths:
        first = workspace_paths[0]
        if isinstance(first, str):
            return first.strip()
    return ""


def _clean_user_goal(raw_text: str) -> str:
    if not raw_text:
        return ""
    cleaned = ADDITIONAL_META_RE.sub("", raw_text)
    cleaned = USER_REQUEST_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def _unwrap_arg(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return ""
    if (
        (stripped.startswith('"') and stripped.endswith('"'))
        or (stripped.startswith("{") and stripped.endswith("}"))
        or (stripped.startswith("[") and stripped.endswith("]"))
    ):
        try:
            return json.loads(stripped)
        except (json.JSONDecodeError, TypeError, ValueError):
            if stripped.startswith('"') and stripped.endswith('"') and len(stripped) >= 2:
                return stripped[1:-1]
    return value


def _compact_value(value: Any, limit: int = 80) -> str:
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    else:
        text = str(value)
    text = " ".join(text.split())
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _summarize_args(args: dict[str, Any], limit: int = 160) -> str:
    parts: list[str] = []
    for key, raw_val in args.items():
        val = _unwrap_arg(raw_val)
        parts.append(f"{key}={_compact_value(val, limit=60)}")
    joined = ", ".join(parts)
    return joined[:limit]


def _format_action(name: str, args: dict[str, Any]) -> str:
    if name == "run_command":
        cmd = str(_unwrap_arg(args.get("CommandLine", "")) or "")
        cmd = " ".join(cmd.split())
        return f"run_command: {cmd[:200]}"
    if name in ("edit_file", "write_file"):
        path = str(_unwrap_arg(args.get("Path", "")) or "").strip()
        return f"{name}: {path}"
    if name == "call_mcp_tool":
        server = str(_unwrap_arg(args.get("ServerName", "")) or "").strip()
        tool = str(_unwrap_arg(args.get("ToolName", "")) or "").strip()
        mcp_args = _unwrap_arg(args.get("Arguments", {}))
        if isinstance(mcp_args, dict):
            summary = _summarize_args(mcp_args, limit=140)
        else:
            summary = _compact_value(mcp_args, limit=140)
        return f"{server}.{tool}({summary})"
    return f"{name}({_summarize_args(args, limit=160)})"


def _is_jitrl_tool(name: str, args: dict[str, Any]) -> bool:
    if name.startswith("jitrl_"):
        return True
    if name == "call_mcp_tool":
        tool_name = str(_unwrap_arg(args.get("ToolName", "")) or "").strip()
        server_name = str(_unwrap_arg(args.get("ServerName", "")) or "").strip()
        if tool_name.startswith("jitrl_") or server_name == "jitrl-memory":
            return True
    return False


def _is_actionable_tool(name: str) -> bool:
    return name in ACTIONABLE_EXACT or name.startswith(ACTIONABLE_PREFIXES)


def _detect_failure_and_error(generic_step: dict[str, Any]) -> tuple[bool, str]:
    status = str(generic_step.get("status") or "")
    content = str(generic_step.get("content") or "")
    err_field = str(generic_step.get("error") or "").strip()

    status_err = status == "ERROR"
    exit_match = EXIT_CODE_RE.search(content)
    tb_index = content.find("Traceback (most recent call last):")
    has_tb = tb_index != -1

    if not (status_err or exit_match or has_tb):
        return False, ""

    snippet = ""
    if has_tb:
        snippet = content[tb_index:]
    elif exit_match:
        out_marker = "Command output:"
        marker_idx = content.find(out_marker, exit_match.start())
        if marker_idx != -1:
            after_marker = content[marker_idx + len(out_marker) :].strip()
            snippet = f"{exit_match.group(0)}: {after_marker}" if after_marker else content[exit_match.start() :]
        else:
            snippet = content[exit_match.start() :]
    elif err_field:
        snippet = err_field
    else:
        snippet = content

    snippet = " ".join(snippet.split())
    return True, snippet[:240]


def _handle_pre_invocation(payload: dict[str, Any]) -> dict[str, Any]:
    from server.core import JitRLEngine, infer_domain

    conversation_id = str(payload.get("conversationId") or "")
    last_user_input = str(payload.get("lastUserInput") or "").strip()
    cwd = _extract_cwd(payload)

    if not last_user_input:
        return {}

    input_hash = hashlib.sha256(
        (cwd + "||" + last_user_input).encode("utf-8")
    ).hexdigest()[:16]

    engine = JitRLEngine()
    state_key = "pre:" + conversation_id
    if engine.get_hook_state(state_key) == input_hash:
        return {}

    engine.set_hook_state(state_key, input_hash)

    domain = infer_domain(cwd=cwd)
    summary = engine.summarize_experience_for_prompt(
        domain=domain,
        state=cwd,
        goal=last_user_input,
        top_k=6,
        similarity_threshold=0.35,
    )
    if (
        isinstance(summary, dict)
        and summary.get("has_guidance")
        and summary.get("formatted_markdown")
    ):
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": str(summary["formatted_markdown"])
                    }
                }
            ]
        }
    return {}


def _read_transcript_entries(transcript_path: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with open(transcript_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(obj, dict):
                entries.append(obj)
    return entries


def _handle_stop(payload: dict[str, Any]) -> None:
    from server.core import JitRLEngine, infer_domain, normalize_action_signature

    conversation_id = str(payload.get("conversationId") or "")
    transcript_path = str(payload.get("transcriptPath") or "")
    cwd = _extract_cwd(payload)
    termination_reason = str(payload.get("terminationReason") or "")

    if not transcript_path or not os.path.isfile(transcript_path):
        return

    entries = _read_transcript_entries(transcript_path)
    if not entries:
        return

    engine = JitRLEngine()
    stop_key = "stop:" + conversation_id
    raw_last_step = engine.get_hook_state(stop_key, -1)
    try:
        last_step = int(raw_last_step)
    except (TypeError, ValueError):
        last_step = -1

    new_entries: list[dict[str, Any]] = []
    for entry in entries:
        idx = entry.get("step_index")
        if isinstance(idx, int) and not isinstance(idx, bool) and idx > last_step:
            new_entries.append(entry)

    if not new_entries:
        return

    max_step_index = max(entry["step_index"] for entry in new_entries)

    raw_goal = ""
    for entry in reversed(new_entries):
        if entry.get("type") == "USER_INPUT":
            content = str(entry.get("content") or "").strip()
            if content:
                raw_goal = content
                break
    if not raw_goal:
        raw_goal = str(payload.get("lastUserInput") or "")
    task_goal = _clean_user_goal(raw_goal)

    paired_calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    n_entries = len(new_entries)
    for i, entry in enumerate(new_entries):
        if entry.get("type") != "PLANNER_RESPONSE":
            continue
        tool_calls = entry.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue

        generic_steps: list[dict[str, Any]] = []
        j = i + 1
        while j < n_entries and len(generic_steps) < len(tool_calls):
            nxt = new_entries[j]
            nxt_type = nxt.get("type")
            if nxt_type in ("PLANNER_RESPONSE", "USER_INPUT"):
                break
            if nxt_type == "GENERIC":
                generic_steps.append(nxt)
            j += 1

        for tc, gen in zip(tool_calls, generic_steps):
            if isinstance(tc, dict):
                paired_calls.append((tc, gen))

    extracted_steps: list[dict[str, Any]] = []
    prev_action = "START"

    for tc, generic_step in paired_calls:
        name = str(tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = tc.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}

        if _is_jitrl_tool(name, args):
            continue

        is_actionable = _is_actionable_tool(name)
        is_status_error = generic_step.get("status") == "ERROR"
        if not is_actionable and not is_status_error:
            continue

        action = _format_action(name, args)
        normalized_action = normalize_action_signature(action)
        failed, error_snippet = _detect_failure_and_error(generic_step)
        reward = -1.0 if failed else 0.5
        state = f"cwd={cwd} | goal={task_goal[:200]} | prev={prev_action}"

        extracted_steps.append(
            {
                "state": state,
                "action": action,
                "normalized_action": normalized_action,
                "reward": reward,
                "error": error_snippet,
            }
        )
        prev_action = (normalized_action or action)[:120]

    engine.set_hook_state(stop_key, max_step_index)

    if not extracted_steps:
        return

    last_step_failed = extracted_steps[-1]["reward"] < 0
    success = (termination_reason in ("NO_TOOL_CALL", "")) and not last_step_failed
    domain = infer_domain(cwd=cwd)

    engine.record_episode(
        domain=domain,
        task_goal=task_goal[:500],
        steps=extracted_steps,
        final_score=1.0 if success else -1.0,
        success=success,
    )


def main() -> None:
    mode = sys.argv[1].strip() if len(sys.argv) > 1 else ""
    try:
        plugin_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if plugin_root not in sys.path:
            sys.path.insert(0, plugin_root)

        payload = _read_payload()
        if mode == "pre_invocation":
            result = _handle_pre_invocation(payload)
            _emit_json(result)
        elif mode == "stop":
            _handle_stop(payload)
            _emit_json({"decision": ""})
        else:
            _emit_json({})
    except Exception:
        if mode == "stop":
            _emit_json({"decision": ""})
        else:
            _emit_json({})
    sys.exit(0)


if __name__ == "__main__":
    main()
