"""FastMCP stdio server (with pure-stdlib JSON-RPC 2.0 fallback) exposing JitRL trajectory memory and action-ranking tools."""

import json
import os
import sys
from typing import Any, Callable, Optional

_PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, _PLUGIN_ROOT)

try:
    from mcp.server.fastmcp import FastMCP  # noqa: E402
except ImportError:
    FastMCP = None  # type: ignore[assignment,misc]

from server.core import JitRLEngine  # noqa: E402

mcp = (
    FastMCP("jitrl-memory")
    if FastMCP is not None and os.environ.get("JITRL_FORCE_STDLIB_MCP") != "1"
    else None
)


def _engine() -> JitRLEngine:
    """Create a JitRLEngine bound to the current environment data directory."""
    return JitRLEngine()


def _to_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def jitrl_rank_actions(
    domain: str,
    state: str,
    goal: str,
    candidates: list[dict[str, Any]],
    history_context: str = "",
    top_k: int = 8,
    similarity_threshold: float = 0.20,
    inject_memory_actions: bool = True,
    deterministic: bool = False,
) -> str:
    """Rank candidate actions using JitRL retrieved trajectory advantages and adaptive exploration."""
    result = _engine().rank_actions(
        domain=domain,
        state=state,
        goal=goal,
        candidates=candidates,
        history_context=history_context,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        inject_memory_actions=inject_memory_actions,
        deterministic=deterministic,
    )
    return _to_json(result)


def jitrl_record_episode(
    domain: str,
    task_goal: str,
    steps: list[dict[str, Any]],
    final_score: float = 0.0,
    success: bool = True,
    lesson_learned: Optional[str] = None,
    recommended_prompt: Optional[str] = None,
) -> str:
    """Record a completed task trajectory with backward discounted returns and optional prompt lessons."""
    result = _engine().record_episode(
        domain=domain,
        task_goal=task_goal,
        steps=steps,
        final_score=final_score,
        success=success,
        lesson_learned=lesson_learned,
        recommended_prompt=recommended_prompt,
    )
    return _to_json(result)


def jitrl_retrieve_experience(
    domain: str,
    state: str,
    goal: str = "",
    top_k: int = 6,
    similarity_threshold: float = 0.25,
) -> str:
    """Retrieve similar past trajectories and a concise markdown experience summary for the current state."""
    engine = _engine()
    summary = engine.summarize_experience_for_prompt(
        domain=domain,
        state=state,
        goal=goal,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
    summary["matches"] = engine.retrieve_similar(
        domain=domain,
        state=state,
        goal=goal,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
    return _to_json(summary)


def jitrl_update_guiding_prompt(
    domain: str,
    guiding_prompt: str,
    reason: str = "",
) -> str:
    """Update the stored guiding prompt for a domain."""
    result = _engine().update_guiding_prompt(
        domain=domain,
        guiding_prompt=guiding_prompt,
        reason=reason,
    )
    return _to_json(result)


def jitrl_stats(
    domain: Optional[str] = None,
    clear_domain: Optional[str] = None,
    confirm_clear: bool = False,
) -> str:
    """Inspect JitRL memory statistics by domain, or clear a domain when confirm_clear=True."""
    result = _engine().get_stats(
        domain=domain,
        clear_domain=clear_domain,
        confirm_clear=confirm_clear,
    )
    return _to_json(result)


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "jitrl_rank_actions",
        "description": "Rank candidate actions using JitRL retrieved trajectory advantages and adaptive exploration.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {"type": "string"},
                "state": {"type": "string"},
                "goal": {"type": "string"},
                "candidates": {
                    "type": "array",
                    "items": {"type": "object", "additionalProperties": True},
                },
                "history_context": {"type": "string", "default": ""},
                "top_k": {"type": "integer", "default": 8},
                "similarity_threshold": {"type": "number", "default": 0.20},
                "inject_memory_actions": {"type": "boolean", "default": True},
                "deterministic": {"type": "boolean", "default": False},
            },
            "required": ["domain", "state", "goal", "candidates"],
        },
    },
    {
        "name": "jitrl_record_episode",
        "description": "Record a completed task trajectory with backward discounted returns and optional prompt lessons.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {"type": "string"},
                "task_goal": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {"type": "object", "additionalProperties": True},
                },
                "final_score": {"type": "number", "default": 0.0},
                "success": {"type": "boolean", "default": True},
                "lesson_learned": {"type": ["string", "null"], "default": None},
                "recommended_prompt": {"type": ["string", "null"], "default": None},
            },
            "required": ["domain", "task_goal", "steps"],
        },
    },
    {
        "name": "jitrl_retrieve_experience",
        "description": "Retrieve similar past trajectories and a concise markdown experience summary for the current state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {"type": "string"},
                "state": {"type": "string"},
                "goal": {"type": "string", "default": ""},
                "top_k": {"type": "integer", "default": 6},
                "similarity_threshold": {"type": "number", "default": 0.25},
            },
            "required": ["domain", "state"],
        },
    },
    {
        "name": "jitrl_update_guiding_prompt",
        "description": "Update the stored guiding prompt for a domain.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {"type": "string"},
                "guiding_prompt": {"type": "string"},
                "reason": {"type": "string", "default": ""},
            },
            "required": ["domain", "guiding_prompt"],
        },
    },
    {
        "name": "jitrl_stats",
        "description": "Inspect JitRL memory statistics by domain, or clear a domain when confirm_clear=True.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {"type": ["string", "null"], "default": None},
                "clear_domain": {"type": ["string", "null"], "default": None},
                "confirm_clear": {"type": "boolean", "default": False},
            },
            "required": [],
        },
    },
]

_TOOL_DISPATCH: dict[str, Callable[..., str]] = {
    "jitrl_rank_actions": jitrl_rank_actions,
    "jitrl_record_episode": jitrl_record_episode,
    "jitrl_retrieve_experience": jitrl_retrieve_experience,
    "jitrl_update_guiding_prompt": jitrl_update_guiding_prompt,
    "jitrl_stats": jitrl_stats,
}

if mcp is not None:
    for _tool_fn in _TOOL_DISPATCH.values():
        mcp.tool()(_tool_fn)


def _handle_jsonrpc_request(req: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Handle a single JSON-RPC 2.0 MCP request; return None for notifications."""
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if not isinstance(method, str):
        if "id" not in req:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request"},
        }

    if method.startswith("notifications/") or "id" not in req:
        return None

    if not isinstance(params, dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params"},
        }

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "jitrl-memory", "version": "0.2.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SPECS}}

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        fn = _TOOL_DISPATCH.get(tool_name) if isinstance(tool_name, str) else None
        if fn is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
            }
        try:
            if not isinstance(arguments, dict):
                raise TypeError("Tool arguments must be a JSON object")
            out = fn(**arguments)
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": str(out)}],
                "isError": False,
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _run_stdlib_stdio_server() -> None:
    """Run a pure-stdlib JSON-RPC 2.0 MCP server over UTF-8 stdio."""
    for raw_line in sys.stdin.buffer:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp: Optional[dict[str, Any]] = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            if not isinstance(req, dict):
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request"},
                }
            else:
                resp = _handle_jsonrpc_request(req)
        if resp is not None:
            payload = (
                json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()


def main() -> None:
    if mcp is not None and os.environ.get("JITRL_FORCE_STDLIB_MCP") != "1":
        mcp.run(transport="stdio")
    else:
        _run_stdlib_stdio_server()


if __name__ == "__main__":
    main()
