"""Glue between engines and the MCP protocol: threading, error mapping, response shaping."""

from __future__ import annotations

import asyncio
import functools
import json
import time
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import ConfigDict

from ..errors import GatewayError
from ..log import get_logger
from ..services import Services

try:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ResourceError, ToolError
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[assignment]
    from mcp.server.fastmcp.exceptions import ResourceError, ToolError  # type: ignore[no-redef]

log = get_logger("server")
F = TypeVar("F", bound=Callable[..., Any])

# The tools registered when server.tools is "core".
CORE_TOOLS = frozenset({"context_assemble", "context_search", "context_retrieve", "code_symbol_lookup",
                        "code_find_references", "memory_search"})


def make_server(name: str, instructions: str) -> Any:
    from .. import __version__

    try:
        return _Server(name, instructions=instructions, version=__version__)
    except TypeError:  # pragma: no cover - mcp 1.x has no version parameter
        return _Server(name, instructions=instructions)


def gateway_tool(
    server: Any,
    svc: Services,
    name: str,
    description: str,
    *,
    result_view: Callable[[Services, Any, dict[str, Any]], Any] | None = None,
) -> Callable[[F], F]:
    """Register a synchronous tool function: runs it off the event loop, maps GatewayError to a clean ToolError,
    and records usage analytics (when enabled). `result_view` may turn the returned model into a CallToolResult
    (return None to keep the SDK's default conversion); analytics always sees the model.
    With server.tools=core, a tool outside CORE_TOOLS is not registered at all."""

    def deco(fn: F) -> F:
        if svc.settings.server.tools == "core" and name not in CORE_TOOLS:
            return fn

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            ok, err, result = True, None, None
            try:
                result = await asyncio.to_thread(fn, *args, **kwargs)
                shaped = result_view(svc, result, kwargs) if result_view is not None else None
                return result if shaped is None else shaped
            except GatewayError as exc:
                ok, err = False, exc.code
                raise ToolError(str(exc)) from exc
            except ToolError:
                raise
            except Exception as exc:  # never leak a traceback to the model; keep it in the server log
                ok, err = False, "INTERNAL"
                log.exception("tool %s failed", name)
                raise ToolError(f"[INTERNAL] {type(exc).__name__}: {exc}") from exc
            finally:
                hook = getattr(svc, "on_tool_call", None)
                if hook is not None:
                    try:
                        hook(name, kwargs, ok, err, time.perf_counter() - t0, result)
                    except Exception:  # analytics must never break a tool call
                        log.debug("analytics hook failed", exc_info=True)

        server.tool(name=name, description=description)(wrapper)
        _strict_arguments(server, name)
        _strip_schema_titles(server, name)
        return fn

    return deco


def strip_titles(node: Any) -> Any:
    """Remove the JSON Schema `title` annotation that pydantic generates from every field name. It carries no
    constraint (validation is unchanged) and costs tokens in every tool listing. Only schema nodes are walked: a
    property that is itself called "title" and values under default/examples/const/enum are left alone."""
    if isinstance(node, list):
        return [strip_titles(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str):
            continue
        if key in ("properties", "$defs", "definitions", "patternProperties") and isinstance(value, dict):
            out[key] = {name: strip_titles(sub) for name, sub in value.items()}
        elif key in ("default", "examples", "const", "enum"):
            out[key] = value
        else:
            out[key] = strip_titles(value)
    return out


def _strip_schema_titles(server: Any, name: str) -> None:
    tool = server._tool_manager.get_tool(name)
    tool.parameters = strip_titles(tool.parameters)
    if tool.fn_metadata.output_schema is not None:
        tool.fn_metadata.output_schema = strip_titles(tool.fn_metadata.output_schema)


def _strict_arguments(server: Any, name: str) -> None:
    """Reject unknown argument names and lax coercions ("1" for an int, 1 for a bool) instead of silently accepting
    them. The SDK still decodes a JSON-encoded array/object passed as a string (a known client quirk); nested input
    models opt in to strict mode in their own config."""
    tool = server._tool_manager.get_tool(name)
    lax = tool.fn_metadata.arg_model
    strict = type(lax.__name__, (lax,), {"__module__": lax.__module__,
                                         "model_config": ConfigDict(**{**lax.model_config, "extra": "forbid",
                                                                       "strict": True})})
    tool.fn_metadata.arg_model = strict
    tool.parameters = strict.model_json_schema(by_alias=True)


def gateway_resource(server: Any, svc: Services, uri: str, name: str, description: str) -> Callable[[F], F]:
    """Register a synchronous function returning a JSON-serialisable value as a read-only MCP resource
    (static URI, or a template when the URI has {params})."""

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> str:
            try:
                data = await asyncio.to_thread(fn, *args, **kwargs)
            except GatewayError as exc:
                raise ResourceError(str(exc)) from exc
            except ResourceError:
                raise
            except Exception as exc:
                log.exception("resource %s failed", uri)
                raise ResourceError(f"[INTERNAL] {type(exc).__name__}: {exc}") from exc
            return json.dumps(data, ensure_ascii=False, default=str)

        server.resource(uri, name=name, description=description, mime_type="application/json")(wrapper)
        return fn

    return deco
