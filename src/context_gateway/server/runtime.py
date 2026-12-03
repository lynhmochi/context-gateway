"""Glue between engines and the MCP protocol: threading, error mapping, response shaping."""

from __future__ import annotations

import asyncio
import functools
import time
from collections.abc import Callable
from typing import Any, TypeVar

from ..errors import GatewayError
from ..log import get_logger
from ..services import Services

try:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[assignment]
    from mcp.server.fastmcp.exceptions import ToolError  # type: ignore[no-redef]

log = get_logger("server")
F = TypeVar("F", bound=Callable[..., Any])


def make_server(name: str, instructions: str) -> Any:
    return _Server(name, instructions=instructions)


def gateway_tool(server: Any, svc: Services, name: str, description: str) -> Callable[[F], F]:
    """Register a synchronous tool function: runs it off the event loop, maps GatewayError to a clean ToolError,
    and records usage analytics (when enabled)."""

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            ok, err, result = True, None, None
            try:
                result = await asyncio.to_thread(fn, *args, **kwargs)
                return result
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
        return fn

    return deco
