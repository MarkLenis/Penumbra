"""Umbra v2 server package: workspace + GPU queue, HTTP/SSE/SPA server, and MCP v2 stdio server."""

from .http import make_handler, make_server, serve_main
from .mcp import TOOLS, call, handle, serve
from .mcp import main as mcp_main
from .workspace import BadRequest, Conflict, NotFound, WorkspaceV2, summarize_report

__all__ = [
    "BadRequest",
    "Conflict",
    "NotFound",
    "TOOLS",
    "WorkspaceV2",
    "call",
    "handle",
    "make_handler",
    "make_server",
    "mcp_main",
    "serve",
    "serve_main",
    "summarize_report",
]
