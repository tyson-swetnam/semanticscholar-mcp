"""MCP server for the Semantic Scholar APIs (MCP specification revision 2026-07-28)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("semanticscholar-mcp")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"

__all__ = ["__version__"]
