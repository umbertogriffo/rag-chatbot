"""Read-only tools exposed to the agents. All paths are sandboxed to AGENT_WORKSPACE."""

import re
from pathlib import Path

from config import settings
from helpers.log import get_logger
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient

logger = get_logger(__name__)

DENIED_PARTS = {".git", ".venv", "node_modules", "__pycache__", "models", "vector_store"}
DENIED_NAMES = {".env"}
MAX_FILE_CHARS = 12_000
MAX_RESULTS = 50


def _resolve(rel_path: str) -> Path:
    root = settings.AGENT_WORKSPACE.resolve()
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path is outside the workspace")
    rel = path.relative_to(root)
    if DENIED_PARTS & set(rel.parts) or path.name in DENIED_NAMES:
        raise ValueError("Access to this path is not allowed")
    return path


def _iter_files(base: Path):
    root = settings.AGENT_WORKSPACE.resolve()
    for p in sorted(base.rglob("*")):
        if p.is_file() and not (DENIED_PARTS & set(p.relative_to(root).parts)) and p.name not in DENIED_NAMES:
            yield p


@tool
def list_files(directory: str = ".") -> str:
    """List files under a directory of the workspace (relative path)."""
    try:
        base = _resolve(directory)
    except ValueError as e:
        return f"Error: {e}"
    root = settings.AGENT_WORKSPACE.resolve()
    files = [str(p.relative_to(root)) for p in _iter_files(base)][:MAX_RESULTS]
    return "\n".join(files) or "No files found"


@tool
def read_file(path: str) -> str:
    """Read a text file from the workspace (relative path). Each line is prefixed with its line
    number as `N| ` (the prefix is not part of the file). Output is truncated."""
    try:
        p = _resolve(path)
        text = p.read_text(errors="replace")
    except (ValueError, OSError) as e:
        return f"Error: {e}"
    suffix = "\n...[truncated]" if len(text) > MAX_FILE_CHARS else ""
    numbered = "\n".join(f"{i}| {line}" for i, line in enumerate(text[:MAX_FILE_CHARS].splitlines(), 1))
    return numbered + suffix


@tool
def grep_code(pattern: str, directory: str = ".") -> str:
    """Search files under a directory for a regex pattern. Returns 'path:line: text' matches."""
    try:
        base = _resolve(directory)
        regex = re.compile(pattern)
    except (ValueError, re.error) as e:
        return f"Error: {e}"
    root = settings.AGENT_WORKSPACE.resolve()
    hits: list[str] = []
    for p in _iter_files(base):
        try:
            for i, line in enumerate(p.read_text(errors="strict").splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{p.relative_to(root)}:{i}: {line.strip()[:200]}")
                    if len(hits) >= MAX_RESULTS:
                        return "\n".join(hits)
        except (UnicodeDecodeError, OSError):
            continue
    return "\n".join(hits) or "No matches"


READ_ONLY_TOOLS = [list_files, read_file, grep_code]


async def load_github_tools() -> list[BaseTool]:
    """Load read-only GitHub tools from the hosted GitHub MCP server.

    Returns [] when no token is configured or the server is unreachable, so the
    agents keep working with the local file tools only.
    """
    token = settings.GITHUB_PERSONAL_ACCESS_TOKEN
    if not token:
        return []
    client = MultiServerMCPClient(
        {
            "github": {
                "transport": "streamable_http",
                "url": settings.GITHUB_MCP_URL,
                "headers": {
                    "Authorization": f"Bearer {token}",
                    "X-MCP-Readonly": "true",  # server only exposes read tools
                    "X-MCP-Toolsets": settings.GITHUB_MCP_TOOLSETS,
                },
            }
        }
    )
    try:
        tools = await client.get_tools()
    except Exception as e:  # noqa: BLE001 - network/auth errors must not break the agents
        logger.warning("GitHub MCP unavailable, continuing without it: %s", type(e).__name__)
        return []
    tools = [t for t in tools if t.name in settings.GITHUB_MCP_TOOLS]
    logger.info("Loaded %d GitHub MCP tools", len(tools))
    return tools
