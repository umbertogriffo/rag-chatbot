"""Write path for the coder agent: edits land on a fresh branch and are proposed via a pull request.

Safety model (enforced in code, not by prompting):
- The repo, base branch and branch name are fixed here; the model cannot choose them.
- The model only gets `replace_in_file`; branch/PR/commit calls are made by this module.
- Nothing in this module can merge a PR, delete a file or touch the base branch.
"""

import re
import uuid
from dataclasses import dataclass, field

from config import settings
from helpers.log import get_logger
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient

logger = get_logger(__name__)

# Only these MCP tools are ever loaded for writing; merge/delete/etc. are never exposed.
_WRITE_MCP_TOOLS = {"create_branch", "create_or_update_file", "create_pull_request", "get_file_contents"}
_DENIED_PARTS = {".git", ".venv", "node_modules", "__pycache__", "models", "vector_store"}
_DENIED_NAMES = {".env"}
MAX_EDIT_CHARS = 20_000


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())[:5]
    return "-".join(words) or "change"


def _text_blocks(result) -> list[str]:
    items = result if isinstance(result, list) else [result]
    return [str(i["text"]) if isinstance(i, dict) and "text" in i else str(i) for i in items]


def parse_file_result(result) -> tuple[str, str]:
    """Parse get_file_contents output into (sha, content). Raises ValueError if not a text file."""
    blocks = _text_blocks(result)
    m = re.search(r"SHA: ([0-9a-f]{40})", blocks[0]) if blocks else None
    if not m or len(blocks) < 2:
        raise ValueError(f"not a readable text file: {blocks[0][:120] if blocks else 'empty response'}")
    return m.group(1), blocks[1]


def raise_if_error(result, action: str) -> None:
    """The GitHub MCP server reports failures (e.g. 403) as ordinary text, not exceptions."""
    text = " ".join(_text_blocks(result)).strip()
    low = text.lower()
    if low.startswith(("failed", "error")) or "resource not accessible" in low:
        raise (
            PermissionError(f"{action} failed: {text[:250]}")
            if "not accessible" in low
            else RuntimeError(f"{action} failed: {text[:250]}")
        )


def _check_path(path: str) -> str:
    clean = path.strip().lstrip("/")
    parts = clean.split("/")
    if not clean or ".." in parts or _DENIED_PARTS & set(parts) or parts[-1] in _DENIED_NAMES:
        raise ValueError("this path is not allowed")
    return clean


@dataclass
class PRSession:
    """One agent run's write session: one branch, a list of edits, at most one PR."""

    issue: str
    mcp: dict[str, BaseTool]
    plan: str = ""  # only files named in the issue or plan may be edited
    owner: str = ""
    repo: str = ""
    base: str = ""
    branch: str = ""
    edited_files: list[str] = field(default_factory=list)
    branch_ready: bool = False
    pr_url: str = ""
    error: str = ""
    fatal: bool = False  # e.g. token lacks write access: stop trying

    def __post_init__(self) -> None:
        self.owner, _, self.repo = settings.AGENT_PR_REPO.partition("/")
        self.base = settings.AGENT_PR_BASE
        self.branch = f"{settings.AGENT_PR_BRANCH_PREFIX}{_slug(self.issue)}-{uuid.uuid4().hex[:6]}"

    def _target(self) -> dict:
        return {"owner": self.owner, "repo": self.repo}

    async def _ensure_branch(self) -> None:
        if self.branch_ready:
            return
        result = await self.mcp["create_branch"].ainvoke(
            {**self._target(), "branch": self.branch, "from_branch": self.base}
        )
        raise_if_error(result, "create_branch")
        self.branch_ready = True
        logger.info("created branch %s", self.branch)

    async def replace_in_file(self, path: str, old_text: str, new_text: str, replace_all: bool) -> str:
        if self.fatal:
            return f"STOP: writing is not possible ({self.error}). Do not retry; reply with DONE: and explain."
        path = _check_path(path)
        context = f"{self.issue}\n{self.plan}"
        if path not in context and path.rsplit("/", 1)[-1] not in context:
            return f"Error: {path} is not mentioned in the request or plan. Only edit files the plan names."
        if not old_text or old_text == new_text:
            return "Error: old_text must be non-empty and different from new_text."
        if len(new_text) > MAX_EDIT_CHARS:
            return "Error: new_text is too large."
        if path not in self.edited_files and len(self.edited_files) >= settings.AGENT_PR_MAX_FILES:
            return f"Error: at most {settings.AGENT_PR_MAX_FILES} files can be changed per run."

        await self._ensure_branch()
        got = await self.mcp["get_file_contents"].ainvoke(
            {**self._target(), "path": path, "ref": f"refs/heads/{self.branch}"}
        )
        sha, content = parse_file_result(got)

        count = content.count(old_text)
        if count == 0:
            return "Error: old_text was not found. Copy it exactly from the file (use grep_code to see the exact line)."
        if count > 1 and not replace_all:
            return (
                f"Error: old_text appears {count} times. Include more surrounding text to make it unique, "
                "or set replace_all=true to change every occurrence."
            )
        updated = content.replace(old_text, new_text)
        result = await self.mcp["create_or_update_file"].ainvoke(
            {
                **self._target(),
                "path": path,
                "content": updated,
                "message": f"agent: update {path}",
                "branch": self.branch,
                "sha": sha,
            }
        )
        raise_if_error(result, "create_or_update_file")
        if path not in self.edited_files:
            self.edited_files.append(path)
        return f"OK: replaced {count if replace_all else 1} occurrence(s) in {path} on branch {self.branch}."

    async def open_pull_request(self, diagnosis: str, plan: str, summary: str) -> str:
        """Open the PR for human review. Returns its URL. Never merges."""
        body = (
            f"## Request\n{self.issue}\n\n## Diagnosis\n{diagnosis}\n\n## Plan\n{plan}\n\n"
            f"## Changes made by the coder agent\n{summary}\n\n"
            f"Files changed: {', '.join(f'`{f}`' for f in self.edited_files)}\n\n"
            "---\n_Opened automatically by the agents. Review the diff and check the task is "
            "actually accomplished before merging._"
        )
        result = await self.mcp["create_pull_request"].ainvoke(
            {
                **self._target(),
                "title": f"[agent] {self.issue.strip().splitlines()[0][:70]}",
                "head": self.branch,
                "base": self.base,
                "body": body[:60_000],
            }
        )
        raise_if_error(result, "create_pull_request")
        m = re.search(r"https://github\.com/[^\s\"']+/pull/\d+", " ".join(_text_blocks(result)))
        self.pr_url = m.group(0) if m else ""
        return self.pr_url


async def start_pr_session(issue: str, plan: str = "") -> PRSession | None:
    """Connect to the GitHub MCP server with write access for this run. None if unavailable."""
    token = settings.GITHUB_PERSONAL_ACCESS_TOKEN
    if not (settings.AGENT_PR_ENABLED and token):
        return None
    client = MultiServerMCPClient(
        {
            "github-write": {
                "transport": "streamable_http",
                "url": settings.GITHUB_MCP_URL,
                "headers": {"Authorization": f"Bearer {token}", "X-MCP-Toolsets": "repos,pull_requests"},
            }
        }
    )
    try:
        tools = {t.name: t for t in await client.get_tools() if t.name in _WRITE_MCP_TOOLS}
    except Exception as e:  # noqa: BLE001
        logger.warning("GitHub write MCP unavailable: %s", type(e).__name__)
        return None
    if _WRITE_MCP_TOOLS - tools.keys():
        logger.warning("GitHub write MCP is missing tools: %s", _WRITE_MCP_TOOLS - tools.keys())
        return None
    return PRSession(issue=issue, mcp=tools, plan=plan)


def build_edit_tool(session: PRSession) -> BaseTool:
    @tool
    async def replace_in_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
        """Edit a file in the repository: replace exact text `old_text` with `new_text`.
        `old_text` must be copied exactly from the file. Set replace_all=true to change every occurrence."""
        try:
            return await session.replace_in_file(path, old_text, new_text, replace_all)
        except Exception as e:  # noqa: BLE001 - surface errors to the model instead of crashing the run
            session.error = f"{type(e).__name__}: {e}"[:300]
            session.fatal = isinstance(e, PermissionError)
            logger.warning("replace_in_file failed: %s", session.error)
            return f"Error: {session.error}"

    return replace_in_file
