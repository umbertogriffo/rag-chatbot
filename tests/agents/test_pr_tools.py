"""Tests for the agents' write path, using a fake GitHub MCP (no network, no real repo)."""

import pytest
from langraph import pr_tools
from langraph.pr_tools import PRSession, build_edit_tool, parse_file_result


class FakeTool:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict] = []

    async def ainvoke(self, args):
        self.calls.append(args)
        return self.handler(args)


class FakeRepo:
    """In-memory repo exposing the four MCP tools the session uses."""

    def __init__(self, files: dict[str, str]):
        self.files = dict(files)
        self.branches: set[str] = set()
        self.create_branch = FakeTool(self._create_branch)
        self.get_file_contents = FakeTool(self._get)
        self.create_or_update_file = FakeTool(self._put)
        self.create_pull_request = FakeTool(
            lambda a: [{"type": "text", "text": '{"html_url":"https://github.com/o/r/pull/7"}'}]
        )

    def tools(self):
        return {
            "create_branch": self.create_branch,
            "get_file_contents": self.get_file_contents,
            "create_or_update_file": self.create_or_update_file,
            "create_pull_request": self.create_pull_request,
        }

    def _create_branch(self, a):
        self.branches.add(a["branch"])
        return "ok"

    def _get(self, a):
        if a["path"] not in self.files:
            raise RuntimeError("not found")
        return [
            {"type": "text", "text": "successfully downloaded text file (SHA: " + "a" * 40 + ")"},
            {"type": "text", "text": self.files[a["path"]]},
        ]

    def _put(self, a):
        assert a["sha"] == "a" * 40
        self.files[a["path"]] = a["content"]
        return "ok"


CSS = "a {\n  --accent: blue;\n}\n.dark {\n  --accent: blue;\n}\n"


def make(files=None):
    repo = FakeRepo(files or {"frontend/index.css": CSS, "x.py": "print(1)\n"})
    return repo, PRSession(issue="make it pink please", mcp=repo.tools(), plan="edit x.py frontend/index.css a.py b.py")


async def edit(session, **kw):
    args = {"path": "x.py", "old_text": "print(1)", "new_text": "print(2)", "replace_all": False} | kw
    return await build_edit_tool(session).ainvoke(args)


def test_parse_file_result():
    sha, content = parse_file_result(FakeRepo({"f": "hi"})._get({"path": "f"}))
    assert (sha, content) == ("a" * 40, "hi")
    with pytest.raises(ValueError):
        parse_file_result([{"type": "text", "text": "directory listing"}])


def test_branch_is_fixed_by_code():
    _, s = make()
    assert s.branch.startswith("agent/make-it-pink-please-")
    assert (s.owner, s.repo, s.base) == ("Abhi-biz-25", "Trial", "main")


@pytest.mark.asyncio
async def test_edit_creates_branch_once_and_writes_to_it():
    repo, s = make()
    assert (await edit(s)).startswith("OK")
    await edit(s, old_text="print(2)", new_text="print(3)")
    assert len(repo.create_branch.calls) == 1
    put = repo.create_or_update_file.calls[-1]
    assert put["branch"] == s.branch and put["branch"] != "main"
    assert (put["owner"], put["repo"]) == ("Abhi-biz-25", "Trial")
    assert repo.files["x.py"] == "print(3)\n"
    assert s.edited_files == ["x.py"]


@pytest.mark.asyncio
async def test_duplicate_needs_replace_all():
    repo, s = make()
    err = await edit(s, path="frontend/index.css", old_text="--accent: blue;", new_text="--accent: pink;")
    assert err.startswith("Error") and "2 times" in err
    assert repo.files["frontend/index.css"] == CSS  # nothing written
    ok = await edit(
        s, path="frontend/index.css", old_text="--accent: blue;", new_text="--accent: pink;", replace_all=True
    )
    assert ok.startswith("OK")
    assert repo.files["frontend/index.css"].count("pink") == 2


@pytest.mark.asyncio
async def test_missing_text_and_noop_are_rejected():
    repo, s = make()
    assert (await edit(s, old_text="nope")).startswith("Error")
    assert (await edit(s, old_text="print(1)", new_text="print(1)")).startswith("Error")
    assert not repo.create_or_update_file.calls


@pytest.mark.parametrize("path", [".env", "../etc/passwd", "models/x.gguf", ".git/config", "/.env"])
@pytest.mark.asyncio
async def test_denied_paths(path):
    repo, s = make({"x.py": "1"})
    out = await edit(s, path=path)
    assert out.startswith("Error") and not repo.create_or_update_file.calls and not repo.create_branch.calls


@pytest.mark.asyncio
async def test_max_files(monkeypatch):
    monkeypatch.setattr(pr_tools.settings, "AGENT_PR_MAX_FILES", 1)
    repo, s = make({"a.py": "1", "b.py": "1"})
    assert (await edit(s, path="a.py", old_text="1", new_text="2")).startswith("OK")
    assert (await edit(s, path="b.py", old_text="1", new_text="2")).startswith("Error")


@pytest.mark.asyncio
async def test_open_pr_targets_base_from_branch_and_returns_url():
    repo, s = make()
    await edit(s)
    url = await s.open_pull_request("diag", "plan", "DONE: changed x")
    assert url == "https://github.com/o/r/pull/7"
    call = repo.create_pull_request.calls[0]
    assert call["head"] == s.branch and call["base"] == "main"
    assert "diag" in call["body"] and "plan" in call["body"]


def test_no_merge_or_delete_tool_is_ever_loaded():
    assert not ({"merge_pull_request", "delete_file", "push_files"} & pr_tools._WRITE_MCP_TOOLS)


FORBIDDEN = [
    {
        "type": "text",
        "text": "failed to create branch: POST https://api.github.com/repos/o/r/git/refs: "
        "403 Resource not accessible by personal access token []",
    }
]


@pytest.mark.asyncio
async def test_permission_error_returned_as_text_is_detected_and_stops_the_run():
    """Regression: the MCP server returns a 403 as plain text, not an exception."""
    repo, s = make()
    repo.create_branch.handler = lambda a: FORBIDDEN
    first = await edit(s)
    assert first.startswith("Error") and "not accessible" in first
    assert s.fatal and not s.branch_ready
    second = await edit(s)
    assert second.startswith("STOP")
    assert len(repo.create_branch.calls) == 1  # no hammering
    assert not repo.get_file_contents.calls and not repo.create_or_update_file.calls


@pytest.mark.asyncio
async def test_edit_failure_text_is_not_reported_as_success():
    repo, s = make()
    repo.create_or_update_file.handler = lambda a: [{"type": "text", "text": "failed to update file: 409 conflict"}]
    out = await edit(s)
    assert out.startswith("Error") and s.edited_files == []


@pytest.mark.asyncio
async def test_pr_creation_failure_raises():
    repo, s = make()
    await edit(s)
    repo.create_pull_request.handler = lambda a: [{"type": "text", "text": "failed to create pull request: 403"}]
    with pytest.raises(RuntimeError):
        await s.open_pull_request("d", "p", "s")


@pytest.mark.asyncio
async def test_cannot_edit_files_the_plan_does_not_name():
    """Regression: the model once tried to edit README.md on an unrelated request."""
    repo, s = make({"x.py": "print(1)\n", "README.md": "LICENSE\n"})
    out = await edit(s, path="README.md", old_text="LICENSE", new_text="TEST")
    assert out.startswith("Error") and "not mentioned" in out
    assert not repo.create_branch.calls and not repo.create_or_update_file.calls
