"""The agent loop must survive recoverable model errors instead of discarding its work."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langraph import nodes


class FakeLLM:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.seen: list[list] = []

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def run(monkeypatch):
    async def go(outcomes):
        llm = FakeLLM(outcomes)
        monkeypatch.setattr(nodes, "_llm", lambda: llm)
        monkeypatch.setattr(nodes, "RATE_LIMIT_WAIT_SECONDS", 0)
        return await nodes._run_with_tools("sys", "user"), llm

    return go


@pytest.mark.asyncio
async def test_unknown_tool_is_fed_back_and_the_run_continues(run):
    bad = Exception(
        "Error code: 400 - Tool call validation failed: attempted to call tool "
        "'repo_browser.search' which was not in request.tools (tool_use_failed)"
    )
    result, llm = await run([bad, AIMessage(content="final answer")])
    assert result == "final answer"
    hint = llm.seen[1][-1]
    assert isinstance(hint, HumanMessage) and "read_file" in hint.content


@pytest.mark.asyncio
async def test_rate_limit_is_retried(run):
    limited = Exception("Error code: 429 - rate_limit_exceeded: tokens per minute")
    result, llm = await run([limited, limited, AIMessage(content="ok")])
    assert result == "ok" and len(llm.seen) == 3


@pytest.mark.asyncio
async def test_rate_limit_gives_up_eventually(run):
    limited = Exception("429 rate_limit_exceeded")
    result, _ = await run([limited] * (nodes.MAX_RATE_LIMIT_RETRIES + 1))
    assert result.startswith("Stopped: model call failed")


@pytest.mark.asyncio
async def test_other_errors_are_still_fatal(run):
    result, llm = await run([Exception("500 server exploded")])
    assert result.startswith("Stopped: model call failed") and len(llm.seen) == 1


def test_classifier():
    assert nodes._classify_llm_error(Exception("HTTP 429 Too Many Requests")) == "rate_limit"
    assert nodes._classify_llm_error(Exception("code: tool_use_failed")) == "bad_tool"
    assert nodes._classify_llm_error(Exception("context size exceeded")) == "fatal"
    assert nodes._classify_llm_error(Exception("Error code: 413 - Request too large ... rate_limit")) == "too_large"


@pytest.mark.asyncio
async def test_request_too_large_is_not_retried(run):
    """Regression: a 413 'request too large' was retried as if it were a rate limit."""
    too_big = Exception("Error code: 413 - Request too large for model on input tokens per minute (ITPM)")
    result, llm = await run([too_big])
    assert result.startswith("Stopped: model call failed") and len(llm.seen) == 1


@pytest.mark.asyncio
async def test_bad_parameters_hint_explains_what_was_wrong(run):
    bad = Exception(
        "400 tool call validation failed: parameters for tool read_file did not match schema: "
        "missing properties: path (tool_use_failed)"
    )
    result, llm = await run([bad, AIMessage(content="ok")])
    hint = llm.seen[1][-1].content
    assert "read_file" in hint and "missing properties" in hint and "required parameter" in hint
