from config import settings
from helpers.log import get_logger
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from services.agent_service.pr_tools import build_edit_tool, start_pr_session
from services.agent_service.state import AgentState
from services.agent_service.tools import READ_ONLY_TOOLS, grep_code, list_files, load_github_tools, read_file

logger = get_logger(__name__)

MAX_HISTORY_CHARS = 24000  # ~6k tokens; older tool outputs are dropped beyond this
MAX_TOOL_RESULT_CHARS = 4000  # keep tool output (esp. GitHub JSON) within the model's context window

INVESTIGATOR_PROMPT = """You are the Investigator agent. Find the root cause of the issue in the codebase.
Use the tools to explore and read code (local files, and GitHub issues/PRs/repos when available). Do NOT propose fixes.
Finish with a diagnosis: root cause, evidence (file:line), and the suspected files/functions."""

PLANNER_PROMPT = """You are the Planner agent. Given the issue and the diagnosis, decide exactly which code must change.
Use the tools to confirm file contents. Do NOT write code.
Finish with a numbered change list: file, function, and the edit to make in each."""

CODER_PROMPT = """You are the Coder agent. Make the changes from the plan by calling replace_in_file.
Rules:
- First use grep_code or read_file to see the exact current text. Copy `old_text` exactly from the file.
- Change only what the plan says. If the same line appears several times and all must change, set replace_all=true.
- If an edit returns an error, read the message and fix your call.
- If the request needs no code change (it is only a question), make no edits.
- When finished, reply with one short paragraph starting with "DONE:" summarising what you changed."""

CODER_DIFF_PROMPT = """You are the Coder agent. Turn the plan into proposed changes as unified diffs.
You cannot write files; output only diffs inside ```diff blocks."""


def _llm() -> ChatOpenAI:
    """Chat model for the agents: a hosted OpenAI-compatible endpoint (e.g. Groq) or local llama.cpp."""
    hosted = bool(settings.AGENT_LLM_BASE_URL)
    return ChatOpenAI(
        base_url=settings.AGENT_LLM_BASE_URL or f"{settings.LLAMA_SERVER_BASE_URL.rstrip('/')}/v1",
        api_key=settings.AGENT_LLM_API_KEY or "not-needed",
        model=settings.AGENT_LLM_MODEL or settings.MODEL,
        temperature=0,
        max_tokens=settings.AGENT_MAX_NEW_TOKENS,
        timeout=settings.LLAMA_SERVER_TIMEOUT,
        max_retries=4 if hosted else 2,  # hosted APIs rate-limit; retry with backoff
    )


def _shrink_history(messages: list[BaseMessage]) -> None:
    """Replace the oldest tool outputs with a stub until the history fits the budget."""
    total = sum(len(str(m.content)) for m in messages)
    for m in messages:
        if total <= MAX_HISTORY_CHARS:
            return
        if isinstance(m, ToolMessage) and len(str(m.content)) > 200:
            total -= len(str(m.content)) - 40
            m.content = "[earlier tool output omitted]"


async def _run_with_tools(system: str, user: str, tools_override: list[BaseTool] | None = None) -> str:
    """Minimal ReAct loop: call the model, execute the requested tools, repeat."""
    all_tools: list[BaseTool] = tools_override or [*READ_ONLY_TOOLS, *await load_github_tools()]
    tools = {t.name: t for t in all_tools}
    llm = _llm().bind_tools(all_tools)
    messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(user)]
    seen_calls: set[str] = set()
    for _ in range(settings.AGENT_MAX_STEPS):
        _shrink_history(messages)
        try:
            reply = await llm.ainvoke(messages)
        except Exception as e:  # noqa: BLE001 - e.g. context overflow: return what we have
            logger.warning("LLM call failed in agent loop: %s", e)
            return f"Stopped: model call failed ({type(e).__name__}). Partial progress was not summarised."
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content)
        for call in reply.tool_calls:
            logger.info("tool call: %s %s", call["name"], call["args"])
            key = f"{call['name']}:{sorted(call['args'].items())}"
            if key in seen_calls:
                messages.append(
                    ToolMessage(
                        content="You already made this exact call. Use a different approach or give your final answer.",
                        tool_call_id=call["id"],
                    )
                )
                continue
            seen_calls.add(key)
            tool = tools.get(call["name"])
            result = await tool.ainvoke(call["args"]) if tool else f"Unknown tool {call['name']}"
            text = str(result)
            if len(text) > MAX_TOOL_RESULT_CHARS:
                text = text[:MAX_TOOL_RESULT_CHARS] + "\n...[truncated]"
            messages.append(ToolMessage(content=text, tool_call_id=call["id"]))
    return "Stopped: step limit reached before a final answer."


async def investigator(state: AgentState) -> dict:
    diagnosis = await _run_with_tools(INVESTIGATOR_PROMPT, f"Issue:\n{state['issue']}")
    return {"diagnosis": diagnosis}


async def planner(state: AgentState) -> dict:
    user = f"Issue:\n{state['issue']}\n\nDiagnosis:\n{state['diagnosis']}"
    return {"plan": await _run_with_tools(PLANNER_PROMPT, user)}


async def coder(state: AgentState) -> dict:
    """Edits files on a new branch and opens a PR for human review. Never merges.

    Falls back to proposing diffs as text when GitHub write access is unavailable.
    """
    user = f"Issue:\n{state['issue']}\n\nPlan:\n{state['plan']}"
    session = await start_pr_session(state["issue"])
    if session is None:
        reply = await _llm().ainvoke([SystemMessage(CODER_DIFF_PROMPT), HumanMessage(user)])
        return {
            "proposed_patch": str(reply.content),
            "pr_error": "GitHub write access unavailable (token missing/invalid or AGENT_PR_ENABLED=false); diff only.",
        }

    summary = await _run_with_tools(CODER_PROMPT, user, [list_files, read_file, grep_code, build_edit_tool(session)])
    result: dict = {"proposed_patch": summary, "branch": session.branch if session.edited_files else ""}
    if not session.edited_files:
        result["pr_error"] = session.error or "No edits were made, so no pull request was opened."
        return result
    try:
        result["pr_url"] = await session.open_pull_request(state.get("diagnosis", ""), state.get("plan", ""), summary)
    except Exception as e:  # noqa: BLE001 - branch exists with edits; tell the user where
        logger.warning("open_pull_request failed: %s", e)
        result["pr_error"] = f"Edits are on branch {session.branch} but opening the PR failed: {type(e).__name__}"
    return result
