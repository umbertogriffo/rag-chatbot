from config import settings
from helpers.log import get_logger
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from services.agent_service.state import AgentState
from services.agent_service.tools import READ_ONLY_TOOLS, load_github_tools

logger = get_logger(__name__)

MAX_TOOL_RESULT_CHARS = 4000  # keep tool output (esp. GitHub JSON) within the model's context window

INVESTIGATOR_PROMPT = """You are the Investigator agent. Find the root cause of the issue in the codebase.
Use the tools to explore and read code (local files, and GitHub issues/PRs/repos when available). Do NOT propose fixes.
Finish with a diagnosis: root cause, evidence (file:line), and the suspected files/functions."""

PLANNER_PROMPT = """You are the Planner agent. Given the issue and the diagnosis, decide exactly which code must change.
Use the tools to confirm file contents. Do NOT write code.
Finish with a numbered change list: file, function, and the edit to make in each."""

CODER_PROMPT = """You are the Coder agent. Turn the plan into proposed changes as unified diffs.
You cannot write files; output only diffs inside ```diff blocks."""


def _llm() -> ChatOpenAI:
    return ChatOpenAI(
        base_url=f"{settings.LLAMA_SERVER_BASE_URL.rstrip('/')}/v1",
        api_key="not-needed",
        model=settings.MODEL,
        temperature=0,
        max_tokens=settings.AGENT_MAX_NEW_TOKENS,
        timeout=settings.LLAMA_SERVER_TIMEOUT,
    )


async def _run_with_tools(system: str, user: str) -> str:
    """Minimal ReAct loop: call the model, execute requested read-only tools, repeat."""
    all_tools: list[BaseTool] = [*READ_ONLY_TOOLS, *await load_github_tools()]
    tools = {t.name: t for t in all_tools}
    llm = _llm().bind_tools(all_tools)
    messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(user)]
    for _ in range(settings.AGENT_MAX_STEPS):
        reply = await llm.ainvoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content)
        for call in reply.tool_calls:
            logger.info("tool call: %s %s", call["name"], call["args"])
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
    """Stub: proposes diffs only; nothing is written to disk."""
    user = f"Issue:\n{state['issue']}\n\nPlan:\n{state['plan']}"
    reply = await _llm().ainvoke([SystemMessage(CODER_PROMPT), HumanMessage(user)])
    return {"proposed_patch": str(reply.content)}
