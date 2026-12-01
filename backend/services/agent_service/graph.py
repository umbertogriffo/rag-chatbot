from langgraph.graph import END, START, StateGraph

from services.agent_service.nodes import coder, investigator, planner
from services.agent_service.state import AgentState


def build_graph():
    """investigator -> planner -> coder. Add a verify node + conditional edge here later."""
    g = StateGraph(AgentState)
    g.add_node("investigator", investigator)
    g.add_node("planner", planner)
    g.add_node("coder", coder)
    g.add_edge(START, "investigator")
    g.add_edge("investigator", "planner")
    g.add_edge("planner", "coder")
    g.add_edge("coder", END)
    return g.compile()


async def run_agents(issue: str) -> AgentState:
    return await build_graph().ainvoke({"issue": issue})
