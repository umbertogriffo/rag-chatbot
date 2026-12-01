from typing import TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between the investigator, planner and coder agents."""

    issue: str  # user-provided problem description
    diagnosis: str  # investigator output: root cause, evidence, suspected files
    plan: str  # planner output: which files/functions to change and how
    proposed_patch: str  # coder output: proposed diffs (never applied automatically)
