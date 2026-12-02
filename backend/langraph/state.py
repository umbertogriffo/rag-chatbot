from typing import TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between the investigator, planner and coder agents."""

    issue: str  # user-provided problem description
    diagnosis: str  # investigator output: root cause, evidence, suspected files
    plan: str  # planner output: which files/functions to change and how
    proposed_patch: str  # coder output: summary of what it changed (or why nothing changed)
    branch: str  # branch the coder pushed its edits to (empty if no edits)
    pr_url: str  # pull request opened for human review (empty if no edits)
    pr_error: str  # why a branch/PR could not be created, if it failed
