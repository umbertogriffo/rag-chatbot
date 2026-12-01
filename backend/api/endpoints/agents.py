from fastapi import APIRouter
from fastapi.responses import JSONResponse
from helpers.log import get_logger
from pydantic import BaseModel
from services.agent_service import run_agents

logger = get_logger(__name__)

router = APIRouter()


class AgentRequest(BaseModel):
    issue: str


@router.post("/agents/run")
async def run(request: AgentRequest):
    try:
        result = await run_agents(request.issue)
        return JSONResponse(
            {
                "diagnosis": result.get("diagnosis"),
                "plan": result.get("plan"),
                "proposed_patch": result.get("proposed_patch"),
                "branch": result.get("branch"),
                "pr_url": result.get("pr_url"),
                "pr_error": result.get("pr_error"),
            }
        )
    except Exception as e:
        logger.exception("Agent run failed")
        return JSONResponse(status_code=500, content={"error": f"Agent run failed: {e}"})
