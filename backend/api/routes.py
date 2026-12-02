from fastapi import APIRouter
from langraph.endpoint import router as agents_router

from api.endpoints import chat, chat_stream, documents, health

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(chat.router, prefix="", tags=["chat"])
api_router.include_router(documents.router, prefix="", tags=["documents"])
api_router.include_router(chat_stream.router, prefix="", tags=["chat-stream"])
api_router.include_router(agents_router, prefix="", tags=["agents"])
