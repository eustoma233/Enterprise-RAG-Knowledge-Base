from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.rag import RagService
from app.streaming import stream_answer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    service = RagService(settings)
    app.state.rag_service = service

    try:
        # 下载/加载本地 embedding 模型可能耗时，放到线程池避免阻塞启动循环。
        await run_in_threadpool(service.warm_up)
    except Exception:
        # 启动预热失败不阻止进程启动；具体请求仍会尝试初始化并走 SSE 降级。
        logger.exception("RAG 服务启动预热失败，后续请求将继续尝试初始化")

    logger.info("RAG API 已启动，监听接口 /api/chat")
    try:
        yield
    finally:
        logger.info("RAG API 已关闭")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    question: str = Field(
        ...,
        min_length=1,
        max_length=2_000,
        description="用户关于本地文档的问题",
    )


def get_rag_service(request: Request) -> RagService:
    return request.app.state.rag_service


RagServiceDep = Annotated[RagService, Depends(get_rag_service)]


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "chat_endpoint": "POST /api/chat",
        "docs": "/docs",
    }


@app.get("/api/health", tags=["system"])
async def health(
    service: RagServiceDep,
) -> dict[str, object]:
    return {
        "status": "ok",
        "rag_ready": service.ready,
        "collection": service.settings.chroma_collection,
        "embedding_model": service.settings.embedding_model,
        "llm_model": service.settings.llm_model,
    }


@app.post(
    "/api/chat",
    tags=["chat"],
    summary="本地文档 RAG 流式问答（SSE）",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Server-Sent Events 流，事件类型：meta/sources/token/error/done",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def chat(
    payload: ChatRequest,
    request: Request,
    service: RagServiceDep,
) -> StreamingResponse:
    return StreamingResponse(
        stream_answer(payload.question, request, service),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
