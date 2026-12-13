from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import Request
from starlette.concurrency import run_in_threadpool

from app.rag import (
    LLM_FALLBACK_MESSAGE,
    NO_CONTEXT_MESSAGE,
    PARTIAL_FALLBACK_MESSAGE,
    RETRIEVAL_FALLBACK_MESSAGE,
    RagService,
    build_rag_messages,
    build_source_payloads,
)

logger = logging.getLogger(__name__)


def encode_sse(event: str, data: dict[str, Any] | str) -> str:
    """把数据编码成标准 SSE 帧；JSON 内容始终保证单行。"""
    payload = (
        data
        if isinstance(data, str)
        else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )
    data_lines = "\n".join(f"data: {line}" for line in payload.splitlines() or [""])
    return f"event: {event}\n{data_lines}\n\n"


def _chunk_text(chunk: Any) -> str:
    """兼容字符串以及 LangChain 多模态 content block 两种返回形式。"""
    content = getattr(chunk, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return "" if content is None else str(content)


async def stream_answer(
    question: str,
    request: Request,
    service: RagService,
) -> AsyncIterator[str]:
    """执行检索与流式生成，所有异常都在生成器内部降级为 SSE 消息。"""
    request_id = uuid.uuid4().hex
    settings = service.settings

    yield encode_sse(
        "meta",
        {
            "request_id": request_id,
            "model": settings.llm_model,
            "retrieval_k": settings.retrieval_k,
        },
    )

    try:
        documents = await run_in_threadpool(service.retrieve, question)
    except Exception:
        logger.exception("向量检索失败，request_id=%s", request_id)
        yield encode_sse("sources", {"items": []})
        yield encode_sse(
            "error",
            {
                "request_id": request_id,
                "message": RETRIEVAL_FALLBACK_MESSAGE,
                "fallback": True,
            },
        )
        yield encode_sse("token", {"content": RETRIEVAL_FALLBACK_MESSAGE})
        yield encode_sse(
            "done",
            {"request_id": request_id, "fallback": True, "reason": "retrieval_error"},
        )
        return

    sources = build_source_payloads(documents)
    yield encode_sse("sources", {"items": sources})

    if not documents:
        yield encode_sse("token", {"content": NO_CONTEXT_MESSAGE})
        yield encode_sse(
            "done",
            {"request_id": request_id, "fallback": False, "reason": "no_context"},
        )
        return

    iterator: AsyncIterator[Any] | None = None
    emitted_content = False

    if await request.is_disconnected():
        logger.info("客户端已断开，取消生成，request_id=%s", request_id)
        return

    try:
        messages = build_rag_messages(documents, question)
        iterator, first_chunk = await service.open_stream(messages)

        if await request.is_disconnected():
            logger.info("客户端已断开，终止生成，request_id=%s", request_id)
            return

        first_text = _chunk_text(first_chunk)
        if first_text:
            emitted_content = True
            yield encode_sse("token", {"content": first_text})

        while True:
            if await request.is_disconnected():
                logger.info("客户端已断开，终止生成，request_id=%s", request_id)
                return

            try:
                # 单块读取也设置超时，防止连接建立后长时间卡住。
                async with asyncio.timeout(settings.llm_timeout_seconds):
                    chunk = await anext(iterator)
            except StopAsyncIteration:
                break

            text = _chunk_text(chunk)
            if text:
                emitted_content = True
                yield encode_sse("token", {"content": text})
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("大模型流式生成失败，request_id=%s", request_id)
        if emitted_content:
            yield encode_sse("token", {"content": PARTIAL_FALLBACK_MESSAGE})
            message = "回答生成中断，请稍后重试。"
        else:
            yield encode_sse("token", {"content": LLM_FALLBACK_MESSAGE})
            message = LLM_FALLBACK_MESSAGE

        yield encode_sse(
            "error",
            {
                "request_id": request_id,
                "message": message,
                "fallback": True,
            },
        )
        yield encode_sse(
            "done",
            {"request_id": request_id, "fallback": True, "reason": "llm_error"},
        )
        return
    finally:
        await _close_stream(iterator)

    if not emitted_content:
        yield encode_sse("token", {"content": LLM_FALLBACK_MESSAGE})
        yield encode_sse(
            "done",
            {"request_id": request_id, "fallback": True, "reason": "empty_response"},
        )
        return

    yield encode_sse(
        "done",
        {"request_id": request_id, "fallback": False},
    )


async def _close_stream(iterator: AsyncIterator[Any] | None) -> None:
    if iterator is None:
        return
    close = getattr(iterator, "aclose", None)
    if close is None:
        return
    try:
        await close()
    except Exception:
        logger.debug("关闭大模型流时发生异常", exc_info=True)
