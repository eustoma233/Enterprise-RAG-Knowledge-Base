from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from typing import Any

import requests
import streamlit as st

logger = logging.getLogger(__name__)

# 默认连接本机 FastAPI；部署时可用环境变量 RAG_API_URL 覆盖。
API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8001/api/chat")
# (连接超时, 两次数据之间的读取超时)，单位秒。
REQUEST_TIMEOUT = (10, 300)

CONNECTION_ERROR_MESSAGE = (
    f"抱歉，无法连接到 RAG 后端。请确认 FastAPI 服务已经启动，并检查接口地址：{API_URL}"
)
TIMEOUT_ERROR_MESSAGE = "抱歉，等待后端响应超时，请稍后重试。"
REQUEST_ERROR_MESSAGE = "抱歉，后端请求失败，请稍后重试。"
EMPTY_RESPONSE_MESSAGE = "抱歉，后端没有返回有效回答，请稍后重试。"
DEGRADED_MESSAGE = "⚠️ 本次回答使用了降级内容，请稍后重试。"


def parse_sse_events(response: requests.Response) -> Iterator[tuple[str, Any]]:
    """把 SSE 字节流解析成 (event, data) 元组，兼容多行 data 字段。"""
    event_name = "message"
    data_lines: list[str] = []

    def decode_frame() -> tuple[str, Any] | None:
        if not data_lines:
            return None
        raw_data = "\n".join(data_lines)
        try:
            payload = json.loads(raw_data)
        except json.JSONDecodeError:
            logger.warning("无法解析 SSE data：%s", raw_data[:200])
            payload = {"raw": raw_data}
        return event_name, payload

    for raw_line in response.iter_lines(chunk_size=1024, decode_unicode=True):
        line = raw_line or ""
        if line.startswith("\ufeff"):
            line = line.lstrip("\ufeff")

        # 空行表示一个 SSE 事件结束。
        if not line.strip():
            frame = decode_frame()
            if frame is not None:
                yield frame
            event_name = "message"
            data_lines = []
            continue

        # 冒号开头的是 SSE 注释/心跳。
        if line.startswith(":"):
            continue

        field, separator, value = line.partition(":")
        if not separator:
            continue
        value = value.removeprefix(" ")

        if field == "event":
            event_name = value.strip() or "message"
        elif field == "data":
            data_lines.append(value)

    # 兼容极少数情况下服务端关闭连接前没有补发空行。
    frame = decode_frame()
    if frame is not None:
        yield frame


def iter_answer_tokens(question: str, capture: dict[str, Any]) -> Iterator[str]:
    """
    读取后端 SSE，并只把 token 文本交给 st.write_stream。

    引用来源、降级状态会写入 capture，等流式输出结束后再由页面展示。
    """
    capture.update(
        {
            "sources": [],
            "degraded": False,
            "error": None,
        }
    )
    emitted = False
    done_seen = False

    try:
        with requests.post(
            API_URL,
            json={"question": question},
            headers={"Accept": "text/event-stream"},
            stream=True,
            timeout=REQUEST_TIMEOUT,
        ) as response:
            if response.status_code != 200:
                capture["degraded"] = True
                capture["error"] = f"HTTP {response.status_code}"
                yield f"抱歉，后端请求失败（HTTP {response.status_code}），请稍后重试。"
                return

            # 显式指定 UTF-8，避免中文在默认编码下变成乱码。
            response.encoding = "utf-8"

            for event_name, payload in parse_sse_events(response):
                if not isinstance(payload, dict):
                    continue

                if event_name == "sources":
                    items = payload.get("items", [])
                    if isinstance(items, list):
                        capture["sources"] = [
                            item for item in items if isinstance(item, dict)
                        ]

                elif event_name == "token":
                    content = payload.get("content", "")
                    if isinstance(content, str) and content:
                        emitted = True
                        yield content

                elif event_name == "error":
                    capture["degraded"] = True
                    capture["error"] = str(
                        payload.get("message") or "后端返回了错误事件"
                    )

                elif event_name == "done":
                    done_seen = True
                    if payload.get("fallback") is True:
                        capture["degraded"] = True
                    break

            if not emitted:
                message = capture.get("error") or EMPTY_RESPONSE_MESSAGE
                capture["degraded"] = True
                yield message
            elif not done_seen:
                capture["degraded"] = True
                yield "\n\n> ⚠️ 连接提前结束，回答可能不完整。"

    except requests.Timeout:
        logger.exception("请求 RAG 后端超时")
        capture["degraded"] = True
        capture["error"] = "timeout"
        yield (
            "\n\n> ⚠️ 等待后端超时，回答可能不完整。"
            if emitted
            else TIMEOUT_ERROR_MESSAGE
        )

    except requests.ConnectionError:
        logger.exception("无法连接 RAG 后端")
        capture["degraded"] = True
        capture["error"] = "connection_error"
        yield (
            "\n\n> ⚠️ 与后端的连接中断，回答可能不完整。"
            if emitted
            else CONNECTION_ERROR_MESSAGE
        )

    except requests.RequestException as exc:
        logger.exception("RAG 后端请求异常")
        capture["degraded"] = True
        capture["error"] = str(exc)
        yield (
            "\n\n> ⚠️ 请求异常，回答可能不完整。" if emitted else REQUEST_ERROR_MESSAGE
        )

    except Exception as exc:
        logger.exception("处理 SSE 流时发生未知异常")
        capture["degraded"] = True
        capture["error"] = str(exc)
        yield (
            "\n\n> ⚠️ 回答生成过程异常，请稍后重试。"
            if emitted
            else REQUEST_ERROR_MESSAGE
        )


def render_sources(sources: list[dict[str, Any]]) -> None:
    """在回答下方用 caption 展示引用文件、页码和内容预览。"""
    if not sources:
        return

    st.caption(f"📚 引用来源（{len(sources)} 条）")
    for index, source in enumerate(sources, start=1):
        citation = str(source.get("citation") or f"[资料{index}]")
        filename = str(source.get("source") or "未知文档")
        page = source.get("page")
        page_text = (
            f"第 {page} 页" if isinstance(page, int) and page > 0 else "页码未知"
        )
        preview = " ".join(str(source.get("preview") or "").split())

        st.caption(f"{citation}  {filename} · {page_text}")
        if preview:
            st.caption(f"　{preview}")


def render_assistant_details(sources: list[dict[str, Any]], degraded: bool) -> None:
    render_sources(sources)
    if degraded:
        st.caption(DEGRADED_MESSAGE)


def render_history_message(message: dict[str, Any]) -> None:
    role = message.get("role", "assistant")
    with st.chat_message(role, avatar="📚" if role == "assistant" else None):
        st.markdown(str(message.get("content", "")))
        if role == "assistant":
            render_assistant_details(
                message.get("sources") or [],
                bool(message.get("degraded")),
            )


def main() -> None:
    # set_page_config 必须是当前脚本中最先执行的 Streamlit 命令。
    st.set_page_config(
        page_title="企业级私有文档 RAG 问答系统",
        page_icon="📚",
        layout="wide",
    )

    st.title("企业级私有文档 RAG 问答系统")
    st.caption("回答由本地文档检索与大模型生成，每条回答下方会展示引用来源。")

    st.session_state.setdefault("messages", [])

    with st.sidebar:
        st.header("系统信息")
        st.caption("后端接口")
        st.code(API_URL, language=None)
        st.divider()

        if st.button(
            "🧹 清空对话",
            disabled=not st.session_state.messages,
        ):
            st.session_state.messages = []
            st.rerun()

        st.caption("前端仅负责展示，不保存 API Key。模型与知识库配置位于后端 `.env`。")

    if not st.session_state.messages:
        st.info("在下方输入问题，开始查询本地文档知识库。")

    for message in st.session_state.messages:
        render_history_message(message)

    question = st.chat_input("请输入关于本地文档的问题…")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        capture: dict[str, Any] = {}
        with st.chat_message("assistant", avatar="📚"):
            try:
                # st.write_stream 会消费 token 生成器，并逐块渲染出打字机效果。
                answer = st.write_stream(iter_answer_tokens(question, capture))
                if not isinstance(answer, str):
                    if isinstance(answer, list):
                        answer = "".join(str(item) for item in answer)
                    else:
                        answer = str(answer or "")

                render_assistant_details(
                    capture.get("sources") or [],
                    bool(capture.get("degraded")),
                )
            except Exception:
                logger.exception("st.write_stream 渲染失败")
                answer = REQUEST_ERROR_MESSAGE
                capture["degraded"] = True
                st.markdown(answer)
                render_assistant_details(
                    capture.get("sources") or [],
                    True,
                )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer or EMPTY_RESPONSE_MESSAGE,
                "sources": capture.get("sources") or [],
                "degraded": bool(capture.get("degraded")),
            }
        )


if __name__ == "__main__":
    main()
