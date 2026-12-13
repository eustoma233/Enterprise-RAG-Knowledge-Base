from __future__ import annotations

from typing import Any

from app.config import Settings


def create_embeddings(settings: Settings) -> Any:
    """按配置创建 LangChain Embeddings 实例。"""
    if settings.embedding_provider == "local":
        # 延迟导入，避免未使用本地向量模型时也加载 torch/sentence-transformers。
        from langchain_huggingface import HuggingFaceEmbeddings

        model_kwargs: dict[str, Any] = {}
        if settings.embedding_device.strip():
            model_kwargs["device"] = settings.embedding_device.strip()

        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs=model_kwargs,
            encode_kwargs={"normalize_embeddings": True},
        )

    from langchain_openai import OpenAIEmbeddings

    if not settings.embedding_model.strip():
        raise RuntimeError("EMBEDDING_MODEL 不能为空")

    kwargs: dict[str, Any] = {}
    if settings.embedding_api_base.strip():
        kwargs["base_url"] = settings.embedding_api_base.strip()

    # 兼容不校验鉴权的本地 OpenAI 服务；官方服务仍需要正确提供 key。
    api_key = (
        settings.embedding_api_key.strip() or settings.llm_api_key.strip() or "EMPTY"
    )

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=api_key,
        check_embedding_ctx_length=False,
        **kwargs,
    )


def create_vector_store(settings: Settings, embeddings: Any | None = None) -> Any:
    """创建/打开 Chroma 持久化集合。"""
    from langchain_chroma import Chroma

    if embeddings is None:
        embeddings = create_embeddings(settings)

    settings.chroma_path.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_path),
    )


def create_chat_model(settings: Settings) -> Any:
    """创建 OpenAI 兼容的流式对话模型。"""
    from langchain_openai import ChatOpenAI

    if not settings.llm_model.strip():
        raise RuntimeError("LLM_MODEL 不能为空")

    kwargs: dict[str, Any] = {}
    if settings.llm_api_base.strip():
        kwargs["base_url"] = settings.llm_api_base.strip()

    return ChatOpenAI(
        model=settings.llm_model.strip(),
        api_key=settings.llm_api_key.strip() or "EMPTY",
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        # 统一交给 Tenacity 重试，避免 SDK 内部再重试造成次数难以控制。
        max_retries=0,
        **kwargs,
    )
