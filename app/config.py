from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Enterprise-RAG-Knowledge-Base 项目目录。.env 和 docs/ 默认都以这里为基准，避免受启动目录影响。
BASE_DIR = Path(__file__).resolve().parent.parent

# 同时把 .env 加载到进程环境，保证 HF_ENDPOINT、HF_HOME 等第三方变量也生效。
load_dotenv(BASE_DIR / ".env", override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "本地文档 RAG 问答"
    app_version: str = "1.0.0"

    # 相对路径会基于 Enterprise-RAG-Knowledge-Base/ 解析。
    docs_dir: Path = Path("docs")
    chroma_dir: Path = Path("data/chroma")
    chroma_collection: str = "local_docs"

    # local：使用 HuggingFace/SentenceTransformers 本地向量模型；
    # openai_compatible：调用兼容 OpenAI Embeddings 协议的服务。
    embedding_provider: Literal["local", "openai_compatible"] = "local"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "cpu"
    embedding_api_base: str = ""
    embedding_api_key: str = ""

    # 默认示例为 DeepSeek，可替换成任意 OpenAI 兼容接口（含本地 Ollama）。
    llm_api_base: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_retry_wait_min_seconds: float = Field(default=1.0, ge=0)
    llm_retry_wait_max_seconds: float = Field(default=8.0, ge=0)

    retrieval_k: int = Field(default=3, ge=1, le=10)

    # 允许跨域访问的站点，逗号分隔；本地 Next.js 开发服务器默认已包含。
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def docs_path(self) -> Path:
        return self._resolve_path(self.docs_dir)

    @property
    def chroma_path(self) -> Path:
        return self._resolve_path(self.chroma_dir)

    @property
    def cors_origins_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def llm_max_attempts(self) -> int:
        """总尝试次数 = 首次请求 + 配置的重试次数。"""
        return self.llm_max_retries + 1

    @model_validator(mode="after")
    def validate_retry_wait_range(self) -> Settings:
        if self.llm_retry_wait_max_seconds < self.llm_retry_wait_min_seconds:
            raise ValueError(
                "LLM_RETRY_WAIT_MAX_SECONDS 不能小于 LLM_RETRY_WAIT_MIN_SECONDS"
            )
        return self

    @staticmethod
    def _resolve_path(path: Path) -> Path:
        path = path.expanduser()
        return path if path.is_absolute() else BASE_DIR / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
