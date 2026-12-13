from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
from pathlib import Path

# 允许直接执行 `python scripts/ingest.py`。
BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import chromadb
from chromadb.errors import NotFoundError
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import get_settings
from app.providers import create_embeddings, create_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ingest")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
ADD_BATCH_SIZE = 100


def clean_text(text: str) -> str:
    """清理 PDF 提取时的空字符和多余空行，保留基本段落结构。"""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def discover_pdfs(docs_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def load_pages(pdf_path: Path, docs_dir: Path) -> list[Document]:
    relative_source = pdf_path.relative_to(docs_dir).as_posix()
    pages: list[Document] = []

    for page_index, pdf_page in enumerate(PdfReader(str(pdf_path)).pages):
        text = clean_text(pdf_page.extract_text() or "")
        if not text:
            continue

        pages.append(
            Document(
                page_content=text,
                metadata={
                    "source": relative_source,
                    "page": page_index + 1,
                },
            )
        )

    return pages


def build_chunks(
    docs_dir: Path, pdf_paths: list[Path]
) -> tuple[list[Document], list[str], list[str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # 针对中文补充标点分隔符，避免只按空格硬切。
        separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " ", ""],
        keep_separator=True,
    )

    chunks: list[Document] = []
    failed_files: list[str] = []
    ids: list[str] = []

    for pdf_path in pdf_paths:
        relative_source = pdf_path.relative_to(docs_dir).as_posix()
        logger.info("正在读取：%s", relative_source)
        try:
            pages = load_pages(pdf_path, docs_dir)
        except Exception:
            logger.exception("PDF 读取失败，本次入库将中止：%s", relative_source)
            failed_files.append(relative_source)
            continue

        if not pages:
            logger.warning("未提取到可用文字（可能是扫描版 PDF）：%s", relative_source)
            continue

        file_chunks = splitter.split_documents(pages)
        valid_count = 0
        for chunk_index, chunk in enumerate(file_chunks):
            text = clean_text(chunk.page_content or "")
            if not text:
                continue

            metadata = {
                "source": relative_source,
                "page": chunk.metadata.get("page"),
                "chunk_index": chunk_index,
            }
            start_index = chunk.metadata.get("start_index")
            if isinstance(start_index, int):
                metadata["start_index"] = start_index

            chunk.page_content = text
            chunk.metadata = metadata
            chunks.append(chunk)

            digest = hashlib.sha256(
                f"{relative_source}\0{metadata['page']}\0{chunk_index}\0{text}".encode()
            ).hexdigest()
            ids.append(digest)
            valid_count += 1

        logger.info("已切分：%s -> %s 个文本块", relative_source, valid_count)

    return chunks, ids, failed_files


def reset_collection(settings) -> None:
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    try:
        client.delete_collection(name=settings.chroma_collection)
        logger.info("已删除旧集合：%s", settings.chroma_collection)
    except (NotFoundError, ValueError):
        logger.info("集合尚不存在，无需删除：%s", settings.chroma_collection)


def add_chunks(vector_store, chunks: list[Document], ids: list[str]) -> None:
    total = len(chunks)
    for start in range(0, total, ADD_BATCH_SIZE):
        end = min(start + ADD_BATCH_SIZE, total)
        vector_store.add_texts(
            texts=[chunk.page_content for chunk in chunks[start:end]],
            metadatas=[chunk.metadata for chunk in chunks[start:end]],
            ids=ids[start:end],
        )
        logger.info("已写入向量库：%s/%s", end, total)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="读取 PDF 并重建本地 Chroma 索引")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=None,
        help="PDF 目录，默认使用 .env 中的 DOCS_DIR（Enterprise-RAG-Knowledge-Base/docs）",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()

    docs_dir = args.docs_dir or settings.docs_path
    if not docs_dir.is_absolute():
        docs_dir = (BASE_DIR / docs_dir).resolve()
    else:
        docs_dir = docs_dir.expanduser().resolve()

    if not docs_dir.is_dir():
        logger.error("docs 目录不存在：%s", docs_dir)
        return 1

    pdf_paths = discover_pdfs(docs_dir)
    if not pdf_paths:
        logger.error("在 %s 下没有找到 PDF 文件", docs_dir)
        return 1

    logger.info("发现 %s 个 PDF 文件，准备全量重建索引", len(pdf_paths))
    chunks, ids, failed_files = build_chunks(docs_dir, pdf_paths)

    if failed_files:
        logger.error(
            "有 %s 个 PDF 读取失败，为避免写入不完整索引，本次已中止。失败文件：%s",
            len(failed_files),
            ", ".join(failed_files),
        )
        return 1

    if not chunks:
        logger.error(
            "没有生成任何文本块，未修改现有索引。请确认 PDF 是否包含可提取的文字。"
        )
        return 1

    logger.info("开始加载向量模型：%s", settings.embedding_model)
    try:
        embeddings = create_embeddings(settings)
    except Exception:
        logger.exception("向量模型加载失败，未修改现有索引")
        return 1

    # 确认所有文档处理和模型加载均成功后再删除旧索引。
    reset_collection(settings)
    try:
        vector_store = create_vector_store(settings, embeddings)
        add_chunks(vector_store, chunks, ids)
    except Exception:
        logger.exception("写入 Chroma 失败，索引可能不完整，请重新运行本脚本")
        return 1

    logger.info(
        "索引重建完成：%s 个 PDF，%s 个文本块，集合 %s，目录 %s",
        len(pdf_paths),
        len(chunks),
        settings.chroma_collection,
        settings.chroma_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
