#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建钻井领域 RAG 向量索引

流程：加载 docs/knowledge_base 下 Markdown -> 切分 -> bge 嵌入 -> Chroma 持久化
"""

import os
import argparse
from pathlib import Path

try:
    from langchain_community.document_loaders import UnstructuredMarkdownLoader, DirectoryLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
except ImportError as e:
    raise ImportError(
        "请先安装依赖：pip install -r requirements.txt （需要 langchain, chromadb, sentence-transformers 等）"
    ) from e


DEFAULT_KB_DIR = Path(__file__).parent.parent / "docs" / "knowledge_base"
DEFAULT_PERSIST_DIR = Path(__file__).parent.parent / "data" / "chroma_db"
DEFAULT_EMBED_MODEL = "BAAI/bge-large-zh-v1.5"


def build_index(
    kb_dir: Path = DEFAULT_KB_DIR,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    device: str = "auto",
):
    print(f"[RAG] 加载知识库目录: {kb_dir}")
    loader = DirectoryLoader(
        str(kb_dir),
        glob="*.md",
        loader_cls=UnstructuredMarkdownLoader,
        show_progress=True,
    )
    docs = loader.load()
    print(f"[RAG] 共加载 {len(docs)} 个 Markdown 文件")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", "。", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"[RAG] 切分为 {len(chunks)} 个文本块")

    # 为每个 chunk 增加标题元数据，便于后续引用
    for chunk in chunks:
        source_path = Path(chunk.metadata.get("source", ""))
        chunk.metadata["source_file"] = source_path.name
        chunk.metadata["source_path"] = str(source_path)
        # 提取首行作为标题
        first_line = chunk.page_content.strip().splitlines()[0].lstrip("# ").strip()
        chunk.metadata["title"] = first_line[:80]

    print(f"[RAG] 加载嵌入模型: {embed_model} (device={device})")
    embeddings = HuggingFaceEmbeddings(
        model_name=embed_model,
        model_kwargs={"device": device, "trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"[RAG] 构建并保存向量库: {persist_dir}")
    persist_dir.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )
    vectorstore.persist()
    print("[RAG] 索引构建完成")
    return vectorstore


def main():
    parser = argparse.ArgumentParser(description="构建钻井 RAG 向量索引")
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument("--persist-dir", type=Path, default=DEFAULT_PERSIST_DIR)
    parser.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    build_index(**vars(args))


if __name__ == "__main__":
    main()
