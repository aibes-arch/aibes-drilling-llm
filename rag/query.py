#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 问答接口

用法示例：
    python rag/query.py "起钻时出口流量增加是什么原因？" --model qwen2.5:7b
"""

import os
import argparse
from pathlib import Path
from typing import List, Optional

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
except ImportError as e:
    raise ImportError("请先安装依赖：pip install -r requirements.txt") from e

DEFAULT_PERSIST_DIR = Path(__file__).parent.parent / "data" / "chroma_db"
DEFAULT_EMBED_MODEL = "BAAI/bge-large-zh-v1.5"


class DrillingRAG:
    """钻井领域 RAG 问答管道。"""

    def __init__(
        self,
        persist_dir: Path = DEFAULT_PERSIST_DIR,
        embed_model: str = DEFAULT_EMBED_MODEL,
        device: str = "auto",
        k: int = 4,
    ):
        self.persist_dir = persist_dir
        self.embed_model = embed_model
        self.k = k
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embed_model,
            model_kwargs={"device": device, "trust_remote_code": True},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectorstore = Chroma(
            persist_directory=str(persist_dir),
            embedding_function=self.embeddings,
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        self._llm = None

    def retrieve(self, query: str) -> List[dict]:
        docs = self.retriever.invoke(query)
        results = []
        for doc in docs:
            results.append(
                {
                    "content": doc.page_content,
                    "source": doc.metadata.get("source_file", "未知"),
                    "title": doc.metadata.get("title", ""),
                    "path": doc.metadata.get("source_path", ""),
                }
            )
        return results

    def load_ollama_llm(self, model_name: str = "qwen2.5:7b", temperature: float = 0.3):
        """使用本地 Ollama 大模型作为生成器。"""
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            from langchain_community.chat_models import ChatOllama
        self._llm = ChatOllama(model=model_name, temperature=temperature)
        return self

    def load_hf_llm(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", temperature: float = 0.3):
        """使用本地 transformers 大模型作为生成器（显存要求较高）。"""
        try:
            from langchain_huggingface import HuggingFacePipeline
        except ImportError:
            from langchain_community.llms import HuggingFacePipeline
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        import torch

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            temperature=temperature,
            do_sample=True,
        )
        self._llm = HuggingFacePipeline(pipeline=pipe)
        return self

    def _build_prompt(self, query: str, contexts: List[dict]) -> str:
        context_text = "\n\n".join(
            f"[来源 {i+1}: {c['source']} - {c['title']}]\n{c['content']}"
            for i, c in enumerate(contexts)
        )
        return (
            "你是一名石油钻井工程专家，请严格依据以下参考资料回答问题。"
            "如果资料不足以回答，请明确说明。回答末尾请列出引用的来源文件名。\n\n"
            f"【参考资料】\n{context_text}\n\n"
            f"【问题】{query}\n\n"
            "【回答】"
        )

    def answer(self, query: str) -> dict:
        contexts = self.retrieve(query)
        result = {
            "query": query,
            "contexts": contexts,
            "answer": "",
        }
        if self._llm is None:
            result["answer"] = (
                "未配置大模型，仅返回检索结果。请使用 --model 参数调用 Ollama，"
                "或在代码中调用 load_hf_llm()/load_ollama_llm()。"
            )
            return result

        prompt = self._build_prompt(query, contexts)
        try:
            answer = self._llm.invoke(prompt)
            result["answer"] = answer.content if hasattr(answer, "content") else str(answer)
        except Exception as e:
            result["answer"] = f"生成答案时出错：{e}"
        return result


def main():
    parser = argparse.ArgumentParser(description="钻井 RAG 问答")
    parser.add_argument("query", type=str, help="问题文本")
    parser.add_argument("--persist-dir", type=Path, default=DEFAULT_PERSIST_DIR)
    parser.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--model", type=str, default=None,
                        help="Ollama 模型名，例如 qwen2.5:7b；不指定则只检索")
    parser.add_argument("--k", type=int, default=4, help="检索片段数")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    rag = DrillingRAG(
        persist_dir=args.persist_dir,
        embed_model=args.embed_model,
        device=args.device,
        k=args.k,
    )
    if args.model:
        rag.load_ollama_llm(args.model)

    result = rag.answer(args.query)
    print("=" * 60)
    print(f"问题：{result['query']}")
    print("-" * 60)
    for i, ctx in enumerate(result["contexts"], 1):
        print(f"\n[片段 {i}] 来源：{ctx['source']} | 标题：{ctx['title']}")
        print(ctx["content"][:400] + "..." if len(ctx["content"]) > 400 else ctx["content"])
    print("\n" + "=" * 60)
    print("回答：")
    print(result["answer"])


if __name__ == "__main__":
    main()
