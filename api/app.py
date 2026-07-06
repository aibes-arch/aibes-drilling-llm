#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
钻井领域助手 FastAPI 服务

启动：
    uvicorn api.app:app --reload --host 0.0.0.0 --port 8000

接口：
    POST /diagnose  参数/症状诊断
    POST /rag       资料问答
    GET  /health    健康检查
"""

import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

# 将项目根目录加入路径
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from eval.evaluate import baseline_predict
from rag.query import DrillingRAG

app = FastAPI(title="钻井领域助手 API", version="0.1.0")

# 初始化 RAG（默认不加载 LLM；通过环境变量 OLLAMA_MODEL 启用）
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")
_rag: Optional[DrillingRAG] = None


def get_rag() -> DrillingRAG:
    global _rag
    if _rag is None:
        _rag = DrillingRAG()
        if OLLAMA_MODEL:
            _rag.load_ollama_llm(OLLAMA_MODEL)
    return _rag


class DiagnoseRequest(BaseModel):
    input: str
    use_rag: bool = False


class DiagnoseResponse(BaseModel):
    input: str
    predicted_label: str
    rag_answer: Optional[str] = None
    sources: Optional[list] = None


class RAGRequest(BaseModel):
    query: str
    top_k: int = 4


class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: list


@app.get("/health")
def health():
    return {"status": "ok", "ollama_model": OLLAMA_MODEL or None}


@app.post("/diagnose", response_model=DiagnoseResponse)
def diagnose(req: DiagnoseRequest):
    label = baseline_predict(req.input)
    answer = None
    sources = None
    if req.use_rag:
        try:
            rag = get_rag()
            rag_result = rag.answer(
                f"请根据以下情况判断钻井工况或风险并给出建议：{req.input}"
            )
            answer = rag_result["answer"]
            sources = [
                {"source": c["source"], "title": c["title"]} for c in rag_result["contexts"]
            ]
        except Exception as e:
            answer = f"RAG 调用失败：{e}"
    return DiagnoseResponse(
        input=req.input,
        predicted_label=label,
        rag_answer=answer,
        sources=sources,
    )


@app.post("/rag", response_model=RAGResponse)
def rag_query(req: RAGRequest):
    rag = get_rag()
    result = rag.answer(req.query)
    return RAGResponse(
        query=req.query,
        answer=result["answer"],
        sources=[
            {"source": c["source"], "title": c["title"], "content": c["content"][:300]}
            for c in result["contexts"]
        ],
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
