#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
钻井领域助手 Web 可视化界面（Gradio）

启动：
    python web/dashboard.py

功能：
    1. 工况/风险诊断：输入参数或症状，给出规则基线判断与 RAG 检索结果。
    2. 资料问答：基于知识库回答钻井规范、经验类问题。
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from eval.evaluate import baseline_predict
from rag.query import DrillingRAG

import gradio as gr

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")
_rag: DrillingRAG | None = None


def get_rag() -> DrillingRAG:
    global _rag
    if _rag is None:
        _rag = DrillingRAG()
        if OLLAMA_MODEL:
            _rag.load_ollama_llm(OLLAMA_MODEL)
    return _rag


def diagnose(input_text: str, use_rag: bool):
    label = baseline_predict(input_text)
    rag_answer = ""
    sources = ""
    if use_rag:
        try:
            rag = get_rag()
            result = rag.answer(
                f"请根据以下钻井参数或症状判断工况/风险并说明依据与建议：{input_text}"
            )
            rag_answer = result["answer"]
            sources = "\n\n".join(
                f"[{i+1}] {c['source']} - {c['title']}\n{c['content'][:300]}"
                for i, c in enumerate(result["contexts"])
            )
        except Exception as e:
            rag_answer = f"RAG 调用失败（请先构建索引）：{e}"
    return label, rag_answer, sources


def rag_qa(query: str):
    try:
        rag = get_rag()
        result = rag.answer(query)
        sources = "\n\n".join(
            f"[{i+1}] {c['source']} - {c['title']}\n{c['content'][:300]}"
            for i, c in enumerate(result["contexts"])
        )
        return result["answer"], sources
    except Exception as e:
        return f"RAG 调用失败（请先构建索引）：{e}", ""


def build_ui():
    with gr.Blocks(title="钻井领域助手") as demo:
        gr.Markdown("# 🛢️ 钻井领域智能助手")
        gr.Markdown(
            "基于 GB/T 31033、SY/T 6426、IADC WellSharp 等权威资料构建。"
            "仅用于辅助决策，现场操作请以最新规程为准。"
        )

        with gr.Tab("工况/风险诊断"):
            with gr.Row():
                with gr.Column(scale=2):
                    input_box = gr.Textbox(
                        label="输入参数或症状",
                        placeholder="例如：WOB=80kN, RPM=120rpm, SPP=18MPa, FlowIn=35L/s, HookSpeed=0m/min, ROP=12m/h",
                        lines=3,
                    )
                    use_rag = gr.Checkbox(label="启用 RAG 检索增强", value=False)
                    btn = gr.Button("诊断")
                with gr.Column(scale=3):
                    label_out = gr.Textbox(label="基线判断")
                    rag_out = gr.Textbox(label="RAG 回答", lines=6)
                    src_out = gr.Textbox(label="引用来源", lines=4)
            btn.click(diagnose, inputs=[input_box, use_rag], outputs=[label_out, rag_out, src_out])

        with gr.Tab("资料问答"):
            with gr.Row():
                with gr.Column(scale=2):
                    qa_input = gr.Textbox(
                        label="问题",
                        placeholder="例如：溢流的一级征兆有哪些？",
                        lines=2,
                    )
                    qa_btn = gr.Button("查询")
                with gr.Column(scale=3):
                    qa_answer = gr.Textbox(label="回答", lines=8)
                    qa_src = gr.Textbox(label="引用来源", lines=4)
            qa_btn.click(rag_qa, inputs=qa_input, outputs=[qa_answer, qa_src])

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860)
