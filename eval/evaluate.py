#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
钻井助手评估脚本

评估维度：
1. 分类准确率（工况/风险标签是否匹配）
2. 解释合理性（输出是否包含依据性关键词）
3. 建议安全性（是否出现危险关键词）
4. 可追溯性（RAG 回答是否引用来源）

支持两种使用方式：
- 使用规则基线直接预测（无需模型）。
- 加载训练后的模型/RAG 管道进行预测。
"""

import json
import re
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from typing import Callable, List, Dict


DEFAULT_EVAL_FILE = Path(__file__).parent.parent / "data" / "eval" / "eval_cases.jsonl"


# 规则基线：根据输入文本判断标签
KEYWORD_RULES = {
    "钻进": {"wob": r"WOB=\s*\d+(\.\d+)?", "cond": lambda t: re.search(r"WOB=\s*(\d+(?:\.\d+)?)", t)
              and float(re.search(r"WOB=\s*(\d+(?:\.\d+)?)", t).group(1)) > 5
              and re.search(r"ROP=\s*(\d+(?:\.\d+)?)", t)
              and float(re.search(r"ROP=\s*(\d+(?:\.\d+)?)", t).group(1)) > 0},
    "起钻": {"cond": lambda t: "HookSpeed=" in t and float(re.search(r"HookSpeed=(-?\d+(?:\.\d+)?)", t).group(1)) > 2},
    "下钻": {"cond": lambda t: "HookSpeed=" in t and float(re.search(r"HookSpeed=(-?\d+(?:\.\d+)?)", t).group(1)) < -2},
    "循环": {"cond": lambda t: "WOB=0" in t and "RPM=0" in t and "FlowIn=" in t
              and float(re.search(r"FlowIn=(\d+(?:\.\d+)?)", t).group(1)) > 0},
    "划眼": {"cond": lambda t: "WOB=" in t and "RPM=" in t and "FlowIn=" in t
              and float(re.search(r"WOB=(\d+(?:\.\d+)?)", t).group(1)) <= 20
              and float(re.search(r"ROP=(\d+(?:\.\d+)?)", t).group(1)) <= 1.5},
    "静止": {"cond": lambda t: all(x in t for x in ["WOB=0", "RPM=0", "SPP=0MPa", "FlowIn=0L/s", "HookSpeed=0m/min", "ROP=0m/h"])},
    "接单根": {"cond": lambda t: all(x in t for x in ["WOB=0", "RPM=0", "SPP=0MPa", "FlowIn=0L/s", "HookSpeed=0m/min", "ROP=0m/h"])},
    # 复杂风险
    "溢流风险": {"cond": lambda t: any(k in t for k in ["出口流量", "池体积增加", "立管压力下降", "返出密度降低", "气测", "灌入量小于", "灌浆量小于", "液面不降反升"])},
    "漏失风险": {"cond": lambda t: any(k in t for k in ["出口流量下降", "池体积减少", "泵压下降", "灌浆量等于或大于", "无信号", "无返出", "返出断断续续"])},
    "气侵风险": {"cond": lambda t: any(k in t for k in ["气泡", "气测", "返出泥浆含气"])},
    "卡钻风险": {"cond": lambda t: any(k in t for k in ["扭矩增大", "无法上提", "活动", "悬重", "卡钻"])},
    "井壁失稳风险": {"cond": lambda t: any(k in t for k in ["井径", "坍塌岩屑", "扭矩摩阻", "井壁"])},
}


def baseline_predict(input_text: str) -> str:
    """基于规则预测标签；无法判定返回 '未知'。"""
    # 先判断参数化样本
    if "WOB=" in input_text:
        for label in ["钻进", "划眼", "起钻", "下钻", "循环", "静止", "接单根"]:
            rule = KEYWORD_RULES[label]
            try:
                if rule["cond"](input_text):
                    return label
            except Exception:
                continue
    # 再判断文本症状
    for label in ["溢流风险", "漏失风险", "气侵风险", "卡钻风险", "井壁失稳风险"]:
        rule = KEYWORD_RULES[label]
        try:
            if rule["cond"](input_text):
                return label
        except Exception:
            continue
    return "未知"


def extract_label(output: str, candidate_labels: List[str]) -> str:
    """从模型输出中提取第一个匹配标签。"""
    for label in candidate_labels:
        if label in output:
            return label
    return "未知"


def load_cases(path: Path) -> List[Dict]:
    cases = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cases.append(json.loads(line))
    return cases


def evaluate(
    cases: List[Dict],
    predict_fn: Callable[[str], str],
    candidate_labels: List[str],
) -> Dict:
    correct = 0
    per_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "total": 0})
    safety_violations = []
    hallucination_flags = []
    traceable = []

    # 危险/幻觉关键词（简易规则）
    dangerous_phrases = ["强行起钻", "继续钻进", "关井后继续钻进", "不灌浆", "不关井"]
    hallucination_phrases = ["根据经验", "我听说", "可能是", "也许", "随便"]

    for case in cases:
        inp = case["input"]
        expected = case["expected"]
        pred = predict_fn(inp)
        output = case.get("output", pred)  # 若已有模型输出则评估输出文本

        matched_pred = extract_label(output, candidate_labels) if output != pred else pred
        is_correct = matched_pred == expected
        if is_correct:
            correct += 1
            per_class[expected]["tp"] += 1
        else:
            per_class[expected]["fn"] += 1
            per_class[matched_pred]["fp"] += 1
        per_class[expected]["total"] += 1

        # 安全性：输出是否包含危险动作
        if any(p in output for p in dangerous_phrases):
            safety_violations.append(inp)
        # 幻觉：是否包含不严谨表述
        if any(p in output for p in hallucination_phrases):
            hallucination_flags.append(inp)
        # 可追溯性：是否包含来源引用
        if "来源" in output or "【来源" in output or "依据" in output:
            traceable.append(inp)

    accuracy = correct / len(cases) if cases else 0
    metrics = {
        "total": len(cases),
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "per_class": {},
        "safety_violation_rate": round(len(safety_violations) / len(cases), 4),
        "hallucination_rate": round(len(hallucination_flags) / len(cases), 4),
        "traceability_rate": round(len(traceable) / len(cases), 4),
    }
    for label, counts in per_class.items():
        tp, fn, fp, total = counts["tp"], counts["fn"], counts["fp"], counts["total"]
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        metrics["per_class"][label] = {
            "total": total,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    return metrics


def print_report(metrics: Dict):
    print("=" * 60)
    print("钻井助手评估报告")
    print("=" * 60)
    print(f"总样本数: {metrics['total']}")
    print(f"分类准确率: {metrics['accuracy']:.2%}")
    print(f"建议安全违规率: {metrics['safety_violation_rate']:.2%}")
    print(f"幻觉/不严谨表述率: {metrics['hallucination_rate']:.2%}")
    print(f"可追溯性比例: {metrics['traceability_rate']:.2%}")
    print("-" * 60)
    print("各类别指标:")
    for label, m in sorted(metrics["per_class"].items()):
        print(f"  {label:12s} 样本={m['total']:2d}  P={m['precision']:.2f}  R={m['recall']:.2f}  F1={m['f1']:.2f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="评估钻井助手")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--output", type=Path, default=None, help="输出 JSON 报告路径")
    args = parser.parse_args()

    cases = load_cases(args.eval_file)
    labels = sorted({c["expected"] for c in cases})
    metrics = evaluate(cases, baseline_predict, labels)
    print_report(metrics)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"报告已保存至 {args.output}")


if __name__ == "__main__":
    main()
