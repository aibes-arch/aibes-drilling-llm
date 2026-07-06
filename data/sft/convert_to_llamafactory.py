#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 SFT 数据集转换为 LLaMA-Factory 可直接读取的格式。

输出：
  - drilling_sft.json    # LLaMA-Factory 数据集文件
  - dataset_info.json    # 数据集注册信息
"""

import json
from pathlib import Path


def jsonl_to_json(jsonl_path: Path, json_path: Path):
    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Converted {len(records)} records -> {json_path}")


def write_dataset_info(out_dir: Path, dataset_name: str = "drilling_sft"):
    info = {
        dataset_name: {
            "file_name": f"{dataset_name}.json",
            "formatting": "alpaca",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
            },
        }
    }
    path = out_dir / "dataset_info.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"Dataset info -> {path}")


if __name__ == "__main__":
    here = Path(__file__).parent
    jsonl_to_json(here / "drilling_train.jsonl", here / "drilling_sft.json")
    write_dataset_info(here)
