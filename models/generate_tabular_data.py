#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成结构化传感器数据，用于传统机器学习工况分类。

特征：WOB, RPM, SPP, FlowIn, HookSpeed, ROP
标签：钻进、起钻、下钻、循环、划眼、接单根、静止
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.sft.generate_dataset import generate_normal_params


def generate_table_data(n_samples=5000, seed=42):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_samples):
        label, params = generate_normal_params(rng)
        row = {k: float(params[k]) for k in ["WOB", "RPM", "SPP", "FlowIn", "HookSpeed", "ROP"]}
        row["label"] = label
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = generate_table_data()
    out_path = Path(__file__).parent / "drilling_sensor.csv"
    import csv
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["WOB", "RPM", "SPP", "FlowIn", "HookSpeed", "ROP", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} rows -> {out_path}")
