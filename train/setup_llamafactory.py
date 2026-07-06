#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动部署 LLaMA-Factory 并注册钻井数据集。

功能：
1. 若 LLaMA-Factory 目录不存在，则 git clone。
2. 安装 LLaMA-Factory 依赖（仅在 --install 时执行）。
3. 将 data/sft/drilling_sft.json 与 dataset_info.json 复制/合并到 LLaMA-Factory/data。
"""

import json
import os
import shutil
import subprocess
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_LLF_DIR = PROJECT_ROOT / "LLaMA-Factory"
DATA_SRC_DIR = PROJECT_ROOT / "data" / "sft"


def run(cmd, cwd=None):
    print(f">>> {cmd}")
    subprocess.check_call(cmd, cwd=cwd, shell=True)


def clone_llamafactory(llf_dir: Path):
    if llf_dir.exists():
        print(f"[setup] LLaMA-Factory 已存在：{llf_dir}")
        return
    print("[setup] 正在克隆 LLaMA-Factory ...")
    run(
        f'git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "{llf_dir}"',
        cwd=PROJECT_ROOT,
    )


def install_deps(llf_dir: Path):
    print("[setup] 安装 LLaMA-Factory 依赖 ...")
    run(
        f'"{sys.executable}" -m pip install -e "{llf_dir}[torch,metrics]"',
        cwd=llf_dir,
    )


def register_dataset(llf_dir: Path):
    target_data_dir = llf_dir / "data"
    target_data_dir.mkdir(parents=True, exist_ok=True)

    src_json = DATA_SRC_DIR / "drilling_sft.json"
    dst_json = target_data_dir / "drilling_sft.json"
    if not src_json.exists():
        raise FileNotFoundError(f"请先运行 data/sft/generate_dataset.py 与 convert_to_llamafactory.py：{src_json}")
    shutil.copy2(src_json, dst_json)
    print(f"[setup] 数据集已复制：{dst_json}")

    src_info = DATA_SRC_DIR / "dataset_info.json"
    dst_info = target_data_dir / "dataset_info.json"

    if dst_info.exists():
        with dst_info.open("r", encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = {}

    with src_info.open("r", encoding="utf-8") as f:
        new_info = json.load(f)

    existing.update(new_info)
    with dst_info.open("w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    print(f"[setup] dataset_info.json 已更新：{dst_info}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llf-dir", type=Path, default=DEFAULT_LLF_DIR)
    parser.add_argument("--install", action="store_true", help="是否安装依赖")
    args = parser.parse_args()

    clone_llamafactory(args.llf_dir)
    if args.install:
        install_deps(args.llf_dir)
    register_dataset(args.llf_dir)
    print("[setup] LLaMA-Factory 部署完成，可以启动训练。")


if __name__ == "__main__":
    main()
