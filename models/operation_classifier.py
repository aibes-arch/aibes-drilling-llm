#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
钻井工况结构化数据分类模型（传统机器学习基线）

模型：RandomForest / LightGBM（若已安装）
特征：WOB, RPM, SPP, FlowIn, HookSpeed, ROP
标签：钻进、起钻、下钻、循环、划眼、接单根、静止
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.generate_tabular_data import generate_table_data

FEATURES = ["WOB", "RPM", "SPP", "FlowIn", "HookSpeed", "ROP"]
SAVE_DIR = Path(__file__).parent / "saved"


def train_and_evaluate(n_samples=5000, seed=42, model_type="random_forest"):
    print(f"[tabular] 生成 {n_samples} 条结构化样本 ...")
    data = generate_table_data(n_samples, seed)
    df = pd.DataFrame(data)

    X = df[FEATURES].values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    if model_type == "lightgbm":
        try:
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                random_state=seed,
            )
        except ImportError:
            print("[tabular] 未安装 lightgbm，回退到 RandomForest")
            model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)

    print(f"[tabular] 训练 {model_type} ...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[tabular] 测试集准确率: {acc:.4f}")
    print("\n[tabular] 分类报告:")
    print(classification_report(y_test, y_pred, digits=4))

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    model_path = SAVE_DIR / f"{model_type}_operation_classifier.pkl"
    with model_path.open("wb") as f:
        pickle.dump({"model": model, "features": FEATURES}, f)
    print(f"[tabular] 模型已保存: {model_path}")

    # 保存特征重要性
    if hasattr(model, "feature_importances_"):
        importance = dict(zip(FEATURES, model.feature_importances_.tolist()))
        imp_path = SAVE_DIR / f"{model_type}_feature_importance.json"
        with imp_path.open("w", encoding="utf-8") as f:
            json.dump(importance, f, ensure_ascii=False, indent=2)
        print(f"[tabular] 特征重要性: {importance}")

    return model, acc


def predict(model_bundle, params: dict):
    model = model_bundle["model"]
    features = model_bundle["features"]
    X = np.array([[params.get(f, 0.0) for f in features]])
    return model.predict(X)[0]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=5000)
    parser.add_argument("--model-type", type=str, default="random_forest",
                        choices=["random_forest", "lightgbm"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_evaluate(args.n_samples, args.seed, args.model_type)
