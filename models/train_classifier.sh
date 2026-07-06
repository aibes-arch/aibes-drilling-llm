#!/bin/bash
# =============================================================================
# 钻井工况结构化数据分类模型训练脚本（Linux）
# =============================================================================
# 用法：
#   bash models/train_classifier.sh [random_forest|lightgbm]
# =============================================================================

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
MODEL_TYPE="${1:-random_forest}"

cd "$PROJECT_DIR"
python models/operation_classifier.py --model-type "$MODEL_TYPE" --n-samples 10000

echo "[train_classifier] 模型训练完成，保存在 models/saved/"
