#!/bin/bash
# =============================================================================
# 钻井领域大模型 LoRA/QLoRA 训练批处理脚本（Linux GPU 服务器）
# =============================================================================
# 用法：
#   bash train/run_training.sh [config_yaml]
# 示例：
#   bash train/run_training.sh train/qwen_lora_sft.yaml
#   bash train/run_training.sh train/qwen_qlora_sft.yaml
# =============================================================================

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

# 默认使用 1.5B LoRA 配置
CONFIG_FILE="${1:-$SCRIPT_DIR/qwen_lora_sft.yaml}"

echo "[train] 项目目录: $PROJECT_DIR"
echo "[train] 训练配置: $CONFIG_FILE"

# 1. 部署 LLaMA-Factory 并注册数据集
python "${PROJECT_DIR}/train/setup_llamafactory.py" --install

# 2. 启动训练
LLF_DIR="$PROJECT_DIR/LLaMA-Factory"
cd "$LLF_DIR"

if ! command -v llamafactory-cli &> /dev/null; then
    echo "[train] 未找到 llamafactory-cli，尝试从 LLaMA-Factory 目录运行 ..."
    python -m llamafactory.cli train "$CONFIG_FILE"
else
    llamafactory-cli train "$CONFIG_FILE"
fi

echo "[train] 训练完成，输出目录见配置中的 output_dir。"
