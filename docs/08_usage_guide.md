# 08 使用指南

## 8.1 环境准备

### 8.1.1 推荐配置

- Python 3.10+
- CUDA 11.8+ / 12.1+（用于 GPU 训练与推理）
- 至少 8GB 显存（LoRA 1.5B）
- 至少 32GB 内存

### 8.1.2 安装依赖

```bash
cd drilling-llm
python -m venv venv
source venv/bin/activate  # Linux
# venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

## 8.2 快速开始

### 8.2.1 构建知识库索引

```bash
python rag/build_index.py --device cuda
```

首次运行会下载 `BAAI/bge-large-zh-v1.5` 嵌入模型。

### 8.2.2 RAG 问答

```bash
python rag/query.py "溢流的一级征兆有哪些？" --model qwen2.5:7b
```

若未指定 `--model`，则仅返回检索片段。

### 8.2.3 训练大模型

```bash
bash train/run_training.sh train/qwen_lora_sft.yaml
```

Windows 用户：

```cmd
train\run_training.bat train\qwen_lora_sft.yaml
```

### 8.2.4 训练结构化分类模型

```bash
bash models/train_classifier.sh random_forest
```

### 8.2.5 启动服务

```bash
# API
export OLLAMA_MODEL=qwen2.5:7b
uvicorn api.app:app --host 0.0.0.0 --port 8000

# Web 界面（另开终端）
python web/dashboard.py
```

## 8.3 常见问题

### Q1: 构建索引时下载模型很慢？

可提前设置 Hugging Face 镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### Q2: LLaMA-Factory 安装失败？

检查 CUDA 版 torch 是否已安装：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

若已安装 CUDA 版 torch，可去掉 `--install` 参数，仅执行数据集注册：

```bash
python train/setup_llamafactory.py
bash train/run_training.sh train/qwen_lora_sft.yaml
```

### Q3: 显存不足？

- 使用更小的模型（1.5B 替代 7B）。
- 减小 `per_device_train_batch_size` 或 `cutoff_len`。
- 启用 QLoRA（`train/qwen_qlora_sft.yaml`）。
- 减小 `lora_rank`。

### Q4: RAG 检索不到相关内容？

- 检查 `data/chroma_db/` 是否已构建。
- 调整 `chunk_size` 和 `chunk_overlap`。
- 尝试更换嵌入模型，如 `BAAI/bge-m3`。

### Q5: 模型输出不安全？

- 检查训练数据中是否包含危险模板。
- 在解码参数中降低 `temperature`，增加重复惩罚。
- 在 Prompt 中强化安全约束。
- 关键场景保留规则基线兜底。

## 8.4 文件速查

| 文件 | 作用 |
|------|------|
| `docs/knowledge_base/*.md` | 知识库 |
| `docs/data_sources.md` | 数据来源说明 |
| `data/sft/generate_dataset.py` | 生成 SFT 数据 |
| `data/sft/drilling_sft.json` | LLaMA-Factory 训练数据 |
| `train/qwen_lora_sft.yaml` | LoRA 训练配置 |
| `train/qwen_qlora_sft.yaml` | QLoRA 训练配置 |
| `train/run_training.sh` | Linux 训练批处理 |
| `eval/evaluate.py` | 评估脚本 |
| `api/app.py` | FastAPI 服务 |
| `web/dashboard.py` | Gradio 界面 |

## 8.5 安全声明

本项目所有输出仅供学习与辅助决策使用。石油钻井作业具有高风险性，任何现场操作必须：

1. 由持证人员执行。
2. 依据最新国家标准、行业规范及企业规程。
3. 结合实时监测数据与地质录井资料综合判断。

因使用本项目产生的任何工程决策风险，由使用者自行承担。
