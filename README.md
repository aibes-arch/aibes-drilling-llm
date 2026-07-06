# 钻井领域大模型实战项目

从零开始构建一个**小型石油钻井领域助手**，路线为：**RAG 知识库 → SFT 微调 → 评估/API/可视化**。

> 📚 完整分析与设计文档见 [`docs/`](docs/README.md)，包括架构、数据、模型、训练、评估、部署与使用指南。

> ⚠️ 第一版不建议从零预训练大模型，而是使用开源小模型（Qwen2.5/DeepSeek-R1-Distill-Qwen）做 RAG + LoRA/QLoRA 微调。

## 项目目标

输入：钻井参数、工况描述、维修/钻井资料、专家经验  
输出：

1. 判断正常工况：钻进、起钻、下钻、循环、接单根、静止、划眼
2. 判断复杂工况：溢流、漏失、气侵、卡钻、井壁失稳
3. 给出原因解释
4. 给出处理建议
5. 支持资料问答

## 快速开始

```bash
# 1. 克隆本仓库并进入项目
# 2. 安装依赖（建议新建虚拟环境）
pip install -r requirements.txt

# 3. 构建 RAG 向量索引（首次运行会下载 bge 嵌入模型）
python rag/build_index.py

# 4. 运行 RAG 问答
python rag/query.py "溢流的一级征兆有哪些？" --model qwen2.5:7b

# 5. 启动 API 服务
#    若使用 Ollama，先设置环境变量：export OLLAMA_MODEL=qwen2.5:7b
uvicorn api.app:app --reload --host 0.0.0.0 --port 8000

# 6. 启动可视化界面
python web/dashboard.py
```

## 项目结构

```text
drilling-llm/
├── data/
│   ├── raw_docs/                 # 知识库原始 Markdown
│   ├── sft/                      # SFT 数据集
│   │   ├── generate_dataset.py   # 训练数据生成器
│   │   ├── convert_to_llamafactory.py
│   │   ├── drilling_train.jsonl
│   │   ├── drilling_test.jsonl
│   │   ├── drilling_sft.json     # LLaMA-Factory 格式
│   │   └── dataset_info.json
│   ├── eval/
│   │   └── eval_cases.jsonl      # 评估用例
│   └── chroma_db/                # 向量库（运行 build_index.py 后生成）
├── docs/
│   ├── data_sources.md           # 数据来源与权威性说明
│   └── knowledge_base/           # 知识库文档
│       ├── 01_normal_operations.md
│       ├── 02_kick_well_control.md
│       ├── 03_lost_circulation.md
│       ├── 04_stuck_pipe.md
│       ├── 05_wellbore_instability.md
│       ├── 06_drilling_fluid.md
│       └── 07_expert_experience.md
├── rag/
│   ├── build_index.py            # 构建 Chroma 向量索引
│   └── query.py                  # RAG 问答（支持 Ollama / HuggingFace）
├── train/
│   ├── qwen_lora_sft.yaml        # 1.5B LoRA 配置（8GB+ 显存）
│   ├── qwen_qlora_sft.yaml       # 7B QLoRA 配置（24GB 显存）
│   ├── setup_llamafactory.py     # 自动部署 LLaMA-Factory
│   ├── run_training.sh           # Linux GPU 服务器训练脚本
│   └── run_training.bat          # Windows CUDA 训练脚本
├── eval/
│   └── evaluate.py               # 基线评估脚本
├── api/
│   └── app.py                    # FastAPI 服务
├── web/
│   └── dashboard.py              # Gradio 可视化界面
├── models/
│   ├── generate_tabular_data.py  # 结构化传感器数据生成
│   ├── operation_classifier.py   # 工况分类基线模型
│   ├── train_classifier.sh       # Linux 训练脚本
│   └── train_classifier.bat      # Windows 训练脚本
├── requirements.txt
└── README.md
```

## 结构化数据模型（工况分类基线）

除大模型外，也提供了基于传统机器学习的工况分类器，用于实时传感器数据快速预测：

```bash
# Linux
bash models/train_classifier.sh random_forest

# Windows
models\train_classifier.bat random_forest
```

模型输入为 `WOB, RPM, SPP, FlowIn, HookSpeed, ROP`，输出为 7 类正常工况。训练完成后模型保存在 `models/saved/`。

## 训练流程

### 1. 生成/扩充 SFT 数据

```bash
python data/sft/generate_dataset.py      # 生成 1200 条训练 + 300 条测试
python data/sft/convert_to_llamafactory.py  # 转换为 LLaMA-Factory 格式
```

### 2. 在 GPU 服务器上运行训练（批处理）

**Linux:**

```bash
bash train/run_training.sh train/qwen_lora_sft.yaml
# 或 7B QLoRA
bash train/run_training.sh train/qwen_qlora_sft.yaml
```

**Windows:**

```cmd
train\run_training.bat train\qwen_lora_sft.yaml
```

脚本会自动：

1. 克隆 LLaMA-Factory（若不存在）
2. 安装依赖（`pip install -e ".[torch,metrics]"`）
3. 将钻井数据集注册到 LLaMA-Factory/data
4. 启动 `llamafactory-cli train`

### 3. 显存建议

| 显存 | 推荐配置 |
|------|----------|
| 8GB | Qwen2.5-1.5B LoRA (`qwen_lora_sft.yaml`) |
| 12–16GB | Qwen2.5-3B LoRA |
| 24GB | Qwen2.5-7B QLoRA (`qwen_qlora_sft.yaml`) |
| 48GB+ | Qwen2.5-7B/14B LoRA 或更长上下文 |

## 评估

```bash
python eval/evaluate.py --eval-file data/eval/eval_cases.jsonl --output eval/report.json
```

评估维度：

- 分类准确率
- 各类别 P/R/F1
- 建议安全违规率
- 幻觉/不严谨表述率
- 可追溯性比例

## 数据来源

详见 [docs/data_sources.md](docs/data_sources.md)。核心来源包括：

- 中国国家标准：GB/T 31033-2014《石油天然气钻井井控技术规范》
- 石油行业标准：SY/T 6426-2005、SY/T 5087、SY/T 5964、SY/T 5974 等
- 国际井控培训：IADC WellSharp、IWCF
- 权威技术资料：Schlumberger、Chevron Phillips Chemical《Lost Circulation Guide》、my-spread《Stuck Pipe Prevention》
- 学术文献：SPE/IADC 论文、IntechOpen《Advances in Well Control》、Mohiuddin et al. (2001) 井壁失稳指标研究

## 免责声明

本项目仅用于学习与演示，模型输出**不能替代持证工程师的现场判断**。所有钻井作业必须依据最新版标准、企业规程及现场井控程序执行。
